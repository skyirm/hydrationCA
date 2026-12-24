"""Pure-NumPy reference implementation of the HydratiCA time step (Bullard 2007).

One time step (operator splitting, synchronous update):
  1. complete mixing (layout) OR  random walk of every solute cell,
  2. reaction step: every (site, channel) propensity rho is converted to a probability
     p = rho * tau;  cnt = floor(p) + Bernoulli(p - floor(p))  events are executed
     (the "m-times" rule of the paper, so p may exceed 1).

TRANSPORT.  transport="mix": instantaneous complete mixing over the liquid sites (mix_style
"mean": one concentration; "multinomial": Poisson layout).  transport="walk": the paper's random
walk, one hop per step (tau <= lambda^2 / (6 D)).  transport="diffuse": Fickian diffusion without
that step restriction -- one implicit (backward Euler) step of the lattice diffusion equation,
solved by conjugate gradients, the explicit hops sub-cycled when they are cheap; per-phase
transport factors, reservoir sites, a multinomial resampling (see _diffuse for its accuracy and
its fluctuations).

A CHANNEL is a reaction, or the nucleation channel of a PREC reaction (Eqs. 18-19) that
carries a Nucleation object.  Propensities (p per unit tau), c = xi * N:
  HOMO  rho = k xi^(n-1)              prod_i gamma_i^nu_i (N_i)_nu          (n = order)
  DISS  rho = k / (xi lam)            (one solid cell per event)
  PREC  rho = k xi^(n-1) / lam        prod_i gamma_i^nu_i (N_i)_nu
  NUC   rho = k_nuc xi^(n-1)          prod_i (N_i)_nu_i,   k_nuc = k0 exp[-W~/(T^3 ln^2 K)]
(N_i)_nu is the falling factorial N(N-1)...(N-nu+1) = the mass-action term (Eq. 6).

NOTE on DISS: Eq. (10) of the paper, taken literally, gives k tau / lam for a pure solid
(not xi^-1).  That cannot be right dimensionally and contradicts the paper's own Example 3
(200 interface sites, slope 8.997e-15 mol/s => 66.7 events/s/site = k/(xi lam)).  The exponent
of xi must count SOLUTE reactants only, which is what is implemented here.

INTERFACE.  For a solid phase p the interface sites -- the same set for DISS and PREC, so that
dissolution and precipitation always have equal areas and the equilibrium state satisfies K
exactly -- are the sites that hold p and have room for it (not full, p below its packing
fraction) with pore space next to them, or a neighbour that is pore space holding no p.  The
second clause alone is the paper's rule: a site of p surrounded by full sites of another phase (a
dense product layer) is not an interface site and cannot dissolve (passivation).  The first
clause lets a fog of nuclei that occupies every pore site still grow where it has room, and a
porous product (Phase(packing < 1), a C-S-H gel) never closes the pore space, so it never
passivates.  A precipitation event thickens the site itself up to its room; what does not fit
grows into a neighbour with room.  When a site is dissolved down to less than one cell the
remainder goes with the last event (otherwise such a remnant would block the interface for ever).

UNIFORM (mean) MODE.  Bullard's explicit algorithm is stiff for a fast dissolution /
precipitation pair (CH) or a trace reactant (silicate): tau would have to resolve a relaxation
time of seconds while the hydration runs for hours, and the solution alternates between a
dissolution step and a precipitation step.  In mean mode the chemistry is therefore applied in
two phases (_apply_uniform): dissolution without a precipitation partner and homogeneous
reactions explicitly, then every precipitation / nucleation channel, grouped by the reactant it
would exhaust first, integrated over the step as a small ODE (exact for first order, monotone
towards SI = 1 for any order, stable for any stiffness).  A dissolution / precipitation pair is
one net channel.  Per-site modes keep the explicit algorithm.

NUCLEATION.  A PREC reaction with `nuc` also acts on liquid sites that hold no template of
its phase: all of them ("homo"; a liquid site holds no solid at all) or those adjacent to the
surfaces of `nuc.phases` ("hetero").  One event creates one solid cell there (at most one
nucleus per site and step); the site then is an interface site and grows by ordinary PREC.
In mean mode the number of nuclei per step is capped at p_nuc times the eligible sites.

BEYOND BULLARD 2007 (E3b: the parameter set of Bullard, Scherer & Thomas 2015, CCR 74:26).
  * Affinity law.  A DISS reaction with `affinity` (chemistry.Affinity(s, r)) carries the factor
        g = 1 - exp(-((lnK - lnQ)/s)^r),   Q = product of the activities of its products,
    with K = Reaction.K298: the APPARENT equilibrium constant at which the rate vanishes (g = 0
    for Q >= K, so the reaction has no precipitation partner).  Uniform mode: Q is that of the
    uniform solution -- a site that is still completely full holds no cells of its own but sits in
    that solution; per-site modes: the activities at the site.
  * Opacity model.  `blocking` = {phase: (eta, phi_max)} multiplies the propensity by
    A_eff/A = 1 - sum_q eta_q min(1, (phi_q/phi_max)^(2/3)), phi_q = volume fraction of the site
    occupied by phase q (several phases: our sum, clamped at 0).
  * Classical nucleation theory.  Nucleation(i0=..., q=...): rho_nuc = i0 lam^n exp(-q/(T^3 ln^2 beta)),
    n = 2 (hetero, per unit area of substrate) or 3 (homo, per unit volume); the mass-action
    prefactor of Eq. (18) is then not used.
  * Instantaneous aqueous reactions.  HOMO reactions of the form A + B <-> C flagged `instant` are
    kept at equilibrium on the solute totals at every evaluation (uniform mode only): each is solved
    exactly as a quadratic in the bound amount, the reactions are swept until nothing moves.
  * Permeable phases.  Phase(permeable=True) is crossed by ions: a site filled with permeable
    phases only counts as pore space for the interface rule of the other phases, so a layer of it
    never passivates the solid it covers.
  * Integrated dissolution.  In uniform mode an affinity dissolution is NOT stepped explicitly.  It is
    the SOURCE of the precipitation group that consumes its products, and its events are fixed at
    the QUASI-STEADY composition of the step (bisection on the monotone residual, _apply_uniform):
    the solid goes at once and the solutes are released before the growth is applied.  With an
    explicit dissolution step followed by an exact precipitation step, a trace reactant (silicate)
    would swing between exhausted and far above its steady state and the dissolution, evaluated at
    the exhausted state, would be much too fast.
  * Solid solution (E3c: Bullard & Scherer 2016, JACS 99:4137; Bullard et al. 2018, Eq. 10).  The
    PREC reactions of the end members of an ideal solid solution carry one chemistry.Growth; their
    common NET rate is
        dN/dt = k A (beta_Tot - 1)^power,  beta_Tot = sum_k beta_k,  share of end member k = beta_k / beta_Tot,
    over every site that holds any end member (a site counts once).  Uniform mode only; below
    beta_Tot = 1 the same law dissolves the solid (our reading: the paper gives growth only).
  * Growth limited by room (E3c).  A growth site receives precipitation events up to its CAPACITY:
    the room of the site itself, or when it has none (packing, or the site is full) the room of the
    neighbouring site that is not full and has the most room, whether or not it already holds the
    phase.  In uniform mode the events are shared in equal shares capped at the capacity, what the
    saturated sites cannot take is shared out again among the others, and what nobody can hold is NOT
    executed: its reactants stay in solution.  Nothing is lost and a nucleus that forms in a nearly
    full site grows into the open space next to it, not into its nearly full lateral neighbours.
"""
import math
import numpy as np

from .chemistry import HOMO, DISS, PREC, Activity, k_nucleation


def _falling(N, nu):
    out = np.ones_like(N, dtype=np.float64)
    for m in range(1, nu + 1):
        out *= np.maximum(N - (m - 1), 0.0)
    return out


def _mean_power(N, nu):
    return N ** nu


class NumPyEngine:
    def __init__(self, lam, nx, ny, nz, solutes, phases, reactions, xi, T=298.15,
                 transport="mix", mix_style="multinomial", p_max=1.0, activity="ideal",
                 seed=0, tau_max=math.inf, p_nuc=0.0, nuc_tau=False):
        """tau_max: absolute cap on the time step.  Operator splitting is only first-order
        accurate for a fast reversible reaction: its fixed point carries an error ~ k_fast*tau,
        so tau_max should be << 1/k_fast of the fastest homogeneous reaction.
        p_nuc: bound on rho_nuc * tau (0: p_max) -- the fraction of eligible sites that may
        nucleate per step."""
        assert transport in ("mix", "walk", "diffuse") and mix_style in ("multinomial", "mean")
        if transport == "diffuse" and mix_style != "multinomial":
            raise ValueError('transport="diffuse" keeps integer cells per site: use mix_style="multinomial"')
        self.lam = float(lam)
        self.nx, self.ny, self.nz, self.ns = nx, ny, nz, nx * ny * nz
        self.solutes, self.phases, self.rxns = list(solutes), list(phases), list(reactions)
        self.nspec, self.nphase, self.nrxn = len(solutes), len(phases), len(reactions)
        self.xi, self.T = float(xi), float(T)
        self.Nfull = np.array([max(1, int(round(1.0 / (xi * p.molar_volume)))) for p in self.phases], dtype=np.int64)
        self.pack = np.array([getattr(p, "packing", 1.0) for p in self.phases], dtype=float)
        self.sig = np.array([getattr(p, "transport_factor", 1.0) for p in self.phases], dtype=float)
        self.D = np.array([s.D for s in self.solutes], dtype=float)
        self.z2 = [s.charge ** 2 for s in self.solutes]
        self.ka = [s.kielland_a for s in self.solutes]
        self.kT = np.array([r.k(T) for r in self.rxns], dtype=float)
        self.KeqT = [r.K(T) for r in self.rxns]
        self.transport, self.mix_style, self.p_max, self.tau_max = transport, mix_style, float(p_max), float(tau_max)
        self.p_nuc = float(p_nuc)
        self.nuc_tau = bool(nuc_tau)   # uniform mode: the nucleation propensities bound tau as well (see step)
        self.act = Activity(activity)
        self.rng = np.random.default_rng(seed)
        dmax = self.D.max() if self.nspec else 0.0
        self.tau_t = self.lam ** 2 / (6.0 * dmax) if (transport == "walk" and dmax > 0) else math.inf  # Eq. 20
        idx = np.arange(self.ns, dtype=np.int64).reshape(nx, ny, nz)
        self.nbr = np.stack([np.roll(idx, s, a).ravel() for a in range(3) for s in (1, -1)])  # [6, ns], periodic
        self.Ns = np.zeros((self.nspec, self.ns))
        self.Np = np.zeros((self.nphase, self.ns))
        # transport="diffuse": reservoir (Dirichlet) sites per species with their fixed cell count, the
        # transport factor of every site (None: 1 everywhere) and the diagnostics of the last step
        self.res = np.zeros((self.nspec, self.ns), dtype=bool)
        self.res_N = np.zeros((self.nspec, self.ns))
        self.fac = None
        self.diff_its, self.diff_hops = 0, 0
        self.t, self.nsteps, self.tau, self.rho_max, self.n_liq = 0.0, 0, 0.0, 0.0, 0
        self.rho_nuc = 0.0
        self.overdraft, self.nucleation_events, self.lost_solid = 0, 0, 0
        # dissolution / precipitation pairs: a PREC reaction whose reactants are the products of a
        # DISS reaction of the same phase (the uniform mode integrates the pair as one net channel)
        self._diss_of = [-1] * self.nrxn
        self._paired = [False] * self.nrxn
        for jp, rp in enumerate(self.rxns):
            if rp.kind != PREC:
                continue
            for jd, rd in enumerate(self.rxns):
                if rd.kind == DISS and rd.phase == rp.phase and rd.products == rp.reactants:
                    self._diss_of[jp], self._paired[jd] = jd, True
                    break
        # the interface of a phase is computed only when the phase has a reaction of its own (as core.hpp)
        self._reactive = [False] * self.nphase
        for r in self.rxns:
            if r.kind in (DISS, PREC):
                self._reactive[r.phase] = True
        # phases that ions can cross: a site filled with them is pore space for the interface rule
        self.perm = np.array([bool(getattr(p, "permeable", False)) for p in self.phases])
        # aqueous reactions kept at equilibrium (uniform mode), each as an association A + B <-> C with
        # K_assoc = a_C / (a_A a_B) on the mol m^-3 scale at T
        self._instant = []
        for r in self.rxns:
            if not (r.kind == HOMO and r.instant):
                continue
            if not self._uniform():
                raise ValueError("instant aqueous reactions are supported in uniform mode only")
            one_two = len(r.reactants) == 2 and len(r.products) == 1 and all(v == 1 for v in r.reactants.values())
            two_one = len(r.reactants) == 1 and len(r.products) == 2 and all(v == 1 for v in r.products.values())
            if not (one_two or two_one):
                raise ValueError("an instant reaction must have the form A + B <-> C")
            if one_two:
                (a, b), c = list(r.reactants), next(iter(r.products))
            else:
                (a, b), c = list(r.products), next(iter(r.reactants))
            K = r.K(self.T)
            self._instant.append((a, b, c, K if one_two else 1.0 / K))
        for r in self.rxns:
            if r.affinity is not None or r.blocking:
                if r.kind != DISS:
                    raise ValueError("affinity / blocking apply to DISS reactions")
                if r.affinity is not None and r.K298 is None:
                    raise ValueError("an affinity law needs the apparent K (Reaction.K298)")
        # end members of a solid solution (chemistry.Growth): uniform mode only; every member a PREC
        # reaction of the same group; _gk = k / (xi lam) = events / s per site at unit driving force
        self._gk = [0.0] * self.nrxn
        for j, r in enumerate(self.rxns):
            g = getattr(r, "growth", None)
            if g is None:
                continue
            if not self._uniform():
                raise ValueError("a solid solution (Reaction.growth) is supported in uniform mode only")
            if r.kind != PREC or not (r.K298 and r.K298 > 0.0):
                raise ValueError("a member of a solid solution must be a PREC reaction with an equilibrium constant")
            for m in g.members:
                if not (0 <= m < self.nrxn) or self.rxns[m].growth is not g or self.rxns[m].kind != PREC:
                    raise ValueError("Growth.members must list the PREC reactions of all the end members")
            self._gk[j] = g.k298 / (self.xi * self.lam)
        self._flags()

    # ------------------------------------------------------------------ state
    def set_solids(self, phase, mask):
        mask = np.asarray(mask, dtype=bool).ravel()
        self.Np[phase] = 0.0
        self.Np[phase, mask] = self.Nfull[phase]
        self._flags()

    def set_concentration(self, s, c):
        """Uniform concentration c (mol m^-3) over all non-full sites."""
        self._flags()
        self.Ns[s] = 0.0
        self.Ns[s, ~self.isfull] = c / self.xi

    def concentration(self, s=None):
        """Mean concentration (mol m^-3) over the liquid sites."""
        tot = self.Ns.sum(axis=1)
        c = tot * self.xi / max(self.n_liq, 1)
        return c if s is None else c[s]

    # ------------------------------------------------------------------ bookkeeping
    def _flags(self):
        """Interface of every phase (Bullard 2007: solid with pore space next to it), shared by DISS
        and PREC so that the two directions always have equal areas and the equilibrium satisfies K
        exactly.  A site that holds p is at the interface when it has room for p itself (not full,
        p below its packing fraction) with pore space next to it, or when a neighbour is pore space
        that holds no p -- the second clause alone is the paper's rule: a dense product layer that
        fills every neighbouring site passivates the solid it covers, and a layer of nuclei that
        occupies every pore site could never grow; the first clause removes the latter, and a porous
        product (packing < 1) never closes the pore space, so it never passivates.  A PERMEABLE phase
        (Phase(permeable), HydratiCA transport factor > 0) is crossed by ions: a site that is filled
        with permeable phases only is pore space for this rule, so a layer of it never passivates the
        solid it covers either (Bullard 2015: the product layer remains permeable; its effect on the
        dissolution rate is the opacity model, Reaction.blocking)."""
        fill = sum(self.Np[p] / self.Nfull[p] for p in range(self.nphase))
        self.isfull = fill >= 1.0 - 1e-9
        self.n_liq = int((~self.isfull).sum())
        open_site = ~self.isfull                            # pore space ...
        if self.perm.any():                                 # ... or filled with permeable phases only
            open_site |= sum(self.Np[p] / self.Nfull[p] for p in range(self.nphase) if self.perm[p]) >= 1.0 - 1e-9
        nb_free = open_site[self.nbr]                       # [6, ns]: neighbour is pore space
        pore_next = nb_free.any(axis=0)
        self.iface, self._src_cache = [], {}
        for p in range(self.nphase):
            Npp = self.Np[p]
            room = (~self.isfull) & (Npp < self.pack[p] * self.Nfull[p] - 1e-9)   # room for p in situ
            empty_next = ((Npp[self.nbr] == 0) & nb_free).any(axis=0)
            self.iface.append((Npp > 0) & (empty_next | (room & pore_next)) if self._reactive[p]
                               else np.zeros(self.ns, dtype=bool))
        self._site_factor()

    def _targets(self, phase, idx):
        """For the sites idx: the site that receives a precipitation event of `phase` and how much of
        it fits there (its capacity) -- itself when it has room for the phase (_room), otherwise the
        neighbouring site that is not full and has the most room for it, whether or not it already
        holds the phase (ties at random; an empty pore site has more room than one that holds product,
        so growth goes into open space); a site with no such neighbour is dropped.  Returns
        (idx, src, cap).  (Only EMPTY neighbours used to be eligible: a nucleus in a full surface site
        then handed one cell to each of its nearly full lateral neighbours once the pore site above it
        had received its first cell, and each of them became a full-rate growth site.)"""
        cap = self._room(phase, idx)
        src = idx.copy()
        pick = np.nonzero(cap == 0)[0]            # no room in situ: the neighbour with the most room
        if pick.size:
            fx = idx[pick]
            nb = self.nbr[:, fx]                  # [6, m]
            rm = np.where(self.isfull[nb], 0, self._room(phase, nb))
            best = rm.max(axis=0)
            has = np.nonzero(best > 0)[0]
            if has.size:
                tie = rm[:, has] == best[has][None, :]
                d = (tie.cumsum(axis=0) > self.rng.integers(0, tie.sum(axis=0))[None, :]).argmax(axis=0)
                src[pick[has]] = nb[d, has]
            cap[pick] = best
        keep = cap > 0
        return idx[keep], src[keep], cap[keep]

    def _src(self, phase):
        """Interface sites of `phase` (see _flags) with, for each, the site that receives a
        precipitation event of the phase and how much fits there (_targets): (idx, src, cap)."""
        if phase not in self._src_cache:
            self._src_cache[phase] = self._targets(phase, np.nonzero(self.iface[phase])[0])
        return self._src_cache[phase]

    def _ss_sites(self, members):
        """Growth sites of a solid solution (chemistry.Growth): every interface site of any of its end
        members `members` (phases) -- a site counts once, whatever its composition -- and, for each
        end member, the site that receives its precipitation events and how much fits there
        (_targets).  Returns (number of sites, {phase: (idx, src, cap)})."""
        key = ("ss", tuple(members))
        if key not in self._src_cache:
            idx = np.nonzero(np.any(np.stack([self.iface[ph] for ph in members]), axis=0))[0]
            self._src_cache[key] = (int(idx.size), {ph: self._targets(ph, idx) for ph in members})
        return self._src_cache[key]

    def _gamma(self):
        cmean = self.Ns.sum(axis=1) * self.xi / max(self.n_liq, 1)
        self.gamma = np.array(self.act.gamma(cmean, self.z2, self.ka, self.T))

    def _equilibrate(self):
        """Uniform mode: the aqueous reactions flagged `instant` are imposed on the solute totals.
        Each A + B <-> C is solved exactly (a quadratic in the bound amount x = N_C) with the other
        reactions frozen; sweeping over the reactions (Gauss-Seidel) converges because each binds at
        most a fraction of a component."""
        if not self._instant:
            return
        tot = self.Ns.sum(axis=1).copy()
        for _ in range(500):
            change = 0.0
            for a, b, c, K in self._instant:
                AT, BT = tot[a] + tot[c], tot[b] + tot[c]           # totals of the components A and B
                nl = max(self.n_liq, 1)                            # mass action on the per-site means:
                k = K * self.gamma[a] * self.gamma[b] * self.xi / (self.gamma[c] * nl)   # x = k (AT - x)(BT - x)
                x = 0.0
                if k > 0.0 and AT > 0.0 and BT > 0.0:
                    w = 1.0 + k * (AT + BT)
                    x = 2.0 * k * AT * BT / (w + math.sqrt(max(w * w - 4.0 * k * k * AT * BT, 0.0)))
                change = max(change, abs(x - tot[c]))
                tot[a], tot[b], tot[c] = AT - x, BT - x, x
            if change <= 1e-13 * max(1.0, float(np.abs(tot).sum())):
                break
        self.Ns[:] = 0.0
        for s in range(self.nspec):
            self.Ns[s, ~self.isfull] = tot[s] / max(self.n_liq, 1)

    def _speciate(self):
        """Activities of the current state, consistent with the instantaneous aqueous equilibria."""
        if not self._instant:
            self._gamma()
            return
        for _ in range(4):
            self._gamma()
            self._equilibrate()
        self._gamma()

    def _aff_g(self, j, nb=None):
        """Affinity factor of the dissolution j (Bullard 2015, Eq. 2) at the per-site means nb
        (default: the current solution): 1 - exp(-((lnK - lnQ)/s)^r); a missing product gives 1
        (infinite dilution: the plateau rate), Q >= K gives 0."""
        r = self.rxns[j]
        if nb is None:
            nb = self.Ns.sum(axis=1) / max(self.n_liq, 1)
        if any(nb[s] <= 0.0 for s in r.products):
            return 1.0
        lnQ = sum(nu * math.log(self.gamma[s] * self.xi * nb[s]) for s, nu in r.products.items())
        u = (math.log(self.KeqT[j]) - lnQ) / r.affinity.s
        return 1.0 - math.exp(-min(u, 50.0) ** r.affinity.r) if u > 0 else 0.0

    def _affinity_factor(self, j, idx):
        """Affinity factor of reaction j at the sites idx.  Uniform mode: the composition of the
        (uniform) solution -- the same for every site, a site that is still completely full holds no
        cells of its own but sits in that solution.  Per-site modes: the activities at the site."""
        if self._uniform():
            return np.full(idx.size, self._aff_g(j))
        r = self.rxns[j]
        lnQ = np.zeros(idx.size)
        with np.errstate(divide="ignore"):
            for s, nu in r.products.items():
                lnQ += nu * np.log(self.gamma[s] * self.xi * self.Ns[s, idx])
        u = (math.log(self.KeqT[j]) - lnQ) / r.affinity.s
        return np.where(u > 0, 1.0 - np.exp(-np.minimum(u, 50.0) ** r.affinity.r), 0.0)

    def _blocking_factor(self, r, idx):
        """A_eff/A of the opacity model (Bullard 2015, Eq. 8) at the sites idx."""
        B = np.ones(idx.size)
        for q, (eta, phi_max) in r.blocking.items():
            B -= eta * np.minimum(1.0, self.Np[q, idx] / self.Nfull[q] / phi_max) ** (2.0 / 3.0)
        return np.maximum(B, 0.0)

    def _diss_factor(self, j, idx):
        """Site-dependent factor on the dissolution propensity: affinity law x opacity model."""
        r = self.rxns[j]
        f = self._affinity_factor(j, idx) if r.affinity is not None else np.ones(idx.size)
        if r.blocking:
            f = f * self._blocking_factor(r, idx)
        return f

    def _channels(self):
        if getattr(self, "_chan", None) is None:
            self._chan = []
            for j, r in enumerate(self.rxns):
                self._chan.append((j, False))
                if r.kind == PREC and r.nuc is not None:
                    self._chan.append((j, True))
        return self._chan

    def _uniform(self):
        return self.transport == "mix" and self.mix_style == "mean"

    def _ff(self, N, nu):
        """Mass-action term.  Stochastic modes: the falling factorial (N)_nu (Eq. 6).  Uniform
        (mean) mode: N^nu, because under multinomial complete mixing N is Poisson with mean
        Nbar and the factorial moments of a Poisson distribution are exactly Nbar^nu -- using
        (Nbar)_nu there would bias high-order reactions (ettringite: 15 reactant cells)."""
        return _mean_power(N, nu) if self._uniform() else _falling(N, nu)

    # ------------------------------------------------------------------ transport
    def _layout(self):
        """Complete mixing: redistribute the solute cells uniformly over the liquid sites."""
        if self.n_liq == 0:
            self.Ns[:] = 0.0
            return
        liq = np.nonzero(~self.isfull)[0]
        for s in range(self.nspec):
            tot = self.Ns[s].sum()
            self.Ns[s] = 0.0
            if self.mix_style == "mean":
                self.Ns[s, liq] = tot / self.n_liq
            else:
                self.Ns[s, liq] = self.rng.multinomial(int(round(tot)), np.full(liq.size, 1.0 / liq.size))

    def _walk(self, tau):
        """The paper's random walk (Eq. 1): in a step every cell makes at most one hop, to each of
        its 6 neighbours with probability p = tau D / lam^2 (6p <= 1, Eq. 20).  Per site, the
        numbers leaving in each direction in turn are drawn as binomials from the cells that have
        not moved yet (the sequential conditional draw; the same as the C++ kernel, and the cost
        scales with the number of sites, not of cells).  A hop into a full site is rejected: the
        cell stays and can still be drawn for a later direction."""
        for s in range(self.nspec):
            if self.D[s] <= 0:
                continue
            p = tau * self.D[s] / self.lam ** 2           # per direction; 6p <= 1 by Eq. 20
            stay = np.rint(self.Ns[s]).astype(np.int64)
            out = np.zeros(self.ns)
            for d in range(6):
                nd = self.rng.binomial(stay, min(p / (1.0 - d * p), 1.0))
                stay -= nd
                tgt = self.nbr[d]
                ok = ~self.isfull[tgt]                    # moves into full-solid sites are rejected
                stay += np.where(ok, 0, nd)
                out += np.bincount(tgt, weights=np.where(ok, nd, 0), minlength=self.ns)
            self.Ns[s] = stay + out

    # ------------------------------------------------------------------ diffusion (transport="diffuse")
    HOP_MAX = 6.0      # sub-cycled explicit hops per species and step (6 tau D f_max / lambda^2); beyond: the implicit step

    def fix_concentration(self, s, mask, c):
        """Reservoir (Dirichlet) sites of species s: held at the concentration c (mol m^-3; a scalar or
        an array broadcastable to `mask`) at the sites of `mask` (bool, any shape; full sites are
        ignored) through every transport step.  Replaces the reservoir the species had.  Returns the
        number of reservoir sites."""
        mask = np.asarray(mask, dtype=bool)
        m = mask.ravel() & ~self.isfull
        val = np.broadcast_to(np.asarray(c, dtype=float), mask.shape).ravel()
        self.res[s] = m
        self.res_N[s] = 0.0
        self.res_N[s, m] = val[m] / self.xi
        self.Ns[s, m] = val[m] / self.xi
        return int(m.sum())

    def release_concentration(self, s):
        """No reservoir sites for species s."""
        self.res[s] = False

    def _site_factor(self):
        """Transport factor of every site: 1 minus the volume fractions of the phases it holds, each
        weighted with (1 - sigma) -- a site full of a phase with sigma = 0.01 has the factor 0.01, a
        site half full of it 0.505.  None when every phase has sigma = 1 (the factor is 1 everywhere)."""
        low = [p for p in range(self.nphase) if self.sig[p] < 1.0]
        if not low:
            self.fac = None
            return
        self.fac = np.maximum(1.0 - sum(self.Np[p] / self.Nfull[p] * (1.0 - self.sig[p]) for p in low), 0.0)

    def _bond(self, a):
        """Conductance of every bond [6, ns]: a times the harmonic mean of the transport factors of
        its two sites (phases in series: the flux across a sharp interface is limited by the slower
        side; with sigma = 0.01 next to water 0.0198, where an arithmetic mean would give 0.505);
        0 for a bond to a full site."""
        if self.fac is None:
            g = np.full((6, self.ns), a)
        else:
            fx, fy = self.fac[None, :], self.fac[self.nbr]
            g = np.where(fx + fy > 0.0, 2.0 * fx * fy / np.maximum(fx + fy, 1e-300), 0.0) * a
        g[:, self.isfull] = 0.0
        g[self.isfull[self.nbr]] = 0.0                    # elementwise on [6, ns]: only the bond to the full site
        g[self.nbr == np.arange(self.ns)[None, :]] = 0.0          # a bond of a site to itself (lattice size 1)
        return g

    def diffuse_field(self, s, tau):
        """Mean cell count of species s at every site after a time tau of diffusion from the current
        state, as the transport step computes it before resampling: one backward-Euler step of the
        lattice diffusion equation on the liquid sites that are not reservoirs,
            (c_new - c) / tau = D / lambda^2 * sum_y h_xy (c_new,y - c_new,x),
        no flux through full sites, reservoir sites held at their fixed value (Dirichlet).  The
        symmetric positive-definite system is solved by Jacobi-preconditioned conjugate gradients
        (iterations in self.diff_its).  Full sites are 0 in the result (the transport step releases
        their cells to liquid neighbours first, see _diffuse), reservoir sites their fixed value.
        Nothing is modified."""
        c = np.array(self.Ns[s], dtype=float)
        liq = ~self.isfull
        res = self.res[s] & liq
        c[res] = self.res_N[s, res]
        if self.D[s] <= 0.0 or not tau > 0.0:
            return np.where(liq, c, 0.0)
        g = self._bond(tau * self.D[s] / self.lam ** 2)
        u = liq & ~res
        cres = np.where(res, c, 0.0)            # the known values of the reservoir sites
        gsum = g.sum(axis=0)
        b = np.where(u, c + (cres[self.nbr] * g).sum(axis=0), 0.0)   # (I - L) x = c, Dirichlet part to the rhs
        diag = np.where(u, 1.0 + gsum, 1.0)

        def apply(v):
            return np.where(u, (1.0 + gsum) * v - (v[self.nbr] * g).sum(axis=0), 0.0)   # (I - L) v, v = 0 outside u

        x = np.where(u, b / diag, 0.0)
        r = b - apply(x)
        bn = math.sqrt(float((b * b).sum()))
        its = 0
        if bn > 0.0:
            z = r / diag
            p = z.copy()
            rz = float((r * z).sum())
            for its in range(1, 20001):
                q = apply(p)
                pq = float((p * q).sum())
                if not pq > 0.0:
                    break
                alpha = rz / pq
                x += alpha * p
                r -= alpha * q
                if math.sqrt(float((r * r).sum())) <= 1e-10 * bn:
                    break
                z = r / diag
                rz_new = float((r * z).sum())
                p = z + (rz_new / rz) * p
                rz = rz_new
        self.diff_its = max(self.diff_its, its)
        return np.where(u, np.maximum(x, 0.0), np.where(res, c, 0.0))

    def _hop(self, s, a):
        """One hop of every cell of species s: each cell moves at most once, to one of the 6
        neighbours with the bond probabilities g = a * h (_bond).  Per site, the number of cells
        leaving in each direction in turn is drawn as a binomial, conditional on not having moved
        yet (the sequential conditional draw of _walk; the same as the C++ kernel) -- the cost
        scales with the number of sites, not of cells.  Bonds into full sites have g = 0: no cell
        enters one, and none gets a second draw."""
        g = self._bond(a)
        stay = np.rint(self.Ns[s]).astype(np.int64)
        out = np.zeros(self.ns)
        used = np.zeros(self.ns)
        for d in range(6):
            rest = 1.0 - used
            p = np.divide(g[d], rest, out=np.zeros_like(rest), where=rest > 0.0)
            nd = self.rng.binomial(stay, np.minimum(p, 1.0))
            stay -= nd
            used += g[d]
            out += np.bincount(self.nbr[d], weights=nd, minlength=self.ns)      # g = 0 into a full site: nothing to reject
        self.Ns[s] = stay + out

    def _diffuse(self, tau):
        """Transport step of transport="diffuse": Fickian diffusion over tau without the step
        restriction of the random walk (tau <= lambda^2 / (6 D)).  Per species:
        * reservoir sites get their fixed value;
        * cells sitting in a site that has become full leave for a liquid neighbour, as a hop would
          take them;
        * few hops per cell (6 tau D f_max / lambda^2 <= HOP_MAX, no reservoir; f_max the largest
          transport factor of a liquid site): the explicit hops of the random walk, sub-cycled --
          the exact stochastic dynamics, at no cost in step number;
        * otherwise one implicit step of the diffusion equation (diffuse_field), and the mean field
          is resampled by a multinomial draw over the sites: cell counts stay integers and the total
          is conserved up to the unbiased rounding.
        Accuracy and fluctuations of the implicit branch (ARCHITECTURE.md, section 6):
        * backward Euler is first order in time: a mode of rate u = D |mu| / lambda^2 decays by
          1 /(1 + u tau) per step instead of exp(-u tau); keep u tau <~ 0.3 for the largest scale of
          interest (< 4 % per-step error), i.e. tau <~ 0.3 L^2 /(pi^2 D) -- far beyond the walk limit
          lambda^2 /(6 D), but still a bound.  For u tau >> 1 the step is stable and positive but
          leaves 1 /(1 + u tau) of the mode instead of ~ 0;
        * the resampling draws fresh Poisson counts at EVERY site, i.e. injects noise at all scales,
          where the random walk only renews the fluctuations within the diffusion length
          sqrt(2 D tau) of the step.  A mode slower than the step (u tau << 1) barely damps it, and
          its variance accumulates to 1 /(1 - d^2) times the single-step level, d = 1 /(1 + u tau).
          Per site the excess is (mean count / N) sum_k 1 /(1 - d_k^2): negligible in three
          dimensions with more than ~ 20 sites per direction (~ 1 % in the paper's section 3.1),
          significant in small 1D or 2D systems (tests/test_diffusion.py)."""
        self.diff_its, self.diff_hops = 0, 0
        for s in range(self.nspec):
            if self.D[s] <= 0.0 or not tau > 0.0:
                continue
            liq = ~self.isfull
            res = self.res[s] & liq
            self.Ns[s, res] = self.res_N[s, res]
            for x in np.nonzero(self.isfull & (self.Ns[s] > 0.5))[0]:
                nb = self.nbr[:, x]
                nb = nb[~self.isfull[nb]]
                n = int(round(float(self.Ns[s, x])))
                if nb.size == 0 or n <= 0:
                    continue
                self.Ns[s, x] = 0.0
                np.add.at(self.Ns[s], nb, self.rng.multinomial(n, np.full(nb.size, 1.0 / nb.size)))
            a0 = tau * self.D[s] / self.lam ** 2
            fmax = 1.0 if self.fac is None else float(self.fac[liq].max()) if liq.any() else 1.0
            if not res.any() and 6.0 * a0 * fmax <= self.HOP_MAX:
                m = max(1, int(math.ceil(6.0 * a0 * fmax)))
                for _ in range(m):
                    self._hop(s, a0 / m)
                self.diff_hops = max(self.diff_hops, m)
                continue
            x = self.diffuse_field(s, tau)
            u = liq & ~res
            tot = float(x[u].sum())
            n = int(math.floor(tot) + (self.rng.random() < tot - math.floor(tot)))
            self.Ns[s] = 0.0
            self.Ns[s, res] = self.res_N[s, res]
            if n > 0:
                self.Ns[s, u] = self.rng.multinomial(n, x[u] / tot)

    # ------------------------------------------------------------------ propensities
    def _nuc_mask(self, r):
        nuc, p = r.nuc, r.phase
        m = (~self.isfull) & (self.Np[p] == 0)
        if nuc.mode == "homo":                       # a liquid site: without any solid at all
            m &= sum(self.Np[q] for q in range(self.nphase)) <= 1e-9
        if nuc.mode == "hetero":
            on = np.zeros(self.ns, dtype=bool)
            for q in (nuc.phases or [q for q in range(self.nphase) if q != p]):
                on |= self.Np[q] > 0
            m &= on[self.nbr].any(axis=0)
        return m

    def _all_rho(self):
        rhos, masks = [], []
        for j, is_nuc in self._channels():
            r = self.rxns[j]
            if is_nuc:
                nuc = r.nuc
                mask = self._nuc_mask(r)
                idx = np.nonzero(mask)[0]
                rho = np.zeros(self.ns)
                Keq = self.KeqT[j]
                if idx.size and Keq is not None:
                    lnK = -math.log(Keq)
                    f = np.full(idx.size, self.xi ** (r.order - 1))
                    for s, nu in r.reactants.items():
                        a = self.gamma[s] * self.xi * self.Ns[s, idx]
                        with np.errstate(divide="ignore", invalid="ignore"):
                            lnK = lnK + nu * np.log(a)
                        f *= self._ff(self.Ns[s, idx], nu)
                    lnK = np.where(np.isfinite(lnK), lnK, -np.inf)
                    barrier = nuc.q if nuc.i0 > 0.0 else nuc.W_tilde
                    if barrier > 0.0:
                        with np.errstate(over="ignore", invalid="ignore"):
                            fac = np.where(lnK > 0, np.exp(-barrier / (self.T ** 3 * lnK ** 2)), 0.0)
                    else:
                        fac = (lnK > 0).astype(float)
                    if nuc.i0 > 0.0:                    # classical nucleation theory (Bullard 2015, Eqs. 9-12)
                        rho[idx] = nuc.i0 * self.lam ** (3.0 if nuc.mode == "homo" else 2.0) * fac
                    else:
                        rho[idx] = nuc.k0 * fac * f
            elif r.kind == HOMO:
                if r.instant:                           # kept at equilibrium (uniform mode): never stepped
                    mask, rho = np.zeros(self.ns, bool), np.zeros(self.ns)
                else:
                    mask = ~self.isfull
                    rho = np.full(self.ns, self.kT[j] * self.xi ** (r.order - 1))
                    for s, nu in r.reactants.items():
                        rho *= self.gamma[s] ** nu * self._ff(self.Ns[s], nu)
            elif r.kind == DISS:
                if self._uniform() and self._paired[j]:
                    mask, rho = np.zeros(self.ns, bool), np.zeros(self.ns)     # integrated with its pair
                else:
                    mask = self.iface[r.phase]
                    if r.affinity is not None or r.blocking:
                        # site dependent: affinity law x opacity model (uniform mode: these bound tau,
                        # the dissolution itself is integrated in _apply_uniform)
                        idx = np.nonzero(mask)[0]
                        rho = np.zeros(self.ns)
                        rho[idx] = self.kT[j] / (self.xi * self.lam) * self._diss_factor(j, idx)
                    elif r.diss_modifier > 0:
                        idx = np.nonzero(mask)[0]
                        rho = np.zeros(self.ns)
                        q = r.layer_phase if r.layer_phase >= 0 else next(iter(r.solid_products))
                        phi = self.Np[q] / self.Nfull[q]
                        phi_layer = (phi + phi[self.nbr].sum(axis=0)) / 7.0      # the site and its neighbours
                        rho[idx] = self.kT[j] / (self.xi * self.lam) * r.diss_modifier / (r.diss_modifier + phi_layer[idx])
                    else:
                        rho = np.full(self.ns, self.kT[j] / (self.xi * self.lam))
            else:  # PREC
                if not is_nuc and self._uniform():
                    mask, rho = np.zeros(self.ns, bool), np.zeros(self.ns)     # exact allocation, no bound
                else:
                    idx, src = self._src(r.phase)[:2]
                    rho = np.zeros(self.ns)
                    f = np.full(idx.size, self.kT[j] * self.xi ** (r.order - 1) / self.lam)
                    for s, nu in r.reactants.items():
                        f *= self.gamma[s] ** nu * self._ff(self.Ns[s, src], nu)
                    rho[idx] = f
                    mask = np.zeros(self.ns, dtype=bool)
                    mask[idx] = True
            rhos.append(rho)
            masks.append(mask)
        return rhos, masks

    def _pay(self, r, sites, cnt):
        """Remove cnt events' worth of reactant cells from `sites` (duplicates allowed)."""
        for s, nu in r.reactants.items():
            np.subtract.at(self.Ns[s], sites, cnt * nu)
        neg = self.Ns < 0
        if neg.any():
            self.overdraft += int(-self.Ns[neg].sum())
            self.Ns[neg] = 0.0

    def _stoch_round(self, x):
        """Fractional stoichiometry: floor + Bernoulli(fraction), elementwise."""
        x = np.asarray(x, dtype=float)
        return np.floor(x) + (self.rng.random(x.size) < (x - np.floor(x)))

    def _place_solid(self, q, sites, n):
        """Put n[q] cells of phase q at the sites, in situ up to the site capacity; the excess
        grows outward into a random neighbour with room; what still does not fit is lost
        (counted in self.lost_solid)."""
        fill = sum(self.Np[p] / self.Nfull[p] for p in range(self.nphase))
        room = np.floor((1.0 - fill[sites]) * self.Nfull[q] + 1e-9).astype(np.int64)
        inside = np.minimum(n, np.maximum(room, 0))
        np.add.at(self.Np[q], sites, inside)
        excess = n - inside
        passes = 0
        while (excess > 0).any() and passes < 64:      # outward, one cell per site per pass
            sel = np.nonzero(excess > 0)[0]
            x = sites[sel]
            nb = self.nbr[:, x]                                   # [6, m]
            fill_nb = sum(self.Np[p][nb] / self.Nfull[p] for p in range(self.nphase))
            ok = fill_nb < 1.0 - 1e-9
            n_ok = ok.sum(axis=0)
            dead = n_ok == 0
            excess[sel[dead]] = 0
            self.lost_solid += int(dead.sum())
            if (n_ok > 0).any():
                x_ok, ok_ok, n_ok_ok = x[n_ok > 0], ok[:, n_ok > 0], n_ok[n_ok > 0]
                d = (ok_ok.cumsum(axis=0) > self.rng.integers(0, n_ok_ok)[None, :]).argmax(axis=0)
                np.add.at(self.Np[q], self.nbr[d, x_ok], 1)
                excess[sel[n_ok > 0]] -= 1
            self._flags()
            passes += 1
        self.lost_solid += int(excess.sum())

    def _room(self, phase, sites):
        """Cells of `phase` that still fit at the sites: up to the packing fraction and the free volume
        of the whole site."""
        fill = sum(self.Np[p][sites] / self.Nfull[p] for p in range(self.nphase))
        return np.floor(np.maximum(0.0, np.minimum(self.pack[phase] * self.Nfull[phase] - self.Np[phase, sites],
                                                    (1.0 - fill) * self.Nfull[phase])) + 1e-9).astype(np.int64)

    def _grow(self, r, idx, src, cnt):
        """Precipitation of cnt cells at the growth sites idx, never more than their capacity
        (_targets): thicken the site up to the room of the whole site; what does not fit goes to the
        site src chosen for it (itself while it has room, else the neighbour with the most room) while
        it has room, then to a neighbour of the site chosen with a probability proportional to
        its room (equal rooms: the uniform random choice of Bullard 2007); what no neighbour can hold
        is NOT executed: its reactants stay in solution (nothing is lost).  Reactants are paid for the
        cells placed, by the totals (uniform mode) or at site src (per-site modes).  Returns the
        number of cells placed at each site (same algorithm as core.hpp grow)."""
        ph = r.phase
        room = self._room(ph, idx)
        inside = np.minimum(cnt, np.maximum(room, 0))
        left = cnt - inside
        np.add.at(self.Np[ph], idx, inside)          # thicken the site itself ...
        for i in np.nonzero(left > 0)[0]:            # ... what does not fit grows outward, site by site,
            x, s, l = int(idx[i]), int(src[i]), int(left[i])   # the rooms taken live (as core.hpp)
            if s >= 0 and s != x:
                put = min(l, int(self._room(ph, np.array([s]))[0]))
                self.Np[ph, s] += put                # ... into the site chosen for it ...
                l -= put
            while l > 0:                             # ... then into a neighbour of the site with room,
                nb = self.nbr[:, x]                  # chosen with a probability proportional to its room
                rm = self._room(ph, nb)
                tot = int(rm.sum())
                if tot <= 0:
                    break                            # no room anywhere: not executed
                y = int(nb[min(int(np.searchsorted(np.cumsum(rm), self.rng.random() * tot)), 5)])
                put = min(l, int(self._room(ph, np.array([y]))[0]))
                self.Np[ph, y] += put
                l -= put
            left[i] = l
        placed = cnt - left
        if self._uniform():                          # mean mode: solutes are settled through the totals
            for sp, nu in r.reactants.items():
                self.Ns[sp, ~self.isfull] -= float((placed * nu).sum()) / max(self.n_liq, 1)
        else:
            self._pay(r, src, placed)
        return placed

    def _apply(self, j, is_nuc, rho, mask, tau):
        """Explicit channel step: per-site modes every channel in turn; uniform mode only the
        dissolution channels without a precipitation partner and the homogeneous reactions (the
        precipitation / nucleation channels go through _apply_uniform)."""
        r = self.rxns[j]
        uni = self._uniform()
        viol = False

        def settle(stoich, n):
            for s, nu in stoich.items():
                self.Ns[s, ~self.isfull] += n * nu / max(self.n_liq, 1)

        def thinned(r, cnt, p):
            """Uniform mode: a shortage of reactants means tau is too large only when the propensity
            demands more than one event per site (m-times regime) -> None (= roll back); otherwise
            exactly `avail` events are kept, chosen at random (a trace species)."""
            avail = min(int(math.floor(self.Ns[s].sum() / nu)) for s, nu in r.reactants.items())
            need = int(cnt.sum())
            if need <= avail:
                return cnt
            if (p > 1.0).any():
                return None
            new = np.zeros_like(cnt)
            if avail > 0:
                pick = self.rng.choice(need, size=avail, replace=False)        # positions in the event list
                new = np.bincount(np.searchsorted(np.cumsum(cnt), pick, side="right"), minlength=cnt.size)
            return new.astype(np.int64)

        def draw(mask_, rho_):
            idx = np.nonzero(mask_ & (rho_ > 0))[0]
            if idx.size == 0:
                return idx, None, None
            p = rho_[idx] * tau
            fl = np.floor(p)
            return idx, p, (fl + (self.rng.random(idx.size) < (p - fl))).astype(np.int64)

        if r.kind == HOMO:
            idx, p, cnt = draw(mask, rho)
            if cnt is None:
                return False
            if uni:
                cnt = thinned(r, cnt, p)
                if cnt is None:
                    return True
                settle(r.reactants, -int(cnt.sum()))
                settle(r.products, int(cnt.sum()))
                return False
            for s, nu in r.reactants.items():
                cap = np.floor(self.Ns[s, idx] / nu).astype(np.int64)
                viol |= bool(((cap < cnt) & (p > 1.0)).any())
                cnt = np.minimum(cnt, cap)
            self._pay(r, idx, cnt)
            for s, nu in r.products.items():
                np.add.at(self.Ns[s], idx, cnt * nu)
            return viol

        if is_nuc:                                    # per-site modes only
            idx, p, cnt = draw(mask, rho)
            if cnt is None:
                return False
            cnt = np.minimum(cnt, 1)                  # at most one nucleus per site and step
            for s, nu in r.reactants.items():
                cap = np.floor(self.Ns[s, idx] / nu).astype(np.int64)
                viol |= bool(((cap < cnt) & (p > 1.0)).any())
                cnt = np.minimum(cnt, cap)
            self._pay(r, idx, cnt)
            self.Np[r.phase, idx] += cnt
            self.nucleation_events += int(cnt.sum())
            return viol

        if r.kind == PREC:                            # per-site modes only
            idx, src, capacity = self._src(r.phase)
            sel = rho[idx] > 0
            idx, src, capacity = idx[sel], src[sel], capacity[sel]
            if idx.size == 0:
                return False
            p = rho[idx] * tau
            fl = np.floor(p)
            cnt = (fl + (self.rng.random(idx.size) < (p - fl))).astype(np.int64)
            cap = capacity                             # never more than the site and its target can hold
            for s, nu in r.reactants.items():
                cap = np.minimum(cap, np.floor(self.Ns[s, src] / nu).astype(np.int64))
            viol |= bool(((cap < cnt) & (p > 1.0)).any())
            cnt = np.minimum(cnt, cap)
            self._grow(r, idx, src, cnt)
            return viol

        # DISS
        idx, p, cnt = draw(mask, rho)
        if cnt is None:
            return False
        ph = r.phase
        rem = np.minimum(cnt, np.floor(self.Np[ph, idx]))             # cells actually dissolved
        last = (cnt > 0) & (self.Np[ph, idx] < 1.0)                    # sub-cell remainder goes with the
        rem = np.where(last, self.Np[ph, idx], rem)                    # last event (else the site would
        self.Np[ph, idx] = np.where(last, 0.0, self.Np[ph, idx] - rem)  # block the interface for ever)
        cnt = np.where(rem > 0, np.maximum(cnt, 1), 0).astype(np.int64)
        for s, nu in r.products.items():
            n = self._stoch_round(rem * nu)
            if uni:                                   # mean mode: solutes are settled through the totals
                self.Ns[s, ~self.isfull] += n.sum() / max(self.n_liq, 1)
            else:
                self.Ns[s, idx] += n
        for q, nu in r.solid_products.items():
            self._place_solid(q, idx, self._stoch_round(rem * nu))
        return viol

    def _dissolve_events(self, r, events):
        """Net dissolution of a precipitation pair: `events` solid cells over its interface sites,
        releasing the pair's solutes (the reactants of the precipitation reaction)."""
        sites = np.nonzero(self.iface[r.phase])[0]
        if sites.size == 0 or events <= 0.0:
            return
        cnt = self._stoch_round(np.full(sites.size, events / sites.size)).astype(np.int64)
        have = self.Np[r.phase, sites]
        last = (cnt > 0) & (have < 1.0)                     # a sub-cell remainder dissolves whole
        rem = np.where(last, have, np.minimum(cnt, np.floor(have)))
        self.Np[r.phase, sites] = np.where(last, 0.0, have - rem)
        sel = rem > 0
        for sp, nu in r.reactants.items():
            n = self._stoch_round(rem[sel] * nu)
            self.Ns[sp, ~self.isfull] += n.sum() / max(self.n_liq, 1)

    def _apportion(self, ev, cap, r):
        """Uniform mode: `ev` (real) growth events of reaction r over the growth sites, as integer
        counts.  The total is stochastically rounded (unbiased: a fraction of an event per step must
        not vanish; independent Bernoulli draws per site would overshoot a trace inventory by a cell
        now and then, and rounding the total to the nearest integer would drop every step with fewer
        than half an event -- ettringite at tau_max = 0.02 s) and capped at what the reactants allow.
        It is shared out in equal shares (every site that holds the phase has the full rate), each
        site taking at most `cap` (what fits there and at the site chosen to receive its
        precipitation, _targets); what the saturated sites cannot take is shared out again among the
        others, and what nobody can hold is not executed at all: its reactants stay in solution.
        (The excess used to go to random neighbours with ANY room: a nucleus in a site 99.9 % full
        handed a few cells to each nearly full lateral neighbour and turned them into growth sites --
        a fog of CH over the whole surface -- and before that it was lost.)"""
        avail = min(float(self.Ns[s].sum()) / nu for s, nu in r.reactants.items())
        fl = math.floor(ev)
        total = int(min(fl + (self.rng.random() < ev - fl), math.floor(max(avail, 0.0))))
        got = np.zeros(cap.size, dtype=np.int64)
        for _ in range(64):                          # as core.hpp
            act = np.nonzero(got < cap)[0]
            if act.size == 0 or total <= 0:
                break
            share, extra = divmod(total, act.size)
            inc = np.full(act.size, share, dtype=np.int64)
            if extra:
                inc[self.rng.choice(act.size, size=extra, replace=False)] += 1
            inc = np.minimum(inc, cap[act] - got[act])
            got[act] += inc
            moved = int(inc.sum())
            total -= moved
            if moved == 0:
                break
        return got

    def _apply_uniform(self, tau, rn0):
        """Uniform mode, precipitation / nucleation channels (the same algorithm as
        Engine::apply_uniform in core.hpp).  The explicit scheme is stiff whenever a reactant is
        consumed to exhaustion within a step -- a trace species (silicate) or a fast dissolution /
        precipitation pair (CH): tau would have to resolve seconds while the hydration runs for
        hours, and the solution would alternate between a dissolution step and a precipitation
        step.  Every channel is therefore allocated JOINTLY, per limiting reactant, by integrating
        a small ODE over the step: exact for a demand that is first order in the reactant with a
        constant source, monotone and stable for any order and stiffness.  A dissolution /
        precipitation pair is one net channel (a site never dissolves and precipitates in the same
        step), so the pair relaxes to its equilibrium exactly.  rn0: nucleation propensity of
        channel j at the start of the step.

        The demand of a precipitation channel is evaluated by exact mass action at the composition
        where each of its other reactants has been consumed in its stoichiometric proportion to the
        limiting reactant (see demand).  The end members of a solid solution (chemistry.Growth,
        Bullard 2018, Eq. 10) form ONE group: their common driving force is the total saturation
        beta_Tot = sum of the saturation indices of the end members and the share of end member k is
        beta_k / beta_Tot; the demand is then a signed net rate (beta_Tot < 1: dissolution).  Near
        saturation a cubic law has a demand that vanishes with an order in g that diverges; the
        matched power law is therefore evaluated as gh = g (1 + y)^(-1/(ne - 1)), y = (ne - 1) X / g,
        which never forms g^(1 - ne).

        Dissolution by an affinity law is a SOURCE of the group that consumes its products (the
        solutes are released after the integration).  Its rate is frozen over the step, but at the
        QUASI-STEADY composition of the step rather than at the step-start composition: the
        events E of the step obey E = R tau g(end of step) and are found by bisection on the
        monotone residual.  The map "step-start composition -> step-end composition" has gain
        -1.5 here (g ~ Si^-1.5 while the precipitation is first order in Si), so the step-start
        evaluation is a period-two sawtooth of the trace reactant whose time average depends on
        p_max (with p_max = 1 the silicate swings between 2 and 25 uM and the CH nucleation is
        delayed from 1.2 h to 4.7 h).  Without a sink the same implicit relation keeps a long step
        from overshooting the apparent saturation.  The solid is removed as soon as E is fixed
        (growth sees the room it makes) and the solutes are released before the growth is applied."""
        rx = self.rxns
        tot0 = self.Ns.sum(axis=1).copy()             # inventory at the start of the phase
        nbar = lambda tot: tot / max(self.n_liq, 1)   # the live count: dissolution can make sites liquid

        def rho_u(j, nb):                             # elementary precipitation propensity from cell means (Nbar^nu)
            r = rx[j]
            f = self.kT[j] * self.xi ** (r.order - 1) / self.lam
            for s, nu in r.reactants.items():
                f *= self.gamma[s] ** nu * nb[s] ** nu
            return f

        def beta_u(j, nb):                            # saturation index of a PREC reaction at cell means
            b = 1.0
            for s, nu in rx[j].reactants.items():
                b *= (self.gamma[s] * self.xi * nb[s]) ** nu
            return b / self.KeqT[j]

        def demand_u(j, nb):                          # signed demand (events over the step) of a growth channel
            r = rx[j]
            if r.growth is None:                      # elementary: over its own growth sites
                return rho_u(j, nb) * tau * self._src(r.phase)[0].size
            bt = sum(beta_u(m, nb) for m in r.growth.members)       # solid solution: the whole group, before the share
            return self._gk[j] * tau * self._ss_sites(tuple(rx[m].phase for m in r.growth.members))[0] * (bt - 1.0) ** r.growth.power

        # Dissolution by an affinity law: R = base rate (events / s at affinity factor 1) = k/(xi lam)
        # times the opacity factor summed over the interface sites, w = its distribution over them.
        dis = []
        for j, r in enumerate(rx):
            if r.kind != DISS or r.affinity is None:
                continue
            idx = np.nonzero(self.iface[r.phase])[0]
            w = self._blocking_factor(r, idx) if idx.size else np.zeros(0)
            dis.append(dict(j=j, idx=idx, w=w / w.sum() if idx.size else w,
                            R=self.kT[j] / (self.xi * self.lam) * float(w.sum()),
                            E=0.0, rel=np.zeros(self.nspec), done=False, released=False))

        def finalize(d, E):
            """E events of channel d: the solid goes now, weighted by w; the solutes are released after
            the integration (d["rel"])."""
            r, idx = rx[d["j"]], d["idx"]
            d["E"], d["done"] = E, True
            moved = False
            if E > 0.0 and idx.size:
                cnt = self._stoch_round(E * d["w"]).astype(np.int64)
                have = self.Np[r.phase, idx]
                last = (cnt > 0) & (have < 1.0)             # a sub-cell remainder dissolves whole
                rem = np.where(last, have, np.minimum(cnt, np.floor(have)))
                self.Np[r.phase, idx] = np.where(last, 0.0, have - rem)
                sel = rem > 0
                for s, nu in r.products.items():
                    d["rel"][s] = float(self._stoch_round(rem[sel] * nu).sum())
                moved = bool(sel.any())
            return moved

        dems = []
        for j, r in enumerate(rx):
            if r.kind != PREC:
                continue
            if r.growth is not None:                  # end member of a solid solution: one growth-site set for all
                n_ss = self._ss_sites(tuple(rx[m].phase for m in r.growth.members))[0]
                if n_ss > 0:
                    dems.append(dict(j=j, nuc=False, D0=demand_u(j, nbar(tot0)),
                                     Dl=demand_u(j, nbar(self.Ns.sum(axis=1))), Dd=0.0, n=n_ss))
            else:
                idx = self._src(r.phase)[0]
                jd = self._diss_of[j]
                Dd = self.kT[jd] / (self.xi * self.lam) * tau * int(self.iface[r.phase].sum()) if jd >= 0 else 0.0
                if idx.size or Dd > 0.0:
                    dems.append(dict(j=j, nuc=False, D0=rho_u(j, nbar(tot0)) * tau * idx.size,
                                     Dl=rho_u(j, nbar(self.Ns.sum(axis=1))) * tau * idx.size, Dd=Dd, n=idx.size))
            if r.nuc is not None and rn0.get(j, 0.0) * tau * self.ns >= 1e-4:   # fewer than 1e-4 nuclei expected even if
                nn = int(self._nuc_mask(r).sum())                      # every site were eligible: no scan, no channel
                if nn:
                    dems.append(dict(j=j, nuc=True, D0=rn0[j] * tau * nn, Dl=rn0[j] * tau * nn, Dd=0.0, n=nn))
        tot = self.Ns.sum(axis=1)
        for d in dems:                                # limiting reactant: largest relative demand
            r = rx[d["j"]]
            best, d["s"] = -1.0, -1
            for s, nu in r.reactants.items():
                if tot0[s] > 0.0:
                    x = nu * abs(d["D0"]) / tot0[s]   # (a net dissolution is a source: its size only)
                elif tot[s] > 0.0:
                    x = nu * abs(d["Dl"]) / tot[s]
                else:
                    x = math.inf if d["Dl"] > 0.0 else 0.0
                if x > best:
                    best, d["s"] = x, s
            d["x"] = best
        for d in dems:                                # the end members of a solid solution are integrated
            g = rx[d["j"]].growth                     # together: the limiting reactant of the most limiting one
            if g is None or d["nuc"]:
                continue
            mem_ss = [e for e in dems if rx[e["j"]].growth is g]
            top = max(mem_ss, key=lambda e: e["x"])
            for e in mem_ss:
                e["s"] = top["s"]
        order = sorted(range(len(dems)), key=lambda k: -dems[k]["x"])
        done = [False] * len(dems)
        for ii in order:                              # groups = limiting reactant, most limiting first
            if done[ii]:
                continue
            s = dems[ii]["s"]
            mem = [k for k in order if not done[k] and dems[k]["s"] == s]
            for k in mem:
                done[k] = True
            # demands (events): precipitation at the live state, except nucleation whose step-start
            # propensity is bounded by p_nuc of the eligible sites (it must not monopolise the
            # reactant); the expected dissolution of the partner of a pair; the coefficient of s and
            # the order of every channel of the group
            def pn_of(k):
                pn = getattr(rx[dems[k]["j"]].nuc, "p_nuc", 0.0)
                return pn if pn > 0.0 else (self.p_nuc if self.p_nuc > 0.0 else self.p_max)
            Dd = np.array([dems[k]["Dd"] for k in mem])
            nu = np.array([rx[dems[k]["j"]].reactants.get(s, 0) for k in mem], dtype=float)   # nu_k(s)
            # demands at the live state (per-site means nb; s floored to A below; absent reactants in
            # their stoichiometric proportion to s -- see demand)
            nb = nbar(self.Ns.sum(axis=1))
            feed = [d for d in dis if not d["done"] and s in rx[d["j"]].products]
            e0 = 0.0                                   # first guess of the dissolution that feeds s
            for d in feed:
                d["E"] = d["R"] * tau * self._aff_g(d["j"])
                e0 += rx[d["j"]].products[s] * d["E"]
            A = max(float(nb[s]) * self.n_liq, 0.02 * e0, 1e-9)   # inventory, floored: an empty inventory
            nb[s] = A / max(self.n_liq, 1)                                     # with a source would else need 1e6 sub-steps;
                                                                   # the cap in _apportion keeps the books exact
            D = np.zeros(len(mem))
            for a, k in enumerate(mem):              # nucleation demands: capped at the start
                if dems[k]["nuc"]:
                    D[a] = min(dems[k]["D0"], pn_of(k) * dems[k]["n"])
            chans = [(dems[k]["j"], rx[dems[k]["j"]], dems[k]["n"], dems[k]["nuc"]) for k in mem]

            def covar(j, g, nb_g):
                """Cell means where each reactant of the PREC reaction j has been consumed in its
                stoichiometric proportion to s, and d ln(beta_j)/dg there."""
                r = rx[j]
                nu_s = float(r.reactants.get(s, 0))
                nbk = nb_g.copy()
                dl = 0.0
                if nu_s > 0.0:
                    dl = nu_s / g                           # d ln(beta_j) / dg
                    for q, nuq in r.reactants.items():
                        if q == s:
                            continue
                        ratio = nuq / nu_s
                        nq = ratio * g * nb[s] if nb[q] <= 0.0 else nb[q] - ratio * (1.0 - g) * nb[s]
                        nbk[q] = max(nq, 0.0)
                        if nq > 0.0:
                            dl += nuq * ratio * nb[s] / nq
                return nbk, dl

            def demand(g):
                """(P, dP/dg): the demand of the group on s over the step if a fraction g of it were left.
                A precipitation channel is evaluated by exact mass action at the composition where each
                of its other reactants has been consumed in its stoichiometric proportion to s,
                N_q = N_q0 - (nu_q / nu_s) (1 - g) N_s0 -- a reactant that is absent from the solution
                exists only in that proportion, N_q = (nu_q / nu_s) g N_s0.  That is the power
                g^(sum of nu) when the reactants of a pair really track each other (CH in water: the
                relaxation to K is exact) and first order in g when the others are abundant (silicate
                limiting a C-S-H); taking the total order always, a C-S-H would seem to stop while
                silicate is still there.  The end members of a solid solution share the driving force
                (beta_Tot - 1)^power, each with its share beta_k / beta_Tot.  A nucleation channel:
                nu(s) times its capped demand, first order in g."""
                P = np.zeros(len(mem))
                P1 = np.zeros(len(mem))
                nb_g = nb.copy()
                nb_g[s] = nb[s] * g
                ss = None                             # (beta_m, d ln beta_m / dg) of a solid solution, per end member
                for a, (j, r, n_site, is_nuc) in enumerate(chans):
                    if (is_nuc and D[a] <= 0.0) or g <= 0.0:
                        continue
                    nu_s = nu[a]
                    if is_nuc:                                     # its capped demand, first order in s
                        P[a], P1[a] = nu_s * D[a] * g, nu_s * D[a]
                        continue
                    if r.growth is not None:
                        if ss is None:
                            ss = []
                            for m in r.growth.members:
                                nbm, lm = covar(m, g, nb_g)
                                ss.append((beta_u(m, nbm), lm))
                        bt, dbt = sum(b for b, _ in ss), sum(b * l for b, l in ss)
                        bk, lk = ss[r.growth.members.index(j)]
                        if bt > 0.0:
                            share = bk / bt
                            p = r.growth.power
                            base = nu_s * self._gk[j] * tau * n_site
                            d1, d2 = (bt - 1.0) ** (p - 1), (bt - 1.0) ** p
                            P[a] = base * d2 * share
                            P1[a] = base * (p * d1 * dbt * share + d2 * (lk * share - share * dbt / bt))
                        continue
                    nbk, dl = covar(j, g, nb_g)
                    rho = rho_u(j, nbk) * tau * n_site
                    P[a], P1[a] = nu_s * rho, nu_s * rho * dl
                return P, P1

            def integrate(rel_src):
                """Integrate the group over the step (Engine::apply_uniform): g = fraction of s left,
                xi_k = events of channel k, Dd_k = expected dissolution of the partner of a pair (a
                source the pair precipitates back at equilibrium), rel_src = release of s:
                    d xi_k/dt = rho_k(g),   d g/dt = -(sum_k nu_k rho_k(g) - sum_k nu_k Dd_k - rel_src) / (A tau).
                rho_k(g) comes from demand().  A demand that is (nearly) first order in g is solved
                exactly over the whole step, source included, whatever the stiffness -- the trace
                reactant limiting a C-S-H, a CH pair relaxing to K.  Any other demand is integrated by
                the two-stage L-stable SDIRK scheme (gamma = 1 - 1/sqrt 2, stiffly accurate, second
                order), each stage by Newton with the analytic slope: the relaxation of a trace reactant
                to its quasi-steady value is then handled however large d ln P / d ln g is (a cubic
                growth law near saturation: ~ 9 beta / (beta - 1) ~ 40).  The matched power law De g^ne
                used before follows only the start of a sub-step and under-integrated such a demand by
                tens of per cent, which left the steady state at a higher concentration.  The events
                follow from the stage values of every channel, rescaled to the balance of s of the
                sub-step; the sub-steps resolve the source-driven change (5 % of the inventory)."""
                xi = np.zeros(len(mem))
                if A <= 0.0:
                    return xi, 0.0
                src = (float(nu @ Dd) + rel_src) / (A * tau)
                P, P1 = demand(1.0)
                Pt0 = float(P.sum())
                linear = Pt0 > 0.0 and abs(float(P1.sum()) / Pt0 - 1.0) < 0.02     # g P1/P at g = 1
                M = 1 if linear else int(min(1e6, max(8, math.ceil(20.0 * abs(src) * tau))))
                h = tau / M
                g = 1.0
                if M == 1 and Pt0 > 0.0:                           # (nearly) first order in g: exact with the
                    ne = max(g * float(P1.sum()) / Pt0, 1.0)      # source, whatever the stiffness -- a trace
                    De = Pt0 / g ** ne                            # reactant limiting a C-S-H, a CH pair relaxing to K
                    x = De * h / (A * tau)                       # g(t) = g e^-x + (src/k)(1 - e^-x), k = De/(A tau),
                    if x < 1e-4:                                 # written without g_qs = src/k: that is 1e200 (or
                        phi = 1.0 - 0.5 * x + x * x / 6.0       # inf) for a nucleation rate just below its cliff,
                        psi = 0.5 - x / 6.0 + x * x / 24.0      # and the overflowed form gave inf x 0 = nan
                    else:
                        phi = -math.expm1(-x) / x              # (1 - e^-x) / x
                        psi = (1.0 - phi) / x                   # (x - 1 + e^-x) / x^2
                    xi += P / (nu * g) * h * (g * phi + src * h * psi) / tau        # int g dt over the step
                    g = g * math.exp(-x) + src * h * phi
                    return xi, g
                gam = 1.0 - math.sqrt(0.5)                       # SDIRK: G1 = g + gam h F(G1); g+ = G2 = g + (1-gam) h F(G1) + gam h F(G2)
                inv = 1.0 / (A * tau)

                def F(gv):                                        # the channel demands at gv, F(gv) = src - Pt / (A tau), F'
                    P, P1 = demand(gv)
                    return P, src - float(P.sum()) * inv, -float(P1.sum()) * inv

                for _ in range(M):
                    P, f, df = F(g)
                    G = g
                    for _ in range(12):                           # stage 1 by Newton
                        step = (G - g - gam * h * f) / (1.0 - gam * h * df)
                        if G - step < 0.0:
                            step = 0.5 * G                        # never below an empty inventory
                        G -= step
                        if abs(step) <= 1e-10 * max(1.0, abs(G)):
                            break
                        P, f, df = F(G)
                    Pa, f, df = F(G)
                    fa = f
                    H = G
                    for _ in range(12):                           # stage 2 by Newton, from the first stage
                        step = (H - g - (1.0 - gam) * h * fa - gam * h * f) / (1.0 - gam * h * df)
                        if H - step < 0.0:
                            step = 0.5 * H
                        H -= step
                        if abs(step) <= 1e-10 * max(1.0, abs(H)):
                            break
                        P, f, df = F(H)
                    Pb = F(H)[0]
                    inc = h * ((1.0 - gam) * Pa + gam * Pb) / (nu * tau)       # int rho_k dt / tau from the stages ...
                    got, target = float(nu @ inc), A * (src * h - (H - g))           # ... brought to the balance of the
                    if got * target > 0.0:                                     # sub-step: s consumed = source - change
                        inc *= target / got
                    xi += inc
                    g = H
                return xi, g

            # Dissolution by an affinity law whose product s is the limiting reactant of this group:
            # E = R tau g at the quasi-steady composition of the step.  The residual E - R tau g(end
            # of step) is monotone in E, so it is solved by bisection (a damped iteration is not
            # reliable: with no source the ODE takes the inventory to zero, where g = 1).  Then the
            # solid is realized and the realized amount is the source of the final integration.
            feed = [d for d in dis if not d["done"] and s in rx[d["j"]].products]
            if feed:
                e_max = sum(d["R"] * tau for d in feed)           # at affinity factor 1

                def residual(lam):
                    """lam * e_max - the dissolution that the end-of-step state would give."""
                    src_e = 0.0
                    for d in feed:
                        d["E"] = lam * d["R"] * tau
                        src_e += rx[d["j"]].products[s] * d["E"]
                    _, g_end = integrate(src_e)
                    nb_end = nbar(self.Ns.sum(axis=1))
                    nb_end[s] = A * g_end / max(self.n_liq, 1)
                    for d in feed:
                        for q, nuq in rx[d["j"]].products.items():
                            if q != s:
                                nb_end[q] += nuq * d["E"] / max(self.n_liq, 1)
                    return lam * e_max - sum(d["R"] * tau * self._aff_g(d["j"], nb_end) for d in feed)

                # The root is near the affinity factor at the step-start composition (lam0): bracket it
                # there.  A bisection from [0, 1] spent most of its evaluations far above the root, where
                # the source is hundreds of times larger and the integration needs thousands of sub-steps.
                lam0 = sum(d["R"] * tau * self._aff_g(d["j"]) for d in feed) / e_max
                lo, hi = 0.0, min(1.0, max(8.0 * lam0, 1e-6))
                while hi < 1.0 and residual(hi) <= 0.0:      # the bracket must straddle the root (residual
                    lo, hi = hi, min(1.0, 8.0 * hi)          # is increasing); a non-finite value stops it
                for _ in range(60):                  # tolerance on E itself (e_max = R tau is millions of
                    mid = 0.5 * (lo + hi)            # events over a long step: a tolerance on lambda alone
                    res = residual(mid)              # would leave thousands of events of overshoot)
                    if not res <= 0.0:               # (a non-finite residual must not read as "dissolve more")
                        hi = mid
                    else:
                        lo = mid
                    if (hi - lo) * e_max <= max(1e-4 * lo * e_max, 0.01):
                        break
                if any([finalize(d, 0.5 * (lo + hi) * d["R"] * tau) for d in feed]):
                    self._flags()
                    self._src_cache = {}
            xi, g = integrate(sum(d["rel"][s] for d in dis))
            for d in dis:                             # the released solutes are available to the growth
                if d["done"] and not d["released"]:
                    for q in range(self.nspec):
                        if d["rel"][q]:
                            self.Ns[q, ~self.isfull] += d["rel"][q] / max(self.n_liq, 1)
                    d["released"] = True
            tot = self.Ns.sum(axis=1)
            for a, k in enumerate(mem):
                d = dems[k]
                d["ev"] = float(xi[a])
                if d["nuc"]:                                  # never above the (capped) expectation
                    d["ev"] = min(d["ev"], D[a])
                elif d["Dd"] > 0.0:
                    d["ev"] -= d["Dd"]                            # pair: net of its own dissolution
            for q in range(self.nspec):                # the OTHER reactants must not be over-consumed
                if q == s:                             # (s was integrated, dissolution sources included)
                    continue
                need = 0.0                             # net demand: growth minus what the dissolving
                for a, k in enumerate(mem):            # pairs of this group release first
                    nuq = rx[dems[k]["j"]].reactants.get(q, 0)
                    if dems[k]["ev"] > 0.0:
                        need += nuq * dems[k]["ev"]
                    elif not dems[k]["nuc"]:
                        need -= nuq * (-dems[k]["ev"])
                if need > tot[q] and need > 0.0:
                    f2 = max(tot[q], 0.0) / need
                    for k in mem:
                        if dems[k]["ev"] > 0.0:
                            dems[k]["ev"] *= f2
            for k in mem:                              # apply
                d = dems[k]
                r = rx[d["j"]]
                self._src_cache = {}                   # nuclei placed below change the growth sites
                if d["nuc"]:
                    if d["ev"] <= 0.0:
                        continue
                    sites = np.nonzero(self._nuc_mask(r))[0]
                    if sites.size == 0:
                        continue
                    hit = self.rng.random(sites.size) < min(d["ev"] / sites.size, 1.0)
                    xs = sites[hit]
                    for sp, nu_ in r.reactants.items():
                        self.Ns[sp, ~self.isfull] -= nu_ * xs.size / max(self.n_liq, 1)
                    self.Np[r.phase, xs] += 1.0
                    self.nucleation_events += int(xs.size)
                elif d["ev"] > 0.0:                    # growth
                    if r.growth is not None:           # solid solution: over the sites of ALL its end members
                        idx, src, cap = self._ss_sites(tuple(rx[m].phase for m in r.growth.members))[1][r.phase]
                    else:
                        idx, src, cap = self._src(r.phase)
                    if idx.size == 0:
                        continue
                    cnt = self._apportion(d["ev"], cap, r)   # equal shares, nobody beyond its capacity
                    sel = cnt > 0
                    self._grow(r, idx[sel], src[sel], cnt[sel])
                elif d["ev"] < 0.0:                    # net dissolution of the pair
                    self._dissolve_events(r, -d["ev"])
            tot = self.Ns.sum(axis=1)
        for d in dis:                                  # affinity dissolution without a sink: explicit
            if not d["done"]:
                finalize(d, d["R"] * tau * self._aff_g(d["j"]))
        if any(d["E"] > 0.0 for d in dis):
            self._flags()
            self._src_cache = {}
        for d in dis:                                  # solutes of a dissolution that no group consumed
            if not d["released"]:
                for s in range(self.nspec):
                    if d["rel"][s]:
                        self.Ns[s, ~self.isfull] += d["rel"][s] / max(self.n_liq, 1)
                d["released"] = True
        neg = self.Ns < 0.0                         # stochastic rounding may overshoot an exhausted reactant
        if neg.any():
            self.overdraft += int(-self.Ns[neg].sum())
            self.Ns[neg] = 0.0
        return False

    # ------------------------------------------------------------------ the time step
    def step(self, t_end, bisect_iters=11):
        """One time step.  tau0 makes every propensity of the current state give p <= p_max, but
        a step can move the system a long way (dissolution may push the solution to a
        supersaturation at which precipitation / nucleation propensities explode), so the step
        is checked after it has been applied -- no shortage of reactants in the m-times regime
        and every post-step propensity * tau <= p_max -- and, if it fails, the largest acceptable
        tau is found by bisection between 0 and tau0; every attempt replays the same random
        numbers and the state of the accepted attempt is restored."""
        self._flags()
        self._speciate()
        self._src_cache = {}
        if self.transport == "mix":
            self._layout()                                  # part of the snapshot
        uni = self._uniform()
        saved = (self.Ns.copy(), self.Np.copy(), self.rng.bit_generator.state,
                 self.nucleation_events, self.lost_solid)

        def restore(s):
            self.Ns[:] = s[0]
            self.Np[:] = s[1]
            self.rng.bit_generator.state = s[2]
            self.nucleation_events, self.lost_solid = s[3], s[4]
            self._src_cache = {}
            self._flags()

        def p_nuc_of(j):
            """Bound for nucleation channel j: per reaction, else the engine default, else p_max."""
            pn = getattr(self.rxns[j].nuc, "p_nuc", 0.0)
            return pn if pn > 0.0 else (self.p_nuc if self.p_nuc > 0.0 else self.p_max)

        def limits(rhos, masks, after_step=False):
            """(largest propensity of the channels bounded by p_max, largest rho_nuc / p_nuc of the
            nucleation channels, step-start nucleation propensity of each channel).  The nucleation
            ratio bounds tau in the per-site modes only: the uniform mode caps the number of nuclei
            per step instead (a huge rho_nuc would otherwise shrink tau to nothing while the
            supersaturation it should remove stays)."""
            rm, ratio, rn0 = 0.0, 0.0, {}
            for (j, is_nuc), rho_, m in zip(self._channels(), rhos, masks):
                if m.any():
                    if after_step and uni and self.rxns[j].affinity is not None:
                        continue        # integrated exactly within the step: its propensity may rise while
                                        # C-S-H spreads; the next step's tau follows it (12 replays a step otherwise)
                    v = float(rho_[m].max())
                    if is_nuc:
                        rn0[j] = v
                        ratio = max(ratio, v / p_nuc_of(j))
                    else:
                        rm = max(rm, v)
            # (nuc_tau: in uniform mode too, so that a nucleation burst is resolved in time rather than
            # decided within one step -- its propensity is frozen over a step while it may change by
            # orders of magnitude within one)
            return rm, (ratio if (not uni or self.nuc_tau) else 0.0), rn0

        def within(lm, tau_):
            return lm[0] * tau_ <= self.p_max * (1.0 + 1e-9) and lm[1] * tau_ <= 1.0 * (1.0 + 1e-9)

        def attempt(tau_):
            restore(saved)
            if self.transport == "walk":
                self._walk(tau_)
            elif self.transport == "diffuse":
                self._diffuse(tau_)
            self._speciate()
            rhos, masks = self._all_rho()
            lm = limits(rhos, masks)
            viol = False
            if uni:
                for k, (j, is_nuc) in enumerate(self._channels()):   # phase 1: unpaired DISS, HOMO
                    r = self.rxns[j]
                    if (is_nuc or r.kind == PREC or r.instant or (r.kind == DISS and self._paired[j])
                            or (r.kind == DISS and r.affinity is not None)):
                        continue
                    viol |= self._apply(j, False, rhos[k], masks[k], tau_)
                self._speciate()
                viol |= self._apply_uniform(tau_, lm[2])            # phase 2: PREC / NUC allocation
            else:
                for k, (j, is_nuc) in enumerate(self._channels()):
                    viol |= self._apply(j, is_nuc, rhos[k], masks[k], tau_)
            self._flags()
            self._src_cache = {}
            self._speciate()
            post = limits(*self._all_rho(), after_step=True)
            return (not viol and within(post, tau_)), post

        lm = limits(*self._all_rho())
        self.rho_max, self.rho_nuc = lm[0], lm[1]
        tau_c = min(self.p_max / lm[0] if lm[0] > 0 else math.inf, 1.0 / lm[1] if lm[1] > 0 else math.inf)
        tau0 = min(self.tau_t, tau_c, self.tau_max, t_end - self.t)
        if not tau0 > 0:
            return 0.0
        ok, post = attempt(tau0)
        if ok:
            tau_used = tau0
        else:
            lo, hi, acc = 0.0, tau0, None
            for _ in range(bisect_iters):
                tm = 0.5 * (lo + hi)
                ok, post = attempt(tm)
                if ok:
                    lo, acc = tm, (self.Ns.copy(), self.Np.copy(), self.rng.bit_generator.state,
                                   self.nucleation_events, self.lost_solid, post)
                else:
                    hi = tm
            if acc is None:                                # even the tiniest step fails: take it anyway
                ok, post = attempt(hi)
                tau_used = hi
            else:
                restore(acc)
                post = acc[5]
                tau_used = lo
        self.rho_max, self.rho_nuc = post[0], post[1]
        self.t += tau_used
        self.nsteps += 1
        self.tau = tau_used
        return tau_used

    def run(self, t_end, sample_every=1, max_steps=None):
        """Advance to t_end; returns a history dict of numpy arrays."""
        hist = {k: [] for k in ("t", "totals", "solid", "n_liq", "n_iface", "tau", "nuc")}

        def rec():
            hist["t"].append(self.t)
            hist["totals"].append(self.Ns.sum(axis=1).copy())
            hist["solid"].append(self.Np.sum(axis=1).copy())
            hist["n_liq"].append(self.n_liq)
            hist["n_iface"].append([int(m.sum()) for m in self.iface])
            hist["tau"].append(self.tau)
            hist["nuc"].append(self.nucleation_events)

        rec()
        while self.t < t_end - 1e-15:
            if max_steps is not None and self.nsteps >= max_steps:
                break
            if self.step(t_end) == 0.0:
                break
            if self.nsteps % sample_every == 0:
                rec()
        if hist["t"][-1] != self.t:
            rec()
        hist["n_iface"] = np.array(hist["n_iface"], dtype=np.int64).reshape(len(hist["t"]), self.nphase)
        return {k: np.asarray(v) for k, v in hist.items()}
