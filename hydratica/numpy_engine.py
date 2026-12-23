"""Pure-NumPy reference implementation of the HydratiCA time step (Bullard 2007).

One time step (operator splitting, synchronous update):
  1. complete mixing (layout) OR  random walk of every solute cell,
  2. reaction step: every (site, channel) propensity rho is converted to a probability
     p = rho * tau;  cnt = floor(p) + Bernoulli(p - floor(p))  events are executed
     (the "m-times" rule of the paper, so p may exceed 1).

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
                 seed=0, tau_max=math.inf, p_nuc=0.0):
        """tau_max: absolute cap on the time step.  Operator splitting is only first-order
        accurate for a fast reversible reaction: its fixed point carries an error ~ k_fast*tau,
        so tau_max should be << 1/k_fast of the fastest homogeneous reaction.
        p_nuc: bound on rho_nuc * tau (0: p_max) -- the fraction of eligible sites that may
        nucleate per step."""
        assert transport in ("mix", "walk") and mix_style in ("multinomial", "mean")
        self.lam = float(lam)
        self.nx, self.ny, self.nz, self.ns = nx, ny, nz, nx * ny * nz
        self.solutes, self.phases, self.rxns = list(solutes), list(phases), list(reactions)
        self.nspec, self.nphase, self.nrxn = len(solutes), len(phases), len(reactions)
        self.xi, self.T = float(xi), float(T)
        self.Nfull = np.array([max(1, int(round(1.0 / (xi * p.molar_volume)))) for p in self.phases], dtype=np.int64)
        self.pack = np.array([getattr(p, "packing", 1.0) for p in self.phases], dtype=float)
        self.D = np.array([s.D for s in self.solutes], dtype=float)
        self.z2 = [s.charge ** 2 for s in self.solutes]
        self.ka = [s.kielland_a for s in self.solutes]
        self.kT = np.array([r.k(T) for r in self.rxns], dtype=float)
        self.KeqT = [r.K(T) for r in self.rxns]
        self.transport, self.mix_style, self.p_max, self.tau_max = transport, mix_style, float(p_max), float(tau_max)
        self.p_nuc = float(p_nuc)
        self.act = Activity(activity)
        self.rng = np.random.default_rng(seed)
        dmax = self.D.max() if self.nspec else 0.0
        self.tau_t = self.lam ** 2 / (6.0 * dmax) if (transport == "walk" and dmax > 0) else math.inf  # Eq. 20
        idx = np.arange(self.ns, dtype=np.int64).reshape(nx, ny, nz)
        self.nbr = np.stack([np.roll(idx, s, a).ravel() for a in range(3) for s in (1, -1)])  # [6, ns], periodic
        self.Ns = np.zeros((self.nspec, self.ns))
        self.Np = np.zeros((self.nphase, self.ns))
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
        product (packing < 1) never closes the pore space, so it never passivates."""
        fill = sum(self.Np[p] / self.Nfull[p] for p in range(self.nphase))
        self.isfull = fill >= 1.0 - 1e-9
        self.n_liq = int((~self.isfull).sum())
        nb_free = ~self.isfull[self.nbr]                     # [6, ns]: neighbour is pore space
        pore_next = nb_free.any(axis=0)
        self.iface, self._src_cache = [], {}
        for p in range(self.nphase):
            Npp = self.Np[p]
            room = (~self.isfull) & (Npp < self.pack[p] * self.Nfull[p] - 1e-9)   # room for p in situ
            empty_next = ((Npp[self.nbr] == 0) & nb_free).any(axis=0)
            self.iface.append((Npp > 0) & (empty_next | (room & pore_next)))

    def _src(self, phase):
        """Interface sites of `phase` (see _flags) and, for each, the site that receives a
        precipitation event: itself when it has room for the phase, otherwise a random neighbour
        that is pore space holding none of it."""
        if phase in self._src_cache:
            return self._src_cache[phase]
        Npp = self.Np[phase]
        room = (~self.isfull) & (Npp < self.pack[phase] * self.Nfull[phase] - 1e-9)
        idx = np.nonzero(self.iface[phase])[0]
        src = idx.copy()
        pick = np.nonzero(~room[idx])[0]            # no room in situ: a random empty neighbour
        if pick.size:
            fx = idx[pick]
            emp = (Npp[self.nbr[:, fx]] == 0) & (~self.isfull[self.nbr[:, fx]])   # [6, m]
            n_ok = emp.sum(axis=0)
            has = n_ok > 0                           # (room may have vanished within the step)
            d = np.full(fx.size, -1, dtype=np.int64)
            k = np.nonzero(has)[0]
            d[k] = (emp[:, k].cumsum(axis=0) > self.rng.integers(0, n_ok[k])[None, :]).argmax(axis=0)
            src[pick] = self.nbr[d, fx]
            keep = src >= 0
            idx, src = idx[keep], src[keep]
        self._src_cache[phase] = (idx, src)
        return idx, src

    def _gamma(self):
        cmean = self.Ns.sum(axis=1) * self.xi / max(self.n_liq, 1)
        self.gamma = np.array(self.act.gamma(cmean, self.z2, self.ka, self.T))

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
        for s in range(self.nspec):
            if self.D[s] <= 0:
                continue
            N = np.rint(self.Ns[s]).astype(np.int64)
            pos = np.repeat(np.arange(self.ns, dtype=np.int64), N)
            if pos.size == 0:
                continue
            p = tau * self.D[s] / self.lam ** 2           # per direction; 6p <= 1 by Eq. 20
            for d in range(6):                             # sequential conditional draw of the direction
                mv = self.rng.random(pos.size) < p / (1.0 - d * p)
                tgt = self.nbr[d, pos[mv]]
                tgt = tgt[~self.isfull[tgt]]               # moves into full-solid sites are rejected
                pos = np.concatenate([pos[~mv], tgt])
            self.Ns[s] = np.bincount(pos, minlength=self.ns).astype(np.float64)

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
                    kn = np.where(lnK > 0, nuc.k0 * np.exp(-nuc.W_tilde / (self.T ** 3 * lnK ** 2)), 0.0)
                    rho[idx] = kn * f
            elif r.kind == HOMO:
                mask = ~self.isfull
                rho = np.full(self.ns, self.kT[j] * self.xi ** (r.order - 1))
                for s, nu in r.reactants.items():
                    rho *= self.gamma[s] ** nu * self._ff(self.Ns[s], nu)
            elif r.kind == DISS:
                if self._uniform() and self._paired[j]:
                    mask, rho = np.zeros(self.ns, bool), np.zeros(self.ns)     # integrated with its pair
                else:
                    mask = self.iface[r.phase]
                    if r.diss_modifier > 0:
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
                    idx, src = self._src(r.phase)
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

    def _grow(self, r, idx, src, cnt):
        """Precipitation of cnt cells at the growth sites idx: thicken the site up to the room of the
        whole site, the rest grows into an empty neighbour.  Reactants are paid by the totals
        (uniform mode) or by site src (per-site modes)."""
        fill = sum(self.Np[p] / self.Nfull[p] for p in range(self.nphase))
        ph = r.phase
        room = np.floor(np.maximum(0.0, np.minimum(self.pack[ph] * self.Nfull[ph] - self.Np[ph, idx],
                                                    (1.0 - fill[idx]) * self.Nfull[ph])) + 1e-9).astype(np.int64)
        inside = np.minimum(cnt, np.maximum(room, 0))
        outward = cnt - inside
        np.add.at(self.Np[ph], idx, inside)          # thicken the site itself ...
        if (outward > 0).any():
            # ... what does not fit grows into a neighbour that still has room for this phase (not
            # full, below its packing fraction): the feeding site of a full site in the per-site
            # modes, else a random such neighbour; with no room anywhere it is lost
            sel = np.nonzero(outward > 0)[0]
            x, n_out, tgt = idx[sel], outward[sel], src[sel].copy()
            fill_now = sum(self.Np[p] / self.Nfull[p] for p in range(self.nphase))

            def has_room(z):
                return (fill_now[z] < 1.0 - 1e-9) & (self.Np[ph][z] < self.pack[ph] * self.Nfull[ph] - 1e-9)
            need = np.nonzero(~has_room(tgt))[0]
            if need.size:
                nb = self.nbr[:, x[need]]                              # [6, m]
                emp = has_room(nb)
                n_ok = emp.sum(axis=0)
                k = np.nonzero(n_ok > 0)[0]
                pick = np.full(need.size, -1, dtype=np.int64)
                if k.size:
                    d = (emp[:, k].cumsum(axis=0) > self.rng.integers(0, n_ok[k])[None, :]).argmax(axis=0)
                    pick[k] = nb[d, k]
                tgt[need] = pick
            ok = tgt >= 0
            self.lost_solid += int(n_out[~ok].sum())
            np.add.at(self.Np[ph], tgt[ok], n_out[ok])
        if self._uniform():                          # mean mode: solutes are settled through the totals
            for s, nu in r.reactants.items():
                self.Ns[s, ~self.isfull] -= float((cnt * nu).sum()) / max(self.n_liq, 1)
        else:
            self._pay(r, src, cnt)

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
            idx, src = self._src(r.phase)
            sel = rho[idx] > 0
            idx, src = idx[sel], src[sel]
            if idx.size == 0:
                return False
            p = rho[idx] * tau
            fl = np.floor(p)
            cnt = (fl + (self.rng.random(idx.size) < (p - fl))).astype(np.int64)
            for s, nu in r.reactants.items():
                cap = np.floor(self.Ns[s, src] / nu).astype(np.int64)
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

    def _apply_uniform(self, tau, rn0):
        """Uniform mode, precipitation / nucleation channels (the same algorithm as
        Engine::apply_uniform in core.hpp).  The explicit scheme is stiff whenever a reactant is
        consumed to exhaustion within a step -- a trace species (silicate) or a fast dissolution /
        precipitation pair (CH): tau would have to resolve seconds while the hydration runs for
        hours, and the solution would alternate between a dissolution step and a precipitation
        step.  Every channel is therefore allocated JOINTLY, per limiting reactant, with the
        exact solution of the first-order consumption of that reactant:
            gross = A0 (1 - e^-x) + R tau (1 - g),   x = D / A0,   g = (1 - e^-x) / x,
        where D is the total demand on the reactant, A0 its inventory at the start of the step and
        R its release during the step; all demands sharing the reactant are scaled by gross / D.
        A dissolution / precipitation pair is one net channel (a site never dissolves and
        precipitates in the same step), so the pair relaxes to its equilibrium exactly.
        rn0: nucleation propensity of channel j at the start of the step."""
        rx = self.rxns
        tot0 = self.Ns.sum(axis=1).copy()             # inventory at the start of the phase
        nbar = lambda tot: tot / max(self.n_liq, 1)

        def rho_u(j, nb):                             # precipitation propensity from cell means (Nbar^nu)
            r = rx[j]
            f = self.kT[j] * self.xi ** (r.order - 1) / self.lam
            for s, nu in r.reactants.items():
                f *= self.gamma[s] ** nu * nb[s] ** nu
            return f

        dems = []
        for j, r in enumerate(rx):
            if r.kind != PREC:
                continue
            idx, src = self._src(r.phase)
            jd = self._diss_of[j]
            Dd = self.kT[jd] / (self.xi * self.lam) * tau * int(self.iface[r.phase].sum()) if jd >= 0 else 0.0
            if idx.size or Dd > 0.0:
                dems.append(dict(j=j, nuc=False, D0=rho_u(j, nbar(tot0)) * tau * idx.size,
                                 Dl=rho_u(j, nbar(self.Ns.sum(axis=1))) * tau * idx.size, Dd=Dd, n=idx.size))
            if r.nuc is not None:
                nn = int(self._nuc_mask(r).sum())
                if nn:
                    dems.append(dict(j=j, nuc=True, D0=rn0[j] * tau * nn, Dl=rn0[j] * tau * nn, Dd=0.0, n=nn))
        tot = self.Ns.sum(axis=1)
        for d in dems:                                # limiting reactant: largest relative demand
            r = rx[d["j"]]
            best, d["s"] = -1.0, -1
            for s, nu in r.reactants.items():
                if tot0[s] > 0.0:
                    x = nu * d["D0"] / tot0[s]
                elif tot[s] > 0.0:
                    x = nu * d["Dl"] / tot[s]
                else:
                    x = math.inf if d["Dl"] > 0.0 else 0.0
                if x > best:
                    best, d["s"] = x, s
            d["x"] = best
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
            D = np.array([min(dems[k]["D0"], pn_of(k) * dems[k]["n"]) if dems[k]["nuc"] else dems[k]["Dl"] for k in mem])
            Dd = np.array([dems[k]["Dd"] for k in mem])
            nu = np.array([rx[dems[k]["j"]].reactants.get(s, 0) for k in mem], dtype=float)
            nn = np.array([rx[dems[k]["j"]].order for k in mem], dtype=float)
            # precipitation demands at the live state; with nothing of s in solution the inventory is
            # floored: D g^n is the absolute flux (D ~ A^n, g ~ 1 / A), so the pairs dissolve into an
            # empty solution and the precipitation catches up within the step
            nb = nbar(self.Ns.sum(axis=1))
            A = max(float(nb[s]) * self.n_liq, 1e-9)
            nb[s] = A / max(self.n_liq, 1)
            D = np.zeros(len(mem))
            for a, k in enumerate(mem):              # reactants absent from the solution scale with s
                if dems[k]["nuc"]:                   # in the stoichiometric proportion of the channel
                    D[a] = min(dems[k]["D0"], pn_of(k) * dems[k]["n"])
                    continue
                rk = rx[dems[k]["j"]]
                nbk = nb.copy()
                for q, nuq in rk.reactants.items():
                    if nbk[q] <= 0.0:
                        nbk[q] = nb[s] * nuq / rk.reactants[s]
                D[a] = rho_u(dems[k]["j"], nbk) * tau * dems[k]["n"]
            Dd = np.array([dems[k]["Dd"] for k in mem])
            xi = np.zeros(len(mem))
            if A > 0.0:
                # Integrate the group over the step (Engine::apply_uniform).  g = fraction of s left,
                # xi_k = events precipitated by channel k, n_k = order of channel k, Dd_k = expected
                # dissolution of the partner of a pair (a source the pair precipitates back at
                # equilibrium):
                #   d xi_k/dt = D_k g^n_k / tau,  d g/dt = -(sum_k nu_k D_k g^n_k - sum_k nu_k Dd_k)/(A tau).
                # Exact for one channel of any order (closed form; the dissolution source is split
                # symmetrically); for several channels the sum is matched at the current g by one
                # power law D_eff g^n_eff (value and logarithmic slope) and solved exactly.  Stable
                # for any stiffness: a 15th-order precipitation at SI = 1e8, or a trace reactant
                # exhausted within the step, are single steps.
                src = float(nu @ Dd) / (A * tau)
                M = int(min(1e6, max(8, math.ceil(20.0 * src * tau))))   # source moves g <= 5 % per half step
                h = tau / M
                g = 1.0
                for _ in range(M):
                    g += 0.5 * src * h
                    P, P1 = float(nu @ (D * g ** nn)), float(nu @ (D * nn * g ** (nn - 1.0)))
                    if P > 0.0:
                        ne = max(g * P1 / P, 1.0)
                        De = P / g ** ne
                        if ne > 1.0:
                            gh = (g ** (1.0 - ne) + (ne - 1.0) * De * h / (A * tau)) ** (-1.0 / (ne - 1.0))
                        else:
                            gh = g * math.exp(-De * h / (A * tau))
                        xi += D * g ** (nn - ne) * (g - gh) * A / De      # int D_k g^n_k dt / tau
                        g = gh
                    g += 0.5 * src * h
                    g = max(g, 0.0)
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
                    for sp, nu in r.reactants.items():
                        self.Ns[sp, ~self.isfull] -= nu * xs.size / max(self.n_liq, 1)
                    self.Np[r.phase, xs] += 1.0
                    self.nucleation_events += int(xs.size)
                elif d["ev"] > 0.0:                    # growth
                    idx, src = self._src(r.phase)
                    if idx.size == 0:
                        continue
                    cnt = self._stoch_round(np.full(idx.size, d["ev"] / idx.size)).astype(np.int64)
                    sel = cnt > 0
                    self._grow(r, idx[sel], src[sel], cnt[sel])
                elif d["ev"] < 0.0:                    # net dissolution of the pair
                    self._dissolve_events(r, -d["ev"])
            tot = self.Ns.sum(axis=1)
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
        self._gamma()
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

        def limits(rhos, masks):
            """(largest propensity of the channels bounded by p_max, largest rho_nuc / p_nuc of the
            nucleation channels, step-start nucleation propensity of each channel).  The nucleation
            ratio bounds tau in the per-site modes only: the uniform mode caps the number of nuclei
            per step instead (a huge rho_nuc would otherwise shrink tau to nothing while the
            supersaturation it should remove stays)."""
            rm, ratio, rn0 = 0.0, 0.0, {}
            for (j, is_nuc), rho_, m in zip(self._channels(), rhos, masks):
                if m.any():
                    v = float(rho_[m].max())
                    if is_nuc:
                        rn0[j] = v
                        ratio = max(ratio, v / p_nuc_of(j))
                    else:
                        rm = max(rm, v)
            return rm, (ratio if not uni else 0.0), rn0

        def within(lm, tau_):
            return lm[0] * tau_ <= self.p_max * (1.0 + 1e-9) and lm[1] * tau_ <= 1.0 * (1.0 + 1e-9)

        def attempt(tau_):
            restore(saved)
            if self.transport == "walk":
                self._walk(tau_)
            self._gamma()
            rhos, masks = self._all_rho()
            lm = limits(rhos, masks)
            viol = False
            if uni:
                for k, (j, is_nuc) in enumerate(self._channels()):   # phase 1: unpaired DISS, HOMO
                    r = self.rxns[j]
                    if is_nuc or r.kind == PREC or (r.kind == DISS and self._paired[j]):
                        continue
                    viol |= self._apply(j, False, rhos[k], masks[k], tau_)
                viol |= self._apply_uniform(tau_, lm[2])            # phase 2: PREC / NUC allocation
            else:
                for k, (j, is_nuc) in enumerate(self._channels()):
                    viol |= self._apply(j, is_nuc, rhos[k], masks[k], tau_)
            self._flags()
            self._src_cache = {}
            self._gamma()
            post = limits(*self._all_rho())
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
