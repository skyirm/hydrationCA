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

INTERFACE.  For a solid phase p the interface sites are the sites that hold solid and have at
least one nearest neighbour that holds no p AND is not full (pore space).  DISS and PREC act
on the same set, so dissolution and precipitation always have equal areas and the equilibrium
state satisfies K exactly; a site of p surrounded by full sites of another phase (a product
layer) is not an interface site and cannot dissolve (passivation).  Solutes never sit on full
sites, so a precipitation event at a full interface site takes its reactants from (and puts
the new solid cell into) one of its empty neighbours: that is growth outward into the pore.
Elsewhere the reactants are taken from the site itself.

NUCLEATION.  A PREC reaction with `nuc` also acts on liquid sites that hold no template of
its phase: all of them ("homo") or those adjacent to the surfaces of `nuc.phases` ("hetero").
One event creates one solid cell there (at most one nucleus per site and step); the site then
is an interface site and grows by ordinary PREC.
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
                 seed=0, tau_max=math.inf):
        """tau_max: absolute cap on the time step.  Operator splitting is only first-order
        accurate for a fast reversible reaction: its fixed point carries an error ~ k_fast*tau,
        so tau_max should be << 1/k_fast of the fastest homogeneous reaction."""
        assert transport in ("mix", "walk") and mix_style in ("multinomial", "mean")
        self.lam = float(lam)
        self.nx, self.ny, self.nz, self.ns = nx, ny, nz, nx * ny * nz
        self.solutes, self.phases, self.rxns = list(solutes), list(phases), list(reactions)
        self.nspec, self.nphase, self.nrxn = len(solutes), len(phases), len(reactions)
        self.xi, self.T = float(xi), float(T)
        self.Nfull = np.array([max(1, int(round(1.0 / (xi * p.molar_volume)))) for p in self.phases], dtype=np.int64)
        self.D = np.array([s.D for s in self.solutes], dtype=float)
        self.z2 = [s.charge ** 2 for s in self.solutes]
        self.ka = [s.kielland_a for s in self.solutes]
        self.kT = np.array([r.k(T) for r in self.rxns], dtype=float)
        self.KeqT = [r.K(T) for r in self.rxns]
        self.transport, self.mix_style, self.p_max, self.tau_max = transport, mix_style, float(p_max), float(tau_max)
        self.act = Activity(activity)
        self.rng = np.random.default_rng(seed)
        dmax = self.D.max() if self.nspec else 0.0
        self.tau_t = self.lam ** 2 / (6.0 * dmax) if (transport == "walk" and dmax > 0) else math.inf  # Eq. 20
        idx = np.arange(self.ns, dtype=np.int64).reshape(nx, ny, nz)
        self.nbr = np.stack([np.roll(idx, s, a).ravel() for a in range(3) for s in (1, -1)])  # [6, ns], periodic
        self.Ns = np.zeros((self.nspec, self.ns))
        self.Np = np.zeros((self.nphase, self.ns))
        self.t, self.nsteps, self.tau, self.rho_max, self.n_liq = 0.0, 0, 0.0, 0.0, 0
        self.overdraft, self.nucleation_events = 0, 0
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
        fill = sum(self.Np[p] / self.Nfull[p] for p in range(self.nphase))
        self.isfull = fill >= 1.0 - 1e-9
        self.n_liq = int((~self.isfull).sum())
        nb_free = ~self.isfull[self.nbr]                     # [6, ns]: neighbour has pore space
        self.iface, self._src_cache = [], {}
        for p in range(self.nphase):
            Npp = self.Np[p]
            self.iface.append((Npp > 0) & ((Npp[self.nbr] == 0) & nb_free).any(axis=0))

    def _src(self, phase):
        """Interface sites of `phase` and, for each, the site that feeds a precipitation
        event (itself when not full, otherwise a random empty neighbour)."""
        if phase in self._src_cache:
            return self._src_cache[phase]
        idx = np.nonzero(self.iface[phase])[0]
        src = idx.copy()
        full = self.isfull[idx]
        if full.any():
            fx = idx[full]
            emp = (self.Np[phase][self.nbr[:, fx]] == 0) & (~self.isfull[self.nbr[:, fx]])   # [6, m]
            d = (emp.cumsum(axis=0) > self.rng.integers(0, emp.sum(axis=0))[None, :]).argmax(axis=0)
            src[full] = self.nbr[d, fx]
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
                mask = self.iface[r.phase]
                rho = np.full(self.ns, self.kT[j] / (self.xi * self.lam))
            else:  # PREC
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

    def _apply(self, j, is_nuc, rho, mask, tau):
        """Apply one channel over one step.  Returns True if more solute reactants were
        wanted than are available (a sign that tau is too large; triggers a rollback).
        In uniform mode (complete mixing with mean concentrations) solutes are settled
        through the totals and spread evenly over the liquid sites."""
        r = self.rxns[j]
        violated = False
        uni = self._uniform()

        def total_short(stoich, need):
            return any(int(math.floor(self.Ns[s].sum() / nu)) < need for s, nu in stoich.items())

        def settle(stoich, n):
            for s, nu in stoich.items():
                self.Ns[s, ~self.isfull] += n * nu / max(self.n_liq, 1)

        def draw(mask_, rho_):
            idx = np.nonzero(mask_ & (rho_ > 0))[0]
            if idx.size == 0:
                return idx, None
            p = rho_[idx] * tau
            fl = np.floor(p)
            return idx, (fl + (self.rng.random(idx.size) < (p - fl))).astype(np.int64)

        if is_nuc:
            idx, cnt = draw(mask, rho)
            if cnt is None:
                return False
            cnt = np.minimum(cnt, 1)                       # at most one nucleus per site and step
            if uni:
                need = int(cnt.sum())
                if need and total_short(r.reactants, need):
                    return True
                settle(r.reactants, -need)
            else:
                for s, nu in r.reactants.items():
                    cap = np.floor(self.Ns[s, idx] / nu).astype(np.int64)
                    violated |= bool((cap < cnt).any())
                    cnt = np.minimum(cnt, cap)
                self._pay(r, idx, cnt)
            self.Np[r.phase, idx] += cnt
            self.nucleation_events += int(cnt.sum())
            return violated

        if r.kind == PREC:
            idx, src = self._src(r.phase)
            sel = rho[idx] > 0
            idx, src = idx[sel], src[sel]
            p = rho[idx] * tau if idx.size else None
        else:
            idx, src = mask, None
        if r.kind == PREC:
            if idx.size == 0:
                return False
            fl = np.floor(p)
            cnt = (fl + (self.rng.random(idx.size) < (p - fl))).astype(np.int64)
        else:
            idx, cnt = draw(mask, rho)
            if cnt is None:
                return False
            src = idx

        if r.kind == DISS:
            ph = r.phase
            cnt = np.minimum(cnt, np.floor(self.Np[ph, idx]).astype(np.int64))
            self.Np[ph, idx] -= cnt
            for s, nu in r.products.items():
                self.Ns[s, idx] += cnt * nu

        elif r.kind == HOMO:
            if uni:
                need = int(cnt.sum())
                if need and total_short(r.reactants, need):
                    return True
                settle(r.reactants, -need)
                settle(r.products, need)
                return False
            for s, nu in r.reactants.items():
                cap = np.floor(self.Ns[s, idx] / nu).astype(np.int64)
                violated |= bool((cap < cnt).any())
                cnt = np.minimum(cnt, cap)
            self._pay(r, idx, cnt)
            for s, nu in r.products.items():
                np.add.at(self.Ns[s], idx, cnt * nu)

        else:  # PREC: same sites as DISS; reactants come from src
            ph = r.phase
            if uni:
                need = int(cnt.sum())
                if need and total_short(r.reactants, need):
                    return True
            else:
                for s, nu in r.reactants.items():
                    cap = np.floor(self.Ns[s, src] / nu).astype(np.int64)
                    violated |= bool((cap < cnt).any())
                    cnt = np.minimum(cnt, cap)
            room = np.floor(self.Nfull[ph] - self.Np[ph, idx]).astype(np.int64)
            inside = np.minimum(cnt, np.maximum(room, 0))
            outward = cnt - inside
            np.add.at(self.Np[ph], idx, inside)          # thicken the site itself ...
            np.add.at(self.Np[ph], src, outward)         # ... or grow into the empty neighbour
            if uni:
                settle(r.reactants, -need)
            else:
                self._pay(r, src, cnt)
        return violated

    # ------------------------------------------------------------------ the time step
    def step(self, t_end, max_attempts=12):
        """One time step.  tau makes every propensity of the current state give p <= p_max,
        but a channel can create reactants for a later one within the same step (the two
        directions of a fast complexation), so the step is checked afterwards and rolled
        back with a smaller tau if any p exceeded p_max."""
        self._flags()
        self._gamma()
        saved = (self.Ns.copy(), self.Np.copy(), self.rng.bit_generator.state)
        tau_try, tau_used = math.inf, 0.0
        for attempt in range(max_attempts):
            if attempt:
                self.Ns[:] = saved[0]
                self.Np[:] = saved[1]
                self.rng.bit_generator.state = saved[2]
                self._flags()
            self._src_cache = {}
            if self.transport == "mix":
                self._layout()
            self._gamma()
            rhos, masks = self._all_rho()
            self.rho_max = max((r[m].max() for r, m in zip(rhos, masks) if m.any()), default=0.0)
            tau_c = self.p_max / self.rho_max if self.rho_max > 0 else math.inf
            tau = min(self.tau_t, tau_c, tau_try, self.tau_max, t_end - self.t)
            if not tau > 0:
                return 0.0
            if self.transport == "walk":
                self._walk(tau)
                self._gamma()
                rhos, masks = self._all_rho()
            viol = False
            for (j, is_nuc), rho, mask in zip(self._channels(), rhos, masks):
                viol |= self._apply(j, is_nuc, rho, mask, tau)
            self._flags()
            self._src_cache = {}
            self._gamma()
            rhos, masks = self._all_rho()
            post = max((r[m].max() for r, m in zip(rhos, masks) if m.any()), default=0.0)
            if not viol and post * tau <= self.p_max * (1.0 + 1e-9):
                tau_used = tau
                break
            tau_try = 0.5 * tau
            if post > 0:
                tau_try = min(tau_try, 0.9 * self.p_max / post)
        if tau_used == 0.0:
            tau_used = tau                      # give up after max_attempts (m-times rule)
        self.t += tau_used
        self.nsteps += 1
        self.tau = tau_used
        return tau_used

    def run(self, t_end, sample_every=1, max_steps=None):
        """Advance to t_end; returns a history dict of numpy arrays."""
        hist = {k: [] for k in ("t", "totals", "solid", "n_iface", "tau", "nuc")}

        def rec():
            hist["t"].append(self.t)
            hist["totals"].append(self.Ns.sum(axis=1).copy())
            hist["solid"].append(self.Np.sum(axis=1).copy())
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
