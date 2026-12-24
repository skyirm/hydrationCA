"""Engine-agnostic façade.

    sim = Simulation(lam, nx, ny, nz, solutes, phases, reactions, xi, T=..., transport="mix",
                     mix_style="multinomial", p_max=1.0, activity="ideal", seed=0, engine="auto")
    sim.set_solids(0, mask)         # mask: bool array of shape (nx, ny, nz)
    sim.set_concentration(0, c)     # mol m^-3, uniform over the liquid sites
    hist = sim.run(t_end, sample_every=1)

transport: "mix" (instantaneous complete mixing), "walk" (the random walk, tau <= lam^2/(6 D)) or
"diffuse" (implicit diffusion without that step limit: Phase(transport_factor=...), reservoir sites
sim.fix_concentration(s, mask, c), the solved field sim.diffuse_field(s, tau)).

engine="auto" uses the C++/Cython kernel when it has been built (python -m hydratica.cpp.build),
otherwise the NumPy reference engine.  Both implement the same step, so results must agree
up to the random streams.
"""
import math

import numpy as np

from .numpy_engine import NumPyEngine

try:
    from .cpp.hydratica_core import Core as _Core
    HAS_CPP = True
    CPP_ERROR = None
except Exception as _e:  # pragma: no cover
    _Core, HAS_CPP, CPP_ERROR = None, False, _e

_ACT = {"ideal": 0, "davies": 1, "edh": 2}


def _split(r):
    """Reaction -> arguments of Core.add_reaction (C++ kernel)."""
    rs = list(r.reactants.keys())
    rn = list(r.reactants.values())
    ps = list(r.products.keys())
    pn = list(r.products.values())
    nuc = r.nuc
    mode = 0 if nuc is None else (1 if nuc.mode == "homo" else 2)
    nph = [] if nuc is None else list(nuc.phases or [])
    blk = list((r.blocking or {}).items())
    return (rs, rn, ps, pn, (r.K298 or 0.0), r.dH_rx, mode, (nuc.k0 if nuc else 0.0), (nuc.W_tilde if nuc else 0.0),
            nph, list(r.solid_products.keys()), list(r.solid_products.values()), r.diss_modifier, r.layer_phase,
            (getattr(nuc, "p_nuc", 0.0) if nuc else 0.0),
            1 if r.affinity is not None else 0, (r.affinity.s if r.affinity else 0.0),
            (r.affinity.r if r.affinity else 0.0),
            [q for q, _ in blk], [v[0] for _, v in blk], [v[1] for _, v in blk],
            (getattr(nuc, "i0", 0.0) if nuc else 0.0), (getattr(nuc, "q", 0.0) if nuc else 0.0),
            1 if r.instant else 0)


class Simulation:
    def __init__(self, lam, nx, ny, nz, solutes, phases, reactions, xi, T=298.15,
                 transport="mix", mix_style="multinomial", p_max=1.0, activity="ideal",
                 seed=0, engine="auto", tau_max=math.inf, p_nuc=0.0, nuc_tau=False):
        """transport: "mix" (instantaneous complete mixing), "walk" (random walk, one hop per
        step: tau <= lam^2/(6 D)) or "diffuse" (Fickian diffusion by an implicit step, no step
        restriction; per-phase Phase.transport_factor; reservoir sites: fix_concentration).
        p_nuc: bound on rho_nuc * tau (0: p_max) = the fraction of the eligible sites that may
        nucleate in one step.  nuc_tau: in uniform mode the nucleation propensities bound tau as well
        (rho_nuc tau <= p_nuc), so that a nucleation burst is resolved in time instead of being
        decided within one step."""
        if engine == "auto":
            engine = "cpp" if HAS_CPP else "numpy"
        if engine == "cpp" and not HAS_CPP:
            raise RuntimeError(f"C++ kernel not available: {CPP_ERROR!r}. Run: python -m hydratica.cpp.build")
        if transport not in ("mix", "walk", "diffuse"):
            raise ValueError("transport must be mix, walk or diffuse")
        if transport == "diffuse" and mix_style != "multinomial":
            raise ValueError('transport="diffuse" keeps integer cells per site: use mix_style="multinomial"')
        self.backend = engine
        self.lam, self.nx, self.ny, self.nz = float(lam), nx, ny, nz
        self.ns, self.nspec, self.nphase = nx * ny * nz, len(solutes), len(phases)
        self.xi = float(xi)
        self.Nfull = np.array([max(1, int(round(1.0 / (xi * p.molar_volume)))) for p in phases], dtype=np.int64)
        self.phases, self.solutes = list(phases), list(solutes)
        self.transport, self.mix_style = transport, mix_style
        if engine == "numpy":
            self.core = None
            self._np = NumPyEngine(lam, nx, ny, nz, solutes, phases, reactions, xi, T, transport, mix_style,
                                   p_max, activity, seed, tau_max, p_nuc, nuc_tau)
        else:
            self._np = None
            self.core = _Core(seed)
            self.core.setup(nx, ny, nz, float(lam), float(xi), float(T), {"mix": 0, "walk": 1, "diffuse": 2}[transport],
                            0 if mix_style == "multinomial" else 1, _ACT[activity], float(p_max), float(tau_max),
                            float(p_nuc), 1 if nuc_tau else 0)
            for s in solutes:
                self.core.add_species(float(s.D), float(s.charge ** 2), float(s.kielland_a))
            for p in phases:
                self.core.add_phase(float(max(1, int(round(1.0 / (xi * p.molar_volume))))), float(getattr(p, "packing", 1.0)),
                                    1 if getattr(p, "permeable", False) else 0, float(getattr(p, "transport_factor", 1.0)))
            for r in reactions:
                self.core.add_reaction(int(r.kind), int(r.phase), float(r.k(T)), *_split(r))
            for j, r in enumerate(reactions):
                if getattr(r, "growth", None) is not None:       # end member of a solid solution
                    self.core.set_growth(j, list(r.growth.members), float(r.growth.k298), float(r.growth.power))
            self.core.finalize()

    # ------------------------------------------------------------------ state
    @property
    def Ns(self):
        return self._np.Ns if self.core is None else self.core.get_Ns()

    @Ns.setter
    def Ns(self, a):
        if self.core is None:
            self._np.Ns = np.array(a, dtype=float)
        else:
            self.core.set_Ns(np.ascontiguousarray(a, dtype=float))

    @property
    def Np(self):
        return self._np.Np if self.core is None else self.core.get_Np()

    @Np.setter
    def Np(self, a):
        if self.core is None:
            self._np.Np = np.array(a, dtype=float)
            self._np._flags()
        else:
            self.core.set_Np(np.ascontiguousarray(a, dtype=float))

    def is_full(self):
        Np = self.Np
        return sum(Np[p] / self.Nfull[p] for p in range(self.nphase)) >= 1.0 - 1e-9

    @property
    def n_liq(self):
        return self._np.n_liq if self.core is None else self.core.n_liq

    @property
    def t(self):
        return self._np.t if self.core is None else self.core.t

    @property
    def nsteps(self):
        return self._np.nsteps if self.core is None else self.core.nsteps

    @property
    def overdraft(self):
        return self._np.overdraft if self.core is None else self.core.overdraft

    @property
    def nucleation_events(self):
        return self._np.nucleation_events if self.core is None else self.core.nucleation_events

    @property
    def lost_solid(self):
        return self._np.lost_solid if self.core is None else self.core.lost_solid

    def set_solids(self, phase, mask):
        """Fill the sites selected by `mask` (any shape) completely with `phase`; other phases untouched."""
        Np = self.Np
        Np[phase] = 0.0
        Np[phase, np.asarray(mask, dtype=bool).ravel()] = self.Nfull[phase]
        self.Np = Np
        if self.core is not None:   # make n_liq / interface consistent before the first step
            Ns = self.core.get_Ns()
            full = self.is_full()
            Ns[:, full] = 0.0
            self.core.set_Ns(Ns)
        else:
            self._np._flags()

    def set_concentration(self, s, c):
        if self.core is None:
            self._np.set_concentration(s, c)
            return
        Ns = self.core.get_Ns()
        full = self.is_full()
        Ns[s] = 0.0
        Ns[s, ~full] = c / self.xi
        self.core.set_Ns(Ns)

    def concentration(self, s=None):
        """Mean concentration (mol m^-3) over the liquid sites."""
        tot = self.Ns.sum(axis=1)
        c = tot * self.xi / max(self.n_liq, 1)
        return c if s is None else c[s]

    def n_interface(self, phase=0):
        if self.core is not None and self.core.nsteps > 0:
            return self.core.n_interface(phase)
        Np = self.Np[phase]
        idx = np.arange(self.ns).reshape(self.nx, self.ny, self.nz)
        nbr = np.stack([np.roll(idx, sh, ax).ravel() for ax in range(3) for sh in (1, -1)])
        return int(((Np > 0) & (Np[nbr] == 0).any(axis=0)).sum())

    # ------------------------------------------------------------------ diffusion transport
    def fix_concentration(self, s, mask, c):
        """transport="diffuse": reservoir (Dirichlet) sites.  Species s is held at the concentration
        c (mol m^-3; a scalar or an array broadcastable to `mask`) at the sites of `mask` (bool, any
        shape; full sites are ignored) through every transport step.  Replaces the reservoir the
        species had.  Returns the number of reservoir sites."""
        mask = np.asarray(mask, dtype=bool)
        if self.core is None:
            return self._np.fix_concentration(s, mask, c)
        cells = np.zeros(self.ns)
        cells[mask.ravel()] = (np.broadcast_to(np.asarray(c, dtype=float), mask.shape).ravel() / self.xi)[mask.ravel()]
        return self.core.set_reservoir(s, mask, cells)

    def release_concentration(self, s):
        """No reservoir sites for species s."""
        if self.core is None:
            self._np.release_concentration(s)
        else:
            self.core.clear_reservoir(s)

    def diffuse_field(self, s, tau):
        """transport="diffuse": the mean field of species s after a time tau of diffusion from the
        current state, before the resampling (one backward-Euler step of the lattice diffusion
        equation; numpy_engine.diffuse_field)."""
        if self.core is None:
            return self._np.diffuse_field(s, tau)
        return self.core.diffuse_field(s, tau)

    @property
    def diff_its(self):
        """Conjugate-gradient iterations of the last diffusion step (0: explicit hops were used)."""
        return self._np.diff_its if self.core is None else self.core.diff_its

    @property
    def diff_hops(self):
        """Sub-cycled hops of the last diffusion step (0: the implicit step was used)."""
        return self._np.diff_hops if self.core is None else self.core.diff_hops

    # ------------------------------------------------------------------ run
    def run(self, t_end, sample_every=1, max_steps=None, snapshot_times=()):
        """Advance to t_end; returns dict(t, totals[nsamp, nspec], solid[nsamp, nphase], n_liq[nsamp],
        n_iface, tau, nuc, snaps={t: Np[nphase, ns] at the first step past each requested time})."""
        T, TOT, SOL, SITES, NL, NIF, TAU, NUC, SNAPS = [], [], [], [], [], [], [], [], {}
        pending = sorted(snapshot_times)

        def rec():
            T.append(self.t)
            TOT.append(self.Ns.sum(axis=1).copy() if self.core is None else self.core.get_totals())
            Np = self.Np
            SOL.append(Np.sum(axis=1).copy() if self.core is None
                        else [self.core.solid_total(p) for p in range(self.nphase)])
            SITES.append((Np > 0).sum(axis=1).tolist())
            NL.append(self.n_liq)
            NIF.append([self.n_interface(p) for p in range(self.nphase)])
            TAU.append(self._np.tau if self.core is None else self.core.tau)
            NUC.append(self.nucleation_events)

        rec()
        while self.t < t_end - 1e-15:
            if max_steps is not None and self.nsteps >= max_steps:
                break
            if (self._np.step(t_end) if self.core is None else self.core.step(t_end)) == 0.0:
                break
            if self.nsteps % sample_every == 0:
                rec()
            while pending and self.t >= pending[0] - 1e-15:
                SNAPS[pending.pop(0)] = self.Np.copy()
        if T[-1] != self.t:
            rec()
        while pending and pending[0] <= self.t + 1e-15:
            SNAPS[pending.pop(0)] = self.Np.copy()
        return {"t": np.asarray(T), "totals": np.asarray(TOT, dtype=float).reshape(len(T), self.nspec),
                "solid": np.asarray(SOL, dtype=float).reshape(len(T), self.nphase),
                "sites": np.asarray(SITES, dtype=np.int64).reshape(len(T), self.nphase),
                "n_liq": np.asarray(NL, dtype=np.int64),
                "n_iface": np.asarray(NIF, dtype=np.int64).reshape(len(T), self.nphase),
                "tau": np.asarray(TAU, dtype=float), "nuc": np.asarray(NUC, dtype=np.int64),
                "snaps": SNAPS}
