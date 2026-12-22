"""Bullard (2007), Example 7: nucleation and microstructure — metal oxide hydration.

    MO + H2O  --k1=0.01 mol m^-2 s^-1-->  M2+ + 2 OH-            (irreversible)
    M2+ + 2 OH-  <== M(OH)2                k2+ = 0.1, k2- = 0.66 umol m^-2 s^-1
                                           (same numbers as the CH pair; c_eq(M2+) = 11.81 mmol/L)

Paper geometry: MO spheres 20 um in diameter, volume fraction 0.051, pure water, 50^3 sites,
lambda = 4 um, 298 K; V_m(MO) = 16.9, V_m(M(OH)2) = 33.1 cm^3/mol.  Two cases that differ only
in where M(OH)2 may nucleate: on a single inert seed, or on the surfaces of the dissolving MO.
Reported: seeded — first nucleus by 2 s at c_M = 151 mmol/L, MO gone by ~60 s, sigmoidal growth,
equilibrium by ~900 s; unseeded — first nucleus at 0.1 s (mean c_M 9.2, local ~125 mmol/L),
mean c_M peaks at 102 mmol/L at 23 s, MO encapsulated by ~60 s.

WHAT CANNOT BE TAKEN FROM THE PAPER (see PROGRESS.md):
  * xi and tau are not given.
  * Eq. (19) taken literally (W* = 2e9 K^3) makes the barrier 75.5/(ln K)^2 kT, i.e. tiny for
    K > ~50, and k0 = 2e11 "s^-1" is not dimensionally consistent with Eq. (18), which needs
    k0 in (mol m^-3)^(1-n) s^-1.  With any plausible reading, nucleation would start at far lower
    supersaturation than the reported 151 mmol/L.  k0 is therefore a free parameter here; W* is
    the paper's value.
  * xi sets the cost: rho_diss = k/(xi lam) (1e5 s^-1 at xi = 0.025 -> millions of steps).
    xi = 50 is used; in mean-mixing mode it only enters through N(N-1).

    python -m hydratica.nucleation_case_2007_ex7              # both cases (C++ kernel if built)
    python -m hydratica.nucleation_case_2007_ex7 --case seeded
    python -m hydratica.nucleation_case_2007_ex7 --quick       # smaller / shorter
"""
import argparse
import math
import time

import numpy as np

from .chemistry import Solute, Phase, Reaction, DISS, Nucleation, dissolution_precipitation
from .ch_case_2010 import pack_spheres, digitize
from .simulation import Simulation, HAS_CPP

K_MOH = 6.59e-6 * 1e9                     # (mol m^-3)^3, as CH in Example 5
K0 = 3.0e-5                               # (mol m^-3)^-2 s^-1  OUR CHOICE: puts the first nucleation
W_TILDE = 2.0e9                           # K^3, paper          on the seed at c ~ 100-150 mmol/L
XI = 50.0                                 # mol per cell, OUR CHOICE (cost, see above)
SOLUTES = [Solute("M2+", 2, D=0.8e-9), Solute("OH-", -1, D=5.3e-9)]


def reactions(nuc_phases):
    nuc = Nucleation(k0=K0, W_tilde=W_TILDE, mode="hetero", phases=nuc_phases)
    return [Reaction(DISS, {}, {0: 1, 1: 2}, phase=0, k298=0.01, name="MO"),
            *dissolution_precipitation(1, {0: 1, 1: 2}, 0.66e-6, 0.0, K_MOH, 0.0, "M(OH)2", nucleation=nuc)]


def phases():
    return [Phase("MO", 16.9e-6), Phase("M(OH)2", 33.1e-6), Phase("seed", 16.9e-6)]


def first_nucleation(h, xi, n_liq):
    k = int(np.argmax(h["nuc"] > 0)) if (h["nuc"] > 0).any() else None
    if k is None:
        return None, None
    return h["t"][k], h["totals"][k, 0] * xi / n_liq


def coating(sim):
    """Fraction of remaining MO sites that touch M(OH)2, and that are no longer interface."""
    Np = sim.Np
    idx = np.arange(sim.ns).reshape(sim.nx, sim.ny, sim.nz)
    nbr = np.stack([np.roll(idx, s, a).ravel() for a in range(3) for s in (1, -1)])
    mo = Np[0] > 0
    if not mo.any():
        return 0.0, 0.0
    touches = (Np[1][nbr][:, mo]).any(axis=0)
    return float(touches.mean()), float(1.0 - sim.n_interface(0) / mo.sum())


def run_seeded(n=50, lam=4e-6, d_vox=5.0, t_end=300.0, engine="auto", seed=1):
    rng = np.random.default_rng(seed)
    cents, r = pack_spheres(n, d_vox, 0.051, rng)
    mo = digitize(cents, r, n)
    seed_mask = np.zeros_like(mo)
    for _ in range(200):                                   # one inert seed, 4 voxels across, away from MO
        c = rng.random(3) * n
        s = digitize(np.array([c]), 2.0, n)
        if not (s & mo).any():
            seed_mask = s
            break
    sim = Simulation(lam, n, n, n, SOLUTES, phases(), reactions((2,)), XI, transport="mix", mix_style="mean",
                     activity="ideal", seed=seed, engine=engine)
    sim.set_solids(0, mo)
    sim.set_solids(2, seed_mask)
    t0 = time.perf_counter()
    h = sim.run(t_end, sample_every=10)
    wall = time.perf_counter() - t0
    return sim, h, wall, mo.mean()


def run_unseeded(transport, n=28, lam=8e-6, d_vox=4.0, t_end=6.0, engine="auto", seed=2):
    rng = np.random.default_rng(seed)
    cents, r = pack_spheres(n, d_vox, 0.005, rng)         # ~3 MO spheres of 4 voxels across
    mo = digitize(cents, r, n)
    sim = Simulation(lam, n, n, n, SOLUTES, phases(), reactions((0,)), XI, transport=transport,
                     mix_style="mean" if transport == "mix" else "multinomial", activity="ideal", seed=seed,
                     engine=engine)
    sim.set_solids(0, mo)
    t0 = time.perf_counter()
    h = sim.run(t_end, sample_every=5)
    wall = time.perf_counter() - t0
    return sim, h, wall, mo.mean()


def report(title, sim, h, wall, phi0, xi=XI):
    nl = max(sim.n_liq, 1)
    t, c = h["t"], h["totals"][:, 0] * xi / nl
    t_n, c_n = first_nucleation(h, xi, nl)
    i_max = int(np.argmax(c))
    solid = h["solid"][-1]
    phi_mo = solid[0] / sim.Nfull[0] / sim.ns
    phi_moh = solid[1] / sim.Nfull[1] / sim.ns
    touch, blocked = coating(sim)
    print(f"\n=== {title} ===")
    print(f"  engine {sim.backend}, {sim.nx}^3 sites, {sim.nsteps} steps for {t[-1]:.1f} s "
          f"({wall / max(sim.nsteps, 1) * 1e3:.2f} ms/step, {wall:.0f} s), overdraft {sim.overdraft}")
    print(f"  initial phi(MO) = {phi0:.4f}")
    if t_n is None:
        print("  no nucleation")
    else:
        print(f"  first nucleation at t = {t_n:.3g} s, c_M = {c_n:.1f} mmol/L "
              f"(paper seeded: 2 s, 151; unseeded: 0.1 s, mean 9.2 / local 125)")
    print(f"  c_M maximum {c[i_max]:.1f} mmol/L at t = {t[i_max]:.3g} s (paper unseeded: 102 at 23 s); "
          f"final c_M {c[-1]:.1f} mmol/L (equilibrium 11.81)")
    print(f"  final phi: MO {phi_mo:.4f}, M(OH)2 {phi_moh:.4f};  nucleation events {sim.nucleation_events}")
    print(f"  remaining MO sites touching M(OH)2: {touch * 100:.0f} %;  no longer at an interface: {blocked * 100:.0f} %")
    return dict(t=t, c=c, phi_mo=h["solid"][:, 0] / sim.Nfull[0] / sim.ns,
                phi_moh=h["solid"][:, 1] / sim.Nfull[1] / sim.ns)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=["seeded", "unseeded", "both"], default="both")
    ap.add_argument("--numpy", action="store_true")
    ap.add_argument("--quick", action="store_true", help="seeded: 36^3, 120 s; unseeded: 2 s")
    ap.add_argument("--save", default=None, help="write the c(t), phi(t) histories to this .npz")
    args = ap.parse_args(argv)
    engine = "numpy" if args.numpy else "auto"
    print(f"engine: {engine}" + ("" if HAS_CPP or engine == "numpy" else "  (C++ kernel missing -> NumPy)"))
    print(f"k0 = {K0:g} (mol/m3)^-2 s^-1 [our choice], W* = {W_TILDE:g} K^3 [paper], xi = {XI:g} mol/cell [our choice]")
    out = {}
    if args.case in ("seeded", "both"):
        kw = dict(n=36, t_end=120.0) if args.quick else {}
        sim, h, wall, phi0 = run_seeded(engine=engine, **kw)
        out["seeded"] = report("SEEDED: nucleation on one inert seed, complete mixing", sim, h, wall, phi0)
    if args.case in ("unseeded", "both"):
        for transport in (("mix", "walk") if not args.quick else ("walk",)):
            kw = dict(t_end=2.0) if args.quick else {}
            sim, h, wall, phi0 = run_unseeded(transport, engine=engine, **kw)
            out[f"unseeded_{transport}"] = report(
                f"UNSEEDED: nucleation on the MO surfaces, {transport}", sim, h, wall, phi0)
    if args.save and out:
        np.savez(args.save, **{f"{k}_{f}": v for k, d in out.items() if d for f, v in d.items()})


if __name__ == "__main__":
    main()
