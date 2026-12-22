"""CH/water validation case of Bullard et al. 2010 (MSME 18:025007) on a 100^3 lattice.

    python -m hydratica.ch_case_2010                # C++ kernel (NumPy fallback), 100 um cube, lambda = 1 um
    python -m hydratica.ch_case_2010 --n 40         # smaller lattice
    python -m hydratica.ch_case_2010 --numpy        # force the NumPy engine
    python -m hydratica.ch_case_2010 --walk         # random-walk transport demo on a small lattice

Case: CH(s) <=> Ca2+ + 2OH-, Ca2+ + OH- <=> CaOH+ ; Nagra/PSI data as used in the paper
(log Ksp = -5.20, dH_rx = -17.06 kJ/mol, k+ = 7.2 umol m^-2 s^-1, dH+* = 57.5 kJ/mol,
log K(CaOH+) = 1.22), extended Debye-Hueckel with Kielland parameters.
Targets: initial dissolution rate 4.83 / 7.19 / 10.51 umol m^-2 s^-1 at 293 / 298 / 303 K;
equilibrium total Ca within 4 % of GEMS (experimentally ~22 mmol/L at 25 C).
"""
import argparse
import math
import time

import numpy as np
from scipy.optimize import fsolve

from .chemistry import Solute, Phase, Reaction, HOMO, from_molL_scale, dissolution_precipitation, reverse, Activity, vanthoff
from .simulation import Simulation, HAS_CPP

LAM = 1e-6                  # m
VM_CH = 3.31e-5             # m3/mol
KSP_L = 10 ** -5.20         # mol/L scale
DH_RX = -17.06e3            # J/mol
K_DISS298 = 7.2e-6          # mol m^-2 s^-1
DH_DISS = 57.5e3            # J/mol
K_CAOH_L = 10 ** 1.22       # mol/L scale
K2 = 0.02                    # (mol m^-3)^-1 s^-1 complexation rate: fast vs. dissolution (relaxation
                            # 0.5 s vs 5 s) but slow enough that tau_max = 0.04 s resolves it
PHI_TARGET = 0.237
RATE_TARGET = {293.15: 4.83, 298.15: 7.19, 303.15: 10.51}   # umol m^-2 s^-1

SOLUTES = [Solute("Ca2+", 2, D=0.79e-9, kielland_a=6.0),
           Solute("OH-", -1, D=5.30e-9, kielland_a=3.5),
           Solute("CaOH+", 1, D=1.0e-9, kielland_a=3.5)]   # a(CaOH+) assumed like OH-
PHASES = [Phase("CH", VM_CH)]


def reactions(T):
    ksp = from_molL_scale(KSP_L, 3)
    diss, prec = dissolution_precipitation(0, {0: 1, 1: 2}, K_DISS298, DH_DISS, ksp, DH_RX, "CH")
    k_caoh = from_molL_scale(K_CAOH_L, -1)
    cx = Reaction(HOMO, {0: 1, 1: 1}, {2: 1}, k298=K2, name="Ca+OH")
    return [diss, prec, cx, reverse(cx, k_caoh, name="CaOH")]


def pack_spheres(n, d_vox, phi, rng):
    """Random sequential addition of monodisperse spheres (diameter in voxels), periodic box."""
    r = d_vox / 2.0
    n_target = int(phi * n ** 3 / (4.0 / 3.0 * math.pi * r ** 3))
    cents = np.empty((n_target, 3))
    k, tries = 0, 0
    while k < n_target and tries < 300 * n_target:
        c = rng.random(3) * n
        if k:
            d = np.abs(cents[:k] - c)
            d = np.minimum(d, n - d)
            if (d ** 2).sum(1).min() < (2 * r) ** 2:
                tries += 1
                continue
        cents[k] = c
        k += 1
    return cents[:k], r


def digitize(cents, r, n):
    """Voxel is solid when its centre lies within r of a sphere centre (periodic box)."""
    solid = np.zeros((n, n, n), dtype=bool)
    span = int(2 * r + 3)
    ii = np.arange(span)
    I, J, K = np.meshgrid(ii, ii, ii, indexing="ij")
    for c in cents:
        base = np.floor(c - r - 1).astype(int)
        d2 = (base[0] + I + 0.5 - c[0]) ** 2 + (base[1] + J + 0.5 - c[1]) ** 2 + (base[2] + K + 0.5 - c[2]) ** 2
        ins = d2 <= r * r
        solid[(base[0] + I[ins]) % n, (base[1] + J[ins]) % n, (base[2] + K[ins]) % n] = True
    return solid


def voxel_face_area(solid):
    """Number of solid/empty voxel faces (staircase area of the digitized particles)."""
    return sum(int((solid != np.roll(solid, 1, axis=ax)).sum()) for ax in range(3))


def thermo_reference(T):
    """Solve Ksp(T), K(CaOH+) and electroneutrality with the same activity model as the engine.
    Ksp follows van't Hoff with dH_rx (the lattice gets this automatically from k+/k-(T))."""
    act = Activity("edh")
    z2 = [s.charge ** 2 for s in SOLUTES]
    ka = [s.kielland_a for s in SOLUTES]
    ksp, kc = vanthoff(from_molL_scale(KSP_L, 3), DH_RX, T), from_molL_scale(K_CAOH_L, -1)

    def eqs(x):
        g = act.gamma(x, z2, ka, T)
        ca, oh, caoh = x
        return [g[0] * ca * (g[1] * oh) ** 2 - ksp,
                g[2] * caoh / (g[0] * ca * g[1] * oh) - kc,
                2 * ca + caoh - oh]

    ca, oh, caoh = fsolve(eqs, [16.0, 36.0, 8.0], xtol=1e-12)
    g = act.gamma([ca, oh, caoh], z2, ka, T)
    return ca, oh, caoh, g


def run_case(n, d_vox, T, xi, t_end, engine, mix_style="mean", transport="mix", seed=1, tau_max=0.02):
    rng = np.random.default_rng(seed)
    cents, r = pack_spheres(n, d_vox, PHI_TARGET, rng)
    solid = digitize(cents, r, n)
    sim = Simulation(LAM, n, n, n, SOLUTES, PHASES, reactions(T), xi, T=T, transport=transport,
                     mix_style=mix_style, p_max=1.0, activity="edh", seed=seed, engine=engine, tau_max=tau_max)
    sim.set_solids(0, solid)
    n_int = sim.n_interface(0)
    geo = dict(phi=solid.mean(), n_spheres=len(cents),
               S_model=n_int * LAM ** 2, S_vox=voxel_face_area(solid) * LAM ** 2,
               S_smooth=len(cents) * math.pi * (d_vox * LAM) ** 2)
    t0 = time.perf_counter()
    h = sim.run(t_end, sample_every=1)
    wall = time.perf_counter() - t0
    return sim, h, geo, wall


def analyse(h, sim, geo, t_rate=0.15, t_eq_frac=2.0 / 3.0):
    xi, nl = sim.xi, max(sim.n_liq, 1)
    t = h["t"]
    tot_ca = (h["totals"][:, 0] + h["totals"][:, 2]) * xi * LAM ** 3        # mol of CH dissolved
    m = t <= t_rate
    rate = np.polyfit(t[m], tot_ca[m], 1)[0] / geo["S_model"] * 1e6        # umol m^-2 s^-1
    m = t >= t_eq_frac * t[-1]
    c_free = h["totals"][m, 0].mean() * xi / nl
    c_oh = h["totals"][m, 1].mean() * xi / nl
    c_caoh = h["totals"][m, 2].mean() * xi / nl
    return rate, c_free, c_oh, c_caoh


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100, help="lattice points per side")
    ap.add_argument("--d", type=float, default=4.2, help="sphere diameter in voxels")
    ap.add_argument("--xi", type=float, default=0.5,
                    help="mol per cell; with mean mixing it only sets the N(N-1) bias (~1/N_OH)")
    ap.add_argument("--t-end", type=float, default=120.0,
                    help="simulated time, s (relaxation ~5-7.5 s; average over the last third)")
    ap.add_argument("--tau-max", type=float, default=0.02,
                    help="cap on tau, s: the complexation fixed point carries an error ~ k_reverse*tau (1.2/s)")
    ap.add_argument("--numpy", action="store_true", help="force the NumPy engine")
    ap.add_argument("--walk", action="store_true", help="random-walk transport demo (small lattice)")
    ap.add_argument("--multinomial", action="store_true", help="complete mixing with multinomial cell counts")
    args = ap.parse_args(argv)
    engine = "numpy" if args.numpy else "auto"
    print(f"engine: {engine}" + ("" if HAS_CPP or engine == 'numpy' else "  (C++ kernel missing -> NumPy)"))

    if args.walk:
        # Random-walk transport on a small lattice (tau_t = lam^2/(6 D) is small, so this is
        # far more expensive than complete mixing).  Diffusion across a pore (lam^2/D ~ 1e-4 s)
        # is much faster than the reaction (~4 s), so the trajectory must match complete mixing.
        n, lam_w, xi_w, t_w = 24, 2.5e-6, 2.0, 2.0
        rng = np.random.default_rng(7)
        cents, r = pack_spheres(n, args.d, PHI_TARGET, rng)
        solid = digitize(cents, r, n)
        res = {}
        print(f"walk demo: {n}^3 lattice, lambda = {lam_w*1e6:g} um, xi = {xi_w:g}, t_end = {t_w:g} s, 298.15 K")
        for transport, style in (("mix", "mean"), ("walk", "multinomial")):
            sim = Simulation(lam_w, n, n, n, SOLUTES, PHASES, reactions(298.15), xi_w, T=298.15,
                             transport=transport, mix_style=style, p_max=1.0, activity="edh", seed=3, engine=engine)
            sim.set_solids(0, solid)
            t0 = time.perf_counter()
            h = sim.run(t_w, sample_every=200)
            wall = time.perf_counter() - t0
            tot = h["totals"][-1]
            c_tot = (tot[0] + tot[2]) * xi_w / max(sim.n_liq, 1)
            res[transport] = c_tot
            print(f"  {transport:4s} ({style:11s}): {sim.nsteps} steps, {wall / max(sim.nsteps, 1) * 1e3:.2f} ms/step, "
                  f"tau = {h['tau'][-1]:.2e} s, total Ca at {h['t'][-1]:.2f} s = {c_tot:.3f} mmol/L, overdraft {sim.overdraft}")
        print(f"  difference (walk - mix): {res['walk'] - res['mix']:+.3f} mmol/L")
        return

    print(f"\ngeometry: {args.n}^3 lattice, lambda = {LAM*1e6:g} um, spheres d = {args.d:g} voxels, "
          f"target phi = {PHI_TARGET}")
    ref_T = {T: thermo_reference(T) for T in (293.15, 298.15, 303.15)}
    print("thermodynamic reference (EDH + Kielland), per temperature:")
    for T, (ca, oh, caoh, g) in ref_T.items():
        print(f"  T = {T:.2f} K: free Ca {ca:.2f}, OH {oh:.2f}, CaOH+ {caoh:.2f} mmol/L -> total Ca "
              f"{ca + caoh:.2f} mmol/L   gamma(Ca2+, OH-, CaOH+) = ({g[0]:.3f}, {g[1]:.3f}, {g[2]:.3f})")

    style = "multinomial" if args.multinomial else "mean"
    print(f"\nrunning: xi = {args.xi:g} mol/cell, complete mixing ({style}), t_end = {args.t_end:g} s\n")
    print(f"{'T (K)':>7s} {'phi':>6s} {'S/V model':>10s} {'S/V voxel':>10s} {'S/V smooth':>10s} "
          f"{'rate sim':>9s} {'rate tgt':>9s} {'diff':>7s} {'tot.Ca sim':>11s} {'tot.Ca ref':>11s} {'diff':>7s} "
          f"{'steps':>7s} {'ms/step':>8s}")
    for T in (293.15, 298.15, 303.15):
        sim, h, geo, wall = run_case(args.n, args.d, T, args.xi, args.t_end, engine, mix_style=style,
                                     tau_max=args.tau_max)
        rate, cf, coh, cc = analyse(h, sim, geo)
        ca, oh, caoh, g = ref_T[T]
        V = (args.n * LAM) ** 3
        print(f"{T:7.2f} {geo['phi']:6.3f} {geo['S_model']/V*1e-6:10.3f} {geo['S_vox']/V*1e-6:10.3f} "
              f"{geo['S_smooth']/V*1e-6:10.3f} {rate:9.2f} {RATE_TARGET[T]:9.2f} {(rate/RATE_TARGET[T]-1)*100:6.1f}% "
              f"{cf + cc:11.2f} {ca + caoh:11.2f} {((cf + cc)/(ca + caoh) - 1)*100:6.1f}% "
              f"{sim.nsteps:7d} {wall / max(sim.nsteps, 1) * 1e3:8.2f}")
        if sim.overdraft:
            print(f"      WARNING: {sim.overdraft} cells could not be paid for (lower p_max or xi)")
    print("\n(S/V in um^-1; rates in umol m^-2 s^-1 per MODEL interface area, i.e. n_interface*lambda^2;\n"
          " concentrations in mmol/L of pore solution)")


if __name__ == "__main__":
    main()
