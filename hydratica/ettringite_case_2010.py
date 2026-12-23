"""Bullard et al. 2010 (MSME 18:025007): ettringite equilibrium versus GEMS.

    ettringite Ca6Al2(SO4)3(OH)12:26H2O <=> 6 Ca2+ + 2 Al(OH)4- + 3 SO4^2- + 4 OH-
        log Ksp = -45.09 (mol/L scale),  dH_rx = +204.5 kJ/mol         [Nagra/PSI, as in the paper]
    Ca2+ + SO4^2- <=> CaSO4^0      log K = 2.44      Ca2+ + OH- <=> CaOH+   log K = 1.22   (mol/L scale)

Activity model: extended Debye-Hueckel with Kielland parameters, as in the paper.  Paper's
reference at 298 K (GEMS, mmol/L): free Ca 1.80, OH 1.29, SO4 0.84, Al(OH)4 0.66; HydratiCA
1.83 / 1.31 / 0.85 / 0.67.  The paper does not give the ettringite rate constant k4 used for
this validation (its Table 3 lists 1e-19 mol m^-2 s^-1 for the paste demo, far too slow to
reach equilibrium in a simulation); k_diss = 1e-8 is used here, which does not affect the
equilibrium.  The simulation starts from a 4x supersaturated stoichiometric solution.

    python -m hydratica.ettringite_case_2010
    python -m hydratica.ettringite_case_2010 --naoh 5     # with 5 mmol/L NaOH (a pH variant)
"""
import argparse
import math
import time

import numpy as np
from scipy.optimize import fsolve

from .chemistry import (Solute, Phase, Reaction, HOMO, from_molL_scale, dissolution_precipitation,
                        reverse, Activity, vanthoff)
from .simulation import Simulation, HAS_CPP

LAM, XI = 3e-6, 0.5
VM_ETTR = 70.7e-6                        # m3/mol (M = 1255 g/mol, density 1.77 g/cm3)
KSP_L, DH_ETTR = 10 ** -45.09, 204.5e3   # J/mol
K_CASO4_L, K_CAOH_L = 10 ** 2.44, 10 ** 1.22
K_DISS = 1e-8                            # mol m^-2 s^-1, OUR CHOICE (see docstring)
GEMS = dict(ca=1.80, oh=1.29, so4=0.84, al=0.66)          # mmol/L, from the paper
HYDRATICA_PAPER = dict(ca=1.83, oh=1.31, so4=0.85, al=0.67)

#          Ca2+        Al(OH)4-       SO4^2-        OH-          CaSO4^0     CaOH+        Na+
Z2 = [4,          1,             4,            1,           0,          1,           1]
KA = [6.0,        3.5,           4.0,          3.5,         3.0,        3.5,         4.0]   # Al(OH)4-: assumed
CA, AL, SO4, OH, CASO4, CAOH, NA = range(7)


def species():
    return [Solute(n, z, kielland_a=a) for n, z, a in zip(
        ["Ca2+", "Al(OH)4-", "SO4^2-", "OH-", "CaSO4^0", "CaOH+", "Na+"],
        [2, -1, -2, -1, 0, 1, 1], KA)]


def reactions(T):
    n_stoich = 15
    ksp = vanthoff(from_molL_scale(KSP_L, n_stoich), DH_ETTR, T)
    diss, prec = dissolution_precipitation(0, {CA: 6, AL: 2, SO4: 3, OH: 4}, K_DISS, 0.0, ksp, DH_ETTR, "ettr")
    cx1 = Reaction(HOMO, {CA: 1, SO4: 1}, {CASO4: 1}, k298=0.02)
    cx2 = Reaction(HOMO, {CA: 1, OH: 1}, {CAOH: 1}, k298=0.02)
    return [diss, prec, cx1, reverse(cx1, from_molL_scale(K_CASO4_L, -1)),
            cx2, reverse(cx2, from_molL_scale(K_CAOH_L, -1))]


def reference(T=298.15, naoh=0.0):
    """Free concentrations (mmol/L) from Ksp, both complexations and the atom balances of a
    stoichiometric ettringite dissolution (+ NaOH), with the same activity model as the engine."""
    act = Activity("edh")
    ksp = vanthoff(from_molL_scale(KSP_L, 15), DH_ETTR, T)
    k1, k2 = from_molL_scale(K_CASO4_L, -1), from_molL_scale(K_CAOH_L, -1)

    def eqs(x):                           # x in mol/m3
        ca, al, so4, oh, c1, c2 = x
        g = act.gamma(np.concatenate([x[:4], [c1, c2, naoh]]), Z2, KA, T)   # Na+ counts in I
        return [6 * math.log(g[0] * ca) + 2 * math.log(g[1] * al) + 3 * math.log(g[2] * so4) + 4 * math.log(g[3] * oh)
                - math.log(ksp),
                math.log(g[4] * c1 / (g[0] * ca * g[2] * so4)) - math.log(k1),
                math.log(g[5] * c2 / (g[0] * ca * g[3] * oh)) - math.log(k2),
                (ca + c1 + c2) / 6 - al / 2,
                (so4 + c1) / 3 - al / 2,
                oh + c2 - 4 * al / 2 - naoh]
    ca, al, so4, oh, c1, c2 = fsolve(eqs, [1.8, 0.66, 0.84, 1.29 + naoh, 0.15, 0.04], xtol=1e-12)
    return dict(ca=ca, oh=oh, so4=so4, al=al, caso4=c1, caoh=c2)


def run(T=298.15, naoh=0.0, n=16, t_end=200.0, supersat=4.0, engine="auto", seed=1):
    ref0 = reference(T, 0.0)              # stoichiometric ratios from the pure-water reference
    x0 = supersat * ref0["al"] / 2.0 / XI                       # cells per site: 6 x0 etc.
    sim = Simulation(LAM, n, n, n, species(), [Phase("ettringite", VM_ETTR)], reactions(T), XI, T=T,
                     transport="mix", mix_style="mean", activity="edh", seed=seed, engine=engine,
                     tau_max=0.02)
    mask = np.zeros((n, n, n), dtype=bool)
    mask[6:10] = True                                            # a 4-layer slab, periodic
    sim.set_solids(0, mask)
    for s, nu in ((CA, 6), (AL, 2), (SO4, 3), (OH, 4)):
        sim.set_concentration(s, nu * x0 * XI)
    if naoh:
        sim.set_concentration(NA, naoh)
        Ns = sim.Ns
        Ns[OH, ~sim.is_full()] += naoh / XI
        sim.Ns = Ns
    t0 = time.perf_counter()
    h = sim.run(t_end, sample_every=20)
    return sim, h, time.perf_counter() - t0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--naoh", type=float, default=0.0, help="mmol/L of NaOH added")
    ap.add_argument("--t-end", type=float, default=1000.0,
                    help="simulated time, s: the approach to equilibrium slows as the 15th-order"
                         " precipitation loses its driving force (200 s is not enough)")
    ap.add_argument("--numpy", action="store_true")
    args = ap.parse_args(argv)
    engine = "numpy" if args.numpy else "auto"
    print(f"engine: {engine}" + ("" if HAS_CPP or engine == "numpy" else "  (C++ kernel missing -> NumPy)"))
    print(f"ettringite, 16^3 sites, lambda = {LAM*1e6:g} um, xi = {XI:g}, k_diss = {K_DISS:g} (choice), "
          f"T = 298.15 K, NaOH = {args.naoh:g} mmol/L, start {4}x supersaturated\n")
    sim, h, wall = run(naoh=args.naoh, t_end=args.t_end, engine=engine)
    nl, t = max(sim.n_liq, 1), h["t"]
    m = t >= t[-1] / 2
    c = h["totals"][m].mean(axis=0) * XI / nl
    ref = reference(298.15, args.naoh)
    print(f"  {sim.nsteps} steps for {t[-1]:.0f} s ({wall:.1f} s), overdraft {sim.overdraft}; "
          f"solid cells {h['solid'][0, 0]:.0f} -> {h['solid'][-1, 0]:.0f}")
    print(f"  {'species':10s} {'lattice':>8s} {'fsolve':>8s} {'GEMS(paper)':>12s} {'HydratiCA(paper)':>17s}   mmol/L")
    rows = [("Ca2+", CA, "ca"), ("OH-", OH, "oh"), ("SO4^2-", SO4, "so4"), ("Al(OH)4-", AL, "al"),
            ("CaSO4^0", CASO4, "caso4"), ("CaOH+", CAOH, "caoh")]
    for name, idx, key in rows:
        print(f"  {name:10s} {c[idx]:8.3f} {ref[key]:8.3f} "
              f"{(GEMS[key] if key in GEMS else float('nan')):12.3f} "
              f"{(HYDRATICA_PAPER[key] if key in HYDRATICA_PAPER else float('nan')):17.3f}")
    dev = max(abs(c[idx] - ref[key]) for _, idx, key in rows[:4])
    print(f"\n  max |lattice - fsolve| = {dev:.3f} mmol/L (consistency; target <= 0.05)")
    if args.naoh:
        print("  (GEMS / HydratiCA values from the paper are for pure water: not comparable here)")
    else:
        dev_gems = max(abs(c[idx] - GEMS[key]) for _, idx, key in rows[:4])
        print(f"  max |lattice - GEMS|   = {dev_gems:.3f} mmol/L (activity-model difference vs GEMS)")


if __name__ == "__main__":
    main()
