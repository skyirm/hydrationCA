"""Verification of the NumPy reference engine against Bullard (2007), Examples 1, 3, 5 and 6.

Run:  python -m hydratica.verify_2007
"""
import math
import time
import numpy as np

from .chemistry import Solute, Phase, Reaction, HOMO, DISS, dissolution_precipitation, vanthoff
from .numpy_engine import NumPyEngine

LAM = 3e-6          # m
XI = 0.025          # mol per cell
VM_CH = 3.31e-5     # m3/mol
K_CH_298 = 6.59e-6 * 1e9          # K_eq of Example 5 on the mol/m3 scale (4 c^3 = K)
DH_RX = -17.88e3                  # J/mol
DH_DISS = 57.48e3                 # J/mol  (=> dH_prec* = 75.36 kJ/mol, Example 6)


def slab_engine(solutes, phases, reactions, **kw):
    """30 um cube, lambda = 3 um, a 15 um (5-layer) slab of solid, periodic."""
    eng = NumPyEngine(LAM, 10, 10, 10, solutes, phases, reactions, XI, **kw)
    mask = np.zeros((10, 10, 10), dtype=bool)
    mask[2:7, :, :] = True
    eng.set_solids(0, mask.ravel())
    return eng


def example1(c0_molL, p_max=30.0, seed=1):
    """Homogeneous first-order A -> M, k = 5e-5 s^-1, complete mixing, one half-life."""
    k = 5e-5
    rxn = Reaction(HOMO, {0: 1}, {1: 1}, k298=k, name="A->M")
    eng = NumPyEngine(LAM, 10, 10, 10, [Solute("A"), Solute("M")], [Phase("inert", VM_CH)], [rxn], XI,
                      transport="mix", p_max=p_max, seed=seed)
    eng.set_concentration(0, c0_molL * 1000.0)
    h = eng.run(math.log(2.0) / k, sample_every=25)
    t, nA = h["t"][1:], h["totals"][1:, 0]
    k_s = -np.polyfit(t, np.log(nA), 1)[0]
    return k_s, eng.nsteps


def example3(p_max=30.0, t_end=3000.0, seed=2):
    """Planar dissolution B(s) -> B(aq), k = 5 umol m^-2 s^-1; rate is constant while the
    first layer lasts (each layer needs Nfull/(k/(xi lam)) ~ 9000 s)."""
    rxn = Reaction(DISS, {}, {0: 1}, phase=0, k298=5e-6, name="B(s)->B")
    eng = slab_engine([Solute("B")], [Phase("B(s)", VM_CH)], [rxn], p_max=p_max, seed=seed)
    h = eng.run(t_end, sample_every=20)
    t, mol = h["t"][1:], h["totals"][1:, 0] * XI * LAM ** 3
    slope = np.polyfit(t, mol, 1)[0]          # mol of B dissolved per second (> 0)
    S = h["n_iface"][-1, 0] * LAM ** 2
    return slope, slope / S, int(h["n_iface"][-1, 0]), eng.Nfull[0]


def ch_slab(T=298.15, c_Ca0=0.0, t_end=2000.0, activity="ideal", seed=3):
    """Reversible CH dissolution (Example 5) and its 308 K variant (Example 6).
    Relaxation time towards equilibrium ~ 45 s (3 k+ S/V / c_eq), so the average is
    taken over the second half of a 2000 s run."""
    solutes = [Solute("Ca2+", 2, kielland_a=6.0), Solute("OH-", -1, kielland_a=3.5)]
    diss, prec = dissolution_precipitation(0, {0: 1, 1: 2}, 0.66e-6, DH_DISS, K_CH_298, DH_RX, "CH")
    eng = slab_engine(solutes, [Phase("CH", VM_CH)], [diss, prec], T=T, activity=activity, seed=seed)
    if c_Ca0 > 0:
        eng.set_concentration(0, c_Ca0)
        eng.set_concentration(1, 2 * c_Ca0)
    h = eng.run(t_end, sample_every=5)
    t = h["t"]
    cCa = h["totals"][:, 0] * XI / eng.n_liq
    avg = cCa[t >= t_end / 2.0].mean()
    return avg, h, eng


def main():
    print(f"lambda = {LAM*1e6:g} um, xi = {XI:g} mol/cell, "
          f"Nfull(CH) = {round(1/(XI*VM_CH)):d} cells/site")
    print("\n=== Example 1: homogeneous A -> M, k = 5e-5 s^-1 (complete mixing) ===")
    for c0, paper in ((15.0, 5.0001e-5), (1.5, 4.9942e-5)):
        t0 = time.perf_counter()
        k_s, n = example1(c0)
        occ = c0 * 1000 / XI
        print(f"  c0 = {c0:>4g} mol/L (occupancy {occ:.0e}/site): k_s = {k_s:.5e} s^-1  "
              f"({(k_s/5e-5-1)*100:+.4f}%)   paper {paper:.5e};  {n} steps, {time.perf_counter()-t0:.1f} s")

    print("\n=== Example 3: planar dissolution, k = 5 umol m^-2 s^-1 ===")
    t0 = time.perf_counter()
    slope, k_s, n_int, nfull = example3()
    print(f"  interface sites = {n_int} (paper 200), S = {n_int*LAM**2*1e12:.0f} um^2 (paper 1800)")
    print(f"  slope = {slope:.4e} mol/s   (paper -8.997e-15; exact 200*k/(xi lam)*xi lam^3 = "
          f"{-200*5e-6/(XI*LAM)*XI*LAM**3:.4e})")
    print(f"  k_s   = {k_s*1e6:.4f} umol m^-2 s^-1   (paper 4.998)   {time.perf_counter()-t0:.1f} s")

    print("\n=== Example 5: CH(s) <=> Ca2+ + 2OH-, K = 6.59e-6 (mol/L)^3 ===")
    c_eq_exact = (K_CH_298 / 4.0) ** (1 / 3.0)
    for label, kw, paper in (("from pure water (dissolution)", dict(), 11.81),
                             ("from c_Ca = 23.6 mmol/L (precipitation)", dict(c_Ca0=23.6), 11.81),
                             ("from pure water, Davies activity", dict(activity="davies"), 19.1)):
        t0 = time.perf_counter()
        avg, h, eng = ch_slab(**kw)
        t, cCa = h["t"], h["totals"][:, 0] * XI / eng.n_liq
        print(f"  {label:42s}: c_Ca,eq = {avg:.2f} mmol/L  (paper {paper}; "
              f"ideal exact {c_eq_exact:.2f})  [{eng.nsteps} steps, {time.perf_counter()-t0:.1f} s; "
              f"c(t=0..end: {cCa[0]:.1f} -> {cCa[-1]:.1f} mol/m3]")

    print("\n=== Example 6: T = 308.15 K ===")
    K308 = vanthoff(K_CH_298, DH_RX, 308.15)
    avg, h, eng = ch_slab(T=308.15)
    print(f"  K(308) = {K308/1e9:.3e} (mol/L)^3 (paper 5.22e-6);  c_Ca,eq = {avg:.2f} mmol/L "
          f"(paper 10.93; exact {(K308/4)**(1/3.):.2f})")


if __name__ == "__main__":
    main()
