"""Verification of the NumPy reference engine against Bullard (2007): the ideal diffusion of section
3.1 (Fig. 1) and Examples 1, 3, 5 and 6.

Run:  python -m hydratica.verify_2007
"""
import math
import time
import numpy as np

from .chemistry import Solute, Phase, Reaction, HOMO, DISS, dissolution_precipitation, vanthoff
from .numpy_engine import NumPyEngine
from .simulation import Simulation, HAS_CPP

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


# ---- Bullard 2007, section 3.1 (Fig. 1): diffusion of NaCl in a 100 um cell -- its IDEAL part -----------
# Cell X = 100 um, Y = Z = 10 um, lam = 2 um, xi = 2e-5 mol/L per cell, pure water at t = 0, 150 and
# 50 mmol/L at the two ends for t > 0; D(Na+) = 1334, D(Cl-) = 2033 um^2/s at infinite dilution.
EX31_LAM, EX31_XI, EX31_NX, EX31_NT = 2e-6, 0.02, 50, 5     # paper values; xi = 2e-5 mol/L = 0.02 mol/m^3
EX31_D = (1334.0, 2033.0)                                    # um^2 s^-1 [paper]
EX31_C0, EX31_C1 = 150.0, 50.0                               # mmol/L [paper]


def ideal_profile(x_um, t, D_um2s, L_um=98.0, nterm=80):
    """Ideal (uncoupled) 1D diffusion between two reservoirs, c0 at x = 0 and c1 at x = L, pure
    water at t = 0: the series solution in mmol/L (x_um, L_um in um, D in um^2/s).  The end
    lattice sites are the reservoirs, so the lattice spans 0-98 um."""
    c = EX31_C0 + (EX31_C1 - EX31_C0) * x_um / L_um
    for n in range(1, nterm + 1):
        c = c - 2.0 * (EX31_C0 - EX31_C1 * (-1.0) ** n) / (n * np.pi) * np.sin(n * np.pi * x_um / L_um) \
            * math.exp(-D_um2s * (n * np.pi / L_um) ** 2 * t)
    return c


def nacl_cell(engine="numpy", tau=math.inf, seed=5, transport="diffuse"):
    """The lattice of section 3.1: 50 x 5 x 5 sites of 2 um, Na+ and Cl- with their infinite-dilution
    diffusivities [paper]; the end sites are reservoirs at 150 and 50 mmol/L (our choice of where the
    paper's boundary at x = 100 um falls: half a site beyond the last site)."""
    sim = Simulation(EX31_LAM, EX31_NX, EX31_NT, EX31_NT,
                     [Solute("Na+", 1, D=EX31_D[0] * 1e-12), Solute("Cl-", -1, D=EX31_D[1] * 1e-12)],
                     [Phase("inert", VM_CH)], [], EX31_XI, transport=transport, engine=engine, seed=seed, tau_max=tau)
    val = np.zeros((EX31_NX, EX31_NT, EX31_NT))
    val[0], val[-1] = EX31_C0, EX31_C1
    ends = np.zeros(val.shape, dtype=bool)
    ends[0] = ends[-1] = True
    for sp in range(2):
        assert sim.fix_concentration(sp, ends, val) == 2 * EX31_NT ** 2
    return sim, val


def profile_deviation(sim, t):
    """Largest deviation of the plane-mean profiles (mmol/L) from the ideal series solution at time t."""
    x = np.arange(EX31_NX) * EX31_LAM * 1e6
    return max(float(np.abs(sim.Ns[sp].reshape(EX31_NX, EX31_NT, EX31_NT).mean(axis=(1, 2))[1:-1] * EX31_XI
                              - ideal_profile(x[1:-1], t, D)).max()) for sp, D in enumerate(EX31_D))


def example31(engine="numpy", tau=5e-3, times=(0.2, 1.0), seed=5):
    """Implicit diffusion with steps of tau (= 5 ms: 15 x the random-walk limit of Cl-).  Returns
    {t: deviation} and the step count: the backward-Euler error plus the multinomial noise."""
    sim, _ = nacl_cell(engine, tau, seed)
    out = {}
    for t in times:
        sim.run(t)
        out[t] = profile_deviation(sim, t)
    return out, sim.nsteps, sim


def example31_solver_error(engine="numpy", taus=(5e-3, 1e-2, 2e-2, 5e-2), t=0.2):
    """The backward-Euler step alone (diffuse_field chained, no resampling) against the series: the
    time-discretization error at t, for each tau (first order in tau)."""
    sim, _ = nacl_cell(engine)
    N0 = sim.Ns.copy()
    out = {}
    for tau in taus:
        sim.Ns = N0
        for _ in range(int(round(t / tau))):
            for sp in range(2):
                Ns = sim.Ns
                Ns[sp] = sim.diffuse_field(sp, tau)
                sim.Ns = Ns
        out[tau] = profile_deviation(sim, t)
    return out


def example31_walk(times=(0.2, 1.0), seed=5):
    """The paper's own algorithm, the random walk at its step limit lam^2 / (6 D) (C++ kernel: about
    3000 steps per simulated second).  The walk has no reservoirs: the end sites are reset to the
    reservoir values after every step."""
    sim, val = nacl_cell("cpp", seed=seed, transport="walk")
    ends = np.zeros((EX31_NX, EX31_NT, EX31_NT), dtype=bool)
    ends[0] = ends[-1] = True
    out = {}
    for t in times:
        while sim.t < t - 1e-12:
            if sim.core.step(min(t, sim.t + sim.core.tau_t)) == 0.0:
                break
            Ns = sim.core.get_Ns()
            Ns[:, ends.ravel()] = val[ends] / EX31_XI
            sim.core.set_Ns(Ns)
        out[t] = profile_deviation(sim, t)
    return out, sim.nsteps


def main():
    print(f"lambda = {LAM*1e6:g} um, xi = {XI:g} mol/cell, "
          f"Nfull(CH) = {round(1/(XI*VM_CH)):d} cells/site")

    print("\n=== Section 3.1: diffusion of NaCl in a 100 x 10 x 10 um cell, lam = 2 um (Fig. 1) -- ideal part ===")
    x = np.arange(EX31_NX) * EX31_LAM * 1e6
    for t in (0.2, 1.0):
        prof = [ideal_profile(x, t, D) for D in EX31_D]
        txt = ";  ".join(f"{nm}: min {p[1:-1].min():5.1f} at x = {x[1:-1][p[1:-1].argmin()]:.0f} um, c(50 um) = {p[25]:5.1f}"
                         for nm, p in zip(("Na+", "Cl-"), prof))
        print(f"  ideal profiles at t = {t:.1f} s (series solution)  {txt}")
    print(f"  diffusion time L^2/D: {1e4 / EX31_D[0]:.1f} s (Na+), {1e4 / EX31_D[1]:.1f} s (Cl-);  "
          f"random-walk step limit lam^2/(6 D): {4.0 / (6 * EX31_D[0]) * 1e3:.2f} / {4.0 / (6 * EX31_D[1]) * 1e3:.2f} ms")
    tau = 5e-3
    walk_limit = EX31_LAM ** 2 / (6.0 * EX31_D[1] * 1e-12)             # s
    print(f"  implicit diffusion, tau = {tau*1e3:g} ms = {tau / walk_limit:.0f} x the walk limit of Cl-: "
          f"max |profile - series| in mmol/L")
    for engine in (("numpy", "cpp") if HAS_CPP else ("numpy",)):
        t0 = time.perf_counter()
        res, n, sim = example31(engine, tau)
        print(f"    {engine:5s}: " + ",  ".join(f"t = {t:.1f} s: {d:.2f}" for t, d in res.items())
              + f"   [{n} steps, <= {sim.diff_its} CG iterations, {time.perf_counter() - t0:.1f} s]")
    err = example31_solver_error()
    print("    backward-Euler error alone (no resampling), t = 0.2 s: "
          + ",  ".join(f"tau {1e3 * tk:.0f} ms -> {e:.2f}" for tk, e in err.items()) + "  (first order in tau)")
    if HAS_CPP:
        t0 = time.perf_counter()
        res, n = example31_walk()
        print(f"    random walk at its own step limit (C++): " + ",  ".join(f"t = {t:.1f} s: {d:.2f}" for t, d in res.items())
              + f"   [{n} steps, {time.perf_counter() - t0:.1f} s]  -- multinomial noise only")
    print("  paper (Fig. 1, read off the plot): the ideal dashed curves dip to about 5 mmol/L at 0.2 s and 15 mmol/L at 1.0 s.\n"
          "       The 0.2 s curves agree with the stated parameters; the curves labelled 1.0 s are what the\n"
          "       stated D give at t = 0.3 s (minima "
          + ", ".join(f"{ideal_profile(x, 0.3, D)[1:-1].min():.1f}" for D in EX31_D)
          + "): a time label or a diffusivity in the paper is inconsistent.  The simulated, non-ideal\n"
          "       symbols (electrostatic coupling of the two ions, Eqs. 21-26) are NOT reproduced: that coupling is not implemented.")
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
