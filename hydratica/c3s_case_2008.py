"""C3S hydration by the through-solution mechanism (Bullard 2008, JACS 91:2088); the mechanism
qualitatively -- several inputs are not given in the paper.

Solids : C3S, metastable C-S-H(m) C3S2H3, C-S-H(I) CSH4 (Ca/Si 1), C-S-H(II) C2SH5 (Ca/Si 2), CH
Solutes: Ca2+, H2SiO4^2-, OH-            (no homogeneous reactions, as in the paper)

Rate constants at 298 K from Table II of the paper (K = k+/k- on the mol/L scale):
  1  C3S + 3H2O <=> 3Ca2+ + H2SiO4^2- + 4OH-         k+ = 1.0e-5,  k- = 3.3e-4
  2  C-S-H(m) <=> 3Ca2+ + 2H2SiO4^2- + 2OH-          k+ = 2.9e-7,  k- = 4.0e-10
  3  C-S-H(I) <=> Ca2+ + H2SiO4^2- + 3H2O            k+ = 1.6e-7,  k- = 1.33
  4  C-S-H(II) <=> 2Ca2+ + H2SiO4^2- + 2OH- + 3H2O   k+ = 1.9e-8,  k- = 1.32e4
  5  CH <=> Ca2+ + 2OH-                               k+ = 3.23e-5, k- = 0.7586
Molar volumes from Table I (cm3/mol): 72.40, 100.0, 85.73, 161.2, 33.08.

OUR CHOICES where the paper is silent (see PROGRESS.md):
  * The paper says C-S-H(m) covers the C3S surface "within seconds after wetting" and that the
    C3S dissolution rate is inversely proportional to the volume fraction of C-S-H(m) and to
    [Ca2+][OH-], but gives neither the layer formation route nor the function.  Here the layer is
    an INITIAL CONDITION: a fraction G_COAT (by volume) of every C3S surface site is hydrolysed
    to C-S-H(m) in place, and the C3S rate is multiplied by phi0 / (phi0 + phi_m), phi_m being the
    volume fraction of m averaged over the site and its neighbours, phi0 = 1e-3.  The layer then
    dissolves at the paper's k+ = 2.9e-7 and the C3S rate recovers.  The [Ca][OH] term is not
    implemented.
  * Nucleation: C-S-H(I)/(II) on the C3S / C-S-H(m) surfaces, CH in the pore solution, with the
    classical barrier W* = 2e9 K^3 (as Example 7 of Bullard 2007).  k0 puts rho_nuc = 0.1 /s at
    SI = 20 (C-S-H(I)), 8 (C-S-H(II)) and 2.5 (CH, i.e. Ca ~ 28 mM, so that CH buffers the solution
    near the paper's ~22 mM); at most a fraction 0.1 / 0.002 of the eligible sites nucleates per step.
    These are our choices: the paper gives no nucleation kinetics.
  * C-S-H(I)/(II) is a porous gel: a site may hold at most 60 % of it by volume (PACK_CSH); the
    excess grows outward.  With dense products the surface layer closes and C3S stops dissolving
    (passivation by a full layer, Bullard's interface rule) at alpha ~ 0.44.
  * Complete mixing (explicit diffusion at lambda = 1 um would need ~1e9 steps for 10 h, so the
    paper's phase-dependent transport factors are not represented), ideal activities, xi = 5.

    python -m hydratica.c3s_case_2008 [--quick] [--hours 10] [--numpy]
"""
import argparse
import math
import time

import numpy as np

from .chemistry import Solute, Phase, Reaction, DISS, Nucleation, reverse
from .ch_case_2010 import pack_spheres, digitize
from .simulation import Simulation, HAS_CPP

LAM, XI = 1e-6, 5.0
RHO_C3S = 3.21                                   # g/cm3 (Table I)
PHI0 = 1e-3                                      # our choice
G_COAT = 0.10                                    # our choice: initial layer, volume fraction of a surface site
W_NUC = 2.0e9                                    # K^3, as Bullard 2007 Example 7
T_REF = 298.15
PACK_CSH = 0.6                                   # our choice: a C-S-H site holds at most 60 % solid (gel
                                                 # porosity); a dense layer would passivate C3S at alpha ~ 0.44

#                     Ca2+        H2SiO4^2-    OH-
SOLUTES = [Solute("Ca2+", 2, D=0.72e-9, kielland_a=6.0),
           Solute("H2SiO4^2-", -2, D=0.70e-9, kielland_a=4.0),
           Solute("OH-", -1, D=5.28e-9, kielland_a=3.5)]
CA, SI, OH = 0, 1, 2
C3S, CSM, CSI, CSII, CH = range(5)
PHASES = [Phase("C3S", 72.40e-6), Phase("C-S-H(m)", 100.0e-6),
          Phase("C-S-H(I)", 85.73e-6, packing=PACK_CSH), Phase("C-S-H(II)", 161.2e-6, packing=PACK_CSH),
          Phase("CH", 33.08e-6)]

# OUR CHOICES for the nucleation kinetics (the paper gives none).  k0 of Eq. 19 is chosen so that a
# site has rho_nuc = RHO_NUC when the saturation index reaches SI_NUC[phase] at the composition
# C_NUC[phase]; with W* = 2e9 the rate is a cliff around that index.  C-S-H nucleates on the C3S /
# C-S-H(m) surfaces (product layers grow outward from the grains), CH homogeneously in the pore
# solution (discrete crystals).  p_nuc bounds the fraction of eligible sites that may nucleate in one
# step -- with a cliff-shaped rate this, not k0, fixes the number of nuclei: ~0.1 of the surface
# sites of C-S-H, ~0.002 of the pore sites of CH per step while the solution is above the threshold.
RHO_NUC = 0.1                                    # s^-1 per site at the threshold
SI_NUC = {CSI: 20.0, CSII: 8.0, CH: 2.5}         # CH at 2.5: Ca ~ 28 mM, so CH buffers Ca near the
C_NUC = {CSI: {CA: 20.0, SI: 0.12, OH: 40.0},    # paper's ~22 mM instead of running to ~70 mM
         CSII: {CA: 25.0, SI: 0.018, OH: 50.0},  # mol m^-3; only the reactants of the pair matter
         CH: {CA: 27.8, SI: 0.0, OH: 55.6}}
NUCLEATION = {CSI: dict(mode="hetero", phases=(C3S, CSM), p_nuc=0.1),
              CSII: dict(mode="hetero", phases=(C3S, CSM), p_nuc=0.1),
              CH: dict(mode="homo", p_nuc=0.002)}


def _to_si(K_L, n):
    """Equilibrium constant from the mol/L scale to the mol/m3 scale (n = sum of nu)."""
    return K_L * 1000.0 ** n


def k0_for(phase, products, T=T_REF):
    """k0 of Eq. 19 such that rho_nuc = RHO_NUC at SI = SI_NUC[phase] for the composition C_NUC[phase]
    (rho_nuc = k_nuc xi^(n-1) prod (c/xi)^nu = k_nuc prod c^nu / xi)."""
    prod = 1.0
    for s, nu in products.items():
        prod *= C_NUC[phase][s] ** nu
    k_nuc = RHO_NUC * XI / prod
    return k_nuc * math.exp(W_NUC / (T ** 3 * math.log(SI_NUC[phase]) ** 2))


def reactions(T=T_REF):
    rxns = []
    # 1. C3S dissolution (Table II k+), slowed by the metastable layer
    rxns.append(Reaction(DISS, {}, {CA: 3, SI: 1, OH: 4}, C3S, k298=1.0e-5, name="C3S",
                         diss_modifier=PHI0, layer_phase=CSM))
    # 2-5. reversible pairs: k_diss from Table II, K = k+/k- (mol/L scale) converted to SI
    for phase, products, k_diss, K_L, name in (
            (CSM, {CA: 3, SI: 2, OH: 2}, 2.9e-7, 7.25e2, "C-S-H(m)"),
            (CSI, {CA: 1, SI: 1}, 1.6e-7, 1.20e-7, "C-S-H(I)"),
            (CSII, {CA: 2, SI: 1, OH: 2}, 1.9e-8, 1.44e-12, "C-S-H(II)"),
            (CH, {CA: 1, OH: 2}, 3.23e-5, 4.26e-5, "CH")):
        diss = Reaction(DISS, {}, products, phase, k298=k_diss, name=name)
        prec = reverse(diss, _to_si(K_L, sum(products.values())), name=name + "_prec")
        if phase in NUCLEATION:
            prec.nuc = Nucleation(k0=k0_for(phase, products, T), W_tilde=W_NUC, **NUCLEATION[phase])
        rxns += [diss, prec]
    return rxns


def coat(sim, g=G_COAT):
    """Initial hydrolysed surface layer: a fraction g (by volume) of every C3S surface site becomes
    C-S-H(m) in place (volume conserving, the site stays full)."""
    n, Np, Nfull = sim.nx, sim.Np, sim.Nfull
    idx = np.arange(sim.ns).reshape(n, n, n)
    nbr = np.stack([np.roll(idx, s, a).ravel() for a in range(3) for s in (1, -1)])
    full = np.zeros(sim.ns, dtype=bool)
    for p in range(sim.nphase):
        full |= Np[p] >= Nfull[p] - 1e-9
    c3s = Np[C3S] > 0
    free = (Np[C3S][nbr] == 0) & (~full[nbr])
    iface = np.nonzero(c3s & free.any(axis=0))[0]
    Np[C3S, iface] -= g * Nfull[C3S]
    Np[CSM, iface] += g * Nfull[CSM]
    sim.Np = Np
    return iface.size


def make(n=50, d_vox=8.0, ls=0.6, seed=1, engine="auto", p_max=10.0, g_coat=G_COAT):
    """C3S spheres (S/V = 0.75 um^-1 at d = 8 um) with a liquid/solid mass ratio ls, in pure water,
    covered by the initial layer."""
    phi = 1.0 / (1.0 + ls * RHO_C3S)                 # volume fraction of C3S
    rng = np.random.default_rng(seed)
    cents, r = pack_spheres(n, d_vox, phi, rng)
    grain = digitize(cents, r, n)
    sim = Simulation(LAM, n, n, n, SOLUTES, PHASES, reactions(), XI, T=298.15, transport="mix",
                     mix_style="mean", p_max=p_max, activity="ideal", seed=seed, engine=engine)
    sim.set_solids(C3S, grain)
    n_if = coat(sim, g_coat)
    return sim, grain, n_if


def analyse(sim, h):
    t = h["t"]
    solid = h["solid"]
    alpha = 1.0 - solid[:, C3S] / (solid[0, C3S] + solid[0, CSM] * sim.Nfull[C3S] / sim.Nfull[CSM])
    c = h["totals"] * XI / np.maximum(h["n_liq"], 1)[:, None]            # mmol/L (n_liq at each sample)
    both = solid[:, CSI] + solid[:, CSII]
    ca_si = np.where(both > 0, (solid[:, CSI] + 2 * solid[:, CSII]) / np.maximum(both, 1), np.nan)
    return t, alpha, c, solid / (np.array(sim.Nfull)[None, :] * sim.ns), ca_si


def report(sim, h, label, t_mark=(0.5, 1.5, 3, 6, 10)):
    t, alpha, c, phi, ca_si = analyse(sim, h)
    print(f"\n=== {label}: {sim.nx}^3, {sim.nsteps} steps to {t[-1] / 3600:.1f} h ===")
    print(f"  overdraft {sim.overdraft}, lost solid cells {sim.lost_solid}, nucleation events {sim.nucleation_events}")
    print(f"  {'t (h)':>6s} {'alpha':>7s} {'Ca':>7s} {'Si uM':>7s} {'OH':>7s} {'phi m':>8s} {'phi I':>8s} {'phi II':>8s} {'phi CH':>8s} {'Ca/Si':>6s}")
    for tm in t_mark:
        k = min(int(np.searchsorted(t, tm * 3600.0)), len(t) - 1)
        print(f"  {t[k] / 3600:6.2f} {alpha[k]:7.3f} {c[k, CA]:7.2f} {c[k, SI] * 1000:7.1f} {c[k, OH]:7.2f} "
              f"{phi[k, CSM]:8.4f} {phi[k, CSI]:8.4f} {phi[k, CSII]:8.4f} {phi[k, CH]:8.4f} {ca_si[k]:6.2f}")
    return t, alpha, c, phi, ca_si


COLORS = [(0.18, 0.18, 0.22), (0.85, 0.45, 0.70), (0.45, 0.80, 0.95), (0.10, 0.35, 0.80), (0.98, 0.85, 0.15)]
LABELS = ["C3S", "C-S-H(m)", "C-S-H(I)", "C-S-H(II)", "CH"]
LABELS_CN = ["C$_3$S", "C-S-H(m) 介稳层", "C-S-H(I)", "C-S-H(II)", "CH"]


def figures(sim, h, out, tag, fig_dir, lang="cn"):
    """Three pictures: central slices, the surface seen along z (first occupied site), histories."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .plotting import microstructure_figure, cjk
    font = cjk() if lang == "cn" else None
    cn = lang == "cn" and font is not None
    labels = LABELS_CN if cn else LABELS
    pore = "孔隙" if cn else "pore"
    times = sorted(h["snaps"])
    titles = [f"{k / 3600:g} 小时" if cn else f"{k / 3600:g} h" for k in times]
    microstructure_figure({k / 3600: v for k, v in h["snaps"].items()}, sim.Nfull, COLORS, (sim.nx,) * 3,
                          f"{fig_dir}/c3s_{tag}_slice.png", labels=labels, titles=titles, ncol=3, pore_label=pore,
                          suptitle=(f"C$_3$S 水化：格点相分布随时间的变化（{sim.nx}$^3$ 盒子，中心切片；"
                                    f"颜色深浅 = 固相体积分数）") if cn else
                                   f"C3S hydration, {sim.nx}^3 box: central slice, shade = solid volume fraction")
    microstructure_figure({k / 3600: v for k, v in h["snaps"].items()}, sim.Nfull, COLORS, (sim.nx,) * 3,
                          f"{fig_dir}/c3s_{tag}_surface.png", labels=labels, titles=titles, ncol=3,
                          project="first", pore_label=pore,
                          suptitle="C$_3$S 水化：沿 z 方向看到的表面（第一个固相格点）" if cn else
                                   "C3S hydration: surface seen along z (first occupied site)")
    t, alpha, c, phi, ca_si = out
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    ax[0, 0].plot(t / 3600, alpha, "k-", lw=2)
    ax[0, 0].set_ylabel("水化度 α" if cn else "degree of hydration"); ax[0, 0].set_xlabel("时间 (h)" if cn else "time (h)")
    ax[0, 0].grid(alpha=0.3)
    ax[0, 1].plot(t / 3600, c[:, CA], label="Ca$^{2+}$" if cn else "Ca2+"); ax[0, 1].plot(t / 3600, c[:, OH], label="OH$^-$" if cn else "OH-")
    ax[0, 1].plot(t / 3600, c[:, SI], label="H$_2$SiO$_4^{2-}$" if cn else "H2SiO4^2-")
    ax[0, 1].set_ylabel("浓度 (mmol/L)" if cn else "mmol/L"); ax[0, 1].set_xlabel("时间 (h)" if cn else "time (h)"); ax[0, 1].legend(); ax[0, 1].grid(alpha=0.3)
    for p, ls in zip((CSM, CSI, CSII, CH), ("-", "--", "-.", ":")):
        ax[1, 0].plot(t / 3600, phi[:, p], ls, color=COLORS[p], label=labels[p])
    ax[1, 0].set_ylabel("体积分数" if cn else "volume fraction"); ax[1, 0].set_xlabel("时间 (h)" if cn else "time (h)")
    ax[1, 0].legend(fontsize=9); ax[1, 0].grid(alpha=0.3)
    ax[1, 1].plot(t / 3600, ca_si, "g-"); ax[1, 1].set_xlabel("时间 (h)" if cn else "time (h)")
    ax[1, 1].set_ylabel("C-S-H 的 Ca/Si" if cn else "Ca/Si of C-S-H")
    ax[1, 1].set_ylim(1, 2); ax[1, 1].grid(alpha=0.3)
    if cn:
        fig.suptitle("C$_3$S 水化（Bullard 2008 机理，介稳层为我们的模型）：宏观历史", fontsize=12)
    fig.tight_layout()
    fig.savefig(f"{fig_dir}/c3s_{tag}_history.png", dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--hours", type=float, default=3.0,
                    help="default 3 h: without the paper's [Ca][OH] slowdown of the C3S dissolution "
                         "(function not given) the acceleration period is over in ~2 h")
    ap.add_argument("--quick", action="store_true", help="32^3, 3 h")
    ap.add_argument("--numpy", action="store_true")
    ap.add_argument("--no-fig", action="store_true")
    ap.add_argument("--fig-dir", default="docs/figures")
    args = ap.parse_args(argv)
    n, hours = (32, 3.0) if args.quick else (args.n, args.hours)
    engine = "numpy" if args.numpy else "auto"
    print(f"engine: {engine}" + ("" if HAS_CPP or engine == "numpy" else "  (C++ kernel missing -> NumPy)"))
    sim, grain, n_if = make(n=n, engine=engine)
    print(f"C3S volume fraction {grain.mean():.3f}, {n_if} C3S surface sites coated (g = {G_COAT:g}); "
          f"lambda = {LAM*1e6:g} um, xi = {XI:g}, phi0 = {PHI0:g}, W* = {W_NUC:g}, "
          f"SI at nucleation {SI_NUC}, p_nuc {PHASES and {p: v['p_nuc'] for p, v in NUCLEATION.items()}}, "
          f"packing(C-S-H) = {PACK_CSH:g}")
    snaps = [h * 3600.0 for h in (0, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3) if h <= hours]
    t0 = time.perf_counter()
    h = sim.run(hours * 3600.0, sample_every=5, snapshot_times=snaps)
    wall = time.perf_counter() - t0
    print(f"  {sim.nsteps} steps, {wall:.0f} s wall, {wall / max(sim.nsteps, 1) * 1e3:.2f} ms/step")
    out = report(sim, h, "C3S hydration, L/S = 0.6",
                 t_mark=[x for x in (0.1, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3, 4, 6, 8, 10) if x <= hours])
    if not args.no_fig:
        figures(sim, h, out, "quick" if args.quick else str(n), args.fig_dir)
        print(f"  figures written to {args.fig_dir}/c3s_{'quick' if args.quick else n}_*.png")


if __name__ == "__main__":
    main()
