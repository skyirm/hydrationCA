"""C3S hydration with the published parameter set of Bullard, Scherer & Thomas 2015 (CCR 74:26) -- E3b.

Everything numerical below is from Tables 1-3 of the paper (lnK with activities in mol/L, converted to
mol m^-3 here; k+ in umol m^-2 s^-1):

  C3S + 4H2O  <=> 3Ca2+ + H3SiO4- + 5OH-   affinity law, Eq. (2):  rate = k A_eff [1 - exp(-((lnK - lnQ)/s)^r)]
                                           k = 125.3, lnK = -41.10 (APPARENT: the rate vanishes at Q = K),
                                           s = 21.05, r = 3.73, fitted to the dissolution data of Nicoleau
                                           et al. 2013; no precipitation (C3S is never supersaturated)
  CSH(I)  = CSH4     <=> Ca2+ + H3SiO4- + OH-          k+ = 0.003, lnK = -22.62
  CSH(II) = C2SH4    <=> 2Ca2+ + H3SiO4- + 3OH-        k+ = 0.003, lnK = -34.54
  Ca(OH)2             <=> Ca2+ + 2OH-                  k+ = 7.2,   lnK = -11.97
  CaOH+ <=> Ca2+ + OH-                                  lnK = -2.81
  H3SiO4- + OH- <=> H2SiO4^2- + H2O                     lnK = +1.91

Opacity model, Eq. (8):  A_eff/A = 1 - eta min(1, (phi_CSH/phi_max)^(2/3));  CSH(I): eta = 0.9, phi_max = 0.2;
  CSH(II): eta = 0.5, phi_max = 1.0 ("Moderate", Table 3; fitted by the authors).
Nucleation by classical nucleation theory, Eqs. (9)-(12): I = I0 exp(-q/(T^3 ln^2 beta)).
  CSH(I) on C3S: I0 = 1.1e27 m^-2 s^-1, q = 2.5e10 K^3;  CSH(II) on C3S: 7.3e26, 2.0e10;
  CH, homogeneous in solution: 4.0e36 m^-3 s^-1, 2.5e9.
Setup: lambda = 1 um; ONE C3S CUBE (6 x 6 x 6 sites = 216 um^3, 216 um^2) in a 9 x 9 x 10 box, i.e.
  w/c = 0.87 (paper: one ~6 um cube, 262 um^3 and 218 um^2, in a 10 um box, w/c = 0.90), periodic
  boundaries, complete mixing, extended Debye-Hueckel + Kielland activities.

OUR CHOICES where the paper is silent or its lattice details are not published (see docs/ARCHITECTURE.md):
  * xi = 0.5 mol m^-3 per cell (never published); p_max = 0.1 and tau_max = 60 s (the step: with the
    dissolution integrated at the quasi-steady composition of the step, alpha(3 h) is 0.026, 0.025 and
    0.025 at p_max = 1, 0.1 and 0.02).
  * The two aqueous reactions are imposed as exact equilibrium at every evaluation (`instant`).  The
    paper's rate constants (6e5 and 1.5e7 umol m^-3 s^-1) were chosen so that speciation equilibrates
    within 0.1 s; they cannot be stepped explicitly with steps of seconds.
  * p_nuc: C-S-H 1.0 (every eligible site may nucleate once rho tau >= 1: the burst of the first
    minutes), CH 0.002 per step (the paper gives no nucleus number).
  * Kielland ion-size parameter of H3SiO4- = 4.0 (as H2SiO4^2-; not tabulated), CaOH+ 3.5.
  * T = 298.15 K (the paper does not state its temperature).
  * A site full of C-S-H is "permeable" (Phase(permeable)): ions cross it, so a C-S-H layer never
    cuts the C3S behind it off from the solution -- the paper's conclusion that "the product layer on
    C3S remains permeable"; the slowing by the product is the opacity model alone.
  * One lattice site is one reactive area lambda^2 as soon as it holds any C-S-H, as in Bullard 2007;
    the paper's nuclei (11 per um^2) are far smaller than a site, so early growth is faster here.
  * C-S-H(I) nucleates first (beta ~ 210 within a second, at every eligible site) and consumes the
    silicate; beta_II afterwards stays at ~ 4-14, far below its own nucleation threshold (~ 60-85),
    so no C-S-H(II) forms and the product is CSH4 only (Ca/Si = 1.00) -- in the paper both end
    members are there from the start (docs/ARCHITECTURE.md section 6, item 19).

    python -m hydratica.c3s_case_2015 [--hours 25] [--quick] [--numpy] [--p-max 0.1]
"""
import argparse
import math
import time

import numpy as np

from .chemistry import (Solute, Phase, Activity, dissolution_precipitation, affinity_dissolution,
                        cnt_nucleation, aqueous_equilibrium)
from .simulation import Simulation, HAS_CPP

LAM, XI = 1e-6, 0.5                                  # m ; mol m^-3 per cell (OUR CHOICE)
T_REF = 298.15
SHAPE, SIDE = (9, 9, 10), 6                          # box ; side of the C3S cube, in sites
P_NUC_CSH, P_NUC_CH = 1.0, 0.002                     # OUR CHOICE
TAU_MAX = 60.0                                       # s; OUR CHOICE: the transient near the apparent saturation
                                                     # and the CH nucleation (0.3-0.5 h) run through steps of
                                                     # this length; longer ones drift (activity coefficients,
                                                     # speciation are frozen over a step)
P_MAX = 0.1                                          # OUR CHOICE: bound on the dissolution propensity per
                                                     # interface site (tau <= p_max / (k/(xi lam) g A_eff)).
                                                     # The affinity dissolution is integrated at the quasi-steady
                                                     # composition of the step (numpy_engine._apply_uniform), so
                                                     # the result no longer depends on it: alpha(3 h) = 0.026,
                                                     # 0.025, 0.025 at p_max = 1, 0.1, 0.02
K_C3S, LN_K_C3S, S_AFF, R_AFF = 125.3e-6, -41.10, 21.05, 3.73   # Table 2 / Eq. (2)
OPACITY = {1: (0.9, 0.2), 2: (0.5, 1.0)}             # Table 1: CSH(I), CSH(II)
NUCLEATION = {1: (1.1e27, 2.5e10, "hetero"), 2: (7.3e26, 2.0e10, "hetero"), 3: (4.0e36, 2.5e9, "homo")}
RHO_C3S = 3150.0                                     # kg m^-3 (p. 31 of the paper)

SOLUTES = [Solute("Ca2+", 2, D=0.79e-9, kielland_a=6.0),
           Solute("CaOH+", 1, D=0.71e-9, kielland_a=3.5),
           Solute("H3SiO4-", -1, D=0.70e-9, kielland_a=4.0),
           Solute("H2SiO4^2-", -2, D=0.70e-9, kielland_a=4.0),
           Solute("OH-", -1, D=5.28e-9, kielland_a=3.5)]
CA, CAOH, H3, H2, OH = range(5)
Z2 = [s.charge ** 2 for s in SOLUTES]
KA = [s.kielland_a for s in SOLUTES]
PHASES = [Phase("C3S", 72.4e-6), Phase("CSH(I) CSH4", 99.0e-6, permeable=True),
          Phase("CSH(II) C2SH4", 116.0e-6, permeable=True), Phase("CH", 33.1e-6)]
C3S, CSHI, CSHII, CH = range(4)

# benchmarks read off the figures of the paper ("Moderate" opacity; +-2-5 %), docs/精读报告/04 §4.7
PAPER = dict(t_ch=1.6, t_peak=(5.0, 5.7), rate_peak=0.0124, alpha_10=0.10, alpha_24=0.21,
             alpha=[(2.2, 0.006), (3.2, 0.013), (5.2, 0.03), (6.1, 0.049), (9.1, 0.083), (11.1, 0.103),
                    (15.0, 0.144), (21.0, 0.193), (24.0, 0.214)])


def reactions(T=T_REF):
    """Table 2 of the paper at 298.15 K (the van't Hoff form makes K(T) exact for other T)."""
    rx = [affinity_dissolution(C3S, {CA: 3, H3: 1, OH: 5}, K_C3S, LN_K_C3S, S_AFF, R_AFF, dH_rx=-137e3,
                               blocking=OPACITY, name="C3S")]
    for phase, products, k, ln_k, dh, name in (
            (CSHI, {CA: 1, H3: 1, OH: 1}, 0.003e-6, -22.62, 20e3, "CSH(I)"),
            (CSHII, {CA: 2, H3: 1, OH: 3}, 0.003e-6, -34.54, 20e3, "CSH(II)"),
            (CH, {CA: 1, OH: 2}, 7.2e-6, -11.97, -17e3, "CH")):
        i0, q, mode = NUCLEATION[phase]
        K = math.exp(ln_k) * 1000.0 ** sum(products.values())
        rx += dissolution_precipitation(phase, products, k, 0.0, K, dh, name,
                                        nucleation=cnt_nucleation(i0, q, mode, (C3S,) if mode == "hetero" else (),
                                                                  P_NUC_CSH if mode == "hetero" else P_NUC_CH))
    rx.append(aqueous_equilibrium({CAOH: 1}, {CA: 1, OH: 1}, -2.81, -22e3, "CaOH+"))
    rx.append(aqueous_equilibrium({H3: 1, OH: 1}, {H2: 1}, 1.91, -22e3, "H3SiO4-"))
    return rx


def cube_mask(shape=SHAPE, side=SIDE):
    m = np.zeros(shape, dtype=bool)
    sl = tuple(slice((n - side) // 2, (n - side) // 2 + side) for n in shape)
    m[sl] = True
    return m


def make(engine="auto", seed=1, xi=XI, p_max=P_MAX, tau_max=TAU_MAX, shape=SHAPE):
    """The C3S cube in pure water."""
    sim = Simulation(LAM, *shape, SOLUTES, PHASES, reactions(), xi, T=T_REF, transport="mix", mix_style="mean",
                     p_max=p_max, activity="edh", seed=seed, engine=engine, tau_max=tau_max)
    sim.set_solids(C3S, cube_mask(shape).ravel())
    return sim


def wc(sim):
    """Water / cement mass ratio of the initial system."""
    v_s, v_box = float(SIDE ** 3), float(sim.ns)
    return (v_box - v_s) * 1000.0 / (v_s * RHO_C3S)


def saturation(c, T=T_REF):
    """Saturation indices of the five reactions from mean concentrations c (mol m^-3, the species order
    SOLUTES) with the activity model of the case.  Activities on the mol/L scale, as in the paper."""
    g = Activity("edh").gamma(list(c), Z2, KA, T)
    a = [gi * ci / 1000.0 for gi, ci in zip(g, c)]       # mol/L scale
    lnq = dict(C3S=3 * _ln(a[CA]) + _ln(a[H3]) + 5 * _ln(a[OH]), CSHI=_ln(a[CA]) + _ln(a[H3]) + _ln(a[OH]),
               CSHII=2 * _ln(a[CA]) + _ln(a[H3]) + 3 * _ln(a[OH]), CH=_ln(a[CA]) + 2 * _ln(a[OH]))
    return dict(C3S=math.exp(lnq["C3S"] - LN_K_C3S), CSHI=math.exp(lnq["CSHI"] + 22.62),
                CSHII=math.exp(lnq["CSHII"] + 34.54), CH=math.exp(lnq["CH"] + 11.97))


def _ln(x):
    return math.log(x) if x > 0.0 else -math.inf


def analyse(sim, h):
    """alpha(t), its rate, mean concentrations (mmol/L), saturation indices, phase volume fractions of
    the box, Ca/Si of the C-S-H, and the effective dissolution area A_eff/A (opacity model)."""
    t, solid = h["t"], h["solid"]
    n0 = solid[0, C3S]
    alpha = 1.0 - solid[:, C3S] / n0
    rate = np.gradient(alpha, t, edge_order=1) * 3600.0               # per hour
    nl = np.maximum(h["n_liq"], 1)
    c = h["totals"] * XI / nl[:, None]                                  # mmol/L
    beta = np.full((len(t), 4), np.nan)
    for k in range(len(t)):
        if h["totals"][k].sum() > 0:
            beta[k] = list(saturation(c[k]).values())
    phi = solid / (np.array(sim.Nfull)[None, :] * sim.ns)
    both = solid[:, CSHI] + solid[:, CSHII]
    ca_si = np.where(both > 0, (solid[:, CSHI] + 2 * solid[:, CSHII]) / np.maximum(both, 1), np.nan)
    return dict(t=t, alpha=alpha, rate=rate, c=c, beta=beta, phi=phi, ca_si=ca_si)


def coverage(sim):
    """Of the C3S sites that touch open pore space: the fraction that carry C-S-H, and the mean opacity
    factor A_eff/A over them (Eq. 8)."""
    Np, Nfull = sim.Np, np.array(sim.Nfull)
    idx = np.arange(sim.ns).reshape(sim.nx, sim.ny, sim.nz)
    nbr = np.stack([np.roll(idx, s, a).ravel() for a in range(3) for s in (1, -1)])
    openv = ~sim.is_full()
    for p in range(sim.nphase):
        openv |= (Np[p] >= Nfull[p] - 1e-9) & bool(getattr(sim.phases[p], "permeable", False))
    surf = (Np[C3S] > 0) & ((Np[C3S][nbr] == 0) & openv[nbr]).any(axis=0)
    csh = (Np[CSHI] + Np[CSHII]) > 0
    f = np.ones(sim.ns)
    eta_i, pm_i = OPACITY[CSHI]
    eta_ii, pm_ii = OPACITY[CSHII]
    f -= eta_i * np.minimum(1.0, Np[CSHI] / Nfull[CSHI] / pm_i) ** (2.0 / 3.0)
    f -= eta_ii * np.minimum(1.0, Np[CSHII] / Nfull[CSHII] / pm_ii) ** (2.0 / 3.0)
    n_if = int(surf.sum())
    return dict(n_iface=n_if, covered=float((surf & csh).sum()) / max(n_if, 1),
                a_eff=float(np.maximum(f[surf], 0.0).sum()) / max(n_if, 1))


def report(sim, h, label, hours):
    a = analyse(sim, h)
    t = a["t"] / 3600.0
    print(f"\n=== {label}: cube of {SIDE}^3 sites in {sim.nx}x{sim.ny}x{sim.nz}, {sim.nsteps} steps to {t[-1]:.2f} h ===")
    print(f"  w/c = {wc(sim):.2f}; lambda = {LAM*1e6:g} um, xi = {XI:g}, p_nuc (C-S-H, CH) = {P_NUC_CSH:g}, {P_NUC_CH:g}; "
          f"overdraft {sim.overdraft}, lost solid cells {sim.lost_solid}, nucleation events {sim.nucleation_events}")
    print(f"  {'t (h)':>6s} {'alpha':>7s} {'rate/h':>8s} {'Ca':>7s} {'Si uM':>7s} {'OH':>7s} "
          f"{'bC3S':>8s} {'bCSH(I)':>8s} {'bCSHII':>8s} {'bCH':>6s} {'phi I':>7s} {'phi II':>7s} {'phi CH':>7s} {'Ca/Si':>6s}")
    for tm in [x for x in (0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 24) if x <= t[-1]]:
        k = min(int(np.searchsorted(t, tm)), len(t) - 1)
        c, b, p = a["c"][k], a["beta"][k], a["phi"][k]
        si = (c[H3] + c[H2]) * 1000.0
        print(f"  {t[k]:6.2f} {a['alpha'][k]:7.4f} {a['rate'][k]:8.4f} {c[CA]:7.2f} {si:7.2f} {c[OH]:7.2f} "
              f"{b[0]:8.3f} {b[1]:8.1f} {b[2]:8.1f} {b[3]:6.2f} {p[CSHI]:7.4f} {p[CSHII]:7.4f} {p[CH]:7.4f} "
              f"{a['ca_si'][k]:6.2f}")
    main = t > 1.0                                     # the main period: after the initial burst and the CH nucleation
    k = np.argmax(a["rate"][main])
    ch = h["solid"][:, CH]
    t_ch = t[np.nonzero(ch > 0)[0][0]] if (ch > 0).any() else float("nan")
    print(f"  rate after 1 h: peak {a['rate'][main][k]:.4f} /h at {t[main][k]:.1f} h (mean over 1-{min(12.0, t[-1]):g} h: "
          f"{a['rate'][main & (t <= 12.0)].mean():.4f} /h); first CH at {t_ch:.2f} h; "
          f"alpha(10 h) = {np.interp(min(10.0, t[-1]), t, a['alpha']):.3f}, alpha(24 h) = {np.interp(min(24.0, t[-1]), t, a['alpha']):.3f}"
          + ("" if t[-1] >= 24.0 else f"  (simulated {t[-1]:.1f} h: values at the end of the run)"))
    print(f"  paper: CH at ~{PAPER['t_ch']:g} h, rate peak {PAPER['rate_peak']:.4f} /h at {PAPER['t_peak'][0]:g}-{PAPER['t_peak'][1]:g} h, "
          f"alpha(10 h) ~ {PAPER['alpha_10']:.2f}, alpha(24 h) ~ {PAPER['alpha_24']:.2f}")
    cv = coverage(sim)
    print(f"  now: {cv['n_iface']} C3S interface sites ({cv['n_iface'] * LAM**2 * 1e12:.0f} um^2), "
          f"{100 * cv['covered']:.0f} % carry C-S-H, mean A_eff/A = {cv['a_eff']:.2f}")
    return a


COLORS = [(0.18, 0.18, 0.22), (0.45, 0.80, 0.95), (0.10, 0.35, 0.80), (0.98, 0.85, 0.15)]
LABELS_CN = ["C$_3$S", "C-S-H(I) CSH$_4$", "C-S-H(II) C$_2$SH$_4$", "Ca(OH)$_2$"]


def _fmt_t(seconds, cn=True):
    if seconds < 1800.0:
        return f"{seconds / 60:.0f} 分钟" if cn else f"{seconds / 60:.0f} min"
    return f"{seconds / 3600:g} 小时" if cn else f"{seconds / 3600:g} h"


def figures(sim, h, a, tag, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .plotting import microstructure_figure, cjk
    font = cjk()
    cn = font is not None
    shape = (sim.nx, sim.ny, sim.nz)
    times = sorted(h["snaps"])
    titles = [_fmt_t(k, cn) for k in times]
    microstructure_figure({k / 3600: v for k, v in h["snaps"].items()}, sim.Nfull, COLORS, shape,
                          f"{fig_dir}/c3s2015_{tag}_slice.png", labels=LABELS_CN if cn else None, titles=titles,
                          ncol=3, pore_label="孔隙" if cn else "pore",
                          suptitle=("C$_3$S 水化（Bullard 2015 参数集）：中心切片，颜色深浅 = 固相体积分数"
                                    if cn else "C3S hydration (Bullard 2015 parameter set): central slices"))
    t = a["t"] / 3600.0
    fig, ax = plt.subplots(2, 3, figsize=(16, 8.5))
    ax[0, 0].plot(t, a["alpha"], "k-", lw=2)
    px, py = zip(*PAPER["alpha"])
    ax[0, 0].plot(px, py, "r o", ms=4, label="论文（读图）" if cn else "paper (digitised)")
    ax[0, 0].set_ylabel("水化度 α" if cn else "degree of hydration"); ax[0, 0].legend(); ax[0, 0].grid(alpha=0.3)
    # the rate: a running mean over 15 min of the sampled history (each step is stochastic); the
    # first minutes are the burst of the initial dissolution and would compress the scale
    rate = a["rate"]
    dt_h = float(np.median(np.diff(t)))
    win = max(3, int(round(0.25 / dt_h)))
    smooth = np.convolve(rate, np.ones(win) / win, mode="same")
    show = t >= 0.05
    ax[0, 1].plot(t[show], smooth[show], "k-", lw=1.5)
    ax[0, 1].axhline(PAPER["rate_peak"], color="r", ls="--", lw=1, label="论文峰值" if cn else "paper peak")
    ax[0, 1].set_xlim(0, t[-1]); ax[0, 1].set_ylim(0, max(0.02, 1.2 * float(smooth[show].max())))
    ax[0, 1].set_ylabel("dα/dt (1/h)" if cn else "dalpha/dt (1/h)"); ax[0, 1].grid(alpha=0.3); ax[0, 1].legend()
    ax[0, 1].text(0.03, 0.95, (f"初始爆发：t < 3 min 时 dα/dt 达 {float(rate[1:].max()):.0f} /h（未画出）" if cn
                                else f"initial burst: dalpha/dt up to {float(rate[1:].max()):.0f} /h before 3 min (not shown)"),
                  transform=ax[0, 1].transAxes, va="top", fontsize=9)
    for s, lab in ((CA, "Ca$^{2+}$"), (OH, "OH$^-$"), (CAOH, "CaOH$^+$")):
        ax[0, 2].plot(t, a["c"][:, s], label=lab)
    ax[0, 2].plot(t, (a["c"][:, H3] + a["c"][:, H2]) * 1000.0, label="Si (μM)" if cn else "Si (uM)")
    ax[0, 2].set_ylabel("浓度 (mmol/L)" if cn else "mmol/L"); ax[0, 2].legend(); ax[0, 2].grid(alpha=0.3)
    ax[0, 2].set_yscale("log")
    for k, lab in enumerate(("C$_3$S", "C-S-H(I) CSH$_4$", "C-S-H(II) C$_2$SH$_4$", "Ca(OH)$_2$")):
        ax[1, 0].plot(t, a["phi"][:, k], color=COLORS[k], label=lab)
    ax[1, 0].set_ylabel("体积分数" if cn else "volume fraction"); ax[1, 0].legend(fontsize=9); ax[1, 0].grid(alpha=0.3)
    for k, lab in enumerate(("$\\beta_{C_3S}$", "$\\beta_{CSH(I)}$", "$\\beta_{CSH(II)}$", "$\\beta_{CH}$")):
        ax[1, 1].plot(t, a["beta"][:, k], label=lab)
    ax[1, 1].axhline(1.0, color="k", lw=0.8)
    ax[1, 1].set_yscale("log"); ax[1, 1].legend(fontsize=9); ax[1, 1].grid(alpha=0.3)
    ax[1, 1].set_ylabel("饱和指数 β" if cn else "saturation index")
    ax[1, 2].plot(t, a["ca_si"], "g-"); ax[1, 2].set_ylim(0.9, 2.2); ax[1, 2].grid(alpha=0.3)
    ax[1, 2].set_ylabel("C-S-H 的 Ca/Si" if cn else "Ca/Si of C-S-H")
    for a_ in ax.flat:
        a_.set_xlabel("时间 (h)" if cn else "time (h)")
    if cn:
        fig.suptitle("C$_3$S 水化，Bullard/Scherer/Thomas 2015 参数集（亲和律 + 遮挡律 + CNT 成核）", fontsize=12)
    fig.tight_layout()
    fig.savefig(f"{fig_dir}/c3s2015_{tag}_history.png", dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=25.0)
    ap.add_argument("--quick", action="store_true", help="2 h")
    ap.add_argument("--numpy", action="store_true")
    ap.add_argument("--no-fig", action="store_true")
    ap.add_argument("--fig-dir", default="docs/figures")
    ap.add_argument("--xi", type=float, default=XI)
    ap.add_argument("--p-max", type=float, default=P_MAX)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--every", type=int, default=20, help="sample every n steps")
    args = ap.parse_args(argv)
    hours = 2.0 if args.quick else args.hours
    engine = "numpy" if args.numpy else "auto"
    print(f"engine: {engine}" + ("" if HAS_CPP or engine == "numpy" else "  (C++ kernel missing -> NumPy)"))
    sim = make(engine=engine, seed=args.seed, xi=args.xi, p_max=args.p_max)
    n_if = int(sim._np.iface[C3S].sum()) if engine == "numpy" else sim.core.n_interface(C3S)
    print(f"C3S cube of {SIDE}^3 sites in a {sim.nx}x{sim.ny}x{sim.nz} box: w/c = {wc(sim):.2f}, {n_if} interface sites "
          f"({n_if} um^2; geometric 216 um^2), xi = {args.xi:g}, p_max = {args.p_max:g}, T = {T_REF:g} K")
    snaps = [h * 3600.0 for h in (0, 1 / 60, 0.1, 0.5, 1, 2, 3, 5, 8, 12, 18, 24) if h <= hours]
    t0 = time.perf_counter()
    h = sim.run(hours * 3600.0, sample_every=args.every, snapshot_times=snaps)
    wall = time.perf_counter() - t0
    print(f"  {sim.nsteps} steps, {wall:.0f} s wall, {wall / max(sim.nsteps, 1) * 1e3:.2f} ms/step")
    a = report(sim, h, "C3S hydration, Bullard 2015 parameter set", hours)
    if not args.no_fig:
        tag = "quick" if args.quick else f"{hours:g}h"
        figures(sim, h, a, tag, args.fig_dir)
        print(f"  figures written to {args.fig_dir}/c3s2015_{tag}_*.png")


if __name__ == "__main__":
    main()
