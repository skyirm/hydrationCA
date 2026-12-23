"""Order-of-magnitude checks on the published C3S parameter sets of Bullard 2015 (CCR 74:26) and
Bullard 2018 (JACS 101:1453).  Nothing here is used by the engines: the script only reproduces the
numbers labelled "[推算]" (our own estimates) in section 10 of
docs/精读报告/04_HydratiCA_关键参数来源_Bullard2008-2018.md, so that they can be re-checked.

  python -m hydratica.param_check_2015_2018            (ASCII output; redirect to docs/results/)

Activities use this project's EDH + Kielland model.  The Kielland ion-size parameter of H3SiO4- is
not given in the papers and is taken equal to that of H2SiO4^2-.
"""
import math

from .chemistry import Activity

T = 298.15
KB, NA = 1.380649e-23, 6.02214076e23

# ---- dissolution law of C3S: k [umol m-2 s-1], ln K (apparent), width s (2015: C1), exponent r ------
DISS = {"2015": (125.3, -41.10, 21.05, 3.73), "2018": (112.5, -39.0, 20.05, 3.73)}
# ---- equilibrium constants, mol/L basis ------------------------------------------------------------------
K18 = dict(I=math.exp(-37.43), II=math.exp(-80.43), CH=math.exp(-11.97))     # C2S3H12, C5S3H12 (2018)
K15 = dict(I=math.exp(-22.62), II=math.exp(-34.54))                        # CSH4, C2SH4 (2015)
KSI = math.exp(1.91)                                                        # H3SiO4- + OH- <-> H2SiO4^2- + H2O
# ---- growth laws [mol m-2 s-1]: 2015 k (b - 1), 2018 k (b - 1)^3 -----------------------------------------
G15, G18 = 0.003e-6, 1.5e-7 * 1e-6
# ---- nucleation: interfacial energy [J/m2], formula-unit volume [m3], q [K^3], I0B [m-2 s-1] --------------
NUC = [("2015 CSH(I)  CSH4 ", 94.6e-3, 1.68e-28, 2.5e10, 1.1e27),
       ("2015 CSH(II) C2SH4 ", 87.6e-3, 1.92e-28, 2.0e10, 7.3e26),
       ("2018 C2S3H12       ", 84.0e-3, 633.6e-6 / NA, 2.0e9, 1.1e27),
       ("2018 C5S3H12       ", 77.6e-3, 747.2e-6 / NA, 1.7e10, 7.3e26)]
OM_CH = 33.1e-6 / NA
D_ION = dict(Ca=0.79e-9, H3SiO4=0.70e-9, OH=5.28e-9)

Z2 = [4, 1, 4, 1]                                   # Ca2+, H3SiO4-, H2SiO4^2-, OH-
KA = [6.0, 4.0, 4.0, 3.5]                           # Kielland a
ACT = Activity("edh")


def state(ca, oh, si, kind="edh"):
    """Activities and saturation indices at concentrations ca, oh, si (total Si) in mol/L."""
    f2 = 0.0
    for _ in range(200):
        g = gam([ca, si * (1 - f2), si * f2, oh], kind)
        ratio = KSI * oh * g[3] * g[1] / g[2]       # [H2SiO4^2-] / [H3SiO4-]
        fn = ratio / (1 + ratio)
        done = abs(fn - f2) < 1e-14
        f2 = fn
        if done:
            break
    g = gam([ca, si * (1 - f2), si * f2, oh], kind)
    a_ca, a_h3, _, a_oh = [c * x for c, x in zip((ca, si * (1 - f2), si * f2, oh), g)]
    ln_q = math.log(a_ca ** 3 * a_h3 * a_oh ** 5)
    return dict(g=g, fH3=1 - f2, lnQ=ln_q,
                b18I=a_ca ** 2 * a_h3 ** 3 * a_oh / K18["I"],
                b18II=a_ca ** 5 * a_h3 ** 3 * a_oh ** 7 / K18["II"],
                b15I=a_ca * a_h3 * a_oh / K15["I"],
                b15II=a_ca ** 2 * a_h3 * a_oh ** 3 / K15["II"],
                bCH=a_ca * a_oh ** 2 / K18["CH"])


def gam(c, kind):
    return ACT.gamma([x * 1000 for x in c], Z2, KA, T) if kind == "edh" else [1.0] * 4


def aff(ln_q, year):
    """C3S dissolution rate / k by the affinity law (0 when supersaturated w.r.t. the apparent K)."""
    _, ln_k, s, r = DISS[year]
    u = (ln_k - ln_q) / s
    return 1.0 - math.exp(-(u ** r)) if u > 0 else 0.0


def solve_si(ca, oh, target, key, kind="edh"):
    """Total Si (mol/L) at which saturation index `key` equals `target`."""
    lo, hi = 1e-12, 1e-1
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        if state(ca, oh, mid, kind)[key] > target:
            hi = mid
        else:
            lo = mid
    return math.sqrt(lo * hi)


def f_theta(th):
    """Turnbull's heterogeneous-nucleation factor, th in radians (0 at 0, 3 at pi)."""
    c = math.cos(th)
    return (2 + c) * (1 - c) ** 2 / 4


def theta_of_f(f):
    lo, hi = 1e-9, math.pi - 1e-9
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        if f_theta(mid) < f:
            lo = mid
        else:
            hi = mid
    return math.degrees(0.5 * (lo + hi))


def q_base(gam, omega):
    """16 pi gamma^3 Omega^2 / (3 kB^3) in K^3."""
    return 16 * math.pi / 3 * gam ** 3 * omega ** 2 / KB ** 3


def threshold_beta(q, i0b, theta_vb=1e6, rate=1e16):
    """Saturation index at which I0B * Theta_VB * exp(-q / (T^3 ln^2 b)) = rate [m-3 s-1]."""
    return math.exp(math.sqrt(q / (T ** 3 * math.log(i0b * theta_vb / rate))))


def main():
    def w(s=""):
        print(s)

    w("HydratiCA parameter checks: Bullard 2015 / 2018 (our estimates, see report 04, section 10)")
    w("== 1. C3S affinity law at the CH-buffered plateau (Ca 22, OH 44 mmol/L; EDH + Kielland) ==")
    st = state(0.022, 0.044, 50e-6)
    w("gamma(Ca2+, H3SiO4-, H2SiO4^2-, OH-) = %s ; H3SiO4- fraction of Si at 50 uM = %.3f"
      % (" ".join("%.3f" % x for x in st["g"]), st["fH3"]))
    w("%9s %9s %9s %10s %10s %9s %10s %6s" % ("Si uM", "lnQ", "Q/K(2018)", "rate18/k", "rate15/k",
                                               "b18_I", "b18_II", "bCH"))
    for si in [200e-6, 50e-6, 10e-6, 3e-6, 1e-6, 0.1e-6]:
        s = state(0.022, 0.044, si)
        w("%9.1f %9.3f %9.2e %10.1e %10.1e %9.1e %10.2e %6.2f"
          % (si * 1e6, s["lnQ"], math.exp(s["lnQ"] - DISS["2018"][1]), aff(s["lnQ"], "2018"),
             aff(s["lnQ"], "2015"), s["b18I"], s["b18II"], s["bCH"]))
    s = state(0.022, 0.044, 50e-6, "ideal")
    w("same with IDEAL activities, Si 50 uM: lnQ = %.2f, Q/K(2018) = %.1f -> rate/k = %.1e ; b18_II = %.2e"
      % (s["lnQ"], math.exp(s["lnQ"] - DISS["2018"][1]), aff(s["lnQ"], "2018"), s["b18II"]))

    w("\n== 2. total Si [uM] at which a saturation index reaches a given value ==")
    for ca, oh, lab in [(0.022, 0.044, "Ca22/OH44"), (0.015, 0.030, "Ca15/OH30")]:
        w("%s: b18_II = 1 -> %.1f ; b18_II = 58 -> %.1f ; b18_I = 4 -> %.0f ; "
          "b15_II = 1 -> %.2f ; b15_I = 1 -> %.2f"
          % (lab, 1e6 * solve_si(ca, oh, 1, "b18II"), 1e6 * solve_si(ca, oh, 58, "b18II"),
             1e6 * solve_si(ca, oh, 4, "b18I"), 1e6 * solve_si(ca, oh, 1, "b15II"),
             1e6 * solve_si(ca, oh, 1, "b15I")))

    w("\n== 3. C-S-H growth laws [mol m-2 s-1]: 2015 k (b - 1), k = %.1e ; 2018 k (b - 1)^3, k = %.1e =="
      % (G15, G18))
    for b in [5, 15, 60, 142, 300]:
        w("beta = %4d : 2015 %.2e   2018 %.2e" % (b, G15 * (b - 1), G18 * (b - 1) ** 3))
    w("equal at beta = 1 + sqrt(k15/k18) = %.0f" % (1 + math.sqrt(G15 / G18)))

    w("\n== 4. nucleation: q <-> contact angle (q = 16 pi g^3 Om^2 f / (3 kB^3) [K^3]) ==")
    for lab, gam, om, q, _ in NUC:
        qb = q_base(gam, om)
        w("%s: qbase = %.3e K3 ; f(theta) = %.3e -> theta = %.1f deg ; q(30 deg) = %.2e ; q(60 deg) = %.2e"
          % (lab, qb, q / qb, theta_of_f(q / qb), qb * f_theta(math.radians(30)),
             qb * f_theta(math.radians(60))))
    w("CH (2018): q = 2.5e9 with theta = 0 (f = 3) -> gamma = %.1f mJ/m2"
      % (1000 * (2.5e9 / (q_base(1.0, OM_CH) * 3.0)) ** (1.0 / 3.0)))

    w("\nI0B = D/Omega^(4/3) [m-2 s-1] for the diffusivities of Table 1/2")
    for lab, om in [("C2S3H12 (2018)", 633.6e-6 / NA), ("C5S3H12 (2018)", 747.2e-6 / NA),
                    ("CSH4    (2015)", 1.68e-28), ("C2SH4   (2015)", 1.92e-28), ("CH", OM_CH)]:
        w("  %-15s Omega = %.3e m3 : Ca2+ %.2e   H3SiO4- %.2e   OH- %.2e"
          % (lab, om, D_ION["Ca"] / om ** (4 / 3), D_ION["H3SiO4"] / om ** (4 / 3),
             D_ION["OH"] / om ** (4 / 3)))

    w("\nthreshold beta: I0B * Theta_VB * exp(-q / (T^3 ln^2 b)) = 1e16 m-3 s-1 "
      "(Theta_VB = 1e6 m-1, i.e. ~1 nucleus/s in 1e-16 m3)")
    for lab, q, i0b in [("2018 C2S3H12", 2.0e9, 1.1e27), ("2018 C5S3H12", 1.7e10, 7.3e26),
                        ("2018 CH on C-S-H", 2.5e9, 7.35e26), ("2015 CSH(I)", 2.5e10, 1.1e27),
                        ("2015 CSH(II)", 2.0e10, 7.3e26)]:
        w("  %-17s q/T^3 = %.1f -> beta ~ %.1f" % (lab, q / T ** 3, threshold_beta(q, i0b)))


if __name__ == "__main__":
    main()
