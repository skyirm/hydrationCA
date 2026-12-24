"""Schematic figures of the technical document (docs/技术文档.md).  Not simulation output: the
lattices below are drawn by hand to show the rules.

    python docs/draw_schematics.py      -> docs/figures/schematic_1_lattice.png   the lattice and what
                                                                             happens in it (the mechanism figure)
                                           docs/figures/schematic_2_rules.png    interface rule, where a
                                                                             precipitation event goes
                                           docs/figures/schematic_3_rates.png    rate laws and time scales
                                           docs/figures/schematic_4_timestep.png one time step
"""
import math
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Patch, Polygon, Rectangle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from hydratica.plotting import cjk      # noqa: E402

OUT = os.path.join(ROOT, "docs", "figures")
C_C3S = (0.18, 0.18, 0.22)
C_A = (0.45, 0.80, 0.95)               # C-S-H C2S3H12
C_B = (0.10, 0.35, 0.80)               # C-S-H C5S3H12
C_CH = (0.98, 0.85, 0.15)
C_CA = (0.85, 0.40, 0.05)              # Ca2+
C_SI = (0.15, 0.60, 0.25)              # H3SiO4-
C_OH = (0.55, 0.30, 0.75)              # OH-
BLUE = (0.10, 0.35, 0.70)
RED = (0.80, 0.15, 0.15)
GREEN = (0.15, 0.55, 0.20)
BROWN = (0.60, 0.40, 0.20)
GOLD = (0.72, 0.50, 0.0)
INK = (0.12, 0.12, 0.14)
GREY = (0.75, 0.75, 0.75)


def site(ax, x, y, color, alpha=1.0, lw=0.6, ec=GREY, z=1):
    ax.add_patch(Rectangle((x, y), 1.0, 1.0, facecolor=color, edgecolor=ec, linewidth=lw, alpha=alpha, zorder=z))


def note(ax, text, xy, xytext, color=INK, fs=11.5, ha="left", va="center", lw=1.7, rad=0.15):
    """A text box with an arrow to the point xy."""
    ax.annotate(text, xy=xy, xytext=xytext, fontsize=fs, color=color, ha=ha, va=va, zorder=20, linespacing=1.4,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, shrinkA=3, shrinkB=2,
                                connectionstyle=f"arc3,rad={rad}"),
                bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor=color, alpha=0.97, linewidth=1.2))


def ion(ax, x, y, kind, r=0.085):
    ax.add_patch(Circle((x, y), r, facecolor=kind, edgecolor="white", linewidth=0.5, zorder=4))


def arrow(ax, p, q, color=INK, lw=1.6, rad=0.0, ls="-", style="-|>", ms=15, z=9):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, lw=lw, color=color, zorder=z,
                                 connectionstyle=f"arc3,rad={rad}", linestyle=ls, shrinkA=0, shrinkB=0))


# --------------------------------------------------------------------------------------------------
def fig_lattice():
    nx, ny = 17, 11
    fig = plt.figure(figsize=(16.5, 9.9))
    ax = fig.add_axes([0.01, 0.005, 0.98, 0.935])
    ax.set_xlim(-6.3, 28.3)
    ax.set_ylim(-4.0, 13.7)
    ax.set_aspect("equal")
    ax.axis("off")
    rng = np.random.default_rng(11)
    cx, cy, rx, ry = 4.9, 4.15, 3.5, 2.8

    def ell(i, j):
        return math.hypot((i + 0.5 - cx) / rx, (j + 0.5 - cy) / ry)

    def ang(i, j):
        return math.degrees(math.atan2((j + 0.5 - cy) / ry, (i + 0.5 - cx) / rx))

    kind = np.zeros((nx, ny), dtype=int)          # 0 pore, 1 C3S, 2 C-S-H, 3 CH, 4 nucleus
    for i in range(nx):
        for j in range(ny):
            e, th = ell(i, j), ang(i, j)
            if e < 1.0:
                kind[i, j] = 1
            elif e < 1.26 and 0.0 <= th <= 150.0:
                kind[i, j] = 2
    ring = [(i, j) for i in range(nx) for j in range(ny) if kind[i, j] == 2]
    top = max(ring, key=lambda p: p[0] + 1.6 * p[1])
    for di, dj in ((1, 1), (2, 1), (1, 2), (2, 2), (1, 3)):
        kind[top[0] + di, top[1] + dj] = 3
    nuc = next((i, j) for j in range(ny) for i in range(nx)
               if kind[i, j] == 0 and i >= cx and ell(i, j) < 1.4 and -38.0 < ang(i, j) < -8.0
               and any(0 <= i + a < nx and 0 <= j + b < ny and kind[i + a, j + b] == 1 for a, b in ((-1, 0), (0, 1), (1, 0), (0, -1))))
    kind[nuc] = 4
    for i in range(nx):
        for j in range(ny):
            k = kind[i, j]
            if k == 1:
                site(ax, i, j, C_C3S)
            elif k == 2:                          # the two end members of the solid solution, partly filled sites
                site(ax, i, j, C_B if rng.random() < 0.6 else C_A, alpha=0.5 + 0.5 * rng.random())
            elif k == 3:
                site(ax, i, j, C_CH)
    for i in range(nx):
        for j in range(ny):
            if kind[i, j] in (0, 4):
                for _ in range(int(rng.integers(3, 7))):
                    u = rng.random()
                    ion(ax, i + 0.14 + 0.72 * rng.random(), j + 0.14 + 0.72 * rng.random(),
                        C_CA if u < 0.42 else C_OH if u < 0.9 else C_SI)
    ax.add_patch(Rectangle((0, 0), nx, ny, fill=False, edgecolor=INK, linewidth=1.6, zorder=6))
    ax.add_patch(Circle((nuc[0] + 0.5, nuc[1] + 0.5), 0.2, facecolor=C_B, edgecolor=RED, linewidth=1.8, zorder=8))
    # dissolution: small arrows leaving the bare (lower-left) surface
    for th in (188.0, 210.0, 232.0, 254.0, 276.0):
        t = math.radians(th)
        px, py = cx + rx * math.cos(t), cy + ry * math.sin(t)
        nx_, ny_ = math.cos(t) / rx, math.sin(t) / ry
        n = math.hypot(nx_, ny_)
        arrow(ax, (px, py), (px + 1.05 * nx_ / n, py + 1.05 * ny_ / n), color=BROWN, lw=1.9, ms=14, z=9)
    ch_c = (top[0] + 2.0, top[1] + 2.2)
    grow_p = (cx + rx * 1.13 * math.cos(math.radians(112)), cy + ry * 1.13 * math.sin(math.radians(112)))
    note(ax, "① 溶解\n固相格点每少 1 个 cell，\n溶液里就多 3 个 Ca$^{2+}$、\n1 个 H$_3$SiO$_4^{-}$、5 个 OH$^{-}$",
         (cx + rx * math.cos(math.radians(222)), cy + ry * math.sin(math.radians(222)) - 0.15), (-6.2, 1.0), color=BROWN)
    note(ax, "③ 生长\n离子回到已有的 C-S-H 上，\n产物层变厚\n（两种端元按比例分担）", grow_p, (-6.2, 11.3))
    note(ax, "⑤ CH 在 C-S-H 上成核、长大\n（消耗 Ca$^{2+}$ 和 OH$^{-}$）", ch_c, (10.6, 12.75), color=GOLD, rad=-0.2)
    note(ax, "② 输运（完全混合）\n每一步把离子在所有\n孔隙格点间摊匀", (15.4, 8.9), (18.1, 9.9), color=BLUE, rad=-0.2)
    note(ax, "④ 成核\n在 C$_3$S 旁边还没有 C-S-H 的格点\n“起头”一粒新的\n（要越过能垒，只在足够过饱和时发生）",
         (nuc[0] + 0.75, nuc[1] + 0.5), (18.1, 2.9), color=RED, rad=0.12)
    arrow(ax, (9.8, 9.9), (15.2, 9.1), color=BLUE, lw=1.4, rad=0.30, style="<|-|>", ms=13)
    ax.text(8.5, -0.95, "一个格点 = 1 μm × 1 μm × 1 μm（真实算例是 51 × 51 × 37 个格点）", ha="center", va="center", fontsize=12, color=INK)
    ax.text(8.5, -2.0, "固相按 cell 计数：1 cell = ξλ³ mol ≈ 30 万个分子；C$_3$S 装满一格要 27 624 个 cell，C-S-H 只要 2 700–3 200 个",
            ha="center", va="center", fontsize=12, color=INK)
    ax.set_title("格子里的世界：固相格点、孔隙溶液，以及每个时间步里发生的四件事", fontsize=16.5, color=INK, pad=8)
    handles = [Patch(facecolor=C_C3S, label="C$_3$S（未水化的水泥颗粒）"), Patch(facecolor=C_B, label="C-S-H 端元 C$_5$S$_3$H$_{12}$"),
               Patch(facecolor=C_A, label="C-S-H 端元 C$_2$S$_3$H$_{12}$"), Patch(facecolor=C_CH, label="Ca(OH)$_2$（简称 CH）"),
               Patch(facecolor="white", edgecolor=GREY, label="孔隙：溶液"),
               Line2D([], [], marker="o", color="w", markerfacecolor=C_CA, markersize=10, label="Ca$^{2+}$"),
               Line2D([], [], marker="o", color="w", markerfacecolor=C_OH, markersize=10, label="OH$^{-}$"),
               Line2D([], [], marker="o", color="w", markerfacecolor=C_SI, markersize=10, label="H$_3$SiO$_4^{-}$（很少）")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.012), ncol=4, frameon=False, fontsize=12,
              handlelength=1.5, columnspacing=1.8)
    fig.savefig(os.path.join(OUT, "schematic_1_lattice.png"), dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------------------------------
def fig_rules():
    fig = plt.figure(figsize=(15.5, 12.3))
    ax = fig.add_axes([0.01, 0.505, 0.98, 0.475])
    ax.set_xlim(-0.4, 25.6)
    ax.set_ylim(-2.6, 6.9)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("(a) 哪些格点能反应：界面规则（溶掉的都是“露在外面”的固相）", fontsize=15.5, color=INK)
    for x0 in (0.0, 9.3, 18.6):
        for i in range(7):
            for j in range(5):
                site(ax, x0 + i, j, "white")
        ax.add_patch(Rectangle((x0, 0), 7, 5, fill=False, edgecolor=INK, linewidth=1.5, zorder=6))
    # 1: a grain with a free surface
    x0 = 0.0
    for i in range(4):
        for j in range(3):
            site(ax, x0 + i, j, C_C3S)
    for i in range(4):
        ax.add_patch(Rectangle((x0 + i, 2), 1, 1, fill=False, edgecolor=RED, linewidth=2.2, zorder=7))
    ax.add_patch(Rectangle((x0 + 3, 0), 1, 2, fill=False, edgecolor=RED, linewidth=2.2, zorder=7))
    for i in range(4):
        arrow(ax, (x0 + i + 0.5, 2.62), (x0 + i + 0.5, 3.5), color=RED, lw=1.5, ms=12)
    for j in range(2):
        arrow(ax, (x0 + 3.62, j + 0.5), (x0 + 4.5, j + 0.5), color=RED, lw=1.5, ms=12)
    ax.text(x0 + 3.5, 6.05, "① 含固相、紧邻孔隙 → 界面格点", ha="center", fontsize=13, color=INK)
    ax.text(x0 + 3.5, -1.25, "红框里的格点能溶解（箭头：放出离子），\n已有的固相上也能继续沉淀", ha="center", va="center", fontsize=12, color=RED)
    # 2: enclosed by a dense product
    x0 = 9.3
    for i in range(5):
        for j in range(4):
            if 2 <= i <= 4 and 1 <= j <= 2:
                site(ax, x0 + 1 + i, j, C_C3S)
            else:
                site(ax, x0 + 1 + i, j, C_B, alpha=0.85)
    ax.text(x0 + 3.5, 1.5, "×", ha="center", va="center", fontsize=30, color="white", fontweight="bold", zorder=9)
    ax.text(x0 + 3.5, 6.05, "② 被致密产物层包住", ha="center", fontsize=13, color=INK)
    ax.text(x0 + 3.5, -1.25, "不再是界面格点 → 停止溶解（“钝化”，\n像被壳包住的糖化不动了）", ha="center", va="center", fontsize=12, color=INK)
    # 3: enclosed by a permeable product
    x0 = 18.6
    for i in range(5):
        for j in range(4):
            if 2 <= i <= 4 and 1 <= j <= 2:
                site(ax, x0 + 1 + i, j, C_C3S)
            else:
                site(ax, x0 + 1 + i, j, C_A, alpha=0.55)
    for (px, py) in ((x0 + 1.5, 1.5), (x0 + 1.5, 0.5), (x0 + 4.6, 3.5), (x0 + 5.5, 2.5), (x0 + 5.5, 1.4), (x0 + 2.5, 3.5)):
        ion(ax, px, py, C_CA, r=0.1)
    ax.text(x0 + 3.5, 6.05, "③ 被“可渗透”的 C-S-H 包住", ha="center", fontsize=13, color=INK)
    ax.text(x0 + 3.5, -1.25, "C-S-H 凝胶是多孔的，离子穿得过：\n里面的固相仍是界面格点，继续溶解", ha="center", va="center", fontsize=12, color=INK)

    ax = fig.add_axes([0.01, 0.012, 0.98, 0.475])
    ax.set_xlim(-0.4, 25.6)
    ax.set_ylim(-2.6, 6.9)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("(b) 一个沉淀事件放在哪里：生长受空间限制", fontsize=15.5, color=INK)
    # 1: room in the site itself
    x0 = 0.5
    for i in range(6):
        site(ax, x0 + i, 0, C_C3S)
        site(ax, x0 + 5, 1, C_C3S) if False else None
    for j in range(5):
        site(ax, x0, j, C_C3S)
    for i in range(1, 6):
        for j in range(1, 5):
            site(ax, x0 + i, j, "white")
    ax.add_patch(Rectangle((x0 + 3, 2), 1, 1, facecolor="white", edgecolor=GREY, linewidth=0.6, zorder=1))
    ax.add_patch(Rectangle((x0 + 3, 2), 1, 0.55, facecolor=C_B, edgecolor=GREY, linewidth=0.6, zorder=2))
    ax.add_patch(Rectangle((x0 + 3, 2), 1, 1, fill=False, edgecolor=RED, linewidth=2.2, zorder=7))
    arrow(ax, (x0 + 5.0, 4.4), (x0 + 3.75, 3.1), color=RED, lw=1.8)
    ax.text(x0 + 5.05, 4.5, "+ n 个事件", ha="left", va="center", fontsize=12, color=RED)
    ax.text(x0 + 3, 6.05, "① 本格点还有空间", ha="center", fontsize=13, color=INK)
    ax.text(x0 + 3, -1.25, "原位“变厚”：蓝色是它已有的 C-S-H，\n上方白色是余量，事件落在这里", ha="center", va="center", fontsize=12, color=INK)
    # 2: full site, a spacious neighbour
    x0 = 10.0
    for i in range(6):
        site(ax, x0 + i, 0, C_C3S)
    for j in range(5):
        site(ax, x0, j, C_C3S)
    for i in range(1, 6):
        for j in range(1, 5):
            site(ax, x0 + i, j, "white")
    site(ax, x0 + 1, 1, C_C3S)
    site(ax, x0 + 2, 1, C_C3S)
    site(ax, x0 + 1, 2, C_B, alpha=0.8)
    site(ax, x0 + 2, 2, C_B)
    ax.add_patch(Rectangle((x0 + 2, 2), 1, 1, fill=False, edgecolor=RED, linewidth=2.2, zorder=7))
    ax.add_patch(Rectangle((x0 + 3, 3), 1, 1, fill=False, edgecolor=RED, linewidth=1.5, linestyle="--", zorder=7))
    arrow(ax, (x0 + 2.65, 2.75), (x0 + 3.4, 3.4), color=RED, lw=1.8)
    ax.text(x0 + 4.2, 4.1, "→ 旁边余量最大的格点\n（通常是孔隙）", ha="left", va="center", fontsize=12, color=RED)
    ax.text(x0 + 3, 6.05, "② 本格点满了", ha="center", fontsize=13, color=INK)
    ax.text(x0 + 3, -1.25, "交给邻近未满、空间最大的格点；\n近满的邻居不接（否则产物会沿表面铺成薄雾）", ha="center", va="center", fontsize=12, color=INK)
    # 3: nobody has room
    x0 = 19.5
    for i in range(6):
        for j in range(5):
            site(ax, x0 + i, j, C_C3S)
    site(ax, x0 + 3, 2, C_B)
    site(ax, x0 + 3, 3, C_B, alpha=0.85)
    site(ax, x0 + 4, 2, C_A, alpha=0.85)
    ax.add_patch(Rectangle((x0 + 3, 2), 1, 1, fill=False, edgecolor=RED, linewidth=2.2, zorder=7))
    ax.text(x0 + 3.5, 2.5, "×", ha="center", va="center", fontsize=26, color="white", fontweight="bold", zorder=9)
    arrow(ax, (x0 + 1.2, 4.3), (x0 + 3.15, 3.1), color=RED, lw=1.8, rad=-0.12)
    arrow(ax, (x0 + 3.15, 3.1), (x0 + 1.2, 4.3), color=(0.35, 0.35, 0.35), lw=1.4, ls="--", rad=-0.12)
    ax.text(x0 + 1.0, 4.55, "+ n 个事件", ha="left", va="bottom", fontsize=12, color=RED)
    ax.text(x0 + 3, 6.05, "③ 周围都满了", ha="center", fontsize=13, color=INK)
    ax.text(x0 + 3, -1.25, "周围都满了：这几个事件不执行，\n离子留在溶液里（不丢弃、不硬塞）", ha="center", va="center", fontsize=12, color=INK)
    fig.savefig(os.path.join(OUT, "schematic_2_rules.png"), dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------------------------------
def fig_rates():
    T = 298.15
    fig, ax = plt.subplots(2, 2, figsize=(15.5, 11.6))
    fig.subplots_adjust(left=0.065, right=0.985, top=0.93, bottom=0.075, wspace=0.23, hspace=0.33)
    # (a) affinity law of the C3S dissolution (Bullard 2015 / 2018)
    s, r = 20.05, 3.73
    b = np.logspace(-9, 1, 1200)
    bb_ = np.where(b < 1.0, b, 0.5)
    g = np.where(b < 1.0, 1.0 - np.exp(-((-np.log(bb_) / s) ** r)), np.nan)
    a = ax[0, 0]
    a.loglog(b, g, color=INK, lw=2.4)
    for b0, lab, off, ha, va in ((0.0045, "1 s", (-6, 7), "right", "bottom"), (0.017, "10 s", (-6, -9), "right", "top"),
                                 (0.095, "1 h", (7, 3), "left", "center"), (0.060, "7 h", (-6, -8), "right", "top")):
        g0 = 1.0 - np.exp(-((-math.log(b0) / s) ** r))
        a.plot([b0], [g0], "o", color=RED, ms=8, zorder=5)
        a.annotate(lab, (b0, g0), xytext=off, textcoords="offset points", fontsize=11.5, color=RED, ha=ha, va=va)
    a.axvline(1.0, color="grey", lw=0.9, ls=":")
    a.text(0.6, 3e-10, "β = 1：饱和，停止溶解", fontsize=11, color="grey", va="center", ha="right", rotation=90)
    a.set_xlabel("饱和指数 β = Q/K：溶液对 C$_3$S 有多“饱”（1 = 正好饱和）", fontsize=12)
    a.set_ylabel("亲和因子 g = 速率 / 纯水时的速率", fontsize=12)
    a.set_ylim(1e-10, 3.0)
    a.set_xlim(1e-9, 10)
    a.grid(alpha=0.25, which="both")
    a.set_title("(a) C$_3$S 溶解有多快：亲和律  dN/dt = −k·A$_{eff}$·g", fontsize=13.5)
    a.text(0.04, 0.40, "溶液里一有微量硅酸根（β 还不到 0.01），\n溶解就只剩纯水时的百分之一，之后更慢。\n\n红点 = 2018 算例里溶液走到的时间，括号里是 (β, g)：\n"
            "1 s (0.0045, 7.5×10$^{-3}$)   10 s (0.017, 2.6×10$^{-3}$)\n1 h (0.095, 3.4×10$^{-4}$)   7 h (0.06, 6.6×10$^{-4}$)",
            transform=a.transAxes, fontsize=11.5, va="top", color=INK, linespacing=1.5)
    # (b) nucleation cliff (CNT, C5S3H12 of Bullard 2018)
    i0, q, lam = 7.3e26, 1.7e10, 1e-6
    bb = np.logspace(0.001, 2.35, 1400)
    ln = np.log(np.maximum(bb, 1.0 + 1e-12))
    rho = i0 * lam ** 2 * np.exp(-q / (T ** 3 * ln ** 2))
    a = ax[0, 1]
    a.loglog(bb, np.where(bb > 1.0 + 1e-9, np.maximum(rho, 1e-30), np.nan), color=RED, lw=2.4)
    for b0, lab, pos in ((50.0, "β = 50：十万分之 1.5 次/秒", (6.5, 6e-7)), (70.0, "β = 70：每秒 0.24 次", (9.1, 9.6e-3)),
                         (100.0, "β = 100：每秒 53 次", (52.0, 9.0))):
        r0 = i0 * lam ** 2 * np.exp(-q / (T ** 3 * math.log(b0) ** 2))
        a.plot([b0], [r0], "o", color=INK, ms=8, zorder=5)
        a.annotate(lab, (b0, r0), pos, fontsize=11, color=INK, arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
    a.set_xlabel("对 C-S-H 端元 C$_5$S$_3$H$_{12}$ 的饱和指数 β", fontsize=12)
    a.set_ylabel("每个合格格点每秒成核的概率 ρ", fontsize=12)
    a.set_title("(b) 成核是一道“悬崖”：经典成核理论  ρ = i$_0$λ$^n$·exp[−q/(T$^3$ln$^2$β)]", fontsize=13.5)
    a.grid(alpha=0.25, which="both")
    a.set_ylim(1e-22, 1e3)
    a.text(0.04, 0.95, "β 在 50 以下几乎不可能成核；\n过了 60–70 就接二连三。所以第一个晶核\n一出现就把溶液“拉回”悬崖之下。", transform=a.transAxes, fontsize=11.5, va="top", color=INK)
    # (c) growth laws: linear (2015) and cubic (2018)
    k15, k18 = 0.003, 1.5e-6
    bb = np.linspace(1.0001, 60.0, 1200)
    a = ax[1, 0]
    a.semilogy(bb, k15 * (bb - 1.0), color=BLUE, lw=2.4, label="2015：线性律 k(β − 1)，k = 0.003")
    a.semilogy(bb, k18 * (bb - 1.0) ** 3, color=RED, lw=2.4, label="2018：立方律 k(β$_{Tot}$ − 1)$^3$，k = 1.5×10$^{-6}$")
    a.axvline(50.0, color="grey", lw=0.9, ls=":")
    a.annotate("β$_{Tot}$ = 50：每个生长格点\n约 3.5×10$^5$ 个事件/秒", (50.0, k18 * 49 ** 3), (26.0, 1.2e-6), fontsize=11.5, color=RED,
               arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.2))
    a.set_xlabel("饱和指数 β", fontsize=12)
    a.set_ylabel("生长速率（mol m$^{-2}$ s$^{-1}$，每单位 C-S-H 面积）", fontsize=12)
    a.set_title("(c) C-S-H 长得多快", fontsize=13.5)
    a.grid(alpha=0.25, which="both")
    a.legend(fontsize=11.5, loc="upper left")
    a.set_ylim(1e-9, 1.0)
    a.text(0.40, 0.33, "而过饱和度接近 1 时（水化几小时后，β ≈ 1.3）\n立方律几乎停住，只有线性律的万分之几。\n两条曲线在 β ≈ 46 相交。", transform=a.transAxes,
           fontsize=11.5, va="top", color=INK)
    # (d) ladder of time scales
    a = ax[1, 1]
    items = [("随机游走的一步 λ²/(6D)，D 取最快的 OH$^-$", 3.2e-5, (0.55, 0.55, 0.55)),
             ("C$_3$S 的第一步溶解（τ = 1/ρ）", 4.4e-3, C_C3S),
             ("mean 模式实际用的步长 τ（多数 2–20 s）", 4.4, BLUE),
             ("第一个 C-S-H 晶核出现", 35.0, C_B),
             ("Ca 到 35 mM，CH 开始成核", 1.0e4, GOLD),
             ("算到头：7 h（三千多步，十几秒计算时间）", 2.52e4, RED)]
    for k, (txt, t, col) in enumerate(items):
        y = len(items) - 1 - k
        a.plot([math.log10(t)], [y], "o", color=col, ms=11, zorder=4)
        if math.log10(t) < 2.0:
            a.text(math.log10(t) + 0.2, y, txt, fontsize=11.5, va="center", color=col)
        else:
            a.text(math.log10(t) - 0.2, y, txt, fontsize=11.5, va="center", color=col, ha="right")
    a.hlines(np.arange(len(items)) + 0.5, -5.2, 7.2, color=(0.85, 0.85, 0.85), lw=0.6)
    for t, lab in ((1.0, "1 秒"), (60.0, "1 分钟"), (3600.0, "1 小时"), (25200.0, "7 小时")):
        a.axvline(math.log10(t), color=(0.4, 0.4, 0.4), lw=0.8, ls=":")
        a.text(math.log10(t), len(items) - 0.35, lab, fontsize=11, ha="center", va="bottom", color=(0.3, 0.3, 0.3))
    a.set_yticks([])
    a.set_xlim(-5.2, 7.2)
    a.set_ylim(-0.7, len(items) + 0.1)
    a.set_xticks(range(-4, 6))
    a.set_xticklabels(["0.1 ms", "1 ms", "10 ms", "0.1 s", "1 s", "10 s", "100 s", "1000 s", "10⁴ s", "10⁵ s"], fontsize=11)
    a.set_title("(d) 各件事发生的时间：相差十个数量级", fontsize=13.5)
    a.set_xlabel("时间（对数刻度）", fontsize=12)
    fig.savefig(os.path.join(OUT, "schematic_3_rates.png"), dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------------------------------
def box(ax, x, y, w, h, text, fc="#f4f6fa", ec=INK, fs=12.5, color=INK, lw=1.4, ls="-"):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.008,rounding_size=0.015",
                                facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=3))
    if text:
        ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=color, zorder=4, linespacing=1.5)


def fig_timestep():
    fig = plt.figure(figsize=(16.0, 15.6))
    ax = fig.add_axes([0.01, 0.005, 0.98, 0.99])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    x, w = 0.565, 0.49               # the main column
    xl, wl = 0.15, 0.26              # side notes
    xr, wr = 0.905, 0.17             # the retry box
    rows = [(0.907, 0.058, "① 盘点\n哪些格点是满的、哪些是界面；溶液里各离子有多少（活度系数）", "#eef1f6", INK),
            (0.818, 0.070, "② 定这一步的时长 τ\nτ = min( p$_{max}$ / ρ$_{max}$ ,  λ$^2$/(6D) ,  τ$_{max}$ )\n让最“活跃”的格点这一步的事件概率 ρ·τ ≤ p$_{max}$", "#eef1f6", INK),
            (0.723, 0.062, "③ 传输\n完全混合：把离子在所有孔隙格点间摊匀\n（或：每个 cell 随机游走；或：隐式扩散——直接把扩散方程推进一大步）", "#e3ecf7", BLUE),
            (0.617, 0.086, "④ 溶解（作为“源”）\nE = R·τ·g(这一步末尾的溶液组成)\n右边的 g 又随 E 变 → 用二分法解 E\n固相立刻移走，放出的离子暂存", "#f1ece6", BROWN),
            (0.486, 0.106, "⑤ 沉淀 + 成核（解一个小 ODE）\n按“谁最先被耗尽”分组；g = 那种反应物还剩的比例\n在 τ 内用两级隐式方法（SDIRK）积分 → 各通道的事件数\n新核的数目 ≤ p$_{nuc}$ × 合格格点数", "#e3ecf7", BLUE),
            (0.360, 0.090, "⑥ 把事件数落地\n总量随机取整 → 分给生长格点（等份额、以容量封顶）\n放不下的不执行；核对：没有透支、没有丢失", "#e3ecf7", BLUE)]
    for y, h, text, fc, ec in rows:
        box(ax, x, y, w, h, text, fc=fc, ec=ec)
    for (y0, h0, *_), (y1, h1, *_) in zip(rows[:-1], rows[1:]):
        arrow(ax, (x, y0 - h0 / 2), (x, y1 + h1 / 2), lw=1.7)
    yd, hd, hw = 0.238, 0.060, 0.222
    ax.add_patch(Polygon([(x, yd + hd), (x + hw, yd), (x, yd - hd), (x - hw, yd)], closed=True,
                         facecolor="#fdf3e0", edgecolor=GOLD, linewidth=1.5, zorder=3))
    ax.text(x, yd, "⑦ 复查\n步后任何通道的 ρ·τ 超界了吗？\n想要的溶质多于可用量了吗？", ha="center", va="center", fontsize=12, zorder=4, linespacing=1.4)
    arrow(ax, (x, rows[-1][0] - rows[-1][1] / 2), (x, yd + hd), lw=1.7)
    ya, ha_ = 0.095, 0.074
    box(ax, x, ya, w, ha_, "通过 → 接受这一步\nt += τ，回到 ①（下一个时间步）", fc="#e6f4e6", ec=GREEN)
    arrow(ax, (x, yd - hd), (x, ya + ha_ / 2), color=GREEN, lw=1.7)
    ax.text(x + 0.015, (yd - hd + ya + ha_ / 2) / 2, "没有 → 通过", fontsize=12, color=GREEN, ha="left", va="center")
    hr = 0.175
    box(ax, xr, yd, wr, hr, "", fc="#fbeaea", ec=RED)
    ax.text(xr, yd, "有 → 回滚，缩短步长\n\n恢复步首的快照，\n在 [0, τ$_0$] 上二分 11 次，\n找最大的可接受 τ；\n每次重放同一套随机数", ha="center", va="center",
            fontsize=12, color=RED, zorder=4, linespacing=1.5)
    arrow(ax, (x + hw, yd), (xr - wr / 2, yd), color=RED, lw=1.7)
    ax.text((x + hw + xr - wr / 2) / 2, yd + 0.014, "有", fontsize=12.5, color=RED, ha="center", va="bottom")
    y3 = rows[2][0]
    arrow(ax, (xr, yd + hr / 2), (xr, y3), color=RED, lw=1.7)
    arrow(ax, (xr, y3), (x + w / 2, y3), color=RED, lw=1.7)
    ax.text(0.5, 0.988, "一个时间步里发生什么（mean 模式：完全混合 + 均值浓度）", ha="center", va="top", fontsize=17, color=INK)
    box(ax, xl, 0.773, wl, 0.200, "", fc="#fbfbfb", ec=(0.6, 0.6, 0.6), lw=1.0, ls="--")
    ax.text(xl, 0.773, "为什么要解 ODE，而不是\n对每个格点掷骰子？\n\n论文的显式算法要求 p = ρ·τ ≤ 1。\n可有的反应快到百万分之一秒一步\n（刚出现的 C-S-H 晶核），\n有的慢到几小时：按最快的走，\n7 小时要走上几十亿步。\n\n把沉淀/成核在一小段 τ 内连续\n求解、再取整成事件，7 小时\n只要三千多步。", ha="center", va="center",
            fontsize=11.8, color=INK, linespacing=1.5)
    box(ax, xl, 0.520, wl, 0.250, "", fc="#fbfbfb", ec=(0.6, 0.6, 0.6), lw=1.0, ls="--")
    ax.text(xl, 0.520, "“源”和“汇”必须对上\n\n硅酸根是痕量：整个溶液里只有\n几千个 cell，一步之内就可能被吃光。\n若按步首的组成溶解、再按步末的\n组成沉淀，浓度会一步步“锯齿”摆动，\n答案还依赖步长。\n\n所以溶解量取在这一步的准稳态\n组成上：E = R·τ·g(E)。\n成核也一样：要把成核的爆发在\n时间里分辨开（nuc$_{tau}$）。", ha="center", va="center",
            fontsize=11.8, color=INK, linespacing=1.5)
    fig.savefig(os.path.join(OUT, "schematic_4_timestep.png"), dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    cjk()
    fig_lattice()
    fig_rules()
    fig_rates()
    fig_timestep()
    print("written:", sorted(f for f in os.listdir(OUT) if f.startswith("schematic_")))
