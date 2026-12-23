"""Pictures of the lattice: phase maps of slices at several times, and the histories.

    from hydratica.plotting import phase_map, microstructure_figure, history_figure, cjk
    phase_map(Np, Nfull, colors, shape, axis, index, project)   -> RGBA array of one image
    microstructure_figure(snaps, Nfull, colors, shape, filename, ...)   grid of phase maps
    history_figure(h, filename, ...)                                concentrations and solids vs time
    cjk()                                                           Chinese labels (Microsoft YaHei / SimHei)

Colouring of a site ("dominant"): the hue of the phase with the largest volume fraction, shaded
by the total solid fraction -- a dense CH site is saturated, a porous C-S-H gel site (packing
0.6) is 40 % pore-white, C3S is dark grey, pore is white.  `project="first"` shows the first
occupied site along the viewing axis (the surface of the microstructure), `"max"` the maximum
volume fraction of each phase along the axis; the default is one slice.
"""
import math

import numpy as np

PORE = (1.0, 1.0, 1.0)


def cjk():
    """Use a Chinese-capable sans font for figure text when one is installed."""
    import matplotlib
    from matplotlib import font_manager
    names = {f.name for f in font_manager.fontManager.ttflist}
    for cand in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC", "WenQuanYi Micro Hei"):
        if cand in names:
            matplotlib.rcParams["font.sans-serif"] = [cand, "DejaVu Sans"]
            matplotlib.rcParams["axes.unicode_minus"] = False
            return cand
    return None


def site_rgba(Np, Nfull, colors, mode="dominant"):
    """Np[nphase, nsites] -> RGBA[nsites, 4].  mode "dominant": hue of the main phase, shade = total
    solid fraction; "blend": volume-fraction weighted mixture of all phases."""
    frac = np.stack([np.asarray(Np, dtype=float)[p] / Nfull[p] for p in range(Np.shape[0])])   # [nphase, ns]
    solid = frac.sum(axis=0)
    rgb = np.zeros((3, Np.shape[1]))
    if mode == "dominant":
        dom = np.argmax(frac, axis=0)
        hue = np.stack([np.array(colors[p]) for p in range(Np.shape[0])])       # [nphase, 3]
        rgb = hue[dom].T * solid[None, :]
    else:
        for p in range(Np.shape[0]):
            rgb += frac[p][None, :] * np.array(colors[p])[:, None]
    rgb += (1.0 - solid)[None, :] * np.array(PORE)[:, None]
    rgba = np.vstack([np.clip(rgb, 0, 1), np.ones((1, Np.shape[1]))])
    return rgba.T


def phase_map(Np, Nfull, colors, shape, axis=0, index=None, project=None, mode="dominant"):
    """RGBA image (h, w, 4).  By default the slice perpendicular to `axis` through `index` (box
    centre by default).  project="first": the first occupied site along `axis` (what a viewer sees);
    "max": the maximum volume fraction of each phase along `axis`."""
    Np = np.asarray(Np, dtype=float)
    if project:
        frac = np.stack([Np[p] / Nfull[p] for p in range(Np.shape[0])]).reshape(len(Nfull), *shape)
        solid = frac.sum(axis=0)                                     # [nx, ny, nz]
        if project == "first":
            occ = solid >= 0.5                                       # a site that is at least half solid
            first = np.argmax(occ, axis=axis)                        # index of the first occupied site
            has = occ.any(axis=axis)
            idx = np.moveaxis(np.expand_dims(np.expand_dims(first, 0), -1), -1, axis + 1)   # [1, ..., 1]
            img = np.moveaxis(np.take_along_axis(frac, idx, axis=axis + 1)[..., 0], 0, -1)  # [h, w, nphase]
            img[~has] = 0.0
        else:
            img = np.moveaxis(frac.max(axis=axis), 0, -1)           # [h, w, nphase]
        dom = np.argmax(img, axis=-1)
        hue = np.array(colors)
        rgb = hue[dom] * img.sum(axis=-1)[..., None]
        rgb += (1.0 - img.sum(axis=-1))[..., None] * np.array(PORE)
        rgba = np.concatenate([np.clip(rgb, 0, 1), np.ones(rgb.shape[:2] + (1,))], axis=-1)
        if axis == 2:
            rgba = rgba[::-1]
        elif axis == 0:
            rgba = rgba.transpose(1, 0, 2)
        return np.ascontiguousarray(rgba)
    index = shape[axis] // 2 if index is None else index
    rgba = site_rgba(Np, Nfull, colors, mode).reshape(*shape, 4)
    sl = [slice(None)] * 3
    sl[axis] = index
    img = rgba[tuple(sl)]               # (h, w, 4)
    if axis == 2:                       # keep z vertical, x horizontal
        img = img.transpose(1, 0, 2)[::-1]
    elif axis == 0:
        img = img.transpose(1, 0, 2)
    return np.ascontiguousarray(img)


def microstructure_figure(snaps, Nfull, colors, shape, filename, axis=2, index=None, labels=None,
                          titles=(), project=None, mode="dominant", suptitle=None, ncol=3, dpi=150,
                          pore_label="pore"):
    """Grid of phase maps, one per snapshot time.  `snaps` = {t: Np}; `labels` = phase names."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    times = sorted(snaps)
    ncol = min(ncol, len(times))
    nrow = math.ceil(len(times) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 3.6 * nrow), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for k, t in enumerate(times):
        ax = axes.flat[k]
        img = phase_map(snaps[t], Nfull, colors, shape, axis, index, project, mode)
        ax.imshow(img, interpolation="nearest")
        ax.set_title(titles[k] if titles else f"t = {t:g} s", fontsize=11)
        ax.axis("on")
        ax.set_xticks([])
        ax.set_yticks([])
    if labels:
        handles = [Patch(color=PORE, label=pore_label)] + [Patch(color=colors[p], label=labels[p])
                                                           for p in range(len(colors))]
        fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=10)
    if suptitle:
        fig.suptitle(suptitle, fontsize=12)
    fig.tight_layout(rect=(0, 0.05 if labels else 0, 1, 0.96 if suptitle else 1))
    fig.savefig(filename, dpi=dpi)
    plt.close(fig)
    return filename


def history_figure(h, filename, xi, n_liq, species=(("Ca", 0),), solids=(("C3S", 0),), alpha0=None,
                    log_time=False, extra=None, suptitle=None, dpi=150):
    """Two panels: free concentrations (mmol/L) and solid volume fractions versus time.
    `extra` = optional callable(ax) to add curves to the concentration panel."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = h["t"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for name, s in species:
        a1.plot(t, h["totals"][:, s] * xi / n_liq, label=name)
    a1.set_xlabel("time (s)")
    a1.set_ylabel("concentration (mmol/L)")
    a1.legend(fontsize=9)
    a1.grid(alpha=0.3)
    if log_time:
        a1.set_xscale("log")
    for name, p in solids:
        a2.plot(t, h["solid"][:, p], label=name)
    a2.set_xlabel("time (s)")
    a2.set_ylabel("solid cells")
    a2.legend(fontsize=9)
    a2.grid(alpha=0.3)
    if log_time:
        a2.set_xscale("log")
    if suptitle:
        fig.suptitle(suptitle)
    fig.tight_layout()
    fig.savefig(filename, dpi=dpi)
    plt.close(fig)
    return filename
