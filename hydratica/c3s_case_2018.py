"""C3S hydration with the published parameter set of Bullard, Hagedorn, Ley, Hu, Griffin & Terrill 2018
(J Am Ceram Soc 101:1453): a small cluster of triclinic C3S particles reacting in a calcium hydroxide
solution, the system the authors compared with nano-tomography (nCT, 15.6 nm voxels) -- E3c.

Everything numerical below is from Tables 2-3 and Eqs. (3)-(10) of the paper (lnK with activities in
mol/L, converted to mol m^-3 here; k in mol m^-2 s^-1):

  C3S + 4H2O <=> 3Ca2+ + H3SiO4- + 5OH-   affinity law, Eq. (3): k = 112.5, lnK = -39.0, s = 20.05,
                                          r = 3.73 (Q counts the water activity, Eq. (4): its mole
                                          fraction, 0.999 here, not counted)
  C-S-H = IDEAL SOLID SOLUTION of two end members (Bullard & Scherer 2016, JACS 99:4137):
      C2S3H12 <=> 2Ca2+ + 3H3SiO4- + OH-  + 7H2O      lnK = -37.43   nucleation on C3S: I0B = 1.1e27, q = 2.0e9
      C5S3H12 <=> 5Ca2+ + 3H3SiO4- + 7OH- + 4H2O      lnK = -80.43   nucleation on C3S: I0B = 7.3e26, q = 1.7e10
      growth, Eq. (10): dN/dt = k_CSH A_CSH (beta_Tot - 1)^3 with beta_Tot = beta_1 + beta_2; the solid
      that forms has the composition beta_k / beta_Tot (chemistry.Growth)
  Ca(OH)2 <=> Ca2+ + 2OH-                 k = 7.2, lnK = -11.97; nucleation ON C-S-H: I0B = 7.35e26, q = 2.5e9
  CaOH+ <=> Ca2+ + OH- (lnK -2.81);  H3SiO4- + OH- <=> H2SiO4^2- + H2O (lnK 1.91)
  Opacity, Eq. (6): A_eff/A = 1 - eta min(1, (phi/phi_max)^(2/3)); (eta, phi_max) = (0.75, 0.2) for C2S3H12
  and (0.50, 1.0) for C5S3H12 (summed over the two, as in the 2015 case)
  Setup of the paper: lambda = 1 um; 51 x 51 x 37 lattice, periodic on the four vertical sides, one
  layer of C3S below the needle, w/c 5.0; 15 mmol/L CH solution, 25 C, 7 h; complete mixing.

PAPER INCONSISTENCIES, and what we do about them (docs/ARCHITECTURE.md section 6):
  * The C-S-H growth constant is printed as 1.5e-7 in the column headed "umol m^-n s^-1".  Neither
    reading works.  1.5e-7 UMOL m^-2 s^-1 is 1e6-1e7 times too slow to give the paper's own C-S-H
    volume (with beta_Tot ~ 1.3, Fig. 8, and at most 5e4 um^2 of C-S-H area, 7 h give less than
    1e-5 pmol where the paper reports 1.957 pmol).  1.5e-7 MOL m^-2 s^-1 gives that volume, but then
    the steady state sits at beta_Tot ~ 1.7 with ~60 uM of silicate (run of this case), where the
    paper reports beta_Tot ~ 1.3 and ~10 uM, and the growth flux would be 6 times below that of 2015
    (0.003 umol m^-2 s^-1 x (beta - 1) ~ 8), contrary to the stated "approximately the same rate of
    growth".  We use k_CSH = 1.5e-6 MOL m^-2 s^-1 (1.5 umol): with the 1800-7500 sites of C-S-H of
    the 7 h runs it gives beta_Tot 1.22-1.41 (1.32-1.41 from one nucleus, 1.22 when C-S-H covers the C3S
    surface as in the paper, --cover 1; the paper: ~1.3), 27-40 uM of silicate at 7 h (12-17 uM between 1 and 2 h with the surface covered; the paper: ~10 uM at 40 min), and a steady growth
    flux (0.04 umol m^-2 s^-1) within a factor 1.7 of 2015's.
  * Table 4 counts C-S-H in formula units of the end members (3 Si, Vm = 633.6 cm^3 mol^-1): 1.957 pmol
    are 1248 um^3, and 5.87 pmol of Si then balance CH = 1.33 x 5.87 + 1.44 (the initial solution) -
    ~1.7 (dissolved) ~ 7.5 pmol against the reported 7.95.  We report both units.  That balance also
    means that in the paper more C3S dissolves from the bed below the needle than from the cluster
    itself; the same happens here (cluster 0.84, bed 4.80 pmol at 7 h).
  * Eq. (10) is a growth law; below beta_Tot = 1 the same expression is used as a dissolution rate
    (negative), which never happens in the paper's run and rarely here.
  * The early transient, and the nuclei.  The paper's C-S-H covers the C3S surface within a minute
    ("6 um^-2") and its calcium reaches ~35 mmol/L, where CH nucleates (104 nuclei), within 17 min.
    Here ONE C-S-H nucleus forms, at ~40-55 s: silicate rises until beta_Tot ~ 50, the first nucleus
    grows so fast (cubic law) that it holds the solution there, and no second one forms before the
    saturation settles below the nucleation threshold; CH then nucleates at ~150–180 min, when the
    calcium reaches 35 mmol/L.  Why the paper gets thousands of nuclei is NOT explained by the
    published equations.  [estimate] With tau = 1/rho every C3S interface site dissolves exactly one
    cell per step, i.e. 17 uM of silicate per step over the whole (mixed) solution, so the
    nucleation cliff (beta_Tot ~ 50, silicate ~360 uM) is reached after ~20 steps (~30 s: the step
    grows from 4 ms to ~3 s; the paper: nucleation < 60 s), and from there a first nucleus grows at
    3.5e5 events/s against a dissolution source of ~1e3 events/s: whichever algorithm is used, it
    should pinch the supersaturation off within seconds, after a few nuclei at most (here: one).
    Thousands of nuclei need the first ones to grow far more slowly than k_CSH at beta_Tot ~ 1.3
    implies, or a much larger first step (p_max ~ 20); the paper's xi and tau are unpublished.
    Emulating the paper's state by releasing 0.3 s of plateau-rate dissolution at once (--prime,
    removed) put beta_Tot at 3000: with the nucleation then resolved in time (nuc_tau)
    the step collapsed to 5e-16 s for 1e6 steps, i.e. such a burst cannot be integrated.  `--cover f`
    is the usable experiment: at the first natural nucleus a C5S3H12 nucleus is seeded in a fraction
    f of the eligible sites.  (Nuclei seeded at t = 0 instead dissolve again: the solution is not
    yet supersaturated.)  The 7 h amounts hardly depend on it (C-S-H 1.51 / 1.70 / 1.86 pmol, CH
    4.95 / 5.82 / 6.55 at f = 0.02 / 0.1 / 1), but beta_Tot does: 1.32-1.41 from one nucleus, 1.22
    with the surface covered, where the paper has ~1.3.  What is NOT reproduced is the paper's
    first 40 min: with the published affinity law the dissolution flux is 0.2-0.3 % of its plateau
    at these compositions and the calcium reaches 28-29 mmol/L at 40 min (37 in the paper),
    whatever the number of nuclei.
  * Growth limited by room.  The paper says nothing about precipitation into a site that cannot hold
    it.  A growth site takes events up to its capacity (its own room, else that of the neighbouring
    site with the most room) and what nobody can hold is not executed (docs/ARCHITECTURE.md).  With
    the excess handed to any neighbour with room, a CH or C-S-H nucleus in a surface site 99.9 %
    full gave one cell to each of its nearly full lateral neighbours every step and turned them into
    full-rate growth sites: a layer one cell thick over the whole surface within minutes, which
    lowered beta_Tot and accelerated everything.

OUR CHOICES where the paper is silent or its data are not available (see docs/ARCHITECTURE.md):
  * The particle cluster.  The tomograph of the real cluster (about 500 um^3, 1.57 ng) is not
    available: a synthetic cluster of spheres with diameters in [1, 7.5] um (95 % of the powder by
    ASEM) is grown around the centre of the box instead, digitized with 4^3 sub-samples per site so
    that surface sites are partly filled, as in the paper's coarse-grained tomograph.
  * Non-periodic top and bottom.  The lattice is periodic in z; a full layer of inert solid ("cap", the
    needle and the epoxy above) closes the top, and the C3S bed below the cluster is 2 layers thick so
    that its lower face touches the cap through the periodic boundary: for every growth and
    dissolution rule this is a box that is open in z, without touching the kernel.  Two layers of bed
    also give the paper's w/c = 5 by volume.
  * xi = 0.5 mol m^-3 per cell, p_max = 1.0 (steps of ~1.5 s), tau_max = 60 s.  Up to the CH
    nucleation the result does not depend on p_max (0.3 and 1.0: C3S dissolved and C-S-H formed
    within 1 % up to 2 h); afterwards the system hangs on ONE C-S-H nucleus, and where it sits and
    where the few CH nuclei form move the 7 h amounts by +-20 % (C-S-H 1.52-2.11 pmol over three
    seeds), far more than the step does.  The CH nucleation is not capped (p_nuc = 1: the paper
    reports nucleus counts).  The C-S-H nucleation is a race decided within about a second: the first
    nucleus grows so fast that it drains the silicate before a second one forms.  It is therefore
    resolved in time (nuc_tau with p_nuc = 2e-5 on the C-S-H channels: the step shrinks to ~0.1 s
    while the nucleation rate rises); without that the number of nuclei depended on the step and the
    seed (2-199).  `--cover f` adds nuclei at that moment, the state of the paper's first minute.
  * T = 298.15 K, no reaction enthalpies (isothermal); Kielland parameters of CaOH+, H3SiO4- and
    H2SiO4^2- as in the 2015 case (not tabulated in the paper).

    python -m hydratica.c3s_case_2018 [--hours 7] [--quick] [--numpy] [--p-max 1] [--cover f] [--seed n]
"""
import argparse
import math
import time

import numpy as np

from .chemistry import (Solute, Phase, Activity, dissolution_precipitation, affinity_dissolution,
                        cnt_nucleation, aqueous_equilibrium, solid_solution)
from .simulation import Simulation, HAS_CPP

LAM, XI = 1e-6, 0.5                                  # m ; mol m^-3 per cell (OUR CHOICE)
T_REF = 298.15
SHAPE = (51, 51, 37)                                 # the paper's lattice
C_CH0 = 15.0                                         # mol m^-3 ; 15 mmol/L CH solution
P_NUC_CSH = 2e-5                                    # OUR CHOICE: bound on rho_nuc tau of the C-S-H channels.
                                                     # With nuc_tau the nucleation burst is resolved in time:
                                                     # the first nuclei grow so fast (the cubic law at
                                                     # beta_Tot ~ 50) that they drain the silicate within
                                                     # ~1 s, so how many nuclei form is decided in that
                                                     # second -- unresolved, the count ranged from 2 to 199
                                                     # with the seed
P_NUC_CH = 1.0                                      # OUR CHOICE: no cap on the CH nuclei per step
TAU_MAX = 60.0                                       # s (OUR CHOICE, as in the 2015 case)
P_MAX = 1.0                                          # OUR CHOICE: bound on the dissolution propensity per
                                                     # interface site.  The dissolution is integrated at the
                                                     # quasi-steady composition of the step (as in the 2015 case,
                                                     # where alpha(3 h) was 0.026 / 0.025 / 0.025 at p_max = 1 /
                                                     # 0.1 / 0.02), so the step only sets the time resolution:
                                                     # 1.0 gives steps of ~1.5 s here (0.1: 0.15 s, 7x the cost)
K_C3S, LN_K_C3S, S_AFF, R_AFF = 112.5e-6, -39.0, 20.05, 3.73      # Table 3 / Eq. (3)
K_CSH, GROWTH_POWER = 1.5e-6, 3                      # Table 3 / Eq. (10): MOL m^-2 s^-1 -- the table prints
                                                     # 1.5e-7 under "umol m^-n s^-1", which cannot be right in
                                                     # either unit (see the docstring)
LN_K = {1: -37.43, 2: -80.43}                        # C2S3H12, C5S3H12
NUC_CSH = {1: (1.1e27, 2.0e9), 2: (7.3e26, 1.7e10)}  # hetero on C3S
NUC_CH = (7.35e26, 2.5e9)                            # hetero on C-S-H
K_CH, LN_K_CH = 7.2e-6, -11.97
OPACITY = {1: (0.75, 0.2), 2: (0.50, 1.0)}           # Table 2
RHO_C3S = 3150.0                                     # kg m^-3
# diameters of the synthetic cluster (um): 95 % of the powder lies between 1 and 7.5 um; the sum of
# the sphere volumes is 492 um^3 = 1.55 ng (the paper: about 500 um^3, 1.57 ng)
DIAM = (7.0, 6.0, 5.0, 4.5, 4.0, 3.5, 3.0, 2.5, 2.0, 2.0)
BED_LAYERS = 2

SOLUTES = [Solute("Ca2+", 2, D=0.79e-9, kielland_a=6.0),
           Solute("CaOH+", 1, D=0.71e-9, kielland_a=3.5),
           Solute("H3SiO4-", -1, D=0.70e-9, kielland_a=4.0),
           Solute("H2SiO4^2-", -2, D=0.70e-9, kielland_a=4.0),
           Solute("OH-", -1, D=5.28e-9, kielland_a=3.5)]
CA, CAOH, H3, H2, OH = range(5)
Z2 = [s.charge ** 2 for s in SOLUTES]
KA = [s.kielland_a for s in SOLUTES]
PHASES = [Phase("C3S", 72.4e-6), Phase("C-S-H C2S3H12", 633.6e-6, permeable=True),
          Phase("C-S-H C5S3H12", 747.2e-6, permeable=True), Phase("Ca(OH)2", 33.1e-6),
          Phase("cap", 72.4e-6)]
C3S, CSH_A, CSH_B, CH, CAP = range(5)
# Ca and Si per formula unit of the end members
CA_OF, SI_OF = {CSH_A: 2, CSH_B: 5}, {CSH_A: 3, CSH_B: 3}

# benchmarks of the paper: nucleation (p. 11), Table 4 (7 h, pmol), Fig. 5 (volumes), Fig. 7 (solution
# path, end point at 40 min read off +-10 %), Fig. 8 (beta_Tot ~ 1.3, beta_C3S < 0.1)
PAPER = dict(t_csh="< 60 s", dens_csh=6.0, t_ch=17.0 / 60.0, dt_ch=5.0 / 60.0, n_ch=104,
             amounts={"C3S": -1.326, "CSH": 1.957, "CH": 7.950}, vol={"CSH": 1248.0, "CH": 265.0},
             ca_si=1.667, beta_tot=1.3, alpha_7h=0.18, ca_end=37.0, si_end=10.0)


def reactions(T=T_REF):
    """Tables 2-3 of the paper at 298.15 K (isothermal: no enthalpies are given)."""
    rx = solid_solution([(CSH_A, {CA: 2, H3: 3, OH: 1}, LN_K[CSH_A], "C2S3H12"),
                         (CSH_B, {CA: 5, H3: 3, OH: 7}, LN_K[CSH_B], "C5S3H12")], K_CSH, GROWTH_POWER, first=0)
    for r, p in zip(rx, (CSH_A, CSH_B)):
        r.nuc = cnt_nucleation(*NUC_CSH[p], "hetero", (C3S,), P_NUC_CSH)
    rx += dissolution_precipitation(CH, {CA: 1, OH: 2}, K_CH, 0.0, math.exp(LN_K_CH) * 1000.0 ** 3, 0.0, "CH",
                                    nucleation=cnt_nucleation(*NUC_CH, "hetero", (CSH_A, CSH_B), P_NUC_CH))
    rx.append(affinity_dissolution(C3S, {CA: 3, H3: 1, OH: 5}, K_C3S, LN_K_C3S, S_AFF, R_AFF,
                                   blocking=OPACITY, name="C3S"))
    rx.append(aqueous_equilibrium({CAOH: 1}, {CA: 1, OH: 1}, -2.81, 0.0, "CaOH+"))
    rx.append(aqueous_equilibrium({H3: 1, OH: 1}, {H2: 1}, 1.91, 0.0, "H3SiO4-"))
    return rx


# ------------------------------------------------------------------ geometry
def cluster(shape=SHAPE, diam=DIAM, centre=None, seed=3):
    """A synthetic stand-in for the tomographed cluster: spheres of diameters `diam` (um) placed on
    top of one another (touching, a little embedded) around `centre`.  Returns the solid volume
    fraction of every lattice site (4^3 sub-samples per site)."""
    rng = np.random.default_rng(seed)
    r = np.asarray(diam, float) / 2.0
    centre = np.array([shape[0] / 2.0, shape[1] / 2.0, 18.0]) if centre is None else np.asarray(centre, float)
    cents = np.zeros((r.size, 3))
    cents[0] = centre
    for i in range(1, r.size):
        for _ in range(20000):
            j = rng.integers(0, i)
            u = rng.normal(size=3)
            u /= np.linalg.norm(u)
            c = cents[j] + u * (r[i] + r[j] - 0.3 * min(r[i], r[j]))
            if np.any(c - r[i] < 1.0) or np.any(c + r[i] > np.asarray(shape) - 2.0):
                continue
            if np.linalg.norm(c - centre) > 2.5 * r.max():
                continue                                   # a compact cluster
            ok = all(np.linalg.norm(c - cents[k]) >= r[i] + r[k] - 0.5 * min(r[i], r[k]) for k in range(i))
            if ok:
                break
        else:
            raise RuntimeError("cluster: could not place sphere %d" % i)
        cents[i] = c
    return digitize(cents, r, shape)


def digitize(cents, r, shape, nsub=4):
    """Solid volume fraction of every lattice site from spheres (centres, radii in lattice units),
    from nsub^3 sub-samples per site."""
    offs = (np.arange(nsub) + 0.5) / nsub
    ax = [(np.arange(n)[:, None] + offs[None, :]).ravel() for n in shape]
    solid = np.zeros((ax[0].size, ax[1].size, ax[2].size), dtype=bool)
    for c, rad in zip(cents, r):
        lo = [max(0, int((c[k] - rad - 1.0) * nsub)) for k in range(3)]
        hi = [min(ax[k].size, int((c[k] + rad + 1.0) * nsub) + 1) for k in range(3)]
        d2 = ((ax[0][lo[0]:hi[0], None, None] - c[0]) ** 2 + (ax[1][None, lo[1]:hi[1], None] - c[1]) ** 2
              + (ax[2][None, None, lo[2]:hi[2]] - c[2]) ** 2)
        solid[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] |= d2 <= rad * rad
    return solid.reshape(shape[0], nsub, shape[1], nsub, shape[2], nsub).mean(axis=(1, 3, 5))


def regions(shape=SHAPE, layers=BED_LAYERS, frac=None):
    """Masks of the three regions: the cluster, the C3S bed and the cap."""
    bed = np.zeros(shape, bool)
    bed[:, :, :layers] = True
    cap = np.zeros(shape, bool)
    cap[:, :, -1] = True
    return dict(cluster=(frac > 0) & ~bed & ~cap, bed=bed, cap=cap)


def make(engine="auto", seed=1, xi=XI, p_max=P_MAX, tau_max=TAU_MAX, shape=SHAPE, layers=BED_LAYERS,
         frac=None, c_ch=C_CH0):
    """The cluster on its C3S bed in a CH solution.  Returns (sim, masks)."""
    sim = Simulation(LAM, *shape, SOLUTES, PHASES, reactions(), xi, T=T_REF, transport="mix", mix_style="mean",
                     p_max=p_max, activity="edh", seed=seed, engine=engine, tau_max=tau_max, nuc_tau=True)
    frac = cluster(shape) if frac is None else frac
    Np = np.zeros((sim.nphase, sim.ns))
    Np[C3S] = frac.ravel() * sim.Nfull[C3S]
    m = regions(shape, layers, frac)
    Np[C3S] += m["bed"].ravel() * sim.Nfull[C3S]
    Np[CAP] = m["cap"].ravel() * sim.Nfull[CAP]
    sim.Np = Np
    sim.set_concentration(CA, c_ch)
    sim.set_concentration(OH, 2.0 * c_ch)
    sim.n_seeded = 0
    return sim, m


def seed_nuclei(sim, phase, cover, seed):
    """One cell of `phase` in a random fraction `cover` of the sites where C-S-H can nucleate (pore
    sites next to C3S: the rule of the nucleation channel, _nuc_mask).  Called at the first natural
    nucleus, i.e. in the supersaturated solution the burst really happens in: the paper reports C-S-H
    all over the C3S surface within its first minute ("6 um^-2") where one nucleus forms here.
    Returns the number of nuclei."""
    if cover <= 0.0:
        return 0
    Np = sim.Np
    idx = np.arange(sim.ns).reshape(sim.nx, sim.ny, sim.nz)
    nbr = np.stack([np.roll(idx, s, a).ravel() for a in range(3) for s in (1, -1)])
    ok = (~sim.is_full()) & (Np[phase] == 0) & (Np[C3S][nbr] > 0).any(axis=0)
    xs = np.nonzero(ok)[0]
    pick = xs[np.random.default_rng(seed).random(xs.size) < cover]
    Np[phase, pick] = 1.0
    sim.Np = Np
    return int(pick.size)


def run_seeded(sim, t_end, cover, seed, sample_every, snapshot_times=()):
    """Simulation.run, in two legs: the first minute (or, with cover > 0, the time up to the first
    natural C-S-H nucleus) in short slices sampled every step -- the table has rows at 1 s and 10 s --,
    then the rest at sample_every.  At the end of the first leg the nuclei of `cover` are seeded
    (seed_nuclei).  The histories of the legs are concatenated.  Sets sim.n_seeded and sim.t_seeded."""
    parts = []
    while sim.t < 60.0 - 1e-12 and (cover <= 0.0 or sim.nucleation_events == 0):
        t_next = min(sim.t + 0.5, 60.0)
        parts.append(sim.run(t_next, sample_every=1, snapshot_times=tuple(
            s for s in ((0.0,) if not parts else ()) + tuple(snapshot_times) if sim.t - 1e-12 <= s <= t_next + 1e-12)))
    sim.t_seeded = sim.t
    sim.n_seeded = seed_nuclei(sim, CSH_B, cover, seed + 1000) if sim.nucleation_events > 0 else 0
    parts.append(sim.run(t_end, sample_every=sample_every,
                         snapshot_times=tuple(s for s in snapshot_times if s > sim.t + 1e-12) if parts else snapshot_times))
    h = {}
    for k in parts[0]:
        if k == "snaps":
            h[k] = {}
            for p in parts:
                h[k].update(p[k])
        else:
            h[k] = np.concatenate([p[k] if i == 0 else p[k][1:] for i, p in enumerate(parts)], axis=0)
    return h


def wc(sim):
    """Water / cement mass ratio by volume of the current system (the inert cap excluded)."""
    nf = np.array(sim.Nfull)
    v = np.array([sim.Np[p].sum() for p in range(sim.nphase)]) / nf        # um^3 of every phase
    v_w = float(sim.ns - int((sim.Np[CAP] > 0).sum())) - float(v.sum())
    return v_w / (v[C3S] * RHO_C3S / 1000.0)


def saturation(c, T=T_REF):
    """Saturation indices from mean concentrations c (mol m^-3, the order SOLUTES) with the activity
    model of the case; activities on the mol/L scale, as in the paper."""
    g = Activity("edh").gamma(list(c), Z2, KA, T)
    a = [gi * ci / 1000.0 for gi, ci in zip(g, c)]
    ln = dict(C3S=3 * _ln(a[CA]) + _ln(a[H3]) + 5 * _ln(a[OH]),
              A=2 * _ln(a[CA]) + 3 * _ln(a[H3]) + _ln(a[OH]),
              B=5 * _ln(a[CA]) + 3 * _ln(a[H3]) + 7 * _ln(a[OH]),
              CH=_ln(a[CA]) + 2 * _ln(a[OH]))
    b = dict(C3S=math.exp(ln["C3S"] - LN_K_C3S), A=math.exp(ln["A"] - LN_K[CSH_A]),
             B=math.exp(ln["B"] - LN_K[CSH_B]), CH=math.exp(ln["CH"] - LN_K_CH))
    b["Tot"] = b["A"] + b["B"]
    return b


def _ln(x):
    return math.log(x) if x > 0.0 else -math.inf


def pmol(cells):
    """Moles (pmol) in a number of cells."""
    return np.asarray(cells) * XI * LAM ** 3 * 1e12


# ------------------------------------------------------------------ analysis
def analyse(sim, h, m):
    """Volumes (um^3) and amounts (pmol) of the solids, the composition of the C-S-H, the solution
    composition (mmol/L, Si in umol/L) and the saturation indices along the history."""
    t, solid = h["t"], h["solid"]
    vol = solid / np.array(sim.Nfull)[None, :]
    n_a, n_b = solid[:, CSH_A], solid[:, CSH_B]
    ca_si = np.where(n_a + n_b > 0, (2.0 * n_a + 5.0 * n_b) / np.maximum(3.0 * (n_a + n_b), 1e-9), np.nan)
    c = h["totals"] * XI / np.maximum(h["n_liq"], 1)[:, None]
    beta = np.full((len(t), 5), np.nan)
    for k in range(len(t)):
        if t[k] > 0.0:
            beta[k] = list(saturation(c[k]).values())          # C3S, A, B, CH, Tot
    # the C3S of each region at the snapshot times
    snap_t, snap_c3s = [], []
    for tt in sorted(h["snaps"]):
        Np = h["snaps"][tt]
        snap_t.append(tt)
        snap_c3s.append([pmol(Np[C3S][mk.ravel()].sum()) for mk in (m["cluster"], m["bed"])])
    return dict(t=t, vol=vol, amount=pmol(solid), ca_si=ca_si, c=c, beta=beta, sites=h["sites"],
                snap_t=np.asarray(snap_t), snap_c3s=np.asarray(snap_c3s))


def nucleation(sim, h):
    """The nuclei: C-S-H at 1 min (sites carrying it, and the nucleation events so far); CH from the
    nucleation events between the first and the last site that acquired CH, and the sites it reached."""
    t, st, nuc = h["t"], h["sites"], h["nuc"]
    k1 = min(int(np.searchsorted(t, 60.0)), len(t) - 1)
    out = dict(csh_sites=int(st[k1, CSH_A] + st[k1, CSH_B]), csh_a=int(st[k1, CSH_A]), csh_b=int(st[k1, CSH_B]),
               csh_nuc=int(nuc[k1]))
    has = np.nonzero(st[:, CH] > 0)[0]
    if has.size:
        k0 = has[0]
        grown = np.nonzero(np.diff(st[k0:, CH]) > 0)[0]
        k1 = k0 + grown[-1] + 1 if grown.size else k0
        out.update(t_ch=float(t[k0]), t_ch_end=float(t[k1]), n_ch=int(nuc[k1] - nuc[k0 - 1]) if k0 > 0 else int(nuc[k1]),
                   ch_sites=int(st[-1, CH]))
    else:
        out.update(t_ch=float("nan"), t_ch_end=float("nan"), n_ch=0, ch_sites=0)
    return out


def report(sim, h, m, label, hours):
    a = analyse(sim, h, m)
    t = a["t"]
    print(f"\n=== {label}: {sim.nx}x{sim.ny}x{sim.nz}, {sim.nsteps} steps to {t[-1] / 3600.0:.2f} h ===")
    v0 = a["vol"][0]
    n0 = h["snaps"][0.0]
    vol_cl0 = float(n0[C3S][m["cluster"].ravel()].sum()) / sim.Nfull[C3S]
    print(f"  w/c = {wc(sim):.1f}; lambda = {LAM*1e6:g} um, xi = {sim.xi:g}, p_nuc (C-S-H, CH) = {P_NUC_CSH:g}, {P_NUC_CH:g}; cluster "
          f"{vol_cl0:.0f} um^3 in {int(m['cluster'].sum())} sites, "
          f"bed {int(m['bed'].sum())} sites, cap {int(m['cap'].sum())} sites; overdraft {sim.overdraft}, "
          f"lost solid cells {sim.lost_solid}, nucleation events {sim.nucleation_events}")
    print(f"  {'t':>8s} {'a_tot':>6s} {'C3S diss':>9s} {'C-S-H':>8s} {'CH':>8s} {'Si(CSH)':>8s} {'Ca':>6s} {'Si uM':>7s} "
          f"{'OH':>6s} {'bC3S':>7s} {'bTot':>6s} {'bCH':>6s} {'Ca/Si':>6s} {'A':>5s} {'B':>5s} {'CH':>4s}   (pmol: C3S dissolved, "
          f"C-S-H formula units, CH; Ca, Si totals; last three: sites)")
    for tm in (1, 10, 60, 300, 1020, 1800, 3600, 7200, 14400, 21600, 25200):
        if tm > t[-1] + 1e-9:
            continue
        k = min(int(np.searchsorted(t, tm)), len(t) - 1)
        c, b, n = a["c"][k], a["beta"][k], a["amount"][k]
        diss = n[0] - a["amount"][0, C3S]
        si = (c[H3] + c[H2]) * 1000.0
        tt = f"{t[k]:.0f} s" if t[k] < 600 else f"{t[k] / 60:.0f} min" if t[k] < 7200 else f"{t[k] / 3600:.2f} h"
        print(f"  {tt:>8s} {diss / a['amount'][0, C3S]:6.3f} {diss:9.3f} {n[CSH_A] + n[CSH_B]:8.3f} {n[CH]:8.3f} "
              f"{3.0 * (n[CSH_A] + n[CSH_B]):8.3f} {c[CA] + c[CAOH]:6.2f} {si:7.2f} {c[OH]:6.2f} {b[0]:7.4f} {b[4]:6.2f} {b[3]:6.2f} "
              f"{a['ca_si'][k]:6.3f} {a['sites'][k, CSH_A]:5d} {a['sites'][k, CSH_B]:5d} {a['sites'][k, CH]:4d}")
    nuc = nucleation(sim, h)
    seeded = int(getattr(sim, "n_seeded", 0))
    k = len(t) - 1
    c = a["c"][k]
    csh_nuc = (f"{seeded} seeded + " if seeded else "") + f"{nuc['csh_nuc']} nucleation event(s) in the first minute"
    print(f"  nuclei: C-S-H: {csh_nuc}, the product covering {nuc['csh_sites']} sites "
          f"at 1 min ({nuc['csh_a']} C2S3H12, {nuc['csh_b']} C5S3H12); "
          f"CH: {nuc['n_ch']} nuclei, the first at {nuc['t_ch'] / 60:.1f} min, the last {nuc['t_ch_end'] / 60:.1f} min; "
          f"CH covers {nuc['ch_sites']} sites at the end")
    print(f"  paper: C-S-H nucleation < 60 s, 6 um^-2; CH: 104 nuclei from ~17 min for 5 min")
    cl = a["snap_c3s"][-1]
    print(f"  at {t[-1] / 3600:.2f} h: C3S dissolved {a['amount'][0, C3S] - a['amount'][k, C3S]:.3f} pmol in total "
          f"(cluster {a['snap_c3s'][0, 0] - cl[0]:.3f}, bed {a['snap_c3s'][0, 1] - cl[1]:.3f}); C-S-H "
          f"{a['amount'][k, CSH_A] + a['amount'][k, CSH_B]:.3f} pmol formula units = {3.0 * (a['amount'][k, CSH_A] + a['amount'][k, CSH_B]):.3f} pmol Si; "
          f"CH {a['amount'][k, CH]:.3f} pmol; Ca/Si {a['ca_si'][k]:.3f}; volumes C-S-H {a['vol'][k, CSH_A] + a['vol'][k, CSH_B]:.0f} um^3, "
          f"CH {a['vol'][k, CH]:.0f} um^3; Ca {c[CA] + c[CAOH]:.1f} mM, Si {(c[H3] + c[H2]) * 1000.0:.1f} uM, "
          f"beta_Tot {a['beta'][k, 4]:.2f}, beta_C3S {a['beta'][k, 0]:.3f}")
    print(f"  paper at 7 h: C3S -1.326 pmol (cluster), C-S-H +1.957 pmol formula units, CH +7.950 pmol; Ca/Si 1.667; "
          f"volumes 1248 and 265 um^3; Ca ~37 mM, Si ~10 uM; beta_Tot ~1.3, beta_C3S < 0.1")
    return a


COLORS = [(0.18, 0.18, 0.22), (0.45, 0.80, 0.95), (0.10, 0.35, 0.80), (0.98, 0.85, 0.15), (0.55, 0.35, 0.25)]
LABELS_CN = ["C$_3$S", "C-S-H C$_2$S$_3$H$_{12}$", "C-S-H C$_5$S$_3$H$_{12}$", "Ca(OH)$_2$", "惰性盖层"]


def _fmt_t(seconds, cn=True):
    if seconds < 60.0:
        return f"{seconds:.0f} 秒" if cn else f"{seconds:.0f} s"
    if seconds < 3600.0:
        return f"{seconds / 60:.0f} 分钟" if cn else f"{seconds / 60:.0f} min"
    return f"{seconds / 3600:g} 小时" if cn else f"{seconds / 3600:g} h"


def figures(sim, h, a, m, tag, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .plotting import microstructure_figure, cjk
    font = cjk()
    cn = font is not None
    shape = (sim.nx, sim.ny, sim.nz)
    times = sorted(h["snaps"])
    titles = [_fmt_t(k, cn) for k in times]
    zc = int(np.argwhere(m["cluster"])[:, 2].mean())
    microstructure_figure({k / 3600: v for k, v in h["snaps"].items()}, sim.Nfull, COLORS, shape,
                          f"{fig_dir}/c3s2018_{tag}_slice.png", axis=2, index=zc, labels=LABELS_CN if cn else None,
                          titles=titles, ncol=4, pore_label="孔隙" if cn else "pore",
                          suptitle=("C$_3$S 颗粒团水化（Bullard 2018 参数集）：过颗粒团中心的水平切片"
                                    if cn else "C3S cluster hydration (Bullard 2018 parameter set): horizontal slice through the cluster"))
    microstructure_figure({k / 3600: v for k, v in h["snaps"].items()}, sim.Nfull, COLORS, shape,
                          f"{fig_dir}/c3s2018_{tag}_xz.png", axis=1, project="max", labels=LABELS_CN if cn else None,
                          titles=titles, ncol=4, pore_label="孔隙" if cn else "pore",
                          suptitle=("沿 y 的最大投影：底部 C$_3$S 床、颗粒团、顶部的惰性盖层"
                                    if cn else "maximum projection along y: C3S bed, cluster, inert cap on top"))
    t = a["t"]
    tl = t[t > 0]
    sel = t > 0
    fig, ax = plt.subplots(2, 3, figsize=(16, 8.5))
    vol = a["vol"]
    ax[0, 0].plot(tl / 3600.0, (vol[0, C3S] - vol[sel, C3S]) / 100.0, "k-", lw=2,
                  label="C$_3$S 溶解" if cn else "C3S dissolved")
    ax[0, 0].plot(tl / 3600.0, (vol[sel, CSH_A] + vol[sel, CSH_B]) / 100.0, "-", color=COLORS[CSH_B], lw=2, label="C-S-H")
    ax[0, 0].plot(tl / 3600.0, vol[sel, CH] / 100.0, "-", color=COLORS[CH], lw=2, label="Ca(OH)$_2$")
    ax[0, 0].plot([7.0], [PAPER["vol"]["CSH"] / 100.0], "v", color=COLORS[CSH_B], ms=9)
    ax[0, 0].plot([7.0], [PAPER["vol"]["CH"] / 100.0], "s", color=COLORS[CH], ms=9)
    ax[0, 0].plot([7.0], [96.0 / 100.0], "o", color="k", ms=9, label="论文（7 h）" if cn else "paper (7 h)")
    ax[0, 0].set_ylabel("体积 (100 μm³)" if cn else "volume (100 um^3)"); ax[0, 0].legend(fontsize=9); ax[0, 0].grid(alpha=0.3)
    c = a["c"]
    ca_tot = c[:, CA] + c[:, CAOH]                                     # total dissolved calcium, as in the paper
    ax[0, 1].plot(ca_tot[sel], (c[sel, H3] + c[sel, H2]) * 1000.0, "k-", lw=1.5)
    ax[0, 1].plot([PAPER["ca_end"]], [PAPER["si_end"]], "r o", ms=7, label="论文（40 min，读图）" if cn else "paper (40 min, digitised)")
    ax[0, 1].set_xscale("log"); ax[0, 1].set_yscale("log"); ax[0, 1].set_xlabel("Ca (mmol/L)"); ax[0, 1].set_ylabel("Si (μmol/L)")
    ax[0, 1].legend(fontsize=9); ax[0, 1].grid(alpha=0.3, which="both")
    beta = a["beta"]
    ax[0, 2].plot(tl / 3600.0, beta[sel, 4], "r-", lw=1.5, label="$\\beta_{Tot}$ (C-S-H)")
    ax[0, 2].plot(tl / 3600.0, beta[sel, 0], "b-", lw=1.5, label="$\\beta_{C_3S}$")
    ax[0, 2].plot(tl / 3600.0, beta[sel, 3], "g-", lw=1.5, label="$\\beta_{CH}$")
    ax[0, 2].axhline(1.0, color="k", lw=0.8, ls=":")
    ax[0, 2].set_xscale("log"); ax[0, 2].set_yscale("log"); ax[0, 2].legend(fontsize=9); ax[0, 2].grid(alpha=0.3, which="both")
    ax[0, 2].set_ylabel("饱和指数 β" if cn else "saturation index")
    st = a["sites"]
    ax[1, 0].plot(tl / 3600.0, st[sel, CSH_A], color=COLORS[CSH_A], lw=1.5, label="C$_2$S$_3$H$_{12}$")
    ax[1, 0].plot(tl / 3600.0, st[sel, CSH_B], color=COLORS[CSH_B], lw=1.5, label="C$_5$S$_3$H$_{12}$")
    ax[1, 0].plot(tl / 3600.0, st[sel, CH], color=COLORS[CH], lw=1.5, label="Ca(OH)$_2$")
    ax[1, 0].axhline(PAPER["n_ch"], color=COLORS[CH], ls="--", lw=1)
    ax[1, 0].set_xscale("log"); ax[1, 0].set_ylabel("含该相的格点数" if cn else "sites holding the phase"); ax[1, 0].legend(fontsize=9)
    ax[1, 0].grid(alpha=0.3, which="both")
    ax[1, 1].plot(tl / 3600.0, ca_tot[sel], label="Ca（总）" if cn else "Ca (total)")
    ax[1, 1].plot(tl / 3600.0, c[sel, OH], label="OH$^-$")
    ax[1, 1].plot(tl / 3600.0, (c[sel, H3] + c[sel, H2]) * 1000.0, label="Si (μM)")
    ax[1, 1].set_xscale("log"); ax[1, 1].set_ylabel("浓度 (mmol/L)" if cn else "mmol/L"); ax[1, 1].legend(fontsize=9)
    ax[1, 1].grid(alpha=0.3, which="both")
    ax[1, 2].plot(tl / 3600.0, a["ca_si"][sel], "g-")
    ax[1, 2].axhline(PAPER["ca_si"], color="r", ls="--", lw=1, label="论文 1.667" if cn else "paper 1.667")
    ax[1, 2].set_xscale("log"); ax[1, 2].set_ylim(0.5, 2.0); ax[1, 2].set_xlabel("时间 (h)" if cn else "time (h)")
    ax[1, 2].set_ylabel("C-S-H 的 Ca/Si" if cn else "Ca/Si of C-S-H"); ax[1, 2].legend(fontsize=9); ax[1, 2].grid(alpha=0.3, which="both")
    for a_ in (ax[0, 0], ax[0, 2], ax[1, 0], ax[1, 1]):
        a_.set_xlabel("时间 (h)" if cn else "time (h)")
    if cn:
        fig.suptitle("C$_3$S 颗粒团水化，Bullard 等 2018 参数集（固溶体 + 立方生长律 + CNT 成核），15 mmol/L CH 溶液", fontsize=12)
    fig.tight_layout()
    fig.savefig(f"{fig_dir}/c3s2018_{tag}_history.png", dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=7.0)
    ap.add_argument("--quick", action="store_true", help="1 h")
    ap.add_argument("--numpy", action="store_true")
    ap.add_argument("--no-fig", action="store_true")
    ap.add_argument("--fig-dir", default="docs/figures")
    ap.add_argument("--xi", type=float, default=XI)
    ap.add_argument("--p-max", type=float, default=P_MAX)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--every", type=int, default=20, help="sample every n steps")
    ap.add_argument("--cover", type=float, default=0.0,
                    help="sensitivity experiment: at the first natural C-S-H nucleus, seed a C5S3H12 nucleus in "
                         "this fraction of the sites where C-S-H can nucleate (the paper reports C-S-H all over "
                         "the C3S surface within its first minute)")
    args = ap.parse_args(argv)
    hours = 1.0 if args.quick else args.hours
    engine = "numpy" if args.numpy else "auto"
    print(f"engine: {engine}" + ("" if HAS_CPP or engine == "numpy" else "  (C++ kernel missing -> NumPy)"))
    sim, m = make(engine=engine, seed=args.seed, xi=args.xi, p_max=args.p_max)
    frac = cluster()
    v_cl = float(frac.sum())
    n_if = sim.core.n_interface(C3S) if sim.core is not None else int(sim._np.iface[C3S].sum())   # the engines' rule
    print(f"C3S cluster of {v_cl:.0f} um^3 ({(frac > 0).sum()} sites) on a {BED_LAYERS}-layer bed in a "
          f"{sim.nx}x{sim.ny}x{sim.nz} box: w/c = {wc(sim):.1f}, {n_if} C3S interface sites, xi = {args.xi:g}, "
          f"p_max = {args.p_max:g}, T = {T_REF:g} K"
          + (f"; C-S-H nuclei seeded next to the first natural one: cover {args.cover:g}" if args.cover > 0 else ""))
    snaps = [h * 3600.0 for h in (0, 1 / 3600, 10 / 3600, 60 / 3600, 0.5, 1, 2, 4, 7) if h <= hours]
    t0 = time.perf_counter()
    h = run_seeded(sim, hours * 3600.0, args.cover, args.seed, args.every, snaps)
    wall = time.perf_counter() - t0
    print(f"  {sim.nsteps} steps, {wall:.0f} s wall, {wall / max(sim.nsteps, 1) * 1e3:.2f} ms/step"
          + (f"; {sim.n_seeded} C-S-H nuclei seeded at {sim.t_seeded:.1f} s" if args.cover > 0 else ""))
    a = report(sim, h, m, "C3S cluster hydration, Bullard 2018 parameter set", hours)
    if not args.no_fig:
        tag = ("quick" if args.quick else f"{hours:g}h") + (f"_cover{args.cover:g}" if args.cover > 0 else "")
        figures(sim, h, a, m, tag, args.fig_dir)
        print(f"  figures written to {args.fig_dir}/c3s2018_{tag}_*.png")


if __name__ == "__main__":
    main()
