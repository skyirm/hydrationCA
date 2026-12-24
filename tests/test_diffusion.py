"""Implicit diffusion: transport="diffuse" (docs/ARCHITECTURE.md, sections 3-6).

The reference is the lattice diffusion equation, one backward-Euler step on the liquid sites
that are not reservoirs,
    (c_new - c) / tau = D / lambda^2 * sum_y h_xy (c_new,y - c_new,x),
no flux through full sites, reservoir sites held.  Every test carries its own expectation --
closed forms, Fourier modes, a dense solve of the documented system, the exact lattice solution,
the analytic series of the paper's example -- independent of the solver.  The C++ kernel is
checked against the same references and against NumPy (skipped when it is not built).
(The random walk itself: tests/test_walk.py.)
"""
import math

import numpy as np
import pytest

from hydratica.chemistry import Solute, Phase, dissolution_precipitation
from hydratica.simulation import Simulation, HAS_CPP

ENGINES = ["numpy"] + (["cpp"] if HAS_CPP else [])
LAM, D, XI = 1e-6, 1e-9, 0.5                # m, m^2/s, mol m^-3 per cell
INERT = Phase("inert", 1e-4)
VM_CH = 3.31e-5


def make(n, phases=(INERT,), species=(("A", D), ("B", 0.0)), seed=1, transport="diffuse", engine="numpy", **kw):
    return Simulation(LAM, *n, [Solute(nm, 1, D=di) for nm, di in species], list(phases), [], XI,
                      transport=transport, seed=seed, engine=engine, **kw)


def stepper(sim):
    """The engine's own step(absolute t_end), without the bookkeeping of Simulation.run -- for the
    loops of thousands of single steps in the statistical tests."""
    return sim._np.step if sim.core is None else sim.core.step


# ---------------------------------------------------------------- the solved equation
@pytest.mark.parametrize("engine", ENGINES)
def test_two_sites_closed_form(engine):
    """(1, 1, 2): the +x and -x neighbours of a site coincide, so two bonds of g = a = tau D / lam^2
    join the sites:  (1 + 2g) x0 - 2g x1 = N0,  x1 = 2g x0 / (1 + 2g)  =>  x0 = N0 (1 + 2g)/(1 + 4g)."""
    s = make((1, 1, 2), engine=engine)
    N = np.zeros((2, 2))
    N[0, 0] = 10.0
    s.Ns = N
    g = 0.1 * D / LAM ** 2                                     # tau = 0.1 s
    assert s.diffuse_field(0, 0.1) == pytest.approx([10.0 * (1 + 2 * g) / (1 + 4 * g), 10.0 * 2 * g / (1 + 4 * g)],
                                                    rel=1e-10, abs=1e-12)


def lattice_eigenvalues(n):
    """Eigenvalues of the periodic lattice Laplacian on the box n = (nx, ny, nz); a direction of
    size 1 contributes nothing (the two neighbours are the site itself)."""
    mu = np.zeros(n)
    for ax, m in enumerate(n):
        if m > 1:
            shape = [-1 if i == ax else 1 for i in range(3)]
            mu = mu + (2.0 * np.cos(2.0 * np.pi * np.arange(m) / m) - 2.0).reshape(shape)
    return mu.ravel()


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("n, tau", [((12, 1, 1), 0.2), ((5, 4, 3), 3.0)])
def test_periodic_lattice_every_fourier_mode(engine, n, tau):
    """No solids, unit bonds: backward Euler multiplies each Fourier mode by 1 / (1 - a mu)."""
    s = make(n, engine=engine)
    c0 = np.random.default_rng(4).random(s.ns) * 40.0
    N = np.zeros((2, s.ns))
    N[0] = c0
    s.Ns = N
    a = tau * D / LAM ** 2
    expect = np.fft.ifftn(np.fft.fftn(c0.reshape(n)) / (1.0 - a * lattice_eigenvalues(n).reshape(n))).ravel().real
    assert s.diffuse_field(0, tau) == pytest.approx(expect, rel=1e-9, abs=1e-8)
    assert s.diffuse_field(0, tau).sum() == pytest.approx(c0.sum(), rel=1e-10)          # mass is conserved
    assert s.diffuse_field(0, 0.0) == pytest.approx(c0, abs=1e-12) and s.diffuse_field(1, tau) == pytest.approx(N[1])


def documented_system(s, sp, tau, resmask):
    """The system of transport="diffuse" assembled site by site from its definition: site factor
    f = 1 - sum_p (Np/Nfull) (1 - sigma_p), bond conductance G = a times the harmonic mean of the
    factors of the two sites (0 to a full site), unknowns = liquid and not reservoir,
    (1 + sum_y G_xy) c_x - sum_y G_xy c_y = c_x + sum_{y reservoir} G_xy c_y."""
    nx, ny, nz = s.nx, s.ny, s.nz
    idx = np.arange(s.ns).reshape(nx, ny, nz)
    nbr = np.stack([np.roll(idx, sh, ax).ravel() for ax in range(3) for sh in (1, -1)])          # [6, ns]
    Np, Nfull = s.Np, s.Nfull
    sig = np.array([getattr(p, "transport_factor", 1.0) for p in s.phases])
    full = (Np / Nfull[:, None]).sum(axis=0) >= 1.0 - 1e-9
    fac = np.maximum(1.0 - (Np / Nfull[:, None] * (1.0 - sig)[:, None]).sum(axis=0), 0.0)
    a = tau * s.solutes[sp].D / LAM ** 2
    G = np.where(fac[None, :] + fac[nbr] > 0.0, 2.0 * fac[None, :] * fac[nbr] / np.maximum(fac[None, :] + fac[nbr], 1e-300), 0.0) * a
    G[:, full] = 0.0
    G = np.where(full[nbr], 0.0, G)
    G[nbr == np.arange(s.ns)[None, :]] = 0.0                    # a bond of a site to itself
    res = resmask & ~full
    u = ~full & ~res
    c = np.array(s.Ns[sp])                                       # includes the reservoir values
    A, b = np.eye(s.ns), np.zeros(s.ns)
    for x in np.nonzero(u)[0]:
        b[x] = c[x]
        for d in range(6):
            y = nbr[d, x]
            A[x, x] += G[d, x]
            if u[y]:
                A[x, y] -= G[d, x]
            elif res[y]:
                b[x] += G[d, x] * c[y]
    out = np.zeros(s.ns)
    out[u] = np.linalg.solve(A[np.ix_(u, u)], b[u])
    out[res] = c[res]
    return out


@pytest.mark.parametrize("engine", ENGINES)
def test_matches_dense_solve_of_the_documented_system(engine):
    """A 4 x 3 x 2 lattice with a phase of transport factor 0.01 (half-full sites and one full
    site), a reservoir of two sites at different concentrations, cells everywhere."""
    s = make((4, 3, 2), phases=(Phase("slow", 1e-4, transport_factor=0.01),), engine=engine)
    Np = np.zeros((1, s.ns))
    Np[0, :12] = 0.5 * s.Nfull[0]
    Np[0, 20] = s.Nfull[0]
    s.Np = Np
    N = np.random.default_rng(11).integers(0, 30, (2, s.ns)).astype(float)
    N[0, 20] = 0.0
    s.Ns = N
    res = np.zeros(s.ns, bool)
    res[[3, 7]] = True
    val = np.zeros((4, 3, 2))
    val.reshape(-1)[[3, 7]] = [240.0, 120.0]
    assert s.fix_concentration(0, res.reshape(4, 3, 2), val) == 2
    for tau in (0.5, 20.0):
        assert s.diffuse_field(0, tau) == pytest.approx(documented_system(s, 0, tau, res), rel=1e-8, abs=1e-7)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("fill", [0.5, 0.999])
def test_bond_is_the_harmonic_mean_of_the_site_factors(engine, fill):
    """Site 1 holds the fraction `fill` of a phase with sigma = 0.01: factor 1 - fill (1 - sigma).
    The bond to the empty site 0 carries the harmonic mean (phases in series); with the arithmetic
    mean the answer would differ by 1.6e-2 (fill = 0.5), far more than the tolerance."""
    s = make((1, 1, 2), phases=(Phase("slow", 1e-4, transport_factor=0.01),), engine=engine)
    s.Np = np.array([[0.0, fill * s.Nfull[0]]])
    N = np.zeros((2, 2))
    N[0, 0] = 10.0
    s.Ns = N
    f1 = 1.0 - fill * 0.99
    h = 2.0 * f1 / (1.0 + f1)
    g = 100.0 * h                                               # a = tau D / lam^2 = 100
    x = s.diffuse_field(0, 0.1)
    assert x == pytest.approx([10.0 * (1 + 2 * g) / (1 + 4 * g), 10.0 * 2 * g / (1 + 4 * g)], rel=1e-9, abs=1e-10)
    ga = 100.0 * 0.5 * (1.0 + f1)
    assert abs(x[0] - 10.0 * (1 + 2 * ga) / (1 + 4 * ga)) > 1e-3


# ---------------------------------------------------------------- the transport step
@pytest.mark.parametrize("engine", ENGINES)
def test_small_step_is_the_random_walk_sub_cycled(engine):
    """6 tau D / lam^2 <= 6: the explicit hops of the random walk, sub-cycled -- the exact
    stochastic dynamics, no implicit step and no resampling.  One cell on a ring, tau = 2e-4 s:
    two hops with probability 0.1 per direction, so <x^2> after the step is 2 x 2 x 0.1 = 0.4
    sites^2 = 2 D tau / lam^2."""
    s = make((30, 1, 1), species=(("A", D),), engine=engine, seed=3)
    disp = []
    for _ in range(3000):
        N = np.zeros((1, s.ns))
        N[0, 15] = 1.0
        s.Ns = N
        s.run(s.t + 2e-4)
        disp.append(int(np.nonzero(s.Ns[0])[0][0]) - 15)
    disp = np.array(disp)
    assert s.diff_hops == 2 and s.diff_its == 0
    assert np.abs(disp).max() <= 2 and abs(disp.var() - 0.4) < 0.05


@pytest.mark.parametrize("engine", ENGINES)
def test_implicit_step_keeps_the_total_and_has_the_field_as_its_mean(engine):
    """6 tau D / lam^2 = 30000: one implicit step and the mean field resampled.  Every trial keeps
    exactly the (integer) total of the field; averaged over trials the counts are the field."""
    s = make((8, 4, 4), species=(("A", D),), engine=engine, seed=9)
    idx = np.arange(s.ns).reshape(8, 4, 4)
    N = np.zeros((1, s.ns))
    N[0, idx[:2].ravel()] = 300.0
    s.Ns = N
    field = s.diffuse_field(0, 5.0)
    acc, n = np.zeros(s.ns), 300
    for _ in range(n):
        s.Ns = N
        s.run(s.t + 5.0)
        assert abs(s.Ns.sum() - field.sum()) <= 1.0
        acc += s.Ns[0]
    assert s.diff_hops == 0 and s.diff_its > 0
    assert np.abs(acc / n - field).max() < 5.0 * math.sqrt(field.max() / n)


@pytest.mark.parametrize("engine", ENGINES)
def test_full_sites_block_diffusion_components_mix_separately(engine):
    """Two full slabs cut the box into three regions and all cells sit in the middle one: one long
    step mixes that region and leaves the others empty -- no flux through a full site."""
    s = make((6, 6, 6), phases=(Phase("solid", 1e-4),), species=(("A", D),), engine=engine, seed=2)
    wall = np.zeros((6, 6, 6), bool)
    wall[1] = wall[4] = True
    s.set_solids(0, wall)
    N = np.zeros((1, s.ns))
    N[0].reshape(6, 6, 6)[2:4] = 100.0
    s.Ns = N
    s.run(100.0)
    v = s.Ns[0].reshape(6, 6, 6)
    assert v[[0, 5]].sum() == 0.0 and v.sum() == 7200.0
    assert np.abs(v[2:4].mean(axis=(1, 2)) - 100.0).max() < 8.0             # sd of a plane mean 1.7


@pytest.mark.parametrize("engine", ENGINES)
def test_cells_in_a_site_that_became_full_leave_it(engine):
    """Solid fills a site while 30 cells sit in it: they are passed to its liquid neighbours before
    diffusing, as a hop would have taken them; none is lost, none stays in the solid."""
    s = make((4, 4, 4), phases=(Phase("solid", 1e-4),), species=(("A", D),), engine=engine, seed=4)
    Np = np.zeros((1, s.ns))
    Np[0, 31] = s.Nfull[0]
    s.Np = Np
    N = np.zeros((1, s.ns))
    N[0, 31] = 30.0
    s.Ns = N
    s.run(1e-5)                                     # one hop of 0.01 per bond: they stay where put
    nb = [15, 47, 19, 27, 28, 30]                   # the six neighbours of site 31 = (1, 3, 3)
    assert s.Ns[0, 31] == 0.0 and s.Ns.sum() == 30.0
    assert s.Ns[0][nb].sum() >= 24.0


@pytest.mark.parametrize("engine", ENGINES)
def test_reservoirs_give_the_linear_steady_profile(engine):
    """The ends of an 8-site chain held at 100 and 20 mol m^-3: the steady state of the diffusion
    equation between them is the linear profile; the reservoir sites stay at their values."""
    s = make((8, 4, 4), species=(("A", D),), engine=engine, seed=6, tau_max=2.0)
    val = np.zeros((8, 4, 4))
    val[0], val[-1] = 100.0, 20.0
    ends = np.zeros((8, 4, 4), bool)
    ends[0] = ends[-1] = True
    assert s.fix_concentration(0, ends, val) == 32
    s.run(60.0)
    v = s.Ns[0].reshape(8, 4, 4)
    assert np.all(v[0] == 200.0) and np.all(v[-1] == 40.0)
    assert np.abs(v.mean(axis=(1, 2)) - (200.0 - 160.0 * np.arange(8) / 7.0)).max() < 18.0       # sd of a plane mean 3.5
    s.release_concentration(0)                      # no reservoir any more: the total is conserved again
    tot = s.Ns.sum()
    s.run(s.t + 2.0)
    assert s.Ns.sum() == pytest.approx(tot, abs=1.0)


def ring_solution(c0, a):
    """Exact solution of the lattice diffusion equation on a periodic ring after a = D t / lam^2."""
    n = c0.size
    return np.fft.ifft(np.fft.fft(c0) * np.exp(a * (2.0 * np.cos(2.0 * np.pi * np.arange(n) / n) - 2.0))).real


def set_field(s, sp, tau, nsteps):
    """The deterministic transport step, nsteps times: the backward-Euler field chained."""
    for _ in range(nsteps):
        N = s.Ns
        N[sp] = s.diffuse_field(sp, tau)
        s.Ns = N


@pytest.mark.parametrize("engine", ENGINES)
def test_implicit_step_and_exact_lattice_solution_agree(engine):
    """A band of 200 cells per site on sites 0-7 of a 64-site ring spreads for 25 ms
    (D t / lam^2 = 25, rms displacement 5 sites).  Twenty backward-Euler steps of 1.25 ms -- 7.5
    times the random-walk limit lam^2 / (6 D) -- give the exact lattice solution (of the master
    equation) to first order in tau; the random walk itself (150 steps of the limit, NumPy
    reference) is exact up to its own noise."""
    c0 = np.zeros(64)
    c0[:8] = 200.0
    exact = ring_solution(c0, 25.0)
    N = np.zeros((1, 64))
    N[0] = c0
    s = make((64, 1, 1), species=(("A", D),), engine=engine, seed=7, tau_max=1.25e-3)
    s.Ns = N
    set_field(s, 0, 1.25e-3, 20)
    assert s.diff_its > 0
    assert np.abs(s.Ns[0] - exact).max() < 1.5                         # 6 % of the band height
    acc = np.zeros(64)
    for seed in range(24):
        w = make((64, 1, 1), species=(("A", D),), transport="walk", engine=engine, seed=seed)
        stepw, tau_t = stepper(w), LAM ** 2 / (6 * D)
        w.Ns = N
        for j in range(150):
            stepw(w.t + tau_t * (1 - 1e-12))
        acc += w.Ns[0]
    assert np.abs(acc / 24 - exact).max() < 12.0                       # sd of a single run 11 cells per site


@pytest.mark.parametrize("engine", ENGINES)
def test_resampling_noise_at_scales_above_the_step_is_known(engine):
    """Known limitation, measured (ARCHITECTURE.md, section 6).  The resampling draws fresh
    Poisson counts at EVERY site in every implicit step, i.e. injects white noise at all scales;
    the random walk only renews the fluctuations within the diffusion length of a step.  A mode
    slower than the step (a |mu| << 1) barely damps that noise, and its variance accumulates to
    1 /(1 - d^2) times the single-step level, d = 1 /(1 + a |mu|) the damping per step: 42 for
    the lowest mode of this ring, 16 within its 20 steps.  H is the projection of the counts on
    that mode (cos 2 pi x / 64): its variance under the implicit step is `pred` -- each step's
    multinomial injection damped by the later steps -- and several times the walk's own
    fluctuation at that scale.  In three dimensions the excess per site is (mean count / N)
    sum_k A_k, about 1 % of the single-step variance in the paper's example, so this matters
    for small systems only."""
    c0 = np.zeros(64)
    c0[:8] = 200.0
    cos = np.cos(2.0 * np.pi * np.arange(64) / 64.0)
    N = np.zeros((1, 64))
    N[0] = c0
    s = make((64, 1, 1), species=(("A", D),), engine=engine, seed=8, tau_max=1.25e-3)
    step = stepper(s)
    H = []
    for _ in range(200):
        s.Ns = N
        for j in range(20):
            step(s.t + 1.25e-3)
        H.append(s.Ns[0] @ cos)
    Hw = []
    for seed in range(200, 280):
        w = make((64, 1, 1), species=(("A", D),), transport="walk", engine=engine, seed=seed)
        stepw, tau_t = stepper(w), LAM ** 2 / (6 * D)
        w.Ns = N
        for j in range(150):
            stepw(w.t + tau_t * (1 - 1e-12))
        Hw.append(w.Ns[0] @ cos)
    var_i, var_w = np.var(H), np.var(Hw)
    a = 1.25                                                     # D tau / lam^2 of a step
    mu = 2.0 * np.cos(2.0 * np.pi * np.arange(64) / 64.0) - 2.0
    d = 1.0 / (1.0 + a * abs(mu[1]))                             # damping of the lowest mode per step

    def single(f):                                               # multinomial variance of the projection, field f
        p = f / 1600.0
        return 1600.0 * ((p * cos ** 2).sum() - (p * cos).sum() ** 2)

    pred, f = 0.0, c0.copy()
    for j in range(20):
        pred += single(f) * d ** (2 * (19 - j))
        f = np.fft.ifft(np.fft.fft(f) / (1.0 - a * mu)).real
    assert 0.5 < var_i / pred < 2.0                               # ~ 1400 cells^2 (measured), ~ 1500 predicted
    assert var_i > 3.0 * var_w


# ---------------------------------------------------------------- the C++ kernel against NumPy
@pytest.mark.skipif(not HAS_CPP, reason="C++ kernel not built (python -m hydratica.cpp.build)")
@pytest.mark.parametrize("case", ["plain", "wall", "reservoir", "factor", "size1", "chain"])
def test_cpp_kernel_solves_the_same_system(case):
    def build(engine):
        phases = (Phase("slow", 1e-4, transport_factor=0.01),) if case == "factor" else (INERT,)
        n = {"size1": (1, 1, 2), "chain": (7, 1, 1)}.get(case, (5, 4, 3))
        s = make(n, phases=phases, engine=engine, seed=1)
        N = np.zeros((2, s.ns))
        N[0] = np.random.default_rng(7).integers(0, 50, s.ns).astype(float)
        N[1, 3 % s.ns] = 7.0
        if case == "wall":
            m = np.zeros(n, bool)
            m[2] = True
            s.set_solids(0, m)
            N[:, s.is_full()] = 0.0
        if case == "factor":
            Np = np.zeros((1, s.ns))
            Np[0, : 2 * n[1] * n[2]] = 0.5 * s.Nfull[0]
            Np[0, 4 % s.ns] = s.Nfull[0]
            s.Np = Np
            N[:, 4 % s.ns] = 0.0
        s.Ns = N
        if case == "reservoir":
            m = np.zeros(n, bool)
            m[0] = True
            s.fix_concentration(0, m, 120.0)
        return s

    a, b = build("numpy"), build("cpp")
    for tau in (0.0, 3.0, 50.0):
        for sp in range(2):
            fa, fb = a.diffuse_field(sp, tau), b.diffuse_field(sp, tau)
            assert np.abs(fa - fb).max() <= 1e-9 * max(1.0, np.abs(fa).max())


# ---------------------------------------------------------------- validation, reactions, the paper's example
@pytest.mark.parametrize("engine", ENGINES)
def test_diffuse_needs_integer_cells(engine):
    with pytest.raises(ValueError):
        make((4, 4, 4), mix_style="mean", engine=engine)


@pytest.mark.parametrize("engine", ENGINES)
def test_ch_pair_reaches_the_same_equilibrium_with_diffusion(engine):
    """CH(s) <-> Ca2+ + 2 OH- around a slab, Fickian diffusion between the sites (tracer
    diffusivities Ca2+ 0.79e-9, OH- 5.3e-9 m^2 s^-1: literature values): the equilibrium follows
    from detailed balance and is the one complete mixing gives, 11.81 mmol/L."""
    solutes = [Solute("Ca2+", 2, D=0.79e-9), Solute("OH-", -1, D=5.3e-9)]
    diss, prec = dissolution_precipitation(0, {0: 1, 1: 2}, 0.66e-6, 57.48e3, 6590.0, -17.88e3)
    s = Simulation(3e-6, 10, 10, 10, solutes, [Phase("CH", VM_CH)], [diss, prec], 0.025, p_max=30.0,
                   transport="diffuse", engine=engine, seed=3)
    slab = np.zeros((10, 10, 10), bool)
    slab[2:7] = True
    s.set_solids(0, slab)
    h = s.run(900.0, sample_every=25)
    t, c = h["t"], h["totals"][:, 0] * 0.025 / s.n_liq
    assert c[t >= 450].mean() == pytest.approx((6590 / 4) ** (1 / 3), abs=0.3)
    assert s.overdraft == 0


def series(x_um, t, D_um2s, L_um=98.0, c0=150.0, c1=50.0, nterm=80):
    """1D diffusion between reservoirs c0 at x = 0 and c1 at x = L (mmol/L), pure water at t = 0."""
    c = c0 + (c1 - c0) * x_um / L_um
    for n in range(1, nterm + 1):
        c = c - 2.0 * (c0 - c1 * (-1.0) ** n) / (n * np.pi) * np.sin(n * np.pi * x_um / L_um) \
            * math.exp(-D_um2s * (n * np.pi / L_um) ** 2 * t)
    return c


def nacl_cell(engine, tau, seed=5):
    """Bullard 2007 section 3.1: a 100 x 10 x 10 um cell with lam = 2 um (50 x 5 x 5 sites), xi = 2e-5 mol/L
    per cell, pure water at t = 0, 150 and 50 mmol/L at the ends; D(Na+) = 1334, D(Cl-) = 2033 um^2/s.
    The end sites are the reservoirs, so the lattice spans 0-98 um."""
    sim = Simulation(2e-6, 50, 5, 5, [Solute("Na+", 1, D=1334e-12), Solute("Cl-", -1, D=2033e-12)], [INERT], [], 0.02,
                     transport="diffuse", engine=engine, seed=seed, tau_max=tau)
    val = np.zeros((50, 5, 5))
    val[0], val[-1] = 150.0, 50.0
    ends = np.zeros((50, 5, 5), bool)
    ends[0] = ends[-1] = True
    for sp in range(2):
        assert sim.fix_concentration(sp, ends, val) == 50
    return sim


@pytest.mark.parametrize("engine", ENGINES)
def test_example31_ideal_nacl_profiles(engine):
    """The hypothetical ideal profiles of Fig. 1 (dashed) are the series solution between the two
    reservoirs.  Steps of 5 ms = 15 x lam^2 / (6 D_Cl-): the solver's own deviation is 0.5 mmol/L
    (first order in tau), the rest of the 1 mmol/L seen here is multinomial noise."""
    s = nacl_cell(engine, 5e-3)
    x = np.arange(50) * 2.0
    for t in (0.2, 1.0):
        s.run(t)
        for sp, D_um in enumerate((1334.0, 2033.0)):
            prof = s.Ns[sp].reshape(50, 5, 5).mean(axis=(1, 2)) * 0.02
            assert np.abs(prof[1:-1] - series(x[1:-1], t, D_um)).max() < 2.0
            assert np.all(prof[0] == 150.0) and np.all(prof[-1] == 50.0)
    assert s.nsteps == 200
