"""E3b: the C3S parameter set of Bullard, Scherer & Thomas 2015 (CCR 74:26) on the lattice.

The engine pieces it needs, NumPy against C++ (numpy_engine.py / core.hpp):
  * the affinity rate law of the dissolution, Reaction(affinity=Affinity(s, r));
  * the opacity model, Reaction(blocking={phase: (eta, phi_max)});
  * classical nucleation theory, Nucleation(i0=..., q=...);
  * aqueous reactions kept at equilibrium, Reaction(instant=True);
  * permeable phases, Phase(permeable=True);
  * in uniform mode an affinity dissolution is the SOURCE of the precipitation channels that
    consume its products (an explicit dissolution step followed by an exact precipitation step
    would let a trace reactant swing between exhausted and far above its steady state).
"""
import math

import numpy as np
import pytest

from hydratica.chemistry import (Solute, Phase, Reaction, DISS, Activity, reverse, from_molL_scale,
                                 dissolution_precipitation, affinity_dissolution, cnt_nucleation,
                                 aqueous_equilibrium)
from hydratica.numpy_engine import NumPyEngine
from hydratica.simulation import Simulation, HAS_CPP

LAM, XI, VM = 3e-6, 0.025, 3.31e-5
ENGINES = ["numpy"] + (["cpp"] if HAS_CPP else [])
T = 298.15
K_AQ = {}                                            # results of the aqueous-equilibrium test, per engine


def slab(sim, phase, lo=2, hi=6):
    mask = np.zeros((sim.nx, sim.ny, sim.nz), dtype=bool)
    mask[lo:hi] = True
    sim.set_solids(phase, mask.ravel())
    return mask


# ------------------------------------------------------------------ affinity law

def affinity_slab(engine, s, r, p_max=0.1):
    """Solid A -> X by the affinity law in an 8^3 box: A fills 4 layers (256 sites); only the 128 sites of
    the outer layers are at the interface (rate k/(xi lam) = 26.7 events / s / site each, g = 1) and
    count as liquid as soon as they have lost a cell, so n_liq = 384 and dc/dt = kappa g(c),
    kappa = k 128 / (lam 384) = 2 k / (lam 8)."""
    rx = [affinity_dissolution(0, {0: 1}, 2e-6, math.log(0.4), s, r, name="A")]
    sim = Simulation(LAM, 8, 8, 8, [Solute("X", 0)], [Phase("A", VM)], rx, XI, mix_style="mean",
                     p_max=p_max, seed=1, engine=engine)
    slab(sim, 0)
    return sim


KAPPA, K_AFF = 2e-6 * 128 / (LAM * 384), 400.0


def affinity_reference(s, r, times):
    """Mean-field limit of the lattice, dc/dt = kappa (1 - exp(-((lnK - lnc)/s)^r)), integrated as
    t(c) = integral dc / (kappa g) on a fine grid (g varies over orders of magnitude as c -> 0, which
    defeats a stiff ODE solver started at c ~ 0)."""
    from scipy.integrate import cumulative_trapezoid
    grid = K_AFF * np.logspace(-12, 0, 200001)[:-1]           # c < K
    g = -np.expm1(-((math.log(K_AFF) - np.log(grid)) / s) ** r)   # 1 - exp(-u^r) without cancellation
    t_of_c = cumulative_trapezoid(1.0 / (KAPPA * g), grid, initial=0.0)
    return [float(np.interp(t, t_of_c, grid)) for t in times]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("s, r", [(1.0, 1.0), (21.05, 3.73)])      # elementary limit | the paper's shape
def test_affinity_law_follows_the_ode_and_stops_at_apparent_saturation(engine, s, r):
    sim = affinity_slab(engine, s, r)
    ref = affinity_reference(s, r, (2.0, 5.0))
    got = []
    for t_end in (2.0, 5.0):
        sim.run(t_end, sample_every=1000)
        got.append(sim.concentration(0))
    assert got == pytest.approx(ref, rel=0.03)
    if (s, r) == (1.0, 1.0):                          # elementary law: c = K (1 - e^(-kappa t / K))
        assert got == pytest.approx([K_AFF * (1.0 - math.exp(-KAPPA * t / K_AFF)) for t in (2.0, 5.0)], rel=0.03)
    sim.run(4000.0, sample_every=1000)               # creeps up to K and never passes it (beyond one step)
    c = sim.concentration(0)
    assert got[-1] < c <= K_AFF * 1.001
    if (s, r) == (1.0, 1.0):                          # elementary law: c = K (1 - e^(-kappa t / K))
        assert c == pytest.approx(K_AFF * (1.0 - math.exp(-KAPPA * sim.t / K_AFF)), rel=0.01)


@pytest.mark.parametrize("engine", ENGINES)
def test_affinity_law_without_driving_force_dissolves_nothing(engine):
    """Q >= K: rate 0 (and the solid never precipitates)."""
    rx = [affinity_dissolution(0, {0: 1}, 2e-6, math.log(0.4), 1.0, 1.0)]
    sim = Simulation(LAM, 6, 6, 6, [Solute("X", 0)], [Phase("A", VM)], rx, XI, mix_style="mean", seed=1, engine=engine)
    slab(sim, 0)
    sim.set_concentration(0, 500.0)                  # above K = 400 mol m^-3
    n0 = sim.Np.sum()
    sim.run(2000.0, sample_every=1000)
    assert sim.Np.sum() == n0 and sim.concentration(0) == pytest.approx(500.0)


def _per_site_affinity(engine):
    """The same slab in the per-site (multinomial) mode: the affinity factor from the activities at the
    dissolving site itself."""
    rx = [affinity_dissolution(0, {0: 1}, 2e-6, math.log(0.4), 1.0, 1.0)]
    sim = Simulation(LAM, 8, 8, 8, [Solute("X", 0)], [Phase("A", VM)], rx, XI, mix_style="multinomial",
                     p_max=0.1, seed=1, engine=engine)
    slab(sim, 0)
    return sim


def test_affinity_law_in_per_site_mode_numpy_matches_cpp():
    if not HAS_CPP:
        pytest.skip("C++ kernel not built")
    a, b = _per_site_affinity("numpy"), _per_site_affinity("cpp")
    ha, hb = a.run(1.0, sample_every=100), b.run(1.0, sample_every=100)
    n0 = ha["solid"][0, 0]
    da, db = n0 - ha["solid"][-1, 0], n0 - hb["solid"][-1, 0]
    assert da > 0.5 * 26.7 * 128 * 1.0                       # g ~ 1 at the sites: about the free rate
    assert db == pytest.approx(da, rel=0.05)


# ------------------------------------------------------------------ opacity model

@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("phi_b, eta, phi_max", [(0.3, 0.5, 1.0), (0.3, 0.9, 0.2), (0.6, 0.9, 0.2)])
def test_opacity_model_slows_the_dissolution_by_a_eff(engine, phi_b, eta, phi_max):
    """A covered by B over a fraction phi_b of the site: rate *= 1 - eta min(1, (phi_b/phi_max)^(2/3))."""
    solutes = [Solute("X", 0)]
    phases = [Phase("A", VM), Phase("B", VM)]
    rx = [Reaction(DISS, {}, {0: 1}, phase=0, k298=1e-6, blocking={1: (eta, phi_max)})]
    sim = Simulation(LAM, 8, 8, 8, solutes, phases, rx, XI, mix_style="mean", p_max=10.0, seed=1, engine=engine)
    mask = slab(sim, 0).ravel()
    Np = sim.Np
    Np[0] = 0.0
    Np[0, mask] = (0.95 - phi_b) * sim.Nfull[0]
    Np[1, mask] = phi_b * sim.Nfull[1]
    sim.Np = Np
    n0 = Np[0].sum()
    t_end = 400.0
    sim.run(t_end, sample_every=1000)
    a_eff = max(1.0 - eta * min(1.0, phi_b / phi_max) ** (2.0 / 3.0), 0.0)
    assert n0 - sim.Np[0].sum() == pytest.approx(1e-6 / (XI * LAM) * a_eff * mask.sum() * t_end, rel=0.02)


def test_blocking_factor_clamps_at_zero():
    solutes = [Solute("X", 0)]
    phases = [Phase("A", VM), Phase("B", VM), Phase("C", VM)]
    rx = [Reaction(DISS, {}, {0: 1}, phase=0, k298=1e-6, blocking={1: (0.9, 0.2), 2: (0.5, 1.0)})]
    eng = NumPyEngine(LAM, 4, 4, 4, solutes, phases, rx, XI, mix_style="mean")
    idx = np.array([0, 1, 2])
    eng.Np[1, 0] = 0.1 * eng.Nfull[1]
    eng.Np[2, 1] = 0.5 * eng.Nfull[2]
    eng.Np[1, 2] = eng.Nfull[1]
    eng.Np[2, 2] = eng.Nfull[2]
    f = eng._blocking_factor(rx[0], idx)
    assert f[0] == pytest.approx(1.0 - 0.9 * 0.5 ** (2.0 / 3.0))
    assert f[1] == pytest.approx(1.0 - 0.5 * 0.5 ** (2.0 / 3.0))
    assert f[2] == 0.0                                 # 1 - 0.9 - 0.5 < 0: completely blocked


# ------------------------------------------------------------------ classical nucleation theory

def cnt_system(engine, mode, beta, p_nuc=0.5):
    solutes = [Solute("M2+", 2), Solute("OH-", -1)]
    phases = [Phase("MO", 16.9e-6), Phase("M(OH)2", VM)]
    nuc = cnt_nucleation(1e20, 1e9, mode, (0,) if mode == "hetero" else (), p_nuc=p_nuc)
    rx = dissolution_precipitation(1, {0: 1, 1: 2}, 0.66e-6, 0.0, 6590.0, 0.0, "MOH", nucleation=nuc)
    sim = Simulation(LAM, 6, 6, 6, solutes, phases, rx, XI, mix_style="mean", seed=1, engine=engine)
    if mode == "hetero":
        slab(sim, 0, 2, 4)
    set_beta(sim, beta)
    return sim


def set_beta(sim, beta):
    sim.set_concentration(0, 40.0)
    sim.set_concentration(1, math.sqrt(beta * 6590.0 / 40.0) if beta > 0.0 else 0.0)


def cnt_rate(mode, beta):
    if beta <= 1.0:
        return 0.0
    return 1e20 * LAM ** (2.0 if mode == "hetero" else 3.0) * math.exp(-1e9 / (T ** 3 * math.log(beta) ** 2))


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("mode", ["homo", "hetero"])
def test_cnt_propensity_is_i0_lam_n_exp_minus_q_over_t3_ln2_beta(engine, mode):
    sim = cnt_system(engine, mode, 7.0)
    if engine == "cpp":
        rho = sim.core.nuc_rate_mean(1)
    else:
        eng = sim._np
        eng._flags()
        eng._speciate()
        rhos, masks = eng._all_rho()
        rho = float(rhos[2][masks[2]].max())          # channel 2 = nucleation of the precipitation reaction
    assert rho == pytest.approx(cnt_rate(mode, 7.0), rel=1e-10) and rho > 0.0
    for beta in (0.0, -1.0, 0.5):                    # no M2+, no OH-, undersaturated: no nucleation at all
        if beta == -1.0:
            sim.set_concentration(0, 40.0)
            sim.set_concentration(1, 0.0)
        else:
            set_beta(sim, beta)
        if engine == "cpp":
            assert sim.core.nuc_rate_mean(1) == 0.0
        else:
            eng._flags()
            eng._speciate()
            assert float(eng._all_rho()[0][2].max()) == 0.0


@pytest.mark.parametrize("engine", ENGINES)
def test_cnt_nucleation_is_a_cliff_at_the_supersaturation_of_the_barrier(engine):
    """i0 lam^3 = 2700 /s and q/T^3 = 37.7: rho = 6e-6 /s at beta = 4, 100 /s at beta = 30."""
    sim = cnt_system(engine, "homo", 4.0, p_nuc=1.0)
    sim.run(1.0, sample_every=1000)
    assert sim.nucleation_events == 0
    set_beta(sim, 30.0)
    n_eligible = sim.n_liq
    tau = sim._np.step(2.0) if engine == "numpy" else sim.core.step(2.0)
    assert tau == pytest.approx(1.0) and sim.nucleation_events == n_eligible   # every pure-liquid site, one step


# ------------------------------------------------------------------ instantaneous aqueous equilibria

def aqueous(engine):
    solutes = [Solute("Ca2+", 2, kielland_a=6.0), Solute("OH-", -1, kielland_a=3.5),
               Solute("CaOH+", 1, kielland_a=3.5), Solute("H3SiO4-", -1, kielland_a=4.0),
               Solute("H2SiO4^2-", -2, kielland_a=4.0)]
    rx = [aqueous_equilibrium({2: 1}, {0: 1, 1: 1}, math.log(10 ** -1.22), name="CaOH+"),
          aqueous_equilibrium({3: 1, 1: 1}, {4: 1}, math.log(6.753), name="silicate")]
    sim = Simulation(LAM, 5, 5, 5, solutes, [Phase("none", VM)], rx, XI, mix_style="mean", activity="edh",
                     seed=1, engine=engine)
    for s, c in ((0, 20.0), (1, 40.0), (3, 5.0)):    # Ca2+ 20, OH- 40, H3SiO4- 5 mmol/L, no complexes
        sim.set_concentration(s, c)
    return solutes, sim


@pytest.mark.parametrize("engine", ENGINES)
def test_instant_aqueous_reactions_sit_on_their_mass_action_laws(engine):
    solutes, sim = aqueous(engine)
    sim.run(1.0, sample_every=1)
    c = sim.concentration()                          # mol m^-3
    g = Activity("edh").gamma(list(c), [s.charge ** 2 for s in solutes], [s.kielland_a for s in solutes], T)
    a = np.array(g) * c
    assert a[0] * a[1] / a[2] == pytest.approx(from_molL_scale(10 ** -1.22, 1), rel=1e-8)
    assert a[4] / (a[3] * a[1]) == pytest.approx(from_molL_scale(6.753, -1), rel=1e-8)
    assert c[0] + c[2] == pytest.approx(20.0, abs=1e-9)                       # component totals are kept
    assert c[1] + c[2] + c[4] == pytest.approx(40.0, abs=1e-9)
    assert c[3] + c[4] == pytest.approx(5.0, abs=1e-9)
    assert 0.2 < c[2] / 20.0 < 0.6 and 0.1 < c[4] / 5.0 < 0.4                 # a sizeable, partial complexation
    K_AQ[engine] = c
    if "numpy" in K_AQ and "cpp" in K_AQ:
        assert K_AQ["cpp"] == pytest.approx(K_AQ["numpy"], rel=1e-9, abs=1e-12)


def test_instant_reactions_are_checked_at_setup():
    solutes = [Solute("A", 0), Solute("B", 0), Solute("C", 0)]
    bad = aqueous_equilibrium({0: 1, 1: 2}, {2: 1}, 0.0)                       # not A + B <-> C
    with pytest.raises(ValueError):
        NumPyEngine(LAM, 4, 4, 4, solutes, [Phase("X", VM)], [bad], XI, mix_style="mean")
    good = aqueous_equilibrium({0: 1, 1: 1}, {2: 1}, 0.0)
    with pytest.raises(ValueError):                                            # uniform mode only
        NumPyEngine(LAM, 4, 4, 4, solutes, [Phase("X", VM)], [good], XI, mix_style="multinomial")


# ------------------------------------------------------------------ permeable phases

def test_permeable_phase_keeps_the_interface_of_the_solid_it_covers():
    solutes = [Solute("S", 0)]
    for permeable, expected in ((True, 36), (False, 0)):
        phases = [Phase("A", VM), Phase("B", VM, permeable=permeable)]
        rx = [Reaction(DISS, {}, {0: 1}, phase=0, k298=1e-6), Reaction(DISS, {}, {0: 1}, phase=1, k298=1e-6)]
        eng = NumPyEngine(LAM, 6, 6, 6, solutes, phases, rx, XI, mix_style="mean")
        lay = [np.arange(36 * i, 36 * (i + 1)) for i in range(6)]
        eng.Np[0, lay[1]] = eng.Nfull[0]                   # A between two full layers of B (periodic)
        eng.Np[1, lay[0]] = eng.Nfull[1]
        eng.Np[1, lay[2]] = eng.Nfull[1]
        eng._flags()
        assert int(eng.iface[0].sum()) == expected          # permeable: A can still dissolve; dense: passivated
        assert int(eng.iface[1].sum()) == 72                # B itself faces the empty layers 3 and 5


@pytest.mark.parametrize("engine", ENGINES)
def test_solid_dissolves_through_a_permeable_layer(engine):
    solutes = [Solute("S", 0)]
    phases = [Phase("A", VM), Phase("B", VM, permeable=True)]
    rx = [Reaction(DISS, {}, {0: 1}, phase=0, k298=1e-6)]
    sim = Simulation(LAM, 6, 6, 6, solutes, phases, rx, XI, mix_style="mean", seed=1, engine=engine)
    mask = np.zeros((6, 6, 6), dtype=bool)
    mask[1] = True
    sim.set_solids(0, mask.ravel())
    mask[:] = False
    mask[0] = True
    mask[2] = True
    sim.set_solids(1, mask.ravel())
    n0 = sim.Np[0].sum()
    sim.run(100.0, sample_every=1000)
    assert sim.Np[0].sum() < n0 - 0.5 * 1e-6 / (XI * LAM) * 36 * 100.0        # more than half of the free rate


# ------------------------------------------------------------------ integrated dissolution

def trace_affinity(engine):
    """A dissolves by an affinity law (far from equilibrium: g ~ 1) and releases S; a seeded layer of B
    consumes S through a fast precipitation: S is a trace species in quasi-steady state."""
    solutes = [Solute("S", 0)]
    a, b = Phase("A", VM), Phase("B", VM)
    diss_a = affinity_dissolution(0, {0: 1}, 5e-7, math.log(50.0), 1.0, 1.0, name="A")   # K = 5e4 mol m^-3
    diss_b = Reaction(DISS, {}, {0: 1}, phase=1, k298=1e-6, name="B")
    prec_b = reverse(diss_b, from_molL_scale(1e-4, 1), name="B_prec")
    sim = Simulation(LAM, 8, 8, 8, solutes, [a, b], [diss_a, diss_b, prec_b], XI, mix_style="mean",
                     p_max=10.0, seed=1, engine=engine)
    mask = np.zeros((8, 8, 8), dtype=bool)
    mask[1:3] = True
    sim.set_solids(0, mask.ravel())
    seed_b = np.zeros((8, 8, 8), dtype=bool)
    seed_b[5] = True
    sim.set_solids(1, seed_b.ravel())
    return sim


@pytest.mark.parametrize("engine", ENGINES)
def test_affinity_dissolution_feeds_the_precipitation_of_its_product(engine):
    sim = trace_affinity(engine)
    h = sim.run(400.0, sample_every=1)
    released = h["solid"][0, 0] - h["solid"][:, 0]
    c_s = h["totals"][:, 0] * XI / h["n_liq"]
    in_b = h["solid"][:, 1] - h["solid"][0, 1]
    assert c_s.max() < 0.05 * (released[-1] * XI / 400)            # a trace of what was released
    assert np.allclose(released, h["totals"][:, 0] + in_b, atol=50.0)   # mass balance closes
    assert sim.overdraft == 0 and sim.lost_solid < 1e-4 * in_b[-1]


def test_trace_affinity_numpy_matches_cpp():
    if not HAS_CPP:
        pytest.skip("C++ kernel not built")
    a, b = trace_affinity("numpy"), trace_affinity("cpp")
    ha, hb = a.run(400.0, sample_every=1), b.run(400.0, sample_every=1)
    assert hb["solid"][-1, 1] == pytest.approx(ha["solid"][-1, 1], rel=0.03)
    assert hb["solid"][-1, 0] == pytest.approx(ha["solid"][-1, 0], rel=0.01)


# ------------------------------------------------------------------ the 2015 case itself

def test_2015_case_numpy_matches_cpp():
    """The published parameter set end to end: the two engines agree on the first 40 s (the burst of
    dissolution and the nucleation of C-S-H) and the element balances close."""
    from hydratica import c3s_case_2015 as C
    a = C.make(engine="numpy")
    ha = a.run(40.0, sample_every=20)
    n0 = ha["solid"][0, C.C3S]
    dissolved = n0 - ha["solid"][-1, C.C3S]
    tot, sol = ha["totals"][-1], ha["solid"][-1]
    # Si: dissolved = H3SiO4 + H2SiO4 + C-S-H ; Ca: 3 dissolved = Ca + CaOH + C-S-H(I) + 2 C-S-H(II) + CH
    si_err = tot[C.H3] + tot[C.H2] + sol[C.CSHI] + sol[C.CSHII] - dissolved
    ca_err = tot[C.CA] + tot[C.CAOH] + sol[C.CSHI] + 2 * sol[C.CSHII] + sol[C.CH] - 3 * dissolved
    assert abs(si_err) < 0.01 * dissolved and abs(ca_err) < 0.01 * 3 * dissolved
    assert 0.0 < dissolved < 0.01 * n0 and 0 < a.nucleation_events <= 2 * a.ns
    if not HAS_CPP:
        pytest.skip("C++ kernel not built")
    b = C.make(engine="cpp")
    hb = b.run(40.0, sample_every=20)
    assert hb["solid"][-1, C.C3S] == pytest.approx(ha["solid"][-1, C.C3S], rel=0.03)
    assert hb["solid"][-1, C.CSHI] == pytest.approx(ha["solid"][-1, C.CSHI], rel=0.05)
    tb, ta = hb["totals"][-1], ha["totals"][-1]
    assert tb[C.CA] + tb[C.CAOH] == pytest.approx(ta[C.CA] + ta[C.CAOH], rel=0.03)        # Ca and OH totals ...
    assert tb[C.OH] + tb[C.CAOH] + tb[C.H2] == pytest.approx(ta[C.OH] + ta[C.CAOH] + ta[C.H2], rel=0.03)
    si_a, si_b = ta[C.H3] + ta[C.H2], tb[C.H3] + tb[C.H2]                                 # ... but the trace inventory of Si
    assert 0.5 * si_a < si_b < 2.0 * si_a and si_a < 0.05 * dissolved   # is (dissolved - precipitated): 1 % of
    assert b.nucleation_events == pytest.approx(a.nucleation_events, abs=0.05 * a.nucleation_events + 2)
