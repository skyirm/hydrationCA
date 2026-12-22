"""Quick regression tests (< 1 min).  Run from the project root:  python -m pytest

Each paper example that the engine reproduces has a short version here, plus a
statistical NumPy-vs-C++ cross-check that is skipped when the kernel is not built.
"""
import math

import numpy as np
import pytest

from hydratica.chemistry import (Solute, Phase, Reaction, HOMO, DISS, PREC, Activity, arrhenius, vanthoff,
                                 dissolution_precipitation, reverse, check_detailed_balance, from_molL_scale)
from hydratica.numpy_engine import NumPyEngine
from hydratica.simulation import Simulation, HAS_CPP

LAM, XI, VM = 3e-6, 0.025, 3.31e-5


def slab(solutes, phases, reactions, **kw):
    eng = NumPyEngine(LAM, 10, 10, 10, solutes, phases, reactions, XI, **kw)
    mask = np.zeros((10, 10, 10), dtype=bool)
    mask[2:7] = True
    eng.set_solids(0, mask.ravel())
    return eng


# ---------------------------------------------------------------- chemistry
def test_detailed_balance_holds_at_every_temperature():
    diss, prec = dissolution_precipitation(0, {0: 1, 1: 2}, 0.66e-6, 57.48e3, 6590.0, -17.88e3)
    for T in (283.15, 298.15, 323.15):
        ratio, K = check_detailed_balance(diss, prec, 6590.0, -17.88e3, T)
        assert ratio == pytest.approx(K, rel=1e-12)
    assert vanthoff(6590.0, -17.88e3, 308.15) / 1e9 == pytest.approx(5.215e-6, rel=1e-3)


def test_molL_scale_conversion():
    assert from_molL_scale(6.59e-6, 3) == pytest.approx(6590.0)
    assert from_molL_scale(10 ** 1.22, -1) == pytest.approx(0.016596, rel=1e-4)


def test_activity_coefficients_sanity():
    act = Activity("edh")
    g = act.gamma([15.7, 35.8, 4.46], [4, 1, 1], [6.0, 3.5, 3.5], 298.15)
    assert 0.40 < g[0] < 0.55 and 0.75 < g[1] < 0.85 and 0.75 < g[2] < 0.85
    assert Activity("ideal").gamma([1.0], [4], [6.0], 298.15) == [1.0]


# ---------------------------------------------------------------- Bullard 2007, short versions
def test_example1_first_order_rate():
    k = 5e-5
    eng = NumPyEngine(LAM, 10, 10, 10, [Solute("A"), Solute("M")], [Phase("inert", VM)],
                      [Reaction(HOMO, {0: 1}, {1: 1}, k298=k)], XI, p_max=30.0, seed=1)
    eng.set_concentration(0, 1500.0)                       # 6e4 cells per site
    h = eng.run(0.5 * math.log(2) / k, sample_every=10)
    k_s = -np.polyfit(h["t"][1:], np.log(h["totals"][1:, 0]), 1)[0]
    assert k_s == pytest.approx(k, rel=0.02)


def test_example3_planar_dissolution_rate():
    k = 5e-6
    eng = slab([Solute("B")], [Phase("B(s)", VM)], [Reaction(DISS, {}, {0: 1}, phase=0, k298=k)], p_max=30.0, seed=2)
    h = eng.run(600.0, sample_every=10)
    slope = np.polyfit(h["t"][1:], h["totals"][1:, 0] * XI * LAM ** 3, 1)[0]
    assert h["n_iface"][-1, 0] == 200
    assert slope / (200 * LAM ** 2) == pytest.approx(k, rel=0.01)


def test_example5_ch_equilibrium_from_both_sides():
    solutes = [Solute("Ca2+", 2, kielland_a=6.0), Solute("OH-", -1, kielland_a=3.5)]
    diss, prec = dissolution_precipitation(0, {0: 1, 1: 2}, 0.66e-6, 57.48e3, 6590.0, -17.88e3)
    for c0 in (0.0, 23.6):
        eng = slab(solutes, [Phase("CH", VM)], [diss, prec], p_max=30.0, seed=3)
        if c0:
            eng.set_concentration(0, c0)
            eng.set_concentration(1, 2 * c0)
        h = eng.run(1500.0, sample_every=50)
        t, c = h["t"], h["totals"][:, 0] * XI / eng.n_liq
        assert c[t >= 750].mean() == pytest.approx((6590 / 4) ** (1 / 3), abs=0.3)   # 11.81 mmol/L
        assert eng.overdraft == 0


def test_charge_balance_is_conserved():
    solutes = [Solute("Ca2+", 2), Solute("OH-", -1), Solute("CaOH+", 1)]
    cx = Reaction(HOMO, {0: 1, 1: 1}, {2: 1}, k298=0.02)
    diss, prec = dissolution_precipitation(0, {0: 1, 1: 2}, 7.2e-6, 57.5e3, from_molL_scale(10 ** -5.2, 3),
                                           -17.06e3)
    eng = slab(solutes, [Phase("CH", VM)], [diss, prec, cx, reverse(cx, from_molL_scale(10 ** 1.22, -1))],
               mix_style="mean", tau_max=0.02, activity="edh", seed=4)
    h = eng.run(60.0, sample_every=50)
    tot = h["totals"][-1]
    assert 2 * tot[0] + tot[2] - tot[1] == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------- geometry helpers
def test_sphere_digitisation():
    from hydratica.ch_case_2010 import digitize, voxel_face_area, pack_spheres
    solid = digitize(np.array([[10.0, 10.0, 10.0]]), 3.0, 20)
    assert solid.sum() == pytest.approx(4 / 3 * math.pi * 27, rel=0.25)   # staircase adds ~20 % at r = 3 voxels
    assert voxel_face_area(solid) > 0
    cents, r = pack_spheres(20, 4.0, 0.15, np.random.default_rng(0))
    assert len(cents) > 0 and digitize(cents, r, 20).mean() == pytest.approx(0.15, rel=0.1)


# ---------------------------------------------------------------- C++ kernel vs NumPy reference
@pytest.mark.skipif(not HAS_CPP, reason="C++ kernel not built (python -m hydratica.cpp.build)")
@pytest.mark.parametrize("mode", [dict(mix_style="mean", tau_max=0.02), dict(mix_style="multinomial", tau_max=0.04)])
def test_cpp_kernel_matches_numpy_reference(mode):
    solutes = [Solute("Ca2+", 2, kielland_a=6.0), Solute("OH-", -1, kielland_a=3.5), Solute("CaOH+", 1, kielland_a=3.5)]
    cx = Reaction(HOMO, {0: 1, 1: 1}, {2: 1}, k298=0.02)
    rxns = [*dissolution_precipitation(0, {0: 1, 1: 2}, 7.2e-6, 57.5e3, from_molL_scale(10 ** -5.2, 3), -17.06e3),
            cx, reverse(cx, from_molL_scale(10 ** 1.22, -1))]
    res = {}
    for engine in ("numpy", "cpp"):
        sim = Simulation(LAM, 10, 10, 10, solutes, [Phase("CH", VM)], rxns, 0.5, activity="edh", seed=1,
                         engine=engine, **mode)
        sim.set_solids(0, np.arange(1000).reshape(10, 10, 10).transpose(2, 1, 0) % 10 < 5)
        h = sim.run(60.0, sample_every=100)
        res[engine] = (h["totals"][-1] + h["totals"][-2]) * 0.5 / sim.n_liq
    assert res["cpp"][0] + res["cpp"][2] == pytest.approx(res["numpy"][0] + res["numpy"][2], rel=0.03)
