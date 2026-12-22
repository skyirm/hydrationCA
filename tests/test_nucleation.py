"""Nucleation (Bullard 2007, Eqs. 11-19) and the passivation rule.  NumPy reference engine."""
import math

import numpy as np
import pytest

from hydratica.chemistry import (Solute, Phase, Reaction, HOMO, DISS, PREC, Nucleation, k_nucleation,
                                 dissolution_precipitation)
from hydratica.numpy_engine import NumPyEngine
from hydratica.simulation import Simulation, HAS_CPP

LAM, XI, VM = 3e-6, 0.025, 3.31e-5
K_CH = 6.59e-6 * 1e9
SOL = [Solute("Ca2+", 2), Solute("OH-", -1)]


def ch_pair(**nuc):
    return dissolution_precipitation(0, {0: 1, 1: 2}, 0.66e-6, 57.48e3, K_CH, -17.88e3, "CH",
                                     nucleation=Nucleation(**nuc) if nuc else None)


# ---------------------------------------------------------------- Eq. (19)
def test_nucleation_rate_formula():
    T = 298.15
    assert k_nucleation(1.0, 2e9, T, 1.0) == 0.0                 # saturated: no nucleation
    assert k_nucleation(1.0, 2e9, T, 0.5) == 0.0                 # undersaturated
    assert k_nucleation(1.0, 0.0, T, 10.0) == 1.0                # no barrier -> prefactor
    ks = [k_nucleation(1.0, 2e9, T, K) for K in (10.0, 100.0, 1000.0)]
    assert ks[0] < ks[1] < ks[2] < 1.0                           # monotonic in the saturation index
    assert k_nucleation(1.0, 4e9, T, 100.0) < ks[1]              # higher barrier -> slower
    # the paper's W* makes the barrier (2e9/T^3)/(ln K)^2 ~ 75.5/(ln K)^2 kT at 298 K
    assert 2e9 / T ** 3 / math.log(10.0) ** 2 == pytest.approx(-math.log(ks[0]), rel=1e-12)


# ---------------------------------------------------------------- no template, no growth
def test_no_growth_without_template_and_nucleation_creates_one():
    def run(nuc):
        diss, prec = ch_pair(**nuc)
        eng = NumPyEngine(LAM, 8, 8, 8, SOL, [Phase("CH", VM)], [diss, prec], XI, mix_style="multinomial", seed=1)
        eng.set_concentration(0, 30.0)
        eng.set_concentration(1, 60.0)                          # supersaturated ~8x (c_eq = 11.81)
        h = eng.run(5.0, sample_every=10)
        return eng, h

    eng0, _ = run({})                                           # no nucleation channel at all
    assert eng0.Np.sum() == 0 and eng0.concentration(0) == pytest.approx(30.0)

    eng1, h1 = run(dict(k0=1e-4, W_tilde=0.0, mode="homo"))     # barrierless homogeneous nucleation
    assert eng1.Np.sum() > 0
    assert eng1.concentration(0) < 30.0                         # growth after nucleation consumes solute
    assert h1["nuc"][-1] > 0 and h1["nuc"][-1] == eng1.nucleation_events


def test_nucleation_only_on_the_catalysing_surface():
    diss, prec = ch_pair(k0=1.0, W_tilde=0.0, mode="hetero", phases=(1,))
    eng = NumPyEngine(LAM, 8, 8, 8, SOL, [Phase("CH", VM), Phase("inert", VM)], [diss, prec], XI,
                      mix_style="multinomial", seed=2)
    seed = np.zeros((8, 8, 8), dtype=bool)
    seed[0, 0, 0] = True                                        # one inert site at a corner
    eng.set_solids(1, seed)
    eng.set_concentration(0, 30.0)
    eng.set_concentration(1, 60.0)
    eng.run(2.0, sample_every=10)
    where = np.array(np.nonzero(eng.Np[0].reshape(8, 8, 8) > 0)).T
    assert len(where) > 0
    for x, y, z in where:                                       # every nucleus touches the seed (periodic)
        assert min((x - 0) % 8, (0 - x) % 8) + min((y - 0) % 8, (0 - y) % 8) + min((z - 0) % 8, (0 - z) % 8) <= 1


def test_nucleation_needs_supersaturation_beyond_the_barrier():
    """Same barrier: supersaturated 8x -> nucleation; only 1.5x -> essentially none."""
    def n_events(c):
        diss, prec = ch_pair(k0=1.0, W_tilde=2e9, mode="homo")
        eng = NumPyEngine(LAM, 8, 8, 8, SOL, [Phase("CH", VM)], [diss, prec], XI, mix_style="multinomial", seed=3)
        eng.set_concentration(0, c)
        eng.set_concentration(1, 2 * c)
        h = eng.run(2.0, sample_every=10)
        return h["nuc"][-1]

    assert n_events(30.0) > 0
    assert n_events(14.0) == 0


# ---------------------------------------------------------------- passivation by a product layer
def test_solid_surrounded_by_full_product_cannot_dissolve():
    mo = Phase("MO", 16.9e-6)
    oh = Phase("M(OH)2", 33.1e-6)
    eng = NumPyEngine(LAM, 6, 6, 6, SOL, [mo, oh], [Reaction(DISS, {}, {0: 1, 1: 2}, phase=0, k298=0.01)], XI,
                      mix_style="multinomial", seed=4)
    core = np.zeros((6, 6, 6), dtype=bool)
    core[2:4, 2:4, 2:4] = True
    eng.set_solids(0, core)                                     # a 2x2x2 block of MO
    assert eng.iface[0].sum() == 8
    shell = np.zeros((6, 6, 6), dtype=bool)
    shell[1:5, 1:5, 1:5] = True
    eng.set_solids(1, shell)                                    # fully embedded in a block of hydroxide
    assert eng.iface[0].sum() == 0                              # no pore next to the MO -> no interface
    h = eng.run(10.0, sample_every=5)
    assert h["totals"][-1].sum() == 0 and h["solid"][-1, 0] == eng.Nfull[0] * 8


# ---------------------------------------------------------------- C++ kernel vs NumPy reference
@pytest.mark.skipif(not HAS_CPP, reason="C++ kernel not built (python -m hydratica.cpp.build)")
def test_cpp_nucleation_matches_numpy():
    # xi sets the cost: rho_diss = k/(xi lam) and rho_prec, rho_nuc ~ c^2/xi.  With xi = 50 and
    # mean mixing the fast MO dissolution (k = 0.01) needs ~2e3 steps for 5 s instead of millions.
    solutes = [Solute("M2+", 2), Solute("OH-", -1)]
    mo, oh, inert = Phase("MO", 16.9e-6), Phase("M(OH)2", 33.1e-6), Phase("seed", 10e-6)
    nuc = dict(k0=1.0, W_tilde=2e9, mode="hetero", phases=(2,))
    rxns = [Reaction(DISS, {}, {0: 1, 1: 2}, phase=0, k298=0.01),
            *dissolution_precipitation(1, {0: 1, 1: 2}, 0.66e-6, 0.0, K_CH, 0.0, "MOH", nucleation=Nucleation(**nuc))]
    cube = np.zeros((8, 8, 8), dtype=bool)
    cube[2:6, 2:6, 2:6] = True
    seed = np.zeros((8, 8, 8), dtype=bool)
    seed[0, 0, 0] = True
    res = {}
    for engine in ("numpy", "cpp"):
        sim = Simulation(LAM, 8, 8, 8, solutes, [mo, oh, inert], rxns, 50.0, mix_style="mean",
                         activity="ideal", seed=1, engine=engine)
        sim.set_solids(0, cube)
        sim.set_solids(2, seed)
        h = sim.run(5.0, sample_every=500)
        res[engine] = (sim.Np.sum(axis=1), sim.nucleation_events, sim.overdraft)
    for a, b in zip(res["cpp"][0], res["numpy"][0]):           # solid cells of MO and M(OH)2
        assert a == pytest.approx(b, rel=0.08)
    assert res["cpp"][1] == res["numpy"][1] and res["cpp"][1] > 0 and res["cpp"][2] == 0
