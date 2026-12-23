"""Incongruent dissolution with a solid residue, outward placement, stochastic rounding of
fractional stoichiometries, and the dissolution modifier (E3)."""
import numpy as np
import pytest

from hydratica.chemistry import Solute, Phase, Reaction, DISS, incongruent_dissolution
from hydratica.numpy_engine import NumPyEngine
from hydratica.simulation import Simulation, HAS_CPP

LAM, XI = 3e-6, 0.1
SOL = [Solute("X2+", 2), Solute("OH-", -1)]
ION_OUT = {0: 1.0, 1: 2.0}


def slab(reactions, phases, **kw):
    eng = NumPyEngine(LAM, 8, 8, 8, SOL, phases, reactions, XI, mix_style="multinomial", p_max=10.0, seed=1, **kw)
    mask = np.zeros((8, 8, 8), dtype=bool)
    mask[2:5] = True                                   # a 3-layer slab, 192 sites
    eng.set_solids(0, mask)
    return eng


def test_residue_stays_in_situ_and_stoichiometry_is_kept():
    A, B = Phase("A", 20e-6), Phase("B", 30e-6)
    r = incongruent_dissolution(0, ION_OUT, {1: 0.5}, 1e-6)   # 1 A cell -> 1 X + 2 OH + 0.5 B cell
    eng = slab([r], [A, B])
    h = eng.run(300.0, sample_every=100)
    dissolved = eng.Nfull[0] * 192 - eng.Np[0].sum()
    assert dissolved > 1000
    assert eng.Np[1].sum() == pytest.approx(0.5 * dissolved, rel=0.05)
    assert eng.Ns[0].sum() == pytest.approx(dissolved, rel=1e-9) and eng.Ns[1].sum() == pytest.approx(2 * dissolved, rel=1e-9)
    assert eng.lost_solid == 0
    where = np.nonzero(eng.Np[1].reshape(8, 8, 8).sum(axis=(1, 2)) > 0)[0]   # only in the slab layers
    assert set(where) <= {2, 3, 4}


def test_residue_that_does_not_fit_grows_outward_and_is_never_lost():
    A, B = Phase("A", 20e-6), Phase("B", 60e-6)          # 1 B cell needs 3x the volume of 1 A cell
    r = incongruent_dissolution(0, ION_OUT, {1: 1.0}, 1e-6)
    eng = slab([r], [A, B])
    eng.run(300.0, sample_every=100)
    dissolved = eng.Nfull[0] * 192 - eng.Np[0].sum()
    assert dissolved > 1000
    assert eng.Np[1].sum() == pytest.approx(dissolved, rel=0.05) and eng.lost_solid == 0
    layers = np.nonzero(eng.Np[1].reshape(8, 8, 8).sum(axis=(1, 2)) > 0)[0]
    assert 1 in layers or 5 in layers                        # spilled into the neighbouring layers


def test_dissolution_modifier_slows_the_rate_by_the_layer_fraction():
    A, B = Phase("A", 20e-6), Phase("B", 20e-6)
    out = {}
    for phi0 in (0.0, 1e-3):
        r = incongruent_dissolution(0, ION_OUT, {1: 0.5}, 1e-6, diss_modifier=phi0)
        eng = slab([r], [A, B])
        eng.run(300.0, sample_every=100)
        out[phi0] = eng.Nfull[0] * 192 - eng.Np[0].sum()
    assert out[1e-3] < 0.8 * out[0.0]                       # a thin layer already slows the dissolution
    # the factor itself at a hand-made layer
    eng = slab([incongruent_dissolution(0, ION_OUT, {1: 0.5}, 1e-6, diss_modifier=1e-3)], [A, B])
    x = np.ravel_multi_index((2, 3, 3), (8, 8, 8))           # an interface site of the slab (layer 2)
    eng._flags()
    assert eng.iface[0][x]
    eng.Np[1] = 0.0
    eng.Np[1, eng.nbr[:, x]] = 7e-4 * eng.Nfull[1]           # each neighbour 7e-4 covered -> mean 6e-4
    rho, mask = eng._all_rho()[0][0], eng._all_rho()[1][0]
    assert rho[x] == pytest.approx(1e-6 / (XI * LAM) * 1e-3 / (1e-3 + 6e-4))


@pytest.mark.skipif(not HAS_CPP, reason="C++ kernel not built (python -m hydratica.cpp.build)")
def test_cpp_matches_numpy_for_incongruent_dissolution():
    A, B = Phase("A", 20e-6), Phase("B", 30e-6)
    r = incongruent_dissolution(0, ION_OUT, {1: 0.5}, 1e-6, diss_modifier=5.0)
    mask = np.zeros((8, 8, 8), dtype=bool)
    mask[2:5] = True
    res = {}
    for engine in ("numpy", "cpp"):
        sim = Simulation(LAM, 8, 8, 8, SOL, [A, B], [r], XI, mix_style="mean", seed=1, engine=engine, p_max=10.0)
        sim.set_solids(0, mask)
        h = sim.run(300.0, sample_every=500)
        res[engine] = (sim.Np.sum(axis=1), h["totals"][-1], sim.lost_solid)
    for a, b in zip(res["cpp"][0], res["numpy"][0]):
        assert a == pytest.approx(b, rel=0.05)
    assert res["cpp"][2] == 0
