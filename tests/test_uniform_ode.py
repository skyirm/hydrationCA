"""Uniform (mean) mode: the integrated precipitation / nucleation channels (E3).

Bullard's explicit algorithm is stiff for a fast dissolution / precipitation pair or a trace
reactant: tau would have to resolve seconds while the system runs for hours.  The uniform mode
integrates those channels as a small ODE (numpy_engine._apply_uniform, Engine::apply_uniform),
keeps dissolution and precipitation on the same interface so that K is met exactly, and caps
nucleation per step.  These tests pin that down, NumPy against C++."""
import math

import numpy as np
import pytest

from hydratica.chemistry import (Solute, Phase, Reaction, HOMO, DISS, PREC, dissolution_precipitation,
                                 Nucleation, reverse, from_molL_scale)
from hydratica.numpy_engine import NumPyEngine
from hydratica.simulation import Simulation, HAS_CPP

LAM, XI, VM = 3e-6, 0.025, 3.31e-5
ENGINES = ["numpy"] + (["cpp"] if HAS_CPP else [])


def ch_pair(engine, tau_max=500.0):
    """CH slab in water.  tau_max is ~4500 times the relaxation time 1/k_diss of the pair, which the
    explicit algorithm has to resolve (tau <= p_max / k_diss ~ 3.4 s here)."""
    solutes = [Solute("Ca2+", 2, kielland_a=6.0), Solute("OH-", -1, kielland_a=3.5)]
    diss, prec = dissolution_precipitation(0, {0: 1, 1: 2}, 0.66e-6, 57.48e3, 6590.0, -17.88e3)
    sim = Simulation(LAM, 10, 10, 10, solutes, [Phase("CH", VM)], [diss, prec], XI, mix_style="mean",
                     p_max=30.0, seed=3, engine=engine, tau_max=tau_max)
    mask = np.zeros((10, 10, 10), dtype=bool)
    mask[2:7] = True
    sim.set_solids(0, mask.ravel())
    return sim


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("c0", [0.0, 23.6])
def test_fast_pair_reaches_K_in_a_few_steps(engine, c0):
    """tau is no longer bounded by the dissolution propensity of the pair: it still relaxes to
    K = 4 c^3 from both sides, in a handful of steps."""
    sim = ch_pair(engine)
    if c0:
        sim.set_concentration(0, c0)
        sim.set_concentration(1, 2 * c0)
    h = sim.run(1500.0, sample_every=1)
    t, c = h["t"], h["totals"][:, 0] * XI / sim.n_liq
    assert c[t >= 750].mean() == pytest.approx((6590 / 4) ** (1 / 3), abs=0.3)
    assert sim.nsteps <= 10                                    # the explicit scheme needs ~450
    assert sim.overdraft == 0


def trace_system(engine, k_diss=5e-7, n=8, seed=1):
    """Solid A dissolves at a constant rate and releases S; a seeded layer of B consumes S through
    a fast precipitation B <-> S: S is a trace species in quasi-steady state."""
    solutes = [Solute("S", 0)]
    a, b = Phase("A", 33.1e-6), Phase("B", 33.1e-6)
    diss_a = Reaction(DISS, {}, {0: 1}, phase=0, k298=k_diss, name="A")
    diss_b = Reaction(DISS, {}, {0: 1}, phase=1, k298=1e-6, name="B")
    prec_b = reverse(diss_b, from_molL_scale(1e-4, 1), name="B_prec")
    mask = np.zeros((n, n, n), dtype=bool)
    mask[1:3] = True                                  # a slab of A ...
    seed_b = np.zeros((n, n, n), dtype=bool)
    seed_b[5] = True                                  # ... and a seeded layer of B that consumes S
    sim = Simulation(LAM, n, n, n, solutes, [a, b], [diss_a, diss_b, prec_b], XI, mix_style="mean",
                     p_max=10.0, seed=seed, engine=engine)
    sim.set_solids(0, mask.ravel())
    sim.set_solids(1, seed_b.ravel())
    return sim


@pytest.mark.parametrize("engine", ENGINES)
def test_trace_reactant_stays_in_quasi_steady_state(engine):
    """S never accumulates (no dissolution-step / precipitation-step alternation) and the mass
    balance closes: everything released by A is in solution or in B."""
    sim = trace_system(engine)
    h = sim.run(400.0, sample_every=1)
    nl = sim.n_liq
    released = h["solid"][0, 0] - h["solid"][:, 0]
    c_s = h["totals"][:, 0] * XI / nl
    in_b = h["solid"][:, 1] - h["solid"][0, 1]
    assert c_s.max() < 0.05 * (released[-1] * XI / nl)      # a trace of what was released
    assert np.allclose(released, h["totals"][:, 0] + in_b, atol=50.0)
    assert sim.lost_solid < 1e-4 * in_b[-1] and sim.overdraft == 0
    assert sim.nsteps < 400


def test_trace_system_numpy_matches_cpp():
    if not HAS_CPP:
        pytest.skip("C++ kernel not built")
    a, b = trace_system("numpy"), trace_system("cpp")
    ha, hb = a.run(400.0, sample_every=1), b.run(400.0, sample_every=1)
    assert hb["solid"][-1, 1] == pytest.approx(ha["solid"][-1, 1], rel=0.05)
    assert hb["solid"][-1, 0] == pytest.approx(ha["solid"][-1, 0], rel=0.01)


@pytest.mark.parametrize("engine", ENGINES)
def test_long_step_with_a_trace_inventory_stays_consistent(engine):
    """When the last dissolution site disappears tau jumps to the remaining time.  The inventory of
    the trace species is then a handful of cells while the pair's dissolution releases thousands
    per step: the integration must still end in a consistent state (S stays a trace, the mass
    balance closes, the product does not dissolve although the solution is supersaturated)."""
    sim = trace_system(engine)
    sim.run(200.0, sample_every=1)
    sim.set_solids(0, np.zeros((8, 8, 8), dtype=bool))            # A is gone
    s0 = sim._np.Ns.sum(axis=1).copy() if engine == "numpy" else sim.core.get_totals().copy()
    b0 = sim.Np[1].sum()
    h = sim.run(2200.0, sample_every=1)
    nl = sim.n_liq
    c_s = h["totals"][:, 0] * XI / nl
    in_b = h["solid"][:, 1] - h["solid"][0, 1]
    assert c_s.max() < 0.5                               # mmol/L: still a trace (the pair's K is 0.1)
    assert in_b[-1] > -0.01 * b0                         # the product does not dissolve
    assert np.allclose(h["totals"][:, 0] + in_b, s0[0], atol=50.0)   # what was in solution stayed (as S or B)


def test_packing_keeps_a_product_layer_open():
    """Interface rule shared by DISS and PREC: a full dense product next to a solid removes its
    interface (passivation); a porous product (packing < 1) never does; a fog of nuclei that holds
    every pore site can still grow where it has room."""
    solutes = [Solute("S", 0)]
    phases = [Phase("A", 33.1e-6), Phase("B", 33.1e-6, packing=0.6), Phase("C", 33.1e-6)]
    rx = [Reaction(DISS, {}, {0: 1}, phase=0, k298=1e-6), Reaction(DISS, {}, {0: 1}, phase=1, k298=1e-6),
          Reaction(DISS, {}, {0: 1}, phase=2, k298=1e-6)]
    eng = NumPyEngine(LAM, 6, 6, 6, solutes, phases, rx, XI, mix_style="mean")
    A, B, C = 0, 1, 2
    lay = [np.arange(36 * i, 36 * (i + 1)) for i in range(6)]   # periodic: layers 0 and 5 are neighbours
    eng.Np[:] = 0.0
    eng.Np[A, lay[1]] = eng.Nfull[A]                       # A in the middle layer
    eng._flags()
    assert eng.iface[A].sum() == 36 and eng.iface[B].sum() == 0
    eng.Np[B, lay[0]] = 0.6 * eng.Nfull[B]                # porous product layers on both sides
    eng.Np[B, lay[2]] = 0.6 * eng.Nfull[B]
    eng._flags()
    assert eng.iface[A].sum() == 36 and eng.iface[B].sum() == 72   # A keeps dissolving, B keeps growing
    eng.Np[C, lay[0]] = eng.Nfull[C]                      # dense product layers fill the pore space
    eng.Np[C, lay[2]] = eng.Nfull[C]
    eng.Np[B, lay[0]] = 0.0
    eng.Np[B, lay[2]] = 0.0
    eng._flags()
    assert eng.iface[A].sum() == 0                       # passivated
    assert eng.iface[C].sum() == 72                      # C is itself at the interface (pore next to it)
    # fog: a block of B at 30 % packing -- it is itself pore space, every site has room and pore
    # space next to it, so all of it keeps growing (the paper's rule alone would make it inert)
    eng.Np[:] = 0.0
    blk = np.concatenate(lay[:4])                        # layers 0-3 (periodic: a closed ring)
    eng.Np[B, blk] = 0.3 * eng.Nfull[B]
    eng._flags()
    assert eng.iface[B][blk].sum() == 144
    eng.Np[B, blk] = 0.6 * eng.Nfull[B]                  # at packing: only the layers next to the empty
    eng._flags()                                         # pore space (5 and 4) stay at the interface
    assert eng.iface[B][lay[0]].sum() == 36 and eng.iface[B][lay[3]].sum() == 36
    assert eng.iface[B][lay[1]].sum() == 0 and eng.iface[B][lay[2]].sum() == 0   # interior: inert


@pytest.mark.parametrize("engine", ENGINES)
def test_nucleation_is_capped_per_step(engine):
    """In uniform mode p_nuc is the fraction of eligible sites that may nucleate in one step,
    however large rho_nuc is; tau is not shrunk by it."""
    solutes = [Solute("M2+", 2), Solute("OH-", -1)]
    phases = [Phase("MO", 16.9e-6), Phase("M(OH)2", 33.1e-6)]
    nuc = Nucleation(k0=1.0, W_tilde=2e9, mode="homo", p_nuc=0.1)
    diss, prec = dissolution_precipitation(1, {0: 1, 1: 2}, 0.66e-6, 0.0, 6590.0, 0.0, "MOH", nucleation=nuc)
    sim = Simulation(1e-6, 8, 8, 8, solutes, phases, [diss, prec], XI, mix_style="mean", seed=1, engine=engine)
    sim.set_concentration(0, 30.0)
    sim.set_concentration(1, 40.0)
    before = sim.nucleation_events
    tau = sim._np.step(1.0) if engine == "numpy" else sim.core.step(1.0)
    formed = sim.nucleation_events - before
    assert 0 < formed <= 0.1 * sim.n_liq + 1
    assert tau == pytest.approx(1.0)                     # the whole interval in one step
