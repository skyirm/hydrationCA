"""The random walk (transport="walk", Bullard 2007 Eqs. 1 and 20): in a step every cell makes at
most one hop, to each of its six neighbours with probability p = tau D / lam^2 (tau <= lam^2 / (6 D));
a hop into a full site is rejected and the cell stays.

Regressions for two bugs of the NumPy walk (the C++ kernel was correct): a cell that drew a hop into
a full site was dropped, and cells that had already moved were drawn again for every later direction --
2.45 hops per cell per step, every cell taking the last one, far too fast and one-directional.
"""
import numpy as np
import pytest

from hydratica.chemistry import Solute, Phase
from hydratica.simulation import Simulation, HAS_CPP

ENGINES = ["numpy"] + (["cpp"] if HAS_CPP else [])
LAM, D, XI = 1e-6, 1e-9, 0.5                # m, m^2/s, mol m^-3 per cell
TAU_T = LAM ** 2 / (6 * D)                  # the step limit of Eq. 20: p = 1/6 per direction


def make(n, engine, seed):
    return Simulation(LAM, *n, [Solute("A", 1, D=D)], [Phase("inert", 1e-4)], [], XI,
                      transport="walk", seed=seed, engine=engine)


def stepper(sim):
    """The engine's own step(absolute t_end), without the bookkeeping of Simulation.run."""
    return sim._np.step if sim.core is None else sim.core.step


@pytest.mark.parametrize("engine", ENGINES)
def test_each_cell_makes_one_hop_of_one_site_per_step(engine):
    """One cell in the middle of a cube, steps of lam^2 / (6 D): it goes to each of the six
    neighbours with probability 1/6 (never stays, never goes further), and the mean squared
    displacement grows by 2 D tau / lam^2 = 1/3 per axis and step."""
    n = (15, 15, 15)
    x0 = np.ravel_multi_index((7, 7, 7), n)
    s = make(n, engine, seed=5)
    step = stepper(s)
    first, msd = np.zeros(s.ns), np.zeros(3)
    for trial in range(600):
        N = np.zeros((1, s.ns))
        N[0, x0] = 1.0
        s.Ns = N
        for _ in range(12):
            step(s.t + TAU_T * (1 - 1e-12))
        msd += (np.array(np.unravel_index(int(np.nonzero(s.Ns[0])[0][0]), n)) - 7.0) ** 2
    nbr = [x0 + dx for dx in (225, -225, 15, -15, 1, -1)]
    assert np.all(np.abs(msd / 600 - 4.0) < 1.0)
    for trial in range(600):
        N = np.zeros((1, s.ns))
        N[0, x0] = 1.0
        s.Ns = N
        step(s.t + TAU_T * (1 - 1e-12))
        first[int(np.nonzero(s.Ns[0])[0][0])] += 1.0
    assert first.sum() == 600.0 and first[x0] == 0.0
    assert np.all(first[nbr] > 70.0) and first.sum() - first[nbr].sum() == 0.0      # 100 +- 9.5 each


@pytest.mark.parametrize("engine", ENGINES)
def test_cells_next_to_full_sites_are_kept(engine):
    """A slab of solid stands in the way of 12 800 cells: every hop into it is rejected, the cells
    stay, and all of them survive 1500 steps (the walk limit of D = 1e-9 m^2/s, lam = 1 um)."""
    s = make((8, 4, 4), engine, seed=1)
    slab = np.zeros((8, 4, 4), bool)
    slab[3:5] = True
    s.set_solids(0, slab)
    N = np.zeros((1, s.ns))
    N[0, : s.ns // 2] = 200.0
    s.Ns = N
    s.run(0.25)
    assert s.nsteps == round(0.25 / TAU_T) and s.Ns.sum() == 12800.0
    assert s.Ns[0].reshape(8, 4, 4)[3:5].sum() == 0.0                             # none inside the solid either


@pytest.mark.parametrize("engine", ENGINES)
def test_mean_profile_is_the_exact_lattice_solution(engine):
    """A band of 200 cells per site on sites 0-7 of a 64-site ring spreads for 25 ms
    (D t / lam^2 = 25): the mean over runs is the exact solution of the master equation on the
    ring, c_k(t) = c_k(0) exp(mu_k D t / lam^2) with mu_k = 2 cos(2 pi k / 64) - 2."""
    c0 = np.zeros(64)
    c0[:8] = 200.0
    k = np.arange(64)
    exact = np.fft.ifft(np.fft.fft(c0) * np.exp(25.0 * (2.0 * np.cos(2.0 * np.pi * k / 64) - 2.0))).real
    acc = np.zeros(64)
    for seed in range(24):
        w = make((64, 1, 1), engine, seed)
        step = stepper(w)
        N = np.zeros((1, 64))
        N[0] = c0
        w.Ns = N
        for _ in range(150):
            step(w.t + TAU_T * (1 - 1e-12))
        acc += w.Ns[0]
    assert np.abs(acc / 24 - exact).max() < 12.0                       # sd of a single run: 11 cells per site
