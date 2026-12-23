"""Several solid phases sharing one lattice site (E3 groundwork): a site is full when the
sum of the phase volume fractions reaches one, products can occupy the space freed by a
dissolving grain, and a grain enclosed by full product cannot dissolve."""
import numpy as np
import pytest

from hydratica.chemistry import Solute, Phase, Reaction, DISS, PREC, HOMO, dissolution_precipitation
from hydratica.numpy_engine import NumPyEngine

LAM, XI = 3e-6, 0.1
VM_A, VM_B = 20e-6, 40e-6
SOL = [Solute("X2+", 2), Solute("OH-", -1)]


def test_site_capacity_is_shared_between_phases():
    A, B = Phase("A", VM_A), Phase("B", VM_B)
    eng = NumPyEngine(LAM, 4, 4, 4, SOL, [A, B], [], XI)
    nA, nB = eng.Nfull  # 1/(xi V_m): A 500,000 cells, B 250,000 cells
    assert nA == 500_000 and nB == 250_000
    Np = np.zeros((2, eng.ns))
    Np[0, 0] = 0.5 * nA             # half the site volume is A ...
    Np[1, 0] = 0.5 * nB             # ... and the other half is B
    eng.Np = Np
    eng._flags()
    assert eng.isfull[0] and eng.n_liq == eng.ns - 1
    Np[1, 0] = 0.25 * nB            # three quarters full -> liquid-accessible
    eng.Np = Np
    eng._flags()
    assert not eng.isfull[0] and eng.n_liq == eng.ns
    assert eng.concentration(0) == 0.0


def test_product_grows_into_space_freed_by_the_dissolving_grain():
    """A(s) -> X2+ + 2OH- (k), X2+ + 2OH- <=> B(s): B must appear in and around the A grain."""
    A, B = Phase("A", VM_A), Phase("B", VM_B)
    rxns = [Reaction(DISS, {}, {0: 1, 1: 2}, phase=0, k298=1e-6),
            *dissolution_precipitation(1, {0: 1, 1: 2}, 0.66e-6, 0.0, 6.59e-6 * 1e9, 0.0, "B",
                                       nucleation=None)]

    def make():
        eng = NumPyEngine(LAM, 8, 8, 8, SOL, [A, B], rxns, XI, mix_style="multinomial", p_max=10.0, seed=1)
        grain = np.zeros((8, 8, 8), dtype=bool)
        grain[3:5, 3:5, 3:5] = True
        eng.set_solids(0, grain)                        # no B template -> B never forms without nucleation
        # dissolution: 8 interface sites x k/(xi lam) = 3.3 events/s -> c rises ~5 umol/L/s
        eng.run(2500.0, sample_every=500)
        return eng

    ref = make()                                        # reference: no seed, B never forms
    assert ref.Np[1].sum() == 0 and ref.concentration(0) > 5.0
    eng = make()
    eng.Np[1, 21] = 1.0                                 # seed one B cell at a grain corner: (2,2,2)
    eng._flags()
    assert eng.iface[1].sum() == 1
    ref.run(3500.0, sample_every=500)
    eng.run(3500.0, sample_every=500)
    assert eng.Np[1].sum() > 1.0 and eng.concentration(0) < ref.concentration(0)   # B grew, ions consumed
    pos = np.array(np.nonzero(eng.Np[1].reshape(8, 8, 8) > 0)).T
    assert all(np.abs(p - 3).max() <= 3 for p in pos)   # only on sites that touch the original grain region


def test_grain_enclosed_by_full_product_is_passivated_but_reopens_when_space_appears():
    A, B = Phase("A", VM_A), Phase("B", VM_B)
    eng = NumPyEngine(LAM, 6, 6, 6, SOL, [A, B], [Reaction(DISS, {}, {0: 1, 1: 2}, phase=0, k298=1e-6)], XI,
                      mix_style="multinomial", p_max=10.0, seed=2)
    core = np.zeros((6, 6, 6), dtype=bool)
    core[2:4, 2:4, 2:4] = True
    eng.set_solids(0, core)
    shell = np.zeros((6, 6, 6), dtype=bool)
    shell[1:5, 1:5, 1:5] = True
    eng.set_solids(1, shell)
    assert eng.iface[0].sum() == 0
    eng.run(20.0, sample_every=20)
    assert eng.Ns.sum() == 0
    eng.Np[1] *= 0.5                                        # the product layer becomes porous
    eng._flags()
    assert eng.iface[0].sum() > 0
    eng.run(40.0, sample_every=20)
    assert eng.Ns.sum() > 0
