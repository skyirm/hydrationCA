"""Bullard et al. 2010: ettringite equilibrium versus GEMS (E2)."""
import pytest

from hydratica.ettringite_case_2010 import reference, run, GEMS, CA, OH, SO4, AL
from hydratica.simulation import HAS_CPP

KEYS = (("ca", CA), ("oh", OH), ("so4", SO4), ("al", AL))


def test_reference_is_close_to_gems():
    ref = reference()
    for key, _ in KEYS:
        assert ref[key] == pytest.approx(GEMS[key], abs=0.06)   # our EDH+Kielland vs GEMS/SIT


def test_reference_satisfies_its_own_equations():
    import math
    import numpy as np
    from hydratica.chemistry import Activity, from_molL_scale, vanthoff
    from hydratica.ettringite_case_2010 import KSP_L, DH_ETTR, K_CASO4_L, K_CAOH_L, Z2, KA, CASO4, CAOH
    for naoh in (0.0, 5.0):
        r = reference(298.15, naoh)
        x = [r["ca"], r["al"], r["so4"], r["oh"], r["caso4"], r["caoh"]]
        g = Activity("edh").gamma(x + [naoh], Z2, KA, 298.15)
        ksp = vanthoff(from_molL_scale(KSP_L, 15), DH_ETTR, 298.15)
        assert (g[0] * x[0]) ** 6 * (g[1] * x[1]) ** 2 * (g[2] * x[2]) ** 3 * (g[3] * x[3]) ** 4 == pytest.approx(ksp, rel=1e-6)
        assert g[4] * x[4] / (g[0] * x[0] * g[2] * x[2]) == pytest.approx(from_molL_scale(K_CASO4_L, -1), rel=1e-6)
        assert g[5] * x[5] / (g[0] * x[0] * g[3] * x[3]) == pytest.approx(from_molL_scale(K_CAOH_L, -1), rel=1e-6)
        assert r["ca"] + r["caso4"] + r["caoh"] == pytest.approx(3 * r["al"], rel=1e-8)   # Ca/Al = 6/2
        assert r["so4"] + r["caso4"] == pytest.approx(1.5 * r["al"], rel=1e-8)           # S/Al = 3/2
        assert r["oh"] + r["caoh"] - 2 * r["al"] == pytest.approx(naoh, abs=1e-8)        # OH balance


def test_high_order_mass_action_in_mean_mode_is_unbiased():
    """A 15-reactant precipitation with a few cells per site must still find K: this is why
    the uniform (mean) mode uses Nbar^nu (Poisson factorial moments), not (Nbar)_nu."""
    import numpy as np
    from hydratica.numpy_engine import _falling, _mean_power
    nbar = np.array([0.9, 1.3, 2.7])
    assert np.all(_falling(nbar, 4) == 0)                      # (Nbar)_4 vanishes below Nbar = 3
    assert np.all(_mean_power(nbar, 4) > 0)


@pytest.mark.skipif(not HAS_CPP, reason="C++ kernel not built (python -m hydratica.cpp.build)")
@pytest.mark.parametrize("naoh", [0.0, 5.0])
def test_lattice_equilibrium_matches_thermodynamics(naoh):
    sim, h, _ = run(naoh=naoh, n=12, t_end=600.0)
    nl, t = max(sim.n_liq, 1), h["t"]
    c = h["totals"][t >= t[-1] / 2].mean(axis=0) * sim.xi / nl
    ref = reference(298.15, naoh)
    for key, idx in KEYS:
        assert c[idx] == pytest.approx(ref[key], abs=0.05)
    assert sim.overdraft == 0
