"""E3c: the C3S parameter set of Bullard et al. 2018 (JACS 101:1453) -- C-S-H as an ideal solid solution
with a cubic growth law, CH nucleating on C-S-H -- on the lattice, NumPy against C++.

The engine pieces it needs (numpy_engine.py / core.hpp):
  * chemistry.Growth on the PREC reactions of the end members: one net rate k A (beta_Tot - 1)^power over
    every site that holds any end member (a site counts once), split by beta_k / beta_Tot, a signed
    rate (dissolution below beta_Tot = 1);
  * the end members are integrated as ONE group, whatever their individual limiting reactants;
  * a regression: in the sub-stepped branch every channel gets its SHARE of the consumption of the
    limiting reactant (each used to be credited with all of it as soon as two channels had a demand);
  * Simulation(nuc_tau=True): in uniform mode the nucleation propensities bound tau as well;
  * the published parameter set end to end on a small lattice: the two engines agree and the element
    balances close.
"""
import math

import numpy as np
import pytest

from hydratica.chemistry import (Solute, Phase, Reaction, PREC, DISS, reverse, from_molL_scale,
                                  dissolution_precipitation, solid_solution, cnt_nucleation, Nucleation)
from hydratica.simulation import Simulation, HAS_CPP

LAM, XI = 1e-6, 0.5
VM_A, VM_B = 1e-4, 2e-4                  # Nfull = 20000 and 10000 cells per site
ENGINES = ["numpy"] + (["cpp"] if HAS_CPP else [])
CA, SI, OH = 0, 1, 2


def lnk_of(q, beta, dnu):
    """lnK on the mol/L scale that makes Q / K = beta for an activity product q on the mol m^-3 scale."""
    return math.log(q / beta / 1000.0 ** dnu)


def ss_system(engine, ca=200.0, si=20.0, oh=400.0, k=4e-7, beta=(2.0, 4.0), tau=0.02, both=True):
    """End members A (2Ca + 3Si + OH) and B (5Ca + 3Si + 7OH) in an 8^3 box, ideal activities, saturated
    beta = (beta_A, beta_B); Si is the limiting reactant of both, Ca and OH are in large excess so that
    their co-variation with Si is negligible and the analytic expectation holds.  4 sites hold A only,
    4 B only, 4 both: 12 growth sites.  No other reaction, tau_max = tau: one step."""
    q_a, q_b = ca ** 2 * si ** 3 * oh, ca ** 5 * si ** 3 * oh ** 7
    rx = solid_solution([(0, {CA: 2, SI: 3, OH: 1}, lnk_of(q_a, beta[0], 6), "A"),
                         (1, {CA: 5, SI: 3, OH: 7}, lnk_of(q_b, beta[1], 15), "B")], k, 3, first=0)
    sim = Simulation(LAM, 8, 8, 8, [Solute("Ca", 2), Solute("Si", -1), Solute("OH", -1)],
                     [Phase("A", VM_A), Phase("B", VM_B)], rx, XI, mix_style="mean", p_max=1e6, activity="ideal",
                     seed=1, engine=engine, tau_max=tau)
    Np = np.zeros((2, sim.ns))
    a_only = [x + 0 * 8 for x in (0, 2, 4, 6)]             # (x, 0, 0)
    b_only = [x + 0 * 8 for x in (1, 3, 5, 7)]
    ab = [x + 1 * 8 for x in (0, 2, 4, 6)] if both else []  # (x, 1, 0)
    Np[0, a_only + ab] = 200.0
    Np[1, b_only + ab] = 200.0
    sim.Np = Np
    for s, c in ((CA, ca), (SI, si), (OH, oh)):
        sim.set_concentration(s, c)
    return sim, dict(a_only=a_only, b_only=b_only, both=ab)


def expected(k, beta, n_sites, tau):
    kappa = k / (XI * LAM)
    bt = sum(beta)
    total = kappa * (bt - 1.0) ** 3 * n_sites * tau
    return [total * b / bt for b in beta]


@pytest.mark.parametrize("engine", ENGINES)
def test_solid_solution_grows_by_the_cubic_law_over_all_its_sites_with_the_favoured_shares(engine):
    sim, lay = ss_system(engine)                               # one step of 0.02 s
    n0 = sim.Np.sum(axis=1)
    sim.run(0.02)
    got = sim.Np.sum(axis=1) - n0
    exp = expected(4e-7, (2.0, 4.0), 12, 0.02)                 # 12 sites: a site with both end members counts once
    assert got == pytest.approx(exp, abs=1.0)                  # (8 and 16 events; Si consumed 0.35 %: -1.2 %)
    assert sim.nsteps == 1 and sim.overdraft == 0 and sim.lost_solid == 0
    # the end members grow on each other's sites (one growth-site set), not only where they are themselves
    Np = sim.Np
    assert (Np[0, lay["b_only"]] > 0).any() and (Np[1, lay["a_only"]] > 0).any()   # (8 A events over 12 sites)
    # stoichiometry: exact (integer events)
    tot = sim.Ns.sum(axis=1)
    c0 = np.array([200.0, 20.0, 400.0]) / XI * sim.n_liq
    assert c0[CA] - tot[CA] == pytest.approx(2 * got[0] + 5 * got[1], abs=1e-6)
    assert c0[SI] - tot[SI] == pytest.approx(3 * (got[0] + got[1]), abs=1e-6)
    assert c0[OH] - tot[OH] == pytest.approx(got[0] + 7 * got[1], abs=1e-6)


@pytest.mark.parametrize("engine", ENGINES)
def test_without_shared_sites_the_area_is_the_number_of_sites_holding_end_members(engine):
    """The same with no site holding both end members: 8 growth sites, the same rate per site."""
    sim, _ = ss_system(engine, both=False)
    n0 = sim.Np.sum(axis=1)
    sim.run(0.02)
    got = sim.Np.sum(axis=1) - n0
    assert got == pytest.approx(expected(4e-7, (2.0, 4.0), 8, 0.02), abs=1.0)


@pytest.mark.parametrize("engine", ENGINES)
def test_a_solid_solution_below_saturation_dissolves_as_a_net_rate(engine):
    sim, _ = ss_system(engine, tau=10.0, beta=(0.2, 0.3))
    n0 = sim.Np.sum(axis=1)
    sim.run(10.0)
    got = sim.Np.sum(axis=1) - n0
    exp = expected(4e-7, (0.2, 0.3), 12, 10.0)                # negative: -28 and -43 events
    assert got[0] == pytest.approx(exp[0], abs=6.0) and got[1] == pytest.approx(exp[1], abs=6.0)
    assert (got < 0).all() and sim.overdraft == 0
    tot = sim.Ns.sum(axis=1)
    c0 = np.array([200.0, 20.0, 400.0]) / XI * sim.n_liq
    assert tot[CA] - c0[CA] == pytest.approx(-(2 * got[0] + 5 * got[1]), abs=1e-6)      # released, exact
    assert tot[SI] - c0[SI] == pytest.approx(-3 * (got[0] + got[1]), abs=1e-6)


@pytest.mark.parametrize("engine", ENGINES)
def test_solid_solution_members_form_one_group_whatever_their_limiting_reactant(engine):
    """As much Ca as Si: A (2 Ca per 3 Si) is limited by Si, B (5 Ca per 3 Si) by Ca.  They are still
    integrated together: the balance of every component closes exactly and the rarer reactant of the
    pair with the larger demand is never overdrawn."""
    sim, _ = ss_system(engine, ca=20.0, si=20.0, oh=400.0)
    n0 = sim.Np.sum(axis=1)
    sim.run(0.02)
    got = sim.Np.sum(axis=1) - n0
    assert got.sum() > 0 and sim.overdraft == 0
    tot = sim.Ns.sum(axis=1)
    c0 = np.array([20.0, 20.0, 400.0]) / XI * sim.n_liq
    assert c0[CA] - tot[CA] == pytest.approx(2 * got[0] + 5 * got[1], abs=1e-6)
    assert c0[SI] - tot[SI] == pytest.approx(3 * (got[0] + got[1]), abs=1e-6)
    assert c0[OH] - tot[OH] == pytest.approx(got[0] + 7 * got[1], abs=1e-6)
    assert (tot >= -1e-9).all()


# ------------------------------------------------------------------ regression: shares of the consumption
def two_channels(engine):
    """P <- X + Y and Q <- X + 2Y, both seeded at 4 sites; Y is the limiting reactant of both and the
    demand is not first order in it (X is consumed with Y: d ln P / d ln g = 1.5), so the group takes the
    SDIRK branch.  Rates per site: P 1/s, Q 2/s at the start (ideal activities: rho = k / (xi lam) a_X a_Y
    and k / (xi lam) a_X a_Y^2 with a_X = 200, a_Y = 100 mol m^-3); over 20 s: 80 and 160 events, 0.4 % of Y."""
    solutes = [Solute("X", 1), Solute("Y", -1)]
    phases = [Phase("P", VM_A), Phase("Q", VM_B)]
    rx = [Reaction(PREC, {0: 1, 1: 1}, {}, 0, k298=2.5e-11, K298=1.0, name="P"),
          Reaction(PREC, {0: 1, 1: 2}, {}, 1, k298=5e-13, K298=1.0, name="Q")]
    sim = Simulation(LAM, 8, 8, 8, solutes, phases, rx, XI, mix_style="mean", p_max=1e9, activity="ideal",
                     seed=1, engine=engine, tau_max=20.0)
    Np = np.zeros((2, sim.ns))
    Np[0, :4] = 200.0
    Np[1, 4:8] = 200.0
    sim.Np = Np
    sim.set_concentration(0, 200.0)
    sim.set_concentration(1, 100.0)
    return sim


@pytest.mark.parametrize("engine", ENGINES)
def test_each_channel_of_a_group_gets_its_share_of_the_consumed_reactant(engine):
    sim = two_channels(engine)
    n0 = sim.Np.sum(axis=1)
    sim.run(20.0)
    got = sim.Np.sum(axis=1) - n0
    assert got == pytest.approx([80.0, 160.0], abs=2.0)         # the rates are in the ratio 2 (all of it to each
    assert sim.nsteps == 1 and sim.overdraft == 0                # channel used to give 0.5 and an overdraft)
    tot = sim.Ns.sum(axis=1)
    c0 = np.array([200.0, 100.0]) / XI * sim.n_liq
    assert c0[0] - tot[0] == pytest.approx(got[0] + got[1], abs=1e-6)
    assert c0[1] - tot[1] == pytest.approx(got[0] + 2 * got[1], abs=1e-6)


# ------------------------------------------------------------------ nucleation
def ch_on_csh(engine):
    """A full layer of C3S (x = 1), a full layer of the C-S-H end member A (x = 5), a CH solution that is
    strongly supersaturated; CH nucleates heterogeneously on C-S-H with no barrier: every liquid site next
    to the A layer gets a nucleus in one step, no site next to C3S alone."""
    k_ch = 1e-6
    ch_d, ch_p = dissolution_precipitation(3, {CA: 1, OH: 2}, k_ch, 0.0, from_molL_scale(1e-4, 2), 0.0, "CH")
    ch_p.nuc = Nucleation(k0=1e12, W_tilde=0.0, mode="hetero", phases=(1, 2), p_nuc=1.0)
    rx = [Reaction(DISS, {}, {CA: 3, SI: 1, OH: 5}, 0, k298=0.0, name="C3S")] + \
         [Reaction(DISS, {}, {CA: 2, SI: 3, OH: 1}, 1, k298=0.0, name="A")] + \
         [Reaction(DISS, {}, {CA: 5, SI: 3, OH: 7}, 2, k298=0.0, name="B")] + [ch_d, ch_p]
    sim = Simulation(LAM, 8, 8, 8, [Solute("Ca", 2), Solute("Si", -1), Solute("OH", -1)],
                     [Phase("C3S", VM_A), Phase("A", VM_A), Phase("B", VM_B), Phase("CH", VM_A)], rx, XI,
                     mix_style="mean", p_max=1e9, activity="ideal", seed=1, engine=engine, tau_max=1e-3)
    m = np.zeros((8, 8, 8), bool)
    m[1] = True
    sim.set_solids(0, m.ravel())
    m[:] = False
    m[5] = True
    sim.set_solids(1, m.ravel())
    sim.set_concentration(CA, 5.0)
    sim.set_concentration(OH, 10.0)
    return sim


@pytest.mark.parametrize("engine", ENGINES)
def test_ch_nucleates_on_c_s_h_only(engine):
    sim = ch_on_csh(engine)
    sim.run(1e-3)
    ch = sim.Np[3].reshape(8, 8, 8).sum(axis=(1, 2))
    assert ch[4] >= 62 and ch[6] >= 62 and ch[[0, 1, 3, 5, 7]].sum() == 0   # the two layers next to the C-S-H
    assert ch[2] == 0 and 124 <= ch.sum() <= 128 and 124 <= sim.nucleation_events <= 128   # layer (a few sites are
    # missed by chance: the nuclei consume 3 % of the Ca, which lowers the rate a little); nothing next to C3S alone


@pytest.mark.parametrize("engine", ENGINES)
def test_nuc_tau_bounds_the_step_by_the_nucleation_rate_in_uniform_mode(engine):
    """Homogeneous nucleation without a barrier at rho_nuc = 0.01 /s /site in a 6^3 box, 43 cells of the
    reactant in all.  Default: one step of tau_max, the nuclei capped at p_nuc of the sites.  nuc_tau:
    tau <= p_nuc / rho_nuc = 1 s, and the nucleation proceeds in time until the reactant is used up."""
    def run(nuc_tau):
        rx = [Reaction(PREC, {0: 1}, {}, 0, k298=1e-9, K298=1e-3, name="M")]
        rx[0].nuc = Nucleation(k0=0.1, W_tilde=0.0, mode="homo", p_nuc=0.01)
        sim = Simulation(LAM, 6, 6, 6, [Solute("S", 0)], [Phase("M", VM_A)], rx, XI, mix_style="mean", p_max=1e9,
                         activity="ideal", seed=1, engine=engine, tau_max=100.0, nuc_tau=nuc_tau)
        sim.set_concentration(0, 0.1)
        sim.run(100.0)
        return sim
    a, b = run(False), run(True)
    assert a.nsteps == 1 and a.nucleation_events <= 3
    assert 20 <= b.nsteps <= 101 and b.nucleation_events >= 25
    assert b.Ns.sum() == pytest.approx(0.0, abs=1.0) and b.overdraft == 0


# ------------------------------------------------------------------ validation
def test_growth_needs_uniform_mode_and_consistent_members():
    solutes, phases = [Solute("Ca", 2), Solute("Si", -1), Solute("OH", -1)], [Phase("A", VM_A), Phase("B", VM_B)]
    good = solid_solution([(0, {CA: 2, SI: 3, OH: 1}, -10.0, "A"), (1, {CA: 5, SI: 3, OH: 7}, -10.0, "B")], 1e-6, 3, first=0)
    bad = solid_solution([(0, {CA: 2, SI: 3, OH: 1}, -10.0, "A"), (1, {CA: 5, SI: 3, OH: 7}, -10.0, "B")], 1e-6, 3, first=1)
    with pytest.raises(ValueError, match="uniform mode only"):
        Simulation(LAM, 4, 4, 4, solutes, phases, good, XI, mix_style="multinomial", engine="numpy")
    with pytest.raises(ValueError, match="end members"):
        Simulation(LAM, 4, 4, 4, solutes, phases, bad, XI, mix_style="mean", engine="numpy")
    if HAS_CPP:
        with pytest.raises(ValueError, match="uniform mode only"):
            Simulation(LAM, 4, 4, 4, solutes, phases, good, XI, mix_style="multinomial", engine="cpp")
        with pytest.raises(ValueError, match="end members"):
            Simulation(LAM, 4, 4, 4, solutes, phases, bad, XI, mix_style="mean", engine="cpp")


# ------------------------------------------------------------------ the 2018 case itself
def mini(engine, seed=1):
    """The published parameter set on a small lattice: a 20 um^3 cluster on a one-layer bed in a
    12 x 12 x 10 box."""
    from hydratica import c3s_case_2018 as C
    shape = (12, 12, 10)
    frac = C.cluster(shape, diam=(3.0, 2.0, 1.5), centre=(6.0, 6.0, 4.5))
    sim, m = C.make(engine=engine, seed=seed, shape=shape, layers=1, frac=frac)
    return sim


def balance(C, h, k):
    """Element balances at sample k, in cells: Ca (3 per C3S, in Ca + CaOH + 2 A + 5 B + CH), Si, OH."""
    tot, sol = h["totals"][k], h["solid"][k]
    t0, s0 = h["totals"][0], h["solid"][0]
    d = s0[C.C3S] - sol[C.C3S]
    ca = (tot[C.CA] + tot[C.CAOH]) - (t0[C.CA] + t0[C.CAOH]) + 2 * sol[C.CSH_A] + 5 * sol[C.CSH_B] + sol[C.CH] - 3 * d
    si = (tot[C.H3] + tot[C.H2]) - (t0[C.H3] + t0[C.H2]) + 3 * sol[C.CSH_A] + 3 * sol[C.CSH_B] - d
    oh = (tot[C.OH] + tot[C.CAOH] + tot[C.H2]) - (t0[C.OH] + t0[C.CAOH] + t0[C.H2]) \
        + sol[C.CSH_A] + 7 * sol[C.CSH_B] + 2 * sol[C.CH] - 5 * d
    return np.array([ca, si, oh]), d


@pytest.mark.parametrize("engine", ENGINES)
def test_2018_case_small_lattice_balances_and_keeps_the_published_picture(engine):
    from hydratica import c3s_case_2018 as C
    sim = mini(engine)
    h = sim.run(90.0, sample_every=5)
    for k in range(len(h["t"])):
        err, d = balance(C, h, k)
        assert (np.abs(err) <= 1e-6 * d + 3.0).all(), (k, err, d)
    err, d = balance(C, h, -1)
    assert d > 0 and sim.overdraft == 0
    # the first minute: C5S3H12 (the end member that is by far the more supersaturated in a CH solution)
    # nucleates on the C3S; its growth pulls the total saturation back towards 1
    b = C.saturation(h["totals"][-1] * C.XI / max(h["n_liq"][-1], 1))
    assert b["B"] > 100.0 * b["A"]
    assert 1.0 < b["Tot"] < 60.0
    assert np.isfinite(h["totals"]).all()
    assert sim.nucleation_events >= 1


@pytest.mark.skipif(not HAS_CPP, reason="C++ kernel not built")
def test_2018_case_numpy_matches_cpp():
    """The two engines agree where the trajectory is deterministic (before the first nucleus: the
    dissolution transient) and afterwards on the growth of ONE C5S3H12 nucleus to within a few per
    cent: the same amount of C3S dissolved and of C-S-H formed, whether the nucleus sits in a pore
    site and grows in place or in a full bed site and grows into the pore site above it.  The
    saturation index differs more: it adjusts to the area of that one nucleus (one or two sites)."""
    from hydratica import c3s_case_2018 as C
    a, b = mini("numpy"), mini("cpp")
    ha, hb = a.run(5.0, sample_every=5), b.run(5.0, sample_every=5)      # the first nucleus comes at 7.2-7.9 s
    assert a.nucleation_events == 0 and b.nucleation_events == 0
    assert hb["solid"][-1, C.C3S] == pytest.approx(ha["solid"][-1, C.C3S], rel=0.01)
    ta, tb = ha["totals"][-1], hb["totals"][-1]
    for s in range(len(ta)):
        assert tb[s] == pytest.approx(ta[s], rel=0.03, abs=20.0)
    for t_end in (60.0, 120.0):
        ha, hb = a.run(t_end, sample_every=5), b.run(t_end, sample_every=5)
        assert a.nucleation_events == b.nucleation_events == 1      # one C5S3H12 nucleus: the first one drains the silicate
        assert hb["solid"][-1, C.C3S] == pytest.approx(ha["solid"][-1, C.C3S], rel=0.01)
        assert hb["solid"][-1, C.CSH_B] == pytest.approx(ha["solid"][-1, C.CSH_B], rel=0.04)
        assert hb["solid"][-1, C.CSH_A] == pytest.approx(ha["solid"][-1, C.CSH_A], abs=10.0)   # 0.5 % of the product
        assert 1 <= hb["sites"][-1, C.CSH_B] <= 15 and 1 <= ha["sites"][-1, C.CSH_B] <= 15   # one compact mass
        ta, tb = ha["totals"][-1], hb["totals"][-1]
        for s in range(len(ta)):
            assert tb[s] == pytest.approx(ta[s], rel=0.05, abs=20.0)
