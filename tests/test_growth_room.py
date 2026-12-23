"""E3c: growth limited by room (numpy_engine.py / core.hpp), NumPy against C++.

  * a growth site without room of its own delivers its precipitation to the neighbouring site that is
    not full and has the most room, whether or not that site already holds the phase: a nucleus in a
    full surface site grows into the pore space above it and never into its nearly full lateral
    neighbours.  (With only EMPTY neighbours eligible, as in Bullard 2007, the nucleus handed one cell
    to each of them once the site above had received its first cell, and every one of them became a
    full-rate growth site: a layer one cell thick over the whole surface within minutes.);
  * a site never receives more than it can hold; what nobody can hold is not executed and its
    reactants stay in solution (nothing is lost, nothing is overdrawn).
"""
import numpy as np
import pytest

from hydratica.chemistry import Solute, Phase, Reaction, PREC
from hydratica.simulation import Simulation, HAS_CPP

LAM, XI = 1e-6, 0.5
VM = 1e-4                                   # Nfull = 20000 cells per site
ENGINES = ["numpy"] + (["cpp"] if HAS_CPP else [])
X, P, S = 0, 1, 0                           # solute X; phases P (product) and S (substrate)
FULL = int(round(1.0 / (XI * VM)))


def system(engine, shape, mix="mean", c=200.0, k=1e-5, tau=1.0, p_max=1e6):
    """X -> P (ideal activities, no equilibrium constant in play) in the given lattice; everything
    else is laid out by the caller.  c = 200 mol m^-3: about 2000 events per site and second."""
    rx = [Reaction(PREC, {X: 1}, {}, P, k298=k, K298=1.0, name="P")]
    sim = Simulation(LAM, *shape, [Solute("X", 1)], [Phase("P", VM), Phase("S", VM)], rx, XI, mix_style=mix,
                     p_max=p_max, activity="ideal", seed=1, engine=engine, tau_max=tau)
    return sim


def surface(engine):
    """5 x 5 x 3 lattice, periodic in x and y: z = 0 full of S; z = 1 S with 15 cells missing (room
    for exactly 15 cells of P); z = 2 pore space, whose upper neighbours through the periodic z are
    the full sites of z = 0.  One nucleus of P at (2, 2, 1), where S is one cell short: the site is
    then exactly full."""
    sim = system(engine, (5, 5, 3))
    Np = np.zeros((2, sim.ns))
    v = Np.reshape(2, 5, 5, 3)
    v[S, :, :, 0] = FULL
    v[S, :, :, 1] = FULL - 15
    v[S, 2, 2, 1] = FULL - 1
    v[P, 2, 2, 1] = 1.0
    sim.Np = Np
    sim.set_concentration(X, 200.0)
    return sim


@pytest.mark.parametrize("engine", ENGINES)
def test_a_nucleus_in_a_full_surface_site_grows_into_the_pore_space_above_it(engine):
    sim = surface(engine)
    x0 = float(sim.Ns.sum())
    for _ in range(4):
        sim.run(sim.t + 1.0)
    v = sim.Np.reshape(2, 5, 5, 3)
    above = float(v[P, 2, 2, 2])
    assert above > 2000.0                                     # several thousand events in four steps (2000 per site and step)
    assert float(v[P].sum()) == pytest.approx(above + 1.0, abs=1e-9)   # all of it in one place: the nucleus (1) and the site above it
    assert max(float(v[P, 1, 2, 1]), float(v[P, 3, 2, 1]), float(v[P, 2, 1, 1]), float(v[P, 2, 3, 1])) == 0.0   # the lateral
    assert float(v[P, :, :, 2].sum()) == pytest.approx(above, abs=1e-9)   # neighbours have room for 15 cells: never used
    assert x0 - float(sim.Ns.sum()) == pytest.approx(float(v[P].sum()) - 1.0, abs=1e-9)     # exact balance
    assert sim.lost_solid == 0 and sim.overdraft == 0 and sim.nucleation_events == 0
    fill = sum(sim.Np[p] / sim.Nfull[p] for p in range(2))
    assert fill.max() <= 1.0 + 1e-9                           # nobody overfilled


def pocket(engine, room=10, nb_room=2, **kw):
    """3^3 lattice, periodic, everything full of S but three sites: the centre, which holds P with
    room for `room` cells; its neighbour +x, which holds S short of `nb_room` cells of P (so that the
    centre is at the interface: a solid site with no neighbour that is not full is not one and never
    grows); and the corner (0, 0, 0), pore space next to neither, so that the solution is never left
    without a site (with none left, layout() discards it).  Between them the centre and its neighbour
    have room for room + nb_room cells."""
    sim = system(engine, (3, 3, 3), **kw)
    Np = np.zeros((2, sim.ns))
    Np[S] = FULL
    centre, side = 13, 14                                  # (1, 1, 1) and (2, 1, 1); the corner is site 0
    Np[S, centre] = 0.0
    Np[P, centre] = FULL - room
    Np[S, side] = FULL - nb_room
    Np[S, 0] = 0.0
    sim.Np = Np
    sim.set_concentration(X, 200.0)
    return sim, centre, side


@pytest.mark.parametrize("engine", ENGINES)
def test_a_site_never_receives_more_than_it_can_hold_and_the_rest_stays_in_solution(engine):
    """However much the solution demands (thousands of events), only what fits takes place: the room
    of the centre, then that of its neighbour; X keeps the rest.  Both full, they are no longer growth
    sites and nothing more happens."""
    sim, c, side = pocket(engine)
    x0 = float(sim.Ns.sum())
    assert x0 > 100.0
    sim.run(1.0)
    assert sim.Np[P, c] == float(FULL)
    sim.run(2.0)
    assert sim.Np[P, c] == float(FULL) and sim.Np[P, side] == 2.0
    assert x0 - float(sim.Ns.sum()) == pytest.approx(12.0, abs=1e-9)
    fill = sum(sim.Np[p] / sim.Nfull[p] for p in range(2))
    assert fill.max() <= 1.0 + 1e-9
    sim.run(3.0)
    assert float(sim.Ns.sum()) == pytest.approx(x0 - 12.0, abs=1e-9)
    assert sim.lost_solid == 0 and sim.overdraft == 0


@pytest.mark.parametrize("engine", ENGINES)
def test_per_site_precipitation_is_limited_by_the_room_of_the_site_too(engine):
    """Per-site mode: a draw of several events in one step at a site with room for one is cut to one;
    while more than one event per site and step is demanded the step is replayed shorter."""
    sim, c, side = pocket(engine, room=1, nb_room=1, mix="multinomial", p_max=2.0, tau=1.0)
    x0 = float(sim.Ns.sum())
    sim.run(0.5)
    assert sim.Np[P, c] == float(FULL) and sim.Np[P, side] == 1.0   # one event each: all the room there was
    assert x0 - float(sim.Ns.sum()) == pytest.approx(2.0, abs=1e-9)
    assert sim.lost_solid == 0 and sim.overdraft == 0
