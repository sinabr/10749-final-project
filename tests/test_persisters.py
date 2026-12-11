"""Tests of the thinning and conversion operations, the persister model and the exact branching reference."""
import math

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
from scipy.stats import chisquare

from stochsim.science.stochastic import (Convert, Ensemble, Event, Network, Reaction, Read, StateSpace, Thin,
                                        Timeline, backward, forward, run)
from stochsim.science.stochastic.branching import BranchingReference
from stochsim.science.stochastic.persisters import BALABAN_RATES, PersisterProtocol, persister_network

NET = persister_network()


# Operations: sampled vs exact, and exact adjoints

OPS = [Thin(0, 0.3, species=("P",)), Convert(0, "N", "P", 0.25), Read(0, ("N", "P"), threshold=3),
       Read(0, ("N", "P"), threshold=1, above=False)]


@pytest.mark.parametrize("op", OPS, ids=repr)
def test_new_operations_sample_their_exact_maps(op):
    space = StateSpace(NET, [[8, 8]])
    x0 = np.array([[4, 2]])
    p = op.forward(space, space.point_mass(x0))
    ens = Ensemble.replicate(x0, 50000)
    absorbed = op.apply(NET, ens, np.arange(len(ens)), np.random.default_rng(3))
    dest = space.destination(ens.x)
    dest[absorbed] = space.target_sink
    counts = np.bincount(dest, minlength=space.size + 2)
    cells = p > 0
    assert counts[~cells].sum() == 0
    if cells.sum() == 1:
        assert counts[cells][0] == len(ens)
        return
    expected = p[cells]*len(ens)
    assert chisquare(counts[cells], expected).pvalue > 1e-4


@pytest.mark.parametrize("op", OPS, ids=repr)
def test_new_operations_have_exact_adjoints(op):
    space = StateSpace(NET, [[6, 6]])
    rng = np.random.default_rng(5)
    p = np.zeros(space.size + 2)
    p[:space.size] = rng.random(space.size)
    p /= p.sum()
    for outside in (0.0, 1.0):
        q = rng.random(space.size + 2)
        q[space.target_sink], q[space.overflow_sink] = 1.0, outside
        assert op.forward(space, p) @ q == pytest.approx(p @ op.backward(space, q, outside), rel=1e-12)


def test_species_subset_thin_and_convert_conserve_what_they_should():
    ens = Ensemble.replicate([[50, 20]], 2000, volume=2.0)
    Thin(0, 0.5, species=("P",)).apply(NET, ens, np.arange(2000), np.random.default_rng(1))
    assert np.all(ens.x[:, 0, 0] == 50) and np.all(ens.volume == 2.0)
    before = ens.x.sum(axis=2).copy()
    Convert(0, "N", "P", 0.3).apply(NET, ens, np.arange(2000), np.random.default_rng(2))
    assert np.array_equal(ens.x.sum(axis=2), before)


# Branching reference

SMALL = PersisterProtocol(drug_at=0.5, wash_at=3.0, plate_at=3.5, inoculum=5, persister_fraction=0.2,
                          plate_fraction=0.5)


def test_branching_committor_equals_fsp_everywhere_on_small_inocula():
    ref = SMALL.reference()
    space = SMALL.space(n_cap=80, p_cap=25)
    fsp = backward(space, SMALL.timeline(), condition="growth")
    fwd = forward(space, SMALL.timeline(), SMALL.initial_state(), condition="growth")
    assert fwd["overflow"] < 1e-12
    assert ref.probability([5, 0]) == pytest.approx(fwd["probability"], abs=1e-12)
    states = np.array([[[n, p]] for n in range(8) for p in range(5)])
    timeline = SMALL.timeline()
    for k in range(len(timeline) + 1):
        start, end = timeline.segment_bounds(k)
        for t in np.unique([start, 0.5*(start + end), end]):
            assert ref.committor(states, k, t) == pytest.approx(fsp.value(states, k, t), abs=1e-11)


def test_poisson_inoculum_matches_fsp():
    protocol = PersisterProtocol(drug_at=0.2, wash_at=2.0, plate_at=2.0, inoculum_mean=3.0,
                                 persister_fraction=0.3)
    space = protocol.space(n_cap=60, p_cap=20)
    fwd = forward(space, protocol.timeline(), protocol.initial_state(), condition="growth")
    assert fwd["overflow"] < 1e-10
    assert protocol.probability() == pytest.approx(fwd["probability"], abs=1e-10)


def test_rare_probabilities_keep_relative_accuracy():
    # Pure death for time T, no switching: P(any survivor) = 1 - (1 - exp(-dT))**n.
    rates = {"growth": {k: 0.0 for k in BALABAN_RATES["growth"]},
             "drug": dict({k: 0.0 for k in BALABAN_RATES["growth"]}, die_n=2.0)}
    protocol = PersisterProtocol(drug_at=0.0, wash_at=15.0, plate_at=15.0, inoculum=1000,
                                 persister_fraction=0.0, rates=rates)
    truth = -math.expm1(1000*math.log1p(-math.exp(-30.0)))
    assert truth < 1e-9
    assert protocol.probability() == pytest.approx(truth, rel=1e-8)


def test_branching_reference_agrees_with_monte_carlo_at_scale():
    protocol = PersisterProtocol(drug_at=0.0, wash_at=8.0, plate_at=8.0, inoculum=2000, persister_fraction=1e-3)
    p = protocol.probability()
    ens = Ensemble.replicate(protocol.initial_state(), 4000)
    _, hit, _ = run(protocol.network, ens, protocol.timeline(), np.random.default_rng(1))
    assert abs(hit.mean() - p) < 4*np.sqrt(p*(1 - p)/len(hit))


def test_exposure_length_spans_many_orders_of_magnitude():
    probabilities = [PersisterProtocol(drug_at=1.0, wash_at=1.0 + T, plate_at=1.0 + T, inoculum=10**6,
                                       persister_fraction=1e-5).probability() for T in (10, 40, 80)]
    assert probabilities[0] > 0.5 > 1e-2 > probabilities[1] > 1e-5 > probabilities[2] > 1e-9


def test_branching_score_matches_committor_per_particle():
    ref = SMALL.reference()
    ens = Ensemble.replicate([[3, 1]], 4)
    ens.x[:, 0, 0] = [0, 1, 4, 7]
    ens.t[:] = [0.6, 1.0, 2.0, 2.9]
    ens.cursor[:] = 2
    expected = [ref.committor(ens.x[i, 0][None], 2, ens.t[i])[0] for i in range(4)]
    assert ref(ens, np.arange(4)) == pytest.approx(expected, rel=1e-12)


def test_branching_reference_refuses_what_it_cannot_solve():
    pair = Network(("A",), (Reaction("pair", {"A": 2}, {}, "k"),), {"c": {"k": 1.0}})
    with pytest.raises(ValueError, match="first order"):
        BranchingReference(pair, Timeline((), 1.0), condition="c")
    with pytest.raises(ValueError, match="threshold 1"):
        BranchingReference(NET, Timeline((Event(1.0, Read(0, ("N", "P"), threshold=2)),), 1.0),
                           condition="growth")
    with pytest.raises(ValueError):
        PersisterProtocol(drug_at=2.0, wash_at=1.0, plate_at=3.0, inoculum=5)
