"""Checkpoints: no-op events that let splitting re-evaluate time-dependent guides."""
import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")

from stochsim.science.stochastic import Checkpoint, Ensemble, Event, Read, StateSpace, Timeline, backward, forward
from stochsim.science.stochastic.branching import BranchingReference
from stochsim.science.stochastic.persisters import PersisterProtocol
from studies.rare_events.estimators import Problem, ams, monte_carlo
from studies.rare_events.scores import TimeLinearScore

PROTOCOL = PersisterProtocol(drug_at=0.5, wash_at=20.0, plate_at=20.0, inoculum=300, persister_fraction=2e-3)


def test_with_checkpoints_inserts_no_ops_between_events():
    timeline = PROTOCOL.timeline()
    marked = timeline.with_checkpoints(0.5)
    times = [e.time for e in marked.events]
    assert times == sorted(times) and marked.horizon == timeline.horizon
    added = [e for e in marked.events if isinstance(e.operation, Checkpoint)]
    assert len(added) == len(marked) - len(timeline) > 30
    assert all(0 < e.time < timeline.horizon for e in added)
    assert not any(e.time == 0.5 for e in added)  # the drug goes in at 0.5. No duplicate there
    original = [e for e in marked.events if not isinstance(e.operation, Checkpoint)]
    assert tuple(original) == timeline.events
    with pytest.raises(ValueError):
        timeline.with_checkpoints(0.0)


def test_checkpoints_change_no_probability():
    marked = PROTOCOL.timeline().with_checkpoints(0.25)
    x0 = PROTOCOL.initial_state()[0]
    plain = PROTOCOL.reference().probability(x0)
    checked = BranchingReference(PROTOCOL.network, marked, condition="growth").probability(x0)
    assert checked == pytest.approx(plain, rel=1e-10)
    small = PersisterProtocol(drug_at=0.5, wash_at=6.0, plate_at=6.0, inoculum=3, persister_fraction=0.2)
    space = small.space(n_cap=30, p_cap=12)
    a = forward(space, small.timeline(), small.initial_state(), condition="growth")["probability"]
    b = forward(space, small.timeline().with_checkpoints(1.0), small.initial_state(), condition="growth")["probability"]
    assert b == pytest.approx(a, rel=1e-12)


def test_checkpoints_are_where_scores_get_checked():
    # A guide of time alone only changes at checkpoints when nothing reacts.
    seen = []

    def score(ens, idx):
        seen.extend(ens.t[idx].tolist())
        return np.zeros(len(idx))

    from stochsim.science.stochastic import Network, Reaction, run
    inert = Network(("X",), (Reaction("decay", {"X": 1}, {}, "k"),), {"c": {"k": 0.0}})
    timeline = Timeline((Event(3.0, Read(0, "X", threshold=1)),), 3.0).with_checkpoints(1.0)
    run(inert, Ensemble.replicate([[1]], 1), timeline, np.random.default_rng(0), stop=score)
    assert {1.0, 2.0} <= set(seen)


def test_time_linear_score():
    net = PROTOCOL.network
    ens = Ensemble.replicate([[4, 2]], 3)
    ens.t[:] = [0.0, 1.0, 2.0]
    plain = TimeLinearScore(net, {"N": 1.0, "P": 3.0})
    assert plain(ens, np.arange(3)).tolist() == [10.0, 10.0, 10.0]
    timed = TimeLinearScore(net, {"N": 1.0, "P": 3.0}, rate=0.5)
    assert np.allclose(timed(ens, np.arange(3)), np.log(10.0) + 0.5*ens.t)
    dead = Ensemble.replicate([[0, 0]], 1)
    assert timed(dead, np.arange(1))[0] == -1e300


def test_ams_with_checkpoints_and_timed_score_is_unbiased():
    timeline = PROTOCOL.timeline().with_checkpoints(0.5)
    problem = Problem(PROTOCOL.network, timeline, PROTOCOL.initial_state(), condition="growth")
    truth = PROTOCOL.probability()
    score = TimeLinearScore(PROTOCOL.network, {"N": 0.01, "P": 1.0}, rate=0.2)
    values = np.array([ams(problem, 60, score, np.random.default_rng(700 + i), kill=0.1).value for i in range(40)])
    se = values.std(ddof=1)/np.sqrt(len(values))
    assert se > 0 and abs(values.mean() - truth) < 4*se
    mc = monte_carlo(problem, 20000, np.random.default_rng(5)).value
    assert abs(mc - truth) < 4*np.sqrt(truth/20000)
