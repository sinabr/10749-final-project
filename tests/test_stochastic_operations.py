"""Tests of the operations, piecewise FSP references and timeline runs."""
import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
from scipy.stats import chisquare

from stochsim.science.stochastic import (Add, Aliquot, Dilute, Ensemble, Event, Network, Reaction, Read,
                                        SetCondition, StateSpace, Thin, Timeline, Transfer, backward,
                                        forward, run)

# A small two-species network whose dynamics are easy to keep inside the caps.
NET = Network(("X", "Y"), (
    Reaction("make", {"X": 1}, {"X": 1, "Y": 1}, "k"),
    Reaction("decay", {"Y": 1}, {}, "d"),
    Reaction("pair", {"Y": 2}, {"Y": 1}, "c"),  # bimolecular: slows when diluted
), {"warm": {"k": 1.0, "d": 0.2, "c": 0.05}, "cold": {"k": 0.2, "d": 0.05, "c": 0.01}})


def three_vessel_space(caps_y=14, absorbing=None):
    return StateSpace(NET, [[3, caps_y]]*3, valid=lambda s: s[:, :, 0].sum(1) <= 3, absorbing=absorbing)


START = np.array([[3, 4], [0, 1], [0, 0]])

OPERATIONS = [
    Add(1, "Y", count=2),
    Add(0, "Y", mean=1.5),
    Thin(0, 0.4),
    Transfer(0, 1, 0.3),
    Aliquot(0, (1, 2), (0.25, 0.5)),
    Read(0, "Y", threshold=4),
    Read(0, "Y", threshold=2, above=False),
    Dilute(1, 2.0),
    SetCondition(2, "cold"),
]


def exact_and_sampled(space, operation, x0, n=60000, seed=0):
    p = operation.forward(space, space.point_mass(x0))
    ens = Ensemble.replicate(x0, n)
    absorbed = operation.apply(NET, ens, np.arange(n), np.random.default_rng(seed))
    dest = space.destination(ens.x)
    dest[absorbed] = space.target_sink
    return p, np.bincount(dest, minlength=space.size + 2), ens


@pytest.mark.parametrize("operation", OPERATIONS, ids=lambda op: repr(op))
def test_sampled_operation_matches_its_exact_map(operation):
    space = three_vessel_space()
    p, counts, _ = exact_and_sampled(space, operation, START)
    assert abs(p.sum() - 1) < 1e-12
    cells = p > 0
    assert counts[~cells].sum() == 0, "sampling reached a state the exact map gives zero probability"
    if cells.sum() == 1:  # deterministic outcome: every particle must land there
        assert counts[cells][0] == counts.sum()
        return
    expected = p[cells]*counts.sum()
    big = expected >= 5
    observed = np.append(counts[cells][big], counts[cells][~big].sum())
    expected = np.append(expected[big], expected[~big].sum())
    keep = expected > 0
    assert chisquare(observed[keep], expected[keep]).pvalue > 1e-4


@pytest.mark.parametrize("operation", OPERATIONS, ids=lambda op: repr(op))
@pytest.mark.parametrize("outside", [0.0, 1.0])
def test_backward_map_is_the_exact_adjoint(operation, outside):
    space = three_vessel_space(caps_y=6)
    rng = np.random.default_rng(1)
    p = np.zeros(space.size + 2)
    p[:space.size] = rng.random(space.size)
    p /= p.sum()
    q = rng.random(space.size + 2)
    q[space.target_sink], q[space.overflow_sink] = 1.0, outside
    lhs = operation.forward(space, p) @ q
    rhs = p @ operation.backward(space, q, outside)
    assert lhs == pytest.approx(rhs, rel=1e-12, abs=1e-14)


@pytest.mark.parametrize("operation", [Transfer(0, 1, 0.35), Aliquot(0, (1, 2), (0.2, 0.3))])
def test_transfers_conserve_molecules_and_volume(operation):
    ens = Ensemble.replicate(START, 5000, volume=[2.0, 0.5, 0.0])
    before = ens.x.sum(axis=1).copy()
    operation.apply(NET, ens, np.arange(len(ens)), np.random.default_rng(2))
    assert np.array_equal(ens.x.sum(axis=1), before)
    assert np.allclose(ens.volume.sum(axis=1), 2.5)
    assert np.all(ens.x >= 0)
    # With caps wide enough, the exact map loses no probability to truncation.
    space = three_vessel_space(caps_y=12)
    p = operation.forward(space, space.point_mass(START))
    assert p[space.overflow_sink] == 0 and abs(p.sum() - 1) < 1e-12


def test_configuration_changes():
    cond = np.array([0, 0, 0])
    vol = np.array([2.0, 1.0, 0.0])
    assert Dilute(1, 3.0).configure(NET, cond, vol)[1].tolist() == [2.0, 3.0, 0.0]
    assert SetCondition(2, "cold").configure(NET, cond, vol)[0].tolist() == [0, 0, 1]
    assert Aliquot(0, (1, 2), (0.25, 0.5)).configure(NET, cond, vol)[1].tolist() == [0.5, 1.5, 1.0]
    assert Thin(0, 0.25).configure(NET, cond, vol)[1].tolist() == [0.5, 1.0, 0.0]
    assert Add(2, "Y", count=1, volume=0.5).configure(NET, cond, vol)[1].tolist() == [2.0, 1.0, 0.5]
    assert cond.tolist() == [0, 0, 0] and vol.tolist() == [2.0, 1.0, 0.0]  # inputs untouched


def test_invalid_operations_are_rejected():
    with pytest.raises(ValueError):
        Aliquot(0, (1, 2), (0.7, 0.5))
    with pytest.raises(ValueError):
        Transfer(0, 0, 0.5)
    with pytest.raises(ValueError):
        Add(0, "Y", count=1, mean=2.0)
    with pytest.raises(ValueError):
        Thin(0, 1.5)
    # Thinning templates breaks an equality-based validity rule: refuse, don't hide it.
    strict = StateSpace(NET, [[3, 4]], valid=lambda s: s[:, 0, 0] == 3)
    with pytest.raises(ValueError, match="valid"):
        Thin(0, 0.5).forward(strict, strict.point_mass([[3, 1]]))


EMPTY_WELLS = [1.0, 0.0, 0.0]  # master mix in vessel 0, wells start empty

PROCEDURE = Timeline((
    Event(0.0, Aliquot(0, (1, 2), (0.3, 0.3))),
    Event(1.0, SetCondition(1, "cold")),
    Event(1.5, Dilute(2, 2.0)),
    Event(2.0, Add(2, "Y", mean=1.0)),
    Event(2.5, Read(1, "Y", threshold=4)),
    Event(3.0, Read(2, "Y", threshold=5)),
), horizon=3.0)


def test_backward_committor_matches_forward_probability_and_bounds():
    space = three_vessel_space(caps_y=14)
    x0 = np.array([[3, 0], [0, 0], [0, 0]])
    fwd = forward(space, PROCEDURE, x0, condition="warm", volume=EMPTY_WELLS)
    i0 = space.destination(x0[None])[0]
    lower = backward(space, PROCEDURE, condition="warm", volume=EMPTY_WELLS, outside=0.0)
    upper = backward(space, PROCEDURE, condition="warm", volume=EMPTY_WELLS, outside=1.0)
    assert lower.initial[i0] == pytest.approx(fwd["probability"], abs=1e-12)
    assert upper.initial[i0] == pytest.approx(fwd["probability"] + fwd["overflow"], abs=1e-12)
    assert fwd["mass_error"] < 1e-12
    # A larger truncation stays within the reported bound.
    wider = forward(three_vessel_space(caps_y=20), PROCEDURE, x0, condition="warm", volume=EMPTY_WELLS)
    assert fwd["probability"] - 1e-12 <= wider["probability"] <= fwd["probability"] + fwd["overflow"] + 1e-12
    # The committor field hits its stored segment ends, and each event's
    # backward map links the start of segment k to the end of segment k-1.
    for k in range(len(PROCEDURE) + 1):
        start, end = PROCEDURE.segment_bounds(k)
        assert lower.at(k, end) == pytest.approx(lower.ends[k], abs=1e-14)
        if k > 0:
            linked = PROCEDURE.events[k - 1].operation.backward(space, lower.at(k, start), 0.0)
            assert linked == pytest.approx(lower.ends[k - 1], abs=1e-12)
    mid = lower.at(4, 2.25)
    assert np.all(mid[:space.size] >= -1e-12) and np.all(mid[:space.size] <= 1 + 1e-12)
    with pytest.raises(ValueError):
        lower.at(4, 2.75)


def test_timeline_monte_carlo_matches_the_exact_reference():
    space = three_vessel_space(caps_y=20)
    x0 = np.array([[3, 0], [0, 0], [0, 0]])
    truth = forward(space, PROCEDURE, x0, condition="warm", volume=EMPTY_WELLS)
    assert truth["overflow"] < 1e-6
    ens = Ensemble.replicate(x0, 80000, volume=EMPTY_WELLS)
    stopped, hit, reactions = run(NET, ens, PROCEDURE, np.random.default_rng(4))
    p = truth["probability"]
    assert abs(hit.mean() - p) < 4*np.sqrt(p*(1 - p)/len(hit))
    assert not stopped.any() and reactions > 0
    assert np.all(ens.cursor[~hit] == len(PROCEDURE)) and np.all(ens.t[~hit] == 3.0)
    assert np.all(ens.cursor[hit] >= 5)  # absorbed at one of the two reads


def test_run_can_pause_and_resume_and_honours_stop_rules():
    x0 = np.array([[3, 0], [0, 0], [0, 0]])
    rng = np.random.default_rng(7)
    ens = Ensemble.replicate(x0, 500, volume=[1.0, 0.0, 0.0])
    _, _, _ = run(NET, ens, PROCEDURE, rng, until=1.5)
    assert np.all(ens.t == 1.5) and np.all(ens.cursor == 3)  # events at t <= 1.5 applied
    assert np.allclose(ens.volume[:, 2], 0.6)  # aliquot 0.3, then diluted 2x
    stopped, hit, _ = run(NET, ens, PROCEDURE, rng, stop=lambda e, i: e.x[i, 1, 1] >= 3)
    assert np.all(ens.x[stopped, 1, 1] >= 3) and not np.any(stopped & hit)
    finished = ~stopped & ~hit
    assert np.all(ens.t[finished] == 3.0) and np.all(ens.cursor[finished] == len(PROCEDURE))
    assert np.all(ens.t[stopped] <= 3.0)
