"""Tests of the genetic switch (exclusive toggle switch) and its protocols."""
import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")

from stochsim.science.stochastic import Ensemble, advance, forward, run
from stochsim.science.stochastic.toggle import TOGGLE_RATES, ToggleProtocol, one_operator, toggle_network

# Faster, less stiff rates keep these tests quick. The defaults are checked separately.
FAST = {"base": {"make": 3.0, "decay": 0.1, "bind_a": 0.2, "unbind_a": 0.01, "bind_b": 0.2, "unbind_b": 0.01}}
FAST["induced"] = dict(FAST["base"], bind_a=0.002, unbind_a=1.0)


def test_operator_is_exclusive_and_proteins_are_conserved_by_binding():
    net = toggle_network(FAST)
    ens = Ensemble.replicate([30, 0, 0, 1, 0], 500)
    advance(net, ens, 200.0, np.random.default_rng(1))
    assert np.all(ens.x[:, 0, 2] + ens.x[:, 0, 3] + ens.x[:, 0, 4] == 1)
    assert one_operator(ens.x).all()


def test_switch_is_bistable():
    net = toggle_network(FAST)
    ens = Ensemble.replicate([30, 0, 0, 1, 0], 2000)
    advance(net, ens, 300.0, np.random.default_rng(2))
    difference = ens.x[:, 0, 0] - ens.x[:, 0, 1]
    assert np.mean(np.abs(difference) < 5) < 0.01  # almost nobody sits between the two states
    assert 0.0 < np.mean(difference < 0) < 0.2     # some, but few, flipped on their own


@pytest.mark.parametrize("protocol", [
    ToggleProtocol(read_at=200.0, threshold=15, rates=FAST),
    ToggleProtocol(pulse_at=10.0, pulse_end=20.0, read_at=120.0, threshold=10, rates=FAST),
], ids=["spontaneous", "pulsed"])
def test_monte_carlo_matches_fsp(protocol):
    space = protocol.space(80)
    exact = forward(space, protocol.timeline(), protocol.initial_state(), condition="base")
    assert exact["overflow"] < 1e-9
    p = exact["probability"]
    ens = Ensemble.replicate(protocol.initial_state(), 8000)
    _, hit, _ = run(protocol.network, ens, protocol.timeline(), np.random.default_rng(3))
    assert abs(hit.mean() - p) < 4*np.sqrt(p*(1 - p)/len(hit))


def test_longer_pulses_make_failure_rarer():
    values = [forward(ToggleProtocol(pulse_at=10.0, pulse_end=10.0 + d, read_at=120.0, threshold=10,
                                     rates=FAST).space(80),
                      ToggleProtocol(pulse_at=10.0, pulse_end=10.0 + d, read_at=120.0, threshold=10,
                                     rates=FAST).timeline(),
                      [[30, 0, 0, 1, 0]], condition="base")["probability"] for d in (5, 20, 45)]
    assert values[0] > values[1] > values[2]


def test_defaults_and_validation():
    protocol = ToggleProtocol(pulse_at=10.0, pulse_end=70.0, read_at=130.0, threshold=10)
    assert protocol.initial_state().tolist() == [[40, 0, 0, 1, 0]]
    assert protocol.rates is TOGGLE_RATES or protocol.rates == TOGGLE_RATES
    assert protocol.hand_score_weights() == {"A": 1.0, "B": -1.0}
    assert ToggleProtocol(read_at=50.0, threshold=20).hand_score_weights() == {"A": -1.0, "B": 1.0}
    with pytest.raises(ValueError):
        ToggleProtocol(pulse_at=10.0, read_at=50.0, threshold=5)
    with pytest.raises(ValueError):
        ToggleProtocol(pulse_at=30.0, pulse_end=20.0, read_at=50.0, threshold=5)
