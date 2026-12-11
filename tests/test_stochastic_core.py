"""Tests of the stochastic core (network, ensemble, SSA, FSP)."""
import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
from scipy.linalg import expm
from scipy.stats import poisson

from stochsim.science.stochastic import (Ensemble, DEFAULT_RATES, Network, Reaction, StateSpace,
                                        advance, evolve, summarize, telegraph)

def one_template(states):
    return states[:, 0, 0] + states[:, 0, 1] == 1


def birth(rate=2.0, conditions=None):
    """X -> X + Y at a constant rate per X. Y counts are Poisson in time."""
    return Network(("X", "Y"), (Reaction("make", {"X": 1}, {"X": 1, "Y": 1}, "k"),),
                   conditions or {"on": {"k": rate}})


# --- network ---------------------------------------------------------------

def test_network_rejects_inconsistent_definitions():
    good = (Reaction("r", {"A": 1}, {}, "k"),)
    with pytest.raises(ValueError, match="unknown reactant"):
        Network(("A",), (Reaction("r", {"B": 1}, {}, "k"),), {"c": {"k": 1}})
    with pytest.raises(ValueError, match="missing rates"):
        Network(("A",), good, {"c": {}})
    with pytest.raises(ValueError, match="unknown rates"):
        Network(("A",), good, {"c": {"k": 1, "extra": 2}})
    with pytest.raises(ValueError, match=">= 0"):
        Network(("A",), good, {"c": {"k": -1}})
    with pytest.raises(ValueError, match="unique"):
        Network(("A", "A"), good, {"c": {"k": 1}})
    with pytest.raises(ValueError, match="unknown condition"):
        Network(("A",), good, {"c": {"k": 1}}).condition_index("missing")


def test_mass_action_propensities_and_volume_scaling():
    net = Network(("A", "B"), (
        Reaction("dimerize", {"A": 2}, {"B": 1}, "k2"),
        Reaction("source", {}, {"A": 1}, "k0"),
        Reaction("decay", {"A": 1}, {}, "k1"),
    ), {"c": {"k2": 3.0, "k0": 5.0, "k1": 0.5}})
    x = np.array([[7, 0], [1, 0], [0, 4]])
    a = net.propensities(x, np.int64(0), np.array([2.0, 2.0, 0.5]))
    # Bimolecular: k/V * C(x,2). Zeroth order: k*V. First order: volume independent.
    assert a[0] == pytest.approx([3.0/2*21, 5.0*2, 0.5*7])
    assert a[1] == pytest.approx([0.0, 10.0, 0.5])
    assert a[2] == pytest.approx([0.0, 2.5, 0.0])
    assert net.change.tolist() == [[-2, 1], [1, 0], [-1, 0]]


def test_telegraph_conditions_switch_rates():
    quenched = dict(DEFAULT_RATES, transcription=0.0, translation=0.0)
    net = telegraph({"incubate": DEFAULT_RATES, "quenched": quenched})
    x = np.array([0, 1, 5, 9])
    on = net.propensities(x, np.int64(net.condition_index("incubate")), 1.0)
    off = net.propensities(x, np.int64(net.condition_index("quenched")), 1.0)
    assert on.tolist() == [0.0, 0.1, 1.0, 1.0, 2.5, 0.45]
    assert off.tolist() == [0.0, 0.1, 0.0, 1.0, 0.0, 0.45]


# --- ensemble ----------------------------------------------------------------

def test_ensemble_take_is_an_independent_copy_and_put_writes_back():
    ens = Ensemble.replicate([[1, 0, 0, 0], [0, 1, 2, 3]], 3, volume=[1.0, 0.5])
    assert ens.x.shape == (3, 2, 4) and ens.volume.tolist() == [[1.0, 0.5]]*3
    child = ens.take([2, 2])
    child.x[0, 1, 3] = 99
    assert ens.x[2, 1, 3] == 3
    ens.put([0], child.take([0]))
    assert ens.x[0, 1, 3] == 99 and ens.x[1, 1, 3] == 3
    with pytest.raises(ValueError):
        Ensemble.replicate([-1, 0], 2)


# --- FSP ---------------------------------------------------------------------

def test_generator_conserves_probability_and_matches_dense_exponential():
    net = telegraph()
    space = StateSpace(net, [1, 1, 4, 5], valid=one_template, absorbing=lambda s: s[:, 0, 3] >= 5)
    q = space.generator(["incubate"])
    assert np.max(abs(np.asarray(q.sum(axis=0)))) < 1e-14
    dense = q.toarray()
    assert np.all(dense[~np.eye(len(dense), dtype=bool)] >= 0)
    p0 = space.point_mass([[1, 0, 0, 0]])
    assert evolve(q, p0, 3.0) == pytest.approx(expm(dense*3.0) @ p0, abs=1e-13)
    # Sinks absorb: their columns are empty.
    assert not dense[:, space.target_sink].any() and not dense[:, space.overflow_sink].any()




def test_pure_birth_matches_poisson_in_fsp_and_ssa():
    net = birth(2.0)
    truth = poisson.sf(6, 6.0)  # P(Y >= 7 by t=3) with rate 2
    space = StateSpace(net, [1, 7], valid=lambda s: s[:, 0, 0] == 1, absorbing=lambda s: s[:, 0, 1] >= 7)
    ref = summarize(space, evolve(space.generator(["on"]), space.point_mass([[1, 0]]), 3.0))
    assert ref["probability"] == pytest.approx(truth, rel=1e-12) and ref["overflow"] == 0
    ens = Ensemble.replicate([1, 0], 20000)
    stopped, events = advance(net, ens, 3.0, np.random.default_rng(80), stop=lambda e, i: e.x[i, 0, 1] >= 7)
    assert abs(stopped.mean() - truth) < 5*np.sqrt(truth*(1 - truth)/len(stopped))
    assert np.all(ens.t[~stopped] == 3.0) and np.all(ens.t[stopped] <= 3.0) and events > 0


# --- SSA ---------------------------------------------------------------------



def test_vessels_evolve_independently_under_their_own_conditions():
    net = birth(conditions={"on": {"k": 2.0}, "off": {"k": 0.0}})
    ens = Ensemble.replicate([[1, 0], [1, 0], [1, 0]], 4000, condition=[0, 0, 1])
    advance(net, ens, 3.0, np.random.default_rng(3))
    y = ens.x[:, :, 1]
    assert np.all(y[:, 2] == 0)  # the "off" vessel never reacts
    for v in (0, 1):
        assert y[:, v].mean() == pytest.approx(6.0, abs=5*np.sqrt(6.0/4000))
        assert y[:, v].var() == pytest.approx(6.0, rel=0.1)
    assert abs(np.corrcoef(y[:, 0], y[:, 1])[0, 1]) < 0.05


def test_stop_rule_semantics_and_subsets():
    net = birth(2.0)
    ens = Ensemble.replicate([1, 0], 3)
    ens.x[0, 0, 1] = 10  # already past the target: stopped without simulating
    stopped, _ = advance(net, ens, 5.0, np.random.default_rng(1), which=[0, 1],
                         stop=lambda e, i: e.x[i, 0, 1] >= 4)
    assert stopped[0] and ens.t[0] == 0.0 and ens.x[0, 0, 1] == 10
    assert ens.t[2] == 0.0 and ens.x[2, 0, 1] == 0  # outside ``which``: untouched
    if stopped[1]:
        assert ens.x[1, 0, 1] == 4 and ens.t[1] <= 5.0
    else:
        assert ens.t[1] == 5.0 and ens.x[1, 0, 1] < 4
    with pytest.raises(ValueError, match="backwards"):
        advance(net, ens, 1.0, np.random.default_rng(1), which=[1])


def test_rejects_infeasible_generic_state_spaces():
    net = telegraph()
    with pytest.raises(ValueError, match="infeasible"):
        StateSpace(net, [[1, 1, 60, 200]]*3)
