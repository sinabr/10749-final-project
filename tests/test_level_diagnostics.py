"""Tests of the level-spread diagnostic, fixed-level splitting with equalized interfaces, and linear guides."""
import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")

from stochsim.science.stochastic import Ensemble
from stochsim.science.stochastic.persisters import PersisterProtocol
from studies.rare_events.estimators import Problem, ams, ffs, fixed_splitting, initial_levels
from studies.rare_events.scores import LinearScore

PROTOCOL = PersisterProtocol(drug_at=0.5, wash_at=20.0, plate_at=20.0, inoculum=300, persister_fraction=2e-3)
REF = PROTOCOL.reference()
TRUTH = REF.probability(PROTOCOL.initial_state()[0])
PROBLEM = Problem(PROTOCOL.network, PROTOCOL.timeline(), PROTOCOL.initial_state(), condition="growth")


def test_problem_is_rare_but_cheap():
    assert 1e-5 < TRUTH < 1e-2


def test_linear_score_is_a_weighted_count():
    score = LinearScore(PROTOCOL.network, {"N": 1.0, "P": 3.0}, offset=1.0, scale=2.0)
    ens = Ensemble.replicate([[4, 2]], 2)
    assert score(ens, np.arange(2)).tolist() == [5.5, 5.5]


def test_fixed_level_diagnostic_is_consistent_level_by_level():
    # With fixed levels, P(reach level) * E[q at entrance] = p at every level
    # (in expectation), for any guide. This checks the entrance samples.
    score = LinearScore(PROTOCOL.network, {"N": 0.01, "P": 1.0})
    levels, _ = initial_levels(PROBLEM, 150, score, np.random.default_rng(9), conditional=0.3)
    ratios = {}
    for i in range(50):
        estimate = fixed_splitting(PROBLEM, 120, score, levels, np.random.default_rng(300 + i), diagnostic=REF)
        d = estimate.diagnostics
        for j, (log_w, mean_q) in enumerate(zip(d["level_log_weight"], d["level_mean_q"])):
            ratios.setdefault(j, []).append(np.exp(log_w)*mean_q/TRUTH)
    assert ratios
    for values in ratios.values():
        values = np.array(values)
        assert abs(values.mean() - 1) < 4*values.std(ddof=1)/np.sqrt(len(values)) + 0.02
    assert estimate.diagnostics["predicted_variance_ratio"] == pytest.approx(1 + 2*estimate.diagnostics["mean_cv2"])


def test_fixed_level_diagnostic_does_not_change_the_estimate():
    score = LinearScore(PROTOCOL.network, {"N": 0.01, "P": 1.0})
    plain = fixed_splitting(PROBLEM, 50, score, [1.0, 2.0], np.random.default_rng(4))
    traced = fixed_splitting(PROBLEM, 50, score, [1.0, 2.0], np.random.default_rng(4), diagnostic=REF)
    assert plain.value == traced.value and plain.reactions == traced.reactions


def test_time_blind_total_count_score_collapses_but_still_reports():
    # Total cells peak during early growth, long before the outcome is decided,
    # so every path ties and adaptive splitting dies out (a valid, zero estimate).
    estimate = ams(PROBLEM, 30, LinearScore(PROTOCOL.network, {"N": 1.0, "P": 1.0}), np.random.default_rng(3),
                   kill=0.2, diagnostic=REF)
    assert "mean_cv2" in estimate.diagnostics
    if "extinct_at" in estimate.diagnostics:
        assert estimate.value == 0.0


def test_diagnostic_does_not_change_the_estimate():
    plain = ams(PROBLEM, 40, REF, np.random.default_rng(5), kill=0.2)
    traced = ams(PROBLEM, 40, REF, np.random.default_rng(5), kill=0.2, diagnostic=REF)
    assert plain.value == traced.value and plain.reactions == traced.reactions


def test_ffs_with_initial_run_interfaces_is_unbiased():
    score = LinearScore(PROTOCOL.network, {"N": 0.01, "P": 1.0})
    levels, initial_cost = initial_levels(PROBLEM, 100, score, np.random.default_rng(1), conditional=0.3)
    assert len(levels) >= 2 and all(b > a for a, b in zip(levels, levels[1:])) and initial_cost > 0
    values = np.array([ffs(PROBLEM, 150, score, levels, np.random.default_rng(100 + i)).value for i in range(40)])
    se = values.std(ddof=1)/np.sqrt(len(values))
    assert abs(values.mean() - TRUTH) < 4*se
