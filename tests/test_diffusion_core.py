"""Pulsed 2-D Langevin double well: PDE committor, AMS and the level-set diagnostic."""
import math

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")

from studies.rare_events.diffusion_core import (LinearScore, ams, fixed_splitting, moderate, monte_carlo, path_scores,
                                    initial_levels, simulate, solve_committor, x_score)

MODEL = moderate()  # p ~ 1.2e-2


@pytest.fixture(scope="module")
def committor():
    return solve_committor(MODEL)


def unbiased(estimator, truth, repetitions, seed):
    values = np.array([estimator(np.random.default_rng(seed + i)).value for i in range(repetitions)])
    se = values.std(ddof=1)/np.sqrt(repetitions)
    assert se > 0, "every repetition returned the same value"
    assert abs(values.mean() - truth) < 4*se, (values.mean(), truth, se)
    return values


def test_single_path_and_vector_integrators_agree():
    rng = np.random.default_rng(0)
    m = 12  # more than SCALAR_PATHS, so the batch takes the numpy branch
    noise = rng.standard_normal((m, MODEL.steps, 2))
    states = np.column_stack([rng.uniform(-1.2, 0.5, m), rng.uniform(-0.3, 0.3, m)])
    start = np.concatenate([[0, 700, MODEL.steps - 1], rng.integers(0, MODEL.steps, m - 3)])
    together = simulate(MODEL, states, start, noise)
    alone = np.stack([simulate(MODEL, states[i:i + 1], start[i:i + 1], noise[i:i + 1])[0] for i in range(m)])
    assert np.array_equal(together, alone)
    assert np.all(together[1, :701] == states[1]) and together[2, -2, 0] == states[2, 0]


def test_pde_committor_matches_monte_carlo(committor):
    p = committor.probability(MODEL)
    assert 5e-3 < p < 3e-2
    coarse = solve_committor(MODEL, spacing=0.05, dtau=5e-3).probability(MODEL)
    assert abs(coarse/p - 1) < 0.03  # grid error is small and shrinks (measured: 1.1% -> 0.2%)
    mc = monte_carlo(MODEL, 100_000, np.random.default_rng(2026))
    # The Euler-Maruyama chain differs from the SDE by O(dt). At dt = 1e-3 that is well inside 4 SE.
    assert abs(mc.value - p) < 4*mc.diagnostics["se"], (mc.value, p, mc.diagnostics["se"])
    assert mc.steps == 100_000*MODEL.steps


def test_committor_is_consistent_with_its_terminal_condition(committor):
    T = MODEL.horizon
    assert committor.q(1.0, 0.0, T) == pytest.approx(1.0) and committor.q(-1.0, 0.0, T) < 1e-200
    # q increases towards the right well and, before the pulse ends, with time left in the pulse.
    xs = np.linspace(-1.2, 1.2, 25)
    assert np.all(np.diff(committor.log(xs, 0.0, 1.0)) > 0)


def test_constant_score_ams_is_monte_carlo():
    """Every path ties at the first level, so generalized AMS keeps exactly the target paths."""
    n, seed = 200, 5
    estimate = ams(MODEL, n, lambda x, y, t: np.zeros_like(x), np.random.default_rng(seed))
    noise = np.random.default_rng(seed).standard_normal((n, MODEL.steps, 2))
    traj = simulate(MODEL, np.tile(MODEL.x0, (n, 1)), np.zeros(n, dtype=int), noise)
    assert estimate.value == pytest.approx(np.mean(traj[:, -1, 0] > MODEL.threshold))
    assert estimate.diagnostics["iterations"] <= 1


def test_target_scores_infinite_only_at_the_horizon():
    traj = np.zeros((2, MODEL.steps + 1, 2))
    traj[0, :, 0], traj[1, :, 0] = 1.0, -1.0
    values = path_scores(MODEL, x_score, traj)
    assert values[0, -1] == np.inf and np.isfinite(values[0, :-1]).all() and np.isfinite(values[1]).all()


def test_ams_oracle_is_unbiased(committor):
    p = committor.probability(MODEL)
    values = unbiased(lambda rng: ams(MODEL, 50, committor, rng), p, 30, 100)
    assert values.std()/p < 0.6  # near-optimal: relative sd ~ sqrt(-log p / n) = 0.3


def test_ams_with_poor_scores_is_unbiased(committor):
    p = committor.probability(MODEL)
    unbiased(lambda rng: ams(MODEL, 50, LinearScore(1.0), rng), p, 30, 200)
    unbiased(lambda rng: ams(MODEL, 50, x_score, rng, k=5), p, 30, 300)


def test_level_set_diagnostic_separates_scores(committor):
    p = committor.probability(MODEL)
    cv2 = {}
    for name, score in (("oracle", committor), ("misaligned", LinearScore(1.0))):
        levels, _ = initial_levels(MODEL, 200, score, np.random.default_rng(7))
        run = fixed_splitting(MODEL, 200, score, levels, np.random.default_rng(8), diagnostic=committor)
        cv2[name] = run.diagnostics["mean_cv2"]
        # Level by level, P(reach level) * E[q at entrance] estimates p.
        for estimate in run.diagnostics["level_p_estimates"]:
            assert 0.3 < estimate/p < 3
        assert run.diagnostics["predicted_variance_ratio"] == pytest.approx(1 + 2*cv2[name])
    assert cv2["oracle"] < 0.1
    assert cv2["misaligned"] > 0.5 and cv2["misaligned"] > 10*cv2["oracle"]
    adaptive = ams(MODEL, 50, committor, np.random.default_rng(9), diagnostic=committor)
    assert adaptive.diagnostics["mean_cv2"] < 0.1 and math.isfinite(adaptive.diagnostics["mean_cv2"])
