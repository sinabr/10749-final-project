"""16-dimensional gated diffusion: the hidden u gates the kick, the 16-D chain matches the exact 2-D (x, u) chain
reference, and the learner interface works."""
import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")

from studies.rare_events import gated16d as h
from studies.rare_events import gated16d_reference as tr
from studies.rare_events import gated_diffusion as g

# Short, noisy gated-diffusion geometry (500 steps): p of a few percent, so Monte Carlo is quick.
SMALL = g.KickWell(eps=0.3, k=40.0, d=0.4, g0=4.0, gap2=0.5, gate=(0.2, 0.26), horizon=1.0, dt=2e-3)
H = 0.01


def spec(variant):
    if variant == "ou":
        return h.Spec("ou", g0=2.5, beta=10.0, ku=1.0, eps=0.3, kw=SMALL)
    return h.Spec("switch", g0=2.5, beta=8.0, ku=6.0, eps=0.3, kw=SMALL)


@pytest.fixture(scope="module", params=h.VARIANTS)
def case(request):
    sp = spec(request.param)
    return sp, h.Env(sp, request.param), tr.solve(sp, h=H, stride=(1, 1), pre_x=(-0.6, 0.9))


def test_env_hides_structure_and_ambient_step_is_rotated_hidden_step(case):
    sp, env, _ = case
    assert not hasattr(env, "Q") and not hasattr(env, "spec") and not hasattr(env, "__dict__")
    Q, b = h._hidden(sp)
    assert np.allclose(Q.T @ Q, np.eye(h.D), atol=1e-12) and np.allclose(env.w, Q[:, 0])
    r = np.random.default_rng(0)
    Z = r.normal(size=(40, h.D))*0.3
    X = Z @ Q.T
    for code in (0, 1):
        assert np.allclose(env.drift(X, code) @ Q, b(Z, code), atol=1e-12)
    # u enters x's drift only while the gate is open, and never enters w.X
    Z2 = Z.copy()
    Z2[:, 1] += 0.5
    dx0 = (env.drift(Z2 @ Q.T, 0) - env.drift(X, 0)) @ env.w
    dx1 = (env.drift(Z2 @ Q.T, 1) - env.drift(X, 1)) @ env.w
    assert np.allclose(dx0, 0, atol=1e-12) and np.allclose(dx1, 0.5*sp.beta)
    assert np.allclose(X @ env.w, Z[:, 0])


def test_reference_matches_monte_carlo_p(case):
    sp, env, ref = case
    assert 0.003 < ref.p < 0.3
    mc = env.monte_carlo(40_000, np.random.default_rng(1), chunk=20_000)
    assert abs(mc["p"] - ref.p)/mc["se"] < 4.0


def test_reference_matches_monte_carlo_q_from_pre_gate_and_gate_states(case):
    sp, env, ref = case
    Q, _ = h._hidden(sp)
    r = np.random.default_rng(2)
    for step, x, u in ((60, SMALL.a, 0.6), (100, SMALL.a + 0.05, 0.3), (110, SMALL.a + 0.1, 0.8)):
        z = np.r_[x, u, r.normal(size=h.D - 2)*0.4]
        X = Q @ z
        qv = float(np.exp(ref.log_q(np.array([x]), np.array([u]), np.array([step]))[0]))
        mc = env.monte_carlo(20_000, r, start=X, step0=step)
        assert 1e-3 < qv < 0.99
        assert abs(mc["p"] - qv)/max(mc["se"], 1e-4) < 4.0


def test_exact_score_depends_on_x_and_u_only(case):
    sp, env, ref = case
    Q, _ = h._hidden(sp)
    sc = tr.ExactScore(Q[:, 0].copy(), Q[:, 1].copy(), ref, env.dt)
    r = np.random.default_rng(3)
    Z = r.normal(size=(30, h.D))*0.3
    Z[:, 0] += SMALL.a
    t = r.integers(0, env.steps + 1, 30)*env.dt
    a = sc(Z @ Q.T, t)
    Z[:, 2:] = r.normal(size=(30, h.D - 2))
    assert np.allclose(sc(Z @ Q.T, t), a)
    assert np.allclose(a, ref.log_q(Z[:, 0], Z[:, 1], np.rint(t/env.dt).astype(int)))


def test_u_matters_before_the_gate(case):
    sp, env, ref = case
    lo = ref.log_q(np.array([SMALL.a]), np.array([0.0]), np.array([90]))[0]
    hi = ref.log_q(np.array([SMALL.a]), np.array([0.5]), np.array([90]))[0]
    assert hi > lo + 1.0


def test_refinement_small(case):
    sp, env, ref = case
    fine = tr.solve(sp, h=H/2, store=False)
    assert abs(np.log(fine.p/ref.p)) < 0.02


def test_ams_with_exact_guide_and_hand_scores_run(case):
    sp, env, ref = case
    Q, _ = h._hidden(sp)
    sc = tr.ExactScore(Q[:, 0].copy(), Q[:, 1].copy(), ref, env.dt)
    vals = [h.ams(env, 30, sc, np.random.default_rng(10 + i), kill=0.1).value for i in range(10)]
    assert abs(np.mean(vals)/ref.p - 1) < 0.35
    for name in h.HAND:
        r = h.ams(env, 20, h.hand_score(env, name), np.random.default_rng(5), kill=0.1)
        assert r.value >= 0
    kf = h.hand_score(env, "kickfc")
    assert abs(kf.k_hat - SMALL.k) < 1e-3*SMALL.k
