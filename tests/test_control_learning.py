"""Tests for label-free control learning (studies/rare_events/control_learning.py). The exact chain committor appears here
only as a test reference. The module's training never reads it."""
import math

import numpy as np
import pytest

from studies.rare_events import control_learning as L
from studies.rare_events import gated_diffusion


@pytest.fixture(scope="module")
def exact_by_dt():
    out = {}
    for dt in (1e-3, 5e-4, 2.5e-4):
        m = L.base_model(dt=dt)
        q = gated_diffusion.solve_chain(m)
        out[dt] = (m, q, q.probability(m))
    return out


def test_exact_control_is_near_zero_variance_and_shrinks_with_dt(exact_by_dt):
    """With u = 2 eps grad log q (exact chain committor) every path fails, the importance-sampling estimate
    matches p, and the per-path relative variance is O(1) (plain Monte Carlo: 1/p ~ 4e6) and shrinks as dt -> 0."""
    rv = {}
    for dt, (m, q, p) in exact_by_dt.items():
        r = L.simulate(m, 400, np.random.default_rng(1), L.exact_control(q, m.eps))
        st = L.is_stats(r["log_w"], r["hit"], p)
        assert st["frac_hit"] > 0.99
        assert abs(st["ratio"] - 1) < 4*st["rel_se"] + 0.02
        rv[dt] = st["rel_var"]
    assert rv[1e-3] < 5.0 < 1e-3/exact_by_dt[1e-3][2]
    assert rv[5e-4] < rv[1e-3] and rv[2.5e-4] < 0.5*rv[1e-3]


C_TEST = 25.0   # about -log p + 10, what the adaptive floor gives at eps = 0.1


def _exact_v_grad(q, m, X, c=C_TEST):
    """log q_C and its x-gradient at steps 0..N-1 of paths X (exact test reference)."""
    N, h = m.steps, 0.004
    t = np.broadcast_to(np.arange(N)*m.dt, X[:, :-1, 0].shape)
    x, y = X[:, :-1, 0], X[:, :-1, 1]
    lq = np.asarray(q.log(x, y, t), float)
    d = (np.asarray(q.log(x + h, y, t), float) - np.asarray(q.log(x - h, y, t), float))/(2*h)
    lqc = np.logaddexp(-c, lq)
    return lqc, d*np.exp(lq - lqc)


def test_loss_is_minimal_near_the_exact_log_committor(exact_by_dt):
    """Along two perturbation families (a pre-gate value shift v + c 1{t < g1} and a scaled control s grad v),
    the log-variance loss of v = log q_C is minimal at c ~ 0 and s ~ 1, on controlled and uncontrolled paths alike
    (up to the dt = 1e-3 discretization: about 0.4 nats on controlled and 1.2 nats on uncontrolled paths)."""
    m, q, _ = exact_by_dt[1e-3]
    rng = np.random.default_rng(3)
    ctrl = L.simulate(m, 60, rng, L.exact_control(q, m.eps), keep=True)
    free = L.simulate(m, 60, rng, None, keep=True)
    before = (np.arange(m.steps)*m.dt < 1.0)[None, :]
    cs, ss = np.arange(-3, 3.01, 0.25), np.arange(0.5, 1.51, 0.05)
    for r in (ctrl, free):
        v, gx = _exact_v_grad(q, m, r["X"])
        gy = np.zeros_like(gx)
        res = lambda vv, g: np.mean(L.residuals(vv, g, gy, r["xiP"], r["hit"], m.eps, m.dt, c_floor=C_TEST)**2)
        c_best = cs[np.argmin([res(v + c*before, gx) for c in cs])]
        s_best = ss[np.argmin([res(v, s*gx) for s in ss])]
        assert abs(c_best) <= 1.5 and abs(s_best - 1) <= 0.2, (c_best, s_best)
        assert res(v, gx) < 0.5*res(v, 0.5*gx)


def test_uncontrolled_paths_have_unit_weight_and_plain_noise():
    m = L.base_model()
    r = L.simulate(m, 5, np.random.default_rng(0), None, keep=True)
    assert np.all(r["log_w"] == 0)
    # reconstruct the path from the stored P-noise
    sig, dt = math.sqrt(2*m.eps), m.dt
    codes = m.step_tilts()
    x, y = r["X"][:, 0, 0].copy(), r["X"][:, 0, 1].copy()
    for s in range(50):
        bx, by = m.drift(x, y, codes[s])
        x = x + bx*dt + sig*math.sqrt(dt)*r["xiP"][:, s, 0]
        y = y + by*dt + sig*math.sqrt(dt)*r["xiP"][:, s, 1]
    assert np.allclose(x, r["X"][:, 50, 0]) and np.allclose(y, r["X"][:, 50, 1])


def test_controlled_path_rebuilds_from_p_noise_and_weight():
    """Under a control, the stored P-noise reproduces the path with the uncontrolled drift, and the log weight equals
    the Gaussian log-density ratio of the steps."""
    m = L.base_model()
    ctl = lambda x, y, t: (np.full(len(x), 3.0), np.full(len(x), -1.0))
    r = L.simulate(m, 4, np.random.default_rng(2), ctl, keep=True)
    sig, dt = math.sqrt(2*m.eps), m.dt
    codes = m.step_tilts()
    X = r["X"]
    lw = np.zeros(4)
    for s in range(m.steps):
        bx, by = m.drift(X[:, s, 0], X[:, s, 1], codes[s])
        dx, dy = X[:, s + 1, 0] - X[:, s, 0] - bx*dt, X[:, s + 1, 1] - X[:, s, 1] - by*dt
        assert np.allclose(dx, sig*math.sqrt(dt)*r["xiP"][:, s, 0])
        # log N(d; 0, s^2 dt) - log N(d; u dt, s^2 dt)
        for d, u in ((dx, 3.0), (dy, -1.0)):
            lw += (-(d**2) + (d - u*dt)**2)/(2*sig**2*dt)
    assert np.allclose(lw, r["log_w"])


def test_numpy_score_matches_torch_and_finite_differences():
    torch = pytest.importorskip("torch")
    m = L.base_model()
    X = L.simulate(m, 3, np.random.default_rng(4), None, keep=True)["X"]
    F = gated_diffusion.features(m, X[:, :, 0].ravel(), X[:, :, 1].ravel(),
                         np.tile(np.arange(m.steps + 1)*m.dt, 3)).astype(np.float64)
    mean, scale = F.mean(0), F.std(0) + 1e-6
    net = L._net(F.shape[1], 0)
    sc = L._to_score(net, mean, scale, L._model_kw(m))
    Xt = torch.tensor(X[:, :-1], dtype=torch.float64, requires_grad=True)
    z = net(L._torch_feats(m, Xt, mean, scale)).squeeze(-1)
    g = torch.autograd.grad(z.sum(), Xt)[0].numpy()
    t = np.broadcast_to(np.arange(m.steps)*m.dt, X[:, :-1, 0].shape).ravel()
    v, gx, gy = sc.value_grad(X[:, :-1, 0].ravel(), X[:, :-1, 1].ravel(), t)
    assert np.allclose(v, z.detach().numpy().ravel(), atol=1e-10)
    assert np.allclose(gx, g[..., 0].ravel(), atol=1e-8) and np.allclose(gy, g[..., 1].ravel(), atol=1e-8)
    h = 1e-6
    x0, y0, t0 = X[:, 500, 0], X[:, 500, 1], np.full(3, 0.5)
    fd = (sc(x0 + h, y0, t0) - sc(x0 - h, y0, t0))/(2*h)
    assert np.allclose(fd, sc.value_grad(x0, y0, t0)[1], rtol=1e-5, atol=1e-7)


def test_anchor_weights_phase():
    m = L.base_model()
    w = L.anchor_weights("lvphase", m)
    ph = gated_diffusion.phase_index(m, np.arange(m.steps)*m.dt)
    assert w.shape == (m.steps,) and abs(w.mean() - 1) < 1e-6
    assert w[ph == m.window_phase].min() > w[ph == 0].max()
    assert np.all(L.anchor_weights("lv", m) == 1)


def test_ce_loss_is_minimal_at_the_exact_control(exact_by_dt):
    """Cross-entropy loss -sum[alpha . xi^P sqrt(dt) - 1/2 |alpha|^2 dt] over failing paths drawn near Q* is
    minimal at the exact control's scale (s ~ 1)."""
    m, q, _ = exact_by_dt[1e-3]
    r = L.simulate(m, 60, np.random.default_rng(5), L.exact_control(q, m.eps), keep=True)
    f = r["hit"]
    _, gx = _exact_v_grad(q, m, r["X"][f])
    gy = np.zeros_like(gx)
    w = np.exp(r["log_w"][f] - r["log_w"][f].max())
    w /= w.sum()
    z = np.zeros_like(gx)
    ce = lambda s: -np.sum(w*L.residuals(z, s*gx, gy, r["xiP"][f], np.ones(f.sum(), bool), m.eps, m.dt)[:, 0])
    ss = np.arange(0.5, 1.51, 0.05)
    s_best = ss[np.argmin([ce(s) for s in ss])]
    assert abs(s_best - 1) <= 0.15, s_best


def test_offset_shifts_value_not_gradient():
    torch = pytest.importorskip("torch")
    m = L.base_model()
    net = L._net(3 + len(m.edges) + 1, 1)
    sc = L._to_score(net, np.zeros(6), np.ones(6), L._model_kw(m))
    x, y, t = np.array([-1.0, 0.0]), np.zeros(2), np.array([0.5, 2.0])
    v0, g0, _ = sc.value_grad(x, y, t)
    sc.offset = np.arange(m.steps + 1, dtype=float)
    v1, g1, _ = sc.value_grad(x, y, t)
    assert np.allclose(v1 - v0, [500.0, 2000.0]) and np.allclose(g1, g0)


def test_train_adaptive_runs_tiny(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setenv("RARE_EVENTS_OUT", str(tmp_path))
    for arm in L.ARMS2:
        recs = L.train_adaptive(arm, 0, log=lambda s: None, max_outer=3, paths=(16, 8), gsteps=2, batch=4,
                                min_iters=1, offset_paths=16)
        fin = recs[-1]
        assert fin["final"] and fin["eps_end"] <= L.EPS0 and (tmp_path/"control_learning"/"base"/"models"/f"{arm}-0.pkl").exists()
        sc = L.load(f"{arm}-0")
        assert np.isfinite(sc(np.array([-1.0]), np.array([0.0]), np.array([1.01]))).all()


def test_default_eval_stream_equals_training_key_stream(monkeypatch):
    monkeypatch.delenv("CONTROL_LEARNING_EVAL", raising=False)
    assert L._erng("ams", "lv2-0", 3).random() == L._rng("ams", "lv2-0", 3).random()
    monkeypatch.setenv("CONTROL_LEARNING_EVAL", "main")
    assert L._erng("ams", "lv2-0", 3).random() != L._rng("ams", "lv2-0", 3).random()


def test_default_tasks_unchanged(monkeypatch):
    for k in ("CONTROL_LEARNING_SEEDS", "CONTROL_LEARNING_REPS", "CONTROL_LEARNING_BLOCK", "CONTROL_LEARNING_IS_BLOCK", "CONTROL_LEARNING_ARMS"):
        monkeypatch.delenv(k, raising=False)
    assert len(L.tasks("eval")) == 15 and len(L.tasks("train")) == 6
    assert L.tasks("ams")[1] == {"score": "lv-0", "reps": list(range(50))}


def test_hill_alpha_recovers_pareto_index():
    rng = np.random.default_rng(0)
    x = rng.pareto(1.5, 200_000) + 1.0
    assert abs(L.hill_alpha(np.log(x)) - 1.5) < 0.1


def test_finished_eval_task_is_skipped(tmp_path, monkeypatch):
    monkeypatch.setenv("RARE_EVENTS_OUT", str(tmp_path))
    t = L.tasks("ams")[0]
    (L.out_dir()/"ams").mkdir(parents=True)
    (L.out_dir()/"ams"/f"{L._task_name(t)}.jsonl").write_text("{}\n")
    L.run("ams", 0)      # would take minutes if it ran
    assert (L.out_dir()/"ams"/f"{L._task_name(t)}.jsonl").read_text() == "{}\n"


def test_exact_guide_and_is_reps_env(monkeypatch):
    monkeypatch.setenv("CONTROL_LEARNING_ARMS", "ce")
    monkeypatch.setenv("CONTROL_LEARNING_SEEDS", "10+11")
    monkeypatch.setenv("CONTROL_LEARNING_REPS", "100")
    monkeypatch.setenv("CONTROL_LEARNING_ORACLE_REPS", "200")
    monkeypatch.setenv("CONTROL_LEARNING_IS_REPS", "50")
    monkeypatch.setenv("CONTROL_LEARNING_BLOCK", "10")
    monkeypatch.setenv("CONTROL_LEARNING_IS_BLOCK", "10")
    a, i = L.tasks("ams"), L.tasks("is")
    assert sum(len(t["reps"]) for t in a if t["score"] == "oracle") == 200
    assert sum(len(t["reps"]) for t in a if t["score"] == "ce-10") == 100
    assert sum(len(t["reps"]) for t in i if t["score"] == "exact") == 50
    assert sum(len(t["reps"]) for t in i if t["score"] == "ce-11") == 50


def test_clopper_pearson():
    lo, hi = L._clopper_pearson(3, 24)
    assert 0.02 < lo < 0.03 and 0.32 < hi < 0.33
