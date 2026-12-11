"""Tests for trust-region cross-entropy control learning (studies/rare_events/trust_region_ce.py). No exact committor is
used here."""
import math

import numpy as np
import pytest

from studies.rare_events import control_learning as L
from studies.rare_events import trust_region_ce as S


def _score(seed=0, gain=3.0, model=None):
    import torch
    m = model or L.base_model()
    k = S.raw_features(m, [0.0], [0.0], [0.0]).shape[1]
    net = L._net(k, seed)
    with torch.no_grad():
        net[0].weight.mul_(gain)
        net[-1].weight.mul_(5.0)
    mean, scale = np.zeros(k), np.ones(k)
    mean[:2], scale[:2] = (-1.0, 0.0), (0.3, 0.1)
    return net, mean, scale, S._to_score(net, mean, scale, L._model_kw(m))


def test_extra_features_clock_and_phase():
    for pre in (False, True):
        m = L.base_model() if not pre else __import__("dataclasses").replace(L.base_model(), load=(0.5, 0.7))
        f = S.extra_features(m, [0.0, 0.99, 1.0, 1.015, 1.029, 1.2, 2.9])
        assert np.allclose(f[:, 0], [-1, -1/3, 0, 0.5, 29/30, 2, 2])
        assert np.allclose(f[:, 1:].sum(1), 1) and f.shape[1] == 1 + len(m.phases)
        w = m.window_phase
        assert f[3, 1 + w] == 1 and f[5, 1 + w] == 0


def test_torch_features_match_numpy_and_grad():
    import torch
    m = L.base_model()
    net, mean, scale, sc = _score()
    X = np.random.default_rng(0).normal([-1.0, 0.0], [0.2, 0.1], size=(3, 40, 2))
    steps = np.arange(990, 1030)
    Xt = torch.tensor(X, requires_grad=True)
    z = net(S._torch_feats(m, Xt, steps, mean, scale)).squeeze(-1)
    g = torch.autograd.grad(z.sum(), Xt)[0].numpy()
    t = np.broadcast_to(steps*m.dt, X.shape[:2]).ravel()
    v, gx, gy = sc.value_grad(X[..., 0].ravel(), X[..., 1].ravel(), t)
    assert np.allclose(z.detach().numpy().ravel(), v) and np.allclose(g[..., 0].ravel(), gx)
    assert np.allclose(g[..., 1].ravel(), gy)


def test_pure_component_matches_control_learning_simulate():
    m = L.base_model(0.4)
    _, _, _, sc = _score(1)
    n = 12
    r1 = S.sample_mixture(m, n, np.random.default_rng(3), sc, None, mix=(1.0, 1e-300, 1e-300))
    rng = np.random.default_rng(3)
    rng.choice(3, size=n, p=np.array([1.0, 1e-300, 1e-300])/np.sum([1.0, 1e-300, 1e-300]))
    r2 = L.simulate(m, n, rng, L.learned_control(sc, m.eps), keep=True)
    assert np.allclose(r1["X"], r2["X"]) and np.allclose(r1["xiP"], r2["xiP"])
    assert np.allclose(r1["log_w"], r2["log_w"], atol=1e-6)


def test_mixture_density_and_natural_weights():
    m = L.base_model(0.4)
    _, _, _, a = _score(1)
    _, _, _, b = _score(2)
    r = S.sample_mixture(m, 20, np.random.default_rng(4), a, b)
    lm = np.logaddexp(np.logaddexp(np.log(.6) + r["log_q"][0], np.log(.3) + r["log_q"][1]), np.log(.1))
    assert np.allclose(r["log_w"], -lm)
    # each path's own component: log dQ_c/dP = -(log dP/dQ of the Doob control) recomputed from its states and P-noise
    for i in range(20):
        c = r["comp"][i]
        if c == 2:
            continue
        sc = (a, b)[c]
        u = S.drift_on(sc, m.eps, r["X"][i:i + 1])[0]
        al = u/math.sqrt(2*m.eps)
        ell = np.sum((al*r["xiP"][i]).sum(-1)*math.sqrt(m.dt) - 0.5*(al**2).sum(-1)*m.dt)
        assert abs(ell - r["log_q"][c, i]) < 1e-8
    nat = S.sample_mixture(m, 10, np.random.default_rng(5), None, None)
    assert np.allclose(nat["log_w"], 0.0)


def test_loss_steps_unbiased_weights_and_dense_gate():
    m = L.base_model()
    st, w = S.loss_steps(m, np.random.default_rng(0))
    assert abs(w.sum() - m.steps) <= S.STRIDE
    g1, g2 = (round(x/m.dt) for x in m.gate)
    assert set(range(g1, g2)) <= set(st[w == 1].tolist())


def test_ce_step_loss_equals_weighted_numpy_cross_entropy(monkeypatch):
    import torch
    m = L.base_model(0.3)
    net, mean, scale, sc = _score(3)
    r = L.simulate(m, 5, np.random.default_rng(6), L.learned_control(sc, m.eps), keep=True)
    wt = np.array([0.1, 0.2, 0.3, 0.15, 0.25])
    monkeypatch.setattr(S, "STRIDE", 1)
    opt = torch.optim.SGD(net.parameters(), lr=0.0)
    loss = S.ce_grad_step(net, opt, m, mean, scale, r["X"], r["xiP"], wt, np.random.default_rng(0))
    u = S.drift_on(sc, m.eps, r["X"])
    al = u/math.sqrt(2*m.eps)
    ell = np.sum((al*r["xiP"]).sum(-1)*math.sqrt(m.dt) - 0.5*(al**2).sum(-1)*m.dt, axis=1)
    assert abs(loss - (-(wt*ell).sum())) < 1e-7*max(1, abs(loss))
    assert np.allclose(ell, -r["log_w"])


def test_path_kl():
    u = np.random.default_rng(0).normal(size=(4, 10, 2))
    assert S.path_kl(u, u, 0.1, 1e-3) == 0
    assert math.isclose(S.path_kl(u, u + 1.0, 0.1, 1e-3), 10*2*1e-3/(4*0.1))


def test_tiny_training_runs(tmp_path, monkeypatch):
    monkeypatch.setenv("RARE_EVENTS_OUT", str(tmp_path))
    monkeypatch.setenv("GATED_VARIANT", "base")
    out = S.train(5, log=lambda s: None, max_iters=3, paths=16, calib_paths=32)
    assert out["summary"]["status"] == "max_iters" and out["summary"]["iterations"] == 3
    kinds = [r["kind"] for r in out["records"]]
    assert kinds.count("batch") == 3


def test_task_lists(monkeypatch):
    assert len(S.train_tasks("first")) == 12 and len(S.train_tasks("main-tr03")) == 12
    assert {a for _, a, _ in S.train_tasks("main-tr03")} == {"tr03"}
    pil = S.eval_tasks("first")
    assert len(pil) == 2*2*(1 + 6)*5
    keys = [(t["variant"], t["kind"], t["score"], r) for t in pil for r in t["reps"]]
    assert len(keys) == len(set(keys))
    monkeypatch.setenv("POLISHING_MAIN_PAIRS", "base:tr03")
    con = S.eval_tasks("main")
    assert len(con) == (1 + 6)*20 and {t["variant"] for t in con} == {"base"}


def test_tr03_arm_uses_its_kl_limit(tmp_path, monkeypatch):
    monkeypatch.setenv("RARE_EVENTS_OUT", str(tmp_path))
    monkeypatch.setenv("GATED_VARIANT", "preload")
    out = S.train(6, log=lambda s: None, max_iters=2, paths=16, calib_paths=32, arm="tr03")
    assert out["summary"]["kl_max"] == 0.3
    assert all(r["upd_kl"] <= 0.3 + 1e-12 for r in out["records"] if r.get("upd_mode") == "ce")
