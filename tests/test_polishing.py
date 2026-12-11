"""Tests for polishing (studies/rare_events/polishing.py). No exact committor is used here."""
import pickle

import numpy as np
import torch

from studies.rare_events import control_learning as L
from studies.rare_events import time_offset as T
from studies.rare_events import polishing as S2


def _write_init(tmp_path, monkeypatch, v="base", seed=0):
    monkeypatch.setenv("RARE_EVENTS_OUT", str(tmp_path))
    monkeypatch.setenv("GATED_VARIANT", v)
    m = L.base_model()
    net = L._net(6, 3)
    with torch.no_grad():
        net[0].weight.mul_(2.0)
        net[-1].weight.mul_(5.0)
    mean, scale = np.zeros(6), np.ones(6)
    mean[:2], scale[:2] = (-1.0, 0.0), (0.3, 0.1)
    sc = L._to_score(net, mean, scale, L._model_kw(m))
    p = S2.init_path(seed)
    p.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(sc, open(p, "wb"))
    return sc


def test_task_order_first_round_first():
    ts = S2.train_tasks()
    assert len(ts) == 2*3*9 and all(s in S2.FIRST_SEEDS for _, _, s in ts[:18])
    assert len(set(ts)) == len(ts)
    assert len(S2.eval_blocks("first")) == 2*(1 + 9)*5


def test_init_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("RARE_EVENTS_OUT", str(tmp_path))
    monkeypatch.setenv("GATED_VARIANT", "preload")
    assert S2.init_path(1).parts[-3:] == ("src_models", "preload", "lv2-1.pkl")
    assert S2.init_path(13).parts[-4:] == ("lv2c", "src", "preload", "lv2-3.pkl")


def test_doob_torch_feats_match_numpy():
    m = L.base_model()
    net = L._net(6, 0)
    mean, scale = np.array([-1, 0, .5, .3, .3, .5]), np.array([.3, .1, .3, .2, .2, .3])
    sc = L._to_score(net, mean, scale, L._model_kw(m))
    X = np.random.default_rng(0).normal([-1.0, 0.0], [0.2, 0.1], size=(2, 30, 2))
    steps = np.arange(1000, 1030)
    Xt = torch.tensor(X, requires_grad=True)
    z = net(S2.value_torch_feats(m, Xt, steps, mean, scale)).squeeze(-1)
    g = torch.autograd.grad(z.sum(), Xt)[0].numpy()
    v, gx, gy = sc.value_grad(X[..., 0].ravel(), X[..., 1].ravel(), np.broadcast_to(steps*m.dt, X.shape[:2]).ravel())
    assert np.allclose(z.detach().numpy().ravel(), v) and np.allclose(g[..., 0].ravel(), gx)


def test_p1_tiny_run(tmp_path, monkeypatch):
    _write_init(tmp_path, monkeypatch)
    final, recs, summ = S2.train_p1(0, log=lambda s: None, budget=4*16*3000 + 32*3000, paths=16, calib_paths=32)
    assert summ["iterations"] == 4 and summ["total_steps"] <= 4*16*3000 + 32*3000
    assert final.offset is not None and len(final.offset) == 3001
    assert all(r["upd_kl"] <= S2.P1_KL + 1e-12 for r in recs if r.get("upd_mode") == "ce")


def test_p2_tiny_run(tmp_path, monkeypatch):
    monkeypatch.setenv("RARE_EVENTS_OUT", str(tmp_path))
    monkeypatch.setenv("GATED_VARIANT", "base")
    final, recs, summ = S2.train_p2(0, log=lambda s: None, max_outer=3, paths=(16, 8), gsteps=2, batch=4,
                                    calib_paths=32)
    assert len(recs) == 3 and summ["status"] == "stalled" and final.offset is not None


def test_p2_rollback_restores_snapshot(tmp_path, monkeypatch):
    """Scripted ESS: iteration 1 (learned control) validates, iteration 2 falls below 0.05 -> rollback to the
    iteration-1 snapshot, lr halved, the bad batch kept out of the pool."""
    monkeypatch.setenv("RARE_EVENTS_OUT", str(tmp_path))
    monkeypatch.setenv("GATED_VARIANT", "base")
    real, script = L.is_stats, iter([0.3, 0.3, 0.01, 0.3])

    def fake(lw, hit, p_ref=None):
        st = real(lw, hit, p_ref)
        if len(lw) == 16:
            st["ess_frac"] = next(script)
        return st
    monkeypatch.setattr(L, "is_stats", fake)
    _, recs, summ = S2.train_p2(2, log=lambda s: None, max_outer=4, paths=(16, 8), gsteps=1, batch=4, calib_paths=32)
    assert [r["rollback"] for r in recs] == [False, False, True, False]
    assert summ["rollbacks"] == 1 and recs[2]["lr"] == L.LR/2
    assert recs[2]["pool"] == recs[1]["pool"] == 2*24 and recs[3]["pool"] == 3*24   # bad batch kept out


def test_slices_0_to_5_hold_the_first_round():
    ts = S2.train_tasks()
    c = -(-len(ts)//18)
    assert c == 3 and all(s in S2.FIRST_SEEDS for _, _, s in ts[:6*c]) and len(ts[:6*c]) == 18
    assert [a for _, a, _ in ts[:3]] == ["p0", "p1", "p2"]


def test_p2_decay_and_rollback_lr_consistent(tmp_path, monkeypatch):
    """Inside the last 20 iterations (decay x 0.3), a rollback halves the rate in effect: 1e-3 -> 3e-4 -> 1.5e-4.
    The records hold the optimizer's actual lr."""
    monkeypatch.setenv("RARE_EVENTS_OUT", str(tmp_path))
    monkeypatch.setenv("GATED_VARIANT", "base")
    monkeypatch.setattr(L, "EPS0", 0.1)
    real, script = L.is_stats, iter([0.3, 0.3, 0.3, 0.01] + [0.3]*30)

    def fake(lw, hit, p_ref=None):
        st = real(lw, hit, p_ref)
        if len(lw) == 16:
            st["ess_frac"] = next(script)
        return st
    monkeypatch.setattr(L, "is_stats", fake)
    _, recs, summ = S2.train_p2(3, log=lambda s: None, max_outer=22, paths=(16, 8), gsteps=1, batch=4, calib_paths=32)
    lrs = [r["lr"] for r in recs]
    assert lrs[0] == L.LR and lrs[1] == L.LR
    assert abs(lrs[2] - 0.3*L.LR) < 1e-15                 # k = 2 = max_outer - 20: decay
    assert recs[3]["rollback"] and abs(lrs[3] - 0.15*L.LR) < 1e-15
    assert abs(summ["lr_end"] - 0.15*L.LR) < 1e-15


def test_p0_and_paired(tmp_path, monkeypatch):
    sc = _write_init(tmp_path, monkeypatch, seed=1)
    final, _, summ = S2.make_p0(1, calib_paths=32)
    assert summ["status"] == "done" and np.allclose(final.weights[0][0], sc.weights[0][0])
    vals = {"p1-0": np.array([1.0]*8 + [10.0]*2), "p0-0": np.array([1.0]*5 + [10.0]*5)}
    r = S2._paired(vals, (0,), 10, boots=200)
    assert abs(r["diff"] - 0.3) < 1e-12 and r["seeds"] == [0]


def test_p1_reports_polish_diagnostics(tmp_path, monkeypatch):
    _write_init(tmp_path, monkeypatch)
    _, _, summ = S2.train_p1(0, log=lambda s: None, budget=3*16*3000 + 32*3000, paths=16, calib_paths=32)
    for k in ("n_validated", "n_validated_updated", "validated_fraction", "no_polish", "kl_init_to_output"):
        assert k in summ
    assert summ["kl_init_to_output"] >= 0
