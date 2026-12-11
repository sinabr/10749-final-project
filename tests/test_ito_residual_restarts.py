"""Restarted paths (``ito_residual_restarts``): the recorder keeps the AMS stream and estimate of ``ito_residual``, collects restart
sources, restarts end at the horizon with a simulated outcome, outcome balancing, arm weights, and one tiny round
end to end."""
import json
import pickle

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("torch")

from studies.rare_events import ito_residual_restarts as subject, ito_residual as ito, diffusion_core, four_well


@pytest.fixture(scope="module")
def sd():
    return ito._sd()


def _recorded(sd, n=30, seed=1, cap=None, monkeypatch=None):
    if cap is not None:
        monkeypatch.setitem(subject.RESTART, "reservoir", cap)
    rec = subject.AnchorRecorder(sd.MODEL, np.random.default_rng(99), np.random.default_rng(98))
    value, cost = ito.ams_recorded(sd.MODEL, n, diffusion_core.x_score, np.random.default_rng(seed), rec, kill=0.1)
    return rec, value, cost


def test_recorder_keeps_ams_stream_and_collects_sources(sd, monkeypatch):
    M = sd.MODEL
    ref = four_well.ams(M, 30, diffusion_core.x_score, np.random.default_rng(1), kill=0.1)
    rec, value, cost = _recorded(sd, cap=25, monkeypatch=monkeypatch)
    assert value == ref.value and cost == ref.steps
    assert len(rec.reservoir) == 25 and rec.seen > 25
    assert len(rec.final) == (30 if value > 0 else 0)
    for path in rec.final + rec.reservoir:
        assert path.shape == (M.steps + 1, 2)
    # final-ensemble paths were copied before AMS moved on: most end in the target
    if rec.final:
        assert np.mean([path[-1, 0] > M.threshold for path in rec.final]) > 0.5
    quiet = subject.AnchorRecorder(M, np.random.default_rng(99), np.random.default_rng(98), visits=False)
    ito.ams_recorded(M, 30, diffusion_core.x_score, np.random.default_rng(1), quiet, kill=0.1)
    assert len(quiet.segments()) == 0 and len(quiet.final) == len(rec.final)


def test_hand_score_masks_the_loading_phase(sd):
    M = sd.MODEL
    x = np.array([0.3, 0.3])
    t = np.array([0.1, 2.0])
    v = subject.hand_score(x, np.zeros(2), t)
    if M.load is None:
        assert np.allclose(v, x)
    else:
        assert v[0] < M.a - 5 and v[1] == 0.3


def test_restart_segments(sd, monkeypatch):
    M = sd.MODEL
    for k, n in (("gate", 20), ("route", 30), ("term", 10)):
        monkeypatch.setitem(subject.RESTART, k, n)
    rec, _, _ = _recorded(sd)
    seg, info = subject.restart_segments(M, {"final": rec.final, "all": rec.reservoir}, np.random.default_rng(5))
    rg = subject.start_ranges(M)
    assert [info[k]["rollouts"] for k in rg] == [20, 30, 10]
    assert len(seg) == 2*50 + 10              # gate and route rollouts give a first and last segment, term gives one
    end = seg.start + seg.length
    at = ~np.isnan(seg.hit)
    assert np.all(at == (end == M.steps)) and set(np.unique(seg.hit[at])) <= {0.0, 1.0}
    assert at.sum() == 60                      # every rollout contributes exactly one horizon-ending segment
    first = ~at
    assert np.sum((seg.start[first] >= rg["gate"][0]) & (seg.start[first] < rg["gate"][1])) == 20
    assert np.sum((seg.start[first] >= rg["route"][0]) & (seg.start[first] < rg["route"][1])) == 30
    assert sum(info[k]["hits"] for k in rg) == int(np.nansum(seg.hit))
    assert info["restart_steps"] == sum(info[k]["steps"] for k in rg)
    real = seg.inc[np.arange(ito.L_SEG)[None, :] < seg.length[:, None]]
    assert abs(real.std()/M.noise_scale - 1) < 0.05
    seg2, info2 = subject.restart_segments(M, {"final": [], "all": rec.reservoir}, np.random.default_rng(6))
    assert info2["gate"]["from_final"] == 0 and info2["term"]["rollouts"] == 10


def test_balance_and_arm_weights(sd):
    M = sd.MODEL
    n = 300
    rng = np.random.default_rng(1)
    starts = rng.integers(0, M.steps - ito.L_SEG, n)
    hit = np.full(n, np.nan)
    hit[:40], hit[40:50] = 0.0, 1.0           # 40 misses, 10 hits at the horizon
    seg = ito.Segments(np.zeros((n, ito.L_SEG + 1, 2)), np.zeros((n, ito.L_SEG, 2)), starts, np.full(n, ito.L_SEG),
                      hit, np.ones(n))
    w = subject.balance_weights(seg)
    assert np.isclose(w[40:50].sum(), w[:40].sum()) and np.isclose(w[:50].sum(), 50) and np.all(w[50:] == 1)
    hit2 = hit.copy()
    hit2[41:50] = 0.0                          # 1 hit in 50: the cap binds
    w2 = subject.balance_weights(ito.Segments(seg.X, seg.inc, starts, seg.length, hit2, seg.w))
    assert w2[40] == subject.CLIP
    for arm in subject.ARMS:
        wa = subject.arm_weights(arm, seg)
        assert abs(wa.mean() - 1) < 1e-9 and np.all(wa > 0)
    assert np.allclose(subject.arm_weights("anchor", seg), w/w.mean())
    with pytest.raises(ValueError):
        subject.arm_weights("itoplain", seg)


def test_tasks_and_names():
    assert len(subject.tasks("train")) == 6 and len(subject.tasks("eval")) == 7*2 and len(subject.tasks("diag")) == 1
    assert subject.score_names()[0] == "oracle" and "anchor_phase-2" in subject.score_names()


def test_one_tiny_round_end_to_end(sd, tmp_path, monkeypatch):
    monkeypatch.setattr(subject, "out_dir", lambda: tmp_path)
    monkeypatch.setattr(subject, "ROUNDS", 0)
    monkeypatch.setattr(subject, "AMS_CAP", 40)
    monkeypatch.setattr(ito, "MAX_EPOCHS", 1)
    monkeypatch.setitem(ito.HARV, "runs", 1)
    monkeypatch.setitem(ito.HARV, "n", 20)
    monkeypatch.setitem(ito.HARV, "keep_visit", 0.002)
    monkeypatch.setattr(subject, "SOURCE_RUNS", 1)
    for k in ("gate", "route", "term"):
        monkeypatch.setitem(subject.RESTART, k, 10)
    rows = []
    recs = subject.train("anchor_phase", 0, log=rows.append)
    assert len(recs) == 1 and json.loads(rows[0])["round"] == 0
    r = recs[0]
    assert r["new_restart_segments"] >= 30 and r["source_runs"] == 1
    assert r["harvest_steps"] == r["ams_steps"] + r["source_steps"] + r["restart_steps"]
    assert r["pool"] == r["new_ams_segments"] + r["new_restart_segments"]
    sc = subject.load_score("anchor_phase-0-r0")
    x = np.array([-1.0, -0.8]), np.zeros(2), np.array([0.5, 1.01])
    assert np.all(np.isfinite(sc(*x)))
    assert pickle.loads(pickle.dumps(sc)) is not None
