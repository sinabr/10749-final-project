"""Short segments (``ito_residual_short``): tiling keeps the paths and outcomes, the short-window residual equals the
``ito_residual`` residual on the same window, the one-step terminal example, a bias check at the exact committor,
and one tiny round end to end."""
import json
import pickle

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("torch")

from studies.rare_events import ito_residual_restarts as anc, ito_residual_short as subject, ito_residual as ito, diffusion_core


@pytest.fixture(scope="module")
def sd():
    return ito._sd()


@pytest.fixture(scope="module")
def paths(sd):
    """Replica paths of one small x-guided AMS run: final ensemble (if any) and reservoir."""
    M = sd.MODEL
    rec = anc.AnchorRecorder(M, np.random.default_rng(9), np.random.default_rng(8), visits=False)
    ito.ams_recorded(M, 30, diffusion_core.x_score, np.random.default_rng(3), rec, kill=0.1)
    return rec


def _segs(sd, paths, starts):
    M = sd.MODEL
    P = paths.reservoir + paths.final
    return ito.Segments.concat([ito.segments_from(M, P[i % len(P)].astype(float), [s], 1.0)
                               for i, s in enumerate(starts)])


def test_tile_keeps_states_noise_and_outcomes(sd, paths):
    M = sd.MODEL
    starts = [0, 37, 995, M.steps - 100, M.steps - 63, M.steps - 7]
    seg = _segs(sd, paths, starts)
    W = subject.tile(seg, 5)
    assert W.X.shape[1:] == (6, 2) and W.inc.shape[1:] == (5, 2)
    assert len(W) == int(np.sum((seg.length + 4)//5))
    # every step of every source segment appears in exactly one window, with its noise
    assert np.isclose(np.abs(W.inc).sum(), np.abs(seg.inc).sum())
    src = np.repeat(np.arange(len(seg)), (seg.length + 4)//5)    # windows come in source order
    for i in range(len(seg)):
        mine = np.flatnonzero(src == i)
        assert W.length[mine].sum() == seg.length[i]
        for j in mine:
            o = W.start[j] - seg.start[i]
            ln = W.length[j]
            assert np.allclose(W.X[j, :ln + 1], seg.X[i, o:o + ln + 1])
            assert np.allclose(W.X[j, ln:], seg.X[i, o + ln])          # padding repeats the end state
            assert np.all(W.inc[j, ln:] == 0)
    at = ~np.isnan(W.hit)
    assert np.all(at == (W.start + W.length == M.steps))
    assert at.sum() == np.sum(~np.isnan(seg.hit))
    assert np.nansum(W.hit) == np.nansum(seg.hit)
    # the gate [1000, 1030) holds window starts from the segment that spans it
    assert np.sum((W.start >= 1000) & (W.start < 1030)) == 6


def test_short_residual_equals_ito_residual_on_same_window(sd, paths):
    """A 5-step window padded to 5 gives the same residual as the same window padded to the 100 of ``ito_residual``, both eps."""
    M = sd.MODEL
    seg = _segs(sd, paths, [10, 1000, 2000, M.steps - 100, M.steps - 3])
    W = subject.tile(seg, 5)
    rng = np.random.default_rng(0)
    f5 = rng.uniform(0.05, 0.95, (len(W), 6))
    g5 = rng.normal(0, 3, (len(W), 6, 2))
    # the same windows padded to 100 steps
    X100 = np.concatenate([W.X, np.repeat(W.X[:, -1:], 95, axis=1)], axis=1)
    I100 = np.concatenate([W.inc, np.zeros((len(W), 95, 2))], axis=1)
    W100 = ito.Segments(X100, I100, W.start, W.length, W.hit, W.w)
    f100 = np.concatenate([f5, np.repeat(f5[:, -1:], 95, axis=1)], axis=1)
    g100 = np.concatenate([g5, np.repeat(g5[:, -1:], 95, axis=1)], axis=1)
    for eps in (1e-2, 1e-8):
        a = subject.residual(M, f5, g5, W, eps)
        b = ito.residual_terms(M, f100, g100, W100, eps=eps)
        assert np.allclose(a, b, rtol=1e-12, atol=1e-12)
    assert ito.L_SEG == 100                     # the context manager restores the ito_residual global


def test_one_step_terminal_example(sd):
    """The one-step terminal example (q = 0.5, one step to the horizon): at eps = 1e-8 the loss at the true gradient is
    about 281.6 and a gradient about 5x too steep gives about 81. Larger eps shrinks but does not remove the bias."""
    M = sd.MODEL
    r8 = subject.one_step_example(1e-8, M.eps, M.dt, n=100_001)
    assert abs(r8["loss_at_true"] - 281.6) < 1.5 and abs(r8["min_loss"] - 81.3) < 1.5
    assert 4 < r8["argmin_g_over_true"] < 7
    r2 = subject.one_step_example(1e-2, M.eps, M.dt, n=100_001)
    assert r2["loss_at_true"] < 15 and 1 < r2["argmin_g_over_true"] < r8["argmin_g_over_true"]


def test_bias_table_is_evaluation_only(sd, paths):
    """Uses the exact committor inside the test: the table has every cell, finite losses, and gate windows
    of 2 steps have a smaller mean loss than of 100 steps at either eps."""
    M = sd.MODEL
    q = sd.reference()["committor"]
    fin = paths.final if paths.final else paths.reservoir
    tab = subject.bias_table(q, M, fin, paths.reservoir, np.random.default_rng(1), Ls=(2, 100), n_gate=40, n_term=40)
    cells = {(c["set"], c["L"], c["eps"]): c for c in tab["cells"]}
    assert all(np.isfinite(c["mean_loss"]) for c in cells.values())
    for eps in (1e-2, 1e-8):
        assert cells[("gate", 2, eps)]["mean_loss"] < cells[("gate", 100, eps)]["mean_loss"]
        assert cells[("gate", 2, eps)]["argmin_s"] in (-0.2, -0.1, 0.0, 0.1, 0.2)


def test_tasks_and_names():
    assert len(subject.tasks("train")) == 6 and len(subject.tasks("eval")) == 7*2 and len(subject.tasks("diag")) == 1
    assert subject.score_names()[0] == "oracle" and "short_eps8-2" in subject.score_names()
    assert subject.EPS == {"short_eps2": 1e-2, "short_eps8": 1e-8} and subject.BATCH_STEPS == 10_000


def test_one_tiny_round_end_to_end(sd, tmp_path, monkeypatch):
    monkeypatch.setattr(subject, "out_dir", lambda: tmp_path)
    monkeypatch.setattr(anc, "AMS_CAP", 40)
    monkeypatch.setitem(ito.HARV, "runs", 1)
    monkeypatch.setitem(ito.HARV, "n", 20)
    monkeypatch.setitem(ito.HARV, "keep_visit", 0.002)
    monkeypatch.setattr(anc, "SOURCE_RUNS", 1)
    for k in ("gate", "route", "term"):
        monkeypatch.setitem(anc.RESTART, k, 10)
    rows = []
    recs = subject.train("short_eps2", 0, log=rows.append, rounds=0, max_epochs=1)
    assert len(recs) == 1 and json.loads(rows[0])["round"] == 0
    r = recs[0]
    assert r["eps"] == 1e-2 and r["batch"] == 2000
    assert r["pool"] == r["new_windows"] and r["pool_gate_starts"] > 0
    assert r["pool_ending_at_horizon"] >= 30 and 0 <= r["share_target_ending"] < 1
    sc = subject.load_score("short_eps2-0-r0")
    x = np.array([-1.0, -0.8]), np.zeros(2), np.array([0.5, 1.01])
    assert np.all(np.isfinite(sc(*x)))
    assert pickle.loads(pickle.dumps(sc)) is not None
