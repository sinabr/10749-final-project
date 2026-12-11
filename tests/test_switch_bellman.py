"""Bellman targets on the switch (switch_bellman): window grid, label arithmetic, row selection, the stitched
value, rollouts that end exactly at the window end, and a training entry point that takes no exact committor."""
import inspect

import numpy as np

from studies.rare_events import switch_bellman as td


def test_window_grid_and_assignment():
    starts, ends = td.window_grid(80.0, 5.0)
    assert len(starts) == 16 and starts[0] == 0 and ends[-1] == 80.0 and np.all(ends - starts == 5.0)
    w = td.window_of(np.array([0.0, 4.99, 5.0, 69.9, 70.0, 79.99, 80.0]), starts)
    assert w.tolist() == [0, 0, 1, 13, 14, 15, 15]


def test_row_logmean_ess_and_zeros():
    lv = np.log(np.array([1e-30, 1e-30, 1e-30, 1e-30, 0.5, 0.5, 1.0, 1e-300]))
    lv = np.concatenate([lv, [-np.inf, -np.inf]])
    owner = np.array([0, 0, 0, 0, 1, 1, 2, 2, 3, 3])
    lm, ess, cnt = td.row_logmean(lv, owner, 4)
    assert abs(lm[0] - np.log(1e-30)) < 1e-9 and abs(ess[0] - 4) < 1e-9          # no underflow at 1e-30
    assert abs(lm[1] - np.log(0.5)) < 1e-12 and abs(ess[1] - 2) < 1e-12
    assert abs(lm[2] - np.log(0.5)) < 1e-9 and abs(ess[2] - 1) < 1e-9            # one rollout carries the mean
    assert lm[3] == -np.inf and ess[3] == 0 and cnt.tolist() == [4, 2, 2, 2]


def test_logit_from_log_floor_and_range():
    y = td.logit_from_log(np.array([-np.inf, np.log(1e-30), np.log(0.5), 0.0]), -40.0)
    assert y[0] == -40 and y[1] == -40                  # log q = -69 is clipped to the floor
    assert abs(y[2]) < 1e-12 and y[3] == 40
    assert abs(td.logit_from_log(np.array([np.log(1e-5)]), -40.0)[0] - (np.log(1e-5) - np.log1p(-1e-5))) < 1e-12


def test_select_rows_stratifies_each_window():
    rng = np.random.default_rng(0)
    win = np.repeat(np.arange(4), 100)
    g = rng.normal(size=400)
    g[:30] = -1e300                                     # window 0 has a guide = -inf group
    pick = td.select_rows(g, win, rng, labels=40, bins=4, n_windows=4)
    assert len(np.unique(pick)) == len(pick)
    counts = np.bincount(win[pick], minlength=4)
    assert np.all(counts >= 8) and np.all(counts <= 10)
    assert np.sum(g[pick] <= -1e299) == 2               # 10 per window / 5 groups in window 0
    top = [np.sort(g[win == k])[-25:].min() for k in range(1, 4)]
    assert all(np.sum((win[pick] == k) & (g[pick] >= top[k - 1])) >= 2 for k in range(1, 4))


def test_rollouts_end_at_window_end_and_read_only_in_last_window():
    problem = td.r1_problem()
    starts, ends = td.window_grid(problem.timeline.horizon, 5.0)
    ens = problem.ensemble(3)
    ens.t[:] = [1.0, 67.0, 77.0]
    ens.cursor[:] = [0, 1, 2]
    from stochsim.science.stochastic import Ensemble
    win = td.window_of(ens.t, starts)
    owner, end, hit, rx = td.simulate_to_window_end(problem, ens, np.arange(3), win, ends,
                                                    np.random.default_rng(1), 4)
    assert isinstance(end, Ensemble) and len(end) == 12 and rx > 0
    expect = {0: 5.0, 1: 70.0, 2: 80.0}
    for o, t, c in zip(owner, end.t, end.cursor):
        assert t == expect[int(o)]
    assert set(end.cursor[owner == 1]) == {2}           # the pulse-end event at 70 was applied
    assert not hit[owner != 2].any()                     # the read happens only in the last window
    assert set(end.cursor[owner == 2]) <= {3}


def test_window_value_stitches_and_guards():
    problem = td.r1_problem()
    starts, _ = td.window_grid(80.0, 5.0)
    models = [td._Constant(-k) for k in range(16)]
    v = td.WindowValue(models, starts, td.read_cursor(problem))
    ens = problem.ensemble(3)
    ens.t[:] = [2.0, 72.0, 80.0]
    ens.cursor[:] = [0, 2, 3]
    out = v(ens, np.arange(3))
    assert out[0] == 0 and out[1] == -14 and out[2] == -1e300


def test_training_has_no_exact_committor_and_problem_matches_headroom():
    assert "oracle" not in inspect.signature(td.train).parameters
    src = inspect.getsource(td.train) + inspect.getsource(td.backward_fit) + inspect.getsource(td.r1_problem)
    for word in ("headroom.system", "oracle", "backward(", "forward(", "CommittorScore", "truth"):
        assert word not in src
    import studies.rare_events.headroom as headroom
    assert "ToggleProtocol(pulse_at=10.0, pulse_end=70.0, read_at=80.0, threshold=10)" in inspect.getsource(headroom._r1)
    p = td.r1_problem()
    assert p.timeline.horizon == 80.0 and td.read_cursor(p) == 2 and p.x0.tolist() == [[40, 0, 0, 1, 0]]


def test_task_lists():
    assert len(td.tasks("train")) == len(td.ARMS)*len(td.SEEDS)
    assert len(td.tasks("eval")) == len(td.score_names())*(td.REPS//td.BLOCK)
