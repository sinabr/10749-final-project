"""Tests for backward-equation residual training without labels on the switch (studies/rare_events/switch_residual.py)."""
from __future__ import annotations

import inspect

import numpy as np

from studies.rare_events import switch_residual as subject


def _net(seed=0):
    import torch
    torch.set_default_dtype(torch.float64)
    return subject.build_net(subject.CFG, seed)


def _states(rng, m=200):
    x = np.zeros((m, 5), dtype=np.int64)
    x[:, 0] = rng.integers(0, 60, m)
    x[:, 1] = rng.integers(0, 60, m)
    op = rng.integers(0, 3, m)
    x[np.arange(m), 2 + op] = 1
    t = rng.uniform(0, subject.READ_AT - 0.01, m)
    return x, t


def test_problem_is_switch():
    from stochsim.science.stochastic.toggle import ToggleProtocol
    p = subject.stage_problem(subject.R1_PULSE_END)
    ref = ToggleProtocol(pulse_at=10.0, pulse_end=70.0, read_at=80.0, threshold=10)
    assert p.timeline == ref.timeline()
    assert np.array_equal(p.x0, ref.initial_state())
    from studies.rare_events import headroom
    assert "ToggleProtocol(pulse_at=10.0, pulse_end=70.0, read_at=80.0, threshold=10)" in inspect.getsource(headroom._r1)
    assert subject.read_cursor(p) == 2


def test_numpy_score_matches_torch():
    import torch
    net = _net(1)
    x, t = _states(np.random.default_rng(0))
    model = subject.export(net, 55.0, 2)
    ln = model.log_q(x, t)
    lt = subject.log_q_torch(net, torch.tensor(x), torch.tensor(t), 55.0).detach().numpy()
    assert np.allclose(ln, lt, rtol=1e-10, atol=1e-10)


def test_terminal_map_is_exact():
    model = subject.export(_net(2), 70.0, 2)
    x = np.array([[5, b, 0, 0, 1] for b in range(0, 21)], dtype=np.int64)
    near = model.log_q(x, np.full(len(x), subject.READ_AT - 1e-12))
    assert np.all(np.abs(near[:11]) < 1e-9)            # B <= 10: q(x, T) = 1
    assert np.all(near[11:] < -25)                     # B > 10: log q -> -inf like m log tau
    assert np.all(np.diff(near[11:]) < 0)


def test_continuous_across_pulse_edges():
    model = subject.export(_net(3), 70.0, 2)
    x, _ = _states(np.random.default_rng(1), 50)
    for edge in (subject.PULSE_AT, 70.0):
        a = model.log_q(x, np.full(len(x), edge - 1e-9))
        b = model.log_q(x, np.full(len(x), edge + 1e-9))
        assert np.allclose(a, b, atol=1e-6)


def test_residual_matches_numpy():
    """rho from the torch residual equals a direct NumPy evaluation (finite-difference dl/dt, explicit neighbours)."""
    net = _net(4)
    pe = 70.0
    model = subject.export(net, pe, 2)
    p = subject.stage_problem(pe)
    network = p.network
    x, t = _states(np.random.default_rng(2), 100)
    t = np.where(np.abs(t - pe) < 0.01, t + 0.05, t)
    t = np.where(np.abs(t - subject.PULSE_AT) < 0.01, t + 0.05, t)
    c = subject.Colloc(network, x, t, pe)
    rho, _ = subject.residual(net, c, create_graph=False)
    h = 1e-6
    dl = (model.log_q(x, t + h) - model.log_q(x, t - h))/(2*h)
    a = network.propensities(x, subject.condition_at(network, t, pe), np.ones(len(x)))
    l0 = model.log_q(x, t)
    S = np.zeros(len(x))
    for j in range(network.change.shape[0]):
        nb = np.maximum(x + network.change[j], 0)
        on = a[:, j] > 0
        S[on] += a[on, j]*np.exp(model.log_q(nb[on], t[on]) - l0[on])
    R = dl + S - a.sum(axis=1)
    D = np.abs(dl) + S + a.sum(axis=1)
    assert np.allclose(rho.numpy(), R/D, atol=1e-5)


def test_forward_difference_matches_autograd():
    net = _net(6)
    network = subject.stage_problem(55.0).network
    x, t = _states(np.random.default_rng(7), 300)
    t = np.concatenate([t, subject.READ_AT - np.exp(np.linspace(np.log(1e-3), np.log(10), 50))])
    x = np.concatenate([x, x[:50]])
    c = subject.Colloc(network, x, t, 55.0)
    fd, _ = subject.residual(net, c, create_graph=False)
    ad, _ = subject.residual(net, c, create_graph=False, exact_dt=True)
    assert np.max(np.abs(fd.numpy() - ad.numpy())) < 1e-4


def test_conditions_and_phases():
    network = subject.stage_problem(70.0).network
    t = np.array([0.0, 9.99, 10.0, 50.0, 69.99, 70.0, 79.0])
    c = subject.condition_at(network, t, 70.0)
    ind, base = network.condition_index("induced"), network.condition_index("base")
    assert c.tolist() == [base, base, ind, ind, ind, base, base]
    assert subject.phase_at(t, 70.0).tolist() == [0, 0, 1, 1, 1, 2, 2]
    w = subject.phase_weights(np.array([1.0, 20, 30, 40, 50, 75]), 70.0)
    assert abs(w.mean() - 1) < 1e-6 and w[0] > w[1]


def test_schedules():
    s = subject.arm_schedule("pinn2", subject.CFG)
    assert [p for p, _ in s] == list(subject.CURRICULUM) and s[-1][0] == subject.R1_PULSE_END
    n = subject.arm_schedule("nocurr", subject.CFG)
    assert n == [(subject.R1_PULSE_END, sum(r for _, r in s))]
    assert subject.arm_schedule("pinn2", dict(subject.CFG, rounds=(1, 1)))[-1][0] == subject.R1_PULSE_END


def test_training_is_label_free():
    """No exact references are reachable from the training code path."""
    forbidden = ("headroom.system", "oracle", "truth", "backward(space", "forward(space", "import backward", "fsp", "CommittorScore", "_exact_logit")
    for fn in (subject.train, subject._optimize, subject._refresh, subject.rar_select, subject.candidates, subject.terminal_points,
               subject.base_points, subject.loss_fn, subject.residual, subject.stage_problem, subject._hand_guide, subject.diag_harvest):
        src = inspect.getsource(fn)
        for word in forbidden:
            assert word not in src, (fn.__name__, word)


def test_rar_select_and_candidates():
    rng = np.random.default_rng(3)
    net = _net(5)
    network = subject.stage_problem(40.0).network
    px, pt = _states(rng, 300)
    cx, ct = subject.candidates(network, px, pt, 400, 40.0, rng, subject.CFG)
    assert cx.shape == (400, 5) and np.all(cx >= 0) and np.all((ct >= 0) & (ct < subject.READ_AT))
    x, t, rms = subject.rar_select(net, network, cx, ct, 50, 40.0, rng)
    assert x.shape == (50, 5) and np.isfinite(rms)
    tx, tt = subject.terminal_points(px, pt, 100, 40.0, rng)
    assert np.all(subject.READ_AT - tt <= 10.0 + 1e-9) and np.all(subject.READ_AT - tt >= subject.TAU_MIN - 1e-12)

