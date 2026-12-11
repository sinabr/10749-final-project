"""Tests for the time offsets of control-learning models (studies/rare_events/time_offset.py). No exact committor is used
here."""
from dataclasses import replace

import numpy as np
import pytest

from studies.rare_events import control_learning as L
from studies.rare_events import time_offset as T


def _score(seed=0, gain=3.0):
    rng = np.random.default_rng(seed)
    m = L.base_model()
    net = L._net(6, seed)
    sc = L._to_score(net, np.zeros(6), np.ones(6), L._model_kw(m))
    sc.weights = [(w*gain if i == 0 else w, b) for i, (w, b) in enumerate(sc.weights)]
    sc.weights[-1] = (sc.weights[-1][0]*5.0, sc.weights[-1][1] + rng.normal())
    return sc


def test_rescaled_multiplies_output_and_drops_offset():
    sc = _score()
    sc.offset = np.ones(3001)
    x, y, t = np.array([-1.0, -0.5]), np.array([0.0, 0.1]), np.array([0.5, 1.01])
    raw = T.with_offset(sc, None)
    r = T.rescaled(sc, 1.7)
    assert np.allclose(r(x, y, t), 1.7*raw(x, y, t))
    assert np.allclose(r.value_grad(x, y, t)[1], 1.7*raw.value_grad(x, y, t)[1])
    assert getattr(sc, "offset") is not None     # the original is untouched


def test_with_offset_shifts_value_per_step_not_gradient():
    sc = T.with_offset(_score(), None)
    c = np.linspace(-2, 3, 3000)
    s2 = T.with_offset(sc, c)
    x, y, t = np.array([-1.0, -0.9]), np.array([0.0, 0.0]), np.array([0.0, 1.5])
    v0, gx0, _ = sc.value_grad(x, y, t)
    v1, gx1, _ = s2.value_grad(x, y, t)
    assert np.allclose(v1 - v0, [c[0], c[1500]]) and np.allclose(gx0, gx1)


@pytest.fixture(scope="module")
def paths():
    m = L.base_model(0.4)
    sc = T.with_offset(_score(1), None)
    r = L.simulate(m, 160, np.random.default_rng(5), L.learned_control(sc, m.eps), keep=True)
    return m, sc, r


def test_suffix_sum_at_step0_is_minus_log_likelihood_ratio(paths):
    m, sc, r = paths
    V, S = T.path_terms(sc, r["X"], r["xiP"], m.eps, m.dt)
    assert np.allclose(S[:, 0], -r["log_w"], atol=1e-8)
    assert np.allclose(V[:, 5], sc(r["X"][:, 5, 0], r["X"][:, 5, 1], np.full(160, 5*m.dt)))


def test_ceoff_equals_control_learning_ce_offset(paths):
    m, sc, r = paths
    assert r["hit"].sum() >= 2
    c_ce, _ = L.ce_offset(sc, m, np.random.default_rng(5), 160)
    V, S = T.path_terms(sc, r["X"], r["xiP"], m.eps, m.dt)
    off = T.offsets(V, S, r["hit"], r["log_w"])
    assert np.allclose(off["ceoff"], c_ce[:-1], atol=1e-9)


def test_suffix_calibration_matches_is_estimate_at_step0(paths):
    """At n = 0 every path starts at x0, so sum_i exp(v + c_0) = sum_i Z_i0 means exp(v(0, x0) + c_0) = p_hat_IS."""
    m, sc, r = paths
    V, S = T.path_terms(sc, r["X"], r["xiP"], m.eps, m.dt)
    off = T.offsets(V, S, r["hit"], r["log_w"])
    st = L.is_stats(r["log_w"], r["hit"])
    assert abs(V[0, 0] + off["suffix"][0] - st["log_p_hat"]) < 1e-8


def test_slice_tasks_cover_every_block_once():
    ts = T.slice_tasks()
    ams = [(t["variant"], t["score"], r) for t in ts if t["kind"] == "ams" for r in t["reps"]]
    assert len(ams) == len(set(ams)) == 2*(1 + 15)*T.EB_REPS
    assert sum(t["kind"] == "diag" for t in ts) == 2
