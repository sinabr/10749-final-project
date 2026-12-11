"""Rotated 16-D gated diffusion: ambient chain = rotated hidden chain, generalized AMS = four_well.ams at D = 2."""
import math

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")

from studies.rare_events import highdim_core as h
from studies.rare_events import diffusion_core, gated_diffusion as g, four_well

# Small gated-diffusion test system from tests/test_gated_diffusion.py: 500 steps, p of a few percent.
SMALL = g.KickWell(eps=0.3, k=40.0, d=0.4, g0=4.0, gap2=0.5, gate=(0.2, 0.4), horizon=1.0, dt=2e-3)
LOADED = g.KickWell(eps=0.3, k=40.0, d=0.4, g0=4.0, gap2=0.5, gate=(0.3, 0.5), horizon=1.0, dt=2e-3,
                    load=(0.06, 0.2))


def _hidden_step(m, Z, code, xi):
    B = np.empty_like(Z)
    B[:, 0] = m.base.force(Z[:, 0], code)
    B[:, 1:] = -np.asarray(m.ks)*Z[:, 1:]
    return Z + B*m.dt + m.noise_scale*xi


def test_rotation_and_public_description():
    m = h.HDGate(SMALL)
    assert np.allclose(m.Q.T @ m.Q, np.eye(h.D), atol=1e-12)
    assert np.allclose(m.w, m.Q[:, 0]) and abs(np.linalg.norm(m.w) - 1) < 1e-12
    assert np.allclose(m.Q.T @ m.x0, np.r_[SMALL.x0[0], np.zeros(h.D - 1)], atol=1e-12)
    assert np.allclose(h.model("base").Q, h.model("preload").Q)          # the same fixed Q for both variants
    assert len(h.KS) == 15 and abs(h.KS[0] - 0.25) < 1e-12 and abs(h.KS[-1] - 16) < 1e-9
    # Q is generic: no ambient coordinate is the hidden x (largest |w_i| well below 1)
    assert np.max(np.abs(h.model().w)) < 0.8


def test_ambient_step_is_the_rotated_hidden_step():
    m = h.HDGate(LOADED)
    r = np.random.default_rng(0)
    Z = r.normal(size=(50, h.D))*0.3
    Z[:, 0] = r.uniform(LOADED.a - 0.3, LOADED.c + 0.3, 50)
    X = Z @ m.Q.T
    for code in sorted(set(m.codes.tolist())):
        xi = r.standard_normal((50, h.D))
        X1 = X + m.drift(X, code)*m.dt + m.noise_scale*xi
        assert np.allclose(X1 @ m.Q, _hidden_step(m, Z, code, xi @ m.Q), atol=1e-12)


def test_simulate_matches_hidden_recursion_with_staggered_starts():
    m = h.HDGate(SMALL)
    r = np.random.default_rng(1)
    start = np.array([0, 7, 200, 499])
    states = np.tile(m.x0, (4, 1)) + 0.05*r.standard_normal((4, h.D))
    noise = r.standard_normal((4, m.steps, h.D))
    traj = h.simulate(m, states, start, noise)
    for i, j in enumerate(start):
        Z = (states[i] @ m.Q)[None]
        assert np.allclose(traj[i, :j + 1], states[i])
        for s_ in range(j, m.steps):
            Z = _hidden_step(m, Z, int(m.codes[s_]), (noise[i, s_] @ m.Q)[None])
        assert np.allclose(traj[i, -1] @ m.Q, Z[0], atol=1e-10)


def test_ams_is_s0_routes_ams_at_d2_identity():
    """D = 2, Q = I, k_1 = ky is the 2-D gated diffusion itself. The same seed gives the same AMS run as four_well.ams."""
    m = h.HDGate(SMALL, d=2, ks=(SMALL.ky,), identity=True)
    for seed in range(3):
        a = four_well.ams(SMALL, 20, diffusion_core.x_score, np.random.default_rng(seed), kill=0.1)
        b = h.ams(m, 20, h.hand_score(m, "proj"), np.random.default_rng(seed), kill=0.1)
        assert (a.value, a.steps, a.iterations) == (b.value, b.steps, b.iterations)


def test_hand_score_and_path_scores():
    m = h.model("preload")
    r = np.random.default_rng(5)
    X = r.normal(size=(7, 3, h.D))
    t = np.zeros((7, 3))
    assert np.allclose(h.hand_score(m, "proj")(X, t), (X @ m.Q)[..., 0])
    # the target gets +inf in path_scores, nothing else
    traj = np.tile(m.x0, (2, m.steps + 1, 1))
    traj[1, -1] = (m.threshold + 0.1)*m.w
    S = h.path_scores(m, h.hand_score(m, "proj"), traj)
    assert np.isinf(S[1, -1]) and np.isfinite(S[0]).all() and np.isfinite(S[1, :-1]).all()
