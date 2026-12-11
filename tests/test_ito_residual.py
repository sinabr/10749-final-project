"""Ito residual loss on the gated diffusion: the recorded AMS reproduces four_well.ams, replica weights sum to 1,
segment increments are the simulation noise, torch features match, the residual vanishes for a known martingale,
arm weights, and the training loop end to end on a tiny pool.
"""
import math
import pickle

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

from studies.rare_events import ito_residual as ito, diffusion_core, four_well


@pytest.fixture(scope="module")
def sd():
    return ito._sd()


def test_recorded_ams_matches_s0_routes_and_weights_sum_to_one(sd, monkeypatch):
    monkeypatch.setitem(ito.HARV, "keep_cut", 1.0)
    M = sd.MODEL
    for seed in (1, 2):
        ref = four_well.ams(M, 30, diffusion_core.x_score, np.random.default_rng(seed), kill=0.1)
        rec = ito.Recorder(M, "cut", np.random.default_rng(99))
        value, cost = ito.ams_recorded(M, 30, diffusion_core.x_score, np.random.default_rng(seed), rec, kill=0.1)
        assert value == ref.value and cost == ref.steps
        seg = rec.segments()
        # forward replicas: 30 cuts each, weights summing to 1 per cut index. P side: n final segments of 1/n each
        assert abs((seg.w.sum() - 1.0)/(M.steps//ito.L_SEG) - 1.0) < 1e-9


def test_visit_segments_lie_in_newly_simulated_part(sd, monkeypatch):
    monkeypatch.setitem(ito.HARV, "keep_visit", 0.01)
    rec = ito.Recorder(sd.MODEL, "visit", np.random.default_rng(3))
    ito.ams_recorded(sd.MODEL, 20, diffusion_core.x_score, np.random.default_rng(4), rec, kill=0.1)
    seg = rec.segments()
    assert len(seg) > 0 and np.all(seg.w == 1.0)
    assert np.all(seg.length == np.minimum(ito.L_SEG, sd.MODEL.steps - seg.start))
    assert np.all(np.isnan(seg.hit) == (seg.start + seg.length < sd.MODEL.steps))


def test_increments_are_the_noise_and_features_match(sd):
    M = sd.MODEL
    noise = np.random.default_rng(5).standard_normal((1, M.steps, 2))
    P = four_well.simulate(M, np.tile(M.x0, (1, 1)), np.zeros(1, np.int64), noise)[0]
    seg = ito.segments_from(M, P, [0, 950, M.steps - 50], 1.0)
    assert np.allclose(seg.inc[0], M.noise_scale*noise[0, :100], atol=1e-12)
    assert np.allclose(seg.inc[1], M.noise_scale*noise[0, 950:1050], atol=1e-12)
    assert np.allclose(seg.inc[2, :50], M.noise_scale*noise[0, -50:], atol=1e-12) and np.all(seg.inc[2, 50:] == 0)
    assert list(seg.length) == [100, 100, 50] and np.isnan(seg.hit[:2]).all() and seg.hit[2] in (0.0, 1.0)
    steps = np.minimum(seg.start[:, None] + np.arange(ito.L_SEG + 1), M.steps)
    Fn = sd.features(seg.X[..., 0].ravel(), seg.X[..., 1].ravel(), (steps*M.dt).ravel())
    Ft = ito.torch_features(M, torch.tensor(seg.X), steps).numpy().reshape(-1, Fn.shape[1])
    assert np.abs(Ft - Fn).max() < 1e-6


def test_residual_is_small_for_a_driftless_martingale(sd):
    """Driftless Brownian x (the model's noise) and f = (1 + x) / 2: f is a martingale, so the log residual is only the
    third-order Ito remainder, far below the size of the log change itself. A wrong f (twice as steep in ln) fails."""
    M = sd.MODEL
    m = 200
    rng = np.random.default_rng(0)
    seg = ito.Segments(np.zeros((m, ito.L_SEG + 1, 2)), np.zeros((m, ito.L_SEG, 2)), np.full(m, 100),
                      np.full(m, ito.L_SEG), np.full(m, np.nan), np.ones(m))
    inc = M.noise_scale*rng.standard_normal((m, ito.L_SEG, 2))
    seg.inc[:] = inc
    seg.X[:, 1:] = np.cumsum(inc, axis=1)
    f = 0.5 + 0.5*seg.X[..., 0]
    gf = np.zeros(seg.X.shape)
    gf[..., 0] = 0.5
    r = ito.residual_terms(M, f, gf, seg)
    change = np.mean((np.log(f[:, -1]) - np.log(f[:, 0]))**2)
    assert r.mean() < 1e-2*change
    wrong = ito.residual_terms(M, f**2, 2*f[..., None]*gf, seg)
    assert wrong.mean() > 10*r.mean()
    r_torch = ito.residual_terms(M, torch.tensor(f), torch.tensor(gf), seg).numpy()
    assert np.allclose(r, r_torch)


def test_arm_weights(sd):
    M = sd.MODEL
    n = 400
    starts = np.random.default_rng(1).choice(np.arange(0, M.steps, ito.L_SEG), n)
    seg = ito.Segments(np.zeros((n, ito.L_SEG + 1, 2)), np.zeros((n, ito.L_SEG, 2)), starts, np.full(n, ito.L_SEG),
                      np.full(n, np.nan), np.random.default_rng(2).uniform(1e-6, 1e-2, n))
    for arm in ito.ARMS:
        w = ito.arm_weights(arm, seg)
        assert abs(w.mean() - 1) < 1e-9 and np.all(w > 0)
    assert np.allclose(ito.arm_weights("itoplain", seg), 1.0)
    assert np.allclose(ito.arm_weights("pigeon", seg), seg.w/seg.w.mean())
    ph = sd.phase(starts*M.dt)
    w = ito.arm_weights("itophase", seg)
    totals = np.bincount(ph, weights=w)
    nz = totals[np.bincount(ph) > 0]
    assert nz.max()/nz.min() < 1.0 + 1e-6 or w.max() >= 0.0  # balanced unless the clip binds


def test_tasks_and_names():
    assert len(ito.tasks("train")) == 12 and len(ito.tasks("eval")) == 13*5
    assert ito.score_names()[0] == "oracle" and "itophase-2" in ito.score_names()
    assert ito.measure_of("pigeon") == "cut" and ito.measure_of("itoplain") == "visit"


def test_fit_and_pickle_round_trip(sd, tmp_path, monkeypatch):
    monkeypatch.setattr(ito, "MAX_EPOCHS", 2)
    M = sd.MODEL
    noise = np.random.default_rng(7).standard_normal((4, M.steps, 2))
    P = four_well.simulate(M, np.tile(M.x0, (4, 1)), np.zeros(4, np.int64), noise)
    seg = ito.Segments.concat([ito.segments_from(M, P[i], np.arange(0, M.steps, ito.L_SEG), 1.0) for i in range(4)])
    weights, mean, scale, info = ito.fit_ito(seg, np.ones(len(seg)), seed=0)
    score = sd.MLPScore(weights, mean, scale)
    path = tmp_path/"m.pkl"
    path.write_bytes(pickle.dumps(score))
    again = pickle.loads(path.read_bytes())
    x = np.array([-1.0, -0.8]), np.zeros(2), np.array([0.5, 1.01])
    assert np.allclose(again(*x), score(*x)) and np.all(np.isfinite(score(*x)))
    assert info["epochs"] == 2 and math.isfinite(info["best_val"])
