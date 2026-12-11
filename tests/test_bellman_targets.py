"""Bellman targets on the gated diffusion (bellman_targets): windows respect the protocol, rollouts match four_well.simulate, the
rollout-mean statistics and bias correction, the stitched guide and its pickling, and the recursion recovers a
known committor (driftless diffusion, q = Phi) with no labels."""
import math
import pickle
from dataclasses import dataclass

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("torch")
from scipy.special import log_ndtr

from studies.rare_events import bellman_targets as bt, four_well


@dataclass(frozen=True)
class Toy:
    """Driftless x (q is Phi in closed form for the chain), passive OU y, a two-edge protocol (no effect)."""
    eps: float = 0.1
    dt: float = 1e-3
    horizon: float = 0.12
    edges: tuple = (0.05, 0.06)
    threshold: float = 0.3
    window_phase: int = 1

    @property
    def steps(self):
        return int(round(self.horizon/self.dt))

    @property
    def noise_scale(self):
        return math.sqrt(2*self.eps*self.dt)

    def step_tilts(self):
        return np.zeros(self.steps, dtype=np.int64)

    def drift(self, x, y, h):
        return np.zeros_like(np.asarray(x, float)), -2.0*np.asarray(y, float)


def toy_features(x, y, t):
    x, y, t = (np.asarray(v, float).ravel() for v in (x, y, t))
    return np.column_stack([x, y, t/Toy().horizon]).astype(np.float32)


def test_windows_follow_protocol_and_rollouts_stay_inside():
    for model in (bt.sd.MODEL, Toy()):
        e = bt.windows(model)
        prot = bt.protocol_steps(model)
        assert e[0] == 0 and e[-1] == model.steps and np.all(np.diff(e) > 0)
        assert set(prot.tolist()) <= set(e.tolist())
        lens = np.diff(e)
        assert lens[-1] == bt.W_OTHER
        k_gate = bt.window_of(e, int(round(model.edges[-2]/model.dt)))
        assert lens[k_gate] == bt.W_GATE
        s = np.arange(model.steps)
        end = bt.rollout_end(model, e, s)
        k = bt.window_of(e, s)
        assert np.all(end >= e[k + 1])                      # the target uses only later windows
        nxt = prot[np.searchsorted(prot, s, side="right")]
        assert np.all(end <= nxt)                           # never across a protocol edge
        assert np.all((end == model.steps) == (k == len(e) - 2))   # only the horizon window reaches N


class _FixedNoise:
    def __init__(self, noise):
        self.noise, self.s = noise, 0

    def standard_normal(self, shape):
        out = self.noise[self.s].reshape(2, 1)
        self.s += 1
        return out


def test_rollout_matches_s0_routes_simulate():
    M = bt.sd.MODEL
    noise = np.random.default_rng(0).standard_normal((1, M.steps, 2))
    for a, b in ((0, 40), (990, 1035), (2980, 3000)):
        start = np.array([[-0.95, 0.1]])
        ref = four_well.simulate(M, start, np.array([a]), noise)[0, b]
        fake = _FixedNoise(noise[0, a:b])
        got, steps = bt.rollout(M, start, np.array([a]), np.array([b]), fake)
        assert steps == b - a and np.allclose(got[0], ref, atol=1e-12)


def test_mean_stats_and_bias_correction():
    rng = np.random.default_rng(1)
    q = np.exp(rng.normal(-8.0, 1.0, size=(5, 64)))
    lq, l1q = np.log(q), np.log1p(-q)
    from scipy.special import logsumexp
    st = bt.mean_stats(logsumexp(lq, 1), logsumexp(2*lq, 1), logsumexp(l1q, 1), logsumexp(2*l1q, 1), np.full(5, 64.0))
    qbar = q.mean(1)
    assert np.allclose(st["log_qbar"], np.log(qbar))
    rv = q.var(1)/qbar**2
    assert np.allclose(st["relvar"], rv, rtol=1e-6)
    corr = np.minimum(rv/128, bt.BIAS_CAP)
    assert np.allclose(st["logit"], np.log(qbar) + corr - np.log1p(-qbar), atol=1e-6)


def test_stitched_score_dispatch_and_pickle():
    M = bt.sd.MODEL
    e = bt.windows(M)
    rng = np.random.default_rng(2)
    n_in = bt.sd.features(np.zeros(1), np.zeros(1), np.zeros(1)).shape[1]
    nets = [[(rng.normal(size=(4, n_in)), rng.normal(size=4)), (rng.normal(size=(1, 4)), rng.normal(size=1))]
            for _ in range(len(e) - 1)]
    mean, scale = np.zeros(n_in), np.ones(n_in)
    sc = bt.StitchedScore(nets[0], mean, scale, edges=e, nets=nets, horizon=M.horizon, dt=M.dt)
    assert isinstance(sc, bt.sd.MLPScore)
    steps = rng.integers(0, M.steps, size=500)
    x, y = rng.normal(-1, .2, 500), rng.normal(0, .1, 500)
    v = sc(x, y, steps*M.dt)
    F = bt.sd.features(x, y, steps*M.dt).astype(float)
    k = bt.window_of(e, steps)
    ref = np.array([bt._mlp(nets[k[i]], F[i:i + 1])[0] for i in range(500)])
    assert np.allclose(v, ref)
    sc2 = pickle.loads(pickle.dumps(sc))
    assert np.allclose(sc2(x, y, steps*M.dt), v)


def test_recursion_recovers_known_committor():
    """Without labels, the stitched fit must match Phi in log space in the bulk (log q > -3).

    The deep tail of this driftless toy is distorted by the -40 floor of zero-hit states. In the gated diffusion,
    zero-hit states do have q ~ 0."""
    model = Toy()
    rng = np.random.default_rng(3)
    n = 3000
    S = rng.integers(0, model.steps, size=n)
    X = np.column_stack([rng.uniform(-0.2, 0.45, size=n), rng.normal(0, 0.05, size=n)])
    res = bt.td_recursion(model, toy_features, X, S, np.random.default_rng(4), seed=0)
    exact = log_ndtr((X[:, 0] - model.threshold)/(model.noise_scale*np.sqrt(model.steps - S)))
    fit = -np.logaddexp(0.0, -res["z_fit"])
    m = (exact > -3) & (S < 60)
    err = fit[m] - exact[m]
    assert m.sum() > 300
    assert abs(np.median(err)) < 0.2 and np.median(np.abs(err)) < 0.3
    rec = res["records"]
    assert rec[-1]["terminal"] and not any(r.get("terminal") for r in rec[:-1])


def test_hand_score_masks_loading_stage_only():
    t = np.array([0.0, 0.69, 0.7, 1.5])
    x = np.array([0.3, 0.3, -1.0, 0.5])
    v = bt.hand_score(x, np.zeros(4), t)
    if bt.sd.MODEL.load is None:
        assert np.array_equal(v, x)
    else:
        assert np.array_equal(v, np.array([-100.0, -100.0, -1.0, 0.5]))
