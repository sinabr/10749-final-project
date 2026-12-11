"""Reduced baselines on the 16-site chain (chain_cost_reduced): feature maps, unchanged training through the patch,
restart tables, and a source check that the module reads no reference values."""
import math
import re
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

from studies.rare_events import chain16 as A
from studies.rare_events import chain16_control_learning as L
from studies.rare_events import chain16_polishing as Pz
from studies.rare_events import chain_cost_reduced as R

PULSES = (A.Pulse(4, 2.5, 0.2, 0.3), A.Pulse(11, 2.5, 0.3, 0.4))
ALLOWED = {"d", "steps", "dt", "horizon", "noise_scale", "gate", "reset", "advance", "failed"}


def small_spec(eps=0.35):
    return A.Spec(kappa=2.0, eps=eps, h=0.3, t_bias=0.2, pulses=PULSES, steps=80, threshold=-0.6)


class Recording:
    seen: set = set()

    def __init__(self, env):
        object.__setattr__(self, "_env", env)

    def __getattr__(self, name):
        Recording.seen.add(name)
        return getattr(object.__getattribute__(self, "_env"), name)


def test_reduced_module_is_label_free_by_audit():
    src = Path(R.__file__).read_text()
    assert not re.search(r"\b_F\b|\._F", src)
    for bad in ("_hidden", "__closure__", "chain16_mc", "chain16_eval", "learned_eval", "CHOSEN",
                "Spec(", "spec(", "refsum", "chain16_hand_eval", "chain16_learned_", "importance_sampling_eval",
                "6.14", "4913", "p_ref"):
        assert bad not in src, bad
    assert not re.search(r"\.drift\b|forcing|kappa", src)


def _net_score(env, kind, seed=0):
    k = R.n_state(kind, env.d) + 8
    net = L._net(k, seed)
    r = np.random.default_rng(0)
    F = R.np_features(kind, env, r.normal(size=(50, env.d)), np.linspace(0, env.horizon, 50))
    assert F.shape[1] == k
    lin = [m for m in net if isinstance(m, torch.nn.Linear)]
    proto = {"d": env.d, "dt": env.dt, "horizon": env.horizon, "gate": list(env.gate), "feature_kind": kind}
    sc = R.ReducedScore([(m.weight.detach().numpy().copy(), m.bias.detach().numpy().copy()) for m in lin],
                   F.mean(0), F.std(0) + 1e-6, proto)
    return net, sc


def test_full_kind_reproduces_lv2score():
    env = A.Env(small_spec())
    net, sc = _net_score(env, "full")
    ref = L.LV2Score(sc.weights, sc.mean, sc.scale, {k: v for k, v in sc.proto.items() if k != "feature_kind"})
    r = np.random.default_rng(3)
    X, t = r.normal(size=(20, env.d)), r.uniform(0, env.horizon, 20)
    v1, g1 = sc.value_grad(X, t)
    v2, g2 = ref.value_grad(X, t)
    assert np.allclose(v1, v2) and np.allclose(g1, g2)


@pytest.mark.parametrize("kind", ["raw", "tm", "tmd", "full"])
def test_value_grad_matches_torch_autograd_and_torch_features(kind):
    env = A.Env(small_spec())
    net, sc = _net_score(env, kind)
    r = np.random.default_rng(1)
    X, t = r.normal(size=(9, env.d)), r.uniform(0, env.horizon, 9)
    val, gr = sc.value_grad(X, t)
    Xt = torch.tensor(X[:, None, :], requires_grad=True)
    steps_all = np.rint(t/env.dt).astype(int)
    # torch path at each sample's own step (one step per row)
    zs, gs = [], []
    for i in range(len(X)):
        xi = torch.tensor(X[i:i + 1, None, :], requires_grad=True)
        z = net(R.torch_features(kind, env, xi, np.array([steps_all[i]]), sc.mean, sc.scale)).squeeze()
        g = torch.autograd.grad(z, xi)[0].numpy().reshape(-1)
        zs.append(float(z)); gs.append(g)
    vt, _ = sc.value_grad(X, steps_all*env.dt)
    assert np.allclose(vt, zs) and np.allclose(sc.value_grad(X, steps_all*env.dt)[1], np.array(gs), atol=1e-10)
    h = 1e-6
    for i in (0, 7):
        e = np.eye(env.d)[i]
        fd = (sc.value_grad(X + h*e, t)[0] - sc.value_grad(X - h*e, t)[0])/(2*h)
        assert np.allclose(fd, gr[:, i], atol=1e-5)
    if kind == "tm":                                   # a (t, mean) controller pushes every site equally
        assert np.allclose(gr, gr[:, :1])


def test_patch_restores_and_training_uses_only_public_api(monkeypatch, tmp_path):
    monkeypatch.setenv("RARE_EVENTS_OUT", str(tmp_path))
    monkeypatch.setattr(A, "make_env", lambda **kw: Recording(A.Env(small_spec(kw.get("eps", 0.3)))))
    before = {n: getattr(L, n) for n in ("features", "torch_feats", "LV2Score", "_proto", "KEY", "out_dir")}
    for kind in ("tm", "raw"):
        Recording.seen = set()
        res = R.train_chain(kind, 0, lv2=dict(max_outer=3, paths=(16, 8), gsteps=1, offset_paths=16),
                            polish=dict(budget=6*16*80 + 16*80, paths=16, calib_paths=16, kl_paths=8))
        assert res["lv2"]["train_sim_steps"] > 0 and res["polish"]["final"]
        m = R.kind_dir(kind)/"models"
        assert (m/"lv2-0.pkl").exists() and (m/"polish-0.pkl").exists()
        import pickle
        sc = pickle.load(open(m/"polish-0.pkl", "rb"))
        assert isinstance(sc, R.ReducedScore) and sc.kind == kind and len(sc.mean) == R.n_state(kind, 16) + 8
        assert Recording.seen <= ALLOWED, Recording.seen - ALLOWED
        for n, v in before.items():
            assert getattr(L, n) is v
    # the training streams are fresh (not the full learner's)
    assert R.TRAIN_KEY["raw"] != L.KEY and len(set(R.TRAIN_KEY.values())) == 3


def test_pava_is_isotonic_and_weighted():
    y = np.array([0.3, 0.1, 0.2, 0.5, 0.4])
    z = R._pava(y, np.ones(5))
    assert np.all(np.diff(z) >= -1e-15) and abs(z.sum() - y.sum()) < 1e-12


@pytest.mark.parametrize("kind", ["tm", "tmd"])
def test_restart_table_budget_monotone_and_we_estimate(kind):
    env = A.Env(small_spec())
    tab = R.RestartTable(env, np.random.default_rng(5), kind, budget=4e5)
    assert tab.build_steps <= 4e5 and tab.logq.shape[0] == env.steps//R.LAG + 1
    q = np.exp(tab.logq)
    for k in range(q.shape[0] - 1):
        o = np.flatnonzero(tab.Q_raw_occupied[k])
        if kind == "tm" and len(o) > 1:
            assert np.all(np.diff(q[k, o]) >= -1e-12)
    mc = env.monte_carlo(40000, np.random.default_rng(6))
    assert 0.01 < mc["p"] < 0.6
    assert abs(tab.we_p_hat - mc["p"]) < 0.25*mc["p"]           # weighted ensemble is unbiased, loose check at this size
    x = env.reset(3) + np.array([[0.0], [0.5], [1.0]])
    v = tab(x, np.full(3, 0.3))
    assert np.all(np.isfinite(v)) and v[0] <= v[1] <= v[2]
    traj = env.simulate(env.reset(4), np.zeros(4, np.int64), np.random.default_rng(7).standard_normal((4, env.steps, env.d)))
    s = A.path_scores(env, tab, traj)
    assert s.shape == (4, env.steps + 1) and np.all(np.isfinite(s[:, :-1]))




def test_cli_pickles_classes_under_the_module_name(tmp_path):
    """Run as ``python -m``: the pickled table class must be chain_cost_reduced.RestartTable, not __main__.*."""
    import subprocess, sys, os, pickle
    code = ("import runpy, sys, numpy as np\n"
            "sys.argv = ['x', 'fit', '0']\n"
            "import studies.rare_events.chain_cost_reduced as R0\n"
            "from studies.rare_events import chain16 as A\n"
            "A.make_env = lambda **kw: A.Env(A.Spec(kappa=2.0, eps=0.35, h=0.3, t_bias=0.2, steps=80, threshold=-0.6))\n"
            "R0.RestartTable.__init__.__kwdefaults__['budget'] = 2e4\n"
            "runpy.run_module('studies.rare_events.chain_cost_reduced', run_name='__main__')\n")
    env = dict(os.environ, RARE_EVENTS_OUT=str(tmp_path), PYTHONPATH=os.pathsep.join(["."] + ["src"]))
    subprocess.run([sys.executable, "-c", code], check=True, env=env, timeout=600)
    raw = (tmp_path/"chain_cost_reduced"/"tables"/"tm-0.pkl").read_bytes()
    assert b"__main__" not in raw and b"chain_cost_reduced" in raw
