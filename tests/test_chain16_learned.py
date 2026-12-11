"""16-site chain learners (control learning plus time offset, polishing): no labels in the source, gradients,
importance weights, and use of the public interface without drift evaluation.
"""
import math
import re
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

from studies.rare_events import chain16 as A
from studies.rare_events import chain16_control_learning as L
from studies.rare_events import chain16_polishing as Pz

PULSES = (A.Pulse(4, 2.5, 0.2, 0.3), A.Pulse(11, 2.5, 0.3, 0.4))
ALLOWED = {"d", "steps", "dt", "horizon", "noise_scale", "gate", "reset", "advance", "failed"}


def small_spec(eps=0.35):
    return A.Spec(kappa=2.0, eps=eps, h=0.3, t_bias=0.2, pulses=PULSES, steps=80, threshold=-0.6)


class Recording:
    """Env proxy recording every public attribute the learner touches."""
    seen: set = set()

    def __init__(self, env):
        object.__setattr__(self, "_env", env)

    def __getattr__(self, name):
        Recording.seen.add(name)
        return getattr(object.__getattribute__(self, "_env"), name)


@pytest.fixture
def small(monkeypatch, tmp_path):
    Recording.seen = set()
    monkeypatch.setattr(A, "make_env", lambda **kw: Recording(A.Env(small_spec(kw.get("eps", 0.3)))))
    monkeypatch.setattr(L, "out_dir", lambda: tmp_path)
    return tmp_path


def score(env, seed=0):
    net = L._net(env.d + 2 + 8, seed)
    r = np.random.default_rng(0)
    F = L.features(env, r.normal(size=(50, env.d)), np.linspace(0, env.horizon, 50))
    return net, L._to_score(net, F.mean(0), F.std(0) + 1e-6, env)


@pytest.mark.parametrize("mod", [L, Pz])
def test_learner_modules_are_label_free_by_source_check(mod):
    src = Path(mod.__file__).read_text()
    assert not re.search(r"\b_F\b|\._F", src)
    for bad in ("_hidden", "__closure__", "chain16_mc", "chain16_eval", "learned_eval", "CHOSEN",
                "Spec(", "spec(", "chain16_hand_eval", "chain16_learned_", "ref/", "candmc_"):
        assert bad not in src, bad
    assert not re.search(r"\.drift\b|forcing|kappa", src)


def test_domain_window_matches_kadane_and_value_grad_matches_torch():
    r = np.random.default_rng(1)
    X = r.normal(size=(200, 16))
    v, mask = L.domain_window(X)
    assert np.allclose(v, A.max_subarray(X)) and np.allclose((X*mask).sum(1), v)
    env = A.Env(small_spec())
    net, sc = score(env)
    X, t = r.normal(size=(9, env.d)), r.uniform(0, env.horizon, 9)
    val, gr = sc.value_grad(X, t)
    Xt = torch.tensor(X, requires_grad=True)
    F = torch.cat([Xt, Xt.mean(-1, keepdim=True), L.torch_max_subarray(Xt).unsqueeze(-1),
                   torch.tensor(L.time_features(env, t))], -1)
    z = net((F - torch.tensor(sc.mean))/torch.tensor(sc.scale)).squeeze(-1)
    gt = torch.autograd.grad(z.sum(), Xt)[0].numpy()
    assert np.allclose(val, z.detach().numpy()) and np.allclose(gr, gt, atol=1e-10)
    h = 1e-6
    for i in (0, 7):
        fd = (sc.value_grad(X + h*np.eye(env.d)[i], t)[0] - sc.value_grad(X - h*np.eye(env.d)[i], t)[0])/(2*h)
        assert np.allclose(fd, gr[:, i], atol=1e-5)
    # the torch path used in training gives the same values at a grid of steps
    steps = np.arange(5)
    Xb = torch.tensor(r.normal(size=(3, 5, env.d)))
    zt = net(L.torch_feats(env, Xb, steps, sc.mean, sc.scale)).squeeze(-1).detach().numpy()
    zn = sc.value_grad(Xb.numpy().reshape(-1, env.d), np.tile(steps*env.dt, 3), raw=True)[0].reshape(3, 5)
    assert np.allclose(zt, zn)


def test_controlled_is_is_unbiased_and_uncontrolled_weight_zero():
    env = A.Env(small_spec())
    _, sc = score(env)
    free = L.simulate(env, 200, np.random.default_rng(2), None)
    assert np.all(free["log_w"] == 0)
    r = L.simulate(env, 4000, np.random.default_rng(3), sc)
    p_is = np.mean(np.exp(r["log_w"])*r["hit"])
    mc = env.monte_carlo(20000, np.random.default_rng(4))
    assert 0.01 < mc["p"] < 0.5
    assert abs(p_is - mc["p"]) < 4*math.sqrt(mc["se"]**2 + np.var(np.exp(r["log_w"])*r["hit"])/4000)


def test_loss_finite_and_norm_clip():
    env = A.Env(small_spec())
    net, sc = score(env)
    r = L.simulate(env, 8, np.random.default_rng(5), sc, keep=True)
    assert torch.isfinite(L.batch_loss(net, env, 0.35, sc.mean, sc.scale, r["X"], r["xiP"], r["hit"], 20.0))
    u = np.random.default_rng(6).normal(size=(100, 16))*40
    v, cl = L.clip_norm(u)
    assert np.all(np.linalg.norm(v, axis=1) <= L.U_CLIP + 1e-9) and cl.sum() == np.sum(np.linalg.norm(u, axis=1) > 50)


def test_lv2_and_polish_touch_only_the_public_api(small):
    tgt = L.target_eps()
    assert abs(tgt - 0.3) < 1e-9                   # read from the default Env's noise_scale
    fin = L.train_task(0, max_outer=3, paths=(16, 8), gsteps=1, offset_paths=16)
    assert fin["train_sim_steps"] > 0 and (small/"models"/"lv2-0.pkl").exists()
    assert Recording.seen <= ALLOWED, Recording.seen - ALLOWED
    ini, info = Pz.init_score(0)
    assert info["init_eps_end"] >= tgt
    pf = Pz.train_task(0, budget=6*16*80 + 16*80, paths=16, calib_paths=16, kl_paths=8)
    assert pf["final"] and (small/"models"/"polish-0.pkl").exists()
    assert Recording.seen <= ALLOWED, Recording.seen - ALLOWED


def test_mixture_weights_reduce_to_own_density_when_cur_is_init():
    env = A.Env(small_spec())
    _, sc = score(env)
    b = Pz.sample_mixture(env, 6, np.random.default_rng(7), sc, sc)
    # current controller equals the initial one: M = Q, so -log dM/dP = log dP/dQ. Recompute it from xiP and the control
    eps = L.env_eps(env)
    sig, sq = math.sqrt(2*eps), math.sqrt(env.dt)
    lq = np.zeros(6)
    for s in range(env.steps):
        a = Pz.control(sc, b["X"][:, s], s, eps)/sig
        lq += (a*b["xiP"][:, s]).sum(1)*sq - 0.5*(a*a).sum(1)*env.dt
    assert np.allclose(b["log_w"], -lq)
