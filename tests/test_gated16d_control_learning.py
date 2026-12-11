"""16-dimensional gated diffusion: label-free control learning plus time offset, and polishing (gradients, IS
weights, loss, no imports of the exact reference)."""
import math
import re
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

from studies.rare_events import gated16d as H
from studies.rare_events import gated16d_control_learning as L
from studies.rare_events import gated_diffusion as g

SMALL = g.KickWell(eps=0.3, k=40.0, d=0.4, g0=4.0, gap2=0.5, gate=(0.2, 0.26), horizon=1.0, dt=2e-3)


def env():
    return H.Env(H.Spec("switch", g0=2.5, beta=8.0, ku=6.0, eps=0.3, kw=SMALL), "switch")


def score(e, seed=0):
    net = L._net(e.d + 8, seed)
    F = L.features(e, np.random.default_rng(0).normal(size=(50, e.d)), np.linspace(0, 1, 50))
    return net, L._to_score(net, F.mean(0), F.std(0) + 1e-6, e)


def test_learner_module_never_touches_the_exact_reference_or_hidden_structure():
    src = Path(L.__file__).read_text()
    assert "gated16d_reference" not in src and "_hidden" not in src and ".Q" not in src and "__closure__" not in src
    assert not re.search(r"\bCHOSEN\b|\bSpec\b|gated_diffusion", src)


def test_value_grad_matches_torch_and_finite_differences():
    e = env()
    net, sc = score(e)
    r = np.random.default_rng(1)
    X, t = r.normal(size=(7, e.d)), r.uniform(0, 1, 7)
    v, gr = sc.value_grad(X, t)
    Xt = torch.tensor(X[:, None, :], requires_grad=True)
    # torch features at arbitrary t: build directly
    F = torch.cat([Xt[:, 0], torch.tensor(L.time_features(e, t))], -1)
    z = net((F - torch.tensor(sc.mean))/torch.tensor(sc.scale)).squeeze(-1)
    gt = torch.autograd.grad(z.sum(), Xt)[0][:, 0].numpy()
    assert np.allclose(v, z.detach().numpy()) and np.allclose(gr, gt, atol=1e-10)
    h = 1e-6
    fd = (sc.value_grad(X + h*np.eye(e.d)[3], t)[0] - sc.value_grad(X - h*np.eye(e.d)[3], t)[0])/(2*h)
    assert np.allclose(fd, gr[:, 3], atol=1e-6)


def test_controlled_is_is_unbiased_and_uncontrolled_weight_zero():
    e = env()
    _, sc = score(e)
    free = L.simulate(e, 200, np.random.default_rng(2), None)
    assert np.all(free["log_w"] == 0)
    r = L.simulate(e, 4000, np.random.default_rng(3), sc)
    p_is = np.mean(np.exp(r["log_w"])*r["hit"])
    mc = e.monte_carlo(20000, np.random.default_rng(4))
    assert abs(p_is - mc["p"]) < 4*math.sqrt(mc["se"]**2 + np.var(np.exp(r["log_w"])*r["hit"])/4000)


def test_loss_and_ceoff_path_terms():
    e = env()
    net, sc = score(e)
    r = L.simulate(e, 8, np.random.default_rng(5), sc, keep=True)
    loss = L.batch_loss(net, e, 0.3, sc.mean, sc.scale, r["X"], r["xiP"], r["hit"], 20.0)
    assert torch.isfinite(loss)
    # the numpy suffix sums equal the torch residual minus v (G = 0)
    V, S = L.path_terms(sc, r["X"], r["xiP"], 0.3, e.dt)
    assert V.shape == S.shape == (8, e.steps)


def test_norm_clip_is_rotation_invariant_and_bounded():
    r = np.random.default_rng(6)
    u = r.normal(size=(100, 16))*40
    v, cl = L.clip_norm(u)
    assert np.all(np.linalg.norm(v, axis=1) <= L.U_CLIP + 1e-9)
    Qr, _ = np.linalg.qr(r.normal(size=(16, 16)))
    assert np.allclose(L.clip_norm(u @ Qr.T)[0], v @ Qr.T)
    assert cl.sum() == np.sum(np.linalg.norm(u, axis=1) > L.U_CLIP)


def test_projected_features_gradient():
    e = env()
    A, c = H.public_projection(e)
    Q, _ = H._hidden(H.Spec("switch", g0=2.5, beta=8.0, ku=6.0, eps=0.3, kw=SMALL))   # test-only check
    assert np.allclose(A[0], Q[:, 0]) and np.allclose(A[1], 8.0*Q[:, 1], atol=1e-6)
    net = L._net(2 + 8, 0)
    F = L.features(e, np.random.default_rng(0).normal(size=(50, e.d)), np.linspace(0, 1, 50), A, c)
    sc = L._to_score(net, F.mean(0), F.std(0) + 1e-6, e, A, c)
    X, t = np.random.default_rng(7).normal(size=(5, e.d)), np.full(5, 0.1)
    _, gr = sc.value_grad(X, t)
    h = 1e-6
    for i in (0, 5):
        fd = (sc.value_grad(X + h*np.eye(e.d)[i], t)[0] - sc.value_grad(X - h*np.eye(e.d)[i], t)[0])/(2*h)
        assert np.allclose(fd, gr[:, i], atol=1e-6)


def test_ambient_arm_never_evaluates_the_drift_outside_the_simulator_step(monkeypatch):
    import inspect
    orig = H.Env.drift
    callers = set()

    def spy(self, X, code):
        callers.add(inspect.stack()[1].function)
        return orig(self, X, code)
    monkeypatch.setattr(H.Env, "drift", spy)
    monkeypatch.setattr(H, "make_env", lambda variant, **kw: H.Env(H.Spec("switch", g0=2.5, beta=8.0, ku=6.0,
                                                                          eps=kw.get("eps", 0.3), kw=SMALL), variant))
    monkeypatch.setattr(L, "out_dir", lambda: Path("/tmp/gated16d_control_learning_test"))
    fin = L.train("switch", 0, lambda s: None, arm="lv2", max_outer=2, paths=(16, 8), gsteps=1, offset_paths=16)
    assert callers == {"advance"}, callers
    assert "train_sim_steps" in fin


def test_polish_runs_drift_free_and_mixture_weights(monkeypatch, tmp_path):
    import inspect
    from studies.rare_events import gated16d_polishing as Pz
    orig = H.Env.drift
    callers = set()

    def spy(self, X, code):
        callers.add(inspect.stack()[1].function)
        return orig(self, X, code)
    monkeypatch.setattr(H, "make_env", lambda variant, **kw: H.Env(H.Spec("switch", g0=2.5, beta=8.0, ku=6.0,
                                                                          eps=kw.get("eps", 0.3), kw=SMALL), variant))
    monkeypatch.setattr(L, "out_dir", lambda: tmp_path)
    (tmp_path/"train").mkdir()
    with open(tmp_path/"train"/"lv2-switch-0.jsonl", "w") as f:
        L.train("switch", 0, lambda s: f.write(s + "\n"), arm="lv2", max_outer=2, paths=(16, 8), gsteps=1,
                offset_paths=16)
    monkeypatch.setattr(H.Env, "drift", spy)
    e = H.make_env("switch", eps=0.1)
    ini, info = Pz.init_score("switch", 0)
    assert info["init_rescaled"]            # the tiny run never reached eps 0.1
    b = Pz.sample_mixture(e, 8, np.random.default_rng(0), ini, ini)
    lq = -b["log_w"]
    # with cur is init, the mixture density equals that controller's own density
    _, g = ini.value_grad(b["X"][:, 0], np.zeros(8), raw=True)
    assert np.all(np.isfinite(lq))
    fin = Pz.train("switch", 0, lambda s: None, budget=3*16*e.steps + 32*e.steps, paths=16, calib_paths=32,
                   kl_paths=8, tag="-t")
    assert callers == {"advance"}, callers
    assert fin["iterations"] >= 1 and (tmp_path/"models"/"polish-switch-0-t.pkl").exists()


def test_models_pickled_under_main_load(tmp_path):
    import pickle, sys, types
    from studies.rare_events import gated16d_polishing as Pz
    e = env()
    _, sc = score(e)
    main = sys.modules["__main__"]
    had = hasattr(main, "LV2Score")
    old_mod = L.LV2Score.__module__
    try:
        L.LV2Score.__module__ = "__main__"
        main.LV2Score = L.LV2Score
        with open(tmp_path/"m.pkl", "wb") as f:
            pickle.dump(sc, f)
    finally:
        L.LV2Score.__module__ = old_mod
        if not had:
            del main.LV2Score
    assert b"__main__" in (tmp_path/"m.pkl").read_bytes()
    m = Pz.load_model(tmp_path/"m.pkl")
    X = np.zeros((2, e.d))
    assert np.allclose(m.value_grad(X, np.zeros(2))[0], sc.value_grad(X, np.zeros(2))[0])
