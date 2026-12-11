"""Plain importance sampling (importance_sampling): sampler equivalence with the training samplers, weights, estimator,
and a source check that the module reads no reference values."""
import math
from pathlib import Path

import numpy as np

from studies.rare_events import chain16 as A
from studies.rare_events import chain16_control_learning as L
from studies.rare_events import chain16_polishing as Pz
from studies.rare_events import importance_sampling as I
from studies.rare_events.common import SEED_KEYS

PULSES = (A.Pulse(4, 2.5, 0.2, 0.3), A.Pulse(11, 2.5, 0.3, 0.4))


def small_env(eps=0.35):
    return A.Env(A.Spec(kappa=2.0, eps=eps, h=0.3, t_bias=0.2, pulses=PULSES, steps=80, threshold=-0.6))


def score(env, seed=0):
    net = L._net(env.d + 2 + 8, seed)
    r = np.random.default_rng(seed)
    F = L.features(env, r.normal(size=(50, env.d)), np.linspace(0, env.horizon, 50))
    return L._to_score(net, F.mean(0), F.std(0) + 1e-6, env)


def test_pmix_sampler_is_the_polish_training_sampler():
    env = small_env()
    cur, ini = score(env, 0), score(env, 1)
    b = Pz.sample_mixture(env, 7, np.random.default_rng(7), cur, ini)
    lw, hit, comp = I.ac_sample(env, 7, np.random.default_rng(7), [(0.7, cur), (0.3, ini)])
    assert np.array_equal(comp, b["comp"]) and np.array_equal(hit, b["hit"])
    assert np.allclose(lw, b["log_w"], rtol=0, atol=1e-12)


def test_lv2_alone_is_the_controller_density():
    env = small_env()
    sc = score(env, 2)
    b = Pz.sample_mixture(env, 6, np.random.default_rng(8), sc, sc)  # current controller equals the initial one: M = Q
    lw, hit, _ = I.ac_sample(env, 6, np.random.default_rng(8), [(1.0, sc)])
    assert np.all(np.isfinite(lw))
    assert np.allclose(lw, b["log_w"], rtol=0, atol=1e-12) and np.array_equal(hit, b["hit"])   # same draws
    eps = L.env_eps(env)
    sig, sq = math.sqrt(2*eps), math.sqrt(env.dt)
    lq = np.zeros(6)
    for s in range(env.steps):
        a = Pz.control(sc, b["X"][:, s], s, eps)/sig
        lq += (a*b["xiP"][:, s]).sum(1)*sq - 0.5*(a*a).sum(1)*env.dt
    assert np.allclose(b["log_w"], -lq)


def test_defensive_weights_bounded_and_estimators_unbiased():
    env = small_env()
    sc = score(env, 3)
    lw, hit, comp = I.ac_sample(env, 3000, np.random.default_rng(10), [(0.7, sc), (0.3, None)])
    assert np.all(lw <= math.log(1/0.3) + 1e-12)
    assert np.all(lw[comp == 1] <= math.log(1/0.3) + 1e-12)
    mc = env.monte_carlo(20000, np.random.default_rng(11))
    assert 0.01 < mc["p"] < 0.5
    for comps, seed in (([(0.7, sc), (0.3, None)], 12), ([(1.0, sc)], 13), ([(0.7, sc), (0.3, score(env, 4))], 14)):
        lw, hit, _ = I.ac_sample(env, 3000, np.random.default_rng(seed), comps)
        x = np.exp(lw)*hit
        st = I.query_stats(lw, hit, 3000)
        assert abs(st["value"] - x.mean()) < 1e-12*max(1.0, x.mean())
        assert abs(st["value"] - mc["p"]) < 4*math.sqrt(mc["se"]**2 + x.var()/3000)
    lw0, _, _ = I.ac_sample(env, 50, np.random.default_rng(15), [(1.0, None)])
    assert np.all(lw0 == 0)


def test_query_stats_definitions():
    lw = np.log(np.array([1e-6, 2e-6, 4e-6, 1e-6, 3e-6, 5e-6, 1e-6, 2e-6]))
    hit = np.array([1, 1, 1, 0, 1, 1, 1, 1], bool)
    st = I.query_stats(lw, hit, 8)
    w = np.exp(lw)*hit
    assert math.isclose(st["value"], w.mean(), rel_tol=1e-12)
    assert math.isclose(st["value_sn"], w.sum()/np.exp(lw).sum(), rel_tol=1e-12)
    assert math.isclose(st["ess_frac"], w.sum()**2/np.sum(w*w)/8, rel_tol=1e-12)
    assert math.isclose(st["max_w_share"], w.max()/w.sum(), rel_tol=1e-12)
    z = I.query_stats(lw, np.zeros(8, bool), 8)
    assert z["value"] == 0.0 and z["hits"] == 0
    x = np.log(np.random.default_rng(0).pareto(2.0, 200000) + 1)          # Pareto tail index 2
    assert abs(I.hill_from_logs(x, 2000) - 2.0) < 0.2


def test_gated_sampler_mixtures():
    import os
    os.environ["GATED_VARIANT"] = "base"
    from studies.rare_events import control_learning as D
    m = D.base_model(0.1)
    feats = D.features64(m, np.zeros(5), np.zeros(5), np.linspace(0, m.horizon, 5))
    net = D._net(feats.shape[1], 0)
    sc = D._to_score(net, feats.mean(0), feats.std(0) + 1e-6, D._model_kw(m))
    lw1, hit1, comp1, N = I.gated_sample("base", 4, np.random.default_rng(1), sc, sc, I.MIXES["lv2"])
    assert N == m.steps and np.all(comp1 == 0) and np.all(np.isfinite(lw1))
    lw2, _, comp2, _ = I.gated_sample("base", 6, np.random.default_rng(2), sc, sc, I.MIXES["lv2mix"])
    assert set(comp2.tolist()) <= {0, 2} and np.all(lw2 <= math.log(1/0.3) + 1e-12)


def test_module_is_label_free_and_keys_distinct():
    src = Path(I.__file__).read_text()
    for bad in ("reference(", "refsum", "P_REF", "P_CHOSEN", "chain16_eval", "learned_eval", "exact_control",
                "chain16_learned_", "gated16d_learned_", "polishing_main", "solve_chain", "_hidden", "._F"):
        assert bad not in src, bad
    assert I.KEY == SEED_KEYS["importance_sampling_eval"] and I.N_PATHS == 1700 and I.QUERIES == 50
    its = I.items()
    assert len(its) == 9*3*5 + 2*6*3*5 + 5
    assert len({str(I.block_path(i)) for i in its}) == len(its)
    assigned = [str(I.block_path(i)) for a in I.assignment() for i in a]
    assert sorted(assigned) == sorted(str(I.block_path(i)) for i in its)
    seeds = {I.qrng(i["system"], I.model_name(i), i["sub"], r).integers(2**62)
             for i in its if i["sub"] != "msm_ams" for r in range(i["lo"], i["lo"] + I.BLOCK)}
    assert len(seeds) == (9*3 + 12*3)*50
