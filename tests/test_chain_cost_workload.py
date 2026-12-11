"""Multi-query workload on the 16-site chain (chain_cost_workload, chain_cost_references, chain_cost_workload_report).

Samplers, AMS from a state, the Monte Carlo kernel from a state, seed keys, the selection rule, reference integrity
and cost arithmetic."""
import math
from pathlib import Path

import numpy as np

from studies.rare_events import chain16 as A
from studies.rare_events import chain16_control_learning as L
from studies.rare_events import chain16_mc as MC
from studies.rare_events import chain_cost_workload as Q
from studies.rare_events import chain_cost_references as R
from studies.rare_events import chain_cost_workload_report as G
from studies.rare_events import importance_sampling as I
from studies.rare_events.common import SEED_KEYS

PULSES = (A.Pulse(4, 2.5, 0.2, 0.3), A.Pulse(11, 2.5, 0.3, 0.4))


def small_spec(eps=0.35, thr=-0.6, steps=80):
    return A.Spec(kappa=2.0, eps=eps, h=0.3, t_bias=0.2, pulses=PULSES, steps=steps, threshold=thr)


def small_env(**kw):
    return A.Env(small_spec(**kw))


def score(env, seed=0):
    net = L._net(env.d + 2 + 8, seed)
    r = np.random.default_rng(seed)
    F = L.features(env, r.normal(size=(50, env.d)), np.linspace(0, env.horizon, 50))
    return L._to_score(net, F.mean(0), F.std(0) + 1e-6, env)


def test_is_sample_equals_is_arm_sampler():
    env = small_env()
    cur, ini = score(env, 0), score(env, 1)
    for comps in ([(0.7, cur), (0.3, ini)], [(0.686, cur), (0.294, ini), (0.02, None)]):
        b = Q.is_sample(env, 9, np.random.default_rng(5), comps)
        lw, hit, comp = I.ac_sample(env, 9, np.random.default_rng(5), comps)
        assert np.array_equal(comp, b["comp"]) and np.array_equal(hit, b["hit"])
        assert np.allclose(lw, b["log_w"], rtol=0, atol=1e-12)


def test_is_sample_seed_route_matches_trajectory_record():
    env = small_env(thr=-2.0)
    n = 40
    b = Q.is_sample(env, n, np.random.default_rng(3), [(1.0, None)])
    r = np.random.default_rng(3)
    r.choice(1, size=n, p=[1.0])
    X = env.reset(n)
    traj = [X]
    for s in range(env.steps):
        X = env.advance(X, s, None, r.standard_normal((n, env.d)))
        traj.append(X)
    traj = np.stack(traj, 1)
    assert np.allclose(b["mean"], traj[:, -1].mean(1))
    pos = (traj[:, -1] > 0).any(1)
    site, step = A.seed_of(A.last_nonpos_of(traj[pos]), traj[pos, -1])
    assert np.array_equal(b["seed_site"][pos], site) and np.array_equal(b["seed_step"][pos], step)
    assert np.all(b["seed_site"][~pos] == -1)


def test_defensive_weights_bounded_and_unbiased_from_a_later_start():
    env = small_env(thr=-0.3)
    sc = score(env, 3)
    X0, s0 = np.full(env.d, -0.9), 20
    b = Q.is_sample(env, 4000, np.random.default_rng(11), [(0.686, sc), (0.294, sc), (0.02, None)], X0, s0)
    assert np.all(b["log_w"] <= math.log(50) + 1e-9)
    assert b["steps"] == 4000*(env.steps - s0)
    est = np.mean(np.exp(b["log_w"])*b["hit"])
    r = np.random.default_rng(12)
    X = np.tile(X0, (20000, 1))
    for s in range(s0, env.steps):
        X = env.step(X, s, r)
    mc = env.failed(X).mean()
    se = math.sqrt(np.var(np.exp(b["log_w"])*b["hit"])/4000 + mc*(1 - mc)/20000)
    assert abs(est - mc) < 4*se, (est, mc, se)


def test_tail_stats_matches_logsumexp():
    lw = np.log(np.random.default_rng(0).uniform(1e-7, 2e-6, 37))
    st = Q.tail_stats(lw, 500)
    assert math.isclose(st["value"], np.exp(lw).sum()/500, rel_tol=1e-12)
    w = np.exp(lw)
    x = np.concatenate([w, np.zeros(500 - 37)])
    assert math.isclose(st["se"], x.std(ddof=1)/math.sqrt(500), rel_tol=1e-9)
    assert Q.tail_stats(np.zeros(0), 10)["max_w_share"] == 1.0


def test_ams_start_equals_chain16_ams_from_the_start():
    env = small_env(eps=0.3, thr=-0.4)
    sc = A.Mean()
    a = A.ams(env, 30, sc, np.random.default_rng(4))
    b = Q.ams_start(env, 30, sc, np.random.default_rng(4))
    assert a.value == b.value and a.steps == b.steps and a.iterations == b.iterations


def test_ams_start_from_a_later_state_is_unbiased_enough():
    env = small_env(eps=0.3, thr=-0.2)
    X0, s0 = np.full(env.d, -0.9), 30
    vals = [Q.ams_start(env, 40, A.Mean(), np.random.default_rng(100 + k), X0, s0).value for k in range(60)]
    r = np.random.default_rng(13)
    X = np.tile(X0, (20000, 1))
    for s in range(s0, env.steps):
        X = env.step(X, s, r)
    mc = env.failed(X).mean()
    se = math.sqrt(np.var(vals)/60 + mc*(1 - mc)/20000)
    assert abs(np.mean(vals) - mc) < 4*se, (np.mean(vals), mc)


def test_kernel_from_state_equals_chain16_mc():
    sp = small_spec(eps=0.3, thr=-0.5)
    a = MC.batch(sp, 500, np.random.default_rng(9))
    b = R.batch_start(sp, 500, np.random.default_rng(9), np.full(sp.d, sp.x_start), 0, sp.threshold)
    assert len(b["mean"]) == a["hits"]
    assert np.array_equal(a["final"], b["final"]) and np.array_equal(a["last_nonpos"], b["last_nonpos"])


def test_kernel_from_state_matches_env_advance():
    sp = small_spec(eps=0.3, thr=-5.0)
    env = A.Env(sp)
    X0, s0 = np.linspace(-1.2, 0.3, sp.d), 17
    b = R.batch_start(sp, 7, np.random.default_rng(2), X0, s0, -5.0)
    r = np.random.default_rng(2)
    X = np.tile(X0, (7, 1))
    for s in range(s0, sp.steps):
        Z = np.empty((sp.d, 7))
        r.standard_normal(out=Z)
        X = env.advance(X, s, None, Z.T)
    assert np.allclose(b["final"], X, atol=1e-9)


def test_deploy_changes_only_the_public_schedule():
    env = small_env()
    sc = score(env, 1)
    d = Q.deploy(sc, env)
    assert d.proto == sc.proto and d.weights is sc.weights
    env2 = A.Env(A.Spec(kappa=2.0, eps=0.35, h=0.3, t_bias=0.2, steps=90,
                        pulses=(A.Pulse(4, 2.5, 0.3, 0.5),), threshold=-0.6))
    d2 = Q.deploy(sc, env2)
    assert d2.proto["gate"] == list(env2.gate) and d2.proto["horizon"] == env2.horizon
    assert sc.proto["gate"] == list(env.gate)


def test_panel_queries_build_and_keys_are_distinct():
    seen = set()
    for q in (["T%03d" % int(round(a*100)) for a in Q.THRESHOLDS] + list(Q.SCHED) + list(Q.INITS)
              + list(Q.SCHED2) + list(Q.INITS2)):
        env = Q.query_env(q)
        X0, s0 = Q.start_state(q)
        assert X0.shape == (16,) and 0 <= s0 < env.steps and env.gate[1] > env.gate[0]
        for arm in Q.ARMS:
            for s in Q.SEEDS:
                for rep in (0, 49):
                    seen.add(int(Q.qrng(arm, q, s, rep).integers(2**62)))
    assert len(seen) == (8 + len(Q.SCHED) + len(Q.INITS) + len(Q.SCHED2) + len(Q.INITS2))*3*6*2
    assert not (set(Q.SCHED2) | set(Q.INITS2)) & (set(Q.SCHED) | set(Q.INITS))
    assert Q.start_state("I_end1")[0][0] == 1.0 and Q.start_state("I_det14")[1] == 140
    assert abs(Q._well_min(0.3) + 0.7867) < 1e-3
    assert Q.query_spec("T085").threshold == 0.85 and Q.query_spec("S_T450").steps == 450


def test_sampling_module_is_label_free():
    src = Path(Q.__file__).read_text()
    imports = [l for l in src.splitlines() if "import" in l]
    for bad in ("chain16_eval", "chain_cost_references", "chain_cost_workload_report", "refsum"):
        assert not any(bad in l for l in imports), bad
    assert "_hidden" not in src and "._F" not in src
    lines = src.splitlines()
    mc = [i for i, l in enumerate(lines) if "import" in l and "chain16_mc" in l]
    assert len(mc) == 1
    defs = [l for l in lines[:mc[0]] if l.startswith("def ")]
    assert defs[-1].startswith("def calib(")                                   # timing only


def test_selection_rule():
    def rec(p, dom):
        return {"hits": {"0.5": 50}, "p05": p, "dominant00": dom}
    ss = {"base": rec(6e-6, "bulk")}
    ps = [5e-6, 2e-7, 2e-5, 4e-6, 8e-6, 1e-5, 3e-5, 2e-6, 1e-3, 1e-5]
    for q, p in zip(Q.SCHED, ps):
        ss[q] = rec(p, "bulk")
    ss["S_center"]["dominant00"] = "p0"
    for q, p in zip(Q.INITS, [1e-5, 1e-9, 5e-6, 2e-6, 4e-6, 7e-6]):
        ss[q] = rec(p, "bulk")
    sel = R.select_rule(ss)
    assert sel["S"] == ["S_late", "S_ampup", "S_sites", "S_T550", "S_center"]
    assert sel["route_shift"]["S_center"] and sel["I"] == ["I_well18", "I_bump10", "I_det24"]
    assert all(v % R.SHARD == 0 and v <= R.REF_CAP for v in sel["ref_paths"].values())


def test_selection_rule_round2():
    def rec(p):
        return {"hits": {"0.5": 50}, "p05": p}
    ss = {"S_amp065": rec(3e-4), "S_T475": rec(2e-6), "S_T525": rec(1.5e-5), "S_late02": rec(2e-5),
          "I_well10": rec(1e-5), "I_end1": rec(1e-2), "I_bumpm10": rec(5e-7), "I_det14": rec(2e-6), "I_cold0": rec(6e-6)}
    sel = R.select2_rule(ss, 1, 2)
    assert sel["S"] == ["S_T525"] and sel["I"] == ["I_well10", "I_cold0"]
    sel = R.select2_rule(ss, 2, 3)
    assert sel["S"] == ["S_T525", "S_late02"] and sel["I"] == ["I_well10", "I_det14", "I_cold0"]


def test_report_cost_logic():
    assert G.break_even([5, 6, 7], [1, 6, 9]) == 2 and G.break_even([5], [1]) is None
    u = {"v": np.full(50, 1.0e-6), "c": np.full(50, 8.5e5), "sec": np.ones(50), "n": 50,
         "se": np.full(50, 1e-8), "hits": np.full(50, 500), "ess": np.full(50, 0.5), "maxw": np.full(50, 0.01),
         "hill": np.full(50, 3.0)}
    st = G.cell_stats(u, 1.0e-6, "pmix")
    assert st["rel_mse"] == 0 and st["C"] == 8.5e5 and st["accurate"] and st["fire_rate"] == 0
    u["v"] = np.where(np.arange(50) % 2 == 0, 0.7e-6, 1.3e-6)
    st = G.cell_stats(u, 1.0e-6, "pmix")
    assert math.isclose(st["C"], 8.5e5*9, rel_tol=1e-9) and st["coverage90"] == 0.0
    cells = {("T050", 10): {"pmix": {**st, "accurate": True}, "ams": {"C": 1e6, "accurate": True}}}
    fb = G.fallback(cells)
    assert fb["confusion"]["fn"] == 1 and fb["outcome"] == "does not detect or recover"


def _fake_ref(tmp, q="S_late", k=3):
    import json
    import os
    from stochsim.streams import derive_seed
    os.environ["RARE_EVENTS_OUT"] = str(tmp)
    root = Path(tmp)/"chain_cost_workload"/"ref"
    (root/q).mkdir(parents=True, exist_ok=True)
    X0, s0 = Q.start_state(q)
    for i in range(k):
        row = {"q": q, "shard": i, "n": R.SHARD, "seed": derive_seed(Q.ROOT_WORKLOAD, SEED_KEYS["chain_workload"], SEED_KEYS["chain_workload_ref"], q, i),
               "track": 0.5, "seconds": 1.0, "spec": R.spec_dict(Q.query_spec(q)),
               "x0": np.asarray(X0).round(6).tolist(), "s0": s0, "hit_mean": [0.7], "hit_site": [3], "hit_step": [9]}
        (root/q/f"shard_{i:05d}.json").write_text(json.dumps(row))
    (root/"manifest_panel.json").write_text(json.dumps({"shards": [{"q": q, "shard": i, "track": 0.5}
                                                                   for i in range(k)]}))
    return root


def test_reference_integrity_check():
    import json
    import os
    import tempfile
    old = os.environ.get("RARE_EVENTS_OUT")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            root = _fake_ref(tmp)
            assert R.check_manifests()["S_late"]["complete"]
            (root/"S_late"/"shard_00001.json").unlink()
            (root/"S_late"/"shard_00001.claim").write_text("x")
            c = R.check_manifests()["S_late"]
            assert not c["complete"] and c["missing"] == 1 and c["live_claims_without_shard"] == 1
            root = _fake_ref(tmp)
            r = json.loads((root/"S_late"/"shard_00002.json").read_text())
            r["seed"] += 1
            (root/"S_late"/"shard_00002.json").write_text(json.dumps(r))
            assert R.check_manifests()["S_late"]["bad"] == [2]
            out = R.refsum(write=False)
            assert out["Q"]["S_late"] == {"status": "reference incomplete"}
            assert all(v == {"status": "reference incomplete"} for v in out["T"].values())   # no T manifest
    finally:
        if old is None:
            os.environ.pop("RARE_EVENTS_OUT", None)
        else:
            os.environ["RARE_EVENTS_OUT"] = old


def test_widened_coverage_and_shared_bank_index():
    u = {"v": np.full(50, 1.08e-6), "c": np.full(50, 8.5e5), "sec": np.ones(50), "n": 50,
         "se": np.full(50, 0.02e-6), "hits": np.full(50, 500), "ess": np.full(50, 0.5), "maxw": np.full(50, 0.01),
         "hill": np.full(50, 3.0)}
    st = G.cell_stats(u, 1.0e-6, "pmix", ref_hw90=0.10)
    assert st["coverage90"] == 0.0 and st["coverage90_widened"] == 1.0
    cells = {("T085", 10): {"pmix": {**st, "C": 1.0, "accurate": True}, "ams": {"C": 2.0, "accurate": True}}}
    fb = G.fallback(cells)
    assert fb["reference_limited_cells"] == [("T085", 10)] and "one query" in fb["scope"]
    # the shared T index is used for every threshold of an importance-sampling arm
    seen = []
    orig = G.cell_stats
    try:
        G.cell_stats = lambda uu, p, arm, hw=0.0: (seen.append((arm, tuple(uu["v"][:3]))) or orig(uu, p, arm, hw))
        data, ref = {}, {}
        for q in ("T050", "T085"):
            ref[q] = {"p": 1e-6}
            for arm in ("pmix", "dp", "ams"):
                data[(q, arm, 10)] = {**u, "v": np.arange(50)*1e-8 + 1e-6}
        idx = {("T", "pmix", 0): np.array([7]*50), ("T", "dp", 0): np.array([7]*50)}
        for q in ("T050", "T085"):
            for arm in ("pmix", "dp", "ams"):
                idx[(q, arm, 0)] = np.array([3]*50)
        G.costs_from(data, ref, ["T050", "T085"], [10], idx)
        pm = [v for a, v in seen if a == "pmix"]
        am = [v for a, v in seen if a == "ams"]
        assert all(abs(v[0] - (1e-6 + 7e-8)) < 1e-15 for v in pm) and all(abs(v[0] - (1e-6 + 3e-8)) < 1e-15 for v in am)
    finally:
        G.cell_stats = orig
