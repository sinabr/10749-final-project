"""Cost comparison on the 16-site chain (chain_cost_baselines, chain_cost_report): copied fits equal their originals,
settings, deployment of learned guides, seed keys, a source check that no reference value is read,
and the cost arithmetic and interval summaries on synthetic rows."""
import inspect
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from studies.rare_events import chain16 as A
from studies.rare_events import chain16_control_learning as L
from studies.rare_events import chain_cost_reduced as chain_reduced
from studies.rare_events import chain_cost_workload as Q
from studies.rare_events import chain_cost_report as G
from studies.rare_events import chain_cost_baselines as W
from studies.rare_events import importance_sampling as IS
from studies.rare_events.common import SEED_KEYS


def test_harvest_equals_restart_table_one_threshold():
    env = Q.query_env("T050")
    for kind in ("tmd", "tm"):
        t = chain_reduced.RestartTable(env, np.random.default_rng(7), kind, budget=4e4, lag=10)
        h = W.harvest(env, np.random.default_rng(7), (0.5,), kind=kind, budget=4e4, lag=10)
        assert np.array_equal(t.logq, h["logq"]["0.5"])
        assert t.we_p_hat == h["we"]["0.5"] and t.build_steps == h["steps"]


def test_harvest_multi_threshold_same_draws():
    env = Q.query_env("T050")
    h1 = W.harvest(env, np.random.default_rng(3), (0.5,), budget=3e4)
    h8 = W.harvest(env, np.random.default_rng(3), Q.THRESHOLDS, budget=3e4)
    assert np.array_equal(h1["logq"]["0.5"], h8["logq"]["0.5"]) and h1["we"]["0.5"] == h8["we"]["0.5"]
    we = [h8["we"][f"{a:g}"] for a in Q.THRESHOLDS]
    assert all(x >= y for x, y in zip(we, we[1:]))          # nested thresholds: non-increasing WE estimates
    sh = W._table_shell("tmd", 10, env.dt, h8["logq"]["0.85"])
    X = np.random.default_rng(0).normal(-0.8, 0.2, size=(4, 7, env.d))
    assert np.isfinite(sh(X, np.broadcast_to(np.arange(7)*env.dt, (4, 7)))).all()


def test_msm_fit_equals_msm_mean_one_threshold():
    env = Q.query_env("T050")
    m = IS.MSMMean(env, np.random.default_rng(5), n_plain=60, n_plant=2)
    f = W.msm_fit(env, np.random.default_rng(5), (0.5, 0.25), n_plain=60, n_plant=2)
    assert np.array_equal(m.logq, f["logq"]["0.5"]) and m.build_steps == f["steps"]
    sh = W._msm_shell(f["logq"]["0.5"], env.dt)
    X = np.random.default_rng(1).normal(-0.8, 0.2, size=(3, 5, env.d))
    t = np.broadcast_to(np.arange(5)*env.dt, (3, 5))
    assert np.array_equal(sh(X, t), m(X, t))


def test_lags_and_settings():
    assert W.lag_of(500) == 10 and W.lag_of(550) == 10 and W.lag_of(525) == 7
    assert W.SETTINGS == ["base", "S_late", "S_sites", "S_T550", "S_swap", "S_T525", "I_ramp0", "I_cold0"]
    assert W.PANEL == W.T_ORDER + W.SI and len(W.PANEL) == 15
    for st in W.SETTINGS:
        env = W.setting_env(st)
        q = "T050" if st == "base" else st
        ref = Q.query_env(q)
        X0, s0 = Q.start_state(q)
        assert s0 == 0 and np.array_equal(env.reset(3), np.tile(X0, (3, 1)))
        assert env.steps == ref.steps and env.gate == ref.gate and env.threshold == ref.threshold
        Z = np.random.default_rng(0).standard_normal((2, env.d))
        assert np.array_equal(env.advance(env.reset(2), 3, None, Z), ref.advance(np.tile(X0, (2, 1)), 3, None, Z))
    assert W.thresholds_of("base") == tuple(Q.THRESHOLDS) and W.thresholds_of("S_T525") == (0.5,)


def _lv2(env, seed=0):
    net = L._net(env.d + 2 + 8, seed)
    F = L.features(env, np.random.default_rng(seed).normal(size=(50, env.d)), np.linspace(0, env.horizon, 50))
    return L._to_score(net, F.mean(0), F.std(0) + 1e-6, env)


def test_deploy_keeps_reduced_kind():
    base, q = Q.query_env("T050"), Q.query_env("S_T550")
    full = _lv2(base)
    assert W.deploy_learned(full, q).proto == Q.deploy(full, q).proto
    with chain_reduced.patched("raw"):
        net = L._net(base.d + 8, 1)
        F = L.features(base, np.random.default_rng(1).normal(size=(50, base.d)), np.linspace(0, 5, 50))
        raw = L._to_score(net, F.mean(0), F.std(0) + 1e-6, base)
    assert isinstance(raw, chain_reduced.ReducedScore) and raw.kind == "raw"
    d = W.deploy_learned(raw, q)
    assert d.kind == "raw" and d.proto["horizon"] == q.horizon and raw.proto["horizon"] == base.horizon
    X = np.random.default_rng(2).normal(-0.9, 0.1, size=(4, base.d))
    assert np.allclose(W.deploy_learned(raw, base)(X, np.full(4, 1.2)), raw(X, np.full(4, 1.2)))


def test_keys_fresh_and_distinct():
    assert W.ROOT_BASELINES not in (Q.ROOT_WORKLOAD, A.ROOT, 20261207) and W.KEY == SEED_KEYS["chain_baselines_eval"]
    a = W.baseline_rng(W.KEY, "full", "T050", 10, 0).random()
    b = W.baseline_rng(W.KEY, "raw", "T050", 10, 0).random()
    c = W.baseline_rng(W.KEY, "full", "T060", 10, 0).random()
    d = W.baseline_rng(SEED_KEYS["chain_baselines_validation"], "full", "T050", 10, 0).random()
    assert len({a, b, c, d}) == 4


def test_items_counts():
    assert len(W.items("fit")) == 8*(20 + 20 + 3)
    assert len(W.items("learned")) == (6 + 6 + 3)*15*5
    assert len(W.items("cheap")) == (3 + 3)*15*5
    for st in ("fit", "learned", "cheap"):
        a = W.assignment(st, 37)
        assert sum(len(x) for x in a) == len(W.items(st))


def test_label_free_audit():
    src = inspect.getsource(W)
    for bad in ("chain_cost_references", "chain_cost_workload_report", "chain_cost_report", "chain16_eval", "refsum",
                "workload_report", "baselines_report", "p_ref", "6.141e-6", "6.22"):
        assert bad not in src, bad
    assert "chain16_mc" in src.split("def calib")[1].split("def main")[0]           # timing only, inside calib
    assert "chain16_mc" not in src.split("def calib")[0]


def _fake(tmp, n_ams=50):
    """Synthetic rows: every AMS cell has relMSE 0.04 at unit steps 1e6 (C = 4e6). WE cells relMSE 0.01 at 5e7."""
    os.environ["CHAIN_COST_BASELINES_OUT"] = tmp
    v = np.ones(n_ams)
    v[::2], v[1::2] = 1.2, 0.8           # relMSE 0.04
    data, fits = {}, {}
    for arm in G.ARMS:
        for q in W.PANEL:
            for m in G.models(arm):
                if arm in W.WE_BUDGET:
                    vv = np.ones(20)
                    vv[::2], vv[1::2] = 1.1, 0.9
                    data[(arm, q, m)] = {"v": vv, "c": np.full(20, 5e7), "sec": np.ones(20), "n": 20}
                else:
                    data[(arm, q, m)] = {"v": v.copy(), "c": np.full(n_ams, 1e6), "sec": np.ones(n_ams), "n": n_ams}
    for arm in ("table", "msm"):
        for st in W.SETTINGS:
            for m in G.models(arm):
                fits[(arm, st, m)] = {"steps": 5e7, "seconds": 100.0}
    ref = {q: {"p": 1.0, "se": 0.0} for q in W.PANEL}
    rate = {a: 1e-5 for a in ("full", "raw", "tmL", "table", "msm")}
    rate.update({"we5": 2e-6, "we1": 2e-6, "fit_we5": 2e-6, "fit_msm": 2e-6, "mc": 4e-7})
    cal = {"rate": rate, "node_ratio": 1.0}
    return data, fits, ref, cal


def test_cost_arithmetic_and_reading():
    with tempfile.TemporaryDirectory() as tmp:
        data, fits, ref, cal = _fake(tmp)
        tw = float(np.mean(list(G.TRAIN_WALL.values())))
        full = G.arm_total("full", W.PANEL, data, fits, ref, cal)
        assert np.isclose(full["steps"], G.TRAIN_STEPS + 15*4e6) and np.isclose(full["wall"], tw + 15*4e6*1e-5)
        tab = G.arm_total("table", W.PANEL, data, fits, ref, cal, tuning=False)
        assert np.isclose(tab["steps"], 8*5e7 + 15*4e6)                 # one fit per setting, AMS per query
        si = G.arm_total("table", W.SI, data, fits, ref, cal, tuning=False)
        assert np.isclose(si["steps"], 7*5e7 + 7*4e6)
        we = G.arm_total("we5", W.PANEL, data, fits, ref, cal, tuning=False)
        assert np.isclose(we["steps"], 5e7 + 7*5e7)                     # threshold family: one harvest answers all 8
        tu = G.arm_total("we5", W.PANEL, data, fits, ref, cal)
        assert np.isclose(tu["steps"] - we["steps"], G.TUNING_FIT_STEPS)
        assert np.isclose(G.mc_total(["T050", "T085"], {"T050": {"p": 1e-2}, "T085": {"p": 1e-3}}, cal)["steps"],
                          500*(1 - 1e-3)/(0.01*1e-3))
        boot = G.bootstrap(data, fits, ref, cal, {**{k: "we5" for k in G.PANELS},
                                                  **{f"{k}|ams_only": "table" for k in G.PANELS}}, n_boot=20)
        r = G.reading(boot, {}, "best")
        assert r["reading"] == "repays" if boot["ci90"]["all|wall|full/best"][1] < 1 else r["reading"] in (
            "tie", "splitting cheaper")
        # full wall = tw + 600 s, about 1e4 s. we5 wall = (3e8 + 4e8) * 2e-6 + ... is much smaller, so splitting is cheaper
        assert r["reading"] == "splitting cheaper"
        pq = G.per_query(data, ref, cal)
        assert G.n_accurate_queries(pq, "full") == 15
        t = G.transfer_status("raw", pq, boot)
        assert t["status"] == "matches" and np.allclose(t["query_cost_ratio_ci90"], [1, 1])


def test_cell_rules():
    u = {"v": np.r_[np.full(45, 1.0), np.full(5, 3.0)], "c": np.full(50, 10.0), "sec": np.ones(50), "n": 50}
    c = G.cell(u, 1.0, "full")
    assert c["accurate"] and np.isclose(c["within_2x"], 0.9) and np.isclose(c["rel_mse"], 0.4)
    assert np.isclose(c["C"], 10*40) and "coverage90" in c
    w = G.cell({"v": np.ones(20), "c": np.full(20, 5.0), "sec": np.ones(20), "n": 20}, 1.0, "we5")
    assert w["accurate"] and w["C"] == 5.0 and w["n"] == 20
