"""Cost comparison on the 16-site chain: learned guide against weighted-ensemble splitting and cheap baselines.

Runs every arm on the 15-query workload of ``chain_cost_workload`` and writes raw rows (Section 4.6 of the report).
A separate report module grades the rows. Nothing here reads a reference probability.

Arms: ``full`` (trained chain guide after polishing), ``raw`` and ``tmL`` (reduced learners of ``chain_cost_reduced``),
``table`` (restart table refitted per setting), ``msm`` (mean-MSM of ``importance_sampling``, refitted per setting)
and ``we5`` / ``we1`` (weighted-ensemble harvests with 5e7 / 1e7 chain steps per run, read as splitting estimators).
AMS uses n = 200 for learned guides and n = 1000 for fitted guides. Seeds use the stream keys in ``common.SEED_KEYS``.

Usage (from the repository root, RARE_EVENTS_OUT set):
  python -m studies.rare_events.chain_cost_baselines run <group> <task> <ntasks>   # group: fit | learned | cheap
  python -m studies.rare_events.chain_cost_baselines val <task>                    # validation item <task> of validation_queries.json
  python -m studies.rare_events.chain_cost_baselines items <group>
  python -m studies.rare_events.chain_cost_baselines calib <out_dir>
Rows: $RARE_EVENTS_OUT/chain_cost_baselines/{fits,<KEY>/arms,val}/.
"""
from __future__ import annotations

import copy
import json
import math
import os
import pickle
import socket
import sys
import time
from pathlib import Path

import numpy as np

from stochsim.streams import derive_seed

from . import chain16 as A
from . import chain_cost_reduced as chain_reduced
from . import chain_cost_workload as Q
from . import importance_sampling as IS
from studies.rare_events.common import SEED_KEYS

ROOT_BASELINES = 20261210
KEY = os.environ.get("CHAIN_COST_BASELINES_KEY", SEED_KEYS["chain_baselines_eval"])
REPS, BLOCK = 50, 10
KILL = 0.05
N_LEARNED, N_CHEAP = 200, 1000
LEARNED = {"full": (10, 11, 12, 13, 14, 15), "raw": (10, 11, 12, 13, 14, 15), "tmL": (0, 1, 2)}
CHEAP_AMS = {"table": (0, 1, 2), "msm": (0, 1, 2)}
WE_BUDGET = {"we5": 5.0e7, "we1": 1.0e7}
WE_RUNS = 20
TABLE_KIND = "tmd"                        # chosen from tuning runs on the base query
T_ORDER = ["T050", "T040", "T060", "T025", "T070", "T010", "T080", "T085"]
SI = ["S_late", "S_sites", "S_T550", "S_swap", "S_T525", "I_ramp0", "I_cold0"]
PANEL = T_ORDER + SI                      # the workload's fixed accrual order (15 queries)
SETTINGS = ["base"] + SI


def n_of(arm: str) -> int:
    return N_LEARNED if arm in LEARNED else N_CHEAP


def models_of(arm: str) -> tuple:
    return LEARNED.get(arm) or CHEAP_AMS[arm]


def thresholds_of(setting: str) -> tuple:
    return tuple(Q.THRESHOLDS) if setting == "base" else (Q.query_spec(setting).threshold,)


def lag_of(steps: int) -> int:
    """10 if it divides the horizon, else the divisor closest to 10 (ties to the larger): 525 -> 7."""
    if steps % 10 == 0:
        return 10
    divs = [d for d in range(2, steps) if steps % d == 0]
    return min(divs, key=lambda d: (abs(d - 10), -d))


# Simulators of a setting

class StartEnv(A.Env):
    """The query's simulator whose reset returns the query's start state (start step 0 for every panel setting)."""
    __slots__ = ("_X0",)

    def __init__(self, sp, X0, name: str = "chain16"):
        super().__init__(sp, name)
        self._X0 = np.asarray(X0, float).copy()

    def reset(self, n: int) -> np.ndarray:
        return np.tile(self._X0, (n, 1))


def setting_env(setting: str):
    q = "T050" if setting == "base" else setting
    X0, s0 = Q.start_state(q)
    if s0 != 0:
        raise ValueError("fits support s0 = 0 only")
    return StartEnv(Q.query_spec(q), X0, name=f"chain16:{setting}")


# Restart tables and weighted-ensemble harvest

def _table_shell(kind: str, lag: int, dt: float, logq: np.ndarray):
    """A chain_cost_reduced.RestartTable carrying only what its __call__ / cells / _monotone / _fill use."""
    t = chain_reduced.RestartTable.__new__(chain_reduced.RestartTable)
    t.kind, t.lag, t.dt = kind, int(lag), float(dt)
    t.n_mean = len(chain_reduced.MEAN_EDGES) - 1
    t.n_dom = len(chain_reduced.DOM_EDGES) + 1 if kind == "tmd" else 1
    t.logq = logq
    return t


def harvest(env, rng: np.random.Generator, thresholds, *, kind: str = TABLE_KIND, budget: float = 5e7,
            lag: int = 10, tables: bool = True, min_walkers: int = 1) -> dict:
    """Weighted-ensemble harvest of chain_cost_reduced.RestartTable (same draws, same cells) for every threshold a.

        Returns the weighted-ensemble estimate of p(mean X(T) > a) and, optionally, the backward table for each a.
        Unvisited terminal cells default to 1{bin centre > a}. Returns {"we": {a: p_hat}, "logq": {a: array} | None, ...}.
    """
    clock = time.perf_counter()
    N = env.steps
    if N % lag:
        raise ValueError("lag must divide the horizon")
    K = N//lag
    sh = _table_shell(kind, lag, env.dt, None)
    nc = sh.n_mean*sh.n_dom
    walkers_slice = max(1, int((budget/K)//lag))
    X = env.reset(walkers_slice)
    w = np.full(walkers_slice, 1.0/walkers_slice)
    trans = []
    occ = np.zeros((K + 1, nc), bool)
    nwalk = np.zeros((K + 1, nc))
    steps_used = 0
    for k in range(K):
        c = sh.cells(X)
        occ[k, np.unique(c)] = True
        cells_k = np.flatnonzero(occ[k])
        Mk = max(min_walkers, walkers_slice//len(cells_k))
        order = np.argsort(c, kind="stable")
        cs = c[order]
        starts = np.searchsorted(cs, cells_k, side="left")
        ends = np.searchsorted(cs, cells_k, side="right")
        newX, neww, fromc = [], [], []
        for cc, a, b in zip(cells_k, starts, ends):
            idx = order[a:b]
            Wc = w[idx].sum()
            pick = idx[rng.choice(len(idx), size=Mk, p=w[idx]/Wc)]
            newX.append(X[pick]); neww.append(np.full(Mk, Wc/Mk)); fromc.append(np.full(Mk, cc))
            nwalk[k, cc] = Mk
        X, w, fc = np.concatenate(newX), np.concatenate(neww), np.concatenate(fromc)
        s0 = k*lag
        for j in range(lag):
            X = env.advance(X, s0 + j, None, rng.standard_normal(X.shape))
        steps_used += len(X)*lag
        trans.append((fc, sh.cells(X)))
    cN = sh.cells(X)
    occ[K, np.unique(cN)] = True
    mean_T = X.mean(-1)
    Wtot = np.bincount(cN, weights=w, minlength=nc)
    seen = Wtot > 0
    out = {"we": {}, "logq": {} if tables else None, "steps": int(steps_used), "walkers_per_slice": walkers_slice,
           "occupied_max": int(occ.sum(1).max()), "lag": lag, "kind": kind, "budget": budget}
    centres = 0.5*(chain_reduced.MEAN_EDGES[:-1] + chain_reduced.MEAN_EDGES[1:])
    for a in thresholds:
        fail = mean_T > a
        out["we"][f"{a:g}"] = float(np.sum(w[fail]))
        out.setdefault("we_failing_walkers", {})[f"{a:g}"] = int(fail.sum())
        if not tables:
            continue
        qN = np.repeat((centres > a).astype(float), sh.n_dom)
        Wf = np.bincount(cN, weights=w*fail, minlength=nc)
        qN[seen] = Wf[seen]/Wtot[seen]
        Qm = np.zeros((K + 1, nc))
        Qm[K] = qN
        for k in range(K - 1, -1, -1):
            fc, tc = trans[k]
            num = np.bincount(fc, weights=Qm[k + 1][tc], minlength=nc)
            den = np.bincount(fc, minlength=nc).astype(float)
            Qm[k] = sh._monotone(np.where(den > 0, num/np.maximum(den, 1), 0.0), occ[k], nwalk[k])
        out["logq"][f"{a:g}"] = np.log(np.maximum(sh._fill(Qm, occ), 1e-300))
    out["seconds"] = time.perf_counter() - clock
    return out


# Mean-MSM for several thresholds

def msm_fit(env, r: np.random.Generator, thresholds, n_plain: int = 20000, n_plant: int = 400,
            win: int = 10) -> dict:
    """importance_sampling.MSMMean's construction (same draws) with terminal counts per threshold. Returns
    {"logq": {a: array}, "steps", "seconds"}."""
    clock = time.perf_counter()
    M = IS.MSMMean
    NB = M.NB
    d, N = env.d, env.steps
    g1 = env.gate[1]
    C = np.zeros((N, NB, NB))
    term = {a: np.zeros((NB, 2)) for a in thresholds}
    steps = 0
    binm = lambda X: np.clip(np.searchsorted(M.EDGES, np.asarray(X, float).mean(-1), side="right") - 1, 0, NB - 1)

    def add(traj, s0):
        B = binm(traj)
        for j in range(B.shape[1] - 1):
            np.add.at(C[s0 + j], (B[:, j], B[:, j + 1]), 1)
        if s0 + B.shape[1] - 1 == N:
            mT = traj[:, -1].mean(-1)
            for a in thresholds:
                np.add.at(term[a], (B[:, -1], (mT > a).astype(int)), 1)
    for c in range(0, n_plain, 5000):
        k = min(5000, n_plain - c)
        add(env.simulate(env.reset(k), np.zeros(k, np.int64), r.standard_normal((k, N, d))), 0)
        steps += k*N
    for s0 in range(g1, N, 40):
        for Lp in range(1, d + 1):
            X = -0.87 + 0.05*r.standard_normal((n_plant, d))
            a_ = r.integers(0, d - Lp + 1, n_plant)
            for i in range(n_plant):
                X[i, a_[i]:a_[i] + Lp] = 1.0 + 0.05*r.standard_normal(Lp)
            add(env.simulate(X, np.full(n_plant, s0), r.standard_normal((n_plant, N, d)))[:, s0:], s0)
            steps += n_plant*(N - s0)
    drive = C[g1:].sum(0)
    P = np.zeros_like(C)
    for s in range(N):
        lo, hi = max(0, s - win), min(N, s + win + 1)
        Cs = C[lo:hi].sum(0)
        for l in range(NB):
            row = Cs[l] if Cs[l].sum() >= 20 else drive[l]
            if row.sum() == 0:
                row = np.eye(NB)[l]
            P[s, l] = row/row.sum()
    out = {"logq": {}, "steps": int(steps)}
    for a in thresholds:
        pf = (term[a][:, 1] + 0.5)/(term[a].sum(1) + 1.0)
        q = np.zeros((N + 1, NB))
        q[N] = pf
        for s in range(N - 1, -1, -1):
            q[s] = P[s] @ q[s + 1]
        out["logq"][f"{a:g}"] = np.log(np.maximum(q, 1e-300))
    out["seconds"] = time.perf_counter() - clock
    return out


def _msm_shell(logq: np.ndarray, dt: float):
    m = IS.MSMMean.__new__(IS.MSMMean)
    m.logq, m.dt = logq, float(dt)
    return m


# Paths and keys

def base_out() -> Path:
    return Path(os.environ.get("RARE_EVENTS_OUT", "output"))


def out_root() -> Path:
    return Path(os.environ.get("CHAIN_COST_BASELINES_OUT") or str(base_out()/"chain_cost_baselines"))


def baseline_rng(key: str, *parts) -> np.random.Generator:
    return np.random.default_rng(derive_seed(ROOT_BASELINES, SEED_KEYS["chain_baselines"], key, *parts))


def fit_path(kind: str, setting: str, seed: int) -> Path:
    """kind: we5 | we1 | msm. JSON record (+ .npz tables for we5 seeds in CHEAP_AMS['table'] and msm)."""
    return out_root()/"fits"/setting/f"{kind}-{seed}.json"


# Trained learned models

def learned_file(arm: str, seed: int) -> Path:
    if arm == "full":
        return Q.models_dir()/f"polish-{seed}.pkl"
    fam = {"raw": "raw", "tmL": "tm"}[arm]
    return base_out()/"chain_cost_reduced"/"learn"/fam/"models"/f"polish-{seed}.pkl"


def deploy_learned(score, env):
    """chain_cost_workload.deploy (proto = the query's public schedule), keeping the guide's feature kind."""
    sc = Q.deploy(score, env)
    kind = getattr(score, "proto", {}).get("feature_kind")
    if kind is not None:
        sc.proto = {**sc.proto, "feature_kind": kind}
    return sc


def ams_score(arm: str, m: int, q: str, env):
    """The trained or fitted AMS guide of (arm, model or fit m) for query q, deployed on the query's simulator."""
    if arm in LEARNED:
        with open(learned_file(arm, m), "rb") as f:
            return deploy_learned(pickle.load(f), env)
    a = f"{env.threshold:g}"
    setting = Q.setting_of(q)
    if arm == "table":
        z = np.load(fit_path("we5", setting, m).with_suffix(".npz"))
        return _table_shell(TABLE_KIND, int(z["lag"]), env.dt, z[f"a{a}"])
    if arm == "msm":
        z = np.load(fit_path("msm", setting, m).with_suffix(".npz"))
        return _msm_shell(z[f"a{a}"], env.dt)
    raise KeyError(arm)


# Work items

def items(group: str) -> list[dict]:
    out = []
    if group == "fit":
        for st in SETTINGS:
            for kind in WE_BUDGET:
                out += [{"type": "fit", "kind": kind, "setting": st, "seed": s} for s in range(WE_RUNS)]
            out += [{"type": "fit", "kind": "msm", "setting": st, "seed": s} for s in CHEAP_AMS["msm"]]
    elif group in ("learned", "cheap"):
        arms = LEARNED if group == "learned" else CHEAP_AMS
        for arm in arms:
            for q in PANEL:
                for m in models_of(arm):
                    out += [{"type": "ams", "arm": arm, "q": q, "m": m, "lo": lo} for lo in range(0, REPS, BLOCK)]
    else:
        raise ValueError(group)
    return out


def block_path(it: dict) -> Path:
    return out_root()/KEY/"arms"/it["q"]/f"{it['arm']}-{it['m']}.b{it['lo']:03d}.jsonl"


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    tmp.replace(path)


def run_fit(it: dict, *, budget_scale: float = 1.0, msm_kw: dict | None = None) -> str:
    kind, st, seed = it["kind"], it["setting"], it["seed"]
    path = fit_path(kind, st, seed)
    if path.exists():
        return f"skip {path}"
    env = setting_env(st)
    thr = thresholds_of(st)
    r = baseline_rng(SEED_KEYS["chain_baselines_fit"], kind, st, seed)
    if kind == "msm":
        res = msm_fit(env, r, thr, **(msm_kw or {}))
        tabs = res["logq"]
        rec = {"kind": kind, "setting": st, "seed": seed, "steps": res["steps"], "seconds": res["seconds"]}
        extra = {}
    else:
        keep = seed in CHEAP_AMS["table"] and kind == "we5"
        res = harvest(env, r, thr, budget=WE_BUDGET[kind]*budget_scale, lag=lag_of(env.steps), tables=keep)
        tabs = res["logq"]
        rec = {"kind": kind, "setting": st, "seed": seed, "table_kind": TABLE_KIND,
               **{k: v for k, v in res.items() if k != "logq"}}
        extra = {"lag": np.array(res["lag"])}
    rec["host"] = socket.gethostname()
    if tabs:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npz")
        np.savez_compressed(tmp, **{f"a{a}": v for a, v in tabs.items()}, **extra)
        tmp.replace(path.with_suffix(".npz"))
    _atomic_write(path, json.dumps(rec) + "\n")
    return f"done {path}"


def ams_row(arm: str, q: str, m: int, r: np.random.Generator, score, env, X0, s0, n: int) -> dict:
    clock = time.perf_counter()
    run = Q.ams_start(env, n, score, r, X0, s0, kill=KILL)
    return {"q": q, "arm": arm, "m": m, "n": n, "value": run.value, "steps": run.steps,
            "iterations": run.iterations, "seconds": time.perf_counter() - clock}


def run_ams(it: dict, *, block: int = BLOCK, n: int | None = None) -> str:
    path = block_path(it)
    if path.exists():
        return f"skip {path}"
    arm, q, m = it["arm"], it["q"], it["m"]
    env = Q.query_env(q)
    X0, s0 = Q.start_state(q)
    score = ams_score(arm, m, q, env)
    n = n_of(arm) if n is None else n
    rows = []
    for rep in range(it["lo"], it["lo"] + block):
        rows.append({**ams_row(arm, q, m, baseline_rng(KEY, arm, q, m, rep), score, env, X0, s0, n), "rep": rep,
                     "host": socket.gethostname()})
    _atomic_write(path, "".join(json.dumps(x) + "\n" for x in rows))
    return f"done {path}"


EST_SEC = {"full": 230, "raw": 230, "tmL": 230, "table": 700, "msm": 700, "we5": 100, "we1": 25, "msm_fit": 60}


def assignment(group: str, n_tasks: int) -> list[list[dict]]:
    its = items(group)

    def cost(i):
        if i["type"] == "fit":
            return EST_SEC["msm_fit" if i["kind"] == "msm" else i["kind"]]
        return EST_SEC[i["arm"]]*(1.5 if i["q"] in ("T080", "T085") else 1.0)
    c = [cost(i) for i in its]
    order = sorted(range(len(its)), key=lambda j: (-c[j], j))
    load, out = [0.0]*n_tasks, [[] for _ in range(n_tasks)]
    for j in order:
        t = min(range(n_tasks), key=lambda k: (load[k], k))
        load[t] += c[j]
        out[t].append(its[j])
    return out


def run(group: str, task: int, n_tasks: int) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    for it in assignment(group, n_tasks)[task]:
        clock = time.perf_counter()
        msg = run_fit(it) if it["type"] == "fit" else run_ams(it)
        print(msg, f"{time.perf_counter() - clock:.0f}s", flush=True)


# Validation (items from validation_queries.json)

def validation_queries_path() -> Path:
    return out_root()/"validation_queries.json"


def val_path(it: dict) -> Path:
    return out_root()/"val"/it["arm"]/it["q"]/f"b{it['b']:03d}.jsonl"


def run_val_item(it: dict) -> str:
    """One validation batch: k fresh units of arm at query q (own stream key). AMS arms use model models[b % K]. WE arms
    run k fresh harvests of the query's setting."""
    path = val_path(it)
    if path.exists():
        return f"skip {path}"
    arm, q, b, k = it["arm"], it["q"], it["b"], it["k"]
    rows = []
    if arm in WE_BUDGET:
        st = Q.setting_of(q)
        env = setting_env(st)
        a = Q.query_spec(q).threshold
        for i in range(k):
            res = harvest(env, baseline_rng(SEED_KEYS["chain_baselines_validation"], arm, q, b, i), (a,), budget=WE_BUDGET[arm], lag=lag_of(env.steps),
                          tables=False)
            rows.append({"arm": arm, "q": q, "b": b, "i": i, "value": res["we"][f"{a:g}"], "steps": res["steps"],
                         "seconds": res["seconds"], "host": socket.gethostname()})
    else:
        ms = models_of(arm)
        m = ms[b % len(ms)]
        env = Q.query_env(q)
        X0, s0 = Q.start_state(q)
        score = ams_score(arm, m, q, env)
        for i in range(k):
            rows.append({**ams_row(arm, q, m, baseline_rng(SEED_KEYS["chain_baselines_validation"], arm, q, b, i), score, env, X0, s0, n_of(arm)),
                         "b": b, "i": i, "host": socket.gethostname()})
    _atomic_write(path, "".join(json.dumps(x) + "\n" for x in rows))
    return f"done {path}"


def val(task: int) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    chosen = json.loads(validation_queries_path().read_text())
    its = chosen["items"]
    if task >= len(its):
        print(f"no item {task} (of {len(its)})")
        return
    clock = time.perf_counter()
    print(run_val_item(its[task]), f"{time.perf_counter() - clock:.0f}s", flush=True)


# Timing calibration

def calib(out: str, reps: int = 3) -> None:
    """Timing calibration in one process on one node (own stream key, timing only).

        Measures seconds per simulator step of every AMS arm (queries T050 and T085, ``reps`` runs each), of the fits and
        of the plain Monte Carlo kernel. It also replays the AMS timing runs of ``chain_cost_workload.calib`` to get the
        speed ratio to the node that ran training.
    """
    from . import chain16_mc as MC
    res = {"host": socket.gethostname(), "time": time.time()}
    env_b = setting_env("base")
    fits = {}
    for kind in ("we5", "we1"):
        h = harvest(env_b, baseline_rng(SEED_KEYS["chain_baselines_calib"], kind), thresholds_of("base"), budget=WE_BUDGET[kind],
                    tables=(kind == "we5"))
        res[f"fit_{kind}"] = {"seconds": h["seconds"], "steps": h["steps"], "sec_per_step": h["seconds"]/h["steps"]}
        if kind == "we5":
            fits["table"] = h["logq"]
    ms = msm_fit(env_b, baseline_rng(SEED_KEYS["chain_baselines_calib"], "msm"), thresholds_of("base"))
    res["fit_msm"] = {"seconds": ms["seconds"], "steps": ms["steps"], "sec_per_step": ms["seconds"]/ms["steps"]}
    fits["msm"] = ms["logq"]
    for arm in ("full", "raw", "tmL", "table", "msm"):
        t, st, per = 0.0, 0, {}
        for q in ("T050", "T085"):
            env = Q.query_env(q)
            a = f"{env.threshold:g}"
            if arm in LEARNED:
                sc = ams_score(arm, models_of(arm)[0], q, env)
            elif arm == "table":
                sc = _table_shell(TABLE_KIND, 10, env.dt, fits["table"][a])
            else:
                sc = _msm_shell(fits["msm"][a], env.dt)
            for rep in range(reps):
                row = ams_row(arm, q, 0, baseline_rng(SEED_KEYS["chain_baselines_calib"], arm, q, rep), sc, env, None, 0, n_of(arm))
                t += row["seconds"]
                st += row["steps"]
                per.setdefault(q, []).append([row["seconds"], row["steps"]])
        res[arm] = {"seconds": t, "steps": st, "sec_per_step": t/st, "runs": per}
    # exact replay of the AMS part of chain_cost_workload.calib
    saved = Q.KEY
    Q.KEY = SEED_KEYS["chain_workload_calib"]
    try:
        env = Q.query_env("T050")
        models = Q.load_models(10)
        t, st = 0.0, 0
        for rep in range(3):
            run_ = Q.ams_start(env, Q.AMS_N, Q.deploy(models["polish"], env), Q.qrng("ams", "calib", 10, rep))
            t += run_.seconds
            st += run_.steps
        res["workload_replay_ams"] = {"seconds": t, "steps": st, "sec_per_step": t/st}
    finally:
        Q.KEY = saved
    c = time.perf_counter()
    MC.run(A.CHOSEN, 200_000, baseline_rng(SEED_KEYS["chain_baselines_calib"], "mc"))
    t = time.perf_counter() - c
    res["mc"] = {"seconds": t, "steps": 200_000*A.CHOSEN.steps, "sec_per_step": t/(200_000*A.CHOSEN.steps)}
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out)/f"calib_{socket.gethostname()}_{int(time.time())}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: (v.get("sec_per_step") if isinstance(v, dict) else v) for k, v in res.items()}), flush=True)



def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv[0] == "run":
        run(argv[1], int(argv[2]), int(argv[3]))
    elif argv[0] == "val":
        val(int(argv[1]))
    elif argv[0] == "items":
        print(len(items(argv[1])), "items")
    elif argv[0] == "calib":
        calib(argv[1])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
