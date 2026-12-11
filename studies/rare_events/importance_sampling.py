"""Plain importance sampling (IS) with the trained control-learning controllers, and the mean-MSM baseline guide.

Each query draws N_PATHS = 1,700 paths from a trained sampler M (about the cost of one AMS run) and returns the
unbiased estimator p_hat = (1/N) sum_i w_i 1{fail_i}, w = dP/dM. Sub-arms: ``pmix`` (M = 0.7 Q_polish + 0.3 Q_init,
the polishing training sampler), ``lv2`` (M = Q_init, the control-learning controller alone) and ``lv2mix``
(M = 0.7 Q_init + 0.3 P, a defensive mixture with the uncontrolled law). ``MSMMean`` is a 1-D Markov-state-model
committor table fitted from simulation only. It is a cheap AMS guide baseline on the 16-site chain, also used by
``chain_cost_reduced`` and ``chain_cost_baselines`` (Section 4.6). No reference probability or exact solution is read.

Usage (from the repository root):
  python -m studies.rare_events.importance_sampling run <task>        # assignment()[task], skipping finished blocks
  python -m studies.rare_events.importance_sampling items             # count and list the work items
Rows: $RARE_EVENTS_OUT/importance_sampling/<KEY>/<system>/<model>__<sub>.b<lo>.jsonl (+ .npz with the failing paths' log w).
"""
from __future__ import annotations

import json
import math
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from stochsim.streams import derive_seed
from studies.rare_events.common import SEED_KEYS

ROOT_IS = 20261207
KEY = os.environ.get("IMPORTANCE_SAMPLING_KEY", SEED_KEYS["importance_sampling_eval"])
N_PATHS = int(os.environ.get("IMPORTANCE_SAMPLING_PATHS", "1700"))
QUERIES = int(os.environ.get("IMPORTANCE_SAMPLING_QUERIES", "50"))
BLOCK = int(os.environ.get("IMPORTANCE_SAMPLING_BLOCK", "10"))
TASKS = 20
SUBARMS = ("pmix", "lv2", "lv2mix")
MIXES = {"pmix": (0.7, 0.3, 0.0), "lv2": (1.0, 0.0, 0.0), "lv2mix": (0.7, 0.0, 0.3)}   # (cur, init, natural)
AC_SEEDS = (0, 1, 2, 10, 11, 12, 13, 14, 15)
GATED_SEEDS = (10, 11, 12, 13, 14, 15)
# system names. They are part of the stream keys of the queries
CHAIN, GATED = SEED_KEYS["importance_sampling_chain"], SEED_KEYS["importance_sampling_gated_prefix"]
MSM_REPS = 50


def out_root() -> Path:
    return Path(os.environ.get("RARE_EVENTS_OUT", "output"))/"importance_sampling"/KEY


def qrng(system: str, model: str, sub: str, rep: int) -> np.random.Generator:
    return np.random.default_rng(derive_seed(ROOT_IS, SEED_KEYS["importance_sampling"], KEY, system, model, sub, rep))


# --------------------------------------------------------------------------- per-query label-free statistics

def hill_from_logs(logs: np.ndarray, k: int) -> float | None:
    """Hill tail index from the top-k log values (k / sum_{i<k} (x_(i) - x_(k)))."""
    x = np.sort(np.asarray(logs, float))[::-1]
    if len(x) <= k:
        return None
    s = float(np.sum(x[:k] - x[k]))
    return float(k/s) if s > 0 else None


def query_stats(log_w: np.ndarray, hit: np.ndarray, n: int) -> dict:
    """Unbiased p_hat, the self-normalized p_hat, ESS fraction of the weighted indicator (/n), the largest
    failing weight's share of the failing weight sum, and the per-query Hill alpha of the failing weights
    (top k = max(5, ceil(0.05 hits)))."""
    hits = int(hit.sum())
    out = {"paths": int(n), "hits": hits, "frac_hit": hits/n}
    lw_all = logsumexp(log_w)
    out["log_sum_w_all"] = float(lw_all)
    if not hits:
        return {**out, "value": 0.0, "value_sn": 0.0, "log_value": None, "ess_frac": 0.0, "max_w_share": None,
                "hill_alpha_q": None}
    lw = log_w[hit]
    ls = logsumexp(lw)
    z = np.exp(lw - lw.max())
    out.update(value=float(math.exp(ls - math.log(n))), log_value=float(ls - math.log(n)),
               value_sn=float(math.exp(ls - lw_all)), ess_frac=float(z.sum()**2/np.sum(z*z)/n),
               max_w_share=float(z.max()/z.sum()), hill_alpha_q=hill_from_logs(lw, max(5, math.ceil(0.05*hits))))
    return out


# --------------------------------------------------------------------------- 16-site chain

def ac_components(seed: int, sub: str) -> tuple[list, dict]:
    """[(weight, guide or None)] for the sub-arm. None is the uncontrolled law."""
    from . import chain16_control_learning as L
    from . import chain16_polishing as PO
    ini, info = PO.init_score(seed)
    w = MIXES[sub]
    if sub == "pmix":
        with open(L.out_dir()/"models"/f"polish-{seed}.pkl", "rb") as f:
            pol = pickle.load(f)
        return [(w[0], pol), (w[1], ini)], info
    if sub == "lv2":
        return [(1.0, ini)], info
    return [(w[0], ini), (w[2], None)], info


def ac_sample(env, n: int, rng: np.random.Generator, comps: list) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """n paths from M = sum_k w_k Q_k (Q_k None: uncontrolled) through ``env.advance`` only, with log_w = -log dM/dP
    along each path (full mixture density). With comps [(0.7, cur), (0.3, ini)] this matches
    ``chain16_polishing.sample_mixture`` random number for random number (see the tests)."""
    from . import chain16_control_learning as L
    from . import chain16_polishing as PO
    w = np.array([c[0] for c in comps], float)
    K = len(comps)
    comp = rng.choice(K, size=n, p=w/w.sum())
    N, dt, d = env.steps, env.dt, env.d
    eps = L.env_eps(env)
    sig, sq = math.sqrt(2*eps), math.sqrt(dt)
    ctrl = [k for k in range(K) if comps[k][1] is not None]
    X = env.reset(n)
    lq = np.zeros((K, n))
    for s in range(N):
        e = rng.standard_normal((n, d))
        A, own = {}, np.zeros((n, d))
        for k in ctrl:
            same = [j for j in A if comps[j][1] is comps[k][1]]
            A[k] = A[same[0]] if same else PO.control(comps[k][1], X, s, eps)/sig
            mk = comp == k
            own[mk] = A[k][mk]
        xp = e + own*sq
        for k in ctrl:
            lq[k] += (A[k]*xp).sum(1)*sq - 0.5*(A[k]*A[k]).sum(1)*dt
        X = env.advance(X, s, own*sig, e)
    with np.errstate(divide="ignore"):
        lm = logsumexp(np.log(w/w.sum())[:, None] + lq, axis=0)
    return -lm, env.failed(X), comp


# ---------------------------------------------------------------------- gated diffusion (trust_region_ce.sample_mixture)

def gated_components(variant: str, seed: int, sub: str) -> tuple:
    os.environ["GATED_VARIANT"] = variant
    from . import time_offset as T
    from . import polishing as S2
    with open(S2.init_path(seed), "rb") as fh:
        init = T.with_offset(pickle.load(fh), None)
    if sub == "pmix":
        with open(S2.out_dir()/"models"/f"p1-{seed}.pkl", "rb") as fh:
            cur = pickle.load(fh)
    else:
        cur = init
    return cur, init, MIXES[sub], {"init_path": str(S2.init_path(seed))}


def gated_sample(variant: str, n: int, rng, cur, init, mix) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    os.environ["GATED_VARIANT"] = variant
    from . import control_learning as D
    from . import trust_region_ce as S1
    m = D.base_model(0.1)                        # = polishing.P1_EPS, the training sampler's model
    with np.errstate(divide="ignore"):
        b = S1.sample_mixture(m, n, rng, cur, init, mix=mix)
    return b["log_w"], b["hit"], b["comp"], m.steps


# --------------------------------------------------------------------------- 16-site chain: MSM baseline (AMS guide)

class MSMMean:
    """Label-free 1-D Markov-state model on the binned spatial mean (44 bins on [-1.1, 1.1]). Transition counts
    come from 20,000 plain paths plus restarts from planted domains after the gate, pooled over windows of +-10
    steps. Terminal P(fail | bin) comes from simulated outcomes and the committor from backward recursion.
    Guide value: log q(t, bin) + 1e-3 mean(X)."""
    NB = 44
    EDGES = np.linspace(-1.1, 1.1, NB + 1)

    def binm(self, X):
        return np.clip(np.searchsorted(self.EDGES, np.asarray(X, float).mean(-1), side="right") - 1, 0, self.NB - 1)

    def __init__(self, env, r, n_plain=20000, n_plant=400, win=10):
        NB = self.NB
        d, N = env.d, env.steps
        g1 = env.gate[1]
        C = np.zeros((N, NB, NB))
        term = np.zeros((NB, 2))
        self.build_steps = 0

        def add(traj, s0):
            B = self.binm(traj)
            for j in range(B.shape[1] - 1):
                np.add.at(C[s0 + j], (B[:, j], B[:, j + 1]), 1)
            if s0 + B.shape[1] - 1 == N:
                np.add.at(term, (B[:, -1], env.failed(traj[:, -1]).astype(int)), 1)
        for c in range(0, n_plain, 5000):
            k = min(5000, n_plain - c)
            add(env.simulate(env.reset(k), np.zeros(k, np.int64), r.standard_normal((k, N, d))), 0)
            self.build_steps += k*N
        for s0 in range(g1, N, 40):
            for Lp in range(1, d + 1):
                X = -0.87 + 0.05*r.standard_normal((n_plant, d))
                a = r.integers(0, d - Lp + 1, n_plant)
                for i in range(n_plant):
                    X[i, a[i]:a[i] + Lp] = 1.0 + 0.05*r.standard_normal(Lp)
                add(env.simulate(X, np.full(n_plant, s0), r.standard_normal((n_plant, N, d)))[:, s0:], s0)
                self.build_steps += n_plant*(N - s0)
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
        pf = (term[:, 1] + 0.5)/(term.sum(1) + 1.0)
        q = np.zeros((N + 1, NB))
        q[N] = pf
        for s in range(N - 1, -1, -1):
            q[s] = P[s] @ q[s + 1]
        self.logq = np.log(np.maximum(q, 1e-300))
        self.dt = env.dt

    def __call__(self, X, t):
        s = np.rint(np.asarray(t, float)/self.dt).astype(int)
        return self.logq[s, self.binm(X)] + 1e-3*np.asarray(X, float).mean(-1)


def msm_score(env):
    from . import chain16 as A
    path = out_root()/"chain16"/"msm_mean.pkl"
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    sc = MSMMean(env, A.rng(KEY, "msm-fit"))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp{os.getpid()}")
    with open(tmp, "wb") as f:
        pickle.dump(sc, f)
    tmp.replace(path)
    return sc


# --------------------------------------------------------------------------- work items

def items() -> list[dict]:
    out = []
    for s in AC_SEEDS:
        for sub in SUBARMS:
            for lo in range(0, QUERIES, BLOCK):
                out.append({"system": CHAIN, "seed": s, "sub": sub, "lo": lo})
    for v in ("base", "preload"):
        for s in GATED_SEEDS:
            for sub in SUBARMS:
                for lo in range(0, QUERIES, BLOCK):
                    out.append({"system": GATED + v, "seed": s, "sub": sub, "lo": lo})
    for lo in range(0, MSM_REPS, BLOCK):
        out.append({"system": CHAIN, "seed": None, "sub": "msm_ams", "lo": lo})
    return out


def model_name(it: dict) -> str:
    if it["sub"] == "msm_ams":
        return "msm_mean"
    if it["system"] == CHAIN:
        return f"{'polish' if it['sub'] == 'pmix' else 'lv2'}-{it['seed']}"
    return f"{'p1' if it['sub'] == 'pmix' else 'lv2init'}-{it['seed']}"


def block_path(it: dict) -> Path:
    return out_root()/it["system"]/f"{model_name(it)}__{it['sub']}.b{it['lo']:03d}.jsonl"


def run_item(it: dict, n_paths: int = N_PATHS, block: int = BLOCK) -> str:
    path = block_path(it)
    if path.exists():
        return f"skip {path.name}"
    path.parent.mkdir(parents=True, exist_ok=True)
    reps = range(it["lo"], it["lo"] + block)
    rows, lws = [], []
    name, sys_ = model_name(it), it["system"]
    if it["sub"] == "msm_ams":
        from . import chain16 as A
        env = A.make_env()
        clock = time.perf_counter()
        sc = msm_score(env)
        build_sec = time.perf_counter() - clock
        for rep in reps:
            r = A.ams(env, 200, sc, A.rng(KEY, "msm_mean", rep), kill=0.05)
            rows.append({"system": sys_, "model": name, "sub": "msm_ams", "rep": rep, "value": r.value,
                         "steps": r.steps, "seconds": r.seconds, "iterations": r.iterations,
                         "build_steps": sc.build_steps, "build_seconds_this_block": build_sec})
    elif sys_ == CHAIN:
        from . import chain16 as A
        env = A.make_env()
        comps, info = ac_components(it["seed"], it["sub"])
        for rep in reps:
            clock = time.perf_counter()
            lw, hit, comp = ac_sample(env, n_paths, qrng(sys_, name, it["sub"], rep), comps)
            st = query_stats(lw, hit, n_paths)
            rows.append({"system": sys_, "model": name, "sub": it["sub"], "seed": it["seed"], "rep": rep,
                         "steps": int(n_paths*env.steps), "seconds": time.perf_counter() - clock,
                         "hits_by_comp": np.bincount(comp[hit], minlength=len(comps)).tolist(),
                         "init_rescaled": info.get("init_rescaled"), **st})
            lws.append(lw[hit])
    else:
        v = sys_[len(GATED):]
        cur, init, mix, info = gated_components(v, it["seed"], it["sub"])
        for rep in reps:
            clock = time.perf_counter()
            lw, hit, comp, N = gated_sample(v, n_paths, qrng(sys_, name, it["sub"], rep), cur, init, mix)
            st = query_stats(lw, hit, n_paths)
            rows.append({"system": sys_, "model": name, "sub": it["sub"], "seed": it["seed"], "rep": rep,
                         "steps": int(n_paths*N), "seconds": time.perf_counter() - clock,
                         "hits_by_comp": np.bincount(comp[hit], minlength=3).tolist(), **st})
            lws.append(lw[hit])
    if lws:
        np.savez_compressed(path.with_suffix(".npz"), reps=np.array(list(reps)),
                            lens=np.array([len(x) for x in lws]), log_w_hits=np.concatenate(lws))
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text("".join(json.dumps(r, default=float) + "\n" for r in rows))
    tmp.replace(path)
    return f"done {path.name}"


# measured seconds per 10-query block (400-path timing scaled to 1,700 paths), used for load balancing only
EST_SEC = {("chain", "pmix"): 250, ("chain", "lv2"): 135, ("chain", "lv2mix"): 135, ("chain", "msm_ams"): 900,
           ("gated", "pmix"): 1050, ("gated", "lv2"): 540, ("gated", "lv2mix"): 540}


def assignment(n_tasks: int = TASKS) -> list[list[dict]]:
    """Deterministic longest-processing-time assignment of the items to the array tasks."""
    its = items()
    cost = [EST_SEC[("chain" if i["system"] == CHAIN else "gated", i["sub"])] for i in its]
    order = sorted(range(len(its)), key=lambda j: (-cost[j], j))
    load, out = [0.0]*n_tasks, [[] for _ in range(n_tasks)]
    for j in order:
        t = min(range(n_tasks), key=lambda k: (load[k], k))
        load[t] += cost[j]
        out[t].append(its[j])
    return out


def run(task: int) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    for it in assignment()[task]:
        clock = time.perf_counter()
        msg = run_item(it)
        print(msg, f"{time.perf_counter() - clock:.0f}s", flush=True)


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv[0] == "run":
        run(int(argv[1]))
    elif argv[0] == "items":
        its = items()
        print(len(its), "items;", TASKS, "tasks")
        for t, a in enumerate(assignment()):
            est = sum(EST_SEC[("chain" if i["system"] == CHAIN else "gated", i["sub"])] for i in a)
            print(t, len(a), f"est {est/3600:.2f} h", [f"{model_name(i)}__{i['sub']}.b{i['lo']:03d}@{i['system']}"
                                                     for i in a][:2], "...")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
