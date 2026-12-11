"""Multi-query workload on the 16-site chain: train once, answer many queries.

Defines the 15-query workload of the cost comparison (Section 4.6 of the report) and runs the trained guide's
samplers on it. It loads the trained chain models (seeds 10-15), builds each query's simulator and writes raw
per-query rows. References come from ``chain_cost_references`` and the rows are scored by
``chain_cost_workload_report``.

A query is (simulator spec overrides, start state X0, start step s0, threshold a). Family T changes only the
threshold, family S the pulse schedule, and family I the initial state and start time. The samplers use only
the simulator's public API and schedule. Methods per query and model: pmix (importance sampling with the
polishing mixture), dp (the same with a defensive 2% uncontrolled component) and ams (AMS with the polished guide).

Usage (from the repository root):
  python -m studies.rare_events.chain_cost_workload run <group> <task> <ntasks>   # group: base | panel | panel2
  python -m studies.rare_events.chain_cost_workload items <group>
  python -m studies.rare_events.chain_cost_workload calib <out_dir>              # timing calibration
Rows: $RARE_EVENTS_OUT/chain_cost_workload/<KEY>/arms/<query>/<arm>-<seed>.b<lo>.jsonl (+ .npz raw IS paths).
"""
from __future__ import annotations

import copy
import json
import math
import os
import pickle
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from stochsim.streams import derive_seed

from . import chain16 as A
from studies.rare_events.common import SEED_KEYS

ROOT_WORKLOAD = 20261209
KEY = os.environ.get("CHAIN_COST_WORKLOAD_KEY", SEED_KEYS["chain_workload_eval"])
N_PATHS = int(os.environ.get("CHAIN_COST_WORKLOAD_PATHS", "1700"))
REPS = int(os.environ.get("CHAIN_COST_WORKLOAD_REPS", "50"))
BLOCK = 10
SEEDS = (10, 11, 12, 13, 14, 15)
AMS_N, AMS_KILL = 200, 0.05
THRESHOLDS = (0.1, 0.25, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85)
MIX_PMIX = ((0.7, "polish"), (0.3, "init"))
MIX_DP = ((0.7*0.98, "polish"), (0.3*0.98, "init"), (0.02, None))
ARMS = ("pmix", "dp", "ams")

# --------------------------------------------------------------------------- the query panel

_B = A.CHOSEN
_P0, _P1 = _B.pulses
F_UP, F_DOWN = 0.7/0.6, 0.5/0.6          # amplitude scalings: 0.7x and 0.5x of the persistence-critical amplitude


def _pulses(*ps):
    return tuple(A.Pulse(*p) for p in ps)


#: schedule candidates, in priority order
SCHED = {
    "S_late":    {"pulses": _pulses((4, _P0.amp, 1.4, 1.8), (11, _P1.amp, 1.8, 2.2))},
    "S_T450":    {"steps": 450},
    "S_ampup":   {"pulses": _pulses((4, _P0.amp*F_UP, 1.0, 1.4), (11, _P1.amp*F_UP, 1.4, 1.8))},
    "S_sites":   {"pulses": _pulses((2, _P0.amp, 1.0, 1.4), (13, _P1.amp, 1.4, 1.8))},
    "S_T550":    {"steps": 550},
    "S_ampdown": {"pulses": _pulses((4, _P0.amp*F_DOWN, 1.0, 1.4), (11, _P1.amp*F_DOWN, 1.4, 1.8))},
    "S_center":  {"pulses": _pulses((8, _P0.amp, 1.0, 1.8))},
    "S_swap":    {"pulses": _pulses((11, _P1.amp, 1.0, 1.4), (4, _P0.amp, 1.4, 1.8))},
    "S_long":    {"pulses": _pulses((4, _P0.amp, 1.0, 1.6), (11, _P1.amp, 1.6, 2.2))},
    "S_ampuplate": {"pulses": _pulses((4, _P0.amp*F_UP, 1.4, 1.8), (11, _P1.amp*F_UP, 1.8, 2.2))},
}

#: initial-state candidates, in priority order: (kind, start step), X0 built by ``start_state``
INITS = {
    "I_well18":  ("well", 180),        # t = 1.8 (gate closed), every site at the biased-well minimum: no preload
    "I_end0":    ("end", 0),           # t = 0, sites 0-1 at +1 (an end domain), others -1
    "I_bump10":  ("bump", 100),        # t = 1.0 (gate opens), biased-well state with sites 7-8 at 0
    "I_det18":   ("det", 180),         # t = 1.8, the noise-free base trajectory's state (pulse-preloaded)
    "I_det24":   ("det", 240),         # t = 2.4, the noise-free base trajectory's state
    "I_ramp0":   ("ramp", 0),          # t = 0, linear ramp -1.3 (site 0) .. -0.7 (site 15)
}
N_SCHED, N_INIT = 5, 3

# second-round candidates, selected by the same rarity windows to fill the open slots (S: 1, I: 2)
F_065 = 0.65/0.6
SCHED2 = {
    "S_amp065":  {"pulses": _pulses((4, _P0.amp*F_065, 1.0, 1.4), (11, _P1.amp*F_065, 1.4, 1.8))},
    "S_T475":    {"steps": 475},
    "S_T525":    {"steps": 525},
    "S_late02":  {"pulses": _pulses((4, _P0.amp, 1.2, 1.6), (11, _P1.amp, 1.6, 2.0))},
}
INITS2 = {
    "I_well10":  ("well", 100),        # t = 1.0, every site at the biased-well minimum
    "I_end1":    ("end1", 0),          # t = 0, site 0 at +1, others -1
    "I_bumpm10": ("bumpm", 100),       # t = 1.0, biased-well state with sites 7-8 at -0.4
    "I_det14":   ("det", 140),         # t = 1.4, the noise-free base trajectory's state
    "I_cold0":   ("cold", 0),          # t = 0, every site at -1.3
}


def query_spec(q: str) -> A.Spec:
    """The simulator spec of query q (family T: the base spec with threshold a)."""
    if q.startswith("T"):
        return replace(_B, threshold=float(q[1:])/100)
    if q in SCHED:
        return replace(_B, **SCHED[q])
    if q in SCHED2:
        return replace(_B, **SCHED2[q])
    if q in INITS or q in INITS2 or q == "base":
        return _B
    raise KeyError(q)


def _well_min(h: float) -> float:
    r = np.roots([-1.0, 0.0, 1.0, h])            # -x^3 + x + h = 0
    r = np.real(r[np.abs(np.imag(r)) < 1e-12])
    return float(r.min())


def start_state(q: str) -> tuple[np.ndarray, int]:
    """(X0 (d,), s0) of query q. The biased-well level and the noise-free trajectory come from the spec."""
    d = _B.d
    if q not in INITS and q not in INITS2:
        return np.full(d, _B.x_start), 0
    kind, s0 = INITS[q] if q in INITS else INITS2[q]
    if kind == "well":
        return np.full(d, _well_min(_B.h)), s0
    if kind == "end":
        X = np.full(d, -1.0)
        X[:2] = 1.0
        return X, s0
    if kind == "bump":
        X = np.full(d, _well_min(_B.h))
        X[7:9] = 0.0
        return X, s0
    if kind == "det":
        env = A.Env(_B)
        X = env.reset(1)
        for s in range(s0):
            X = env.advance(X, s, None, np.zeros_like(X))
        return X[0].copy(), s0
    if kind == "ramp":
        return np.linspace(-1.3, -0.7, d), s0
    if kind == "end1":
        X = np.full(d, -1.0)
        X[0] = 1.0
        return X, s0
    if kind == "bumpm":
        X = np.full(d, _well_min(_B.h))
        X[7:9] = -0.4
        return X, s0
    if kind == "cold":
        return np.full(d, -1.3), s0
    raise KeyError(kind)


def query_env(q: str) -> A.Env:
    return A.Env(query_spec(q), name=f"chain16:{q}")


def setting_of(q: str) -> str:
    """The sampling setting: every T query shares the base path bank."""
    return "base" if q.startswith("T") else q


# --------------------------------------------------------------------------- trained models, deployed on a query

def models_dir() -> Path:
    return Path(os.environ.get("RARE_EVENTS_OUT", "output"))/"chain16"/"learn"/"models"


def load_models(seed: int) -> dict:
    """{'polish': polish-<s> with its time offset (the AMS guide), 'init': lv2-<s> without offset (the pmix
    initial component)}."""
    from . import chain16_polishing as PO
    with open(models_dir()/f"polish-{seed}.pkl", "rb") as f:
        pol = pickle.load(f)
    ini, info = PO.init_score(seed)
    return {"polish": pol, "init": ini, "init_info": info}


def deploy(score, env):
    """A copy of a trained model whose time features read the query's public schedule (gate open/close, horizon,
    dt, d). Weights, standardization and offset are unchanged."""
    sc = copy.copy(score)
    sc.proto = {"d": env.d, "dt": env.dt, "horizon": env.horizon, "gate": list(env.gate)}
    return sc


def components(models: dict, env, arm: str) -> list:
    mix = MIX_PMIX if arm == "pmix" else MIX_DP
    dep = {k: deploy(models[k], env) for k in ("polish", "init")}
    return [(w, None if name is None else dep[name]) for w, name in mix]


# --------------------------------------------------------------------------- IS sampler from (X0, s0)

def is_sample(env, n: int, rng: np.random.Generator, comps: list, X0=None, s0: int = 0) -> dict:
    """n paths of M = sum_k w_k Q_k (None: uncontrolled) from X0 at step s0 to the horizon.
    log_w = log dP/dM along each path (full mixture density). Also returns the final spatial mean and, per path,
    the nucleation site and up-crossing index (-1 if no site is positive at the horizon)."""
    from . import chain16_control_learning as L
    from . import chain16_polishing as PO
    w = np.array([c[0] for c in comps], float)
    K = len(comps)
    comp = rng.choice(K, size=n, p=w/w.sum())
    N, dt, d = env.steps, env.dt, env.d
    eps = L.env_eps(env)
    sig, sq = math.sqrt(2*eps), math.sqrt(dt)
    ctrl = [k for k in range(K) if comps[k][1] is not None]
    X = env.reset(n) if X0 is None else np.tile(np.asarray(X0, float), (n, 1))
    last = np.where(X <= 0, s0, -1).astype(np.int64)
    lq = np.zeros((K, n))
    for s in range(s0, N):
        e = rng.standard_normal((n, d))
        Ak, own = {}, np.zeros((n, d))
        for k in ctrl:
            same = [j for j in Ak if comps[j][1] is comps[k][1]]
            Ak[k] = Ak[same[0]] if same else PO.control(comps[k][1], X, s, eps)/sig
            mk = comp == k
            own[mk] = Ak[k][mk]
        xp = e + own*sq
        for k in ctrl:
            lq[k] += (Ak[k]*xp).sum(1)*sq - 0.5*(Ak[k]*Ak[k]).sum(1)*dt
        X = env.advance(X, s, own*sig, e)
        last[X <= 0] = s + 1
    with np.errstate(divide="ignore"):
        lm = logsumexp(np.log(w/w.sum())[:, None] + lq, axis=0)
    pos = X > 0
    big = np.iinfo(np.int64).max - 1
    lt = np.where(pos, last, big)
    site = np.argmin(lt, axis=1)
    up = lt[np.arange(n), site] + 1
    none = ~pos.any(axis=1)
    site[none], up[none] = -1, -1
    return {"log_w": -lm, "mean": env.observable(X), "hit": env.failed(X), "comp": comp, "seed_site": site,
            "seed_step": up, "steps": int(n*(N - s0))}


def tail_stats(lw: np.ndarray, n: int) -> dict:
    """Unbiased p_hat = (1/n) sum w 1, its standard error, the ESS fraction, the largest failing-weight share and
    the Hill tail index of the top log weights. ``lw`` holds failing paths only."""
    from .importance_sampling import hill_from_logs
    h = len(lw)
    if not h:
        return {"hits": 0, "value": 0.0, "se": 0.0, "ess_frac": 0.0, "max_w_share": 1.0, "hill_q": None}
    mx = float(lw.max())
    z = np.exp(lw - mx)
    s1, s2 = float(z.sum()), float((z*z).sum())
    value = math.exp(mx)*s1/n
    var = max(s2/n - (s1/n)**2, 0.0)*n/max(n - 1, 1)          # sample variance of w 1 in units of e^{2 mx}
    return {"hits": h, "value": value, "se": math.exp(mx)*math.sqrt(var/n), "ess_frac": s1*s1/s2/n,
            "max_w_share": float(z.max()/s1), "hill_q": hill_from_logs(lw, max(5, math.ceil(0.05*h)))}


# --------------------------------------------------------------------------- AMS from (X0, s0)

def ams_start(env, n: int, score, r: np.random.Generator, X0=None, s0: int = 0, *, kill: float = AMS_KILL,
              max_iterations: int = 200_000) -> A.Run:
    """chain16.ams from state X0 at step s0 (identical to chain16.ams for X0 = x0, s0 = 0). Guide values
    before s0 are -inf, so branching restarts at or after s0. Cost in chain steps."""
    clock = time.perf_counter()
    k = max(1, int(math.ceil(kill*n)))
    N = env.steps
    X = env.reset(n) if X0 is None else np.tile(np.asarray(X0, float), (n, 1))
    traj = env.simulate(X, np.full(n, s0, dtype=np.int64), r.standard_normal((n, N, env.d)))
    S = A.path_scores(env, score, traj)
    if s0:
        S[:, :s0] = -np.inf
    best = S.max(axis=1)
    cost, log_weight, it = n*(N - s0), 0.0, 0
    while True:
        z = np.partition(best, k - 1)[k - 1]
        if z == np.inf:
            break
        if it >= max_iterations:
            raise RuntimeError("AMS did not finish")
        killed = np.flatnonzero(best <= z)
        if len(killed) == n:
            return A.Run(0.0, cost, time.perf_counter() - clock, it, None)
        survivors = np.flatnonzero(best > z)
        log_weight += math.log1p(-len(killed)/n)
        parents = survivors[r.integers(len(survivors), size=len(killed))]
        branch = np.argmax(S[parents] > z, axis=1).astype(np.int64)
        traj[killed], S[killed] = traj[parents], S[parents]
        resume = branch < N
        if resume.any():
            ids, js = killed[resume], branch[resume]
            new = env.simulate(traj[ids, js], js, A._noise(r, env, js))
            for row, (i, j) in enumerate(zip(ids, js)):
                traj[i, j + 1:] = new[row, j + 1:]
                S[i, j + 1:] = A.path_scores(env, score, new[row:row + 1, j + 1:], j + 1)[0]
            cost += int(np.sum(N - js))
        best[killed] = S[killed].max(axis=1)
        it += 1
    hit = best == np.inf
    return A.Run(math.exp(log_weight)*float(np.mean(hit)), cost, time.perf_counter() - clock, it, None)


# --------------------------------------------------------------------------- work items

def out_root() -> Path:
    base = os.environ.get("CHAIN_COST_WORKLOAD_OUT") or str(Path(os.environ.get("RARE_EVENTS_OUT", "output"))/"chain_cost_workload")
    return Path(base)/KEY


def qrng(arm: str, query: str, seed: int, rep: int) -> np.random.Generator:
    return np.random.default_rng(derive_seed(ROOT_WORKLOAD, SEED_KEYS["chain_workload"], KEY, arm, query, seed, rep))


def panel_path() -> Path:
    return Path(os.environ.get("RARE_EVENTS_OUT", "output"))/"chain_cost_workload"/"panel.json"


def selected() -> list[str]:
    """The selected S and I queries, as a list of names."""
    return json.loads(panel_path().read_text())["selected"]


def selected2() -> list[str]:
    """The second-round selection (panel2.json)."""
    return json.loads(panel_path().with_name("panel2.json").read_text())["selected"]


def items(group: str) -> list[dict]:
    """base: the family-T IS banks (pmix, dp) and the per-threshold AMS runs. panel / panel2: the selected S/I
    queries of the first / second selection round."""
    out = []
    if group == "base":
        for s in SEEDS:
            for arm in ("pmix", "dp"):
                out += [{"q": "base", "arm": arm, "seed": s, "lo": lo} for lo in range(0, REPS, BLOCK)]
            for a in THRESHOLDS:
                q = f"T{int(round(a*100)):03d}"
                out += [{"q": q, "arm": "ams", "seed": s, "lo": lo} for lo in range(0, REPS, BLOCK)]
    elif group in ("panel", "panel2"):
        for q in (selected() if group == "panel" else selected2()):
            for s in SEEDS:
                for arm in ARMS:
                    out += [{"q": q, "arm": arm, "seed": s, "lo": lo} for lo in range(0, REPS, BLOCK)]
    else:
        raise ValueError(group)
    return out


def block_path(it: dict) -> Path:
    return out_root()/"arms"/it["q"]/f"{it['arm']}-{it['seed']}.b{it['lo']:03d}.jsonl"


def run_item(it: dict, n_paths: int = N_PATHS, block: int = BLOCK) -> str:
    path = block_path(it)
    if path.exists():
        return f"skip {path}"
    path.parent.mkdir(parents=True, exist_ok=True)
    q, arm, seed = it["q"], it["arm"], it["seed"]
    env = query_env(q if q != "base" else "T050")
    X0, s0 = start_state(q)
    models = load_models(seed)
    rows, raw = [], {}
    for rep in range(it["lo"], it["lo"] + block):
        clock = time.perf_counter()
        r = qrng(arm, q, seed, rep)
        if arm == "ams":
            run = ams_start(env, AMS_N, deploy(models["polish"], env), r, X0, s0)
            rows.append({"q": q, "arm": arm, "seed": seed, "rep": rep, "value": run.value, "steps": run.steps,
                         "iterations": run.iterations, "seconds": time.perf_counter() - clock})
            continue
        b = is_sample(env, n_paths, r, components(models, env, arm), X0, s0)
        sec = time.perf_counter() - clock
        thr = THRESHOLDS if q == "base" else (env.threshold,)
        per = {}
        for a in thr:
            m = b["mean"] > a
            per[f"{a:g}"] = tail_stats(b["log_w"][m], n_paths)
        keep = b["mean"] > min(thr)
        raw[rep] = {k: b[k][keep] for k in ("log_w", "mean", "comp", "seed_site", "seed_step")}
        rows.append({"q": q, "arm": arm, "seed": seed, "rep": rep, "paths": n_paths, "steps": b["steps"],
                     "seconds": sec, "by_threshold": per,
                     "hits_by_comp": np.bincount(b["comp"][b["hit"]], minlength=len(components(models, env, arm))
                                                 ).tolist()})
    if raw:
        reps = sorted(raw)
        np.savez_compressed(path.with_suffix(".npz"), reps=np.array(reps),
                            lens=np.array([len(raw[k]["log_w"]) for k in reps]),
                            **{f: np.concatenate([raw[k][f] for k in reps]) for f in
                               ("log_w", "mean", "comp", "seed_site", "seed_step")})
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text("".join(json.dumps(x, default=float) + "\n" for x in rows))
    tmp.replace(path)
    return f"done {path}"


EST_SEC = {"pmix": 200, "dp": 210, "ams": 230}       # per 10-row block, for load balancing only


def assignment(group: str, n_tasks: int) -> list[list[dict]]:
    its = items(group)
    cost = [EST_SEC[i["arm"]]*(1.5 if i["q"] in ("T080", "T085") else 1.0) for i in its]
    order = sorted(range(len(its)), key=lambda j: (-cost[j], j))
    load, out = [0.0]*n_tasks, [[] for _ in range(n_tasks)]
    for j in order:
        t = min(range(n_tasks), key=lambda k: (load[k], k))
        load[t] += cost[j]
        out[t].append(its[j])
    return out


def run(group: str, task: int, n_tasks: int) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    for it in assignment(group, n_tasks)[task]:
        clock = time.perf_counter()
        print(run_item(it), f"{time.perf_counter() - clock:.0f}s", flush=True)


# --------------------------------------------------------------------------- timing calibration

def calib(out: str, reps: int = 3) -> None:
    """Seconds per simulator step of each method on one node, in one process with its own stream key. Times pmix,
    dp and AMS on the base query with model 10, and the plain Monte Carlo kernel of ``chain16_mc``."""
    from . import chain16_mc as MC
    import socket
    global KEY
    KEY = SEED_KEYS["chain_workload_calib"]
    env = query_env("T050")
    models = load_models(10)
    res = {"host": socket.gethostname()}
    for arm in ("pmix", "dp"):
        t, st = 0.0, 0
        for rep in range(reps):
            c = time.perf_counter()
            b = is_sample(env, N_PATHS, qrng(arm, "calib", 10, rep), components(models, env, arm))
            t += time.perf_counter() - c
            st += b["steps"]
        res[arm] = {"seconds": t, "steps": st, "sec_per_step": t/st}
    t, st = 0.0, 0
    for rep in range(reps):
        run_ = ams_start(env, AMS_N, deploy(models["polish"], env), qrng("ams", "calib", 10, rep))
        t += run_.seconds
        st += run_.steps
    res["ams"] = {"seconds": t, "steps": st, "sec_per_step": t/st}
    c = time.perf_counter()
    o = MC.run(A.CHOSEN, 200_000, np.random.default_rng(derive_seed(ROOT_WORKLOAD, SEED_KEYS["chain_workload"], SEED_KEYS["chain_workload_calib"], "mc")))
    t = time.perf_counter() - c
    res["mc"] = {"seconds": t, "steps": 200_000*A.CHOSEN.steps, "sec_per_step": t/(200_000*A.CHOSEN.steps)}
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out)/f"calib_{socket.gethostname()}_{int(time.time())}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res), flush=True)


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv[0] == "run":
        run(argv[1], int(argv[2]), int(argv[3]))
    elif argv[0] == "items":
        its = items(argv[1])
        print(len(its), "items")
    elif argv[0] == "calib":
        calib(argv[1])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
