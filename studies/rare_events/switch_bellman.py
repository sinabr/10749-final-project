"""Label-free Bellman targets on the genetic switch: time-windowed TD with a backward-in-time curriculum.

Supports Section 4.5 (label-free training) and Appendix A of the report. The saved summary used by the report
is results/switch/label_free_bellman.json (output of ``report``).

q(t, x) = E[q(T_k, X_{T_k})] for t in window k = [T_{k-1}, T_k) (5 min windows), and q = P(read fails) in the last
window. One small MLP per window is fit from the last window backward, each against the later window's model at
the rollout end states. Restart states come from AMS guided by the hand-built guide (round 0), then by the learned guide
(rounds 1-3). One MLP is then distilled from the stitched window models, as in plain training. Arm ``td_phase``
adds phase weights to that fit. Training never uses the FSP solution, the exact committor or p. These are used only
in the ``eval``, ``diag`` and ``report`` steps.

  python -m studies.rare_events.switch_bellman {tasks,run,analyze} STAGE [INDEX]
  python -m studies.rare_events.switch_bellman report

Stages: ``train`` (6 tasks = arm x seed), ``eval`` (13 guides, one task of 50 AMS runs each), ``diag`` (1 task).
Outputs in $RARE_EVENTS_OUT/switch_bellman.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from studies.rare_events.common import SEED_KEYS

OUT = Path(os.environ.get("RARE_EVENTS_OUT", "output"))/"switch_bellman"
KEY = SEED_KEYS["switch_bellman"]
TRAIN_KEY = SEED_KEYS["switch_bellman_train"]
ARMS = ("td", "td_phase")
SEEDS = (0, 1, 2)
CFG = {"rounds": 3, "runs": 20, "cap": 60_000, "steps": 3000, "window": 5.0, "labels": 4800, "bins": 4, "m": 32,
       "extra": 96, "ess_min": 2.0, "floor": -40.0, "win_steps": 1500, "win_hidden": 32, "diag_sample": 5000}
REPS, BLOCK, N, KILL = 50, 50, 200, 0.05   # one task per guide
EVAL_ROUNDS = (3, 0)


# --------------------------------------------------------------------------- problem and windows

def r1_problem():
    """The switch exactly as ``headroom._r1`` builds it, without the FSP solves (training must not touch the exact solution)."""
    from stochsim.science.stochastic.toggle import ToggleProtocol
    from .estimators import Problem
    protocol = ToggleProtocol(pulse_at=10.0, pulse_end=70.0, read_at=80.0, threshold=10)
    return Problem(protocol.network, protocol.timeline(), protocol.initial_state(), condition="base")


def read_cursor(problem) -> int:
    return max(i for i, e in enumerate(problem.timeline.events) if type(e.operation).__name__ == "Read")


def window_grid(horizon: float, window: float) -> tuple[np.ndarray, np.ndarray]:
    """Window starts and ends. The last window ends at the horizon (the read)."""
    starts = np.arange(0.0, horizon, window)
    return starts, np.minimum(starts + window, horizon)


def window_of(t, starts: np.ndarray) -> np.ndarray:
    return np.clip(np.searchsorted(starts, np.asarray(t, dtype=float), side="right") - 1, 0, len(starts) - 1)


def concat(parts: list):
    from stochsim.science.stochastic import Ensemble
    return Ensemble(np.concatenate([p.x for p in parts]), np.concatenate([p.t for p in parts]),
                    np.concatenate([p.condition for p in parts]), np.concatenate([p.volume for p in parts]),
                    np.concatenate([p.cursor for p in parts]))


# --------------------------------------------------------------------------- labels

def select_rows(guide_vals: np.ndarray, win: np.ndarray, rng, *, labels: int, bins: int, n_windows: int) -> np.ndarray:
    """Indices to label: labels / n_windows per window, split equally over {guide = -inf} and ``bins`` quantile bins
    of the finite guide values in the window. This makes sure rare states with high guide values are labeled."""
    per_w = labels//n_windows
    out = []
    for k in range(n_windows):
        idx = np.flatnonzero(win == k)
        if len(idx) == 0:
            continue
        g = guide_vals[idx]
        fin = np.isfinite(g) & (g > -1e299)
        groups = [idx[~fin]] if (~fin).any() else []
        if fin.any():
            qs = np.quantile(g[fin], np.linspace(0, 1, bins + 1))
            b = np.clip(np.searchsorted(qs, g[fin], side="right") - 1, 0, bins - 1)
            groups += [idx[fin][b == j] for j in range(bins)]
        groups = [gr for gr in groups if len(gr)]
        per = max(1, per_w//len(groups))
        out += [rng.choice(gr, size=min(per, len(gr)), replace=False) for gr in groups]
    return np.sort(np.concatenate(out)) if out else np.empty(0, dtype=np.int64)


def simulate_to_window_end(problem, states, rows: np.ndarray, win: np.ndarray, ends: np.ndarray, rng, m: int):
    """m copies of each listed row, each run to the end of its window (for the last window, through the read).
    Returns (owner row ids, end-state ensemble, read-failure flags, reactions)."""
    from stochsim.science.stochastic import run as simulate
    owners, parts, hits, reactions = [], [], [], 0
    for k in np.unique(win[rows]):
        rk = rows[win[rows] == k]
        reps = states.take(np.repeat(rk, m))
        _, hit, rx = simulate(problem.network, reps, problem.timeline, rng, until=float(ends[k]))
        owners.append(np.repeat(rk, m))
        parts.append(reps)
        hits.append(hit)
        reactions += int(rx)
    if not parts:
        return np.empty(0, dtype=np.int64), None, np.empty(0, dtype=bool), 0
    return np.concatenate(owners), concat(parts), np.concatenate(hits), reactions


def log_sigmoid(z) -> np.ndarray:
    return -np.logaddexp(0.0, -np.asarray(z, dtype=float))


def row_logmean(lv: np.ndarray, owner: np.ndarray, n_rows: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per row: log of the mean of exp(lv) over its rollouts, the effective sample size (sum v)^2 / sum v^2, and the
    number of rollouts. Rows whose rollouts are all -inf get -inf and ESS 0."""
    mx = np.full(n_rows, -np.inf)
    np.maximum.at(mx, owner, lv)
    shift = np.where(np.isfinite(mx), mx, 0.0)
    e = np.exp(lv - shift[owner])
    s1 = np.bincount(owner, weights=e, minlength=n_rows)
    s2 = np.bincount(owner, weights=e*e, minlength=n_rows)
    cnt = np.bincount(owner, minlength=n_rows)
    with np.errstate(divide="ignore", invalid="ignore"):
        lm = shift + np.log(s1) - np.log(np.maximum(cnt, 1))
        ess = np.where(s2 > 0, s1*s1/s2, 0.0)
    lm[~np.isfinite(mx)] = -np.inf
    return lm, ess, cnt


def logit_from_log(lq: np.ndarray, floor: float) -> np.ndarray:
    """logit(q) from log q, clipped to [floor, -floor]. log q = -inf (no rollout failed) gives the floor."""
    lq = np.minimum(np.asarray(lq, dtype=float), 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        y = lq - np.log(-np.expm1(lq))
    y = np.where(np.isnan(y), -floor, y)
    return np.clip(y, floor, -floor)


class WindowValue:
    """The stitched value: window k's model for states with t in window k, and -1e300 after the read."""

    def __init__(self, models: list, starts: np.ndarray, rc: int):
        self.models, self.starts, self.rc = models, np.asarray(starts, dtype=float), rc

    def logit(self, ens, indices) -> np.ndarray:
        indices = np.asarray(indices, dtype=np.int64)
        out = np.empty(len(indices))
        w = window_of(ens.t[indices], self.starts)
        for k in np.unique(w):
            sel = np.flatnonzero(w == k)
            out[sel] = self.models[k](ens, indices[sel])
        return out

    def __call__(self, ens, indices) -> np.ndarray:
        indices = np.asarray(indices, dtype=np.int64)
        if len(indices) == 0:
            return np.empty(0)
        out = self.logit(ens, indices)
        out[ens.cursor[indices] > self.rc] = -1e300
        return out


class Pool:
    """Labeled rows (states, window, round) and their stored rollouts, pooled over rounds."""

    def __init__(self):
        self.states, self.win, self.round, self.extended = None, np.empty(0, int), np.empty(0, int), np.empty(0, bool)
        self.owner, self.ends, self.hit = np.empty(0, int), None, np.empty(0, bool)

    def __len__(self):
        return len(self.win)

    def add_rows(self, states, win, rnd) -> np.ndarray:
        start = len(self)
        self.states = states if self.states is None else concat([self.states, states])
        self.win = np.concatenate([self.win, win])
        self.round = np.concatenate([self.round, np.full(len(win), rnd)])
        self.extended = np.concatenate([self.extended, np.zeros(len(win), bool)])
        return np.arange(start, len(self))

    def add_rollouts(self, owner, ends, hit) -> None:
        if ends is None:
            return
        self.owner = np.concatenate([self.owner, owner])
        self.ends = ends if self.ends is None else concat([self.ends, ends])
        self.hit = np.concatenate([self.hit, hit])


def backward_fit(problem, pool: Pool, starts, ends, rng, cfg: dict, *, seed: int, rnd: int, new_rows: np.ndarray,
                 log=print) -> tuple[WindowValue, np.ndarray, dict]:
    """Fit window models from the last window backward. Each window's targets come from terminal read outcomes (last
    window) or from the fixed next window's model at the stored end states. New rows whose end values have ESS <
    ``ess_min`` get ``extra`` more rollouts first. Returns the stitched value, per-row targets and stats."""
    from .learned_scores import ProtocolFeatures, TrainedScore, fit
    feats = ProtocolFeatures(problem)
    K, rc = len(starts), read_cursor(problem)
    models = [None]*K
    targets = np.full(len(pool), np.nan)
    stats = {"extended": 0, "extension_reactions": 0, "fit_seconds": 0.0, "windows": []}
    new = np.zeros(len(pool), bool)
    new[new_rows] = True

    def row_values(rows_k, k):
        sel = np.flatnonzero(np.isin(pool.owner, rows_k))
        if k == K - 1:
            lv = np.where(pool.hit[sel], 0.0, -np.inf)
        else:
            lv = log_sigmoid(models[k + 1](pool.ends, sel))
        local = np.searchsorted(rows_k, pool.owner[sel])
        return row_logmean(lv, local, len(rows_k))

    for k in reversed(range(K)):
        rows_k = np.flatnonzero(pool.win == k)
        if len(rows_k) == 0:
            models[k] = models[k + 1] if k + 1 < K else _Constant(cfg["floor"])
            stats["windows"].append({"window": k, "rows": 0})
            continue
        lm, ess, cnt = row_values(rows_k, k)
        ext = rows_k[new[rows_k] & ~pool.extended[rows_k] & (ess < cfg["ess_min"])]
        if len(ext) and cfg["extra"] > 0:
            owner, ends_e, hit, rx = simulate_to_window_end(problem, pool.states, ext, pool.win, ends, rng, cfg["extra"])
            pool.add_rollouts(owner, ends_e, hit)
            pool.extended[ext] = True
            stats["extended"] += int(len(ext))
            stats["extension_reactions"] += int(rx)
            lm, ess, cnt = row_values(rows_k, k)
        y = logit_from_log(lm, cfg["floor"])
        targets[rows_k] = y
        F = feats(pool.states, rows_k)
        w, mean, scale, sec = fit(F, y.astype(np.float32), loss="logit_mse", steps=cfg["win_steps"],
                                  hidden=cfg["win_hidden"], seed=100_000*seed + 1000*rnd + k)
        models[k] = TrainedScore(feats, w, mean, scale)
        stats["fit_seconds"] += sec
        fitted = models[k](pool.states, rows_k)
        stats["windows"].append({"window": k, "rows": int(len(rows_k)), "floor_frac": float(np.mean(y <= cfg["floor"])),
                                 "ess_lt_min": float(np.mean(ess < cfg["ess_min"])),
                                 "median_target": float(np.median(y)), "p90_target": float(np.percentile(y, 90)),
                                 "fit_rmse": float(np.sqrt(np.mean((fitted - y)**2)))})
    stats["windows"].sort(key=lambda d: d["window"])
    return WindowValue(models, starts, rc), targets, stats


class _Constant:
    def __init__(self, value):
        self.value = float(value)

    def __call__(self, ens, indices):
        return np.full(len(np.asarray(indices)), self.value)


# --------------------------------------------------------------------------- training

def model_path(arm: str, seed: int, rnd: int, kind: str = "model") -> Path:
    return OUT/"models"/f"{kind}-{arm}-{seed}-r{rnd}.pkl"


def train(arm: str, seed: int, cfg: dict | None = None, log=print) -> list:
    """One arm, one seed: rounds 0..cfg['rounds']. Label-free: no exact solution is an input."""
    from .reweighting_ablation import r1_phase_weights
    from .learned_scores import ProtocolFeatures, TrainedScore, fit, harvest_states
    from .common import _r1_guide, _rng
    from .switch_learned import GuardedScore
    if arm not in ARMS:
        raise ValueError(arm)
    cfg = dict(CFG if cfg is None else cfg)
    problem = r1_problem()
    rc = read_cursor(problem)
    starts, ends = window_grid(problem.timeline.horizon, cfg["window"])
    K = len(starts)
    feats = ProtocolFeatures(problem)
    rng = _rng(TRAIN_KEY, seed)
    pool, harvests, records, guide = Pool(), [], [], _r1_guide(problem)
    total_rx = 0
    for r in range(cfg["rounds"] + 1):
        t0 = time.perf_counter()
        states, harvest_rx = harvest_states(problem, guide, rng, runs=cfg["runs"], cap=cfg["cap"])
        harvests.append(states)
        live = np.flatnonzero(states.cursor <= rc)
        gv = np.asarray(guide(states, live), dtype=float)
        win_live = window_of(states.t[live], starts)
        pick = live[select_rows(gv, win_live, rng, labels=cfg["labels"], bins=cfg["bins"], n_windows=K)]
        new_rows = pool.add_rows(states.take(pick), window_of(states.t[pick], starts), r)
        owner, ends_e, hit, roll_rx = simulate_to_window_end(problem, pool.states, new_rows, pool.win, ends, rng, cfg["m"])
        pool.add_rollouts(owner, ends_e, hit)
        value, targets, bstats = backward_fit(problem, pool, starts, ends, rng, cfg, seed=seed, rnd=r,
                                              new_rows=new_rows, log=log)
        # Distillation: one MLP on all pooled harvested states, labeled by the stitched value (as plain training).
        S = concat(harvests)
        idx = np.arange(len(S))
        Y = np.clip(value.logit(S, idx), cfg["floor"], -cfg["floor"])
        Y[S.cursor > rc] = cfg["floor"]
        wt = r1_phase_weights(S, rc) if arm == "td_phase" else None
        F = feats(S, idx)
        w, mean, scale, dsec = fit(F, Y.astype(np.float32), loss="logit_mse", steps=cfg["steps"], seed=seed, weight=wt)
        model = TrainedScore(feats, w, mean, scale, cost={"states": int(len(S)), "round": r})
        rx = int(harvest_rx) + int(roll_rx) + bstats["extension_reactions"]
        total_rx += rx
        rec = {"arm": arm, "seed": seed, "round": r, "harvested": int(len(states)),
               "new_cursor_counts": np.bincount(states.cursor, minlength=rc + 2).tolist(),
               "labeled_new": int(len(new_rows)), "labeled_pool": int(len(pool)),
               "harvest_reactions": int(harvest_rx), "rollout_reactions": int(roll_rx),
               "extension_reactions": bstats["extension_reactions"], "extended_rows": bstats["extended"],
               "round_reactions": rx, "cumulative_reactions": total_rx,
               "window_fit_seconds": bstats["fit_seconds"], "distill_seconds": dsec,
               "distill_states": int(len(S)), "distill_floor_frac": float(np.mean(Y <= cfg["floor"])),
               "distill_rmse": float(np.sqrt(np.mean((model.logit(F) - Y)**2))),
               "seconds": time.perf_counter() - t0, "windows": bstats["windows"]}
        if wt is not None:
            rec["phase_max_weight"] = float(wt.max())
        records.append(rec)
        log(json.dumps({k: v for k, v in rec.items() if k != "windows"}), flush=True)
        _save(model_path(arm, seed, r), model)
        _save(model_path(arm, seed, r, "window"), value)
        # Rows for the reporting-only diagnostic (no exact values here): labeled rows + a random harvest sample.
        samp = np.sort(rng.choice(len(states), size=min(cfg["diag_sample"], len(states)), replace=False))
        P = pool.states
        (OUT/"rows").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(OUT/"rows"/f"{arm}-{seed}-r{r}.npz", x=P.x, t=P.t, condition=P.condition,
                            volume=P.volume, cursor=P.cursor, win=pool.win, round=pool.round, target=targets,
                            stitched=value.logit(P, np.arange(len(P))), distilled=model(P, np.arange(len(P))),
                            hx=states.x[samp], ht=states.t[samp], hcondition=states.condition[samp],
                            hvolume=states.volume[samp], hcursor=states.cursor[samp])
        guide = GuardedScore(model, rc, None)
    return records


def _save(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        pickle.dump(obj, f)
    os.replace(tmp, path)


# --------------------------------------------------------------------------- evaluation and diagnostics

def score_names() -> list[str]:
    return ["oracle"] + [f"{a}:{s}:r{r}" for r in EVAL_ROUNDS for a in ARMS for s in SEEDS]


def load_score(problem, oracle, name: str):
    if name == "oracle":
        return oracle
    from .switch_learned import GuardedScore
    arm, seed, rnd = name.split(":")
    with open(model_path(arm, int(seed), int(rnd[1:])), "rb") as f:
        model = pickle.load(f)
    return GuardedScore(model, read_cursor(problem), None)


def tasks(stage: str) -> list[dict]:
    if stage == "train":
        return [{"arm": a, "seed": s} for a in ARMS for s in SEEDS]
    if stage == "eval":
        return [{"score": n, "reps": list(range(a, min(a + BLOCK, REPS)))} for n in score_names()
                for a in range(0, REPS, BLOCK)]
    if stage == "diag":
        return [{}]
    raise ValueError(stage)


def _exact_logit(oracle, ens, idx=None) -> np.ndarray:
    idx = np.arange(len(ens)) if idx is None else idx
    q = np.clip(np.asarray(oracle(ens, idx), dtype=float), 1e-300, 1 - 1e-16)
    return np.log(q) - np.log1p(-q)


def _wstats(v, y, keep) -> dict:
    from scipy.stats import spearmanr
    v, y = v[keep], y[keep]
    if len(v) < 5:
        return {"n": int(len(v))}
    e = v - y
    return {"n": int(len(v)), "spearman": float(spearmanr(v, y).statistic), "median_err": float(np.median(e)),
            "median_exact": float(np.median(y)), "p90_exact": float(np.percentile(y, 90)),
            "rmse": float(np.sqrt(np.mean(e**2))), "frac_over3": float(np.mean(e > 3))}


def diag(problem, oracle) -> dict:
    """For reporting only (uses the exact committor). Label and model error per time window, and the per-cell
    deficits of the cluster-reweighting diagnostic."""
    from stochsim.science.stochastic import Ensemble
    from .cluster_reweighting import OPS
    from .common import OUT as OUT_ROOT
    starts, _ = window_grid(problem.timeline.horizon, CFG["window"])
    rc = read_cursor(problem)
    out = {"note": "reporting only: exact FSP committor used to score trained labels/models", "models": {}}
    dpath = OUT_ROOT/"switch_states"/"diag_states_oracle.npz"
    dstates = None
    if dpath.exists():
        d = np.load(dpath)
        dstates = Ensemble(d["x"], d["t"], d["condition"], d["volume"], d["cursor"])
        dy = _exact_logit(oracle, dstates)
        cells = {f"cursor{k}/{OPS[o]}": (dstates.cursor == k) & (dstates.x[:, 0, 2 + o] == 1)
                 for k in range(3) for o in range(3)}
    for name in score_names()[1:]:
        arm, seed, rnd = name.split(":")
        p = OUT/"rows"/f"{arm}-{seed}-{rnd}.npz"
        if not p.exists():
            continue
        z = np.load(p)
        P = Ensemble(z["x"], z["t"], z["condition"], z["volume"], z["cursor"])
        y = _exact_logit(oracle, P)
        H = Ensemble(z["hx"], z["ht"], z["hcondition"], z["hvolume"], z["hcursor"])
        hl = np.flatnonzero(H.cursor <= rc)
        hy = _exact_logit(oracle, H, hl)
        model = load_score(problem, oracle, name).score
        with open(model_path(arm, int(seed), int(rnd[1:]), "window"), "rb") as f:
            value = pickle.load(f)
        hv_st, hv_di = value.logit(H, hl), model(H, hl)
        hw = window_of(H.t[hl], starts)
        rec = {"labeled": {}, "harvest_sample": {}}
        for k in range(len(starts)):
            m = z["win"] == k
            rec["labeled"][k] = {lab: {"all": _wstats(v, y, m), "exact_gt_-20": _wstats(v, y, m & (y > -20))}
                                 for lab, v in (("target", z["target"]), ("stitched", z["stitched"]),
                                                ("distilled", z["distilled"]))}
            mh = hw == k
            rec["harvest_sample"][k] = {lab: {"all": _wstats(v, hy, mh), "exact_gt_-20": _wstats(v, hy, mh & (hy > -20))}
                                        for lab, v in (("stitched", hv_st), ("distilled", hv_di))}
        if dstates is not None:
            v = np.asarray(model(dstates, np.arange(len(dstates))), dtype=float)
            rec["cells"] = {c: float(np.median(v[m] - dy[m])) if m.any() else None for c, m in cells.items()}
            rec["cells"]["p10:cursor2/O"] = float(np.percentile((v - dy)[cells["cursor2/O"]], 10))
        out["models"][name] = rec
    return out


def run(stage: str, index: int) -> None:
    task = tasks(stage)[index]
    folder = OUT/stage
    folder.mkdir(parents=True, exist_ok=True)
    if stage == "train":
        rows = train(task["arm"], task["seed"])
    else:
        from . import headroom
        from .estimators import ams
        from .common import _rng
        built = headroom.system("r1")
        problem, oracle, truth = built["problem"], built["oracle"], built["truth"]
        if stage == "diag":
            rows = [diag(problem, oracle)]
        else:
            score = load_score(problem, oracle, task["score"])
            rows = []
            for rep in task["reps"]:
                e = ams(problem, N, score, _rng(KEY, task["score"], rep), kill=KILL)
                rows.append({"score": task["score"], "rep": rep, "truth": truth, "value": e.value,
                             "reactions": e.reactions, "seconds": e.seconds})
    with open(folder/f"{index:05d}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")


def _rows(folder: Path) -> list[dict]:
    return [json.loads(l) for p in sorted(folder.glob("*.jsonl")) for l in p.read_text().splitlines()]


def summarize(values, floor: float = 1e-3) -> dict:
    v = np.asarray(values, float)
    lv = np.log(np.maximum(v, floor))
    return {"reps": int(len(v)), "within_2x": float(np.mean((v > .5) & (v < 2))), "zeros": float(np.mean(v == 0)),
            "median": float(np.median(v)), "mean": float(v.mean()), "sd_log_floored": float(lv.std(ddof=1)) if len(v) > 1 else None}


def analyze() -> dict:
    groups: dict = {}
    for r in _rows(OUT/"eval"):
        groups.setdefault(r["score"], []).append(r)
    out = {}
    for k, rs in groups.items():
        rs = sorted(rs, key=lambda r: r["rep"])
        out[k] = {**summarize(np.array([r["value"] for r in rs])/rs[0]["truth"]),
                  "values": [r["value"]/r["truth"] for r in rs], "ams_reactions": int(sum(r["reactions"] for r in rs))}
    return out


def report() -> dict:
    """AMS accuracy per model, the 'degraded' flag against the exact guide (sd of floored log >= 2x the exact guide's,
    or within-2x 0.15 lower) and the training cost."""
    ev = analyze()
    train_recs = _rows(OUT/"train")
    cost = {}
    for r in train_recs:
        cost.setdefault(f"{r['arm']}:{r['seed']}", {})[r["round"]] = r["cumulative_reactions"]
    o = ev.get("oracle")
    table = {}
    for arm in ARMS:
        for rnd in EVAL_ROUNDS:
            for s in SEEDS:
                k = f"{arm}:{s}:r{rnd}"
                if k not in ev:
                    continue
                e = {kk: vv for kk, vv in ev[k].items() if kk != "values"}
                e["complete"] = e["reps"] == REPS
                if o is not None:
                    e["degraded"] = bool(e["sd_log_floored"] >= 2*o["sd_log_floored"]
                                         or e["within_2x"] <= o["within_2x"] - 0.15)
                e["training_reactions"] = cost.get(f"{arm}:{s}", {}).get(rnd)
                table[k] = e
    return {"oracle": None if o is None else {k: v for k, v in o.items() if k != "values"}, "table": table}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("tasks", "run", "report", "analyze"))
    ap.add_argument("stage", nargs="?", default="eval")
    ap.add_argument("index", nargs="?", type=int)
    a = ap.parse_args(argv)
    if a.command == "tasks":
        print(len(tasks(a.stage)))
    elif a.command == "run":
        run(a.stage, a.index)
    elif a.command == "report":
        print(json.dumps(report(), indent=1))
    else:
        print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "values"} for k, v in analyze().items()}, indent=1))


if __name__ == "__main__":
    # Run through the importable module so pickled classes (WindowValue) load from any entry point.
    from studies.rare_events.switch_bellman import main as _main
    _main(sys.argv[1:])
