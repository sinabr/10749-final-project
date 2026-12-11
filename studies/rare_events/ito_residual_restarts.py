"""Restarted paths: the Ito residual loss and network of ``ito_residual``, trained on data that contain failure.

Supports Section 4.5 (label-free training, Fig. 5). The saved summaries are
results/gated_diffusion/label_free/ito_restarts_{base,preload}.json (``summary``).

Only segments that end at the horizon tie the residual loss to failure, and plain AMS harvests contain few or none.
This module keeps the AMS segments (cap ``AMS_CAP``) and adds rollouts from states on the AMS replica paths to the
horizon (gate, route and final-window starts), so the pool holds simulated hits and misses. ``SOURCE_RUNS`` extra
AMS runs guided by ``hand_score`` add restart sources. Arm ``anchor`` balances the hit and miss weights of
horizon-ending segments, and ``anchor_phase`` adds phase reweighting. No exact committor value is used in training.

Steps (``python -m studies.rare_events.ito_residual_restarts {tasks,run,analyze,summary} STEP [INDEX]``, per ``GATED_VARIANT``.
Rows go to $RARE_EVENTS_OUT/ito_residual_restarts/<variant>/<step> and models to .../models/<arm>-<seed>-r<round>.pkl.)
- ``train``: 6 tasks = 2 arms x 3 seeds, rounds 0-3 (round 0 guided by the hand-built guide x, then by the model).
- ``eval``: AMS n = 200, 5% removed per step, 50 runs per guide in blocks of 25: the exact guide and the 6 models.
- ``diag``: the overlap and Dpath of ``gated_diffusion_learned.hdiag`` for the 6 final-round models.
``summary`` prints the per-variant summary (degraded counts and per-model table).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

from . import ito_residual as ito
from .ito_residual import L_SEG, Segments
from studies.rare_events.common import SEED_KEYS

ARMS = ("anchor", "anchor_phase")
SEEDS = (0, 1, 2)
KEY = SEED_KEYS["ito_restarts"]
AMS_CAP = 3000                      # AMS segments per round, half of ito_residual's 6000
RESTART = dict(gate=500, route=750, term=500, gate_before=60, gate_after=30, reservoir=100)
SOURCE_RUNS = 2                     # extra AMS runs per round guided by ``hand_score``, used only as restart sources
CLIP = 20.0
REPS, N_EVAL, KILL_EVAL = ito.REPS, ito.N_EVAL, ito.KILL_EVAL
BLOCK = 25                          # runs per eval task (streams are keyed per run)
ROUNDS = 3


def _sd():
    return ito._sd()


def out_dir() -> Path:
    return Path(os.environ.get("RARE_EVENTS_OUT", "output"))/"ito_residual_restarts"/_sd().VARIANT


def gate_steps(model) -> tuple[int, int]:
    g1, g2 = (int(round(v/model.dt)) for v in model.gate)
    return g1 - RESTART["gate_before"], g2 + RESTART["gate_after"]


def start_ranges(model) -> dict:
    """Restart-step ranges [lo, hi) per kind: the gate, the route from the gate to the last window, the last window."""
    lo, hi = gate_steps(model)
    N = model.steps
    return {"gate": (lo, hi), "route": (hi, N - L_SEG), "term": (N - L_SEG, N)}


def hand_score(x, y, t):
    """The hand-built guide x, read only after the loading phase ends (x itself without a loading phase).

    Before that it is a constant below any reachable x, so the loading phase cannot set AMS levels."""
    M = _sd().MODEL
    x = np.asarray(x, dtype=float)
    if M.load is None:
        return x
    return np.where(np.asarray(t, dtype=float) + 1e-9 >= M.load[1], x, M.a - 10.0)


# Harvest with restart sources.

class AnchorRecorder(ito.Recorder):
    """The ``visit`` recorder of ``ito_residual`` (none with ``visits=False``) that also keeps restart sources.

    Keeps every final-ensemble replica path and a uniform reservoir of all replica paths. Paths are copied
    because AMS overwrites killed rows."""

    def __init__(self, model, keep_rng: np.random.Generator, res_rng: np.random.Generator, visits: bool = True):
        super().__init__(model, "visit" if visits else "none", keep_rng)
        self.res_rng = res_rng
        self.final, self.reservoir, self.seen = [], [], 0

    def replica(self, path: np.ndarray, weight: float) -> None:
        cap = RESTART["reservoir"]
        self.seen += 1
        if len(self.reservoir) < cap:
            self.reservoir.append(path.astype(np.float32))
        else:
            j = int(self.res_rng.integers(self.seen))
            if j < cap:
                self.reservoir[j] = path.astype(np.float32)

    def terminal(self, path: np.ndarray, weight: float) -> None:
        self.final.append(path.astype(np.float32))


def restart_segments(model, sources: dict, rng: np.random.Generator) -> tuple[Segments, dict]:
    """Rollouts with new noise from states on the recorded replica paths to the horizon.

    Keeps the first segment of each rollout and its last L steps, which end at the simulated outcome."""
    from . import four_well
    N, L = model.steps, L_SEG
    final, allp = sources["final"], sources["all"]
    parts, info = [], {}
    for kind, (lo, hi) in start_ranges(model).items():
        count = RESTART[kind]
        n_fin = count//2 if final else 0
        X0, s0_, src = [], [], []
        for name, n_take in (("final", n_fin), ("all", count - n_fin)):
            pool = final if name == "final" else allp
            if n_take == 0 or not pool:
                continue
            for w in rng.integers(len(pool), size=n_take):
                j = int(rng.integers(lo, hi))
                X0.append(pool[w][j].astype(float)); s0_.append(j); src.append(name == "final")
        if not X0:
            info[kind] = {"rollouts": 0, "steps": 0}
            continue
        X0, s0_, src = np.array(X0), np.array(s0_, dtype=np.int64), np.array(src)
        steps, first = 0, len(parts)
        for a in range(0, len(X0), 200):
            b = slice(a, a + 200)
            noise = np.zeros((len(X0[b]), N, 2))
            for row, j in enumerate(s0_[b]):
                noise[row, j:] = rng.standard_normal((N - j, 2))
            paths = four_well.simulate(model, X0[b], s0_[b], noise)
            steps += int(np.sum(N - s0_[b]))
            for path, s in zip(paths, s0_[b]):
                parts.append(ito.segments_from(model, path, sorted({int(s), max(int(s), N - L)}), 1.0))
        hits = np.array([p.hit[-1] for p in parts[first:]])
        info[kind] = {"rollouts": int(len(X0)), "steps": steps, "from_final": int(src.sum()),
                      "hits": int(np.nansum(hits)), "hits_from_final": int(np.nansum(hits[src])),
                      "hits_from_all": int(np.nansum(hits[~src]))}
    seg = Segments.concat(parts) if parts else Segments.empty()
    info["restart_steps"] = int(sum(info[k]["steps"] for k in start_ranges(model)))
    info["restart_segments"] = int(len(seg))
    return seg, info


def harvest(guide, rng, keep_rng, res_rng, restart_rng) -> tuple[Segments, Segments, dict]:
    """AMS segments guided by ``guide`` (cap AMS_CAP), then SOURCE_RUNS AMS runs guided by ``hand_score``,
    then restart segments from the replicas of all these runs."""
    sd = _sd()
    M = sd.MODEL
    parts, final, allp, est = [], [], [], []
    steps = {"ams": 0, "source": 0}
    runs = {"ams": 0, "source": 0}
    final_from = {"ams": 0, "source": 0}
    schedule = [("ams", guide, True)]*ito.HARV["runs"]
    for kind, g, visits in schedule + [("source", hand_score, False)]*SOURCE_RUNS:
        if kind == "ams" and runs["ams"] and sum(len(p) for p in parts) >= AMS_CAP:
            continue
        rec = AnchorRecorder(M, keep_rng, res_rng, visits=visits)
        v, c = ito.ams_recorded(M, ito.HARV["n"], g, rng, rec, kill=ito.HARV["kill"])
        steps[kind] += c
        runs[kind] += 1
        est.append((kind, v))
        parts.append(rec.segments())
        final += rec.final
        final_from[kind] += len(rec.final)
        allp += rec.reservoir
    seg = Segments.concat(parts)
    seg = seg.take(np.arange(min(len(seg), AMS_CAP)))
    rseg, rinfo = restart_segments(M, {"final": final, "all": allp}, restart_rng)
    info = {"ams_steps": steps["ams"], "ams_runs": runs["ams"],
            "ams_extinct_runs": int(sum(v == 0 for k, v in est if k == "ams")),
            "source_steps": steps["source"], "source_runs": runs["source"],
            "source_extinct_runs": int(sum(v == 0 for k, v in est if k == "source")),
            "final_paths_ams": final_from["ams"], "final_paths_source": final_from["source"],
            "reservoir_paths": len(allp), **rinfo,
            "harvest_steps": steps["ams"] + steps["source"] + rinfo["restart_steps"]}
    return seg, rseg, info


# Weights and training.

def balance_weights(seg: Segments) -> np.ndarray:
    """Weight 1 for segments that do not end at the horizon. Horizon-ending hits and misses each get half the
    total weight of those segments, with the factor per segment capped at CLIP."""
    w = np.ones(len(seg))
    at = ~np.isnan(seg.hit)
    nT, nh = int(at.sum()), int(np.nansum(seg.hit))
    nm = nT - nh
    if nh > 0 and nm > 0:
        hit = at & (np.nan_to_num(seg.hit) == 1)
        miss = at & (np.nan_to_num(seg.hit, nan=1.0) == 0)
        w[hit] = min(nT/(2*nh), CLIP)
        w[miss] = min(nT/(2*nm), CLIP)
    return w


def arm_weights(arm: str, seg: Segments) -> np.ndarray:
    from .reweighting_ablation import inverse_frequency
    sd = _sd()
    w = balance_weights(seg)
    if arm == "anchor_phase":
        w = w*inverse_frequency(sd.phase(seg.start*sd.MODEL.dt), CLIP).astype(float)
    elif arm != "anchor":
        raise ValueError(arm)
    return w/w.mean()


def train(arm: str, seed: int, log=print) -> list:
    from . import diffusion_core
    from .four_well_learned import exact_logit
    sd = _sd()
    M = sd.MODEL
    rngs = [sd._rng(KEY, k, seed) for k in ("harvest", "keep", "reservoir", "restart")]   # shared by the arms
    pool, records, score, total_steps = [], [], None, 0
    for r in range(ROUNDS + 1):
        guide = diffusion_core.x_score if score is None else score
        t0 = time.perf_counter()
        seg, rseg, info = harvest(guide, *rngs)
        total_steps += info["harvest_steps"]
        new = Segments.concat([seg, rseg])
        rec = {"arm": arm, "seed": seed, "round": r, "variant": sd.VARIANT, "new_ams_segments": int(len(seg)),
               "new_restart_segments": int(len(rseg)), **info, "cumulative_steps": int(total_steps),
               "harvest_seconds": time.perf_counter() - t0,
               "new_ending_in_target": int(np.nansum(new.hit)),
               "new_ams_ending_in_target": int(np.nansum(seg.hit)),
               "new_ending_at_horizon": int(np.sum(~np.isnan(new.hit))),
               "new_frac_window_start": float(np.mean(sd.phase(new.start*M.dt) == M.window_phase))}
        pool.append(new)
        P = Segments.concat(pool)
        w = arm_weights(arm, P)
        weights, mean, scale, fit_info = ito.fit_ito(P, w, seed=1000*seed + r)
        score = sd.MLPScore(weights, mean, scale)
        # Exact values for reporting only, never used in training.
        q = sd.reference()["committor"]
        S_start = np.column_stack([P.X[:, 0, 0], P.X[:, 0, 1], P.start*M.dt])
        err = score.logit_f(sd.features(*S_start.T)) - exact_logit(q, *S_start.T)
        bn = sd.bottleneck(S_start)
        ph = sd.phase(P.start*M.dt)
        at = ~np.isnan(P.hit)
        rec.update(pool=int(len(P)), pool_ending_in_target=int(np.nansum(P.hit)),
                   pool_ending_at_horizon=int(at.sum()),
                   weight_share_target_ending=float(w[at & (np.nan_to_num(P.hit) == 1)].sum()/w.sum()),
                   weight_share_horizon_ending=float(w[at].sum()/w.sum()), **fit_info,
                   rmse_logit_starts=float(np.sqrt(np.mean(err**2))),
                   median_err_bottleneck_starts=float(np.median(err[bn])) if bn.any() else None,
                   pool_bottleneck_starts=int(bn.sum()),
                   weight_share_window=float(w[ph == M.window_phase].sum()/w.sum()), max_weight=float(w.max()))
        records.append(rec)
        log(json.dumps(rec))
        path = out_dir()/"models"/f"{arm}-{seed}-r{r}.pkl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(score, fh)
    return records


# Evaluation and summary.

def score_names() -> list[str]:
    return ["oracle"] + [f"{a}-{s}" for a in ARMS for s in SEEDS]


def load_score(name: str):
    sd = _sd()
    if name == "oracle":
        return sd.reference()["committor"]
    parts = name.split("-")
    rnd = parts[2] if len(parts) > 2 else f"r{ROUNDS}"
    with open(out_dir()/"models"/f"{parts[0]}-{parts[1]}-{rnd}.pkl", "rb") as f:
        return pickle.load(f)


def tasks(stage: str) -> list[dict]:
    if stage == "diag":
        return [{}]
    if stage == "train":
        return [{"arm": a, "seed": s} for a in ARMS for s in SEEDS]
    if stage == "eval":
        return [{"score": n, "reps": list(range(a, a + BLOCK))} for n in score_names() for a in range(0, REPS, BLOCK)]
    raise ValueError(stage)


def run(stage: str, index: int) -> None:
    from .reweighting_ablation import _write
    from . import four_well
    sd = _sd()
    task = tasks(stage)[index]
    if stage == "train":
        rows = train(task["arm"], task["seed"])
    elif stage == "diag":
        names = score_names()[1:]
        have = [n for n in names if (out_dir()/"models"/f"{n}-r{ROUNDS}.pkl").exists()]
        saved = sd._score
        sd._score = load_score          # hdiag looks up models through this module global
        try:
            res = sd.hdiag(names=have)
        finally:
            sd._score = saved
        res["variant"], res["missing"] = sd.VARIANT, [n for n in names if n not in have]
        rows = [res]
    else:
        p = sd.reference()["p"]
        score = load_score(task["score"])
        rows = []
        for rep in task["reps"]:
            e = four_well.ams(sd.MODEL, N_EVAL, score, sd._rng(KEY, task["score"], rep), kill=KILL_EVAL)
            rows.append({"score": task["score"], "rep": rep, "p": p, "variant": sd.VARIANT, "value": e.value,
                         "steps": e.steps, "seconds": e.seconds})
    _write(out_dir()/stage, index, rows)


def analyze(stage: str = "eval") -> dict:
    from .reweighting_ablation import _rows, _summ
    groups: dict = {}
    for r in _rows(out_dir()/stage):
        groups.setdefault(r["score"], []).append(r)
    res = {}
    for k, rs in sorted(groups.items()):
        rs = sorted(rs, key=lambda r: r["rep"])
        v = np.array([r["value"] for r in rs])/rs[0]["p"]
        res[k] = {**_summ(v), "values": v.tolist(), "mean_steps": float(np.mean([r["steps"] for r in rs]))}
    return res


def summary() -> dict:
    """Per-model AMS table and degraded counts per arm for this variant (degraded as in ``ito_residual.summary``).

    Saved as results/gated_diffusion/label_free/ito_restarts_<variant>.json."""
    from .reweighting_ablation import _rows, _summ
    sd = _sd()
    ev = analyze("eval")
    dpath = out_dir()/"diag"/"00000.jsonl"
    dg = json.loads(dpath.read_text().splitlines()[0])["models"] if dpath.exists() else {}
    tr = {(r["arm"], r["seed"], r["round"]): r for r in _rows(out_dir()/"train")} if (out_dir()/"train").exists() else {}
    o = ev.get("oracle")
    if o is None:
        return {"variant": sd.VARIANT, "note": "no oracle evaluation yet"}
    sd_o = sd._sd_log(o["values"])
    table, deg = {}, {}
    for a in ARMS:
        for s in SEEDS:
            k = f"{a}-{s}"
            if k not in ev or ev[k]["reps"] < REPS:
                continue
            e, sdl = ev[k], sd._sd_log(ev[k]["values"])
            deg[k] = bool(sdl >= 2*sd_o or e["within_2x"] <= o["within_2x"] - 0.15)
            d = dg.get(k, {})
            t = tr.get((a, s, ROUNDS), {})
            steps = sum(tr[(a, s, r)]["harvest_steps"] for r in range(ROUNDS + 1) if (a, s, r) in tr)
            table[k] = {**{kk: vv for kk, vv in e.items() if kk != "values"}, "sd_log": sdl,
                        "sd_ratio": sdl/sd_o if sd_o > 0 else None, "degraded": deg[k],
                        "cost_vs_oracle": e["mean_steps"]/o["mean_steps"],
                        "overlap": d.get("overlap"), "Dpath": d.get("Dpath"),
                        "pool_ending_in_target_r3": t.get("pool_ending_in_target"),
                        "rmse_logit_starts_r3": t.get("rmse_logit_starts"), "best_val_r3": t.get("best_val"),
                        "training_harvest_steps": steps}
    n = {}
    for a in ARMS:
        ks = [f"{a}-{s}" for s in SEEDS]
        n[a] = None if any(k not in deg for k in ks) else int(sum(deg[k] for k in ks))

    pooled = {a: (_summ(np.concatenate([ev[f"{a}-{s}"]["values"] for s in SEEDS]))
                  if all(f"{a}-{s}" in ev for s in SEEDS) else None) for a in ARMS}
    return {"variant": sd.VARIANT,
            "oracle": {**{k: v for k, v in o.items() if k != "values"}, "sd_log": sd_o},
            "degraded_count": n, "anchor": {"degraded": n["anchor"]},
            "anchor_phase": {"degraded": n["anchor_phase"]}, "pooled_by_arm": pooled, "table": table}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("tasks", "run", "analyze", "summary"))
    ap.add_argument("stage", nargs="?", default="eval", metavar="STEP")
    ap.add_argument("index", nargs="?", type=int)
    a = ap.parse_args(argv)
    if a.command == "tasks":
        print(len(tasks(a.stage)))
    elif a.command == "run":
        run(a.stage, a.index)
    elif a.command == "summary":
        print(json.dumps(summary(), indent=1))
    else:
        res = analyze(a.stage)
        print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "values"} for k, v in res.items()}, indent=1))


if __name__ == "__main__":
    # Run through the importable module, so that pickled guides load from any entry point.
    from studies.rare_events.ito_residual_restarts import main as _main
    _main(sys.argv[1:])
