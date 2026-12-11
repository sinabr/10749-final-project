"""Learned guides on the two-route four-well diffusion (``four_well.FourWell``), and the shared label transform.

``exact_logit`` (the clipped logit of an exact committor table) is the training label of every exact-label guide
on the gated diffusion (``gated_diffusion_learned``, Sections 4.3 and 4.4) and the error measure of the label-free
modules (Section 4.5). The rest of the module asks whether guides trained on states their own sampler visited
miss the dominant route of the four-well system (b = 0.4, a = 1.0, h0 = 2).

Training runs four rounds. Round 0 harvests states from AMS guided by x, later rounds use the current model.
Labels are exact logits from the PDE committor. ``plain`` is plain training, ``kbal`` uses cluster reweighting
(phase x k-means cluster, k = 8). Evaluation: AMS n = 200, kill 5%, 50 runs per guide.

Steps (``python -m studies.rare_events.four_well_learned {tasks,run,analyze} STEP [INDEX]``): ``train`` (arm x seed),
``eval`` (guide x block of 10 runs), ``diag`` (one task: model error by region on states visited by AMS guided by
the exact committor).
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import diffusion_core, four_well
from stochsim.streams import derive_seed
from studies.rare_events.common import SEED_KEYS

OUT = Path(os.environ.get("RARE_EVENTS_OUT", "output"))/"four_well_learned"
MODEL = four_well.FourWell(eps=0.08, b=0.4, w=0.8, a=1.0, h0=2.0)  # most of p takes the detour route
ARMS, SEEDS, ROUNDS = ("plain", "kbal"), (0, 1, 2), 3
HARVEST = dict(runs=20, n=100, kill=0.1, keep=0.002, cap=60_000)
STEPS, REPS, BLOCK, N_EVAL, K_CLUSTERS = 3000, 50, 10, 200, 8
ROOT = 20261127


def _rng(*key) -> np.random.Generator:
    return np.random.default_rng(derive_seed(ROOT, SEED_KEYS["four_well_learned"], *key))


_REF: dict = {}


def reference() -> dict:
    if "r" not in _REF:
        path = OUT/"reference.pkl"
        if path.exists():
            with open(path, "rb") as f:
                _REF["r"] = pickle.load(f)
        else:
            r = four_well.references(MODEL)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(f".{os.getpid()}.tmp")
            with open(tmp, "wb") as f:
                pickle.dump(r, f)
            tmp.replace(path)
            _REF["r"] = r
    return _REF["r"]


def features(x, y, t) -> np.ndarray:
    x, y, t = (np.asarray(v, dtype=float).ravel() for v in (x, y, t))
    T = MODEL.horizon
    events = np.array([MODEL.pulse[0], MODEL.pulse[1], T])
    left = np.clip(events[None, :] - t[:, None], 0.0, None)/T
    return np.column_stack([x, y, t/T, left]).astype(np.float32)


def phase(t) -> np.ndarray:
    t = np.asarray(t, dtype=float)
    return np.where(t < MODEL.pulse[0], 0, np.where(t < MODEL.pulse[1], 1, 2))


def exact_logit(q, x, y, t) -> np.ndarray:
    lq = np.asarray(q.log(x, y, t), dtype=float).ravel()
    lq = np.minimum(lq, -1e-16)
    return np.clip(lq - np.log(-np.expm1(lq)), -40, 40).astype(np.float32)


@dataclass
class MLPScore:
    """Guide(x, y, t) = the MLP's logit. AMS sets the target itself to +inf."""
    weights: list
    mean: np.ndarray
    scale: np.ndarray

    def logit_f(self, f: np.ndarray) -> np.ndarray:
        a = (f - self.mean)/self.scale
        for w, b in self.weights[:-1]:
            a = np.tanh(a @ w.T + b)
        w, b = self.weights[-1]
        return (a @ w.T + b).ravel()

    def __call__(self, x, y, t):
        shape = np.shape(x)
        return self.logit_f(features(x, y, np.broadcast_to(t, shape))).reshape(shape)


class _Harvest:
    """Wraps a guide and keeps a random subset of the (x, y, t) it is evaluated on."""

    def __init__(self, score, rng, keep: float, cap: int):
        self.score, self.rng, self.keep, self.cap, self.rows = score, rng, keep, cap, []

    def __call__(self, x, y, t):
        if sum(len(r) for r in self.rows) < self.cap:
            xf, yf, tf = (np.broadcast_to(v, np.shape(x)).ravel() for v in (x, y, t))
            sel = self.rng.random(xf.size) < self.keep
            self.rows.append(np.column_stack([xf[sel], yf[sel], tf[sel]]))
        return self.score(x, y, t)


def harvest(guide, rng) -> tuple[np.ndarray, int]:
    h = _Harvest(guide, rng, HARVEST["keep"], HARVEST["cap"])
    steps = 0
    for _ in range(HARVEST["runs"]):
        steps += four_well.ams(MODEL, HARVEST["n"], h, rng, kill=HARVEST["kill"]).steps
        if sum(len(r) for r in h.rows) >= HARVEST["cap"]:
            break
    return np.concatenate(h.rows)[:HARVEST["cap"]], steps


def kbal_weights(S: np.ndarray, seed: int, clip: float = 20.0) -> np.ndarray:
    """Inverse-frequency weights over (phase, k-means cluster of standardized (x, y)) cells, mean 1, clipped."""
    from scipy.cluster.vq import kmeans2
    z = (S[:, :2] - S[:, :2].mean(axis=0))/(S[:, :2].std(axis=0) + 1e-9)
    ph = phase(S[:, 2])
    cell = np.zeros(len(S), dtype=np.int64)
    for p_ in np.unique(ph):
        m = ph == p_
        k = min(K_CLUSTERS, int(m.sum()))
        _, lab = kmeans2(z[m], k, seed=np.random.default_rng(seed + 1000*int(p_)), minit="++")
        cell[m] = int(p_)*K_CLUSTERS + lab
    counts = np.bincount(cell)
    w = 1.0/counts[cell]
    w = np.minimum(w/np.median(w), clip)
    return (w/w.mean()).astype(np.float32)


def train(arm: str, seed: int, log=print) -> list:
    from .learned_scores import fit
    q = reference()["committor"]
    rng = _rng("train", arm, seed)
    pool, records, model = [], [], None
    for r in range(ROUNDS + 1):
        guide = diffusion_core.x_score if model is None else model
        t0 = time.perf_counter()
        S, steps = harvest(guide, rng)
        y_new = exact_logit(q, S[:, 0], S[:, 1], S[:, 2])
        rec = {"arm": arm, "seed": seed, "round": r, "new_states": int(len(S)), "harvest_steps": int(steps),
               "harvest_seconds": time.perf_counter() - t0, "new_frac_logit_above_-7": float(np.mean(y_new > -7)),
               "new_frac_bottleneck": float(np.mean(bottleneck(S))) }
        if model is not None:
            rec["rmse_new_before_refit"] = float(np.sqrt(np.mean((model.logit_f(features(*S.T)) - y_new)**2)))
        pool.append(S)
        P = np.concatenate(pool)
        F, Y = features(*P.T), exact_logit(q, P[:, 0], P[:, 1], P[:, 2])
        wt = kbal_weights(P, seed) if arm == "kbal" else None
        weights, mean, scale, sec = fit(F, Y, loss="logit_mse", steps=STEPS, seed=seed, weight=wt)
        model = MLPScore(weights, mean, scale)
        rec.update(pool=int(len(P)), train_seconds=sec, rmse_pool=float(np.sqrt(np.mean((model.logit_f(F) - Y)**2))),
                   max_weight=float(wt.max()) if wt is not None else None)
        records.append(rec)
        log(json.dumps(rec))
        path = OUT/"models"/f"{arm}-{seed}-r{r}.pkl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(model, f)
    return records


def bottleneck(S: np.ndarray) -> np.ndarray:
    """The dominant route's post-pulse step: upper-left quadrant (x < 0, y > 0) after the pulse."""
    return (S[:, 0] < 0) & (S[:, 1] > 0) & (S[:, 2] >= MODEL.pulse[1])


def _score(name: str):
    if name == "oracle":
        return reference()["committor"]
    if name == "x":
        return diffusion_core.x_score
    arm, seed = name.split("-")
    with open(OUT/"models"/f"{arm}-{seed}-r{ROUNDS}.pkl", "rb") as f:
        return pickle.load(f)


def tasks(stage: str) -> list[dict]:
    if stage == "train":
        return [{"arm": a, "seed": s} for a in ARMS for s in SEEDS]
    if stage == "eval":
        names = ["oracle", "x"] + [f"{a}-{s}" for a in ARMS for s in SEEDS]
        return [{"score": n, "reps": list(range(b, b + BLOCK))} for n in names for b in range(0, REPS, BLOCK)]
    if stage == "diag":
        return [{}]
    raise ValueError(stage)


def run(stage: str, index: int) -> None:
    task = tasks(stage)[index]
    rows = []
    if stage == "train":
        rows = train(task["arm"], task["seed"])
    elif stage == "eval":
        p = reference()["p"]
        score = _score(task["score"])
        for rep in task["reps"]:
            e = four_well.ams(MODEL, N_EVAL, score, _rng("eval", task["score"], rep), kill=0.05)
            rows.append({"score": task["score"], "rep": rep, "p": p, "value": e.value, "steps": e.steps,
                         "seconds": e.seconds})
    else:
        rows = [diag()]
    (OUT/stage).mkdir(parents=True, exist_ok=True)
    with open(OUT/stage/f"{index:05d}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def oracle_states(runs: int = 10, keep: float = 0.002) -> np.ndarray:
    """States visited by AMS guided by the exact committor."""
    h = _Harvest(reference()["committor"], _rng("oracle-states"), keep, 10**7)
    for _ in range(runs):
        four_well.ams(MODEL, HARVEST["n"], h, h.rng, kill=HARVEST["kill"])
    return np.concatenate(h.rows)


def diag() -> dict:
    """Median (model - exact) logit by region on states visited with the exact guide, for every trained model."""
    q = reference()["committor"]
    S = oracle_states()
    y = exact_logit(q, *S.T)
    regions = {"bottleneck": bottleneck(S),
               "saddle_approach": (S[:, 0] > -0.6) & (S[:, 0] < 0) & (S[:, 1] > 0) & (S[:, 2] >= MODEL.pulse[1]),
               "upper_left_during": (S[:, 0] < 0) & (S[:, 1] > 0) & (phase(S[:, 2]) == 1),
               "lower_left_after": (S[:, 0] < 0) & (S[:, 1] < 0) & (S[:, 2] >= MODEL.pulse[1]),
               "right": S[:, 0] >= 0}
    out = {"states": int(len(S)), "share": {k: float(m.mean()) for k, m in regions.items()},
           "median_exact": {k: float(np.median(y[m])) if m.any() else None for k, m in regions.items()}, "models": {}}
    for a in ARMS:
        for s in SEEDS:
            m_ = _score(f"{a}-{s}")
            v = m_.logit_f(features(*S.T))
            out["models"][f"{a}-{s}"] = {k: float(np.median(v[m] - y[m])) if m.any() else None
                                         for k, m in regions.items()}
    return out


def analyze(stage: str = "eval") -> dict:
    rows = [json.loads(l) for p in sorted((OUT/stage).glob("*.jsonl")) for l in p.read_text().splitlines()]
    if stage != "eval":
        return {"rows": rows}
    groups: dict = {}
    for r in rows:
        groups.setdefault(r["score"], []).append(r)
    out = {}
    for name, rs in sorted(groups.items()):
        v = np.array([r["value"] for r in rs])/rs[0]["p"]
        out[name] = {"reps": len(v), "within_2x": float(np.mean((v > .5) & (v < 2))), "zeros": float(np.mean(v == 0)),
                     "median": float(np.median(v)), "mean": float(v.mean()),
                     "mean_steps": float(np.mean([r["steps"] for r in rs]))}
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("tasks", "run", "analyze"))
    ap.add_argument("stage", metavar="STEP")
    ap.add_argument("index", nargs="?", type=int)
    a = ap.parse_args(argv)
    if a.command == "tasks":
        print(len(tasks(a.stage)))
    elif a.command == "run":
        run(a.stage, a.index)
    else:
        print(json.dumps(analyze(a.stage), indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
