"""Cluster reweighting on the genetic switch (Section 4.3, Figure 3 right, Table 1).

Site reweighting uses inverse frequency over (protocol phase, operator state) cells. Cluster reweighting
(``kbal``) replaces the operator state by k-means clusters (K = 8) of the standardized log counts within each
phase, with weights clipped at 20 and normalized to mean 1. Plain, site-reweighted and cluster-reweighted
networks are trained on seeds 10 to 17 (paired by seed) and evaluated with 50 AMS runs each.

    python -m studies.rare_events.cluster_reweighting {tasks,run} STAGE [INDEX]
    python -m studies.rare_events.cluster_reweighting analyze eval     # per-guide summary
    python -m studies.rare_events.cluster_reweighting summary          # pooled comparison on the poor seeds

Stages:
- ``train``: 8 tasks (seeds 10 to 17). Models go to $RARE_EVENTS_OUT/switch_learned/models/abl-kbal-<seed>-r<round>.pkl.
- ``eval``: AMS n = 200, 5% removed per step, 50 runs per guide in blocks of 10 (exact guide + 24 networks).
- ``diag``: one task. Median (network - exact) logit per (cursor, operator) cell on the saved states visited with
  the exact guide.

Outputs go to $RARE_EVENTS_OUT/cluster_reweighting/. Saved copies used by the report:
results/switch/cluster_reweighting_eval.json (``analyze eval``) and results/switch/cluster_reweighting_diag.json
(the ``diag`` row).
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys

import numpy as np

from .estimators import ams
from .common import OUT as OUT_ROOT, _r1_guide, _rng
from studies.rare_events.common import SEED_KEYS

OUT = OUT_ROOT/"cluster_reweighting"
MODELS = OUT_ROOT/"switch_learned"/"models"
SEEDS = tuple(range(10, 18))
ARMS = ("self", "balanced", "kbal")
K_CLUSTERS, CLIP = 8, 20.0
REPS, BLOCK, N = 50, 10, 200
KEY = SEED_KEYS["cluster_reweighting"]  # seed key of the evaluation runs
OPS = ("O", "OA", "OB")


def kbal_weights(states, read_cursor: int, seed: int, clip: float = CLIP, stats: list | None = None) -> np.ndarray:
    """Inverse-frequency weights over (phase, k-means cluster of the standardized state) cells, with mean 1."""
    from scipy.cluster.vq import kmeans2
    z = np.log1p(states.x[:, 0, :].astype(float))
    z = (z - z.mean(axis=0))/(z.std(axis=0) + 1e-9)
    ph = np.minimum(states.cursor, read_cursor + 1)
    cell = np.zeros(len(z), dtype=np.int64)
    for p_ in np.unique(ph):
        m = ph == p_
        k = min(K_CLUSTERS, int(m.sum()))
        _, lab = kmeans2(z[m], k, seed=np.random.default_rng(seed + 1000*int(p_)), minit="++")
        cell[m] = int(p_)*K_CLUSTERS + lab
    counts = np.bincount(cell)
    w = 1.0/counts[cell]
    w = np.minimum(w/np.median(w), clip)
    w = (w/w.mean()).astype(np.float32)
    if stats is not None:  # diagnostics only, not used in training
        tgt = (states.cursor == 2) & (states.x[:, 0, 2] == 1)
        hand = ph*3 + np.argmax(states.x[:, 0, 2:5], axis=1)  # the site-reweighting (phase, operator) cells
        joint = np.zeros((cell.max() + 1, hand.max() + 1))
        np.add.at(joint, (cell, hand), 1)
        live = joint.sum(axis=1) > 0
        purity = float(joint[live].max(axis=1).sum()/joint.sum())  # share of states in their cluster's majority site cell
        tc = cell[tgt]
        capture = float(np.bincount(tc).max()/len(tc)) if len(tc) else None  # share of the target in its main cluster
        main = int(np.bincount(tc).argmax()) if len(tc) else None
        stats.append({"pool": int(len(w)), "target_share": float(tgt.mean()),
                      "target_weight_share": float(w[tgt].sum()/w.sum()), "max_weight": float(w.max()),
                      "cells": int(len(np.unique(cell))), "purity_vs_hand_cells": purity,
                      "target_capture": capture,
                      "target_cluster_purity": float(np.mean(tgt[cell == main])) if main is not None else None})
    return w


def score_names() -> list[str]:
    return ["oracle"] + [f"abl:{a}:{s}" for a in ARMS for s in SEEDS]


def tasks(stage: str) -> list[dict]:
    if stage == "train":
        return [{"seed": s} for s in SEEDS]
    if stage == "eval":
        return [{"score": n, "reps": list(range(a, a + BLOCK))} for n in score_names() for a in range(0, REPS, BLOCK)]
    if stage == "diag":
        return [{}]
    raise ValueError(stage)


def train(problem, oracle, seed: int) -> list:
    from .switch_learned import ABL, self_harvest
    stats: list = []

    def save(r, model):
        path = MODELS/f"abl-kbal-{seed}-r{r}.pkl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(model, f)

    records = self_harvest(problem, oracle, _r1_guide(problem), _rng(SEED_KEYS["switch_plain_train"], seed), seed=seed,
                           rounds=ABL["rounds"], runs=ABL["runs"], steps=ABL["steps"], save=save,
                           weight_fn=lambda S, rc: kbal_weights(S, rc, seed, stats=stats))
    return [{**rec, **{f"kbal_{k}": v for k, v in st.items()}} for rec, st in zip(records, stats)]


def diag(problem, oracle, names=None) -> dict:
    from stochsim.science.stochastic import Ensemble
    from .switch_learned import _exact_logit, _named_score
    d = np.load(OUT_ROOT/"switch_states"/"diag_states_oracle.npz")
    ens = Ensemble(d["x"], d["t"], d["condition"], d["volume"], d["cursor"])
    idx = np.arange(len(ens))
    y = _exact_logit(oracle, ens)
    cells = {f"cursor{k}/{OPS[o]}": (ens.cursor == k) & (ens.x[:, 0, 2 + o] == 1) for k in range(3) for o in range(3)}
    out = {"states": int(len(ens)), "share": {c: float(m.mean()) for c, m in cells.items()},
           "median_exact": {c: float(np.median(y[m])) if m.any() else None for c, m in cells.items()}, "models": {}}
    for name in (score_names()[1:] if names is None else names):
        s = _named_score(problem, oracle, name)
        v = np.asarray(s.score(ens, idx) if hasattr(s, "score") else s(ens, idx), dtype=float)
        out["models"][name] = {c: float(np.median(v[m] - y[m])) if m.any() else None for c, m in cells.items()}
        out["models"][name]["p10:cursor2/O"] = float(np.percentile((v - y)[cells["cursor2/O"]], 10))
    return out


def run(stage: str, index: int) -> None:
    from . import headroom
    built = headroom.system("r1")
    problem, oracle, truth = built["problem"], built["oracle"], built["truth"]
    (OUT/stage).mkdir(parents=True, exist_ok=True)
    task = tasks(stage)[index]
    if stage == "train":
        rows = [{**task, "truth": truth, **r} for r in train(problem, oracle, task["seed"])]
    elif stage == "diag":
        rows = [diag(problem, oracle)]
    else:
        from .switch_learned import _named_score
        score = _named_score(problem, oracle, task["score"])
        rows = []
        for rep in task["reps"]:
            e = ams(problem, N, score, _rng(KEY, task["score"], rep), kill=0.05)
            rows.append({"score": task["score"], "rep": rep, "truth": truth, "value": e.value,
                         "reactions": e.reactions, "seconds": e.seconds})
    with open(OUT/stage/f"{index:05d}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def analyze(stage: str = "eval") -> dict:
    rows = [json.loads(l) for p in sorted((OUT/stage).glob("*.jsonl")) for l in p.read_text().splitlines()]
    groups: dict = {}
    for r in rows:
        groups.setdefault(r["score"], []).append(r)
    out = {}
    for k, rs in sorted(groups.items()):
        rs = sorted(rs, key=lambda r: r["rep"])
        v = np.array([r["value"] for r in rs])/rs[0]["truth"]
        out[k] = {"reps": len(v), "within_2x": float(np.mean((v > .5) & (v < 2))), "zeros": float(np.mean(v == 0)),
                  "median": float(np.median(v)), "mean": float(v.mean()), "values": v.tolist()}
    return out


POOR_SEEDS, OTHER_SEEDS = (10, 11, 12, 13, 14, 17), (15, 16)  # by the rare-region error of the plain models


def _pool(ev, arm, seeds):
    v = np.concatenate([ev[f"abl:{arm}:{s}"]["values"] for s in seeds])
    return {"within_2x": float(np.mean((v > .5) & (v < 2))), "median": float(np.median(v)),
            "zeros": float(np.mean(v == 0)), "runs": int(len(v))}


def pairing_check() -> dict:
    """Check that round 0 of each cluster-reweighted seed matches the plain run of the same seed."""
    old = {}
    for st in ("reweight-train", "reweight-more-train"):
        for p in (OUT_ROOT/"switch_learned"/st).glob("*.jsonl"):
            for l in p.read_text().splitlines():
                r = json.loads(l)
                if r["round"] == 0 and r["variant"] == "self":
                    old[r["seed"]] = r
    new = {}
    for p in (OUT/"train").glob("*.jsonl"):
        for l in p.read_text().splitlines():
            r = json.loads(l)
            if r["round"] == 0:
                new[r["seed"]] = r
    keys = ("new_states", "harvest_reactions", "new_cursor_counts")
    return {s: all(new[s][k] == old[s][k] for k in keys) if s in old and s in new else None for s in SEEDS}


def summary() -> dict:
    """Pooled share within a factor 2 on the poor seeds for each arm, the rare-region error of each
    cluster-reweighted network, the change on the other seeds, and the round-0 pairing check."""
    ev = analyze("eval")
    dg = json.loads((OUT/"diag"/"00000.jsonl").read_text().splitlines()[0])
    dev = {s: dg["models"][f"abl:kbal:{s}"]["cursor2/O"] for s in SEEDS}
    return {"pooled_poor_seeds": {a: _pool(ev, a, POOR_SEEDS) for a in ARMS},
            "rare_region_error": {"median_logit_error": dev,
                                  "p10": {s: dg["models"][f"abl:kbal:{s}"]["p10:cursor2/O"] for s in SEEDS},
                                  "seeds_within_1.5_nats": int(sum(abs(d) <= 1.5 for d in dev.values()))},
            "other_seeds_diff_points": {s: 100*(ev[f"abl:kbal:{s}"]["within_2x"] - ev[f"abl:self:{s}"]["within_2x"])
                                        for s in OTHER_SEEDS},
            "mean_within_2x": {a: float(np.mean([ev[f"abl:{a}:{s}"]["within_2x"] for s in SEEDS])) for a in ARMS},
            "pairing": pairing_check(), "oracle": {k: v for k, v in ev["oracle"].items() if k != "values"}}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Cluster reweighting on the genetic switch.")
    ap.add_argument("command", choices=("tasks", "run", "analyze", "summary"))
    ap.add_argument("stage", nargs="?")
    ap.add_argument("index", nargs="?", type=int)
    a = ap.parse_args(argv)
    if a.command == "tasks":
        print(len(tasks(a.stage)))
    elif a.command == "run":
        run(a.stage, a.index)
    elif a.command == "summary":
        print(json.dumps(summary(), indent=1))
    else:
        res = analyze(a.stage or "eval")
        print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "values"} for k, v in res.items()}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
