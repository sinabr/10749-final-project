"""Reweighting ablation (Section 4.4, Table 1): which part of cluster reweighting repairs plain training?

Two training variants on the genetic switch and on the gated diffusion (base and preload), with the rounds, fit
steps and seeds of plain, site- and cluster-reweighted training:

- ``phase`` (phase reweighting): inverse-frequency loss weights over the protocol phase only, with the
  normalization of cluster reweighting (1 / count, divided by the median, clipped at 20, mean 1). No clusters.
- ``feat`` (phase as input): unweighted, with a one-hot phase indicator appended to the features.

The system is chosen by the stage-name prefix (``switch`` or ``gated``), the gated-diffusion variant by the
environment variable ``GATED_VARIANT`` (``base`` or ``preload``, read by ``gated_diffusion_learned`` at import):

  python -m studies.rare_events.reweighting_ablation {tasks,run,analyze,summary} STAGE [INDEX]

Stages are ``switch-train``, ``switch-eval``, ``switch-diag`` (seeds 10 to 17, rows in
$RARE_EVENTS_OUT/reweighting_ablation/<stage>) and ``gated-train``, ``gated-eval``, ``gated-diag`` (seeds 0 to 2,
rows in $RARE_EVENTS_OUT/reweighting_ablation/<variant>/<stage>). Evaluation uses AMS with n = 200, 5% removed per
step and 50 runs per guide. ``summary switch`` / ``summary gated`` print the Table 1 numbers and a per-seed table.
Saved copies used by the report: results/switch/reweighting_ablation.json and
results/gated_diffusion/reweighting_ablation_{base,preload}.json.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from studies.rare_events.common import SEED_KEYS

OUT = Path(os.environ.get("RARE_EVENTS_OUT", "output"))/"reweighting_ablation"
ABLATION_ARMS = ("phase", "feat")
CLIP = 20.0
REPS, BLOCK, N, KILL = 50, 10, 200, 0.05
KEY = SEED_KEYS["reweighting_ablation"]  # fixed seed key of the evaluation runs

R1_SEEDS = tuple(range(10, 18))
R1_POOR, R1_OTHER = (10, 11, 12, 13, 14, 17), (15, 16)   # = cluster_reweighting.POOR_SEEDS / OTHER_SEEDS (checked in tests)
R1_BASE_ARMS = ("self", "balanced", "kbal")                       # "self" is plain self-harvest
R1_ARMS = (*R1_BASE_ARMS, *ABLATION_ARMS)
GATED_SEEDS = (0, 1, 2)
GATED_BASE_ARMS = ("plain", "kbal")
GATED_ARMS = (*GATED_BASE_ARMS, *ABLATION_ARMS)


# --------------------------------------------------------------------------- shared pieces

def inverse_frequency(cell: np.ndarray, clip: float = CLIP) -> np.ndarray:
    """Cluster-reweighting normalization on integer cells: 1 / count, divided by the median, clipped, mean 1."""
    cell = np.asarray(cell, dtype=np.int64)
    counts = np.bincount(cell)
    w = 1.0/counts[cell]
    w = np.minimum(w/np.median(w), clip)
    return (w/w.mean()).astype(np.float32)


def one_hot(index: np.ndarray, n: int) -> np.ndarray:
    index = np.asarray(index, dtype=np.int64).ravel()
    out = np.zeros((len(index), n), dtype=np.float32)
    out[np.arange(len(index)), index] = 1.0
    return out


def system_of(stage: str) -> str:
    name = stage.split("-")[0]
    if name not in ("switch", "gated"):
        raise ValueError(f"stage must start with switch or gated, not {stage!r}")
    return name


def _write(folder: Path, index: int, rows: list) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder/f"{index:05d}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")


def _rows(folder: Path) -> list[dict]:
    return [json.loads(l) for p in sorted(folder.glob("*.jsonl")) for l in p.read_text().splitlines()]


def _blocks(names) -> list[dict]:
    return [{"score": n, "reps": list(range(a, a + BLOCK))} for n in names for a in range(0, REPS, BLOCK)]


def _summ(values) -> dict:
    v = np.asarray(values, float)
    return {"reps": int(len(v)), "within_2x": float(np.mean((v > .5) & (v < 2))), "zeros": float(np.mean(v == 0)),
            "median": float(np.median(v)), "mean": float(v.mean())}


# --------------------------------------------------------------------------- switch

def r1_phase(cursor: np.ndarray, read_cursor: int) -> np.ndarray:
    return np.minimum(cursor, read_cursor + 1)


def r1_phase_weights(states, read_cursor: int, clip: float = CLIP) -> np.ndarray:
    """Inverse frequency over the protocol phase only (cluster reweighting without clusters)."""
    return inverse_frequency(r1_phase(states.cursor, read_cursor), clip)


class PhaseFeatures:
    """``ProtocolFeatures`` plus a one-hot of the protocol phase (cursor capped at read cursor + 1)."""

    def __init__(self, problem) -> None:
        from .learned_scores import ProtocolFeatures
        self.base = ProtocolFeatures(problem)
        self.read_cursor = max(i for i, e in enumerate(problem.timeline.events)
                               if type(e.operation).__name__ == "Read")
        self.n_phases = self.read_cursor + 2

    @property
    def size(self) -> int:
        return self.base.size + self.n_phases

    def __call__(self, ens, indices: np.ndarray) -> np.ndarray:
        indices = np.asarray(indices, dtype=np.int64)
        ph = r1_phase(ens.cursor[indices], self.read_cursor)
        return np.column_stack([self.base(ens, indices), one_hot(ph, self.n_phases)]).astype(np.float32)


def r1_model_path(arm: str, seed: int, rnd: int) -> Path:
    from .switch_learned import OUT as TF_OUT
    return TF_OUT/"models"/f"abl-{arm}-{seed}-r{rnd}.pkl"


def r1_score_names() -> list[str]:
    """Guide names in order: exact guide, plain, site- and cluster-reweighted, then phase and feat on the poor
    seeds, then phase and feat on the other seeds."""
    return (["oracle"] + [f"abl:{a}:{s}" for a in R1_BASE_ARMS for s in R1_SEEDS]
            + [f"abl:{a}:{s}" for a in ABLATION_ARMS for s in R1_POOR]
            + [f"abl:{a}:{s}" for a in ABLATION_ARMS for s in R1_OTHER])


def r1_train(problem, oracle, arm: str, seed: int, **size) -> list:
    """One ablation variant (phase or feat), one seed. ``size`` overrides rounds / runs / steps (small test runs only)."""
    from .common import _r1_guide, _rng
    from .switch_learned import ABL, self_harvest
    if arm not in ABLATION_ARMS:
        raise ValueError(f"only {ABLATION_ARMS} are trained here, not {arm!r}")
    c = {k: ABL[k] for k in ("rounds", "runs", "steps")} | size

    def save(r, model):
        path = r1_model_path(arm, seed, r)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(model, f)

    kw = {"weight_fn": r1_phase_weights} if arm == "phase" else {"features": PhaseFeatures(problem)}
    recs = self_harvest(problem, oracle, _r1_guide(problem), _rng(SEED_KEYS["switch_plain_train"], seed), seed=seed,
                        rounds=c["rounds"], runs=c["runs"], steps=c["steps"], save=save, **kw)
    return [{"arm": arm, "seed": seed, **r} for r in recs]


def _r1_available(names) -> list[str]:
    out = []
    for n in names:
        _, arm, seed = n.split(":")
        from .switch_learned import ABL
        if r1_model_path(arm, int(seed), ABL["rounds"]).exists():
            out.append(n)
    return out


def r1_diag(problem, oracle) -> dict:
    from . import cluster_reweighting
    names = r1_score_names()[1:]
    have = _r1_available(names)
    out = cluster_reweighting.diag(problem, oracle, names=have)
    out["missing"] = [n for n in names if n not in have]
    return out


def r1_pairing() -> dict:
    """Round-0 harvest of each phase or feat run must equal the plain run's (same seed key, same guide), as in ``cluster_reweighting``."""
    from .switch_learned import OUT as TF_OUT
    keys = ("new_states", "harvest_reactions", "new_cursor_counts")
    plain = {r["seed"]: r for st in ("reweight-train", "reweight-more-train") for r in _rows(TF_OUT/st)
           if r["round"] == 0 and r["variant"] == "self"}
    abl = {(r["arm"], r["seed"]): r for r in _rows(OUT/"switch-train") if r["round"] == 0}
    return {f"{a}:{s}": (all(abl[a, s][k] == plain[s][k] for k in keys) if s in plain and (a, s) in abl else None)
            for a in ABLATION_ARMS for s in R1_SEEDS}


def _r1_pool(ev: dict, arm: str, seeds) -> dict | None:
    names = [f"abl:{arm}:{s}" for s in seeds]
    if any(n not in ev for n in names):
        return None
    return {**_summ(np.concatenate([ev[n]["values"] for n in names])), "seeds": list(seeds)}


def r1_summary() -> dict:
    """Table 1, switch: pooled share within a factor 2 on the poor seeds per arm, the change on the other seeds,
    and a per-seed table with the rare-region error of every network."""
    ev = analyze("switch-eval")
    dpath = OUT/"switch-diag"/"00000.jsonl"
    dg = json.loads(dpath.read_text().splitlines()[0])["models"] if dpath.exists() else {}
    pooled = {a: _r1_pool(ev, a, R1_POOR) for a in R1_ARMS}
    pts = {a: (100*p["within_2x"] if p else None) for a, p in pooled.items()}
    diff = {a: {s: (100*(ev[f"abl:{a}:{s}"]["within_2x"] - ev[f"abl:self:{s}"]["within_2x"])
                    if f"abl:{a}:{s}" in ev and f"abl:self:{s}" in ev else None) for s in R1_OTHER}
            for a in ABLATION_ARMS}
    table = {a: {"pooled_poor": pooled[a], "pooled_other": _r1_pool(ev, a, R1_OTHER),
                 "within_2x_by_seed": {s: ev.get(f"abl:{a}:{s}", {}).get("within_2x") for s in R1_SEEDS},
                 "median_by_seed": {s: ev.get(f"abl:{a}:{s}", {}).get("median") for s in R1_SEEDS},
                 "cursor2/O_deficit_by_seed": {s: dg.get(f"abl:{a}:{s}", {}).get("cursor2/O") for s in R1_SEEDS},
                 "cursor2/O_p10_by_seed": {s: dg.get(f"abl:{a}:{s}", {}).get("p10:cursor2/O") for s in R1_SEEDS},
                 "seeds_within_1.5_nats": int(sum(abs(dg[f"abl:{a}:{s}"]["cursor2/O"]) <= 1.5 for s in R1_SEEDS
                                                  if f"abl:{a}:{s}" in dg))}
             for a in R1_ARMS}
    return {"poor_seeds": list(R1_POOR), "other_seeds": list(R1_OTHER),
            "pooled_poor_seeds_within_2x_points": pts,
            "no_harm": {"diff_points_vs_plain": diff},
            "oracle": {k: v for k, v in ev.get("oracle", {}).items() if k != "values"},
            "pairing_round0": r1_pairing(), "table": table}


# --------------------------------------------------------------------------- gated diffusion

def _sd():
    """``gated_diffusion_learned`` for the variant in ``GATED_VARIANT``. Its saved models name the class
    ``__main__.MLPScore``, so that name is made to resolve to the same class here."""
    from . import gated_diffusion_learned as sd
    main = sys.modules.get("__main__")
    if main is not None and not hasattr(main, "MLPScore"):
        main.MLPScore = sd.MLPScore
    return sd


def gated_out() -> Path:
    return OUT/_sd().VARIANT


def gated_n_phases() -> int:
    return len(_sd().MODEL.edges) + 1


def gated_phase_weights(S: np.ndarray, seed: int = 0, clip: float = CLIP) -> np.ndarray:
    """Inverse frequency over the protocol phase only. ``seed`` is unused (same signature as ``kbal_weights``)."""
    return inverse_frequency(_sd().phase(S[:, 2]), clip)


def gated_phase_features(x, y, t) -> np.ndarray:
    """The gated-diffusion features plus a one-hot of the phase index."""
    sd = _sd()
    t = np.asarray(t, dtype=float).ravel()
    return np.column_stack([sd.features(x, y, t), one_hot(sd.phase(t), gated_n_phases())]).astype(np.float32)


@dataclass
class PhaseMLPScore:
    """``gated_diffusion_learned.MLPScore`` on ``gated_phase_features``: same network and forward pass, own features."""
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
        return self.logit_f(gated_phase_features(x, y, np.broadcast_to(t, shape))).reshape(shape)


def gated_score_names() -> list[str]:
    return ["oracle"] + [f"{a}-{s}" for a in GATED_ARMS for s in GATED_SEEDS]


def gated_train(arm: str, seed: int) -> list:
    sd = _sd()
    if arm not in ABLATION_ARMS:
        raise ValueError(f"only {ABLATION_ARMS} are trained here, not {arm!r}")
    if arm == "phase":
        return sd.train(arm, seed, weight_fn=gated_phase_weights)
    return sd.train(arm, seed, feature_fn=gated_phase_features, score_cls=PhaseMLPScore)


def gated_diag() -> dict:
    sd = _sd()
    names = gated_score_names()[1:]
    have = [n for n in names if (sd.OUT/"models"/f"{n}-r{sd.ROUNDS}.pkl").exists()]
    out = sd.hdiag(names=have)
    out["variant"], out["missing"] = sd.VARIANT, [n for n in names if n not in have]
    return out


def gated_summary() -> dict:
    """Table 1, gated diffusion (this variant): degraded models per arm against the exact guide under the same key,
    the pooled share within a factor 2, and how often "overlap >= threshold" agrees with "degraded"."""
    sd = _sd()
    ev = analyze("gated-eval")
    dpath = gated_out()/"gated-diag"/"00000.jsonl"
    dg = json.loads(dpath.read_text().splitlines()[0])["models"] if dpath.exists() else {}
    o = ev["oracle"]
    sd_o = sd._sd_log(o["values"])
    table, deg = {}, {}
    for a in GATED_ARMS:
        for s in GATED_SEEDS:
            k = f"{a}-{s}"
            if k not in ev:
                continue
            e, sdl = ev[k], sd._sd_log(ev[k]["values"])
            deg[k] = bool(sdl >= 2*sd_o or e["within_2x"] <= o["within_2x"] - 0.15)   # definition of "degraded"
            d = dg.get(k, {})
            table[k] = {"within_2x": e["within_2x"], "zeros": e["zeros"], "median": e["median"], "mean": e["mean"],
                        "sd_log": sdl, "sd_ratio": sdl/sd_o if sd_o > 0 else None, "degraded": deg[k], "overlap": d.get("overlap"),
                        "Dpath": d.get("Dpath"),
                        "overlap_crossed": None if "overlap" not in d else bool(d["overlap"] >= sd.OVERLAP_THRESHOLD)}

    def count(a):
        ks = [f"{a}-{s}" for s in GATED_SEEDS]
        return None if any(k not in deg for k in ks) else int(sum(deg[k] for k in ks))

    n = {a: count(a) for a in GATED_ARMS}
    pooled = {}
    for a in GATED_ARMS:
        ks = [f"{a}-{s}" for s in GATED_SEEDS]
        pooled[a] = None if any(k not in ev for k in ks) else _summ(np.concatenate([ev[k]["values"] for k in ks]))
    gap = (None if pooled["phase"] is None or pooled["kbal"] is None
           else 100*(pooled["phase"]["within_2x"] - pooled["kbal"]["within_2x"]))
    pred = [(v["degraded"], v["overlap_crossed"]) for v in table.values() if v["overlap_crossed"] is not None]
    return {"variant": sd.VARIANT,
            "oracle": {**{k: v for k, v in o.items() if k != "values"}, "sd_log": sd_o},
            "degraded_count": n,
            "phase_vs_cluster": {"pooled_diff_points": gap, "within_5": None if gap is None else abs(gap) <= 5},
            "pooled_by_arm": pooled,
            "overlap_prediction_ablation_models": {"overlap_threshold": sd.OVERLAP_THRESHOLD, "models": len(pred),
                                              "agree": int(sum(d == c for d, c in pred))},
            "table": table}


# --------------------------------------------------------------------------- stages

def tasks(stage: str) -> list[dict]:
    if stage == "switch-train":
        return [{"arm": a, "seed": s} for seeds in (R1_POOR, R1_OTHER) for a in ABLATION_ARMS for s in seeds]
    if stage == "switch-eval":
        return _blocks(r1_score_names())
    if stage == "gated-train":
        return [{"arm": a, "seed": s} for a in ABLATION_ARMS for s in GATED_SEEDS]
    if stage == "gated-eval":
        return _blocks(gated_score_names())
    if stage in ("switch-diag", "gated-diag"):
        return [{}]
    raise ValueError(stage)


def stage_dir(stage: str) -> Path:
    return OUT/stage if system_of(stage) == "switch" else gated_out()/stage


def run(stage: str, index: int) -> None:
    task = tasks(stage)[index]
    if system_of(stage) == "switch":
        from . import headroom
        from .estimators import ams
        from .common import _rng
        from .switch_learned import _named_score
        built = headroom.system("r1")
        problem, oracle, truth = built["problem"], built["oracle"], built["truth"]
        if stage == "switch-train":
            rows = [{**r, "truth": truth} for r in r1_train(problem, oracle, task["arm"], task["seed"])]
        elif stage == "switch-diag":
            rows = [r1_diag(problem, oracle)]
        else:
            score = _named_score(problem, oracle, task["score"])
            rows = []
            for rep in task["reps"]:
                e = ams(problem, N, score, _rng(KEY, task["score"], rep), kill=KILL)
                rows.append({"score": task["score"], "rep": rep, "truth": truth, "value": e.value,
                             "reactions": e.reactions, "seconds": e.seconds})
    else:
        sd = _sd()
        from . import four_well
        if stage == "gated-train":
            rows = [{**r, "variant": sd.VARIANT} for r in gated_train(task["arm"], task["seed"])]
        elif stage == "gated-diag":
            rows = [gated_diag()]
        else:
            p = sd.reference()["p"]
            score = sd._score(task["score"])
            rows = []
            for rep in task["reps"]:
                e = four_well.ams(sd.MODEL, N, score, sd._rng(KEY, task["score"], rep), kill=KILL)
                rows.append({"score": task["score"], "rep": rep, "p": p, "variant": sd.VARIANT, "value": e.value,
                             "steps": e.steps, "seconds": e.seconds})
    _write(stage_dir(stage), index, rows)


def analyze(stage: str) -> dict:
    """Per guide: estimate / truth over the runs (eval stages)."""
    groups: dict = {}
    for r in _rows(stage_dir(stage)):
        groups.setdefault(r["score"], []).append(r)
    out = {}
    for k, rs in sorted(groups.items()):
        rs = sorted(rs, key=lambda r: r["rep"])
        v = np.array([r["value"] for r in rs])/(rs[0]["truth"] if "truth" in rs[0] else rs[0]["p"])
        out[k] = {**_summ(v), "values": v.tolist()}
    return out


def summary(stage: str) -> dict:
    return r1_summary() if system_of(stage) == "switch" else gated_summary()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Reweighting ablation on the switch and the gated diffusion.")
    ap.add_argument("command", choices=("tasks", "run", "analyze", "summary"))
    ap.add_argument("stage")
    ap.add_argument("index", nargs="?", type=int)
    a = ap.parse_args(argv)
    if a.command == "tasks":
        print(len(tasks(a.stage)))
    elif a.command == "run":
        run(a.stage, a.index)
    elif a.command == "summary":
        print(json.dumps(summary(a.stage), indent=1))
    else:
        res = analyze(a.stage)
        print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "values"} for k, v in res.items()}, indent=1))


if __name__ == "__main__":
    # Run through the importable module, so that pickled classes load from any entry point.
    from studies.rare_events.reweighting_ablation import main as _main
    _main(sys.argv[1:])
