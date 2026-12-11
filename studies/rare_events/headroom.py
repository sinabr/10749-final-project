"""Headroom experiment (Section 4.1, Figure 1): AMS with the exact committor against tuned hand-built guides.

For each system, at p <= 1e-6 and with an exact reference, every guide is run with AMS and with fixed-level
splitting, and the work to reach a given relative error is compared with plain Monte Carlo.

| Id | System | Protocol | Reference |
|---|---|---|---|
| r0 | telegraph reporter (control) | incubate 15, room temperature to 22, read P >= 66 | FSP |
| r1 | genetic switch | 60 min inducer pulse at 10 min, read B <= 10 at 80 min | FSP, cap 100 |
| r2s | antibiotic system, 300 cells | drug at 1 h for 60 h, plate | branching ODE |
| r2l | antibiotic system, 10^4 cells | drug at 1 h for 60 h, plate | branching ODE |

Guides: ``hand`` (protein count, A - B, persister count, or ``hand_total`` total cell count), ``linear`` (best
fixed linear combination of counts on short tuning runs), ``timed`` (best c*t + log(w.x), tuned the same way) and
``oracle`` (the exact committor). Fixed-level splitting (FFS) takes its levels from one initial AMS run per guide.

Stages (each task writes one JSON line per repetition):
  prepare  build references, cache them, time plain Monte Carlo paths
  tune     short AMS runs over each system's candidate grid
  levels   initial runs that fix the FFS levels, for each chosen guide
  main     200 independent repetitions per (system, guide, estimator)
  diag     fixed-level splitting with the exact committor as diagnostic (<CV^2>)

    python -m studies.rare_events.headroom tasks STAGE       # number of tasks in a stage
    python -m studies.rare_events.headroom run STAGE INDEX   # one task
    python -m studies.rare_events.headroom select            # after ``tune``: writes winners.json
    python -m studies.rare_events.headroom analyze           # writes analysis.json

Outputs go to $HEADROOM_OUT (default $RARE_EVENTS_OUT/headroom). Every repetition draws from its own keyed
stream. The saved copy of analysis.json used by the report is results/switch/headroom.json.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

from stochsim.science.stochastic import Event, Read, SetCondition, StateSpace, Timeline, backward, forward, telegraph
from stochsim.science.stochastic.branching import BranchingReference
from stochsim.science.stochastic.persisters import PersisterProtocol
from stochsim.science.stochastic.plate import plate_conditions
from stochsim.science.stochastic.toggle import ToggleProtocol
from stochsim.streams import derive_seed

from .estimators import Problem, ams, fixed_splitting, monte_carlo, initial_levels
from .scores import CommittorScore, TimeLinearScore
from studies.rare_events.common import SEED_KEYS

ROOT_SEED = 20261121
OUT = Path(os.environ.get("HEADROOM_OUT", Path(os.environ.get("RARE_EVENTS_OUT", "output"))/"headroom"))
SYSTEMS = ("r0", "r1", "r2s", "r2l")
AMS = {"n": 200, "kill": 0.05}
FFS_N = 200
REPS = {"tune": 24, "main": 200, "diag": 60}
# The 10^4-cell system costs about 10 min per repetition, so it gets half as many.
REPS_BY_SYSTEM = {("r2l", "main"): 100, ("r2l", "diag"): 30}
BLOCK = {"tune": 24, "main": 10, "diag": 10}
CHECKPOINT_HOURS = 0.25


# --- Systems ------------------------------------------------------------------------------

def _one_template(states: np.ndarray) -> np.ndarray:
    return states[:, 0, 0] + states[:, 0, 1] == 1


def _r0():
    net = telegraph(plate_conditions())
    b = 66
    timeline = Timeline((Event(15.0, SetCondition(0, "room")), Event(22.0, Read(0, "P", threshold=b))), 22.0)
    space = StateSpace(net, [1, 1, 40, b + 40], valid=_one_template)
    x0 = np.array([[1, 0, 0, 0]])
    fwd = forward(space, timeline, x0, condition="incubate")
    oracle = CommittorScore(backward(space, timeline, condition="incubate"), points=89)
    return dict(problem=Problem(net, timeline, x0, condition="incubate"), truth=fwd["probability"],
                truncation=fwd["overflow"], oracle=oracle)


def _r1():
    protocol = ToggleProtocol(pulse_at=10.0, pulse_end=70.0, read_at=80.0, threshold=10)
    timeline, x0 = protocol.timeline(), protocol.initial_state()
    fwd = forward(protocol.space(100), timeline, x0, condition="base")
    oracle = CommittorScore(backward(protocol.space(88), timeline, condition="base"), points=241)
    return dict(problem=Problem(protocol.network, timeline, x0, condition="base"), truth=fwd["probability"],
                truncation=fwd["overflow"], oracle=oracle)


def _r2(inoculum: int, fraction: float):
    protocol = PersisterProtocol(drug_at=1.0, wash_at=61.0, plate_at=61.0, inoculum=inoculum,
                                 persister_fraction=fraction)
    timeline = protocol.timeline().with_checkpoints(CHECKPOINT_HOURS)
    oracle = BranchingReference(protocol.network, timeline, condition="growth")
    x0 = protocol.initial_state()
    return dict(problem=Problem(protocol.network, timeline, x0, condition="growth"),
                truth=oracle.probability(x0[0]), truncation=0.0, oracle=oracle)


BUILD = {"r0": _r0, "r1": _r1, "r2s": lambda: _r2(300, 2e-3), "r2l": lambda: _r2(10_000, 1e-4)}


def candidates(system: str) -> list[tuple[dict, float]]:
    """The tuning grid: (weights, time rate). Rate 0 is the plain linear family."""
    if system == "r0":
        linear = [{"G_on": g, "M": m, "P": 1.0} for g in (0.0, 10.0) for m in (0.0, 1.0, 3.0, 10.0)]
        rates = (0.1, 0.3)
    elif system == "r1":
        linear = [{"A": 1.0, "B": -b, "OA": g, "OB": -g} for b in (0.5, 1.0, 2.0) for g in (0.0, 10.0, 30.0)]
        rates = (0.05, 0.1, 0.2)
    else:
        linear = [{"N": n, "P": 1.0} for n in (0.0, 1e-3, 1e-2, 0.1, 1.0)]
        rates = (0.1, 0.2, 0.3, 0.5)
    return [(w, 0.0) for w in linear] + [(w, r) for w in linear for r in rates]


def system(name: str) -> dict:
    """Build (or load the cached) system: problem, exact p and exact guide."""
    path = OUT/"cache"/f"{name}.pkl"
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    built = BUILD[name]()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        pickle.dump(built, f)
    os.replace(tmp, path)
    return built


def score_for(built: dict, spec) -> object:
    if spec == "oracle":
        return built["oracle"]
    weights, rate = spec
    return TimeLinearScore(built["problem"].network, weights, rate)


def chosen(system_name: str) -> dict:
    """Guide specs for the main runs: hand-built guides, tuned winners and the exact guide."""
    with open(OUT/"winners.json") as f:
        winners = json.load(f)[system_name]
    specs = {name: tuple(spec) for name, spec in BUILD_HAND[system_name].items()}
    specs.update(linear=tuple(winners["linear"]), timed=tuple(winners["timed"]), oracle="oracle")
    return specs


BUILD_HAND = {
    "r0": {"hand": ({"P": 1.0}, 0.0)},
    "r1": {"hand": ({"A": 1.0, "B": -1.0}, 0.0)},
    "r2s": {"hand": ({"P": 1.0}, 0.0), "hand_total": ({"N": 1.0, "P": 1.0}, 0.0)},
    "r2l": {"hand": ({"P": 1.0}, 0.0), "hand_total": ({"N": 1.0, "P": 1.0}, 0.0)},
}


# --- Tasks ----------------------------------------------------------------------------------

def tasks(stage: str) -> list[dict]:
    if stage == "prepare":
        return [{"system": s} for s in SYSTEMS]
    if stage == "tune":
        return [{"system": s, "candidate": i, "reps": list(range(REPS["tune"]))}
                for s in SYSTEMS for i in range(len(candidates(s)))]
    if stage == "levels":
        return [{"system": s, "score": name} for s in SYSTEMS for name in chosen(s)]
    if stage in ("main", "diag"):
        estimators = ("ams", "ffs") if stage == "main" else ("diag",)
        out = []
        for s in SYSTEMS:
            for name in chosen(s):
                for estimator in estimators:
                    total = REPS_BY_SYSTEM.get((s, stage), REPS[stage])
                    for start in range(0, total, BLOCK[stage]):
                        out.append({"system": s, "score": name, "estimator": estimator,
                                    "reps": list(range(start, min(start + BLOCK[stage], total)))})
        return out
    raise ValueError(f"unknown stage {stage}")


def _rng(*key) -> np.random.Generator:
    return np.random.default_rng(derive_seed(ROOT_SEED, SEED_KEYS["headroom"], *key))


def _levels(system_name: str, score_name: str) -> list[float]:
    with open(OUT/"levels"/f"{system_name}-{score_name}.json") as f:
        return json.load(f)["levels"]


def run_task(stage: str, index: int) -> None:
    task = tasks(stage)[index]
    built = system(task["system"])
    problem = built["problem"]
    out_dir = OUT/stage
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    if stage == "prepare":
        start = time.perf_counter()
        mc = monte_carlo(problem, 2000, _rng("prepare", task["system"]))
        rows.append({**task, "truth": built["truth"], "truncation": built["truncation"],
                     "mc_paths": 2000, "mc_reactions": mc.reactions, "mc_seconds": time.perf_counter() - start})
    elif stage == "tune":
        spec = candidates(task["system"])[task["candidate"]]
        score = score_for(built, spec)
        for rep in task["reps"]:
            e = ams(problem, 100, score, _rng("tune", task["system"], task["candidate"], rep), kill=0.1)
            rows.append({**task, "reps": None, "rep": rep, "weights": spec[0], "rate": spec[1],
                         "value": e.value, "reactions": e.reactions, "seconds": e.seconds})
    elif stage == "levels":
        spec = chosen(task["system"])[task["score"]]
        levels, cost = initial_levels(problem, 500, score_for(built, spec), _rng("levels", task["system"], task["score"]),
                                    conditional=0.2)
        path = OUT/"levels"/f"{task['system']}-{task['score']}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"levels": levels, "initial_reactions": cost}))
        rows.append({**task, "n_levels": len(levels), "initial_reactions": cost})
    else:
        spec = chosen(task["system"])[task["score"]]
        score = score_for(built, spec)
        for rep in task["reps"]:
            rng = _rng(stage, task["system"], task["score"], task["estimator"], rep)
            if task["estimator"] == "ams":
                e = ams(problem, AMS["n"], score, rng, kill=AMS["kill"])
            elif task["estimator"] == "ffs":
                e = fixed_splitting(problem, FFS_N, score, _levels(task["system"], task["score"]), rng)
            else:
                e = fixed_splitting(problem, FFS_N, score, _levels(task["system"], task["score"]), rng,
                                    diagnostic=built["oracle"])
            row = {**task, "reps": None, "rep": rep, "value": e.value, "reactions": e.reactions, "seconds": e.seconds}
            if stage == "diag":
                d = e.diagnostics
                row.update(mean_cv2=d.get("mean_cv2"), level_cv2=d.get("level_cv2"),
                           level_widths=d.get("level_widths"))
            rows.append(row)
    with open(out_dir/f"{index:05d}.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


# --- Selection and analysis ------------------------------------------------------------------

def _load(stage: str) -> list[dict]:
    rows = []
    for path in sorted((OUT/stage).glob("*.jsonl")):
        rows += [json.loads(line) for line in path.read_text().splitlines() if line]
    return rows


def _truths() -> dict:
    return {r["system"]: r for r in _load("prepare")}


def _upper(k: int, n: int) -> float:
    """One-sided 95% Clopper-Pearson upper bound on a binomial probability (k successes in n)."""
    from scipy.stats import beta
    return 1.0 if k >= n else float(beta.ppf(0.95, k + 1, n - k))


def _tail_floor(values: np.ndarray, truth: float, cuts=(0.0, 0.25, 0.5)) -> float:
    """95% lower bound on Var/p^2 for an unbiased, nonnegative estimator X of p.

    For c in [0, 1): E[X 1{X > cp}] >= (1 - c) p, so by Cauchy-Schwarz
    Var(X)/p^2 >= (1 - c)^2 / P(X > cp) - 1. P is replaced by its 95%
    Clopper-Pearson upper bound and the best cut is used. c = 0 is the
    zero-rate floor. The bound catches estimators that are mostly tiny, whose
    sample squared error saturates near p^2 and hides the heavy tail.
    """
    n = len(values)
    return max(float((1 - c)**2/_upper(int(np.sum(values > c*truth)), n) - 1) for c in cuts)


def _zero_floor(values: np.ndarray) -> float:
    """The c = 0 tail floor (needs no truth): 1/P(X > 0) - 1 with a 95% upper bound on P."""
    return float(1/_upper(int(np.sum(values > 0)), len(values)) - 1)


def _efficiency(values: np.ndarray, reactions: np.ndarray, truth: float) -> float:
    """Work-normalized relative error times mean reactions per estimate.

    The relative error is the larger of the sample E[(estimate - p)^2]/p^2 and
    the tail floor (``_tail_floor``), both valid for unbiased estimators.
    """
    rel = max(float(np.mean((values - truth)**2)/truth**2), _tail_floor(values, truth))
    return float(rel*np.mean(reactions))


def _robust(values: np.ndarray, truth: float) -> dict:
    """Summaries insensitive to heavy tails: within a factor 2 of p, median |log10(X/p)| (zeros count as 10)."""
    with np.errstate(divide="ignore"):
        err = np.where(values > 0, np.abs(np.log10(np.maximum(values, 1e-300)/truth)), 10.0)
    return {"within_factor_2": float(np.mean((values > truth/2) & (values < 2*truth))),
            "median_abs_log10": float(np.median(np.minimum(err, 10.0)))}


def select() -> dict:
    """Pick the best candidate per family (linear, timed) by efficiency in the tuning runs.

    A candidate that returns 0 in most tuning runs looks cheap and accurate
    while its real variance is unmeasured. So only candidates with at most half
    zero estimates are eligible. If none is, the one with the fewest zeros wins.
    """
    truths, rows = _truths(), _load("tune")
    previous = json.loads((OUT/"winners.json").read_text()) if (OUT/"winners.json").exists() else {}
    finished = {r["system"] for r in _load("main")} if (OUT/"main").exists() else set()
    winners = {}
    for s in SYSTEMS:
        if s in finished and s in previous:
            winners[s] = previous[s]  # keep the winners already used by the main runs
            continue
        table = {}
        for r in rows:
            if r["system"] == s:
                table.setdefault(r["candidate"], []).append(r)
        scored = []
        for i, rs in table.items():
            v = np.array([r["value"] for r in rs])
            c = np.array([r["reactions"] for r in rs])
            scored.append((float(np.mean(v == 0)) > 0.5, float(np.mean(v == 0)),
                           _efficiency(v, c, truths[s]["truth"]), i, rs[0]["rate"]))
        family = {}
        for name, keep in (("linear", lambda rate: rate == 0.0), ("timed", lambda rate: True)):
            pool = [row for row in scored if keep(row[4])]
            eligible = [row for row in pool if not row[0]]
            best = (min(eligible, key=lambda row: row[2]) if eligible else min(pool, key=lambda row: (row[1], row[2])))
            family[name] = list(candidates(s)[best[3]])
            family[f"{name}_tuning_efficiency"] = best[2]
            family[f"{name}_tuning_zero_fraction"] = best[1]
            family[f"{name}_eligible_candidates"] = len(eligible)
        winners[s] = family
    (OUT/"winners.json").write_text(json.dumps(winners, indent=1))
    return winners


def _bootstrap_ratio(a: tuple, b: tuple, truth: float, rng, n: int = 2000) -> list[float]:
    """95% bootstrap interval of efficiency(a) / efficiency(b)."""
    out = []
    for _ in range(n):
        i = rng.integers(0, len(a[0]), len(a[0]))
        j = rng.integers(0, len(b[0]), len(b[0]))
        out.append(_efficiency(a[0][i], a[1][i], truth)/_efficiency(b[0][j], b[1][j], truth))
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def analyze() -> dict:
    """Per system and cell: accuracy, cost, efficiency and gain over Monte Carlo. Per hand-built guide: the
    efficiency ratio to AMS with the exact committor (``headroom``), with a 95% bootstrap interval."""
    truths, rows = _truths(), _load("main")
    diag = _load("diag")
    rng = np.random.default_rng(0)
    report = {}
    present = [s for s in SYSTEMS if any(r["system"] == s for r in rows)]
    for s in present:
        truth = truths[s]["truth"]
        mc_cost = truths[s]["mc_reactions"]/truths[s]["mc_paths"]
        cells, data = {}, {}
        for r in rows:
            if r["system"] == s:
                data.setdefault((r["score"], r["estimator"]), []).append(r)
        for (score, estimator), rs in sorted(data.items()):
            v = np.array([r["value"] for r in rs])
            c = np.array([r["reactions"] for r in rs], dtype=float)
            sec = np.array([r["seconds"] for r in rs])
            se = v.std(ddof=1)/np.sqrt(len(v))
            cells[f"{score}/{estimator}"] = {
                "reps": len(v), "mean_over_p": float(v.mean()/truth), "se_over_p": float(se/truth),
                "zero_fraction": float(np.mean(v == 0)), "nonzero": int(np.sum(v > 0)),
                # With few nonzero estimates the sample error understates the true
                # variance (heavy tail unseen), so the efficiency is a lower bound.
                "variance_unresolved": bool(np.sum(v > 0) < 10),
                "rel_mse": float(np.mean((v - truth)**2)/truth**2),
                "tail_floor": _tail_floor(v, truth),
                **_robust(v, truth),
                "mean_reactions": float(c.mean()), "mean_seconds": float(sec.mean()),
                "efficiency": _efficiency(v, c, truth),
                # Reactions to reach 10% relative error.
                "cost_to_10pct": _efficiency(v, c, truth)/0.01,
                # same floored relative error as ``cost_to_10pct``
                "efficiency_seconds": _efficiency(v, c, truth)/c.mean()*sec.mean() if c.mean() > 0 else float("nan"),
                "gain_over_mc": float((1 - truth)/truth*mc_cost/_efficiency(v, c, truth)),
            }
            data[(score, estimator)] = (v, c)
        for r in diag:
            if r["system"] == s and r.get("mean_cv2") is not None:
                cells.setdefault(f"{r['score']}/diag", {"cv2": []})["cv2"].append(r["mean_cv2"])
        for key in [k for k in cells if k.endswith("/diag")]:
            cv2 = np.array([x for x in cells[key]["cv2"] if x is not None and np.isfinite(x)])
            cells[key] = {"mean_cv2": float(cv2.mean()) if len(cv2) else None,
                          "se_cv2": float(cv2.std(ddof=1)/np.sqrt(len(cv2))) if len(cv2) > 1 else None,
                          "reps": int(len(cv2))}
        headroom = {}
        oracle = data.get(("oracle", "ams"))
        for family in ("hand", "hand_total", "linear", "timed"):
            options = [(cells[f"{family}/{e}"]["efficiency"], e) for e in ("ams", "ffs") if (family, e) in data]
            if not options or oracle is None:
                continue
            best_eff, best_e = min(options)
            ratio = best_eff/cells["oracle/ams"]["efficiency"]
            headroom[family] = {"best_estimator": best_e, "ratio": ratio,
                               "ratio_ci95": _bootstrap_ratio(data[(family, best_e)], oracle, truth, rng)}
        report[s] = {"truth": truth, "truncation": truths[s]["truncation"], "mc_reactions_per_path": mc_cost,
                     "mc_efficiency": float((1 - truth)/truth*mc_cost), "cells": cells, "headroom": headroom}
    with open(OUT/"winners.json") as f:
        winners = json.load(f)
    report["systems_present"] = present
    report["winners"] = winners
    (OUT/"analysis.json").write_text(json.dumps(report, indent=1))
    return report


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Headroom experiment: exact committor against tuned hand-built guides.")
    parser.add_argument("command", choices=("tasks", "run", "select", "analyze"))
    parser.add_argument("stage", nargs="?")
    parser.add_argument("index", nargs="?", type=int)
    args = parser.parse_args(argv)
    if args.command == "tasks":
        print(len(tasks(args.stage)))
    elif args.command == "run":
        run_task(args.stage, args.index)
    elif args.command == "select":
        print(json.dumps(select(), indent=1))
    else:
        print(json.dumps(analyze(), indent=1))


if __name__ == "__main__":
    sys.exit(main())
