"""Learned guides and guide errors on the genetic switch (Sections 4.2 to 4.4 and 4.6 of the report).

All stages use the switch at p = 5.9e-7 (``headroom.system("r1")``) with its exact committor.
``PerturbedCommittor`` gives guides with known errors (Section 4.2, Figure 2): log q plus rough, smooth or time-only
noise, or shifted by k nats on states that failing paths never visit (``adv``, ``advneg``, ``advsym``).
``GuardedScore`` wraps a trained network with -inf after the final read and optional per-segment caps.

Usage: ``python -m studies.rare_events.switch_learned {tasks,run,analyze} STAGE [INDEX]``. Stages:
- ``hand-train`` / ``hand``: networks trained on states from the hand-built guide, and their AMS runs (Section 4.3).
- ``cov-train``: the same networks trained on states from the exact guide.
- ``guide-diag`` / ``guide-diag-more``: fixed-level splitting <CV^2> for each of the 18 guides.
- ``guide-ams``: 1000 AMS runs per guide (n = 200, 5% removed per step).
- ``over-rating``: AMS runs for the lowered and random-sign versions of ``adv`` (Section 4.3).
- ``plain-train`` / ``plain``: plain training over 4 rounds on the sampler's own states (Section 4.6 uses round 3).
- ``reweight-train`` / ``reweight`` / ``reweight-more-train`` / ``reweight-more``: plain and site-reweighted training
  on seeds 10 to 17. ``reweight-more`` adds site reweighting on states from the hand-built guide only (``freshbal``,
  seeds 10 to 12). The plain models feed ``cluster_reweighting`` and ``reweighting_ablation`` (Section 4.3, Table 1).
``analyze guide-report`` writes ``guide_errors.json`` (copy used by the report: results/switch/guide_errors.json).
Outputs go to $RARE_EVENTS_OUT/switch_learned/. Copy the saved states in results/switch/states/ to
$RARE_EVENTS_OUT/switch_states/ before running.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

from .estimators import ams
from .common import OUT as OUT_ROOT, TOGGLE, _r1_guide, _rng
from studies.rare_events.common import SEED_KEYS

OUT = OUT_ROOT/"switch_learned"
SEEDS = 3
N = 200
SIGMAS = (0.1, 0.3, 1.0, 3.0)
KINDS = ("rough", "smooth", "time")


class PerturbedCommittor:
    """log q(x, t) + sigma * eps(x, t). q = 0 stays at -1e300."""

    def __init__(self, oracle, network, horizon: float, kind: str, sigma: float, seed: int, features: int = 16):
        self.oracle, self.kind, self.sigma, self.horizon = oracle, kind, sigma, horizon
        rng = np.random.default_rng(seed)
        dim = network.change.shape[1] + 1 if kind == "smooth" else 1  # (unused for "rough" and "adv")
        scale = 1.0 if kind == "smooth" else 6.0  # time-only: a few wiggles over the horizon
        self.w = rng.normal(0.0, scale, size=(features, dim))
        self.b = rng.uniform(0.0, 2*np.pi, size=features)
        self.salt = np.uint64(rng.integers(1, 2**62))

    def _eps(self, ens, indices):
        t = ens.t[indices]/self.horizon
        region = (ens.cursor[indices] == 0) & (ens.x[indices, 0, 2] > 0)  # before the pulse, operator free (O)
        if self.kind == "adv":  # one-sided over-rating on the region
            return region.astype(float)
        if self.kind == "advneg":  # one-sided under-rating on the same region
            return -region.astype(float)
        if self.kind == "advsym":  # random sign per state (hashed, fixed), same region and size
            x = ens.x[indices, 0, :].astype(np.uint64)
            h = np.full(len(indices), self.salt, dtype=np.uint64)
            with np.errstate(over="ignore"):
                for j in range(x.shape[1]):
                    h = (h ^ x[:, j]) * np.uint64(0x9E3779B97F4A7C15)
                    h ^= h >> np.uint64(31)
            sign = np.where((h >> np.uint64(17)) & np.uint64(1), 1.0, -1.0)
            return region*sign
        if self.kind == "rough":
            x = ens.x[indices, 0, :].astype(np.uint64)
            h = np.full(len(indices), self.salt, dtype=np.uint64)
            with np.errstate(over="ignore"):
                for j in range(x.shape[1]):
                    h = (h ^ x[:, j]) * np.uint64(0x9E3779B97F4A7C15)
                    h ^= h >> np.uint64(31)
                h = (h ^ ens.cursor[indices].astype(np.uint64)) * np.uint64(0xBF58476D1CE4E5B9)
                h ^= h >> np.uint64(29)
                h2 = h * np.uint64(0x94D049BB133111EB)
                h2 ^= h2 >> np.uint64(32)
            u1 = ((h >> np.uint64(11)).astype(np.float64) + 0.5)/2.0**53
            u2 = ((h2 >> np.uint64(11)).astype(np.float64) + 0.5)/2.0**53
            return np.sqrt(-2*np.log(u1))*np.cos(2*np.pi*u2)
        z = (np.column_stack([np.log1p(ens.x[indices, 0, :]), t]) if self.kind == "smooth" else t[:, None])
        return np.sqrt(2.0/len(self.b))*np.cos(z @ self.w.T + self.b).sum(axis=1)

    def __call__(self, ens, indices):
        indices = np.asarray(indices, dtype=np.int64)
        if len(indices) == 0:
            return np.empty(0)
        q = self.oracle(ens, indices)
        with np.errstate(divide="ignore"):
            out = np.where(q > 0, np.log(np.maximum(q, 1e-300)), -1e300)
        return np.where(q > 0, out + self.sigma*self._eps(ens, indices), out)


class GuardedScore:
    """A trained guide with -inf after the final read and optional per-segment caps."""

    def __init__(self, score, read_cursor: int, caps: dict | None):
        self.score, self.read_cursor, self.caps = score, read_cursor, caps

    def __call__(self, ens, indices):
        indices = np.asarray(indices, dtype=np.int64)
        out = np.asarray(self.score(ens, indices), dtype=float).copy()
        cursor = ens.cursor[indices]
        if self.caps is not None:
            for k, cap in self.caps.items():
                sel = cursor == k
                out[sel] = np.minimum(out[sel], cap)
        out[cursor > self.read_cursor] = -1e300
        return out


def _read_cursor(problem) -> int:
    from stochsim.science.stochastic import Read
    return max(i for i, e in enumerate(problem.timeline.events) if isinstance(e.operation, Read))


def _guarded(problem, path: str, variant: str):
    """A saved network (``path`` ends with its file name in OUT/models) with -inf after the read. ``variant="cap"``
    adds the caps."""
    from stochsim.science.stochastic import Ensemble
    with open(OUT/"models"/f"{Path(path).name}.pkl", "rb") as f:
        score = pickle.load(f)
    read_cursor = _read_cursor(problem)
    caps = None
    if variant == "cap":
        d = np.load(OUT_ROOT/"switch_states"/"diag_states_timed.npz")
        ens = Ensemble(d["x"], d["t"], d["condition"], d["volume"], d["cursor"])
        v = np.asarray(score(ens, np.arange(len(ens))), dtype=float)
        live = d["cursor"] <= read_cursor
        caps = {int(k): float(v[live & (d["cursor"] == k)].max()) for k in np.unique(d["cursor"][live])}
    return GuardedScore(score, read_cursor, caps), caps


SELF = {"seeds": 3, "rounds": 4, "runs": 20, "steps": 3000, "reps": 50, "block": 10}


def _exact_logit(oracle, states):
    q = np.clip(np.asarray(oracle(states, np.arange(len(states))), dtype=float), 1e-300, 1 - 1e-16)
    return np.clip(np.log(q) - np.log1p(-q), -40, 40).astype(np.float32)


def _balance_weights(states, read_cursor: int, clip: float = 20.0) -> np.ndarray:
    """Site reweighting: inverse-frequency weights over (protocol phase = cursor, operator state O/OA/OB) cells,
    mean 1, clipped."""
    op = np.argmax(states.x[:, 0, 2:5], axis=1)  # O, OA, OB (the operator count is always 1)
    cell = np.minimum(states.cursor, read_cursor + 1)*3 + op
    counts = np.bincount(cell, minlength=cell.max() + 1)
    w = 1.0/counts[cell]
    w = np.minimum(w/np.median(w), clip)
    return (w/w.mean()).astype(np.float32)


def self_harvest(problem, oracle, guide, rng, *, seed: int, rounds: int, runs: int, steps: int, save=None,
                 harvest_with: str = "model", balance: bool = False, weight_fn=None, features=None) -> list:
    """Plain training: rounds of harvesting with the current model, exact labels and a refit on the pooled data.

        Returns per-round records, including the current model's RMSE (logit units) on the new states and on the pool.
        ``harvest_with="guide"`` harvests every round with the hand-built guide. ``balance`` turns on site reweighting,
        ``weight_fn(states, read_cursor)`` gives other loss weights, and ``features`` replaces ``ProtocolFeatures(problem)``.
    """
    from .learned_scores import ProtocolFeatures, TrainedScore, fit, harvest_states
    feats = ProtocolFeatures(problem) if features is None else features
    read_cursor = max(i for i, e in enumerate(problem.timeline.events) if type(e.operation).__name__ == "Read")
    pool_f, pool_y, pool_s, records, model = [], [], [], [], None
    for r in range(rounds + 1):
        g = guide if (model is None or harvest_with == "guide") else GuardedScore(model, read_cursor, None)
        t_harvest = time.perf_counter()
        states, reactions = harvest_states(problem, g, rng, runs=runs)
        t_harvest = time.perf_counter() - t_harvest
        f = feats(states, np.arange(len(states)))
        y = _exact_logit(oracle, states)
        rec = {"round": r, "new_states": int(len(states)), "harvest_reactions": int(reactions),
               "harvest_seconds": float(t_harvest),
               "new_cursor_counts": np.bincount(states.cursor, minlength=read_cursor + 2).tolist(),
               "new_frac_logit_above_-7": float(np.mean(y > -7))}
        if model is not None:
            err = model.logit(f) - y
            live = states.cursor <= read_cursor
            rec["rmse_new_before_refit"] = float(np.sqrt(np.mean(err[live]**2)))
            rec["max_overscore_new"] = float(np.max(err[live]))
        pool_f.append(f)
        pool_y.append(y)
        pool_s.append(states)
        F, Y = np.concatenate(pool_f), np.concatenate(pool_y)
        wt = None
        if balance or weight_fn is not None:
            from stochsim.science.stochastic import Ensemble
            S = Ensemble(np.concatenate([e.x for e in pool_s]), np.concatenate([e.t for e in pool_s]),
                         np.concatenate([e.condition for e in pool_s]), np.concatenate([e.volume for e in pool_s]),
                         np.concatenate([e.cursor for e in pool_s]))
            wt = _balance_weights(S, read_cursor) if weight_fn is None else weight_fn(S, read_cursor)
            rec["balance_max_weight"] = float(wt.max())
        weights, mean, scale, seconds = fit(F, Y, loss="logit_mse", steps=steps, seed=seed, weight=wt)
        model = TrainedScore(feats, weights, mean, scale, cost={"states": int(len(F)), "round": r})
        rec.update({"pool": int(len(F)), "train_seconds": seconds,
                    "rmse_pool_after_refit": float(np.sqrt(np.mean((model.logit(F) - Y)**2)))})
        records.append(rec)
        print(json.dumps(rec), flush=True)
        if save is not None:
            save(r, model)
    return records


# Training sizes shared by the plain, site-reweighted and other reweighted arms (cluster_reweighting, reweighting_ablation).
ABL = {"rounds": 3, "runs": 20, "steps": 3000}
# Plain (variant name "self") and site-reweighted ("balanced") training. The same seed gives the same round-0 states.
REWEIGHT = {"seeds": (10, 11, 12), "reps": 100, "block": 10, "variants": ("self", "balanced")}
# Five more paired seeds, and site reweighting on states from the hand-built guide only ("freshbal").
REWEIGHT_MORE = {"seeds": (13, 14, 15, 16, 17), "reps": 50, "block": 10, "variants": ("self", "balanced"),
        "freshbal_seeds": (10, 11, 12)}


def _reweight_more_models() -> list[dict]:
    return ([{"seed": s, "variant": v} for v in REWEIGHT_MORE["variants"] for s in REWEIGHT_MORE["seeds"]]
            + [{"seed": s, "variant": "freshbal"} for s in REWEIGHT_MORE["freshbal_seeds"]])


def ablation_train(problem, oracle, guide, rng, *, seed: int, variant: str, save) -> list:
    """One training run with exact labels: plain (``self``), site-reweighted (``balanced``) or site-reweighted on
    states harvested by the hand-built guide in every round (``freshbal``)."""
    c = ABL
    return self_harvest(problem, oracle, guide, rng, seed=seed, rounds=c["rounds"], runs=c["runs"], steps=c["steps"],
                        save=save, harvest_with="guide" if variant == "freshbal" else "model",
                        balance=variant in ("balanced", "freshbal"))


ADV_K = (3.0, 6.0, 12.0)
GUIDE_DIAG = {"initial_n": 1000, "diag_n": 1000, "reps": 8, "block": 2}
GUIDE_AMS = {"reps": 1000, "block": 50}
HAND = {"reps": 100, "block": 10}


def _guide_error_scores() -> list[str]:
    """The 18 guides of the guide-error experiment."""
    return (["oracle"] + [f"sigma:{k}:{sg}" for k in KINDS for sg in SIGMAS] + [f"adv:{k}" for k in ADV_K]
            + [SEED_KEYS["switch_capped_network"] + ":cap", SEED_KEYS["switch_capped_network"] + ":dead"])


def _named_score(problem, oracle, name: str):
    """A guide by name: ``oracle``, ``sigma:<kind>:<sigma>``, ``adv|advneg|advsym:<k>``, ``self:<seed>:<round>``,
    ``abl:<variant>:<seed>`` (round-3 model, guarded) or ``cap:<path>:<cap|dead>``."""
    if name == "oracle":
        return oracle
    kind, *rest = name.split(":")
    if kind == "sigma":
        k, sg = rest[0], float(rest[1])
        seed = KINDS.index(k)*100 + SIGMAS.index(sg)
        return PerturbedCommittor(oracle, problem.network, problem.timeline.horizon, k, sg, seed=20261121 + seed)
    if kind in ("adv", "advneg", "advsym"):
        return PerturbedCommittor(oracle, problem.network, problem.timeline.horizon, kind, float(rest[0]),
                                  seed=20261121 + 900)
    if kind == "self":
        with open(OUT/"models"/f"self-{rest[0]}-r{rest[1]}.pkl", "rb") as f:
            model = pickle.load(f)
        return GuardedScore(model, _read_cursor(problem), None)
    if kind == "abl":
        with open(OUT/"models"/f"abl-{rest[0]}-{rest[1]}-r{ABL['rounds']}.pkl", "rb") as f:
            model = pickle.load(f)
        return GuardedScore(model, _read_cursor(problem), None)
    if kind == "cap":
        return _guarded(problem, rest[0], rest[1])[0]
    raise ValueError(name)


def tasks(stage: str) -> list[dict]:
    if stage == "hand-train":
        return [{"seed": s} for s in range(SEEDS)]
    if stage == "hand":
        return [{"score": f"regress-{s}", "reps": list(range(a, a + HAND["block"]))}
                for s in range(SEEDS) for a in range(0, HAND["reps"], HAND["block"])]
    if stage == "cov-train":
        return [{"seed": s} for s in range(SEEDS)]
    if stage == "guide-diag":
        return [{"score": n, "reps": list(range(a, a + GUIDE_DIAG["block"]))} for n in _guide_error_scores()
                for a in range(0, GUIDE_DIAG["reps"], GUIDE_DIAG["block"])]
    if stage == "guide-diag-more":
        return [{"score": n, "reps": list(range(a, a + 4))} for n in _guide_error_scores() for a in range(8, 32, 4)]
    if stage == "guide-ams":
        return [{"score": n, "reps": list(range(a, a + GUIDE_AMS["block"]))} for n in _guide_error_scores()
                for a in range(0, GUIDE_AMS["reps"], GUIDE_AMS["block"])]
    if stage == "over-rating":  # equal size, same region: under-rating and random sign against the +k runs
        return [{"score": f"{kind}:{k}", "reps": list(range(a, a + 10))} for kind in ("advneg", "advsym")
                for k in (6.0, 12.0) for a in range(0, 100, 10)]
    if stage == "plain-train":
        return [{"seed": s} for s in range(SELF["seeds"])]
    if stage == "plain":
        return [{"seed": s, "round": r, "reps": list(range(a, a + SELF["block"]))}
                for s in range(SELF["seeds"]) for r in range(SELF["rounds"] + 1)
                for a in range(0, SELF["reps"], SELF["block"])]
    if stage == "reweight-train":
        return [{"seed": s, "variant": v} for v in REWEIGHT["variants"] for s in REWEIGHT["seeds"]]
    if stage == "reweight":
        return [{"seed": s, "variant": v, "reps": list(range(a, a + REWEIGHT["block"]))} for v in REWEIGHT["variants"]
                for s in REWEIGHT["seeds"] for a in range(0, REWEIGHT["reps"], REWEIGHT["block"])]
    if stage == "reweight-more-train":
        return _reweight_more_models()
    if stage == "reweight-more":
        return [{**m, "reps": list(range(a, a + REWEIGHT_MORE["block"]))} for m in _reweight_more_models()
                for a in range(0, REWEIGHT_MORE["reps"], REWEIGHT_MORE["block"])]
    raise ValueError(stage)


def _save_to(path):
    path.parent.mkdir(parents=True, exist_ok=True)

    def save(model):
        with open(path, "wb") as f:
            pickle.dump(model, f)
    return save


def run(stage: str, index: int) -> None:
    from . import headroom
    task = tasks(stage)[index]
    built = headroom.system("r1")
    problem, oracle, truth = built["problem"], built["oracle"], built["truth"]
    (OUT/stage).mkdir(parents=True, exist_ok=True)
    rows = []
    if stage in ("reweight-train", "reweight-more-train"):
        def save_abl(r, model):
            _save_to(OUT/"models"/f"abl-{task['variant']}-{task['seed']}-r{r}.pkl")(model)
        records = ablation_train(problem, oracle, _r1_guide(problem), _rng(SEED_KEYS["switch_plain_train"], task["seed"]),
                                 seed=task["seed"], variant=task["variant"], save=save_abl)
        rows += [{**task, "truth": truth, **rec} for rec in records]
    elif stage == "plain-train":
        def save(r, model):
            _save_to(OUT/"models"/f"self-{task['seed']}-r{r}.pkl")(model)
        records = self_harvest(problem, oracle, _r1_guide(problem), _rng(SEED_KEYS["switch_plain_train"], task["seed"]),
                               seed=task["seed"], rounds=SELF["rounds"], runs=SELF["runs"], steps=SELF["steps"],
                               save=save)
        rows += [{**task, "truth": truth, **rec} for rec in records]
    elif stage in ("hand-train", "cov-train"):
        from .learned_scores import train_score
        name = f"regress-{task['seed']}"
        if stage == "hand-train":  # states harvested with the tuned hand-built guide
            score = train_score(problem, _r1_guide(problem), _rng(SEED_KEYS["switch_hand_train"], name), oracle=oracle,
                                runs=TOGGLE["runs"], steps=TOGGLE["steps"])
            path = OUT/"hand_models"/f"{name}.pkl"
        else:  # states harvested with the exact guide
            score = train_score(problem, oracle, _rng(SEED_KEYS["switch_exact_harvest_train"], task["seed"]), oracle=oracle,
                                runs=TOGGLE["runs"], steps=TOGGLE["steps"])
            path = OUT/"models"/f"regress_oh-{task['seed']}.pkl"
        _save_to(path)(score)
        rows.append({**task, "name": name, "truth": truth, **score.cost})
    elif stage in ("guide-diag", "guide-diag-more"):
        from .estimators import fixed_splitting, initial_levels
        score = _named_score(problem, oracle, task["score"])
        levels, _ = initial_levels(problem, GUIDE_DIAG["initial_n"], score, _rng(SEED_KEYS["switch_guide_levels"], task["score"]),
                                   conditional=0.2)
        for rep in task["reps"]:
            d = fixed_splitting(problem, GUIDE_DIAG["diag_n"], score, levels, _rng(SEED_KEYS["switch_guide_diag"], task["score"], rep),
                                diagnostic=oracle)
            rows.append({**task, "reps": None, "rep": rep, "truth": truth, "value": d.value,
                         "reactions": d.reactions, "mean_cv2": d.diagnostics.get("mean_cv2"),
                         "extinct": bool(d.diagnostics.get("extinct", False)), "levels": len(levels)})
    elif stage == "hand":
        with open(OUT/"hand_models"/f"{task['score']}.pkl", "rb") as f:
            score = pickle.load(f)
        for rep in task["reps"]:
            e = ams(problem, N, score, _rng(SEED_KEYS["switch_hand_eval"], task["score"], "ams", rep), kill=0.05)
            rows.append({**task, "reps": None, "rep": rep, "truth": truth, "value": e.value,
                         "reactions": e.reactions, "seconds": e.seconds})
    else:
        if stage == "guide-ams":
            score = _named_score(problem, oracle, task["score"])
            key = (SEED_KEYS["switch_guide_ams"], task["score"])
        elif stage == "over-rating":
            score = _named_score(problem, oracle, task["score"])
            key = (SEED_KEYS["switch_over_rating"], task["score"])
        elif stage in ("reweight", "reweight-more"):
            score = _named_score(problem, oracle, f"abl:{task['variant']}:{task['seed']}")
            key = (SEED_KEYS["switch_reweight_eval"], task["variant"], task["seed"])
        else:  # plain
            score = _named_score(problem, oracle, f"self:{task['seed']}:{task['round']}")
            key = (SEED_KEYS["switch_plain_eval"], task["seed"], task["round"])
        for rep in task["reps"]:
            e = ams(problem, N, score, _rng(SEED_KEYS["switch_learned_eval"], *key, rep), kill=0.05)
            rows.append({**task, "reps": None, "rep": rep, "truth": truth, "value": e.value,
                         "reactions": e.reactions, "seconds": e.seconds})
    with open(OUT/stage/f"{index:05d}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def analyze(stage: str) -> dict:
    """Per guide or model: estimate / p over the runs, zeros, share within a factor 2, relative MSE and cost."""
    rows = [json.loads(line) for p in sorted((OUT/stage).glob("*.jsonl")) for line in p.read_text().splitlines()]
    groups: dict = {}
    for r in rows:
        k = (r["score"] if stage in ("guide-diag", "guide-diag-more", "guide-ams", "over-rating", "hand") else
             f"r{r['round']}/seed{r['seed']}" if stage == "plain" else f"{r['variant']}/seed{r['seed']}")
        groups.setdefault(k, []).append(r)
    out = {}
    for k, rs in sorted(groups.items()):
        v = np.array([r["value"] for r in rs])/rs[0]["truth"]
        rx = np.mean([r["reactions"] for r in rs])
        rel_mse = float(np.mean((v - 1)**2))
        out[k] = {"reps": len(v), "mean_over_p": float(v.mean()), "se_over_p": float(v.std(ddof=1)/np.sqrt(len(v))),
                  "zeros": float(np.mean(v == 0)), "within_2x": float(np.mean((v > .5) & (v < 2))),
                  "rel_mse": rel_mse, "efficiency": rel_mse*rx, "mean_reactions": float(rx)}
        cv2 = [r["mean_cv2"] for r in rs if r.get("mean_cv2") is not None and np.isfinite(r["mean_cv2"])]
        if stage in ("guide-diag", "guide-diag-more"):
            out[k].update({"mean_cv2": float(np.mean(cv2)) if cv2 else None, "cv2_n": len(cv2),
                           "predicted_1_plus_2cv2": float(1 + 2*np.mean(cv2)) if cv2 else None,
                           "levels": rs[0]["levels"], "extinct": float(np.mean([r["extinct"] for r in rs]))})
    return out


def _bootstrap_ratio(v: np.ndarray, n: int, logp: float, rng, draws: int = 2000) -> tuple[float, float, float]:
    """Measured n Var/p^2/(-log p) (v = estimates/p), with a percentile bootstrap 90% interval."""
    f = lambda a: n*np.mean((a - 1)**2)/(-logp)
    boots = [f(v[rng.integers(0, len(v), len(v))]) for _ in range(draws)]
    return f(v), float(np.quantile(boots, 0.05)), float(np.quantile(boots, 0.95))


def guide_error_report() -> dict:
    """Join the <CV^2> diagnostics with the AMS runs. Compare <CV^2> with L2 error and Spearman correlation as predictors."""
    from scipy.stats import spearmanr
    from stochsim.science.stochastic import Ensemble
    from . import headroom
    built = headroom.system("r1")
    problem, oracle, truth = built["problem"], built["oracle"], built["truth"]
    rows = lambda st: [json.loads(l) for p in sorted((OUT/st).glob("*.jsonl")) for l in p.read_text().splitlines()]
    diag = rows("guide-diag") + rows("guide-diag-more")
    ams_rows = rows("guide-ams")
    d = np.load(OUT_ROOT/"switch_states"/"diag_states_oracle.npz")
    ens = Ensemble(d["x"], d["t"], d["condition"], d["volume"], d["cursor"])
    q_all = d["q"]
    ok = q_all > 0
    lq = np.log(q_all[ok])
    rng = np.random.default_rng(0)
    out = {}
    for name in _guide_error_scores():
        cv2 = np.array([r["mean_cv2"] for r in diag if r["score"] == name and r.get("mean_cv2") is not None
                        and np.isfinite(r["mean_cv2"])])
        v = np.array([r["value"] for r in ams_rows if r["score"] == name])/truth
        if len(v) == 0:
            continue
        ratio, lo, hi = _bootstrap_ratio(v, N, np.log(truth), rng)
        s = np.asarray(_named_score(problem, oracle, name)(ens, np.arange(len(ens))), dtype=float)[ok]
        if name == "oracle":  # CommittorScore returns q itself, not log q
            s = np.log(np.maximum(s, 1e-300))
        finite = s > -1e299
        resid = s[finite] - lq[finite]
        out[name] = {"ams_reps": int(len(v)), "measured_ratio": ratio, "measured_ci90": [lo, hi],
                     "zeros": float(np.mean(v == 0)), "within_2x": float(np.mean((v > .5) & (v < 2))),
                     "mean_cv2": float(cv2.mean()) if len(cv2) else None,
                     "cv2_se": float(cv2.std(ddof=1)/np.sqrt(len(cv2))) if len(cv2) > 1 else None,
                     "cv2_reps": int(len(cv2)),
                     "predicted_ratio": float(1 + 2*cv2.mean()) if len(cv2) else None,
                     "l2_logq_offset_free": float(np.sqrt(np.mean((resid - resid.mean())**2))),
                     "spearman_logq": float(spearmanr(s, lq).statistic)}
    names = [k for k, v in out.items() if v["predicted_ratio"] is not None]
    meas = [out[k]["measured_ratio"] for k in names]
    summary = {"n_scores": len(names),
               "spearman(predicted, measured)": float(spearmanr([out[k]["predicted_ratio"] for k in names], meas).statistic),
               "spearman(L2, measured)": float(spearmanr([out[k]["l2_logq_offset_free"] for k in names], meas).statistic),
               "spearman(-rank corr, measured)": float(spearmanr([-out[k]["spearman_logq"] for k in names], meas).statistic)}
    result = {"summary": summary, "scores": out, "truth": truth, "n": N}
    (OUT/"guide_errors.json").write_text(json.dumps(result, indent=1))
    return result


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Learned guides and guide errors on the genetic switch.")
    ap.add_argument("command", choices=("tasks", "run", "analyze"))
    ap.add_argument("stage")
    ap.add_argument("index", nargs="?", type=int)
    a = ap.parse_args(argv)
    if a.command == "tasks":
        print(len(tasks(a.stage)))
    elif a.command == "run":
        run(a.stage, a.index)
    elif a.stage == "guide-report":
        print(json.dumps(guide_error_report(), indent=1))
    else:
        print(json.dumps(analyze(a.stage), indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
