"""Exact-label guides on the gated diffusion (``gated_diffusion``) and the overlap diagnostic of Fig. 4.

Supports Section 4.3 (two failure modes, Fig. 4) and the gated-diffusion rows of Section 4.4. A guide is a 2-layer
tanh MLP on (x, y, t/T, time left to each protocol event / T), fitted to the exact logit of q on states harvested by
AMS (round 0 guided by x, rounds 1-3 by the current model). Arms, 3 seeds each: ``plain`` (plain training),
``kbal`` (cluster reweighting) and ``orc`` (fitted once on states visited with the exact guide, a control).
``Transplant`` guides use the exact log committor everywhere except the window phase.

Overlap diagnostic (``hdiag``, Fig. 4): the fraction of (decisive state, path) pairs in which the decisive state
has a guide value no higher than the path's pre-gate running maximum. ``Dpath`` is the matching margin deficit in nats.
The variant comes from ``GATED_VARIANT`` (``base`` or ``preload``) and each writes to
``$RARE_EVENTS_OUT/gated_diffusion_<variant>``.

Steps (``python -m studies.rare_events.gated_diffusion_learned {tasks,run,analyze} STEP [INDEX]`` or
``... {summary,summary-heldout}``):
``ref`` (1 task), ``train`` (6), ``ctl-train`` (3), ``diag`` (1: per-region errors and the margin D of the final
models), ``eval`` (exact guide, x, 9 models and 3 transplants x 50 runs), ``heldout`` (earlier-round models x 50
runs), ``hdiag`` and ``hdiag2`` (1 each: Dpath and overlap, same paths and key). ``summary`` summarizes the final-round
models. ``summary-heldout`` prints the overlap summary saved as results/gated_diffusion/overlap_<variant>.json.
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

from . import diffusion_core, gated_diffusion, four_well
from .four_well_learned import exact_logit
from stochsim.streams import derive_seed
from studies.rare_events.common import SEED_KEYS

VARIANT = os.environ.get("GATED_VARIANT", "base")
if VARIANT not in ("base", "preload"):
    raise ValueError(f"GATED_VARIANT must be base or preload, not {VARIANT!r}")
PRELOAD = VARIANT == "preload"
OUT = Path(os.environ.get("RARE_EVENTS_OUT", "output"))/f"gated_diffusion_{VARIANT}"
MODEL = gated_diffusion.chosen_model(preload=PRELOAD)
ARMS, SEEDS, ROUNDS = ("plain", "kbal"), (0, 1, 2), 3
HARVEST = dict(runs=20, n=100, kill=0.1, keep=0.002, cap=60_000)
STEPS, REPS, BLOCK, N_EVAL, K_CLUSTERS = 3000, 50, 10, 200, 8
ROOT = 20261128
CTL_STATES = 4*HARVEST["cap"]  # the size of a round-3 self-harvest pool


def _rng(*key) -> np.random.Generator:
    return np.random.default_rng(derive_seed(ROOT, SEED_KEYS["gated_learned_prefix"] + VARIANT, *key))


def reference() -> dict:
    return gated_diffusion.reference(PRELOAD)  # cached in $RARE_EVENTS_OUT/gated_diffusion/reference[_preload].pkl


def features(x, y, t) -> np.ndarray:
    return gated_diffusion.features(MODEL, x, y, t)


def phase(t) -> np.ndarray:
    return gated_diffusion.phase_index(MODEL, t)


def bottleneck(S: np.ndarray) -> np.ndarray:
    return gated_diffusion.bottleneck(MODEL, S)


def regions(S: np.ndarray) -> dict:
    x, y, t = S.T
    out = {name: gated_diffusion.region(MODEL, name, x, y, t) for name in gated_diffusion.REGIONS}
    out["control"] = gated_diffusion.region(MODEL, "control", x, y, t, control_j=gated_diffusion.CONTROL_J)
    return out


@dataclass
class MLPScore:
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
    """Inverse frequency over (protocol phase, k-means cluster of standardized (x, y)), divided by the median,
    clipped and scaled to mean 1."""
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


def train(arm: str, seed: int, log=print, *, weight_fn=None, feature_fn=None, score_cls=None) -> list:
    """Train one arm and seed on its own harvested states. The keyword hooks are used by ``reweighting_ablation`` and
    default to plain training: ``weight_fn(P, seed)`` gives loss weights, ``feature_fn(x, y, t)`` replaces ``features``,
    and ``score_cls(weights, mean, scale)`` replaces ``MLPScore`` (it must compute the same features when called)."""
    from .learned_scores import fit
    feats = features if feature_fn is None else feature_fn
    make = MLPScore if score_cls is None else score_cls
    q = reference()["committor"]
    rng = _rng("train", arm, seed)
    pool, records, model = [], [], None
    for r in range(ROUNDS + 1):
        guide = diffusion_core.x_score if model is None else model
        t0 = time.perf_counter()
        S, steps = harvest(guide, rng)
        y_new = exact_logit(q, S[:, 0], S[:, 1], S[:, 2])
        bn = bottleneck(S)
        rec = {"arm": arm, "seed": seed, "round": r, "new_states": int(len(S)), "harvest_steps": int(steps),
               "harvest_seconds": time.perf_counter() - t0, "new_bottleneck": int(bn.sum()),
               "new_frac_bottleneck": float(bn.mean()),
               "new_frac_window": float(np.mean(phase(S[:, 2]) == MODEL.window_phase))}
        if model is not None:
            err = model.logit_f(feats(*S.T)) - y_new
            rec["rmse_new_before_refit"] = float(np.sqrt(np.mean(err**2)))
            rec["median_err_new_bottleneck"] = float(np.median(err[bn])) if bn.any() else None
        pool.append(S)
        P = np.concatenate(pool)
        F, Y = feats(*P.T), exact_logit(q, P[:, 0], P[:, 1], P[:, 2])
        wt = kbal_weights(P, seed) if arm == "kbal" else weight_fn(P, seed) if weight_fn is not None else None
        weights, mean, scale, sec = fit(F, Y, loss="logit_mse", steps=STEPS, seed=seed, weight=wt)
        model = make(weights, mean, scale)
        bp = bottleneck(P)
        rec.update(pool=int(len(P)), pool_bottleneck=int(bp.sum()), train_seconds=sec,
                   rmse_pool=float(np.sqrt(np.mean((model.logit_f(F) - Y)**2))),
                   max_weight=float(wt.max()) if wt is not None else None,
                   bottleneck_weight_share=float(wt[bp].sum()/wt.sum()) if wt is not None else float(bp.mean()))
        records.append(rec)
        log(json.dumps(rec))
        path = OUT/"models"/f"{arm}-{seed}-r{r}.pkl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(model, f)
    return records


def oracle_states(runs: int = 10, keep: float = 0.01, key: tuple = ("oracle-states",)) -> np.ndarray:
    h = _Harvest(reference()["committor"], _rng(*key), keep, 10**8)
    for _ in range(runs):
        four_well.ams(MODEL, HARVEST["n"], h, h.rng, kill=HARVEST["kill"])
    return np.concatenate(h.rows)


def train_ctl(seed: int, log=print) -> list:
    """Control: the same MLP fitted once with exact labels on states visited with the exact guide (as many as a
    round-3 pool)."""
    from .learned_scores import fit
    q = reference()["committor"]
    S = oracle_states(runs=40, key=("ctl-states", seed))
    S = S[_rng("ctl-sub", seed).permutation(len(S))[:CTL_STATES]]
    F, Y = features(*S.T), exact_logit(q, *S.T)
    weights, mean, scale, sec = fit(F, Y, loss="logit_mse", steps=STEPS, seed=seed)
    model = MLPScore(weights, mean, scale)
    rec = {"arm": "orc", "seed": seed, "round": ROUNDS, "pool": int(len(S)), "pool_bottleneck": int(bottleneck(S).sum()),
           "train_seconds": sec, "rmse_pool": float(np.sqrt(np.mean((model.logit_f(F) - Y)**2)))}
    log(json.dumps(rec))
    path = OUT/"models"/f"orc-{seed}-r{ROUNDS}.pkl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)
    return [rec]


def _score(name: str):
    if name.startswith("tx-"):
        return Transplant(_score(name[3:]))
    if name == "oracle":
        return reference()["committor"]
    if name == "x":
        return diffusion_core.x_score
    parts = name.split("-")
    arm, seed = parts[0], parts[1]
    rnd = parts[2] if len(parts) > 2 else f"r{ROUNDS}"
    with open(OUT/"models"/f"{arm}-{seed}-{rnd}.pkl", "rb") as f:
        return pickle.load(f)


MODELS = tuple(f"{a}-{s}" for a in (*ARMS, "orc") for s in SEEDS)
DECISIVE_LOGQ = -12.5   # the decisive part of R is its up-slope, exact log q > -12.5 (above x_lo's value)


def _margin(v: np.ndarray, reg: dict) -> float:
    """Median guide value of the decisive R states minus the 95th percentile of the pre-gate (waiting) states."""
    return float(np.median(v[reg["R_dec"]]) - np.percentile(v[reg["pre_gate"]], 95))


def diag() -> dict:
    """Per-region median (model - exact) logit on states visited with the exact guide, and the gate margin deficit
    D = exact margin - model margin, for every round-3 model."""
    q = reference()["committor"]
    S = oracle_states(key=("diag-states",))
    y = exact_logit(q, *S.T)
    reg = regions(S)
    reg["R_dec"] = reg["R"] & (np.asarray(q.log(*S.T), float).ravel() > DECISIVE_LOGQ)
    exact_margin = _margin(y, reg)
    out = {"states": int(len(S)), "share": {k: float(m.mean()) for k, m in reg.items()},
           "median_exact": {k: float(np.median(y[m])) if m.any() else None for k, m in reg.items()},
           "exact_margin": exact_margin, "models": {}}
    for name in MODELS:
        v = _score(name).logit_f(features(*S.T))
        d = {k: float(np.median(v[m] - y[m])) if m.any() else None for k, m in reg.items()}
        d["p10:R"] = float(np.percentile((v - y)[reg["R"]], 10))
        d["model_margin"] = _margin(v, reg)
        d["D"] = exact_margin - d["model_margin"]
        out["models"][name] = d
    return out


@dataclass
class Transplant:
    """Exact log-committor everywhere except the window phase, where the model's logit is used (q < e^-6 there,
    so logit and log q agree to < 0.003 nats). Tests whether the model's gate-phase error alone degrades AMS."""
    model: MLPScore

    def __call__(self, x, y, t):
        x, y, t = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float), np.asarray(t, float))
        v = np.array(reference()["committor"](x, y, t), dtype=float)
        w = phase(t) == MODEL.window_phase
        if w.any():
            v[w] = self.model(x[w], y[w], t[w])
        return v


HELDOUT = tuple(f"{a}-{s}-r{r}" for a in ARMS for s in SEEDS for r in range(ROUNDS))   # earlier rounds 0-2
H_PATHS, H_STEPS = 4000, 1200
OVERLAP_THRESHOLD = 0.05   # set from the final-round models, then tested on the earlier-round (held-out) ones


def hdiag(names=None) -> dict:
    """Path-wise gate deficit Dpath = Mpath(exact) - Mpath(model) and the overlap (see ``stats``). Mpath is the median
    guide value on R_dec minus the 95th percentile, over fresh unbiased paths, of the running max over pre-gate steps
    [0, g1). Computed for the earlier-round and the final-round models."""
    q = reference()["committor"]
    S = oracle_states(key=("diag-states",))
    reg = regions(S)
    R_dec = reg["R"] & (np.asarray(q.log(*S.T), float).ravel() > DECISIVE_LOGQ)
    rng = _rng("hdiag-paths")
    M, N, K = MODEL, H_PATHS, H_STEPS
    traj = four_well.simulate(M, np.tile(M.x0, (N, 1)), np.zeros(N, dtype=np.int64),
                              rng.standard_normal((N, M.steps, 2)))[:, :K + 1]
    t = np.broadcast_to(np.arange(K + 1)*M.dt, (N, K + 1))
    g1 = int(round(M.gate[0]/M.dt))

    def stats(score, v_R):
        """Mpath (margin in nats) and overlap: the fraction of (R_dec state, path) pairs where the state's value is
        <= the path's pre-gate running max."""
        pre = np.concatenate([np.asarray(score(traj[i:i+250, :g1, 0], traj[i:i+250, :g1, 1], t[i:i+250, :g1]), float)
                              .max(1) for i in range(0, N, 250)])
        pre_sorted = np.sort(pre)
        overlap = float(np.mean(1.0 - np.searchsorted(pre_sorted, v_R, side="left")/N))
        return float(np.median(v_R) - np.percentile(pre, 95)), overlap

    m_exact, o_exact = stats(q, exact_logit(q, *S[R_dec].T))
    out = {"paths": N, "g1": g1, "R_dec_states": int(R_dec.sum()), "Mpath_exact": m_exact, "overlap_exact": o_exact,
           "models": {}}
    for name in ((*HELDOUT, *MODELS) if names is None else names):
        sc = _score(name)
        # call the guide directly so other guide classes can use their own features
        m, o = stats(sc, np.asarray(sc(*S[R_dec].T), float))
        out["models"][name] = {"Mpath": m, "Dpath": m_exact - m, "overlap": o}
    return out


def tasks(stage: str) -> list[dict]:
    if stage in ("ref", "diag", "hdiag", "hdiag2"):
        return [{}]
    if stage == "train":
        return [{"arm": a, "seed": s} for a in ARMS for s in SEEDS]
    if stage == "ctl-train":
        return [{"seed": s} for s in SEEDS]
    if stage == "eval":
        names = ["oracle", "x", *MODELS, *(f"tx-plain-{s}" for s in SEEDS)]
        return [{"score": n, "reps": list(range(b, b + BLOCK))} for n in names for b in range(0, REPS, BLOCK)]
    if stage == "heldout":
        return [{"score": n, "reps": list(range(b, b + BLOCK))} for n in HELDOUT for b in range(0, REPS, BLOCK)]
    raise ValueError(stage)


def run(stage: str, index: int) -> None:
    task = tasks(stage)[index]
    if stage == "ref":
        r = reference()
        rows = [{"variant": VARIANT, "p": r["p"], **{k: v for k, v in r.items() if isinstance(v, (int, float, str))}}]
    elif stage == "train":
        rows = train(task["arm"], task["seed"])
    elif stage == "ctl-train":
        rows = train_ctl(task["seed"])
    elif stage == "diag":
        rows = [diag()]
    elif stage in ("hdiag", "hdiag2"):     # hdiag2 = hdiag with the overlap recorded (same paths, same key)
        rows = [hdiag()]
    else:
        p = reference()["p"]
        score = _score(task["score"])
        rows = []
        for rep in task["reps"]:
            key = ("eval",) if stage == "eval" else (stage,)
            e = four_well.ams(MODEL, N_EVAL, score, _rng(*key, task["score"], rep), kill=0.05)
            rows.append({"score": task["score"], "rep": rep, "p": p, "value": e.value, "steps": e.steps,
                         "seconds": e.seconds})
    (OUT/stage).mkdir(parents=True, exist_ok=True)
    with open(OUT/stage/f"{index:05d}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")


def analyze(stage: str = "eval") -> dict:
    rows = [json.loads(l) for p in sorted((OUT/stage).glob("*.jsonl")) for l in p.read_text().splitlines()]
    groups: dict = {}
    for r in rows:
        groups.setdefault(r["score"], []).append(r)
    out = {}
    for name, rs in sorted(groups.items()):
        rs = sorted(rs, key=lambda r: r["rep"])
        v = np.array([r["value"] for r in rs])/rs[0]["p"]
        out[name] = {"reps": len(v), "within_2x": float(np.mean((v > .5) & (v < 2))), "zeros": float(np.mean(v == 0)),
                     "median": float(np.median(v)), "mean": float(v.mean()), "values": v.tolist()}
    return out


D_THRESHOLD = 3.5      # nats: threshold on the margin deficit D
LOG_FLOOR = np.log(1e-3)   # zeros and tiny estimates enter sd of log at 1e-3 * p


def _sd_log(values) -> float:
    v = np.asarray(values, float)
    return float(np.std(np.maximum(np.log(np.maximum(v, 1e-300)), LOG_FLOOR)))


def summary() -> dict:
    """Summary of the final-round models for this variant: degradation, margin deficit D, transplants."""
    ev = analyze("eval")
    dg = json.loads((OUT/"diag"/"00000.jsonl").read_text().splitlines()[0])
    tr = [json.loads(l) for p in sorted((OUT/"train").glob("*.jsonl")) for l in p.read_text().splitlines()]
    o = ev["oracle"]
    sd_o = _sd_log(o["values"])
    summ = {k: {"within_2x": v["within_2x"], "zeros": v["zeros"], "median": v["median"], "mean": v["mean"],
                "sd_log": _sd_log(v["values"])} for k, v in ev.items()}

    def degraded(k):
        e = summ[k]
        return bool(e["sd_log"] >= 2*sd_o or e["within_2x"] <= o["within_2x"] - 0.15)

    def starved(k):
        e = summ[k]
        return bool(e["median"] <= 0.5 and e["within_2x"] <= o["within_2x"] - 0.15)

    D = {k: v["D"] for k, v in dg["models"].items()}
    deg = {k: degraded(k) for k in MODELS}
    crossed = {k: bool(D[k] >= D_THRESHOLD) for k in MODELS}
    agree = [deg[k] == crossed[k] for k in MODELS]
    plain = [f"plain-{s}" for s in SEEDS]
    reproduced = sum(crossed[k] and deg[k] for k in plain) >= 2
    kb = [f"kbal-{s}" for s in SEEDS]
    tx = {s: degraded(f"tx-plain-{s}") for s in SEEDS if f"tx-plain-{s}" in summ}
    visited = {}
    for r in tr:
        key = f"{r['arm']}-{r['seed']}"
        visited.setdefault(key, {})[r["round"]] = r["new_bottleneck"]
    return {
        "variant": VARIANT, "oracle_sd_log": sd_o, "summary": summ, "D": D, "D_threshold": D_THRESHOLD,
        "degraded": deg, "starved": {k: starved(k) for k in MODELS}, "crossed": crossed,
        # how often "degraded" matches D >= 3.5, and whether models fall on both sides
        "threshold_accuracy": float(np.mean(agree)),
        "threshold_tested_both_sides": bool(any(crossed.values()) and not all(crossed.values())),
        # plain training has D >= 3.5 and is degraded on >= 2 of 3 seeds
        "plain_reproduced": reproduced,
        # compare with the control trained on states visited with the exact guide
        "orc_crossed": sum(crossed[f"orc-{s}"] for s in SEEDS), "plain_minus_orc_D":
            float(np.mean([D[f"plain-{s}"] for s in SEEDS]) - np.mean([D[f"orc-{s}"] for s in SEEDS])),
        "resolution_control_needed": sum(crossed[f"orc-{s}"] for s in SEEDS) >= 2,
        # cluster reweighting avoids the failure on >= 2 of 3 seeds (only if plain training fails)
        "kbal_repairs": (sum((not crossed[k]) and (not deg[k]) for k in kb) >= 2) if reproduced else None,
        # whether the gate-phase error alone gives each plain model's degradation status
        "transplant_matches": {s: tx[s] == deg[f"plain-{s}"] for s in tx},
        "transplant_majority": sum(tx[s] == deg[f"plain-{s}"] for s in tx) >= 2 if tx else None,
        "R_states_per_round": visited, "median_exact": dg["median_exact"], "share": dg["share"],
        "exact_margin": dg["exact_margin"],
    }


def summary_heldout() -> dict:
    """Overlap summary on the earlier-round (held-out) models: AMS degradation against the exact guide, compared with
    Dpath >= 3.5 (``crossed``) and with overlap >= OVERLAP_THRESHOLD (``crossed2``). Saved as
    results/gated_diffusion/overlap_<variant>.json."""
    ev, hv = analyze("eval"), analyze("heldout")
    hd = json.loads((OUT/"hdiag"/"00000.jsonl").read_text().splitlines()[0])["models"]
    h2 = json.loads((OUT/"hdiag2"/"00000.jsonl").read_text().splitlines()[0])["models"]
    o = ev["oracle"]
    sd_o = _sd_log(o["values"])
    out = {}
    for k in HELDOUT:
        e = hv[k]
        sd = _sd_log(e["values"])
        deg = bool(sd >= 2*sd_o or e["within_2x"] <= o["within_2x"] - 0.15)
        out[k] = {"within_2x": e["within_2x"], "median": e["median"], "sd_log": sd, "sd_ratio": sd/sd_o,
                  "degraded": deg, "Dpath": hd[k]["Dpath"], "crossed": bool(hd[k]["Dpath"] >= D_THRESHOLD),
                  "overlap": h2[k]["overlap"], "Dpath_rerun": h2[k]["Dpath"],
                  "crossed2": bool(h2[k]["overlap"] >= OVERLAP_THRESHOLD)}
    agree = [v["degraded"] == v["crossed"] for v in out.values()]
    n_cross = sum(v["crossed"] for v in out.values())
    agree2 = [v["degraded"] == v["crossed2"] for v in out.values()]
    n_cross2 = sum(v["crossed2"] for v in out.values())
    D = np.array([v["Dpath"] for v in out.values()])
    deg = np.array([v["degraded"] for v in out.values()])
    ratio = np.array([v["sd_ratio"] for v in out.values()])
    auc = None
    if deg.any() and (~deg).any():
        a, b = D[deg], D[~deg]
        auc = float(np.mean((a[:, None] > b[None, :]) + 0.5*(a[:, None] == b[None, :])))
    from scipy.stats import spearmanr
    return {"variant": VARIANT, "oracle_within_2x": o["within_2x"], "oracle_sd_log": sd_o, "models": out,
            "overlap_accuracy_final_round_threshold": float(np.mean(agree)),
            "overlap_tested_both_sides": bool(2 <= n_cross <= len(out) - 2),
            "n_crossed": int(n_cross), "n_degraded": int(deg.sum()), "AUC": auc,
            "spearman_D_sdratio": float(spearmanr(D, ratio)[0]),
            "overlap_accuracy": float(np.mean(agree2)),
            "overlap_accuracy_tested_both_sides": bool(2 <= n_cross2 <= len(out) - 2), "n_crossed2": int(n_cross2),
            "spearman_overlap_sdratio": float(spearmanr([v["overlap"] for v in out.values()], ratio)[0]),
            "final_round_models": {k: v for k, v in hd.items() if k not in HELDOUT}}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("tasks", "run", "analyze", "summary", "summary-heldout"))
    ap.add_argument("stage", metavar="STEP", nargs="?", help="needed by tasks, run and analyze")
    ap.add_argument("index", nargs="?", type=int)
    a = ap.parse_args(argv)
    if a.command in ("tasks", "run", "analyze") and a.stage is None:
        ap.error(f"{a.command} needs STEP")
    if a.command == "tasks":
        print(len(tasks(a.stage)))
    elif a.command == "run":
        run(a.stage, a.index)
    elif a.command == "summary":
        print(json.dumps(summary(), indent=1))
    elif a.command == "summary-heldout":
        print(json.dumps(summary_heldout(), indent=1))
    else:
        res = analyze(a.stage)
        print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "values"} for k, v in res.items()}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
