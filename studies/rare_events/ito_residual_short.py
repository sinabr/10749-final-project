"""Short segments: the Ito residual loss on the data of ``ito_residual_restarts``, cut into short windows.

Supports Section 4.5 (label-free training, Fig. 5). The saved summaries are
results/gated_diffusion/label_free/ito_short_segments_{base,preload}.json (``summary``).

Uses the same harvest and random keys as ``ito_residual_restarts``, so round 0 has the same data. Every 100-step
segment is cut into windows of ``L_SHORT`` = 5 steps (a window that reaches the horizon ends at the simulated
outcome), all with weight 1. The residual of ``ito_residual`` is used with eps = 1e-2 (``short_eps2``) or 1e-8
(``short_eps8``). Minibatches hold ``BATCH_STEPS`` = 10,000 steps, as in ``ito_residual_restarts``, and the other
optimizer settings are those of ``ito_residual``. No exact committor value is used in training.

Steps (``python -m studies.rare_events.ito_residual_short {tasks,run,analyze,summary} STEP [INDEX]``, per ``GATED_VARIANT``.
Rows go to $RARE_EVENTS_OUT/ito_residual_short/<variant>/<step> and models to .../models/<arm>-<seed>-r<round>.pkl.)
- ``check``: 1 task. Mean residual at the exact committor on gate and horizon-ending windows for
  L in {2, 5, 100} and eps in {1e-2, 1e-8}, and the one-step terminal example.
- ``train``: 6 tasks = 2 arms x 3 seeds, rounds 0-ROUNDS (round 0 guided by the hand-built guide x, then by the model).
- ``eval``: AMS n = 200, 5% removed per step, 50 runs per guide in blocks of 25: the exact guide and the 6 models.
- ``diag``: the overlap and Dpath of ``gated_diffusion_learned.hdiag`` for the 6 final models.
``summary`` prints the per-variant summary (degraded counts and per-model table).
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

from . import ito_residual_restarts as anc
from . import ito_residual as ito
from .ito_residual import Segments
from studies.rare_events.common import SEED_KEYS

ARMS = ("short_eps2", "short_eps8")
EPS = {"short_eps2": 1e-2, "short_eps8": 1e-8}
SEEDS = (0, 1, 2)
KEY = SEED_KEYS["ito_short"]                 # evaluation key
HARVEST_KEY = SEED_KEYS["ito_restarts"]           # harvest keys of ito_residual_restarts (same round-0 data)
L_SHORT = 5
BATCH_STEPS = ito.BATCH*ito.L_SEG     # 10,000 steps per minibatch (100 segments x 100 steps)
ROUNDS = 3
REPS, N_EVAL, KILL_EVAL = ito.REPS, ito.N_EVAL, ito.KILL_EVAL
BLOCK = 25
RMSE_SAMPLE = 50_000                # window starts sampled for the reported logit RMSE


def _sd():
    return ito._sd()


def out_dir() -> Path:
    return Path(os.environ.get("RARE_EVENTS_OUT", "output"))/"ito_residual_short"/_sd().VARIANT


@contextlib.contextmanager
def seg_len(L: int):
    """Temporarily set ``ito_residual.L_SEG``, the padded window length read by ``residual_terms``."""
    saved = ito.L_SEG
    ito.L_SEG = int(L)
    try:
        yield
    finally:
        ito.L_SEG = saved


def residual(model, f, gf, seg: Segments, eps: float, fbar=None):
    """``ito_residual.residual_terms`` on windows padded to ``seg.inc.shape[1]`` steps."""
    with seg_len(seg.inc.shape[1]):
        return ito.residual_terms(model, f, gf, seg, eps=eps, fbar=fbar)


# Cutting segments into windows.

def tile(seg: Segments, L: int = L_SHORT) -> Segments:
    """Cut every segment into consecutive windows of L steps. The last window may be shorter.

    A window that ends where a horizon-ending segment ends carries its outcome. Other windows have hit NaN.
    All weights are 1."""
    if len(seg) == 0:
        return Segments(np.zeros((0, L + 1, 2)), np.zeros((0, L, 2)), np.zeros(0, np.int64), np.zeros(0, np.int64),
                        np.zeros(0), np.zeros(0))
    Lp = seg.inc.shape[1]
    n_win = (seg.length + L - 1)//L
    i = np.repeat(np.arange(len(seg)), n_win)
    o = (np.arange(int(n_win.sum())) - np.repeat(np.cumsum(n_win) - n_win, n_win))*L
    length = np.minimum(L, seg.length[i] - o)
    # Pad by L steps (last state repeated, zero noise) so windows near the end can be read whole.
    Xp = np.concatenate([seg.X, np.repeat(seg.X[:, -1:], L, axis=1)], axis=1)
    Ip = np.concatenate([seg.inc, np.zeros((len(seg), L, 2))], axis=1)
    X = Xp[i[:, None], o[:, None] + np.arange(L + 1)[None, :]]
    inc = Ip[i[:, None], o[:, None] + np.arange(L)[None, :]]
    # Beyond a window's length, repeat its end state and zero the noise.
    k = np.arange(L + 1)[None, :]
    X = np.where((k > length[:, None])[..., None], X[np.arange(len(i)), length][:, None, :], X)
    inc = np.where((np.arange(L)[None, :] >= length[:, None])[..., None], 0.0, inc)
    ends = o + length == seg.length[i]
    hit = np.where(ends, seg.hit[i], np.nan)
    assert Lp >= 1
    return Segments(X, inc, seg.start[i] + o, length.astype(np.int64), hit, np.ones(len(i)))


# Training.

def _batch_loss(model, net, mean, scale, seg: Segments, eps: float, create_graph: bool):
    """``ito_residual._batch_loss`` for windows of any padded length and a given eps."""
    import torch
    from .ito_residual import torch_features
    L = seg.inc.shape[1]
    steps = np.minimum(seg.start[:, None] + np.arange(L + 1)[None, :], model.steps)
    X = torch.tensor(seg.X, dtype=torch.float32, requires_grad=True)
    F = (torch_features(model, X, steps) - mean)/scale
    z = net(F).squeeze(-1)
    gz = torch.autograd.grad(z.sum(), X, create_graph=create_graph)[0]
    z64 = z.double()
    f, fbar = torch.sigmoid(z64), torch.sigmoid(-z64)
    gf = (f*fbar)[..., None]*gz.double()
    return residual(model, f, gf, seg, eps, fbar=fbar)


def fit(seg: Segments, w: np.ndarray, eps: float, seed: int, log=None, max_epochs: int = ito.MAX_EPOCHS) -> tuple:
    """``ito_residual.fit_ito`` with minibatches of BATCH_STEPS steps and the given eps.

    Adam, minibatches drawn with probability proportional to ``w``, early stopping on the weighted validation loss."""
    import torch
    sd = _sd()
    model = sd.MODEL
    L = seg.inc.shape[1]
    batch = max(1, BATCH_STEPS//L)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(seg))
    n_val = max(1, int(ito.VAL_FRAC*len(seg)))
    val, tr = perm[:n_val], perm[n_val:]
    # Feature normalization on the window starts.
    s_idx = tr[rng.permutation(len(tr))[:200_000]]
    Fnp = sd.features(seg.X[s_idx, 0, 0], seg.X[s_idx, 0, 1], np.minimum(seg.start[s_idx], model.steps)*model.dt)
    mean_np, scale_np = Fnp.mean(axis=0), Fnp.std(axis=0) + 1e-6
    mean, scale = torch.tensor(mean_np), torch.tensor(scale_np)
    net = ito._Net(Fnp.shape[1], seed).module
    opt = torch.optim.Adam(net.parameters(), lr=ito.LR)
    p_tr = w[tr]/w[tr].sum()
    w_val = w[val]/w[val].sum()
    per_epoch = max(1, int(math.ceil(len(tr)/batch)))
    best, best_state, wait, epoch = np.inf, None, 0, 0
    clock = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        for _ in range(per_epoch):
            idx = tr[rng.choice(len(tr), size=batch, p=p_tr)]
            opt.zero_grad()
            loss = _batch_loss(model, net, mean, scale, seg.take(idx), eps, True).mean()
            loss.backward()
            opt.step()
        v = 0.0
        for a in range(0, len(val), 5000):
            ids = val[a:a + 5000]
            r = _batch_loss(model, net, mean, scale, seg.take(ids), eps, False).detach().numpy()
            v += float(np.sum(w_val[a:a + 5000]*r))
        if v < best - 1e-12:
            best, wait = v, 0
            best_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
        else:
            wait += 1
        if log is not None and epoch % 10 == 0:
            log(json.dumps({"epoch": epoch, "val": v, "best": best}))
        if wait >= ito.PATIENCE:
            break
    if best_state is None:
        raise FloatingPointError("validation loss never finite")
    net.load_state_dict(best_state)
    layers = [m for m in net if isinstance(m, torch.nn.Linear)]
    weights = [(m.weight.detach().numpy().astype(np.float64), m.bias.detach().numpy().astype(np.float64))
               for m in layers]
    return weights, mean_np, scale_np, {"epochs": epoch, "best_val": best, "train_seconds": time.perf_counter() - clock,
                                        "train_windows": int(len(tr)), "val_windows": int(n_val), "batch": batch}


def window_stats(P: Segments) -> dict:
    """Counts of a pool of windows: horizon-ending and target-ending shares, and starts inside the gate."""
    sd = _sd()
    M = sd.MODEL
    g1, g2 = (int(round(v/M.dt)) for v in M.gate)
    at = ~np.isnan(P.hit)
    return {"pool": int(len(P)), "pool_ending_at_horizon": int(at.sum()),
            "pool_ending_in_target": int(np.nansum(P.hit)),
            "share_target_ending": float(np.nansum(P.hit)/max(1, len(P))),
            "share_horizon_ending": float(at.mean()) if len(P) else 0.0,
            "pool_gate_starts": int(np.sum((P.start >= g1) & (P.start < g2))),
            "pool_last20_starts": int(np.sum(P.start >= M.steps - 20))}


def train(arm: str, seed: int, log=print, rounds: int = ROUNDS, max_epochs: int = ito.MAX_EPOCHS) -> list:
    from . import diffusion_core
    from .four_well_learned import exact_logit
    sd = _sd()
    M = sd.MODEL
    eps = EPS[arm]
    rngs = [sd._rng(HARVEST_KEY, k, seed) for k in ("harvest", "keep", "reservoir", "restart")]
    pool, records, score, total_steps = [], [], None, 0
    for r in range(rounds + 1):
        guide = diffusion_core.x_score if score is None else score
        t0 = time.perf_counter()
        seg, rseg, info = anc.harvest(guide, *rngs)
        total_steps += info["harvest_steps"]
        new = tile(Segments.concat([seg, rseg]))
        rec = {"arm": arm, "seed": seed, "round": r, "variant": sd.VARIANT, "eps": eps, "L": L_SHORT,
               "new_ams_segments": int(len(seg)), "new_restart_segments": int(len(rseg)), "new_windows": int(len(new)),
               **info, "cumulative_steps": int(total_steps), "harvest_seconds": time.perf_counter() - t0,
               "new_ending_in_target": int(np.nansum(new.hit)), "new_ams_ending_in_target": int(np.nansum(seg.hit))}
        pool.append(new)
        P = Segments.concat(pool)
        w = np.ones(len(P))
        weights, mean, scale, fit_info = fit(P, w, eps, seed=1000*seed + r, max_epochs=max_epochs)
        score = sd.MLPScore(weights, mean, scale)
        # Exact values for reporting only, never used in training.
        q = sd.reference()["committor"]
        sub = np.random.default_rng(r).permutation(len(P))[:RMSE_SAMPLE]
        S_start = np.column_stack([P.X[sub, 0, 0], P.X[sub, 0, 1], P.start[sub]*M.dt])
        err = score.logit_f(sd.features(*S_start.T)) - exact_logit(q, *S_start.T)
        bn = sd.bottleneck(S_start)
        rec.update(**window_stats(P), **fit_info, rmse_logit_starts=float(np.sqrt(np.mean(err**2))),
                   median_err_bottleneck_starts=float(np.median(err[bn])) if bn.any() else None,
                   sampled_bottleneck_starts=int(bn.sum()))
        records.append(rec)
        log(json.dumps(rec))
        path = out_dir()/"models"/f"{arm}-{seed}-r{r}.pkl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(score, fh)
    return records


# Bias check at the exact committor (reporting only).

def one_step_example(eps: float, D: float, dt: float, q0: float = 0.5, n: int = 200_001) -> dict:
    """Expected loss of one Euler step that ends at the horizon, from a state whose drifted mean sits on the threshold.

    The loss is a function of the x-gradient g the model assigns (f_0 = q0 fixed) and is computed with
    ``ito_residual.residual_terms`` on a quadrature grid."""
    s = math.sqrt(2*D*dt)
    z = np.linspace(-9, 9, n)
    wz = np.exp(-z**2/2)
    wz /= wz.sum()
    inc = np.zeros((n, 1, 2))
    inc[:, 0, 0] = s*z
    seg = Segments(np.zeros((n, 2, 2)), inc, np.zeros(n, np.int64), np.ones(n, np.int64), (z > 0).astype(float),
                   np.ones(n))

    class _M:   # residual_terms reads only eps (D) and dt from the model
        pass
    m = _M()
    m.eps, m.dt = D, dt
    f = np.full((n, 2), q0)

    def loss(g):
        gf = np.zeros((n, 2, 2))
        gf[:, :, 0] = g
        return float(np.sum(wz*residual(m, f, gf, seg, eps)))

    g_true = 1/math.sqrt(2*math.pi)/s
    grid = np.linspace(0, 40*g_true, 401)
    vals = np.array([loss(g) for g in grid])
    j = int(np.argmin(vals))
    return {"eps": eps, "g_true": g_true, "loss_at_true": loss(g_true), "loss_at_zero_grad": loss(0.0),
            "min_loss": float(vals[j]), "argmin_g_over_true": float(grid[j]/g_true)}


def _windows_from_paths(model, paths: np.ndarray, starts: np.ndarray, L: int) -> Segments:
    """Windows of L steps (or to the horizon) from full paths (P, N+1, 2) at the given start steps (P,)."""
    with seg_len(L):
        parts = [ito.segments_from(model, p.astype(float), [int(s)], 1.0) for p, s in zip(paths, starts)]
    return Segments.concat(parts)


def _loss_family(q, model, seg: Segments, eps: float, s: float = 0.0) -> np.ndarray:
    """Per-window loss of ln f = (1 + s) ln q (exact committor q steepened by s), at the given eps."""
    L = seg.inc.shape[1]
    with seg_len(L):
        f, gf = ito.exact_f_and_grad(q, model, seg)
    f2 = np.exp((1 + s)*np.log(np.maximum(f, 1e-300)))
    g2 = gf*((1 + s)*f2/np.maximum(f, 1e-300))[..., None]
    return residual(model, np.minimum(f2, 1 - 1e-12), g2, seg, eps)


def bias_table(q, model, final: list, reservoir: list, rng: np.random.Generator, Ls=(2, 5, 100),
               epss=(1e-2, 1e-8), n_gate: int = 2000, n_term: int = 2000) -> dict:
    """Per-window loss at the exact committor ``q`` on gate windows and on horizon-ending hit and miss windows.

    Also finds the steepening s in {-0.2, -0.1, 0, 0.1, 0.2} that minimizes the loss (s = 0 is the exact committor)."""
    g1, g2 = (int(round(v/model.dt)) for v in model.gate)
    N = model.steps
    fin = np.array(final)
    res = np.array(reservoir)
    miss = res[res[:, -1, 0] <= model.threshold] if len(res) else res
    out = {"paths_final": int(len(fin)), "paths_miss": int(len(miss)), "cells": []}
    gi = rng.integers(len(fin), size=n_gate)
    gs = rng.integers(g1, g2, size=n_gate)
    ti = rng.integers(len(fin), size=min(n_term, len(fin)*4))
    mi = rng.integers(len(miss), size=min(n_term, len(miss)*4)) if len(miss) else np.zeros(0, np.int64)
    for L in Ls:
        sets = {"gate": _windows_from_paths(model, fin[gi], gs, L),
                "horizon_hit": _windows_from_paths(model, fin[ti], np.full(len(ti), N - L), L)}
        if len(mi):
            sets["horizon_miss"] = _windows_from_paths(model, miss[mi], np.full(len(mi), N - L), L)
        for name, seg in sets.items():
            for eps in epss:
                base = _loss_family(q, model, seg, eps)
                fam = {s: float(np.mean(_loss_family(q, model, seg, eps, s))) for s in (-0.2, -0.1, 0.1, 0.2)}
                fam[0.0] = float(base.mean())
                out["cells"].append({"set": name, "L": L, "eps": eps, "windows": int(len(seg)),
                                     "mean_loss": float(base.mean()), "median_loss": float(np.median(base)),
                                     "mean_loss_per_step": float(np.mean(base/seg.length)),
                                     "argmin_s": min(fam, key=fam.get),
                                     "loss_by_s": {str(k): v for k, v in sorted(fam.items())}})
    return out


def check(runs: int = 3, n: int = 100) -> dict:
    """Bias table and one-step example, using paths from AMS runs guided by the exact committor."""
    sd = _sd()
    M = sd.MODEL
    q = sd.reference()["committor"]
    rng = sd._rng(KEY, "check")
    final, reservoir, steps = [], [], 0
    for _ in range(runs):
        rec = anc.AnchorRecorder(M, rng, rng, visits=False)
        _, c = ito.ams_recorded(M, n, q, rng, rec, kill=0.1)
        final += rec.final
        reservoir += rec.reservoir
        steps += c
    out = {"variant": sd.VARIANT, "runs": runs, "n": n, "steps": steps,
           "one_step": [one_step_example(e, M.eps, M.dt) for e in (1e-8, 1e-2, 1e-1)]}
    out["table"] = bias_table(q, M, final, reservoir, rng)
    return out


# Evaluation and summary.

def score_names() -> list[str]:
    return ["oracle"] + [f"{a}-{s}" for a in ARMS for s in SEEDS]


def load_score(name: str):
    sd = _sd()
    if name == "oracle":
        return sd.reference()["committor"]
    arm, seed, *rest = name.split("-")
    rnd = rest[0] if rest else f"r{ROUNDS}"
    with open(out_dir()/"models"/f"{arm}-{seed}-{rnd}.pkl", "rb") as f:
        return pickle.load(f)


def tasks(stage: str) -> list[dict]:
    if stage in ("diag", "check"):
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
    elif stage == "check":
        rows = [check()]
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

    Saved as results/gated_diffusion/label_free/ito_short_segments_<variant>.json."""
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
                        "pool_ending_in_target_final": t.get("pool_ending_in_target"),
                        "share_target_ending_final": t.get("share_target_ending"),
                        "pool_gate_starts_final": t.get("pool_gate_starts"),
                        "rmse_logit_starts_final": t.get("rmse_logit_starts"), "best_val_final": t.get("best_val"),
                        "training_harvest_steps": steps}
    n = {}
    for a in ARMS:
        ks = [f"{a}-{s}" for s in SEEDS]
        n[a] = None if any(k not in deg for k in ks) else int(sum(deg[k] for k in ks))
    pooled = {a: (_summ(np.concatenate([ev[f"{a}-{s}"]["values"] for s in SEEDS]))
                  if all(f"{a}-{s}" in ev for s in SEEDS) else None) for a in ARMS}
    return {"variant": sd.VARIANT,
            "oracle": {**{k: v for k, v in o.items() if k != "values"}, "sd_log": sd_o},
            "degraded_count": n, "pooled_by_arm": pooled, "table": table}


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
    from studies.rare_events.ito_residual_short import main as _main
    _main(sys.argv[1:])
