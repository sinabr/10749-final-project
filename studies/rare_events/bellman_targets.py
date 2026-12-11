"""Bellman targets on the gated diffusion: label-free training of a guide by backward short-rollout
temporal-difference learning (a windowed Feynman-Kac recursion, cf. Strahan et al. 2023, arXiv 2208.01717).

Supports Section 4.5 (label-free training, Fig. 5) and Appendix A of the report. The saved summaries used by the
report are results/gated_diffusion/label_free/bellman_{base,preload}.json (output of ``report``).

Training uses only the simulator, the hand-built guide x and the protocol schedule. No exact committor enters training.
Time is cut into windows at the protocol edges. One network per window is fitted backward from the horizon to
rollout targets, and the stitched model is then distilled into one guide with time as an input (``btd``, or
``btd_phase`` with phase reweighting). A second round repeats this on states harvested with the round-0 guide.

Usage: ``python -m studies.rare_events.bellman_targets {tasks,run} STAGE [INDEX]`` and
``python -m studies.rare_events.bellman_targets report``. ``GATED_VARIANT`` picks the variant (base or preload). Outputs in
$RARE_EVENTS_OUT/bellman_targets/<variant>/<stage>, models in .../models.
- ``train``: 3 tasks (seeds). ``eval``: ``EVAL_TASKS`` tasks, AMS n = 200, kill 5%, 50 runs per guide.
- ``diag`` (uses the exact committor, for reporting only): per-window log q error of the recursions, margin deficit
  D, path overlap.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from . import diffusion_core, gated_diffusion, four_well
from . import gated_diffusion_learned as sd
from studies.rare_events.common import SEED_KEYS

ARMS = ("btd", "btd_phase")
SEEDS = (0, 1, 2)
KEY = SEED_KEYS["bellman_targets"]
W_GATE, W_OTHER = 2, 20          # window length in steps: the kick window / every other protocol phase
N_PER_WINDOW = 400               # restart states drawn per window from the harvest (before forward images)
KEEP = 0.05                      # keep rate of states visited by AMS (candidates for the per-window draw)
HARV = dict(runs=20, n=100, kill=0.1)
M0, M_MAX, TOL = 64, 1024, 0.05  # rollouts per state, refined while relvar / M > TOL
M_TERM = 1024                    # rollouts per state in the horizon window (hit-fraction resolution)
BIAS_CAP = 0.5                   # nats, cap of the delta-method correction
MIN_STATES = 8                   # fewer restart states than this: the window copies the later window's network
HIDDEN = 64
FIRST_STEPS, FIRST_LR = 2000, 3e-3   # horizon window: logit MSE from a seeded initialization
WIN_STEPS, WIN_LR = 1500, 2e-3       # earlier windows: logit MSE, warm start
LOGIT_CLIP = 40.0                # as four_well_learned.exact_logit
DISTILL_N, DISTILL_STEPS = 60_000, 3000
CLIP = 20.0                      # phase-weight clip, as in reweighting_ablation
REPS, BLOCK, N_EVAL, KILL_EVAL, EVAL_TASKS = 50, 10, 200, 0.05, 10


def out_dir() -> Path:
    return Path(os.environ.get("RARE_EVENTS_OUT", "output"))/"bellman_targets"/sd.VARIANT


def _rng(*key) -> np.random.Generator:
    return sd._rng(KEY, *key)


# --------------------------------------------------------------------------- windows and rollouts

def protocol_steps(model) -> np.ndarray:
    """Protocol edges in steps, with the horizon N (ascending, unique)."""
    return np.array(sorted({int(round(e/model.dt)) for e in model.edges} | {model.steps}), dtype=np.int64)


def windows(model, w_gate: int = W_GATE, w_other: int = W_OTHER) -> np.ndarray:
    """Window edges in steps (K + 1 values, 0 ... N). Every protocol edge is a window edge. Within a protocol segment,
    windows are ``w_gate`` steps (kick phase) or ``w_other`` steps, laid out backward from the segment end."""
    bounds = [0, *protocol_steps(model).tolist()]
    edges: list[int] = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b <= a:
            continue
        ph = int(gated_diffusion.phase_index(model, a*model.dt))
        w = w_gate if ph == model.window_phase else w_other
        edges += [a, *list(range(b - w, a, -w))[::-1]]
    edges.append(model.steps)
    return np.array(edges, dtype=np.int64)


def window_of(edges: np.ndarray, steps) -> np.ndarray:
    return np.clip(np.searchsorted(edges, np.asarray(steps), side="right") - 1, 0, len(edges) - 2)


def rollout_end(model, edges: np.ndarray, steps) -> np.ndarray:
    """End step of the rollout from ``steps``: the window's length later, capped at the next protocol edge (or N)."""
    steps = np.asarray(steps, dtype=np.int64)
    k = window_of(edges, steps)
    prot = protocol_steps(model)
    nxt = prot[np.searchsorted(prot, steps, side="right")]
    return np.minimum(steps + (edges[k + 1] - edges[k]), nxt)


def rollout(model, X: np.ndarray, s_from: np.ndarray, s_to: np.ndarray, rng) -> tuple[np.ndarray, int]:
    """Euler-Maruyama from states X (m, 2) at steps ``s_from`` to steps ``s_to``, row by row, with the same update as
    ``four_well.simulate``. Returns the endpoints and the number of simulated steps."""
    X = np.asarray(X, dtype=float).reshape(-1, 2)
    s_from, s_to = np.asarray(s_from, np.int64), np.asarray(s_to, np.int64)
    x, y = X[:, 0].copy(), X[:, 1].copy()
    if len(x) == 0:
        return np.column_stack([x, y]), 0
    codes, sig, dt = model.step_tilts(), model.noise_scale, model.dt
    for s in range(int(s_from.min()), int(s_to.max())):
        a = np.flatnonzero((s_from <= s) & (s < s_to))
        if a.size == 0:
            continue
        bx, by = model.drift(x[a], y[a], int(codes[s]))
        e = rng.standard_normal((2, a.size))
        x[a] = x[a] + bx*dt + sig*e[0]
        y[a] = y[a] + by*dt + sig*e[1]
    return np.column_stack([x, y]), int(np.sum(s_to - s_from))


# --------------------------------------------------------------------------- networks

def _mlp(weights, a: np.ndarray) -> np.ndarray:
    for w, b in weights[:-1]:
        a = np.tanh(a @ w.T + b)
    w, b = weights[-1]
    return (a @ w.T + b).ravel()


def _dispatch(nets, edges, horizon, dt, mean, scale, f: np.ndarray) -> np.ndarray:
    """Per-window network on each row of features ``f`` (column 2 is t / T)."""
    f = np.asarray(f, dtype=float).reshape(len(f), -1)
    a = (f - mean)/scale
    step = np.rint(f[:, 2]*horizon/dt).astype(np.int64)
    k = window_of(edges, step)
    out = np.empty(len(f))
    order = np.argsort(k, kind="stable")
    ks = k[order]
    for grp in np.split(order, np.flatnonzero(np.diff(ks)) + 1):
        if grp.size:
            out[grp] = _mlp(nets[k[grp[0]]], a[grp])
    return out


@dataclass
class StitchedScore(sd.MLPScore):
    """The stitched per-window TD model as a gated-diffusion MLP guide. ``logit_f`` sends each row to the network of
    its time window. ``mean`` / ``scale`` are the shared input normalization."""
    edges: np.ndarray = None
    nets: list = None
    horizon: float = 3.0
    dt: float = 1e-3

    def logit_f(self, f: np.ndarray) -> np.ndarray:
        return _dispatch(self.nets, self.edges, self.horizon, self.dt, self.mean, self.scale, f)


def _torch_net(n_in: int, init, seed: int):
    import torch
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(n_in, HIDDEN), torch.nn.Tanh(), torch.nn.Linear(HIDDEN, HIDDEN),
                              torch.nn.Tanh(), torch.nn.Linear(HIDDEN, 1))
    if init is not None:
        layers = [m for m in net if isinstance(m, torch.nn.Linear)]
        with torch.no_grad():
            for m, (w, b) in zip(layers, init):
                m.weight.copy_(torch.tensor(w, dtype=torch.float32))
                m.bias.copy_(torch.tensor(b, dtype=torch.float32))
    return net


def _fit_window(A: np.ndarray, target: np.ndarray, init, *, bce: bool, seed: int) -> tuple[list, float]:
    """Full-batch Adam on normalized inputs ``A``. BCE with soft labels (``target`` = fraction of hits) or logit MSE.
    Returns numpy weights and the final training loss."""
    import torch
    net = _torch_net(A.shape[1], init, seed)
    steps, lr = (FIRST_STEPS, FIRST_LR) if init is None else (WIN_STEPS, WIN_LR)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    Xt, Yt = torch.tensor(A, dtype=torch.float32), torch.tensor(target, dtype=torch.float32)
    value = None
    for _ in range(steps):
        opt.zero_grad()
        out = net(Xt).squeeze(-1)
        value = (torch.nn.functional.binary_cross_entropy_with_logits(out, Yt) if bce
                 else torch.mean((out - Yt)**2))
        value.backward()
        opt.step()
    layers = [m for m in net if isinstance(m, torch.nn.Linear)]
    weights = [(m.weight.detach().numpy().astype(np.float64), m.bias.detach().numpy().astype(np.float64)) for m in layers]
    with torch.no_grad():
        out = net(Xt).squeeze(-1)
        final = float(torch.nn.functional.binary_cross_entropy_with_logits(out, Yt) if bce
                      else torch.mean((out - Yt)**2))
    return weights, final


# --------------------------------------------------------------------------- targets

def _log_values(model, later, Xe: np.ndarray, s_end: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """log q and log(1 - q) at rollout endpoints: the outcome at the horizon, else sigmoid of the later model."""
    lq, l1q = np.empty(len(Xe)), np.empty(len(Xe))
    term = s_end == model.steps
    if term.any():
        hit = Xe[term, 0] > model.threshold
        lq[term] = np.where(hit, 0.0, -np.inf)
        l1q[term] = np.where(hit, -np.inf, 0.0)
    if (~term).any():
        z = np.clip(later(Xe[~term], s_end[~term]), -60.0, 60.0)
        lq[~term] = -np.logaddexp(0.0, -z)
        l1q[~term] = -np.logaddexp(0.0, z)
    return lq, l1q


def mean_stats(A, B, C, D, n) -> dict:
    """From running log-sums (A = LSE log q, B = LSE 2 log q, C, D the same for 1 - q) over n samples: log of the
    means, relative variances per sample, and the bias-corrected target logit (clipped at +-LOGIT_CLIP)."""
    ln = np.log(n)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        lq, l1q = A - ln, C - ln
        rv_q = np.where(np.isfinite(A), np.expm1(np.minimum(B + ln - 2*A, 700.0)), 0.0)
        rv_1q = np.where(np.isfinite(C), np.expm1(np.minimum(D + ln - 2*C, 700.0)), 0.0)
        cq, c1q = np.minimum(np.maximum(rv_q, 0)/(2*n), BIAS_CAP), np.minimum(np.maximum(rv_1q, 0)/(2*n), BIAS_CAP)
        z = np.where(np.isfinite(A), lq + cq, -np.inf) - np.where(np.isfinite(C), l1q + c1q, -np.inf)
    z = np.nan_to_num(np.clip(z, -LOGIT_CLIP, LOGIT_CLIP), nan=0.0)
    small = lq < np.log(0.5)
    return {"log_qbar": lq, "relvar": np.where(small, rv_q, rv_1q), "logit": z}


def targets(model, later, X: np.ndarray, s_from: np.ndarray, s_to: np.ndarray, rng, *, adaptive: bool,
            m0: int | None = None, m_max: int | None = None, tol: float | None = None) -> dict:
    """Rollout means of q at the rollout ends for each state, with more rollouts (doubling) where relvar / M > tol."""
    m0, m_max, tol = (M0 if m0 is None else m0), (M_MAX if m_max is None else m_max), (TOL if tol is None else tol)
    n = len(X)
    A, B, C, D = (np.full(n, -np.inf) for _ in range(4))
    cnt = np.zeros(n)
    todo, m, steps = np.arange(n), m0, 0
    with np.errstate(divide="ignore"):
        while todo.size:
            rep = np.repeat(todo, m)
            Xe, st = rollout(model, X[rep], s_from[rep], s_to[rep], rng)
            steps += st
            lq, l1q = (v.reshape(-1, m) for v in _log_values(model, later, Xe, s_to[rep]))
            A[todo] = np.logaddexp(A[todo], logsumexp(lq, axis=1))
            B[todo] = np.logaddexp(B[todo], logsumexp(2*lq, axis=1))
            C[todo] = np.logaddexp(C[todo], logsumexp(l1q, axis=1))
            D[todo] = np.logaddexp(D[todo], logsumexp(2*l1q, axis=1))
            cnt[todo] += m
            if not adaptive:
                break
            st_ = mean_stats(A[todo], B[todo], C[todo], D[todo], cnt[todo])
            flag = (st_["relvar"]/cnt[todo] > tol) & (cnt[todo] < m_max)
            todo = todo[flag]
            m = int(cnt[todo[0]]) if todo.size else m
    out = mean_stats(A, B, C, D, np.maximum(cnt, 1))
    out.update(n_rollouts=cnt, steps=steps)
    return out


# --------------------------------------------------------------------------- the backward recursion

def td_recursion(model, feats, X: np.ndarray, S: np.ndarray, rng, *, seed: int, log=None) -> dict:
    """Backward windowed TD on restart states (X (m, 2), steps S). Returns the per-window networks, the shared
    normalization, per-state TD targets and stitched logits, per-window records and the simulated steps."""
    edges = windows(model)
    K = len(edges) - 1
    win = window_of(edges, S)
    F = feats(X[:, 0], X[:, 1], S*model.dt).astype(float)
    mean, scale = F.mean(axis=0), F.std(axis=0) + 1e-6
    Anorm = (F - mean)/scale
    nets: list = [None]*K
    z_target = np.full(len(S), np.nan)
    n_roll = np.zeros(len(S))
    records, steps_total = [], 0
    clock = time.perf_counter()

    def later(Xe, s_end):
        return _dispatch(nets, edges, model.horizon, model.dt, mean, scale,
                         feats(Xe[:, 0], Xe[:, 1], s_end*model.dt))

    for k in reversed(range(K)):
        idx = np.flatnonzero(win == k)
        rec = {"window": int(k), "start": int(edges[k]), "len": int(edges[k + 1] - edges[k]),
               "phase": int(gated_diffusion.phase_index(model, edges[k]*model.dt)), "states": int(idx.size)}
        if idx.size < MIN_STATES:
            if k == K - 1:
                raise RuntimeError("the horizon window has too few restart states")
            nets[k] = nets[k + 1]
            rec["copied"] = True
            records.append(rec)
            continue
        s_to = rollout_end(model, edges, S[idx])
        terminal = bool(np.all(s_to == model.steps))
        t = targets(model, later, X[idx], S[idx], s_to, rng, adaptive=not terminal, m0=M_TERM if terminal else None)
        steps_total += t["steps"]
        n_roll[idx] = t["n_rollouts"]
        if terminal:
            y = np.exp(t["log_qbar"])
            z_target[idx] = np.clip(np.log(np.maximum(y, 1e-300)) - np.log(np.maximum(1 - y, 1e-300)),
                                    -LOGIT_CLIP, LOGIT_CLIP)
            # Logit MSE on the clipped hit-fraction logit (zero hits give -LOGIT_CLIP). BCE would leave zero-hit states near -12.6.
            nets[k], loss = _fit_window(Anorm[idx], z_target[idx], None, bce=False, seed=seed)
        else:
            z_target[idx] = t["logit"]
            nets[k], loss = _fit_window(Anorm[idx], t["logit"], nets[k + 1], bce=False, seed=seed)
        rel_se = t["relvar"]/t["n_rollouts"]
        rec.update(terminal=terminal, loss=loss, rollout_steps=int(t["steps"]),
                   mean_rollouts=float(t["n_rollouts"].mean()),
                   frac_refined=float(np.mean(t["n_rollouts"] > M0)),
                   frac_unresolved=float(np.mean(rel_se > TOL)) if not terminal else None,
                   target_q=[float(v) for v in np.percentile(z_target[idx], [0, 10, 50, 90, 100])])
        if terminal:
            rec["hits_frac_states_with_hit"] = float(np.mean(np.isfinite(t["log_qbar"])))
        records.append(rec)
    records = records[::-1]
    z_fit = _dispatch(nets, edges, model.horizon, model.dt, mean, scale, F)
    if log is not None:
        log(json.dumps({"td_windows": K, "td_states": int(len(S)), "td_rollout_steps": int(steps_total),
                        "td_seconds": time.perf_counter() - clock}))
    return {"edges": edges, "nets": nets, "mean": mean, "scale": scale, "z_target": z_target, "z_fit": z_fit,
            "n_rollouts": n_roll, "records": records, "steps": int(steps_total), "seconds": time.perf_counter() - clock}


def stitched(res: dict, model) -> StitchedScore:
    return StitchedScore(res["nets"][0], res["mean"], res["scale"], edges=res["edges"], nets=res["nets"],
                         horizon=model.horizon, dt=model.dt)


# --------------------------------------------------------------------------- harvest

class _Keep:
    """Guide wrapper that keeps each evaluated (x, y, step) with probability ``keep`` (the horizon step excluded)."""

    def __init__(self, score, rng, keep: float, model):
        self.score, self.rng, self.keep, self.model, self.rows = score, rng, keep, model, []

    def __call__(self, x, y, t):
        xf, yf, tf = (np.broadcast_to(v, np.shape(x)).ravel() for v in (x, y, t))
        step = np.rint(np.asarray(tf, float)/self.model.dt).astype(np.int64)
        sel = (self.rng.random(xf.size) < self.keep) & (step < self.model.steps)
        self.rows.append(np.column_stack([xf[sel], yf[sel], step[sel]]))
        return self.score(x, y, t)


def harvest(guide, rng, keep_rng, pick_rng) -> tuple[np.ndarray, np.ndarray, dict]:
    """States visited by AMS, then at most N_PER_WINDOW per window, drawn uniformly. Returns X (m, 2), steps (m,), info."""
    model = sd.MODEL
    edges = windows(model)
    h = _Keep(guide, keep_rng, KEEP, model)
    steps, runs, clock = 0, 0, time.perf_counter()
    for _ in range(HARV["runs"]):                  # stop early once every window has N_PER_WINDOW candidates
        steps += four_well.ams(model, HARV["n"], h, rng, kill=HARV["kill"]).steps
        runs += 1
        h.rows = [np.concatenate(h.rows)]
        got = np.bincount(window_of(edges, h.rows[0][:, 2].astype(np.int64)), minlength=len(edges) - 1)
        if got.min() >= N_PER_WINDOW:
            break
    R = np.concatenate(h.rows)
    S = R[:, 2].astype(np.int64)
    win = window_of(edges, S)
    pick = []
    for k in range(len(edges) - 1):
        idx = np.flatnonzero(win == k)
        if idx.size > N_PER_WINDOW:
            idx = pick_rng.choice(idx, size=N_PER_WINDOW, replace=False)
        pick.append(np.sort(idx))
    pick = np.concatenate(pick)
    counts = np.bincount(win, minlength=len(edges) - 1)
    info = {"harvest_steps": int(steps), "harvest_runs": runs, "harvest_seconds": time.perf_counter() - clock,
            "candidates": int(len(S)),
            "picked": int(len(pick)), "min_candidates_per_window": int(counts.min()),
            "windows_below_cap": int(np.sum(counts < N_PER_WINDOW))}
    return R[pick, :2], S[pick], info


def forward_images(model, X: np.ndarray, S: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray, int]:
    """One rollout of each restart state over its window's lag. Endpoints before the horizon become restart states."""
    edges = windows(model)
    s_to = rollout_end(model, edges, S)
    Xe, st = rollout(model, X, S, s_to, rng)
    keep = s_to < model.steps
    return Xe[keep], s_to[keep], st


# --------------------------------------------------------------------------- training

def phase_weights(S: np.ndarray) -> np.ndarray:
    from .reweighting_ablation import inverse_frequency
    return inverse_frequency(sd.phase(S*sd.MODEL.dt), CLIP)


def distill(res: dict, X: np.ndarray, S: np.ndarray, arm: str, seed: int, rng) -> tuple[sd.MLPScore, dict]:
    """One time-input MLPScore fitted (learned_scores.fit, logit MSE) to the stitched logits at restart states."""
    from .learned_scores import fit
    sub = np.sort(rng.choice(len(S), size=min(DISTILL_N, len(S)), replace=False))
    F = sd.features(X[sub, 0], X[sub, 1], S[sub]*sd.MODEL.dt)
    Y = np.clip(res["z_fit"][sub], -LOGIT_CLIP, LOGIT_CLIP).astype(np.float32)
    w = None if arm == "btd" else phase_weights(S[sub])
    weights, mean, scale, sec = fit(F, Y, loss="logit_mse", steps=DISTILL_STEPS, seed=seed, weight=w)
    model = sd.MLPScore(weights, mean, scale)
    err = model.logit_f(F) - Y
    ph = sd.phase(S[sub]*sd.MODEL.dt)
    info = {"distill_states": int(len(sub)), "distill_seconds": sec, "distill_rmse": float(np.sqrt(np.mean(err**2))),
            "distill_rmse_window_phase": float(np.sqrt(np.mean(err[ph == sd.MODEL.window_phase]**2))),
            "weight_share_window": None if w is None else float(w[ph == sd.MODEL.window_phase].sum()/w.sum())}
    return model, info


def _save_model(name: str, score) -> None:
    path = out_dir()/"models"/f"{name}.pkl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(score, f)


def _save_td(name: str, res: dict, X, S, image) -> None:
    path = out_dir()/"td"/f"{name}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, X=X, S=S, image=image, z_target=res["z_target"], z_fit=res["z_fit"],
                        n_rollouts=res["n_rollouts"], edges=res["edges"])


def _restart_set(guide, seed: int, rnd: int, tag: str, log) -> tuple:
    X, S, info = harvest(guide, _rng("harvest", seed, rnd), _rng("keep", seed, rnd, tag), _rng("pick", seed, rnd, tag))
    Xi, Si, st = forward_images(sd.MODEL, X, S, _rng("images", seed, rnd, tag))
    info.update(image_steps=int(st), images=int(len(Si)))
    image = np.concatenate([np.zeros(len(S), bool), np.ones(len(Si), bool)])
    return np.concatenate([X, Xi]), np.concatenate([S, Si]), image, info


def hand_score(x, y, t):
    """Round-0 guide: x after the loading stage, and a constant below any reachable x before it. On base (no loading
    stage) this is x itself. Plain x-guided AMS dies out on preload, which is why the loading stage is masked."""
    x = np.asarray(x, dtype=float)
    load = sd.MODEL.load
    if load is None:
        return x
    return np.where(np.broadcast_to(np.asarray(t, float), x.shape) >= load[1] - 1e-9, x, -100.0)


def train(seed: int, log=print, arms=ARMS) -> list:
    model = sd.MODEL
    records = []
    X0, S0, I0, h0 = _restart_set(hand_score, seed, 0, "x", log)
    res0 = td_recursion(model, sd.features, X0, S0, _rng("td", seed, 0), seed=seed, log=log)
    _save_model(f"win-{seed}-r0", stitched(res0, model))
    _save_td(f"win-{seed}-r0", res0, X0, S0, I0)
    base = {"variant": sd.VARIANT, "seed": seed}
    records.append({**base, "kind": "td", "name": f"win-{seed}-r0", "round": 0, **h0, "td_rollout_steps": res0["steps"],
                    "horizon_window_states_with_hit": res0["records"][-1].get("hits_frac_states_with_hit"),
                    "td_seconds": res0["seconds"], "restart_states": int(len(S0)), "windows": res0["records"]})
    log(json.dumps({k: v for k, v in records[-1].items() if k != "windows"}))
    guides = {}
    for arm in arms:
        m, info = distill(res0, X0, S0, arm, seed, _rng("distill", seed, 0, arm))
        guides[arm] = m
        _save_model(f"{arm}-{seed}-r0", m)
        records.append({**base, "kind": "distill", "name": f"{arm}-{seed}-r0", "round": 0, **info})
        log(json.dumps(records[-1]))
    for arm in arms:
        X1, S1, I1, h1 = _restart_set(guides[arm], seed, 1, arm, log)
        X, S, I = np.concatenate([X0, X1]), np.concatenate([S0, S1]), np.concatenate([I0, I1])
        res1 = td_recursion(model, sd.features, X, S, _rng("td", seed, 1, arm), seed=seed, log=log)
        _save_model(f"{arm}-win-{seed}-r1", stitched(res1, model))
        _save_td(f"{arm}-win-{seed}-r1", res1, X, S, I)
        records.append({**base, "kind": "td", "name": f"{arm}-win-{seed}-r1", "round": 1, **h1,
                        "td_rollout_steps": res1["steps"], "td_seconds": res1["seconds"],
                        "restart_states": int(len(S)), "windows": res1["records"]})
        log(json.dumps({k: v for k, v in records[-1].items() if k != "windows"}))
        m, info = distill(res1, X, S, arm, seed, _rng("distill", seed, 1, arm))
        _save_model(f"{arm}-{seed}-r1", m)
        records.append({**base, "kind": "distill", "name": f"{arm}-{seed}-r1", "round": 1, **info})
        log(json.dumps(records[-1]))
    # total simulator steps used for training, per arm (round 0 is shared and counted in full for each arm)
    r0 = records[0]
    shared = r0["harvest_steps"] + r0["image_steps"] + r0["td_rollout_steps"]
    for arm in arms:
        r1 = next(r for r in records if r["kind"] == "td" and r["name"] == f"{arm}-win-{seed}-r1")
        records.append({**base, "kind": "cost", "arm": arm, "train_steps_total":
                        int(shared + r1["harvest_steps"] + r1["image_steps"] + r1["td_rollout_steps"]),
                        "train_steps_round0": int(shared)})
        log(json.dumps(records[-1]))
    return records


# --------------------------------------------------------------------------- evaluation (trained models)

def score_names() -> list[str]:
    names = ["oracle"]
    for s in SEEDS:
        names += [f"{a}-{s}-r1" for a in ARMS] + [f"{a}-win-{s}-r1" for a in ARMS]
        names += [f"{a}-{s}-r0" for a in ARMS] + [f"win-{s}-r0"]
    return names


def load_score(name: str):
    if name == "oracle":
        return sd.reference()["committor"]
    with open(out_dir()/"models"/f"{name}.pkl", "rb") as f:
        return pickle.load(f)


def tasks(stage: str) -> list[dict]:
    if stage == "train":
        return [{"seed": s} for s in SEEDS]
    if stage == "diag":
        return [{}]
    if stage == "eval":
        blocks = [{"score": n, "reps": list(range(a, a + BLOCK))} for n in score_names() for a in range(0, REPS, BLOCK)]
        return [{"blocks": blocks[i::EVAL_TASKS]} for i in range(EVAL_TASKS)]
    raise ValueError(stage)


def _write(stage: str, index: int, rows: list) -> None:
    folder = out_dir()/stage
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder/f"{index:05d}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")


def _rows(stage: str) -> list[dict]:
    return [json.loads(l) for p in sorted((out_dir()/stage).glob("*.jsonl")) for l in p.read_text().splitlines()]


def evaluate(task: dict) -> list[dict]:
    p = sd.reference()["p"]
    rows = []
    for b in task["blocks"]:
        score = load_score(b["score"])
        for rep in b["reps"]:
            e = four_well.ams(sd.MODEL, N_EVAL, score, _rng(b["score"], rep), kill=KILL_EVAL)
            rows.append({"score": b["score"], "rep": rep, "p": p, "variant": sd.VARIANT, "value": e.value,
                         "steps": e.steps, "seconds": e.seconds})
    return rows


# --------------------------------------------------------------------------- diagnostics (exact committor, reporting only)

def diag() -> dict:
    """For reporting only. Per-window error of log q (stitched fit and TD target) against the exact committor, the
    margin deficit D on states visited by the exact guide, and path overlap and Dpath."""
    q = sd.reference()["committor"]
    model = sd.MODEL
    out: dict = {"variant": sd.VARIANT, "td": {}, "models": {}}
    for path in sorted((out_dir()/"td").glob("*.npz")):
        d = np.load(path)
        X, S, edges = d["X"], d["S"], d["edges"]
        t = S*model.dt
        exact = np.asarray(q.log(X[:, 0], X[:, 1], t), float).ravel()
        lq_fit = -np.logaddexp(0.0, -d["z_fit"])
        lq_tgt = -np.logaddexp(0.0, -d["z_target"])
        valid = exact > -30.0                     # below this both sides sit near the clip, so errors are not meaningful
        R = sd.bottleneck(np.column_stack([X, t]))
        win = window_of(edges, S)
        per = []
        for k in range(len(edges) - 1):
            m = (win == k) & valid
            row = {"window": int(k), "start": int(edges[k]), "n_valid": int(m.sum()), "n": int((win == k).sum())}
            if m.any():
                ef, et = lq_fit[m] - exact[m], lq_tgt[m] - exact[m]
                row.update(med_err_fit=float(np.median(ef)), mae_fit=float(np.median(np.abs(ef))),
                           med_err_target=float(np.median(et)), mae_target=float(np.median(np.abs(et))),
                           med_exact=float(np.median(exact[m])))
            mR = m & R
            if mR.any():
                row.update(n_R=int(mR.sum()), med_err_fit_R=float(np.median(lq_fit[mR] - exact[mR])))
            per.append(row)
        ph = sd.phase(t)
        by_phase = {}
        for p_ in np.unique(ph):
            m = (ph == p_) & valid
            if m.any():
                by_phase[str(int(p_))] = {"n": int(m.sum()), "med_err_fit": float(np.median(lq_fit[m] - exact[m])),
                                          "mae_fit": float(np.median(np.abs(lq_fit[m] - exact[m])))}
        mR = R & valid
        out["td"][path.stem] = {"states": int(len(S)), "R_states": int(R.sum()), "by_phase": by_phase,
                                "R": None if not mR.any() else
                                {"n": int(mR.sum()), "med_err_fit": float(np.median(lq_fit[mR] - exact[mR])),
                                 "p10_err_fit": float(np.percentile(lq_fit[mR] - exact[mR], 10)),
                                 "med_err_target": float(np.median(lq_tgt[mR] - exact[mR]))},
                                "windows": per}
    # margin deficit D (the definition of gated_diffusion_learned, same diagnostic states)
    from .four_well_learned import exact_logit
    Sd = sd.oracle_states(key=("diag-states",))
    yv = exact_logit(q, *Sd.T)
    reg = sd.regions(Sd)
    reg["R_dec"] = reg["R"] & (np.asarray(q.log(*Sd.T), float).ravel() > sd.DECISIVE_LOGQ)
    exact_margin = sd._margin(yv, reg)
    names = [n for n in score_names()[1:] if (out_dir()/"models"/f"{n}.pkl").exists()]
    for name in names:
        v = load_score(name).logit_f(sd.features(*Sd.T))
        out["models"][name] = {"D": exact_margin - sd._margin(v, reg),
                               "median_err_R": float(np.median((v - yv)[reg["R"]])),
                               "median_err_pre_gate": float(np.median((v - yv)[reg["pre_gate"]]))}
    out["exact_margin"] = exact_margin
    # path overlap and Dpath via gated_diffusion_learned.hdiag, pointed at this module's models
    original = sd._score
    try:
        sd._score = load_score
        h = sd.hdiag(names=names)
    finally:
        sd._score = original
    for name, v in h["models"].items():
        out["models"][name].update(overlap=v["overlap"], Dpath=v["Dpath"])
    return out


def run(stage: str, index: int) -> None:
    task = tasks(stage)[index]
    if stage == "train":
        rows = train(task["seed"])
    elif stage == "eval":
        rows = evaluate(task)
    elif stage == "diag":
        rows = [diag()]
    else:
        raise ValueError(stage)
    _write(stage, index, rows)


# --------------------------------------------------------------------------- summary

def _summ(values) -> dict:
    v = np.asarray(values, float)
    return {"reps": int(len(v)), "within_2x": float(np.mean((v > .5) & (v < 2))), "zeros": float(np.mean(v == 0)),
            "median": float(np.median(v)), "mean": float(v.mean())}


def report() -> dict:
    groups: dict = {}
    for r in _rows("eval"):
        groups.setdefault(r["score"], []).append(r)
    if "oracle" not in groups:
        return {"variant": sd.VARIANT, "note": "no oracle evaluation yet"}
    ev = {}
    for k, rs in groups.items():
        rs = sorted(rs, key=lambda r: r["rep"])
        v = np.array([r["value"] for r in rs])/rs[0]["p"]
        ev[k] = {**_summ(v), "values": v.tolist(), "mean_steps": float(np.mean([r["steps"] for r in rs]))}
    o = ev["oracle"]
    sd_o = sd._sd_log(o["values"])
    dpath = out_dir()/"diag"/"00000.jsonl"
    dg = json.loads(dpath.read_text().splitlines()[0])["models"] if dpath.exists() else {}
    cost = {(r["arm"], r["seed"]): r["train_steps_total"] for r in _rows("train") if r.get("kind") == "cost"}
    table, deg = {}, {}
    for k, e in ev.items():
        if k == "oracle":
            continue
        sdl = sd._sd_log(e["values"])
        deg[k] = bool(sdl >= 2*sd_o or e["within_2x"] <= o["within_2x"] - 0.15)
        table[k] = {**{kk: vv for kk, vv in e.items() if kk != "values"}, "sd_log": sdl,
                    "sd_ratio": sdl/sd_o if sd_o > 0 else None, "degraded": deg[k],
                    "cost_vs_oracle": e["mean_steps"]/o["mean_steps"], **dg.get(k, {})}
    arms = {f"{a}{suffix}": [f"{a}{mid}-{s}-{r}" for s in SEEDS]
            for a in ARMS for suffix, mid, r in (("", "", "r1"), ("-win", "-win", "r1"), ("-r0", "", "r0"))}
    arms["win-r0"] = [f"win-{s}-r0" for s in SEEDS]
    count = {a: (None if any(k not in deg for k in ks) else int(sum(deg[k] for k in ks))) for a, ks in arms.items()}
    pooled = {a: (None if any(k not in ev for k in ks) else _summ(np.concatenate([ev[k]["values"] for k in ks])))
              for a, ks in arms.items()}
    return {"variant": sd.VARIANT, "oracle": {**{k: v for k, v in o.items() if k != "values"}, "sd_log": sd_o},
            "final_models": {"degraded_count": {a: count[a] for a in ("btd", "btd_phase")}},
            "other_models_degraded_count": {a: c for a, c in count.items() if a not in ("btd", "btd_phase")},
            "pooled_by_arm": pooled, "train_steps": {f"{a}-{s}": v for (a, s), v in sorted(cost.items())},
            "table": dict(sorted(table.items()))}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("tasks", "run", "report"))
    ap.add_argument("stage", nargs="?", default="eval")
    ap.add_argument("index", nargs="?", type=int)
    a = ap.parse_args(argv)
    if a.command == "tasks":
        print(len(tasks(a.stage)))
    elif a.command == "run":
        run(a.stage, a.index)
    else:
        print(json.dumps(report(), indent=1))


if __name__ == "__main__":
    # Run through the importable module, so that pickled guides load from any entry point.
    from studies.rare_events.bellman_targets import main as _main
    _main(sys.argv[1:])
