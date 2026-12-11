"""Label-free control learning on the gated diffusion: learn log q through the Doob h-transform.

Supports Section 4.5 (label-free training, Fig. 5) and Appendix A of the report. Saved summaries used by the report:
results/gated_diffusion/label_free/control_learning_{base,preload}.json (``report``, arm lv2) and
results/gated_diffusion/label_free/control_learning_cross_entropy.json (``report-ce``, arm ce).

A network v_theta(t, x) ~ log q(t, x) is trained from simulated paths, their outcomes and their noise alone, with the
log-variance loss of Nuesken & Richter (2021). Its gradient gives the control alpha = sigma grad v, the Doob h-transform
drift. Rarity is handled by lowering eps from levels where uncontrolled paths already fail. No exact value enters
training. Arms: ``lv`` and ``lvphase`` (fixed eps schedule, uniform or phase-weighted anchors), ``lv2`` (adaptive eps,
log-variance loss) and ``ce`` (adaptive eps, cross-entropy loss on failing paths).

Usage: ``python -m studies.rare_events.control_learning {tasks,run,pack} STAGE [INDEX]`` and
``python -m studies.rare_events.control_learning {report,report-ce}``. The variant comes from GATED_VARIANT. Rows go to
$RARE_EVENTS_OUT/<CONTROL_LEARNING_DIR or control_learning>/<variant>/<stage>. Stages: ``train`` (arms x seeds),
``ams`` (exact guide + models, AMS n = 200, kill 5%), ``is`` (exact control + models, matched-cost replicates), ``diag`` (path overlap of the
models, evaluation only), ``eval`` (ams, is and diag in one task list), ``eval-nodiag`` (ams and is). ``pack`` runs
every unfinished task of a stage for both variants in a local process pool.

Environment variables select the arms, seeds, evaluation stream and sizes (defaults: arms lv and lvphase, seeds 0-2,
50 runs per guide, evaluation stream ``default``). Settings used for Section 4.5 of the report (prefix CL_ below
stands for CONTROL_LEARNING_):
  control learning (arm lv2): CL_DIR=control_learning_main CL_EVAL=main CL_ARMS=lv2 CL_REPS=200 CL_BLOCK=10
    CL_IS_BLOCK=10 CL_SEEDS=0+1+2+3+4+5
  cross-entropy arm: CL_DIR=control_learning_ce CL_EVAL=cross_entropy CL_ARMS=ce CL_SEEDS=10+11+...+21 CL_REPS=100
    CL_ORACLE_REPS=200 CL_IS_REPS=50 CL_BLOCK=10 CL_IS_BLOCK=10
``CONTROL_LEARNING_EVAL`` picks one of the stream keys in ``EVAL_STREAMS``.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import gated_diffusion
from stochsim.streams import derive_seed
from studies.rare_events.common import SEED_KEYS

ROOT = 20261205
KEY = SEED_KEYS["control_learning"]
ARMS = ("lv", "lvphase")          # fixed eps schedule (train)
ARMS2 = ("lv2", "ce")              # adaptive eps schedule (train_adaptive)


def arms() -> tuple:
    """Evaluated arms: CONTROL_LEARNING_ARMS ("+" or "," separated), default ARMS."""
    v = os.environ.get("CONTROL_LEARNING_ARMS")
    return tuple(v.replace("+", ",").split(",")) if v else ARMS
SEEDS = (0, 1, 2)
EPS_TARGET = 0.1
EPS_LEVELS = (0.4, 0.3, 0.225, 0.17, 0.13, 0.1)
C_FLOOR = 40.0              # terminal floor (nats) before any estimate of p: G = 0 on failure, -C otherwise
C_MARGIN = 8.0              # adaptive floor: C = -log p_hat + C_MARGIN (p_hat: the sampler's own IS estimate)
C_RANGE = (10.0, 60.0)
DRIFT_CLIP = 50.0           # max |added drift| per component, used in sampling, loss and IS
HIDDEN = 64
LR = 1e-3
OUTER = 20                  # outer iterations per level (fresh paths each), FINAL_MULT x on the last level
FINAL_MULT = 3
PATHS_CTRL, PATHS_FREE = 256, 128   # controlled / uncontrolled paths per outer iteration
GSTEPS, BATCH = 40, 16      # Adam steps per outer iteration, paths per minibatch
LR_DECAY = (20, 0.3)        # the last 20 outer iterations of the final level use LR x 0.3
CLIP_W = 20.0               # phase-weight clip (as in reweighting_ablation)
REPS, BLOCK, N_EVAL, KILL_EVAL = 50, 50, 200, 0.05   # one evaluation task per guide
IS_PATHS = 1700             # matched cost: one exact-guide AMS run (n = 200) costs 5.1e6 steps = 1700 paths
IS_BLOCK = 50               # IS replicates per task


def variant() -> str:
    v = os.environ.get("GATED_VARIANT", "base")
    if v not in ("base", "preload"):
        raise ValueError(v)
    return v


def out_dir() -> Path:
    return Path(os.environ.get("RARE_EVENTS_OUT", "output"))/os.environ.get("CONTROL_LEARNING_DIR", "control_learning")/variant()


# Evaluation stream, seeds, reps and block sizes come from env vars (see module docstring).
# Training reads only the seed list.
EVAL_STREAMS = {"default": KEY, "main": SEED_KEYS["control_learning_main"],
                "cross_entropy": SEED_KEYS["control_learning_cross_entropy"]}


def eval_key() -> str:
    return EVAL_STREAMS[os.environ.get("CONTROL_LEARNING_EVAL", "default")]


def seeds() -> tuple:
    v = os.environ.get("CONTROL_LEARNING_SEEDS")
    return tuple(int(x) for x in v.replace("+", ",").split(",")) if v else SEEDS


def _ienv(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def _erng(*key) -> np.random.Generator:
    """Evaluation stream. Identical to ``_rng`` under the default key."""
    return np.random.default_rng(derive_seed(ROOT, eval_key(), variant(), *key))


def _rng(*key) -> np.random.Generator:
    return np.random.default_rng(derive_seed(ROOT, KEY, variant(), *key))


def base_model(eps: float = EPS_TARGET, **changes):
    return replace(gated_diffusion.chosen_model(variant() == "preload"), eps=eps, **changes)


# --------------------------------------------------------------------------- value network (numpy, float64)

def features64(model, x, y, t) -> np.ndarray:
    """``gated_diffusion.features`` in float64 (that one returns float32): (x, y, t/T, time left to each event / T)."""
    x, y, t = (np.asarray(v, dtype=float).ravel() for v in (x, y, t))
    T = model.horizon
    events = np.array([*model.edges, T])
    left = np.clip(events[None, :] - t[:, None], 0.0, None)/T
    return np.column_stack([x, y, t/T, left])


class DoobScore:
    """v(t, x, y) = MLP(standardized gated_diffusion features), callable as an AMS guide (larger = closer to failure).
    ``value_grad`` gives v, dv/dx and dv/dy analytically."""

    def __init__(self, weights, mean, scale, model_kw: dict):
        self.weights = [(np.asarray(w, float), np.asarray(b, float)) for w, b in weights]
        self.mean, self.scale = np.asarray(mean, float), np.asarray(scale, float)
        self.model_kw = dict(model_kw)       # model fields, needed for the protocol event times in the features

    @property
    def model(self):
        return gated_diffusion.KickWell(**{k: tuple(v) if isinstance(v, list) else v for k, v in self.model_kw.items()})

    def _feats(self, x, y, t):
        return (features64(self.model, x, y, t) - self.mean)/self.scale

    def value_grad(self, x, y, t):
        a = self._feats(x, y, t)
        hs = []
        for w, b in self.weights[:-1]:
            a = np.tanh(a @ w.T + b)
            hs.append(a)
        w3, b3 = self.weights[-1]
        v = (a @ w3.T + b3).ravel()
        d = np.broadcast_to(w3[0], a.shape)
        for (w, _), h in zip(reversed(self.weights[1:-1]), reversed(hs[1:])):
            d = (d*(1 - h*h)) @ w
        d = d*(1 - hs[0]**2)
        w1 = self.weights[0][0]
        g = d @ w1[:, :2]
        off = getattr(self, "offset", None)
        if off is not None:     # ce arm: per-step value offset c(t_n) (does not change the gradient)
            dt = self.model_kw["dt"]
            v = v + off[np.clip(np.rint(np.asarray(t, float)/dt).astype(np.int64), 0, len(off) - 1)]
        return v, g[:, 0]/self.scale[0], g[:, 1]/self.scale[1]

    def __call__(self, x, y, t):
        shape = np.shape(x)
        x, y, t = (np.broadcast_to(np.asarray(v, float), shape).ravel() for v in (x, y, t))
        return self.value_grad(x, y, t)[0].reshape(shape)


def learned_control(score: DoobScore, eps: float):
    """Added drift 2 eps grad v, clipped per component."""
    def control(x, y, t):
        _, gx, gy = score.value_grad(x, y, np.full(len(x), t))
        return np.clip(2*eps*gx, -DRIFT_CLIP, DRIFT_CLIP), np.clip(2*eps*gy, -DRIFT_CLIP, DRIFT_CLIP)
    return control


def exact_control(q, eps: float, h: float = 0.004):
    """Evaluation and tests only: added drift 2 eps d/dx log q of the exact committor (central difference), clipped
    like the learned control. The y-drift is 0."""
    def control(x, y, t):
        tt = np.full(len(x), t)
        d = (np.asarray(q.log(x + h, y, tt)) - np.asarray(q.log(x - h, y, tt)))/(2*h)
        return np.clip(2*eps*d, -DRIFT_CLIP, DRIFT_CLIP), np.zeros(len(x))
    return control


# --------------------------------------------------------------------------- controlled simulation and IS

def simulate(model, n: int, rng: np.random.Generator, control=None, *, lam: float = 1.0, keep: bool = False,
             chunk: int = 4096) -> dict:
    """Euler-Maruyama paths of ``model`` from x0 with added drift lam * control(x, y, t) (None: uncontrolled).

    Returns log_w (log dP/dQ along each path, exact for the discrete chain), hit (x_N > threshold), steps. With ``keep`` also X
    (n, N+1, 2) and xiP (n, N, 2), the P-noise of every step (xi + alpha sqrt(dt), alpha = drift / sigma)."""
    N, dt, sig = model.steps, model.dt, math.sqrt(2*model.eps)
    sq = math.sqrt(dt)
    codes = model.step_tilts()
    log_w, hit = np.zeros(n), np.zeros(n, dtype=bool)
    Xs, Ps = ([], []) if keep else (None, None)
    for lo in range(0, n, chunk):
        m = min(chunk, n - lo)
        x, y = np.full(m, float(model.x0[0])), np.full(m, float(model.x0[1]))
        lw = np.zeros(m)
        if keep:
            X = np.empty((m, N + 1, 2))
            P = np.empty((m, N, 2))
            X[:, 0, 0], X[:, 0, 1] = x, y
        for s in range(N):
            e = rng.standard_normal((2, m))
            bx, by = model.drift(x, y, codes[s])
            if control is not None and lam != 0.0:
                ux, uy = control(x, y, s*dt)
                ax, ay = lam*ux/sig, lam*uy/sig
                lw -= (ax*e[0] + ay*e[1])*sq + 0.5*(ax*ax + ay*ay)*dt
                bx, by = bx + sig*ax, by + sig*ay
                if keep:
                    P[:, s, 0], P[:, s, 1] = e[0] + ax*sq, e[1] + ay*sq
            elif keep:
                P[:, s, 0], P[:, s, 1] = e[0], e[1]
            x, y = x + bx*dt + sig*sq*e[0], y + by*dt + sig*sq*e[1]
            if keep:
                X[:, s + 1, 0], X[:, s + 1, 1] = x, y
        log_w[lo:lo + m], hit[lo:lo + m] = lw, x > model.threshold
        if keep:
            Xs.append(X)
            Ps.append(P)
    out = {"log_w": log_w, "hit": hit, "steps": int(n*N)}
    if keep:
        out["X"], out["xiP"] = np.concatenate(Xs), np.concatenate(Ps)
    return out


def is_stats(log_w: np.ndarray, hit: np.ndarray, p_ref: float | None = None) -> dict:
    """IS estimate of P(fail) from per-path log weights and outcomes, with relative variance per path and ESS fraction.
    ``p_ref`` (evaluation only) adds the bias."""
    n = len(log_w)
    lw = np.where(hit, log_w, -np.inf)
    out = {"paths": int(n), "hits": int(hit.sum()), "frac_hit": float(hit.mean())}
    if not hit.any():
        return {**out, "p_hat": 0.0, "rel_var": None, "ess_frac": 0.0, "log_w_sd_hits": None}
    mx = lw.max()
    z = np.exp(lw - mx)
    mean = z.mean()
    p_hat = float(math.exp(mx)*mean)
    rel_var = float(np.mean(z*z)/mean**2 - 1.0)
    ess = float(z.sum()**2/np.sum(z*z))
    out.update(p_hat=p_hat, log_p_hat=float(mx + math.log(mean)), rel_var=rel_var, rel_se=math.sqrt(max(rel_var, 0)/n),
               ess_frac=ess/n, log_w_sd_hits=float(np.std(log_w[hit])))
    if p_ref is not None:
        out["p_ref"], out["ratio"] = p_ref, p_hat/p_ref
    return out


# --------------------------------------------------------------------------- the log-variance (BSDE) loss

def residuals(z, gx, gy, xiP, hit, eps: float, dt: float, xp=np, c_floor: float = C_FLOOR):
    """rho_n = v(t_n, X_n) - G(X_N) + sum_{m >= n} [alpha_m . xi^P_m sqrt(dt) - 1/2 |alpha_m|^2 dt], alpha = clipped
    2 eps grad v / sigma. ``z, gx, gy`` (B, N): v and its gradient at steps 0..N-1. ``xiP`` (B, N, 2). ``hit`` (B,).
    Works on numpy arrays or torch tensors (``xp=torch``)."""
    sig, sq = math.sqrt(2*eps), math.sqrt(dt)
    if xp is np:
        ax, ay = np.clip(2*eps*gx, -DRIFT_CLIP, DRIFT_CLIP)/sig, np.clip(2*eps*gy, -DRIFT_CLIP, DRIFT_CLIP)/sig
    else:
        ax, ay = xp.clamp(2*eps*gx, -DRIFT_CLIP, DRIFT_CLIP)/sig, xp.clamp(2*eps*gy, -DRIFT_CLIP, DRIFT_CLIP)/sig
    r = (ax*xiP[..., 0] + ay*xiP[..., 1])*sq - 0.5*(ax*ax + ay*ay)*dt
    if xp is np:
        S = np.cumsum(r[:, ::-1], axis=1)[:, ::-1]
        G = np.where(hit, 0.0, -c_floor)
    else:
        S = xp.flip(xp.cumsum(xp.flip(r, [1]), 1), [1])
        G = xp.where(hit, xp.zeros_like(hit, dtype=z.dtype), xp.full_like(hit, -c_floor, dtype=z.dtype))
    return z - G[:, None] + S


def anchor_weights(arm: str, model) -> np.ndarray:
    """Per-step loss weights (N,). ``lv``: uniform. ``lvphase``: inverse frequency of the protocol phase (phase
    reweighting: 1/count, /median, clip 20, mean 1)."""
    N = model.steps
    if arm == "lv":
        return np.ones(N)
    if arm == "lvphase":
        from .reweighting_ablation import inverse_frequency
        return inverse_frequency(gated_diffusion.phase_index(model, np.arange(N)*model.dt), CLIP_W).astype(float)
    raise ValueError(arm)


def _torch_feats(model, X, mean, scale):
    """gated_diffusion.features in torch for full paths X (B, N, 2) at steps 0..N-1, standardized and differentiable in X."""
    import torch
    N, T = X.shape[1], model.horizon
    t = np.arange(N)*model.dt
    events = np.array([*model.edges, T])
    left = np.clip(events[None, :] - t[:, None], 0.0, None)/T
    rest = torch.tensor(np.column_stack([t/T, left]), dtype=X.dtype).expand(X.shape[0], N, -1)
    F = torch.cat([X, rest], dim=-1)
    return (F - torch.as_tensor(mean, dtype=X.dtype))/torch.as_tensor(scale, dtype=X.dtype)


def _net(n_in: int, seed: int):
    import torch
    torch.manual_seed(seed)
    return torch.nn.Sequential(torch.nn.Linear(n_in, HIDDEN), torch.nn.Tanh(), torch.nn.Linear(HIDDEN, HIDDEN),
                               torch.nn.Tanh(), torch.nn.Linear(HIDDEN, 1)).double()


def _to_score(net, mean, scale, model_kw) -> DoobScore:
    import torch
    lin = [m for m in net if isinstance(m, torch.nn.Linear)]
    return DoobScore([(m.weight.detach().numpy().copy(), m.bias.detach().numpy().copy()) for m in lin], mean, scale,
                     model_kw)


def batch_loss(net, model, mean, scale, X, xiP, hit, w, c_floor: float = C_FLOOR):
    """Weighted mean of rho^2 over a minibatch of full paths (torch)."""
    import torch
    Xt = torch.tensor(X[:, :-1], dtype=torch.float64, requires_grad=True)
    z = net(_torch_feats(model, Xt, mean, scale)).squeeze(-1)
    g = torch.autograd.grad(z.sum(), Xt, create_graph=True)[0]
    rho = residuals(z, g[..., 0], g[..., 1], torch.tensor(xiP), torch.tensor(hit), model.eps, model.dt, xp=torch,
                    c_floor=c_floor)
    wt = torch.tensor(w)
    return (rho**2*wt).sum(1).mean()/wt.sum(), rho.detach()


def _model_kw(model) -> dict:
    from dataclasses import asdict
    return asdict(model)


def _clamp_c(c: float) -> float:
    return float(min(max(c, C_RANGE[0]), C_RANGE[1]))


def train(arm: str, seed: int, log=print, *, levels=EPS_LEVELS, outer=OUTER, final_mult=FINAL_MULT,
          paths=(PATHS_CTRL, PATHS_FREE), gsteps=GSTEPS, batch=BATCH) -> list:
    """Log-variance training with a fixed eps schedule. Label-free (simulator, outcomes and noise only)."""
    import torch
    rng = _rng("train", arm, seed)
    target = base_model()
    kw = _model_kw(target)
    w_anchor = anchor_weights(arm, target)
    net, opt, mean, scale = None, None, None, None
    records, total_steps = [], 0
    folder = out_dir()/"models"
    folder.mkdir(parents=True, exist_ok=True)
    c_floor, recent = None, []
    for li, eps in enumerate(levels):
        m = base_model(eps)
        if li > 0:
            with torch.no_grad():
                last = net[-1]
                last.weight.mul_(levels[li - 1]/eps)
                last.bias.mul_(levels[li - 1]/eps)
            # floor from the previous level's IS estimate, rescaled by the large-deviation scaling log p ~ -I / eps
            st = is_stats(np.concatenate([r["log_w"] for r in recent]), np.concatenate([r["hit"] for r in recent]))
            c_floor = _clamp_c((-st["log_p_hat"] if st["hits"] else c_floor)*levels[li - 1]/eps
                               + (C_MARGIN if st["hits"] else 0.0))
            recent = []
        n_outer = outer*(final_mult if li == len(levels) - 1 else 1)
        for it in range(n_outer):
            if li == len(levels) - 1 and it == n_outer - LR_DECAY[0] and opt is not None:
                for grp in opt.param_groups:
                    grp["lr"] = LR*LR_DECAY[1]
            clock = time.perf_counter()
            score = None if net is None else _to_score(net, mean, scale, kw)
            ctrl = simulate(m, paths[0], rng, None if score is None else learned_control(score, eps), keep=True)
            free = simulate(m, paths[1], rng, None, keep=True)
            total_steps += ctrl["steps"] + free["steps"]
            X = np.concatenate([ctrl["X"], free["X"]])
            xiP = np.concatenate([ctrl["xiP"], free["xiP"]])
            hit = np.concatenate([ctrl["hit"], free["hit"]])
            if net is None:     # standardization fixed from the first (uncontrolled) batch
                S = X[:, ::10].reshape(-1, 2)
                tt = np.broadcast_to((np.arange(0, m.steps + 1, 10)*m.dt)[None, :], X[:, ::10, 0].shape).ravel()
                F = features64(target, S[:, 0], S[:, 1], tt)
                mean, scale = F.mean(axis=0), F.std(axis=0) + 1e-6
                net = _net(F.shape[1], 1000*seed + 7)
                opt = torch.optim.Adam(net.parameters(), lr=LR)
                k = int(hit.sum())        # first batch: all uncontrolled, plain Monte Carlo estimate of p
                c_floor = _clamp_c(-math.log(k/len(hit)) + C_MARGIN) if k else C_FLOOR
            recent = (recent + [ctrl])[-3:]
            sim_sec = time.perf_counter() - clock
            losses = []
            for _ in range(gsteps):
                idx = rng.choice(len(hit), size=batch, replace=False)
                opt.zero_grad()
                loss, _ = batch_loss(net, m, mean, scale, X[idx], xiP[idx], hit[idx], w_anchor, c_floor)
                loss.backward()
                opt.step()
                losses.append(float(loss.detach()))
            st = is_stats(ctrl["log_w"], ctrl["hit"])
            rec = {"arm": arm, "seed": seed, "level": li, "eps": eps, "iter": it, "frac_hit_ctrl": st["frac_hit"],
                   "frac_hit_free": float(free["hit"].mean()), "is_log_p_hat": st.get("log_p_hat"),
                   "is_rel_var": st.get("rel_var"), "is_ess_frac": st.get("ess_frac"), "c_floor": c_floor,
                   "loss_first": losses[0], "loss_last": losses[-1], "loss_mean": float(np.mean(losses)),
                   "sim_seconds": sim_sec, "seconds": time.perf_counter() - clock, "total_steps": total_steps}
            records.append(rec)
            log(json.dumps(rec))
            if not all(np.isfinite(losses)):
                raise FloatingPointError(f"non-finite loss at level {li} iter {it}")
        with open(folder/f"{arm}-{seed}-L{li}.pkl", "wb") as f:
            pickle.dump(_to_score(net, mean, scale, kw), f)
    with open(folder/f"{arm}-{seed}.pkl", "wb") as f:
        pickle.dump(_to_score(net, mean, scale, kw), f)
    records.append({"arm": arm, "seed": seed, "final": True, "train_sim_steps": total_steps})
    log(json.dumps(records[-1]))
    return records


# --------------------------------------------------------------------------- adaptive eps: lv2 and ce

EPS0, EPS_RATIO, MIN_ITERS, ADV_FRAC, MAX_OUTER2, POOL_ITERS = 0.4, 0.85, 5, 0.30, 220, 3


def ce_loss(net, model, mean, scale, X, xiP):
    """Cross-entropy (KL(Q* || Q_theta)) loss on failing paths: -mean over paths of log dQ_theta/dP =
    -sum_n [alpha_n . xi^P_n sqrt(dt) - 1/2 |alpha_n|^2 dt]. Only grad_x v enters."""
    import torch
    Xt = torch.tensor(X[:, :-1], dtype=torch.float64, requires_grad=True)
    z = net(_torch_feats(model, Xt, mean, scale)).squeeze(-1)
    g = torch.autograd.grad(z.sum(), Xt, create_graph=True)[0]
    sig, sq = math.sqrt(2*model.eps), math.sqrt(model.dt)
    ax = torch.clamp(2*model.eps*g[..., 0], -DRIFT_CLIP, DRIFT_CLIP)/sig
    ay = torch.clamp(2*model.eps*g[..., 1], -DRIFT_CLIP, DRIFT_CLIP)/sig
    P = torch.tensor(xiP)
    r = (ax*P[..., 0] + ay*P[..., 1])*sq - 0.5*(ax*ax + ay*ay)*model.dt
    return -r.sum(1).mean()


def ce_offset(score: DoobScore, model, rng, n: int = 1024) -> tuple[np.ndarray, dict]:
    """Per-step offset c_n: the likelihood-ratio-weighted mean of -rho_n (G = 0) over failing controlled paths.
    Then v + c satisfies the Ito identity on average over failing paths. Label-free."""
    r = simulate(model, n, rng, learned_control(score, model.eps), keep=True)
    f = r["hit"]
    N = model.steps
    if not f.any():
        return np.zeros(N + 1), {"offset_paths": 0}
    X, P = r["X"][f], r["xiP"][f]
    w = np.exp(r["log_w"][f] - r["log_w"][f].max())
    w /= w.sum()
    c = np.zeros(N)
    tt = np.arange(N)*model.dt
    for a in range(0, len(X), 16):     # chunks of paths to limit memory
        Xa = X[a:a + 16, :-1]
        shp = Xa[..., 0].shape
        v, gx, gy = score.value_grad(Xa[..., 0].ravel(), Xa[..., 1].ravel(), np.broadcast_to(tt, shp).ravel())
        rho = residuals(v.reshape(shp), gx.reshape(shp), gy.reshape(shp), P[a:a + 16], np.ones(shp[0], bool),
                        model.eps, model.dt)
        c -= (w[a:a + 16, None]*rho).sum(0)
    return np.append(c, c[-1]), {"offset_paths": int(f.sum()), "offset_ess": float(1/np.sum(w*w)),
                                 "offset_c0": float(c[0]), "offset_range": [float(c.min()), float(c.max())]}


def train_adaptive(arm: str, seed: int, log=print, *, max_outer=MAX_OUTER2, paths=(PATHS_CTRL, PATHS_FREE),
                   gsteps=GSTEPS, batch=BATCH, min_iters=MIN_ITERS, offset_paths=1024) -> list:
    """Training with adaptive eps: eps is multiplied by 0.85 when the controlled failure fraction over the last 3
    iterations at the level is >= 0.30 (after >= 5 iterations). The loss uses this and the previous 2 batches of the level.
    ``lv2``: log-variance loss on outcome-balanced minibatches. ``ce``: cross-entropy loss on failing paths."""
    import torch
    if arm not in ARMS2:
        raise ValueError(arm)
    rng = _rng("train2", arm, seed)
    target = base_model()
    kw = _model_kw(target)
    w_anchor = anchor_weights("lv", target)
    net = opt = mean = scale = None
    eps, level, it_level, pool, ctrl_hist, c_floor = EPS0, 0, 0, [], [], None
    records, total_steps = [], 0
    folder = out_dir()/"models"
    folder.mkdir(parents=True, exist_ok=True)
    for k in range(max_outer):
        m = base_model(eps)
        if eps == EPS_TARGET and k == max_outer - 20 and opt is not None:
            for grp in opt.param_groups:
                grp["lr"] = LR*LR_DECAY[1]
        clock = time.perf_counter()
        score = None if net is None else _to_score(net, mean, scale, kw)
        ctrl = simulate(m, paths[0], rng, None if score is None else learned_control(score, eps), keep=True)
        free = simulate(m, paths[1], rng, None, keep=True)
        total_steps += ctrl["steps"] + free["steps"]
        bt = {key: np.concatenate([ctrl[key], free[key]]) for key in ("X", "xiP", "hit", "log_w")}
        if net is None:
            S = bt["X"][:, ::10].reshape(-1, 2)
            tt = np.broadcast_to((np.arange(0, m.steps + 1, 10)*m.dt)[None, :], bt["X"][:, ::10, 0].shape).ravel()
            F = features64(target, S[:, 0], S[:, 1], tt)
            mean, scale = F.mean(axis=0), F.std(axis=0) + 1e-6
            net = _net(F.shape[1], 1000*seed + 7)
            opt = torch.optim.Adam(net.parameters(), lr=LR)
            n_hit = int(bt["hit"].sum())
            c_floor = _clamp_c(-math.log(n_hit/len(bt["hit"])) + C_MARGIN) if n_hit else C_FLOOR
        pool = (pool + [bt])[-POOL_ITERS:]
        ctrl_hist = (ctrl_hist + [{"log_w": ctrl["log_w"], "hit": ctrl["hit"]}])[-3:]   # outcomes only (memory)
        P = {key: np.concatenate([b[key] for b in pool]) for key in bt}
        fail, nofail = np.flatnonzero(P["hit"]), np.flatnonzero(~P["hit"])
        sim_sec = time.perf_counter() - clock
        losses, mode = [], "none"
        for _ in range(gsteps):
            if arm == "lv2":
                if len(fail) and len(nofail):
                    h = batch//2
                    idx = np.concatenate([rng.choice(fail, size=h, replace=len(fail) < h),
                                          rng.choice(nofail, size=batch - h, replace=len(nofail) < batch - h)])
                    mode = "balanced"
                else:
                    idx = rng.choice(len(P["hit"]), size=batch, replace=False)
                    mode = "uniform"
                opt.zero_grad()
                loss, _ = batch_loss(net, m, mean, scale, P["X"][idx], P["xiP"][idx], P["hit"][idx], w_anchor, c_floor)
            else:
                if not len(fail):
                    mode = "skip"
                    break
                lw = P["log_w"][fail]
                pw = np.exp(lw - lw.max())
                pw /= pw.sum()
                idx = fail[rng.choice(len(fail), size=batch, replace=True, p=pw)]
                mode = "ce"
                opt.zero_grad()
                loss = ce_loss(net, m, mean, scale, P["X"][idx], P["xiP"][idx])
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        st = is_stats(ctrl["log_w"], ctrl["hit"])
        rec = {"arm": arm, "seed": seed, "outer": k, "level": level, "eps": eps, "iter": it_level,
               "frac_hit_ctrl": st["frac_hit"], "frac_hit_free": float(free["hit"].mean()),
               "is_log_p_hat": st.get("log_p_hat"), "is_rel_var": st.get("rel_var"), "is_ess_frac": st.get("ess_frac"),
               "c_floor": c_floor, "pool_fail": int(len(fail)), "pool": int(len(P["hit"])), "mode": mode,
               "loss_first": losses[0] if losses else None, "loss_last": losses[-1] if losses else None,
               "loss_mean": float(np.mean(losses)) if losses else None,
               "sim_seconds": sim_sec, "seconds": time.perf_counter() - clock, "total_steps": total_steps}
        records.append(rec)
        log(json.dumps(rec))
        if losses and not all(np.isfinite(losses)):
            raise FloatingPointError(f"non-finite loss at outer {k}")
        it_level += 1
        lvl_recs = [r for r in records if r.get("level") == level]
        if (eps > EPS_TARGET and it_level >= min_iters
                and np.mean([r["frac_hit_ctrl"] for r in lvl_recs[-3:]]) >= ADV_FRAC):
            new = max(EPS_TARGET, round(eps*EPS_RATIO, 6))
            if new < EPS_TARGET*1.05:
                new = EPS_TARGET
            st = is_stats(np.concatenate([c["log_w"] for c in ctrl_hist[-3:]]),
                          np.concatenate([c["hit"] for c in ctrl_hist[-3:]]))
            c_floor = _clamp_c((-st["log_p_hat"] if st["hits"] else c_floor)*eps/new + (C_MARGIN if st["hits"] else 0.0))
            with torch.no_grad():
                net[-1].weight.mul_(eps/new)
                net[-1].bias.mul_(eps/new)
            with open(folder/f"{arm}-{seed}-L{level}.pkl", "wb") as f:
                pickle.dump(_to_score(net, mean, scale, kw), f)
            eps, level, it_level, pool, ctrl_hist = new, level + 1, 0, [], []
    score = _to_score(net, mean, scale, kw)
    info = {}
    if arm == "ce":
        off, info = ce_offset(score, base_model(eps), _rng("ce-offset", arm, seed), offset_paths)
        score.offset = off
        total_steps += offset_paths*target.steps
    with open(folder/f"{arm}-{seed}.pkl", "wb") as f:
        pickle.dump(score, f)
    last = [r for r in records if r["level"] == level][-5:]
    fin = {"arm": arm, "seed": seed, "final": True, "train_sim_steps": total_steps, "eps_end": eps,
           "levels": level + 1, "reached_target": bool(eps == EPS_TARGET),
           "final_frac_hit_ctrl_last5": float(np.mean([r["frac_hit_ctrl"] for r in last])),
           "final_ess_last5": float(np.mean([r["is_ess_frac"] or 0.0 for r in last])), **info}
    fin["trained_to_target"] = bool(fin["reached_target"] and fin["final_frac_hit_ctrl_last5"] >= 0.05)
    records.append(fin)
    log(json.dumps(fin))
    return records


# --------------------------------------------------------------------------- evaluation (uses the exact reference)

def model_names() -> list[str]:
    return [f"{a}-{s}" for a in arms() for s in seeds()]


def load(name: str) -> DoobScore:
    with open(out_dir()/"models"/f"{name}.pkl", "rb") as f:
        return pickle.load(f)


def reference() -> dict:
    """Exact chain reference (evaluation only), cached by gated_diffusion under the output root."""
    return gated_diffusion.reference(variant() == "preload")


def tasks(stage: str) -> list[dict]:
    if stage == "diag":
        return [{}]
    if stage == "eval":     # one array: the AMS tasks, then the IS tasks, then diag
        return ([{"sub": "ams", **t} for t in tasks("ams")] + [{"sub": "is", **t} for t in tasks("is")]
                + [{"sub": "diag"}])
    if stage == "train":
        return [{"arm": a, "seed": s} for a in arms() for s in seeds()]
    if stage == "ams":     # CONTROL_LEARNING_ORACLE_REPS: exact-guide runs (default: same as the models)
        bl, n_reps = _ienv("CONTROL_LEARNING_BLOCK", BLOCK), _ienv("CONTROL_LEARNING_REPS", REPS)
        n_or = _ienv("CONTROL_LEARNING_ORACLE_REPS", n_reps)
        return [{"score": n, "reps": list(range(b, min(b + bl, k)))} for n, k in [("oracle", n_or),
                *((m, n_reps) for m in model_names())] for b in range(0, k, bl)]
    if stage == "is":      # CONTROL_LEARNING_IS_REPS: IS replicates (default: CONTROL_LEARNING_REPS)
        bl, n_reps = _ienv("CONTROL_LEARNING_IS_BLOCK", IS_BLOCK), _ienv("CONTROL_LEARNING_IS_REPS", _ienv("CONTROL_LEARNING_REPS", REPS))
        return [{"score": n, "reps": list(range(b, min(b + bl, n_reps)))} for n in ["exact", *model_names()]
                for b in range(0, n_reps, bl)]
    if stage == "eval-nodiag":    # AMS and IS only
        return [{"sub": "ams", **t} for t in tasks("ams")] + [{"sub": "is", **t} for t in tasks("is")]
    raise ValueError(stage)


def _task_name(task: dict) -> str:
    return f"{task['score']}-{task['reps'][0]:03d}"


def _task_done(stage: str, task: dict) -> bool:
    return (out_dir()/stage/f"{_task_name(task)}.jsonl").exists()


def _write(folder: Path, name, rows: list) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    name = f"{name:05d}" if isinstance(name, int) else str(name)
    tmp = folder/f".{name}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")
    tmp.replace(folder/f"{name}.jsonl")


def run(stage: str, index: int) -> None:
    from . import four_well
    task = tasks(stage)[index]
    if stage in ("eval", "eval-nodiag"):
        sub = task["sub"]
        return run(sub, 0 if sub == "diag" else tasks(sub).index({k: v for k, v in task.items() if k != "sub"}))
    if stage in ("ams", "is") and _task_done(stage, task):
        print(f"skip: {stage} {task['score']} reps from {task['reps'][0]} already written")
        return
    if stage == "train":
        done = out_dir()/"models"/f"{task['arm']}-{task['seed']}.pkl"
        if done.exists() and (out_dir()/"train"/f"{task['arm']}-{task['seed']}.jsonl").exists():
            print(f"skip: {done} and its training record exist")
            return
        rows = (train_adaptive if task["arm"] in ARMS2 else train)(task["arm"], task["seed"])
    elif stage == "diag":
        rows = [diag()]
    elif stage == "ams":
        model = base_model()
        p = reference()["p"]
        score = reference()["committor"] if task["score"] == "oracle" else load(task["score"])
        rows = []
        for rep in task["reps"]:
            e = four_well.ams(model, N_EVAL, score, _erng("ams", task["score"], rep), kill=KILL_EVAL)
            rows.append({"score": task["score"], "rep": rep, "p": p, "value": e.value, "steps": e.steps,
                         "seconds": e.seconds})
    elif stage == "is":
        model = base_model()
        ref = reference()
        ctl = (exact_control(ref["committor"], model.eps) if task["score"] == "exact"
               else learned_control(load(task["score"]), model.eps))
        rows, lw_all, hit_all = [], [], []
        for rep in task["reps"]:
            clock = time.perf_counter()
            r = simulate(model, IS_PATHS, _erng("is", task["score"], rep), ctl)
            st = is_stats(r["log_w"], r["hit"], ref["p"])
            rows.append({"score": task["score"], "rep": rep, "p": ref["p"], "value": st["p_hat"], "steps": r["steps"],
                         "seconds": time.perf_counter() - clock, **{k: st.get(k) for k in
                                                                     ("frac_hit", "rel_var", "ess_frac")}})
            lw_all.append(r["log_w"])
            hit_all.append(r["hit"])
        (out_dir()/"is_paths").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_dir()/"is_paths"/f"{task['score']}-{task['reps'][0]:03d}.npz", score=task["score"], reps=task["reps"],
                            log_w=np.concatenate(lw_all), hit=np.concatenate(hit_all))
    else:
        raise ValueError(stage)
    if stage in ("ams", "is"):      # keyed by guide, so evaluations of different arm sets never collide
        name = f"{task['score']}-{task['reps'][0]:03d}"
    elif stage == "diag":
        name = "diag-" + "+".join(arms())
    elif stage == "train":
        name = f"{task['arm']}-{task['seed']}"
    else:
        name = f"{index:05d}"
    _write(out_dir()/stage, name, rows)


def diag() -> dict:
    """Evaluation only: path overlap and Dpath (gated_diffusion_learned.hdiag) of the final models, and the RMSE of
    v - log q by region on the states visited by the exact guide."""
    os.environ.setdefault("GATED_VARIANT", variant())
    from . import gated_diffusion_learned as sd
    if sd.VARIANT != variant():
        raise RuntimeError("GATED_VARIANT mismatch")
    names = [n for n in model_names() if (out_dir()/"models"/f"{n}.pkl").exists()]
    orig = sd._score
    sd._score = lambda n: load(n)
    try:
        res = sd.hdiag(names=names)
    finally:
        sd._score = orig
    q = reference()["committor"]
    S = sd.oracle_states(key=("diag-states",))
    lq = np.asarray(q.log(*S.T), float)
    reg = sd.regions(S)
    above = lq > -20.0
    res["value_error"] = {}
    for n in names:
        e = load(n)(*S.T) - lq
        res["value_error"][n] = {"rmse_logq_above_-20": float(np.sqrt(np.mean(e[above]**2))),
                                 **{f"median_err_{k}": float(np.median(e[m_])) for k, m_ in reg.items() if m_.any()}}
    res["variant"] = variant()
    return res


# --------------------------------------------------------------------------- summaries

LOG_FLOOR = math.log(1e-3)


def _rows(folder: Path) -> list[dict]:
    return [json.loads(l) for p in sorted(folder.glob("*.jsonl")) for l in p.read_text().splitlines()]


def _summ(v) -> dict:
    v = np.asarray(v, float)
    return {"reps": int(len(v)), "within_2x": float(np.mean((v > .5) & (v < 2))), "zeros": float(np.mean(v == 0)),
            "median": float(np.median(v)), "mean": float(v.mean()),
            "sd_log": float(np.std(np.maximum(np.log(np.maximum(v, 1e-300)), LOG_FLOOR)))}


def _groups(stage: str) -> dict:
    g: dict = {}
    for r in _rows(out_dir()/stage):
        g.setdefault(r["score"], []).append(r)
    return {k: sorted(v, key=lambda r: r["rep"]) for k, v in g.items()}


def _degraded(e: dict, ref: dict) -> bool:
    return bool(e["sd_log"] >= 2*ref["sd_log"] or e["within_2x"] <= ref["within_2x"] - 0.15)


def _is_regroup(name: str, steps_per_rep: float, p: float) -> dict | None:
    """IS replicates re-cut from the stored per-path outcomes at a different budget (steps per replicate)."""
    files = sorted((out_dir()/"is_paths").glob("*.npz"))
    lw, hit = [], []
    for f in files:
        d = np.load(f)
        if str(d["score"]) == name:
            lw.append(d["log_w"])
            hit.append(d["hit"])
    if not lw:
        return None
    lw, hit = np.concatenate(lw), np.concatenate(hit)
    m = max(1, int(round(steps_per_rep/base_model().steps)))
    k = len(lw)//m
    vals = [is_stats(lw[i*m:(i + 1)*m], hit[i*m:(i + 1)*m])["p_hat"]/p for i in range(k)]
    return {"paths_per_rep": m, **_summ(vals)}


def hill_alpha(log_w: np.ndarray, frac: float = 0.01) -> float | None:
    """Hill tail index of the weights from their logs, on the top ``frac`` order statistics."""
    x = np.sort(np.asarray(log_w, float))[::-1]
    k = max(2, int(math.ceil(frac*len(x))))
    if len(x) <= k:
        return None
    return float(k/np.sum(x[:k] - x[k]))


def _pack_worker(args):
    v, stage, index = args
    os.environ["GATED_VARIANT"] = v
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass
    clock = time.perf_counter()
    try:
        run(stage, index)
        return v, stage, index, "ok", time.perf_counter() - clock
    except Exception as exc:     # a failed task does not stop the others and reruns next time
        import traceback
        traceback.print_exc()
        return v, stage, index, f"error: {exc!r}", time.perf_counter() - clock


def pack(stage: str, workers: int, variants=("base", "preload"), scores=None) -> None:
    """Run every unfinished task of ``stage`` for the given variants in a process pool (one fresh process per task),
    largest first. ``scores``: restrict ams/is tasks to these guide names. Finished tasks are skipped."""
    import multiprocessing as mp
    jobs = []
    for v in variants:
        os.environ["GATED_VARIANT"] = v
        for i, t in enumerate(tasks(stage)):
            if scores is not None and t.get("score") is not None and t["score"] not in scores:
                continue
            sub = t.get("sub", stage)
            if sub in ("ams", "is") and _task_done(sub, {k: x for k, x in t.items() if k != "sub"}):
                continue
            if stage == "train" and (out_dir()/"models"/f"{t['arm']}-{t['seed']}.pkl").exists() and \
                    (out_dir()/"train"/f"{t['arm']}-{t['seed']}.jsonl").exists():
                continue
            weight = 3 if stage == "train" else 2 if (t.get("sub") == "ams" and t.get("score") not in ("oracle",)) else 1
            jobs.append((weight, (v, stage, i)))
    jobs = [j for _, j in sorted(jobs, key=lambda z: -z[0])]
    print(json.dumps({"pack": stage, "tasks": len(jobs), "workers": workers}), flush=True)
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(_pack_worker, jobs):
            print(json.dumps({"done": r[:3], "status": r[3], "seconds": round(r[4], 1)}), flush=True)


def _cluster_ci(per_model: list, rng: np.random.Generator, boots: int = 2000) -> list:
    """95% CI of pooled within-2x: resample models (seeds), then runs within each resampled model."""
    vals = []
    for _ in range(boots):
        pick = rng.integers(len(per_model), size=len(per_model))
        hits = []
        for i in pick:
            x = per_model[i]
            hits.append(x[rng.integers(len(x), size=len(x))])
        h = np.concatenate(hits)
        vals.append(np.mean((h > .5) & (h < 2)))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def report() -> dict:
    """Main evaluation of the lv2 arm for this variant: per-model AMS accuracy over 200 runs, a degraded flag against
    the exact guide (sd of log >= 2x, or within-2x 0.15 lower), IS accuracy and tail index, pooled within-2x with a
    cluster-bootstrap CI, and training records."""
    p = reference()["p"]
    ams, isg = _groups("ams"), _groups("is")
    names = model_names()
    out = {"variant": variant(), "models": names, "ams": {}, "is": {}}
    for k, rs in ams.items():
        out["ams"][k] = {**_summ([r["value"]/r["p"] for r in rs]), "mean_steps": float(np.mean([r["steps"] for r in rs]))}
    pooled: dict = {}
    for f in sorted((out_dir()/"is_paths").glob("*.npz")):
        d = np.load(f)
        pooled.setdefault(str(d["score"]), []).append((d["log_w"], d["hit"]))
    for k, rs in isg.items():
        v = np.array([r["value"]/r["p"] for r in rs])
        e = {**_summ(v), "median_of_replicate_means": float(np.median(v)), "mean_steps": float(np.mean([r["steps"] for r in rs]))}
        if k in pooled:
            lw = np.concatenate([a for a, _ in pooled[k]])
            hit = np.concatenate([b for _, b in pooled[k]])
            st = is_stats(lw, hit, p)
            e.update(pooled_ratio=st.get("ratio"), pooled_paths=st["paths"], frac_hit=st["frac_hit"],
                     hill_alpha_top1=hill_alpha(lw[hit]))
        out["is"][k] = e
    o = out["ams"].get("oracle")
    table = {}
    for k in names:
        row = {}
        if o is not None and k in out["ams"]:
            a = out["ams"][k]
            row.update(ams_reps=a["reps"], ams_within_2x=a["within_2x"], ams_sd_ratio=a["sd_log"]/o["sd_log"],
                       degraded=_degraded(a, o), ams_cost_vs_oracle=a["mean_steps"]/o["mean_steps"])
        if k in out["is"]:
            row.update(is_within_2x=out["is"][k]["within_2x"], is_median=out["is"][k]["median_of_replicate_means"],
                       is_hill=out["is"][k].get("hill_alpha_top1"))
            if "ams_within_2x" in row:
                row["q3_d"] = row["is_within_2x"] - row["ams_within_2x"]
        table[k] = row
    out["table"] = table
    have = [k for k in names if "degraded" in table[k]]
    out["n_models_graded"] = len(have)
    out["n_degraded"] = int(sum(table[k]["degraded"] for k in have))
    if o is not None and have:
        per = [np.array([r["value"]/r["p"] for r in ams[k]]) for k in have]
        out["pooled_within_2x"] = float(np.mean(np.concatenate([(x > .5) & (x < 2) for x in per])))
        out["pooled_within_2x_ci95"] = _cluster_ci(per, np.random.default_rng(20261206))
        out["oracle_within_2x_minus_0.15"] = o["within_2x"] - 0.15
    tr = [r for r in _rows(out_dir()/"train") if r.get("final")]
    out["train_steps"] = {f"{r['arm']}-{r['seed']}": r["train_sim_steps"] for r in tr}
    out["train_final"] = {f"{r['arm']}-{r['seed']}": {k: r.get(k) for k in ("eps_end", "final_frac_hit_ctrl_last5",
                                                                           "final_ess_last5")}
                          for r in tr}
    return out


# --------------------------------------------------------------------------- main evaluation of the cross-entropy arm

ESS_RESTART = 0.05     # selection (B): keep a training run if final_ess_last5 >= 0.05
COLLAPSE_W2X = 0.1     # collapse: AMS within 2x < 0.1


def _clopper_pearson(k: int, n: int, a: float = 0.05) -> list:
    from scipy.stats import beta
    lo = 0.0 if k == 0 else float(beta.ppf(a/2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a/2, k + 1, n - k))
    return [lo, hi]


def _ce_variant() -> dict:
    """Per-variant summary of the cross-entropy arm: per-model AMS/IS summaries, degraded flags, training ESS and
    steps."""
    p = reference()["p"]
    ams, isg = _groups("ams"), _groups("is")
    o = _summ([r["value"]/r["p"] for r in ams["oracle"]]) if "oracle" in ams else None
    if o is not None:
        o["mean_steps"] = float(np.mean([r["steps"] for r in ams["oracle"]]))
    ex = _summ([r["value"]/r["p"] for r in isg["exact"]]) if "exact" in isg else None
    pooled: dict = {}
    for f in sorted((out_dir()/"is_paths").glob("*.npz")):
        d = np.load(f)
        pooled.setdefault(str(d["score"]), []).append((d["log_w"], d["hit"]))
    tr = {f"{r['arm']}-{r['seed']}": r for r in _rows(out_dir()/"train") if r.get("final")}
    models = {}
    for k in model_names():
        m = {"seed": int(k.split("-")[1]), "trained": k in tr}
        if k in tr:
            m.update(final_ess_last5=tr[k].get("final_ess_last5"), train_steps=tr[k]["train_sim_steps"],
                     eps_end=tr[k].get("eps_end"), final_frac_hit_ctrl_last5=tr[k].get("final_frac_hit_ctrl_last5"))
            m["kept_B"] = bool(m["final_ess_last5"] is not None and m["final_ess_last5"] >= ESS_RESTART)
        if k in ams and o is not None:
            v = np.array([r["value"]/r["p"] for r in ams[k]])
            a = _summ(v)
            m.update(ams=a, ams_values=v, degraded=_degraded(a, o), collapse=bool(a["within_2x"] < COLLAPSE_W2X),
                     ams_cost_vs_oracle=float(np.mean([r["steps"] for r in ams[k]]))/o["mean_steps"])
        if k in isg:
            v = np.array([r["value"]/r["p"] for r in isg[k]])
            e = {**_summ(v), "median_of_replicate_means": float(np.median(v))}
            if k in pooled:
                lw = np.concatenate([a_ for a_, _ in pooled[k]])
                hit = np.concatenate([b_ for _, b_ in pooled[k]])
                e["hill_alpha_top1"] = hill_alpha(lw[hit]) if hit.any() else None
            if ex is not None:
                e["degraded_vs_exact_is"] = _degraded(e, ex)
            m["is"] = e
            if "ams" in m:
                m["q3_d"] = e["within_2x"] - m["ams"]["within_2x"]
        models[k] = m
    return {"variant": variant(), "p": p, "oracle_ams": o, "exact_is": ex, "models": models}


def _selection_summary(sel: list, models: dict, o: dict, n_slots: int = 6) -> dict:
    """Degraded count over a selection of models (missing slots counted as degraded) and pooled within-2x."""
    deg = [models[k]["degraded"] for k in sel]
    missing = n_slots - len(sel)
    n_deg = int(sum(deg)) + missing
    out = {"models": sel, "missing_slots_counted_degraded": missing, "n_degraded": n_deg}
    per = [models[k]["ams_values"] for k in sel]
    if per:
        out["pooled_within_2x"] = float(np.mean(np.concatenate([(x > .5) & (x < 2) for x in per])))
        out["pooled_within_2x_ci95"] = _cluster_ci(per, np.random.default_rng(20261206))
        out["oracle_within_2x_minus_0.15"] = o["within_2x"] - 0.15
    return out


def report_ce(variants=("base", "preload")) -> dict:
    """Main evaluation of the cross-entropy arm: per variant, selections (A) the first six trainings and (B) the first
    six trainings with final ESS >= ESS_RESTART. Also the collapse rate (Clopper-Pearson), the accuracy of the ESS
    collapse detector, pooled within-2x with cluster-bootstrap CIs, IS minus AMS within-2x (q3_d) and cost."""
    out, allm = {"variants": {}}, []
    for v in variants:
        os.environ["GATED_VARIANT"] = v
        f = _ce_variant()
        ms, o = f["models"], f["oracle_ams"]
        order = sorted(ms, key=lambda k: ms[k]["seed"])
        graded = [k for k in order if "degraded" in ms[k]]
        res = {"oracle_ams": o, "exact_is": f["exact_is"], "n_trained": sum(ms[k]["trained"] for k in order),
               "n_graded": len(graded)}
        if o is not None and len(graded) == len(order):
            first6 = order[:6]
            res["A"] = _selection_summary(first6, ms, o)
            consumed, kept = [], []
            for k in order:
                consumed.append(k)
                if ms[k].get("kept_B"):
                    kept.append(k)
                    if len(kept) == 6:
                        break
            res["B"] = _selection_summary(kept, ms, o)
            res["B"]["trainings_consumed"] = len(consumed)
            res["B"]["train_steps_per_model"] = float(sum(ms[k]["train_steps"] for k in consumed)/6)
        res["per_model"] = {k: {kk: vv for kk, vv in m.items() if kk != "ams_values"} for k, m in ms.items()}
        out["variants"][v] = res
        allm += [m for m in ms.values() if "collapse" in m and "final_ess_last5" in m]
    n = len(allm)
    if n:
        k = sum(m["collapse"] for m in allm)
        flag = [m["final_ess_last5"] < ESS_RESTART for m in allm]
        col = [m["collapse"] for m in allm]
        tp = sum(a and b for a, b in zip(flag, col))
        tn = sum((not a) and (not b) for a, b in zip(flag, col))
        out["collapse"] = {"collapsed": int(k), "trainings": n, "rate": k/n, "clopper_pearson_95": _clopper_pearson(k, n)}
        out["detector"] = {"threshold": ESS_RESTART, "flagged": int(sum(flag)),
                           "sensitivity": (tp/sum(col)) if sum(col) else None,
                           "specificity": (tn/(n - sum(col))) if n - sum(col) else None, "tp": tp, "tn": tn}
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("tasks", "run", "pack", "report", "report-ce"))
    ap.add_argument("stage", nargs="?", default="ams")
    ap.add_argument("index", nargs="?", type=int)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--variants", default="base+preload")
    ap.add_argument("--scores", default=None)
    a = ap.parse_args(argv)
    if a.command == "pack":
        pack(a.stage, a.workers, tuple(a.variants.split("+")), None if a.scores is None else set(a.scores.split("+")))
    elif a.command == "report":
        print(json.dumps(report(), indent=1, default=str))
    elif a.command == "report-ce":
        print(json.dumps(report_ce(tuple(a.variants.split("+"))), indent=1, default=str))
    elif a.command == "tasks":
        print(len(tasks(a.stage)))
    elif a.command == "run":
        run(a.stage, a.index)


if __name__ == "__main__":
    # Run through the importable module so that pickled guides load from any entry point.
    from studies.rare_events.control_learning import main as _main
    _main(sys.argv[1:])
