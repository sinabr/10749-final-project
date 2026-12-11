"""Control learning on the 16-dimensional gated diffusion (report Section 4.5).

A port of ``control_learning.train_adaptive("lv2")`` (control learning with a terminal-value rule and noise annealing)
plus the per-step time offset (``time_offset``). It needs no labels. It uses only the public ``gated16d`` interface
(``make_env``, x0, the protocol schedule, the failure indicator and ``Env.advance``) and simulated outcomes.

The value network v(X, t) approximates log q from 24 inputs (X, t/T, times to gate open, gate close and the horizon,
the gate clock and a phase one-hot). The control is u = 2 eps grad_X v, clipped to |u| <= 50. Arms: ``lv2`` (ambient
features) and ``lv2proj`` (two projected features from ``gated16d.public_projection``, first round only).

Run: ``python -m studies.rare_events.gated16d_control_learning train <task>`` trains first-round task TASKS[task] =
(arm, variant, seed). The environment variable CONTROL_ENERGY_PENALTY sets the control-energy penalty (default 0).
``train-main <i>`` trains main-evaluation seed MAIN_TASKS[i] with penalty 0.1 on "ou".
Models: $RARE_EVENTS_OUT/gated16d/lv2/models/<arm>-<variant>-<seed>.pkl. Training records: .../train/*.jsonl.
"""
from __future__ import annotations

import json
import math
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

from . import gated16d as H
from .control_learning import (ADV_FRAC, C_FLOOR, C_MARGIN, C_RANGE, EPS0, EPS_RATIO, EPS_TARGET, GSTEPS, HIDDEN, LR,
                      LR_DECAY, MAX_OUTER2, MIN_ITERS, PATHS_CTRL, PATHS_FREE, POOL_ITERS)
from stochsim.streams import derive_seed
from studies.rare_events.common import SEED_KEYS

ROOT = 20261207
KEY = SEED_KEYS["gated16d_control_learning"]
SEEDS = (0, 1, 2)
ARMS = ("lv2", "lv2proj")
OFFSET_PATHS = 1024
#: The added drift u = 2 eps grad v is clipped in Euclidean norm to U_CLIP (50, the 1-D bound
#: control_learning.DRIFT_CLIP). Minibatches have 64 paths (32 failing, 32 not).
U_CLIP = 50.0
BATCH = 64


def out_dir() -> Path:
    return Path(os.environ.get("RARE_EVENTS_OUT", "output"))/"gated16d"/"lv2"


def _rng(*key) -> np.random.Generator:
    return np.random.default_rng(derive_seed(ROOT, KEY, *key))


# Features and the value network

def time_features(env: H.Env, t: np.ndarray) -> np.ndarray:
    """(t/T, left to gate open, left to gate close, left to horizon (/T), gate clock, phase one-hot (3))."""
    t = np.asarray(t, float).ravel()
    T, dt = env.horizon, env.dt
    t_open, t_close = env.gate[0]*dt, env.gate[1]*dt
    left = np.clip(np.array([t_open, t_close, T])[None, :] - t[:, None], 0.0, None)/T
    clock = np.clip((t - t_open)/(t_close - t_open), 0.0, 1.0)
    ph = np.where(t + 1e-9 < t_open, 0, np.where(t + 1e-9 < t_close, 1, 2))
    return np.column_stack([t/T, left, clock, np.eye(3)[ph]])


def features(env: H.Env, X, t, A=None, c=None) -> np.ndarray:
    """(Z, time features) with Z = X A^T + c (ambient arm: A = I, c = 0)."""
    X = np.asarray(X, float).reshape(-1, env.d)
    Z = X if A is None else X @ A.T + c
    return np.column_stack([Z, time_features(env, t)])


def clip_norm(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """u scaled to Euclidean norm <= U_CLIP (rows), and whether each row was clipped."""
    n = np.linalg.norm(u, axis=-1, keepdims=True)
    f = np.minimum(1.0, U_CLIP/np.maximum(n, 1e-300))
    return u*f, (f[..., 0] < 1.0)


class LV2Score:
    """v(X, t) = MLP(standardized features) + offset(step). Callable as an AMS guide."""

    def __init__(self, weights, mean, scale, proto: dict, offset=None, A=None, c=None):
        self.weights = [(np.asarray(w, float), np.asarray(b, float)) for w, b in weights]
        self.mean, self.scale = np.asarray(mean, float), np.asarray(scale, float)
        self.proto = dict(proto)              # d, dt, horizon, gate: what ``time_features`` needs
        self.offset = None if offset is None else np.asarray(offset, float)
        self.A = None if A is None else np.asarray(A, float)
        self.c = None if c is None else np.asarray(c, float)

    def _env_like(self):
        class P:
            pass
        p = P()
        p.d, p.dt, p.horizon, p.gate = self.proto["d"], self.proto["dt"], self.proto["horizon"], tuple(self.proto["gate"])
        return p

    def value_grad(self, X, t, *, raw: bool = False):
        k = self.proto["d"] if self.A is None else self.A.shape[0]
        a = (features(self._env_like(), X, t, self.A, self.c) - self.mean)/self.scale
        hs = []
        for w, b in self.weights[:-1]:
            a = np.tanh(a @ w.T + b)
            hs.append(a)
        w3, b3 = self.weights[-1]
        v = (a @ w3.T + b3).ravel()
        g = np.broadcast_to(w3[0], a.shape)
        for (w, _), hh in zip(reversed(self.weights[1:-1]), reversed(hs[1:])):
            g = (g*(1 - hh*hh)) @ w
        g = g*(1 - hs[0]**2)
        g = (g @ self.weights[0][0][:, :k])/self.scale[:k]
        if self.A is not None:
            g = g @ self.A
        if self.offset is not None and not raw:
            step = np.clip(np.rint(np.asarray(t, float).ravel()/self.proto["dt"]).astype(np.int64), 0, len(self.offset) - 1)
            v = v + self.offset[step]
        return v, g

    def __call__(self, X, t):
        X = np.asarray(X, float)
        shape = X.shape[:-1]
        t = np.broadcast_to(np.asarray(t, float), shape)
        return self.value_grad(X.reshape(-1, X.shape[-1]), t.ravel())[0].reshape(shape)


def _proto(env: H.Env) -> dict:
    return {"d": env.d, "dt": env.dt, "horizon": env.horizon, "gate": list(env.gate)}


def _net(n_in: int, seed: int):
    import torch
    torch.manual_seed(seed)
    return torch.nn.Sequential(torch.nn.Linear(n_in, HIDDEN), torch.nn.Tanh(), torch.nn.Linear(HIDDEN, HIDDEN),
                               torch.nn.Tanh(), torch.nn.Linear(HIDDEN, 1)).double()


def _to_score(net, mean, scale, env, A=None, c=None) -> LV2Score:
    import torch
    lin = [m for m in net if isinstance(m, torch.nn.Linear)]
    return LV2Score([(m.weight.detach().numpy().copy(), m.bias.detach().numpy().copy()) for m in lin], mean, scale,
                    _proto(env), A=A, c=c)


# Controlled simulation (exact importance weights for the discrete chain)

def simulate(env: H.Env, n: int, rng: np.random.Generator, score: LV2Score | None = None, *, keep: bool = False,
             chunk: int = 512) -> dict:
    """Paths from x0 with added drift clip(2 eps grad v) (None: uncontrolled). log_w = log dP/dQ, exact for the
        discrete chain. With ``keep`` also returns X (n, N+1, d) and xiP (n, N, d), the P-noise of every step.
    """
    N, dt, d = env.steps, env.dt, env.d
    sig = env.noise_scale/math.sqrt(dt)
    eps = sig*sig/2
    sq = math.sqrt(dt)
    log_w, hit = np.zeros(n), np.zeros(n, dtype=bool)
    clipped = 0
    Xs, Ps = ([], []) if keep else (None, None)
    for lo in range(0, n, chunk):
        m = min(chunk, n - lo)
        X = env.reset(m)
        lw = np.zeros(m)
        if keep:
            XX = np.empty((m, N + 1, d))
            PP = np.empty((m, N, d))
            XX[:, 0] = X
        for s in range(N):
            e = rng.standard_normal((m, d))
            u = None
            if score is not None:
                _, g = score.value_grad(X, np.full(m, s*dt), raw=True)
                u, cl = clip_norm(2*eps*g)
                clipped += int(cl.sum())
                a = u/sig
                lw -= (a*e).sum(1)*sq + 0.5*(a*a).sum(1)*dt
                if keep:
                    PP[:, s] = e + a*sq
            elif keep:
                PP[:, s] = e
            X = env.advance(X, s, u, e)
            if keep:
                XX[:, s + 1] = X
        log_w[lo:lo + m], hit[lo:lo + m] = lw, env.failed(X)
        if keep:
            Xs.append(XX)
            Ps.append(PP)
    out = {"log_w": log_w, "hit": hit, "steps": int(n*N), "clip_frac": clipped/(n*N)}
    if keep:
        out["X"], out["xiP"] = np.concatenate(Xs), np.concatenate(Ps)
    return out


def is_stats(log_w, hit) -> dict:
    n = len(log_w)
    out = {"paths": int(n), "hits": int(hit.sum()), "frac_hit": float(hit.mean())}
    if not hit.any():
        return {**out, "log_p_hat": None, "ess_frac": 0.0}
    lw = np.where(hit, log_w, -np.inf)
    mx = lw.max()
    z = np.exp(lw - mx)
    return {**out, "log_p_hat": float(mx + math.log(z.mean())), "ess_frac": float(z.sum()**2/np.sum(z*z)/n)}


# Loss (torch)

def _torch_feats(env, X, mean, scale, A=None, c=None):
    import torch
    N = X.shape[1]
    tf = torch.tensor(time_features(env, np.arange(N)*env.dt), dtype=X.dtype).expand(X.shape[0], N, -1)
    Z = X if A is None else X @ torch.tensor(A.T, dtype=X.dtype) + torch.tensor(c, dtype=X.dtype)
    F = torch.cat([Z, tf], dim=-1)
    return (F - torch.as_tensor(mean, dtype=X.dtype))/torch.as_tensor(scale, dtype=X.dtype)


def batch_loss(net, env, eps, mean, scale, X, xiP, hit, c_floor, A=None, c=None, reg_lam: float = 0.0):
    """Mean over paths and steps of rho_n^2, with rho as in control_learning.residuals in D dimensions and the
        clipped control, plus the control-energy penalty reg_lam * mean |u|^2 / U^2.
    """
    import torch
    Xt = torch.tensor(X[:, :-1], dtype=torch.float64, requires_grad=True)
    z = net(_torch_feats(env, Xt, mean, scale, A, c)).squeeze(-1)
    g = torch.autograd.grad(z.sum(), Xt, create_graph=True)[0]
    sig, sq = math.sqrt(2*eps), math.sqrt(env.dt)
    u = 2*eps*g
    nrm = torch.linalg.vector_norm(u, dim=-1, keepdim=True)
    u = u*torch.clamp(U_CLIP/torch.clamp(nrm, min=1e-300), max=1.0)
    a = u/sig
    r = (a*torch.tensor(xiP)).sum(-1)*sq - 0.5*(a*a).sum(-1)*env.dt
    S = torch.flip(torch.cumsum(torch.flip(r, [1]), 1), [1])
    G = torch.where(torch.tensor(hit), torch.zeros(len(hit), dtype=z.dtype), torch.full((len(hit),), -c_floor,
                                                                                        dtype=z.dtype))
    rho = z - G[:, None] + S
    loss = (rho**2).mean()
    if reg_lam:
        loss = loss + reg_lam*((u*u).sum(-1)/U_CLIP**2).mean()
    return loss


def _clamp_c(c: float) -> float:
    return float(min(max(c, C_RANGE[0]), C_RANGE[1]))


def init_floor(env: H.Env, rng, hit0: np.ndarray, *, batch: int = 384, max_paths: int = 3840, min_hits: int = 5):
    """Initial terminal floor without labels. Pools uncontrolled batches of 384 until at least 5 failures or 3840
        paths. C = -log(hits / paths) + C_MARGIN, or -log(1 / (2 paths)) + C_MARGIN with no failure, clamped to C_RANGE.
    """
    hits, paths, extra = int(hit0.sum()), int(len(hit0)), 0
    while hits < min_hits and paths < max_paths:
        r = simulate(env, batch, rng, None)
        hits, paths, extra = hits + int(r["hit"].sum()), paths + batch, extra + r["steps"]
    c = -math.log(hits/paths) + C_MARGIN if hits else -math.log(1/(2*paths)) + C_MARGIN
    return _clamp_c(c), {"init_hits": hits, "init_paths": paths, "init_c_floor": _clamp_c(c), "init_extra_steps": extra}


# Time offset (time_offset.offsets["ceoff"])

def path_terms(score: LV2Score, X, xiP, eps: float, dt: float, chunk: int = 16):
    """Raw v(t_n, X_n) and suffix sums S_n = sum_{m>=n} [a.xiP sqrt(dt) - |a|^2 dt / 2], both (B, N)."""
    B, N = X.shape[0], X.shape[1] - 1
    sig, sq = math.sqrt(2*eps), math.sqrt(dt)
    V, S = np.empty((B, N)), np.empty((B, N))
    tt = np.arange(N)*dt
    for lo in range(0, B, chunk):
        Xa = X[lo:lo + chunk, :-1]
        k = Xa.shape[0]
        v, g = score.value_grad(Xa.reshape(-1, Xa.shape[-1]), np.tile(tt, k), raw=True)
        a = clip_norm(2*eps*g)[0].reshape(k, N, -1)/sig
        r = (a*xiP[lo:lo + chunk]).sum(-1)*sq - 0.5*(a*a).sum(-1)*dt
        V[lo:lo + k] = v.reshape(k, N)
        S[lo:lo + k] = np.cumsum(r[:, ::-1], axis=1)[:, ::-1]
    return V, S


def ceoff(score: LV2Score, env: H.Env, rng, n: int = OFFSET_PATHS) -> tuple[np.ndarray | None, dict]:
    eps = (env.noise_scale**2)/(2*env.dt)
    r = simulate(env, n, rng, score, keep=True)
    hit = r["hit"]
    if not hit.any():
        return None, {"offset_paths": 0, "offset_steps": r["steps"]}
    V, S = path_terms(score, r["X"][hit], r["xiP"][hit], eps, env.dt)
    w = np.exp(r["log_w"][hit] - r["log_w"][hit].max())
    w /= w.sum()
    c = -(w[:, None]*(V + S)).sum(0)
    return np.append(c, c[-1]), {"offset_paths": int(hit.sum()), "offset_ess": float(1/np.sum(w*w)),
                                 "offset_range": [float(c.min()), float(c.max())], "offset_steps": r["steps"]}


# Training (port of control_learning.train_adaptive)

def featurizer(arm: str, variant: str):
    """Ambient arm: no feature map. lv2proj: the two features (w . X, d(X)) of ``gated16d.public_projection``,
        which evaluates the drift at setup only.
    """
    if arm == "lv2":
        return None, None, 0
    if arm == "lv2proj":
        A, c = H.public_projection(H.make_env(variant, eps=EPS_TARGET))
        return A, c, 0
    raise ValueError(arm)


def train(variant: str, seed: int, log=print, *, arm: str = "lv2", max_outer=MAX_OUTER2,
          paths=(PATHS_CTRL, PATHS_FREE), gsteps=GSTEPS, batch=BATCH, min_iters=MIN_ITERS,
          offset_paths=OFFSET_PATHS, tag: str = "", fixed_eps: float | None = None, reg_lam: float = 0.0,
          reg_until_eps: float = 0.2, hook=None, save: bool = True) -> dict:
    """Port of control_learning.train_adaptive("lv2") on the public Env. ``fixed_eps`` turns off annealing.
        ``hook(score, ctrl_batch, eps)`` is called after each outer iteration for diagnostics only. Training never
        reads its output. ``reg_lam`` applies while eps > ``reg_until_eps``.
    """
    import torch
    rng = _rng("train", arm, variant, seed)
    A, c, _ = featurizer(arm, variant)
    net = opt = mean = scale = None
    eps = EPS0 if fixed_eps is None else fixed_eps
    level, it_level, pool, ctrl_hist, c_floor = 0, 0, [], [], None
    records, total_steps = [], 0
    folder = out_dir()/"models"
    folder.mkdir(parents=True, exist_ok=True)
    for k in range(max_outer):
        env = H.make_env(variant, eps=eps)
        if eps == EPS_TARGET and k == max_outer - 20 and opt is not None:
            for grp in opt.param_groups:
                grp["lr"] = LR*LR_DECAY[1]
        clock = time.perf_counter()
        score = None if net is None else _to_score(net, mean, scale, env, A, c)
        ctrl = simulate(env, paths[0], rng, score, keep=True)
        free = simulate(env, paths[1], rng, None, keep=True)
        total_steps += ctrl["steps"] + free["steps"]
        bt = {key: np.concatenate([ctrl[key], free[key]]) for key in ("X", "xiP", "hit", "log_w")}
        if net is None:
            Xs = bt["X"][:, ::10]
            tt = np.broadcast_to((np.arange(0, env.steps + 1, 10)*env.dt)[None, :], Xs.shape[:2]).ravel()
            F = features(env, Xs.reshape(-1, env.d), tt, A, c)
            mean, scale = F.mean(axis=0), F.std(axis=0) + 1e-6
            net = _net(F.shape[1], 1000*seed + 7)
            opt = torch.optim.Adam(net.parameters(), lr=LR)
            c_floor, init = init_floor(env, rng, bt["hit"])
            total_steps += init["init_extra_steps"]
        pool = (pool + [bt])[-POOL_ITERS:]
        ctrl_hist = (ctrl_hist + [{"log_w": ctrl["log_w"], "hit": ctrl["hit"]}])[-3:]
        P = {key: np.concatenate([b[key] for b in pool]) for key in bt}
        fail, nofail = np.flatnonzero(P["hit"]), np.flatnonzero(~P["hit"])
        sim_sec = time.perf_counter() - clock
        lam = reg_lam if eps > reg_until_eps else 0.0
        losses, mode = [], "none"
        for _ in range(gsteps):
            if len(fail) and len(nofail):
                hb = batch//2
                idx = np.concatenate([rng.choice(fail, size=hb, replace=len(fail) < hb),
                                      rng.choice(nofail, size=batch - hb, replace=len(nofail) < batch - hb)])
                mode = "balanced"
            else:
                idx = rng.choice(len(P["hit"]), size=batch, replace=len(P["hit"]) < batch)
                mode = "uniform"
            opt.zero_grad()
            loss = batch_loss(net, env, eps, mean, scale, P["X"][idx], P["xiP"][idx], P["hit"][idx], c_floor, A, c,
                              reg_lam=lam)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        st = is_stats(ctrl["log_w"], ctrl["hit"])
        rec = {"arm": arm, "variant": variant, "seed": seed, "outer": k, "level": level, "eps": eps, "iter": it_level,
               "frac_hit_ctrl": st["frac_hit"], "frac_hit_free": float(free["hit"].mean()),
               "is_log_p_hat": st["log_p_hat"], "is_ess_frac": st["ess_frac"], "clip_frac": ctrl["clip_frac"],
               "c_floor": c_floor, "reg_lam": lam, "pool_fail": int(len(fail)), "pool": int(len(P["hit"])),
               "mode": mode, "loss_first": losses[0] if losses else None, "loss_last": losses[-1] if losses else None,
               "sim_seconds": sim_sec, "seconds": time.perf_counter() - clock, "total_steps": total_steps}
        if k == 0:
            rec.update(init)
        if hook is not None:
            rec["diag"] = hook(_to_score(net, mean, scale, env, A, c), ctrl, eps)
        records.append(rec)
        log(json.dumps(rec))
        if losses and not all(np.isfinite(losses)):
            raise FloatingPointError(f"non-finite loss at outer {k}")
        it_level += 1
        lvl = [r for r in records if r.get("level") == level]
        if (fixed_eps is None and eps > EPS_TARGET and it_level >= min_iters
                and np.mean([r["frac_hit_ctrl"] for r in lvl[-3:]]) >= ADV_FRAC):
            new = max(EPS_TARGET, round(eps*EPS_RATIO, 6))
            if new < EPS_TARGET*1.05:
                new = EPS_TARGET
            st = is_stats(np.concatenate([c_["log_w"] for c_ in ctrl_hist[-3:]]),
                          np.concatenate([c_["hit"] for c_ in ctrl_hist[-3:]]))
            c_floor = _clamp_c((-st["log_p_hat"] if st["hits"] else c_floor)*eps/new + (C_MARGIN if st["hits"] else 0.0))
            with torch.no_grad():
                net[-1].weight.mul_(eps/new)
                net[-1].bias.mul_(eps/new)
            eps, level, it_level, pool, ctrl_hist = new, level + 1, 0, [], []
    env = H.make_env(variant, eps=eps)
    score = _to_score(net, mean, scale, env, A, c)
    last = [r for r in records if r["level"] == level][-5:]
    fin = {"arm": arm, "variant": variant, "seed": seed, "final": True, "eps_end": eps, "levels": level + 1,
           "reached_target": bool(eps == EPS_TARGET),
           "final_frac_hit_ctrl_last5": float(np.mean([r["frac_hit_ctrl"] for r in last])),
           "final_ess_last5": float(np.mean([r["is_ess_frac"] or 0.0 for r in last]))}
    if save:
        off, info = ceoff(score, env, _rng("ceoff", arm, variant, seed), offset_paths)
        score.offset = off
        total_steps += info["offset_steps"]
        fin.update(info)
        with open(folder/f"{arm}-{variant}-{seed}{tag}.pkl", "wb") as f:
            pickle.dump(score, f)
        fin["stalled"] = not (fin["reached_target"] and fin["final_frac_hit_ctrl_last5"] >= 0.05 and off is not None)
    fin["train_sim_steps"] = total_steps
    log(json.dumps(fin))
    return fin


TASKS = [(a, v, s) for a in ARMS for v in H.VARIANTS for s in SEEDS]       # 12 first-round training tasks
#: main evaluation: new ambient seeds, polished afterwards by gated16d_polishing ("ou" with penalty 0.1)
MAIN_TASKS = [("lv2", v, s) for v in H.VARIANTS for s in (10, 11, 12, 13, 14, 15)]


def train_task(task: int, main: bool = False, **kw) -> None:
    arm, variant, seed = (MAIN_TASKS if main else TASKS)[task]
    folder = out_dir()/"train"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/f"{arm}-{variant}-{seed}.jsonl"
    with open(path, "w") as f:
        def log(line):
            f.write(line + "\n")
            f.flush()
            print(line, flush=True)
        train(variant, seed, log, arm=arm, **kw)


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv[0] == "train":
        lam = float(os.environ.get("CONTROL_ENERGY_PENALTY", "0"))
        train_task(int(argv[1]), reg_lam=lam)
    elif argv[0] == "train-main":
        arm, variant, seed = MAIN_TASKS[int(argv[1])]
        # penalty 0.1 on "ou", set by the fixed-eps diagnostic of gated16d_control_energy
        train_task(int(argv[1]), main=True, reg_lam=0.1 if variant == "ou" else 0.0)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
