"""16-site chain: label-free control learning with a per-step time offset (report sections 4.5 and 4.6).

Same method as ``gated16d_control_learning`` (noise annealing, norm clip, batch 64), applied to ``chain16``.
It uses only the public Env interface (``reset``, ``advance``, ``failed`` and the time grid) and never reads
the drift or a reference p. The guide v(X, t) approximates log q from 26 inputs (X, mean X, the largest-domain
mass, time features). The control is u = 2 eps grad_X v, clipped to norm 50. The loss is the log-variance
residual of ``control_learning``, and the time offset is fitted after training.

Run: ``python -m studies.rare_events.chain16_control_learning train <task>`` (TASKS[task] = seed: seeds 0-2 and 10-15,
evaluated in two batches). Models: $RARE_EVENTS_OUT/chain16/learn/models/lv2-<seed>.pkl. Logs:
.../train/lv2-<seed>.jsonl.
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

from . import chain16 as A
from .control_learning import (ADV_FRAC, C_MARGIN, C_RANGE, EPS0 as DOOB_EPS0, EPS_RATIO, EPS_TARGET as DOOB_EPS_TARGET,
                      GSTEPS, HIDDEN, LR, LR_DECAY, MAX_OUTER2, MIN_ITERS, PATHS_CTRL, PATHS_FREE, POOL_ITERS)
from stochsim.streams import derive_seed
from studies.rare_events.common import SEED_KEYS

ROOT = 20261208
KEY = SEED_KEYS["chain16_control_learning"]
FIRST_SEEDS = (0, 1, 2)                     # first evaluation batch (also used by chain_cost_reduced)
MAIN_SEEDS = (10, 11, 12, 13, 14, 15)       # second evaluation batch (also used by chain_cost_reduced)
TASKS = FIRST_SEEDS + MAIN_SEEDS
OFFSET_PATHS = 1024
U_CLIP = 50.0                      # Euclidean norm clip of the added drift
BATCH = 64                         # 32 failing + 32 non-failing paths per minibatch
EPS_START_RATIO = DOOB_EPS0/DOOB_EPS_TARGET   # annealing starts at 4x the target noise
N_EXTRA = 2                        # extra state features: mean X and the largest-domain mass


def out_dir() -> Path:
    return Path(os.environ.get("RARE_EVENTS_OUT", "output"))/"chain16"/"learn"


def _rng(*key) -> np.random.Generator:
    return np.random.default_rng(derive_seed(ROOT, KEY, *key))


def env_eps(env) -> float:
    return env.noise_scale**2/(2*env.dt)


def target_eps() -> float:
    """The protocol's noise level (public: noise_scale of the default Env)."""
    return round(env_eps(A.make_env()), 12)


# Features and the value network.

def time_features(proto, t: np.ndarray) -> np.ndarray:
    """(t/T, left to gate open, left to gate close, left to horizon (/T), gate clock, phase one-hot (3))."""
    t = np.asarray(t, float).ravel()
    T, dt = proto.horizon, proto.dt
    t_open, t_close = proto.gate[0]*dt, proto.gate[1]*dt
    left = np.clip(np.array([t_open, t_close, T])[None, :] - t[:, None], 0.0, None)/T
    clock = np.clip((t - t_open)/(t_close - t_open), 0.0, 1.0)
    ph = np.where(t + 1e-9 < t_open, 0, np.where(t + 1e-9 < t_close, 1, 2))
    return np.column_stack([t/T, left, clock, np.eye(3)[ph]])


def domain_window(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Largest sum of X_i over contiguous windows, and the 0/1 mask of the first best window (its gradient).

    X has shape (n, d)."""
    X = np.asarray(X, float)
    n, d = X.shape
    P = np.concatenate([np.zeros((n, 1)), np.cumsum(X, axis=1)], axis=1)     # prefix sums P_0..P_d
    best = np.full(n, -np.inf)
    a_best, b_best = np.zeros(n, int), np.zeros(n, int)
    run_min, arg_min = P[:, 0].copy(), np.zeros(n, int)
    for b in range(1, d + 1):
        val = P[:, b] - run_min
        better = val > best
        best = np.where(better, val, best)
        a_best = np.where(better, arg_min, a_best)
        b_best = np.where(better, b, b_best)
        lower = P[:, b] < run_min
        run_min = np.where(lower, P[:, b], run_min)
        arg_min = np.where(lower, b, arg_min)
    idx = np.arange(d)[None, :]
    mask = ((idx >= a_best[:, None]) & (idx < b_best[:, None])).astype(float)
    return best, mask


def features(proto, X, t) -> np.ndarray:
    X = np.asarray(X, float).reshape(-1, proto.d)
    dom, _ = domain_window(X)
    return np.column_stack([X, X.mean(axis=1), dom, time_features(proto, t)])


def clip_norm(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = np.linalg.norm(u, axis=-1, keepdims=True)
    f = np.minimum(1.0, U_CLIP/np.maximum(n, 1e-300))
    return u*f, (f[..., 0] < 1.0)


class _Proto:
    def __init__(self, d):
        self.d, self.dt, self.horizon, self.gate = d["d"], d["dt"], d["horizon"], tuple(d["gate"])


class LV2Score:
    """Guide v(X, t) = MLP(standardized features) + offset(step). Callable as an AMS guide."""

    def __init__(self, weights, mean, scale, proto: dict, offset=None):
        self.weights = [(np.asarray(w, float), np.asarray(b, float)) for w, b in weights]
        self.mean, self.scale = np.asarray(mean, float), np.asarray(scale, float)
        self.proto = dict(proto)
        self.offset = None if offset is None else np.asarray(offset, float)

    def value_grad(self, X, t, *, raw: bool = False):
        P = _Proto(self.proto)
        d = P.d
        X = np.asarray(X, float).reshape(-1, d)
        dom, mask = domain_window(X)
        F = np.column_stack([X, X.mean(axis=1), dom, time_features(P, t)])
        a = (F - self.mean)/self.scale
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
        gf = (g @ self.weights[0][0][:, :d + N_EXTRA])/self.scale[:d + N_EXTRA]    # d v / d (X, mean, dom)
        gX = gf[:, :d] + gf[:, d:d + 1]/d + gf[:, d + 1:d + 2]*mask
        if self.offset is not None and not raw:
            step = np.clip(np.rint(np.asarray(t, float).ravel()/self.proto["dt"]).astype(np.int64), 0,
                           len(self.offset) - 1)
            v = v + self.offset[step]
        return v, gX

    def __call__(self, X, t):
        X = np.asarray(X, float)
        shape = X.shape[:-1]
        t = np.broadcast_to(np.asarray(t, float), shape)
        return self.value_grad(X.reshape(-1, X.shape[-1]), t.ravel())[0].reshape(shape)


def _proto(env) -> dict:
    return {"d": env.d, "dt": env.dt, "horizon": env.horizon, "gate": list(env.gate)}


def _net(n_in: int, seed: int):
    import torch
    torch.manual_seed(seed)
    return torch.nn.Sequential(torch.nn.Linear(n_in, HIDDEN), torch.nn.Tanh(), torch.nn.Linear(HIDDEN, HIDDEN),
                               torch.nn.Tanh(), torch.nn.Linear(HIDDEN, 1)).double()


def _to_score(net, mean, scale, env) -> LV2Score:
    import torch
    lin = [m for m in net if isinstance(m, torch.nn.Linear)]
    return LV2Score([(m.weight.detach().numpy().copy(), m.bias.detach().numpy().copy()) for m in lin], mean, scale,
                    _proto(env))


# Controlled simulation with importance weights.

def simulate(env, n: int, rng: np.random.Generator, score: LV2Score | None = None, *, keep: bool = False,
             chunk: int = 512) -> dict:
    """Simulate n paths with added drift clip(2 eps grad v), or uncontrolled if ``score`` is None.

    log_w = log dP/dQ. With ``keep``, also returns X (n, N+1, d) and the noise under P, xiP (n, N, d)."""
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


# Loss.

def torch_max_subarray(X):
    import torch
    cur = X[..., 0]
    best = cur
    for i in range(1, X.shape[-1]):
        cur = torch.clamp(cur, min=0.0) + X[..., i]
        best = torch.maximum(best, cur)
    return best


def torch_feats(env, X, steps, mean, scale):
    """Standardized features of X (B, L, d) at time indices ``steps`` (L,)."""
    import torch
    tf = torch.tensor(time_features(env, steps*env.dt), dtype=X.dtype).expand(X.shape[0], len(steps), -1)
    F = torch.cat([X, X.mean(-1, keepdim=True), torch_max_subarray(X).unsqueeze(-1), tf], dim=-1)
    return (F - torch.as_tensor(mean, dtype=X.dtype))/torch.as_tensor(scale, dtype=X.dtype)


def torch_control(net, env, eps, mean, scale, Xt, steps):
    """(v, u) with u = norm-clipped 2 eps grad_X v, differentiable in the network parameters."""
    import torch
    z = net(torch_feats(env, Xt, steps, mean, scale)).squeeze(-1)
    g = torch.autograd.grad(z.sum(), Xt, create_graph=True)[0]
    u = 2*eps*g
    nrm = torch.linalg.vector_norm(u, dim=-1, keepdim=True)
    return z, u*torch.clamp(U_CLIP/torch.clamp(nrm, min=1e-300), max=1.0)


def batch_loss(net, env, eps, mean, scale, X, xiP, hit, c_floor):
    """Mean over paths and steps of rho_n^2, with rho_n = v(t_n, X_n) - G + sum_{m>=n} [a.xiP sqrt(dt) - |a|^2 dt/2]."""
    import torch
    Xt = torch.tensor(X[:, :-1], dtype=torch.float64, requires_grad=True)
    z, u = torch_control(net, env, eps, mean, scale, Xt, np.arange(X.shape[1] - 1))
    sig, sq = math.sqrt(2*eps), math.sqrt(env.dt)
    a = u/sig
    r = (a*torch.tensor(xiP)).sum(-1)*sq - 0.5*(a*a).sum(-1)*env.dt
    S = torch.flip(torch.cumsum(torch.flip(r, [1]), 1), [1])
    G = torch.where(torch.tensor(hit), torch.zeros(len(hit), dtype=z.dtype),
                    torch.full((len(hit),), -c_floor, dtype=z.dtype))
    rho = z - G[:, None] + S
    return (rho**2).mean()


def _clamp_c(c: float) -> float:
    return float(min(max(c, C_RANGE[0]), C_RANGE[1]))


def init_floor(env, rng, hit0: np.ndarray, *, batch: int = 384, max_paths: int = 3840, min_hits: int = 5):
    """Initial floor C from uncontrolled batches of 384 paths, pooled until 5 failures or 3840 paths.

    C = -log(hits/paths) + C_MARGIN, or -log(1/(2 paths)) + C_MARGIN with no hits, clamped to C_RANGE."""
    hits, paths, extra = int(hit0.sum()), int(len(hit0)), 0
    while hits < min_hits and paths < max_paths:
        r = simulate(env, batch, rng, None)
        hits, paths, extra = hits + int(r["hit"].sum()), paths + batch, extra + r["steps"]
    c = -math.log(hits/paths) + C_MARGIN if hits else -math.log(1/(2*paths)) + C_MARGIN
    return _clamp_c(c), {"init_hits": hits, "init_paths": paths, "init_c_floor": _clamp_c(c), "init_extra_steps": extra}


# Time offset.

def path_terms(score: LV2Score, X, xiP, eps: float, dt: float, chunk: int = 16):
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


def ceoff(score: LV2Score, env, rng, n: int = OFFSET_PATHS) -> tuple[np.ndarray | None, dict]:
    """Per-step time offset c_n = -sum_hits w (v_n + S_n), with w the normalized importance weights of failing paths."""
    eps = env_eps(env)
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


# Training.

def train(seed: int, log=print, *, max_outer=MAX_OUTER2, paths=(PATHS_CTRL, PATHS_FREE), gsteps=GSTEPS,
          batch=BATCH, min_iters=MIN_ITERS, offset_paths=OFFSET_PATHS, tag: str = "", save: bool = True,
          eps_target: float | None = None) -> dict:
    import torch
    torch.set_num_threads(int(os.environ.get("CHAIN16_THREADS", "1")))
    rng = _rng("train", seed)
    eps_target = target_eps() if eps_target is None else eps_target
    eps = round(EPS_START_RATIO*eps_target, 6)
    net = opt = mean = scale = None
    level, it_level, pool, ctrl_hist, c_floor = 0, 0, [], [], None
    records, total_steps = [], 0
    folder = out_dir()/"models"
    folder.mkdir(parents=True, exist_ok=True)
    for k in range(max_outer):
        env = A.make_env(eps=eps)
        if eps == eps_target and k == max_outer - LR_DECAY[0] and opt is not None:
            for grp in opt.param_groups:
                grp["lr"] = LR*LR_DECAY[1]
        clock = time.perf_counter()
        score = None if net is None else _to_score(net, mean, scale, env)
        ctrl = simulate(env, paths[0], rng, score, keep=True)
        free = simulate(env, paths[1], rng, None, keep=True)
        total_steps += ctrl["steps"] + free["steps"]
        bt = {key: np.concatenate([ctrl[key], free[key]]) for key in ("X", "xiP", "hit", "log_w")}
        if net is None:
            Xs = bt["X"][:, ::10]
            tt = np.broadcast_to((np.arange(0, env.steps + 1, 10)*env.dt)[None, :], Xs.shape[:2]).ravel()
            F = features(env, Xs.reshape(-1, env.d), tt)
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
            loss = batch_loss(net, env, eps, mean, scale, P["X"][idx], P["xiP"][idx], P["hit"][idx], c_floor)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        st = is_stats(ctrl["log_w"], ctrl["hit"])
        rec = {"arm": "lv2", "seed": seed, "outer": k, "level": level, "eps": eps, "iter": it_level,
               "frac_hit_ctrl": st["frac_hit"], "frac_hit_free": float(free["hit"].mean()),
               "is_log_p_hat": st["log_p_hat"], "is_ess_frac": st["ess_frac"], "clip_frac": ctrl["clip_frac"],
               "c_floor": c_floor, "pool_fail": int(len(fail)), "pool": int(len(P["hit"])), "mode": mode,
               "loss_first": losses[0] if losses else None, "loss_last": losses[-1] if losses else None,
               "sim_seconds": sim_sec, "seconds": time.perf_counter() - clock, "total_steps": total_steps}
        if k == 0:
            rec.update(init)
        records.append(rec)
        log(json.dumps(rec))
        if losses and not all(np.isfinite(losses)):
            raise FloatingPointError(f"non-finite loss at outer {k}")
        it_level += 1
        lvl = [r for r in records if r.get("level") == level]
        if (eps > eps_target and it_level >= min_iters
                and np.mean([r["frac_hit_ctrl"] for r in lvl[-3:]]) >= ADV_FRAC):
            new = max(eps_target, round(eps*EPS_RATIO, 6))
            if new < eps_target*1.05:
                new = eps_target
            st = is_stats(np.concatenate([c_["log_w"] for c_ in ctrl_hist[-3:]]),
                          np.concatenate([c_["hit"] for c_ in ctrl_hist[-3:]]))
            c_floor = _clamp_c((-st["log_p_hat"] if st["hits"] else c_floor)*eps/new + (C_MARGIN if st["hits"] else 0.0))
            with torch.no_grad():
                net[-1].weight.mul_(eps/new)
                net[-1].bias.mul_(eps/new)
            eps, level, it_level, pool, ctrl_hist = new, level + 1, 0, [], []
    env = A.make_env(eps=eps)
    score = _to_score(net, mean, scale, env)
    last = [r for r in records if r["level"] == level][-5:]
    fin = {"arm": "lv2", "seed": seed, "final": True, "eps_end": eps, "eps_target": eps_target, "levels": level + 1,
           "reached_target": bool(eps == eps_target),
           "final_frac_hit_ctrl_last5": float(np.mean([r["frac_hit_ctrl"] for r in last])),
           "final_ess_last5": float(np.mean([r["is_ess_frac"] or 0.0 for r in last]))}
    if save:
        off, info = ceoff(score, env, _rng("ceoff", seed), offset_paths)
        score.offset = off
        total_steps += info["offset_steps"]
        fin.update(info)
        with open(folder/f"lv2-{seed}{tag}.pkl", "wb") as f:
            pickle.dump(score, f)
        fin["stalled"] = not (fin["reached_target"] and fin["final_frac_hit_ctrl_last5"] >= 0.05 and off is not None)
    fin["train_sim_steps"] = total_steps
    log(json.dumps(fin))
    return fin


def train_task(seed: int, **kw) -> dict:
    folder = out_dir()/"train"
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder/f"lv2-{seed}.jsonl", "w") as f:
        def log(line):
            f.write(line + "\n")
            f.flush()
            print(line[:400], flush=True)
        return train(seed, log, **kw)


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv[0] == "train":
        train_task(TASKS[int(argv[1])])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
