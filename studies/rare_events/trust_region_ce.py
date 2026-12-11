"""Trust-region cross-entropy control learning on the gated diffusion (label-free), trained from scratch.

Provides the mixture sampler, trust region and rollback helpers used by ``polishing`` (Section 4.5 and Appendix A).
Run on its own, it trains a controller from scratch with them. Training uses only the simulator, terminal outcomes,
path noise and the protocol schedule. The exact solution is used only in evaluation (``eval-slice``, ``summary``).

Each iteration draws 384 paths from the mixture M = 0.6 Q_cur + 0.3 Q_val + 0.1 P (current controller, last
validated controller, natural dynamics), weighted by the full mixture density. The cross-entropy loss runs over
the failing paths of the last 3 batches. A trust region bounds the path KL by 0.1 nat, halving the step if needed.
eps is lowered from 0.4 to 0.1 in steps accepted only when the effective sample size stays high.

Usage: ``python -m studies.rare_events.trust_region_ce {train,eval-slice,summary,tasks} [index] --group G``, G = ``first``
(seeds 0-2, both arms, AMS and IS, 50 runs) or ``main`` (seeds 3-8, AMS, 200 runs, training group ``main-<arm>``,
evaluated pairs from POLISHING_MAIN_PAIRS, e.g. "base:trce+preload:tr03"). The variant comes from GATED_VARIANT
(train and eval tasks set it themselves). Outputs in $RARE_EVENTS_OUT/time_offset/<variant>/s1/.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

from . import control_learning as L
from . import time_offset as T
from . import gated_diffusion
from stochsim.streams import derive_seed
from studies.rare_events.common import SEED_KEYS

KEY_TRAIN, KEY_FIRST, KEY_MAIN = SEED_KEYS["trust_region_train"], SEED_KEYS["trust_region_first"], SEED_KEYS["trust_region_main"]
SEEDS = (0, 1, 2)                      # seeds of the first evaluation round
MAIN_SEEDS = (3, 4, 5, 6, 7, 8)
ARMS = {"trce": 0.1, "tr03": 0.3}       # arm -> trust-region KL limit (nat), otherwise identical
MAIN_REPS = 200
VARIANTS = ("base", "preload")

# ---- settings
EPS0, EPS_END = 0.4, 0.1
STEPS_DROP = (0.15, 0.075, 0.03)
MIX = (0.6, 0.3, 0.1)                  # current, last validated, natural
PATHS = 384
POOL = 3
ESS_ACCEPT, MAXW_ACCEPT, AGREE_NATS = 0.10, 0.10, 0.5
ESS_ROLLBACK = 0.05
RECOVERY = 3
MIN_ITERS = 2                          # training iterations at a level before a drop is proposed
GROW_AFTER = 2                         # consecutive accepted drops before the step grows back one notch
FINAL_RUN = 5                          # consecutive accepted batches at eps = 0.1 that end training
CAP = 3.0e8                            # simulation steps per seed, everything included
KL_MAX, BACKTRACK = 0.1, 12
LR, ADAM_STEPS = 1e-3, 10
DENSE = (-0.05, 0.05)                  # dense loss window around the gate [g1 + DENSE[0], g2 + DENSE[1])
STRIDE = 10                            # elsewhere every STRIDE-th step (random offset per Adam step), weight STRIDE
CHUNK = 64                             # paths per backward chunk
CLOCK_CLIP = (-1.0, 2.0)
CALIB_PATHS = 2048
OFFSET_ARM = os.environ.get("POLISHING_OFFSET", "ceoff")    # the better offset in the time_offset summary
EVAL_REPS, EVAL_BLOCK, IS_PATHS = 50, 10, 1700


def variant() -> str:
    return L.variant()


def out_dir() -> Path:
    return T.out_dir()/"s1"


def _rng(key: str, *parts) -> np.random.Generator:
    return np.random.default_rng(derive_seed(T.ROOT, key, variant(), *parts))


# --------------------------------------------------------------------------- features and the guide

def extra_features(model, t) -> np.ndarray:
    """Gate-local clock clip((t - g1)/(g2 - g1), -1, 2) and the protocol-phase one-hot (raw, not standardized)."""
    t = np.asarray(t, dtype=float).ravel()
    g1, g2 = model.gate
    clock = np.clip((t - g1)/(g2 - g1), *CLOCK_CLIP)
    ph = gated_diffusion.phase_index(model, t)
    onehot = np.zeros((len(t), len(model.phases)))
    onehot[np.arange(len(t)), ph] = 1.0
    return np.column_stack([clock, onehot])


def raw_features(model, x, y, t) -> np.ndarray:
    return np.column_stack([L.features64(model, x, y, t), extra_features(model, t)])


class TrceScore(L.DoobScore):
    """The ``control_learning`` value network on these features. x, y stay the first two standardized columns, so
    ``DoobScore.value_grad`` applies unchanged. The extra columns have mean 0 and scale 1."""

    def _feats(self, x, y, t):
        return (raw_features(self.model, x, y, t) - self.mean)/self.scale


def _torch_feats(model, X, steps, mean, scale):
    """Standardized features for paths X (B, S, 2) at the given steps (S,), differentiable in X (torch)."""
    import torch
    t = steps*model.dt
    rest = raw_features(model, np.zeros(len(t)), np.zeros(len(t)), t)[:, 2:]
    rest_t = torch.tensor(rest, dtype=X.dtype).expand(X.shape[0], len(t), -1)
    F = torch.cat([X, rest_t], dim=-1)
    return (F - torch.as_tensor(mean, dtype=X.dtype))/torch.as_tensor(scale, dtype=X.dtype)


def _to_score(net, mean, scale, kw) -> TrceScore:
    import torch
    lin = [m for m in net if isinstance(m, torch.nn.Linear)]
    return TrceScore([(m.weight.detach().numpy().copy(), m.bias.detach().numpy().copy()) for m in lin], mean, scale,
                     kw)


def _load_into(net, score: TrceScore) -> None:
    import torch
    lin = [m for m in net if isinstance(m, torch.nn.Linear)]
    with torch.no_grad():
        for m, (w, b) in zip(lin, score.weights):
            m.weight.copy_(torch.tensor(w))
            m.bias.copy_(torch.tensor(b))


def control_of(score: TrceScore | None, eps: float):
    return None if score is None else L.learned_control(score, eps)


# --------------------------------------------------------------------------- mixture sampling

def sample_mixture(model, n: int, rng, cur: TrceScore | None, val: TrceScore | None, mix=MIX) -> dict:
    """n full paths from M = mix[0] Q_cur + mix[1] Q_val + mix[2] P (None = natural). Every path gets
    log dQ_k/dP for k in (cur, val) along its own states, and log_w = -log dM/dP (full mixture density)."""
    N, dt, eps = model.steps, model.dt, model.eps
    sig, sq = math.sqrt(2*eps), math.sqrt(dt)
    codes = model.step_tilts()
    comp = rng.choice(3, size=n, p=np.asarray(mix)/np.sum(mix))
    ctl = [control_of(cur, eps), control_of(val, eps)]
    same = cur is val
    x, y = np.full(n, float(model.x0[0])), np.full(n, float(model.x0[1]))
    X, P = np.empty((n, N + 1, 2)), np.empty((n, N, 2))
    X[:, 0, 0], X[:, 0, 1] = x, y
    lq = np.zeros((2, n))
    for s in range(N):
        e = rng.standard_normal((2, n))
        bx, by = model.drift(x, y, codes[s])
        a = np.zeros((2, 2, n))                      # (component, coord, path), alpha = u / sigma
        for k in range(2):
            if ctl[k] is None:
                continue
            if k == 1 and same:
                a[1] = a[0]
                continue
            ux, uy = ctl[k](x, y, s*dt)
            a[k, 0], a[k, 1] = ux/sig, uy/sig
        own = np.zeros((2, n))
        for k in range(2):
            mk = comp == k
            own[:, mk] = a[k][:, mk]
        xpx, xpy = e[0] + own[0]*sq, e[1] + own[1]*sq          # P-noise
        for k in range(2):
            lq[k] += (a[k, 0]*xpx + a[k, 1]*xpy)*sq - 0.5*(a[k, 0]**2 + a[k, 1]**2)*dt
        P[:, s, 0], P[:, s, 1] = xpx, xpy
        x = x + (bx + sig*own[0])*dt + sig*sq*e[0]
        y = y + (by + sig*own[1])*dt + sig*sq*e[1]
        X[:, s + 1, 0], X[:, s + 1, 1] = x, y
    from scipy.special import logsumexp
    lm = logsumexp(np.stack([np.log(mix[0]) + lq[0], np.log(mix[1]) + lq[1], np.full(n, np.log(mix[2]))]), axis=0)
    return {"X": X, "xiP": P, "hit": x > model.threshold, "log_w": -lm, "comp": comp, "log_q": lq,
            "steps": int(n*N), "eps": eps}


def batch_stats(b: dict) -> dict:
    st = L.is_stats(b["log_w"], b["hit"])
    out = {"ess_frac": st["ess_frac"], "frac_hit": st["frac_hit"], "log_p_hat": st.get("log_p_hat"), "max_w": 1.0}
    if b["hit"].any():
        lw = b["log_w"][b["hit"]]
        z = np.exp(lw - lw.max())
        out["max_w"] = float(z.max()/z.sum())
    out["accepted"] = bool(out["ess_frac"] >= ESS_ACCEPT and out["max_w"] <= MAXW_ACCEPT)
    return out


# --------------------------------------------------------------------------- CE update with a trust region

def loss_steps(model, rng) -> tuple[np.ndarray, np.ndarray]:
    """Stratified time subsample (protocol schedule only): every step in the dense gate window, every STRIDE-th step
    elsewhere (random offset), with weights 1 and STRIDE, so the weighted sum is unbiased for the full sum."""
    N, dt = model.steps, model.dt
    lo, hi = int(round((model.gate[0] + DENSE[0])/dt)), int(round((model.gate[1] + DENSE[1])/dt))
    s = np.arange(N)
    dense = (s >= lo) & (s < hi)
    off = int(rng.integers(STRIDE))
    sparse = (~dense) & ((s - off) % STRIDE == 0)
    keep = dense | sparse
    return s[keep], np.where(dense[keep], 1.0, float(STRIDE))


def ce_grad_step(net, opt, model, mean, scale, X, xiP, wt, rng) -> float:
    """One Adam step on -sum_i w~_i log dQ_theta/dP(omega_i) over failing pool paths X, xiP with weights wt summing
    to 1. Uses a stratified time subsample and accumulates over chunks of paths."""
    import torch
    steps, sw = loss_steps(model, rng)
    sig, sq, dt, eps = math.sqrt(2*model.eps), math.sqrt(model.dt), model.dt, model.eps
    swt = torch.tensor(sw)
    opt.zero_grad()
    total = 0.0
    for a in range(0, len(X), CHUNK):
        Xt = torch.tensor(X[a:a + CHUNK][:, steps], dtype=torch.float64, requires_grad=True)
        z = net(_torch_feats(model, Xt, steps, mean, scale)).squeeze(-1)
        g = torch.autograd.grad(z.sum(), Xt, create_graph=True)[0]
        ax = torch.clamp(2*eps*g[..., 0], -L.DRIFT_CLIP, L.DRIFT_CLIP)/sig
        ay = torch.clamp(2*eps*g[..., 1], -L.DRIFT_CLIP, L.DRIFT_CLIP)/sig
        Pn = torch.tensor(xiP[a:a + CHUNK][:, steps])
        r = (ax*Pn[..., 0] + ay*Pn[..., 1])*sq - 0.5*(ax*ax + ay*ay)*dt
        ell = (r*swt).sum(1)
        loss = -(torch.tensor(wt[a:a + CHUNK])*ell).sum()
        loss.backward()
        total += float(loss.detach())
    opt.step()
    return total


def drift_on(score: TrceScore | None, eps: float, X: np.ndarray) -> np.ndarray:
    """Added drift u = clip(2 eps grad v) at every step 0..N-1 of paths X, shape (B, N, 2)."""
    B, N = X.shape[0], X.shape[1] - 1
    if score is None:
        return np.zeros((B, N, 2))
    dt = score.model_kw["dt"]
    u = np.empty((B, N, 2))
    for a in range(0, B, 32):
        Xa = X[a:a + 32, :-1]
        t = np.broadcast_to(np.arange(N)*dt, Xa.shape[:2]).ravel()
        _, gx, gy = score.value_grad(Xa[..., 0].ravel(), Xa[..., 1].ravel(), t)
        u[a:a + 32, :, 0] = np.clip(2*eps*gx, -L.DRIFT_CLIP, L.DRIFT_CLIP).reshape(Xa.shape[:2])
        u[a:a + 32, :, 1] = np.clip(2*eps*gy, -L.DRIFT_CLIP, L.DRIFT_CLIP).reshape(Xa.shape[:2])
    return u


def path_kl(u_old: np.ndarray, u_new: np.ndarray, eps: float, dt: float) -> float:
    """Empirical KL(Q_old || Q_new) = E_old sum_n |u_new - u_old|^2 dt / (4 eps)."""
    return float(np.mean(np.sum((u_new - u_old)**2, axis=(1, 2))*dt/(4*eps)))


def _params(net) -> list:
    return [p.detach().clone() for p in net.parameters()]


def _set_params(net, ps) -> None:
    import torch
    with torch.no_grad():
        for p, v in zip(net.parameters(), ps):
            p.copy_(v)


def update(net, opt, model, mean, scale, kw, pool: list, X_inc: np.ndarray, cur: TrceScore | None, rng,
           kl_max: float = KL_MAX) -> dict:
    """ADAM_STEPS full-pool weighted CE steps, then the trust region (backtracking by halving the step)."""
    Xs = np.concatenate([b["X"][b["hit"]] for b in pool])
    Ps = np.concatenate([b["xiP"][b["hit"]] for b in pool])
    lw = np.concatenate([b["log_w"][b["hit"]] for b in pool])
    if not len(lw):
        return {"mode": "skip"}
    wt = np.exp(lw - lw.max())
    wt /= wt.sum()
    old = _params(net)
    losses = [ce_grad_step(net, opt, model, mean, scale, Xs, Ps, wt, rng) for _ in range(ADAM_STEPS)]
    new = _params(net)
    u_old = drift_on(cur, model.eps, X_inc)
    frac, kl = 1.0, None
    for k in range(BACKTRACK + 1):
        frac = 0.5**k
        _set_params(net, [o + frac*(nw - o) for o, nw in zip(old, new)])
        kl = path_kl(u_old, drift_on(_to_score(net, mean, scale, kw), model.eps, X_inc), model.eps, model.dt)
        if kl <= kl_max:
            break
    else:
        _set_params(net, old)
        frac, kl = 0.0, 0.0
    ess_pool = float(1.0/np.sum(wt*wt))
    return {"mode": "ce", "pool_fail": int(len(lw)), "pool_ess": ess_pool, "loss_first": losses[0],
            "loss_last": losses[-1], "kl": kl, "step_frac": frac}


# --------------------------------------------------------------------------- training

def _rescale_net(net, factor: float) -> None:
    import torch
    with torch.no_grad():
        net[-1].weight.mul_(factor)
        net[-1].bias.mul_(factor)


def _score_rescaled(score: TrceScore | None, factor: float) -> TrceScore | None:
    return None if score is None else T.rescaled(score, factor)


def calibrate(score: TrceScore, rng, n: int = CALIB_PATHS) -> dict:
    """Time offset (OFFSET_ARM of ``time_offset.offsets``) from n fresh paths under the fixed control at eps = 0.1, with
    the split-half check."""
    m = L.base_model(EPS_END)
    raw = T.with_offset(score, None)
    r = L.simulate(m, n, rng, L.learned_control(raw, m.eps), keep=True)
    V, S = T.path_terms(raw, r["X"], r["xiP"], m.eps, m.dt)
    full = T.offsets(V, S, r["hit"], r["log_w"])[OFFSET_ARM]
    h = n//2
    A = T.offsets(V[:h], S[:h], r["hit"][:h], r["log_w"][:h])[OFFSET_ARM]
    B = T.offsets(V[h:], S[h:], r["hit"][h:], r["log_w"][h:])[OFFSET_ARM]
    rms = float(np.sqrt(np.mean((A - B)**2)))
    ok = bool(np.isfinite(rms) and rms <= T.SPLIT_RMS)
    st = L.is_stats(r["log_w"], r["hit"])
    return {"offset": full, "split_rms": rms, "within_tol": ok, "steps": int(r["steps"]), "hits": int(r["hit"].sum()),
            "ess_frac": st["ess_frac"], "arm": OFFSET_ARM}


def train(seed: int, log=print, cap: float = CAP, paths: int = PATHS, calib_paths: int = CALIB_PATHS,
          max_iters: int | None = None, arm: str = "trce") -> dict:
    """Training, arm ``trce`` (KL <= 0.1) or ``tr03`` (KL <= 0.3). Returns the summary and writes
    models/<arm>-<seed>.pkl when training ends with an accepted calibration (status "trained")."""
    import torch
    torch.set_num_threads(int(os.environ.get("POLISHING_THREADS", "1")))
    kl_max = ARMS[arm]
    rng = _rng(KEY_TRAIN, "train", arm, seed)
    target = L.base_model()
    kw = L._model_kw(target)
    eps, j, grow = EPS0, 0, 0
    net = opt = mean = scale = None
    cur = val = None                       # None = natural dynamics
    pool, recs = [], []
    total, it_level, since_reject, run_ok, status = 0, 0, 0, 0, "running"
    recovery_left = None
    calib_info, final_score = [], None
    n_iter = 0

    def rec(kind, **kv):
        r = {"kind": kind, "arm": arm, "seed": seed, "eps": eps, "total_steps": total, **kv}
        recs.append(r)
        log(json.dumps(r, default=float))

    def can(cost):
        return total + cost <= cap

    while True:
        if max_iters is not None and n_iter >= max_iters:
            status = "max_iters"
            break
        m = L.base_model(eps)
        if not can(paths*m.steps):
            status = "capped" if eps == EPS_END else "stalled"
            break
        clock = time.perf_counter()
        b = sample_mixture(m, paths, rng, cur, val)
        total += b["steps"]
        n_iter += 1
        st = batch_stats(b)
        if net is None:                    # standardization from the first (natural) batch, output layer zeroed
            S = b["X"][:, ::10].reshape(-1, 2)
            tt = np.broadcast_to((np.arange(0, m.steps + 1, 10)*m.dt)[None, :], b["X"][:, ::10, 0].shape).ravel()
            F = raw_features(target, S[:, 0], S[:, 1], tt)
            k_extra = F.shape[1] - L.features64(target, [0.0], [0.0], [0.0]).shape[1]
            mean, scale = F.mean(axis=0), F.std(axis=0) + 1e-6
            mean[-k_extra:], scale[-k_extra:] = 0.0, 1.0
            net = L._net(F.shape[1], 1000*seed + 7)
            with torch.no_grad():
                net[-1].weight.zero_()
                net[-1].bias.zero_()
            opt = torch.optim.Adam(net.parameters(), lr=LR)
        # stop check at eps = 0.1 (the controller that generated this batch)
        if eps == EPS_END:
            run_ok = run_ok + 1 if st["accepted"] else 0
        pool = (pool + [b])[-POOL:]
        info = {}
        if eps == EPS_END and run_ok >= FINAL_RUN and cur is not None:
            if can(calib_paths*m.steps):
                c = calibrate(cur, _rng(KEY_TRAIN, "calib", arm, seed, len(calib_info)), calib_paths)
                total += c["steps"]
                calib_info.append({k: v for k, v in c.items() if k != "offset"})
                rec("calib", **calib_info[-1])
                if c["within_tol"]:
                    final_score = T.with_offset(cur, c["offset"])
                    status = "trained"
                    rec("batch", **st, iter=n_iter, it_level=it_level, comp_share=float(np.mean(b["comp"] == 0)))
                    break
                run_ok = 0
            else:
                status = "capped"
                rec("batch", **st, iter=n_iter, it_level=it_level)
                break
        # rollback
        if val is not None and cur is not val and st["ess_frac"] < ESS_ROLLBACK:   # none before a validation
            cur = val
            _load_into(net, cur)
            opt = torch.optim.Adam(net.parameters(), lr=LR)
            info["rollback"] = True
        # CE update on the pool (incumbent-sampled states: this batch's current-controller paths)
        inc = b["comp"] == 0
        X_inc = b["X"][inc] if inc.any() else b["X"]
        up = update(net, opt, m, mean, scale, kw, pool, X_inc, cur, rng, kl_max)
        cur = _to_score(net, mean, scale, kw)
        it_level += 1
        rec("batch", **st, iter=n_iter, it_level=it_level, comp_share=float(np.mean(b["comp"] == 0)), **info,
            **{f"upd_{k}": v for k, v in up.items()}, seconds=time.perf_counter() - clock)
        if not all(np.isfinite([up.get("loss_first", 0.0), up.get("loss_last", 0.0)])):
            status = "failed"
            break
        # after a rejected eps drop, wait up to RECOVERY batches, then propose a smaller drop
        if recovery_left is not None and recovery_left > 0:
            recovery_left = 0 if st["accepted"] else recovery_left - 1
        if eps > EPS_END and it_level >= MIN_ITERS and (recovery_left is None or recovery_left == 0):
            s = STEPS_DROP[j]
            new = max(EPS_END, round(eps*(1 - s), 6))
            if new < EPS_END*1.0001 or eps*(1 - s) < EPS_END:
                new = EPS_END
            mn = L.base_model(new)
            if not can(2*paths*mn.steps):
                status = "stalled"
                break
            f = eps/new
            c2, v2 = _score_rescaled(cur, f), _score_rescaled(val, f)
            if val is not None and val is cur:
                v2 = c2
            probes = [sample_mixture(mn, paths, rng, c2, v2) for _ in range(2)]
            total += sum(p["steps"] for p in probes)
            ps = [batch_stats(p) for p in probes]
            agree = (ps[0]["log_p_hat"] is not None and ps[1]["log_p_hat"] is not None
                     and abs(ps[0]["log_p_hat"] - ps[1]["log_p_hat"]) <= AGREE_NATS)
            ok = bool(all(p["accepted"] for p in ps) and agree)
            rec("probe", new_eps=new, step=s, probes=ps, agree=bool(agree), accepted=ok)
            if ok:
                _rescale_net(net, f)
                eps = new
                cur = _to_score(net, mean, scale, kw)
                val = cur
                pool = probes
                it_level, recovery_left = 0, None
                grow += 1
                if j > 0 and grow >= GROW_AFTER:
                    j, grow = j - 1, 0
                if eps == EPS_END:
                    run_ok = sum(1 for _ in ps)          # both probe batches were accepted at 0.1
            else:
                grow = 0
                j = min(j + 1, len(STEPS_DROP) - 1)
                recovery_left = RECOVERY
    folder = out_dir()/"models"
    folder.mkdir(parents=True, exist_ok=True)
    summary = {"seed": seed, "arm": arm, "kl_max": kl_max, "variant": variant(), "status": status, "eps_end": eps, "total_steps": total,
               "iterations": n_iter, "calibrations": calib_info, "offset_arm": OFFSET_ARM,
               "rollbacks": int(sum(1 for r in recs if r.get("rollback"))),
               "probes": int(sum(1 for r in recs if r["kind"] == "probe")),
               "drops_accepted": int(sum(1 for r in recs if r["kind"] == "probe" and r["accepted"]))}
    if final_score is not None:
        with open(folder/f"{arm}-{seed}.pkl", "wb") as fh:
            pickle.dump(final_score, fh)
    if cur is not None:      # the last controller, for diagnostics only (evaluated only if training ended)
        with open(folder/f"{arm}-{seed}-last.pkl", "wb") as fh:
            pickle.dump(cur, fh)
    rec("final", **summary)
    return {"summary": summary, "records": recs}


def train_tasks(group: str) -> list[tuple]:
    """``first``: both arms x both variants x seeds 0-2 (12). ``main-<arm>``: both variants x seeds 3-8 (12)."""
    if group == "first":
        return [(v, a, s) for v in VARIANTS for a in ARMS for s in SEEDS]
    a = group.split("-", 1)[1]
    return [(v, a, s) for v in VARIANTS for s in MAIN_SEEDS]


def train_task(index: int, group: str = "first") -> None:
    v, arm, s = train_tasks(group)[index]
    os.environ["GATED_VARIANT"] = v
    path = out_dir()/"train"/f"{arm}-{s}.jsonl"
    if path.exists():
        print(f"skip: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w") as fh:
        def log(line):
            print(line, flush=True)
            fh.write(line + "\n")
            fh.flush()
        train(s, log=log, arm=arm)
    tmp.replace(path)


# --------------------------------------------------------------------------- evaluation (exact solution only here)

def eval_tasks(group: str = "first") -> list[dict]:
    """``first``: AMS and IS for the exact guide and every first-round model, 50 reps in blocks of 10, key KEY_FIRST.
    ``main``: AMS only, 200 reps, key KEY_MAIN, exact guide plus seeds 3-8 of the (variant, arm) pairs in
    POLISHING_MAIN_PAIRS."""
    out = []
    if group == "first":
        for v in VARIANTS:
            names = [f"{a}-{s}" for a in ARMS for s in SEEDS]
            for kind, ref in (("ams", "oracle"), ("is", "exact")):
                for name in [ref, *names]:
                    for b in range(0, EVAL_REPS, EVAL_BLOCK):
                        out.append({"variant": v, "kind": kind, "score": name, "group": "first",
                                    "reps": list(range(b, b + EVAL_BLOCK))})
        return out
    pairs = [p.split(":") for p in os.environ.get("POLISHING_MAIN_PAIRS", "").split("+") if p]
    for v in VARIANTS:
        arms = [a for vv, a in pairs if vv == v]
        if not arms:
            continue
        for name in ["oracle", *[f"{a}-{s}" for a in arms for s in MAIN_SEEDS]]:
            for b in range(0, MAIN_REPS, EVAL_BLOCK):
                out.append({"variant": v, "kind": "ams", "score": name, "group": "main",
                            "reps": list(range(b, b + EVAL_BLOCK))})
    return out


def _model_path(name: str) -> Path:
    return out_dir()/"models"/f"{name}.pkl"


def _gdir(group: str) -> Path:
    return out_dir() if group == "first" else out_dir()/"main"


def eval_one(t: dict) -> str:
    from . import four_well
    os.environ["GATED_VARIANT"] = t["variant"]
    g = t.get("group", "first")
    key = KEY_FIRST if g == "first" else KEY_MAIN
    path = _gdir(g)/t["kind"]/f"{t['score']}-{t['reps'][0]:03d}.jsonl"
    if path.exists():
        return "skip"
    if t["score"] not in ("oracle", "exact") and not _model_path(t["score"]).exists():
        return "no model (training did not end)"          # counts as degraded in ``read``
    model = L.base_model()
    ref = L.reference()
    rows, lw_all, hit_all = [], [], []
    if t["kind"] == "ams":
        score = ref["committor"] if t["score"] == "oracle" else pickle.load(open(_model_path(t["score"]), "rb"))
        for rep in t["reps"]:
            e = four_well.ams(model, L.N_EVAL, score, _rng(key, "ams", t["score"], rep), kill=L.KILL_EVAL)
            rows.append({"score": t["score"], "rep": rep, "p": ref["p"], "value": e.value, "steps": e.steps,
                         "seconds": e.seconds})
    else:
        ctl = (L.exact_control(ref["committor"], model.eps) if t["score"] == "exact"
               else L.learned_control(pickle.load(open(_model_path(t["score"]), "rb")), model.eps))
        for rep in t["reps"]:
            clock = time.perf_counter()
            r = L.simulate(model, IS_PATHS, _rng(key, "is", t["score"], rep), ctl)
            st = L.is_stats(r["log_w"], r["hit"], ref["p"])
            rows.append({"score": t["score"], "rep": rep, "p": ref["p"], "value": st["p_hat"], "steps": r["steps"],
                         "seconds": time.perf_counter() - clock, "frac_hit": st["frac_hit"], "ess_frac": st["ess_frac"]})
            lw_all.append(r["log_w"])
            hit_all.append(r["hit"])
        (_gdir(g)/"is_paths").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(_gdir(g)/"is_paths"/f"{t['score']}-{t['reps'][0]:03d}.npz",
                            log_w=np.concatenate(lw_all), hit=np.concatenate(hit_all))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tmp.replace(path)
    return "ok"


def _eval_worker(t):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    clock = time.perf_counter()
    try:
        st = eval_one(t)
    except Exception as exc:          # a failed block does not stop the slice, and a rerun skips finished blocks
        import traceback
        traceback.print_exc()
        st = f"error: {exc!r}"
    return t["variant"], t["score"], t["reps"][0], st, round(time.perf_counter() - clock, 1)


def eval_slice(i: int, group: str = "first", k: int = 20, workers: int = 1) -> None:
    """Slice i of k of the group's blocks, run in a pool of ``workers`` processes."""
    import multiprocessing as mp
    ts = eval_tasks(group)[i::k]
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(_eval_worker, ts):
            print(json.dumps(r), flush=True)


def _rows(folder: Path) -> dict:
    g: dict = {}
    for f in sorted(folder.glob("*.jsonl")):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            g.setdefault(r["score"], []).append(r)
    return {k: sorted(v, key=lambda r: r["rep"]) for k, v in g.items()}


def _final(arm: str, s: int):
    tr = out_dir()/"train"/f"{arm}-{s}.jsonl"
    if not tr.exists():
        return None
    fin = [json.loads(l) for l in tr.read_text().splitlines() if '"final"' in l]
    return fin[-1] if fin else None


def summary(group: str = "first") -> dict:
    """Summary per variant and arm. Per seed, a degraded flag against the exact guide (sd of log >= 2x, or within-2x
    0.15 lower). Failed, stalled or capped seeds count as degraded. For IS also within 2x, median of replicate
    means, Hill alpha, IS minus AMS within-2x and steps."""
    seeds, reps = (SEEDS, EVAL_REPS) if group == "first" else (MAIN_SEEDS, MAIN_REPS)
    out = {"group": group, "variants": {}}
    for v in VARIANTS:
        os.environ["GATED_VARIANT"] = v
        gd = _gdir(group)
        ams, isg = _rows(gd/"ams"), _rows(gd/"is")
        o = L._summ([r["value"]/r["p"] for r in ams["oracle"]]) if "oracle" in ams else None
        ex = L._summ([r["value"]/r["p"] for r in isg["exact"]]) if "exact" in isg else None
        res = {"oracle_ams": o, "exact_is": ex, "arms": {}}
        for arm in ARMS:
            per, n_ok = {}, 0
            for s in seeds:
                name = f"{arm}-{s}"
                fin = _final(arm, s)
                row = {"train": None if fin is None else {k: fin.get(k) for k in (
                    "status", "eps_end", "total_steps", "iterations", "rollbacks", "probes", "drops_accepted",
                    "calibrations")}}
                done = fin is not None and fin.get("status") == "trained"
                if done and name in ams and o is not None:
                    a = L._summ([r["value"]/r["p"] for r in ams[name]])
                    row["ams"] = {**a, "sd_ratio": a["sd_log"]/o["sd_log"],
                                  "cost_vs_oracle": float(np.mean([r["steps"] for r in ams[name]])
                                                          / np.mean([r["steps"] for r in ams["oracle"]]))}
                    row["degraded"] = L._degraded(a, o) if (a["reps"] == reps and o["reps"] == reps) else None
                else:
                    row["degraded"] = True if (fin is not None and not done) else None
                    row["degraded_reason"] = "training did not end (failed/stalled/capped)" if row["degraded"] else "pending"
                if done and name in isg:
                    vals = np.array([r["value"]/r["p"] for r in isg[name]])
                    e = {**L._summ(vals), "median_of_replicate_means": float(np.median(vals))}
                    files = sorted((gd/"is_paths").glob(f"{name}-*.npz"))
                    if files:
                        lw = np.concatenate([np.load(f)["log_w"] for f in files])
                        hit = np.concatenate([np.load(f)["hit"] for f in files])
                        e["hill_alpha_top1"] = L.hill_alpha(lw[hit]) if hit.sum() > 200 else None
                        e["pooled_ratio"] = L.is_stats(lw, hit, L.reference()["p"]).get("ratio")
                    row["is"] = e
                    if "ams" in row:
                        row["q3_is_minus_ams_within_2x"] = e["within_2x"] - row["ams"]["within_2x"]
                per[name] = row
                n_ok += row["degraded"] is False
            decided = all(per[f"{arm}-{s}"]["degraded"] is not None for s in seeds)
            res["arms"][arm] = {"per_seed": per, "n_not_degraded": n_ok,
                                "n_degraded": len(seeds) - n_ok if decided else None}
        out["variants"][v] = res
    return out


# --------------------------------------------------------------------------- CLI

def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("train", "eval-slice", "summary", "tasks"))
    ap.add_argument("index", nargs="?", type=int)
    ap.add_argument("--group", default="first")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--slices", type=int, default=20)
    a = ap.parse_args(argv)
    if a.command == "train":
        train_task(a.index, a.group)
    elif a.command == "eval-slice":
        eval_slice(a.index, a.group, a.slices, a.workers)
    elif a.command == "summary":
        print(json.dumps(summary(a.group), indent=1, default=float))
    elif a.command == "tasks":
        print(len(train_tasks(a.group)) if a.group != "main" else 0, len(eval_tasks(
            "first" if a.group.startswith("main-") else a.group)))


if __name__ == "__main__":
    from studies.rare_events.trust_region_ce import main as _main
    _main(sys.argv[1:])
