"""Polishing of the control-learning models on the 16-dimensional gated diffusion (report Section 4.5).

A port of ``polishing.train_p1`` to the public ``gated16d`` interface, with no labels. It starts from a trained
control-learning model at eps = 0.1 and samples from the mixture M = 0.7 Q_cur + 0.3 Q_init. Each update is a
weighted cross-entropy step over a pool of 3 batches inside a trust region (path KL(Q_cur || Q_new) <= 0.1 nat).
It rolls back to the last validated controller when the effective sample size drops too far. Budget: 1e8 Euler
steps per seed. The output is the last validated controller plus its time offset.

Run: ``python -m studies.rare_events.gated16d_polishing train <task>`` (POLISH_TASKS[task] = (variant, seed)).
``main <i>`` trains the main-evaluation seed ``gated16d_control_learning.MAIN_TASKS[i]`` and then polishes it.
Models: $RARE_EVENTS_OUT/gated16d/lv2/models/polish-<variant>-<seed>.pkl. Training records:
.../train/polish-<variant>-<seed>.jsonl.
"""
from __future__ import annotations

import copy
import json
import math
import pickle
import sys
import time

import numpy as np
from scipy.special import logsumexp

from . import gated16d as H
from . import gated16d_control_learning as L

EPS, MIX, PATHS, BUDGET = 0.1, (0.7, 0.3), 384, 1.0e8
KL_MAX, BACKTRACK, ADAM, LR = 0.1, 12, 10, 1e-3
ROLL_ABS, ROLL_REL = 0.05, 0.5
POOL, CHUNK, STRIDE, DENSE = 3, 64, 10, (-0.05, 0.05)
CALIB_PATHS, KL_PATHS = 2048, 128
FIRST_SEEDS = (0, 1, 2)                       # first evaluation round
MAIN_SEEDS = (10, 11, 12, 13, 14, 15)         # main evaluation
POLISH_TASKS = [(v, s) for v in H.VARIANTS for s in FIRST_SEEDS] + [(v, s) for v in H.VARIANTS for s in MAIN_SEEDS]


def _rng(*key):
    return L._rng("polish", *key)


class _Unpickler(pickle.Unpickler):
    """Models pickled by ``python -m studies.rare_events.gated16d_control_learning train`` record their class as
    ``__main__.LV2Score``. Map it to ``gated16d_control_learning.LV2Score``."""

    def find_class(self, module, name):
        if module == "__main__" and name == "LV2Score":
            return L.LV2Score
        return super().find_class(module, name)


def load_model(path) -> L.LV2Score:
    with open(path, "rb") as f:
        return _Unpickler(f).load()


def init_score(variant: str, seed: int) -> tuple[L.LV2Score, dict]:
    """The trained ambient control-learning model of (variant, seed), offset removed. If its training ended above eps 0.1, the
    output layer is rescaled by eps_end / 0.1 (control_learning's level-change rescaling) and the init is flagged."""
    sc = copy.copy(load_model(L.out_dir()/"models"/f"lv2-{variant}-{seed}.pkl"))
    sc.offset = None
    lines = [json.loads(l) for l in (L.out_dir()/"train"/f"lv2-{variant}-{seed}.jsonl").read_text().splitlines()]
    fin = [r for r in lines if r.get("final")]
    eps_end = fin[0]["eps_end"] if fin else EPS
    if eps_end > EPS*1.0001:
        f_ = eps_end/EPS
        sc.weights = sc.weights[:-1] + [(sc.weights[-1][0]*f_, sc.weights[-1][1]*f_)]
    return sc, {"init_eps_end": eps_end, "init_rescaled": bool(eps_end > EPS*1.0001),
                "init_stalled": bool(fin[0].get("stalled")) if fin else None}


def control(score: L.LV2Score, X, step: int, eps: float) -> np.ndarray:
    _, g = score.value_grad(X, np.full(len(X), step*score.proto["dt"]), raw=True)
    return L.clip_norm(2*eps*g)[0]


def sample_mixture(env: H.Env, n: int, rng, cur: L.LV2Score, ini: L.LV2Score, mix=MIX) -> dict:
    """n paths from M = mix[0] Q_cur + mix[1] Q_init. log_w = -log dM/dP (full mixture density)."""
    N, dt, d = env.steps, env.dt, env.d
    eps = env.noise_scale**2/(2*dt)
    sig, sq = math.sqrt(2*eps), math.sqrt(dt)
    comp = rng.choice(2, size=n, p=np.asarray(mix)/np.sum(mix))
    same = cur is ini
    X = env.reset(n)
    XX, PP = np.empty((n, N + 1, d)), np.empty((n, N, d))
    XX[:, 0] = X
    lq = np.zeros((2, n))
    for s in range(N):
        e = rng.standard_normal((n, d))
        a0 = control(cur, X, s, eps)/sig
        a1 = a0 if same else control(ini, X, s, eps)/sig
        own = np.where((comp == 0)[:, None], a0, a1)
        xp = e + own*sq
        lq[0] += (a0*xp).sum(1)*sq - 0.5*(a0*a0).sum(1)*dt
        lq[1] += (a1*xp).sum(1)*sq - 0.5*(a1*a1).sum(1)*dt
        PP[:, s] = xp
        X = env.advance(X, s, own*sig, e)
        XX[:, s + 1] = X
    lm = logsumexp(np.stack([np.log(mix[0]) + lq[0], np.log(mix[1]) + lq[1]]), axis=0)
    return {"X": XX, "xiP": PP, "hit": env.failed(X), "log_w": -lm, "comp": comp, "steps": int(n*N)}


def batch_stats(b: dict) -> dict:
    st = L.is_stats(b["log_w"], b["hit"])
    return {"ess_frac": st["ess_frac"], "frac_hit": st["frac_hit"], "log_p_hat": st["log_p_hat"]}


def loss_steps(env: H.Env, rng) -> tuple[np.ndarray, np.ndarray]:
    N, dt = env.steps, env.dt
    lo, hi = int(round((env.gate[0]*dt + DENSE[0])/dt)), int(round((env.gate[1]*dt + DENSE[1])/dt))
    s = np.arange(N)
    dense = (s >= lo) & (s < hi)
    off = int(rng.integers(STRIDE))
    keep = dense | ((~dense) & ((s - off) % STRIDE == 0))
    return s[keep], np.where(dense[keep], 1.0, float(STRIDE))


def _feats_at(env, Xt, steps, mean, scale):
    import torch
    tf = torch.tensor(L.time_features(env, steps*env.dt), dtype=Xt.dtype).expand(Xt.shape[0], len(steps), -1)
    F = torch.cat([Xt, tf], dim=-1)
    return (F - torch.as_tensor(mean, dtype=Xt.dtype))/torch.as_tensor(scale, dtype=Xt.dtype)


def ce_grad_step(net, opt, env, mean, scale, X, xiP, wt, rng) -> float:
    """One Adam step on -sum_i w_i log dQ_theta/dP over failing pool paths (stratified time subsample)."""
    import torch
    steps, sw = loss_steps(env, rng)
    eps = env.noise_scale**2/(2*env.dt)
    sig, sq, dt = math.sqrt(2*eps), math.sqrt(env.dt), env.dt
    swt = torch.tensor(sw)
    opt.zero_grad()
    total = 0.0
    for a in range(0, len(X), CHUNK):
        Xt = torch.tensor(X[a:a + CHUNK][:, steps], dtype=torch.float64, requires_grad=True)
        z = net(_feats_at(env, Xt, steps, mean, scale)).squeeze(-1)
        g = torch.autograd.grad(z.sum(), Xt, create_graph=True)[0]
        u = 2*eps*g
        nrm = torch.linalg.vector_norm(u, dim=-1, keepdim=True)
        u = u*torch.clamp(L.U_CLIP/torch.clamp(nrm, min=1e-300), max=1.0)
        al = u/sig
        Pn = torch.tensor(xiP[a:a + CHUNK][:, steps])
        r = (al*Pn).sum(-1)*sq - 0.5*(al*al).sum(-1)*dt
        loss = -(torch.tensor(wt[a:a + CHUNK])*(r*swt).sum(1)).sum()
        loss.backward()
        total += float(loss.detach())
    opt.step()
    return total


def drift_on(score: L.LV2Score, eps: float, X: np.ndarray) -> np.ndarray:
    """u = norm-clipped 2 eps grad v at steps 0..N-1 of paths X: (B, N, D)."""
    B, N, d = X.shape[0], X.shape[1] - 1, X.shape[2]
    dt = score.proto["dt"]
    u = np.empty((B, N, d))
    for a in range(0, B, 16):
        Xa = X[a:a + 16, :-1]
        k = Xa.shape[0]
        _, g = score.value_grad(Xa.reshape(-1, d), np.tile(np.arange(N)*dt, k), raw=True)
        u[a:a + k] = L.clip_norm(2*eps*g)[0].reshape(k, N, d)
    return u


def path_kl(u_old, u_new, eps: float, dt: float) -> float:
    return float(np.mean(np.sum((u_new - u_old)**2, axis=(1, 2))*dt/(4*eps)))


def _params(net):
    return [p.detach().clone() for p in net.parameters()]


def _set_params(net, ps):
    import torch
    with torch.no_grad():
        for p, v in zip(net.parameters(), ps):
            p.copy_(v)


def _torch_net(score: L.LV2Score):
    import torch
    net = L._net(len(score.mean), 0)
    lin = [m for m in net if isinstance(m, torch.nn.Linear)]
    with torch.no_grad():
        for m, (w, b) in zip(lin, score.weights):
            m.weight.copy_(torch.tensor(w))
            m.bias.copy_(torch.tensor(b))
    return net


def _score(net, ref: L.LV2Score) -> L.LV2Score:
    import torch
    lin = [m for m in net if isinstance(m, torch.nn.Linear)]
    return L.LV2Score([(m.weight.detach().numpy().copy(), m.bias.detach().numpy().copy()) for m in lin], ref.mean,
                      ref.scale, ref.proto)


def update(net, opt, env, mean, scale, pool, X_inc, cur, ref, rng) -> dict:
    Xs = np.concatenate([b["X"][b["hit"]] for b in pool])
    Ps = np.concatenate([b["xiP"][b["hit"]] for b in pool])
    lw = np.concatenate([b["log_w"][b["hit"]] for b in pool])
    if not len(lw):
        return {"mode": "skip"}
    wt = np.exp(lw - lw.max())
    wt /= wt.sum()
    eps = env.noise_scale**2/(2*env.dt)
    old = _params(net)
    losses = [ce_grad_step(net, opt, env, mean, scale, Xs, Ps, wt, rng) for _ in range(ADAM)]
    new = _params(net)
    u_old = drift_on(cur, eps, X_inc)
    frac, kl = 1.0, None
    for k in range(BACKTRACK + 1):
        frac = 0.5**k
        _set_params(net, [o + frac*(nw - o) for o, nw in zip(old, new)])
        kl = path_kl(u_old, drift_on(_score(net, ref), eps, X_inc), eps, env.dt)
        if kl <= KL_MAX:
            break
    else:
        _set_params(net, old)
        frac, kl = 0.0, 0.0
    return {"mode": "ce", "pool_fail": int(len(lw)), "pool_ess": float(1.0/np.sum(wt*wt)), "loss_first": losses[0],
            "loss_last": losses[-1], "kl": kl, "step_frac": frac}


def train(variant: str, seed: int, log=print, *, budget: float = BUDGET, paths: int = PATHS,
          calib_paths: int = CALIB_PATHS, kl_paths: int = KL_PATHS, tag: str = "") -> dict:
    import torch
    rng = _rng("train", variant, seed)
    env = H.make_env(variant, eps=EPS)
    ini, iinfo = init_score(variant, seed)
    mean, scale = ini.mean, ini.scale
    net = _torch_net(ini)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    cur, val, best = ini, ini, None
    pool, total, it, rollbacks, n_valid, n_valid_upd = [], 0, 0, 0, 0, 0
    status = "done"
    while total + paths*env.steps + calib_paths*env.steps <= budget:
        clock = time.perf_counter()
        b = sample_mixture(env, paths, rng, cur, ini)
        total += b["steps"]
        it += 1
        st = batch_stats(b)
        thr = ROLL_ABS if best is None else max(ROLL_ABS, ROLL_REL*best)
        info = {}
        if st["ess_frac"] >= thr:
            val = cur
            best = st["ess_frac"] if best is None else max(best, st["ess_frac"])
            info["validated"] = True
            n_valid += 1
            n_valid_upd += cur is not ini
        else:
            rollbacks += 1
            cur = val
            net = _torch_net(cur)
            opt = torch.optim.Adam(net.parameters(), lr=LR)
            info["rollback"] = True
        pool = (pool + [b])[-POOL:]
        inc = b["comp"] == 0
        up = update(net, opt, env, mean, scale, pool, b["X"][inc] if inc.any() else b["X"], cur, ini, rng)
        cur = _score(net, ini)
        rec = {"kind": "batch", "variant": variant, "seed": seed, "iter": it, "total_steps": total, "threshold": thr,
               **st, **info, **{f"upd_{k}": v for k, v in up.items()}, "seconds": time.perf_counter() - clock}
        log(json.dumps(rec, default=float))
        if not all(np.isfinite([up.get("loss_first", 0.0), up.get("loss_last", 0.0)])):
            status = "failed"
            break
    off, cinfo = L.ceoff(val, env, _rng("calib", variant, seed), calib_paths)
    final = copy.copy(val)
    final.offset = off
    total += cinfo["offset_steps"]
    kp = sample_mixture(env, kl_paths, _rng("kl", variant, seed), ini, ini, mix=(1.0, 1e-300))
    kl_init = path_kl(drift_on(ini, EPS, kp["X"]), drift_on(val, EPS, kp["X"]), EPS, env.dt)
    with open(L.out_dir()/"models"/f"polish-{variant}-{seed}{tag}.pkl", "wb") as f:
        pickle.dump(final, f)
    fin = {"final": True, "variant": variant, "seed": seed, "status": status if off is not None else "failed",
           "total_steps": total, "iterations": it, "rollbacks": rollbacks, "best_validated_ess": best,
           "n_validated": n_valid, "n_validated_updated": n_valid_upd, "validated_fraction": n_valid/max(it, 1),
           "no_polish": bool(val is ini), "kl_init_to_output": kl_init, **iinfo, **cinfo}
    log(json.dumps(fin, default=float))
    return fin


def train_task(task: int, **kw) -> None:
    variant, seed = POLISH_TASKS[task]
    folder = L.out_dir()/"train"
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder/f"polish-{variant}-{seed}.jsonl", "w") as f:
        def log(line):
            f.write(line + "\n")
            f.flush()
            print(line[:400], flush=True)
        train(variant, seed, log, **kw)


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv[0] == "train":
        train_task(int(argv[1]))
    elif argv[0] == "main":
        # one main-evaluation seed end to end: control learning (penalty 0.1 on "ou"), then polishing
        i = int(argv[1])
        arm, variant, seed = L.MAIN_TASKS[i]
        L.train_task(i, main=True, reg_lam=0.1 if variant == "ou" else 0.0)
        train_task(POLISH_TASKS.index((variant, seed)))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
