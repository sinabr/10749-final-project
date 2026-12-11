"""16-site chain: label-free polishing of the control-learning models (report sections 4.5 and 4.6).

Same method as ``gated16d_polishing``. Starts from the control-learning model of the same seed at the target noise.
Paths are sampled from the mixture 0.7 Q_cur + 0.3 Q_init. Each batch takes 10 Adam steps on a weighted
cross-entropy loss over a pool of 3 batches, inside a trust region KL(Q_cur || Q_new) <= 0.1 nat. The controller
rolls back to the last validated one when a batch's ESS/384 falls below max(0.05, 0.5 x best). The budget is
1e8 x 500/3000 chain steps (the same number of batches as 1e8 steps at 3000 steps per path). Output: the last
validated controller plus its time offset.

Run: ``python -m studies.rare_events.chain16_polishing train <task>`` (seed = chain16_control_learning.TASKS[task],
run after the control-learning task of that seed). ``chain <task>`` trains the control-learning model and then polishes
it. Models: $RARE_EVENTS_OUT/chain16/learn/models/polish-<seed>.pkl. Logs: .../train/polish-<seed>.jsonl.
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

from . import chain16 as A
from . import chain16_control_learning as L

MIX, PATHS = (0.7, 0.3), 384
BUDGET = 1.0e8*500/3000
KL_MAX, BACKTRACK, ADAM, LR = 0.1, 12, 10, 1e-3
ROLL_ABS, ROLL_REL = 0.05, 0.5
POOL, CHUNK = 3, 64
CALIB_PATHS, KL_PATHS = 2048, 128


def _rng(*key):
    return L._rng("polish", *key)


def init_score(seed: int) -> tuple[L.LV2Score, dict]:
    """The trained control-learning model of ``seed`` without its offset.

    If training ended above the target eps, the output layer is rescaled by eps_end / eps_target."""
    with open(L.out_dir()/"models"/f"lv2-{seed}.pkl", "rb") as f:
        sc = pickle.load(f)
    sc = copy.copy(sc)
    sc.offset = None
    lines = [json.loads(l) for l in (L.out_dir()/"train"/f"lv2-{seed}.jsonl").read_text().splitlines()]
    fin = [r for r in lines if r.get("final")]
    tgt = L.target_eps()
    eps_end = fin[0]["eps_end"] if fin else tgt
    resc = eps_end > tgt*1.0001
    if resc:
        f_ = eps_end/tgt
        sc.weights = sc.weights[:-1] + [(sc.weights[-1][0]*f_, sc.weights[-1][1]*f_)]
    return sc, {"init_eps_end": eps_end, "init_rescaled": bool(resc),
                "init_stalled": bool(fin[0].get("stalled")) if fin else None,
                "init_train_steps": fin[0].get("train_sim_steps") if fin else None}


def control(score: L.LV2Score, X, step: int, eps: float) -> np.ndarray:
    _, g = score.value_grad(X, np.full(len(X), step*score.proto["dt"]), raw=True)
    return L.clip_norm(2*eps*g)[0]


def sample_mixture(env, n: int, rng, cur: L.LV2Score, ini: L.LV2Score, mix=MIX) -> dict:
    """n paths from M = mix[0] Q_cur + mix[1] Q_init, with log_w = -log dM/dP."""
    N, dt, d = env.steps, env.dt, env.d
    eps = L.env_eps(env)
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


def ce_grad_step(net, opt, env, mean, scale, X, xiP, wt) -> float:
    """One Adam step on -sum_i w_i log dQ_theta/dP over the failing pool paths (all time steps)."""
    import torch
    eps = L.env_eps(env)
    sig, sq, dt = math.sqrt(2*eps), math.sqrt(env.dt), env.dt
    steps = np.arange(env.steps)
    opt.zero_grad()
    total = 0.0
    for a in range(0, len(X), CHUNK):
        Xt = torch.tensor(X[a:a + CHUNK][:, :-1], dtype=torch.float64, requires_grad=True)
        _, u = L.torch_control(net, env, eps, mean, scale, Xt, steps)
        al = u/sig
        Pn = torch.tensor(xiP[a:a + CHUNK])
        r = (al*Pn).sum(-1)*sq - 0.5*(al*al).sum(-1)*dt
        loss = -(torch.tensor(wt[a:a + CHUNK])*r.sum(1)).sum()
        loss.backward()
        total += float(loss.detach())
    opt.step()
    return total


def drift_on(score: L.LV2Score, eps: float, X: np.ndarray) -> np.ndarray:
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


def update(net, opt, env, mean, scale, pool, X_inc, cur, ref) -> dict:
    Xs = np.concatenate([b["X"][b["hit"]] for b in pool])
    Ps = np.concatenate([b["xiP"][b["hit"]] for b in pool])
    lw = np.concatenate([b["log_w"][b["hit"]] for b in pool])
    if not len(lw):
        return {"mode": "skip"}
    wt = np.exp(lw - lw.max())
    wt /= wt.sum()
    eps = L.env_eps(env)
    old = _params(net)
    losses = [ce_grad_step(net, opt, env, mean, scale, Xs, Ps, wt) for _ in range(ADAM)]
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


def train(seed: int, log=print, *, budget: float = BUDGET, paths: int = PATHS, calib_paths: int = CALIB_PATHS,
          kl_paths: int = KL_PATHS, tag: str = "") -> dict:
    import os
    import torch
    torch.set_num_threads(int(os.environ.get("CHAIN16_THREADS", "1")))
    rng = _rng("train", seed)
    env = A.make_env()                       # target noise level
    eps = L.env_eps(env)
    ini, iinfo = init_score(seed)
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
        up = update(net, opt, env, mean, scale, pool, b["X"][inc] if inc.any() else b["X"], cur, ini)
        cur = _score(net, ini)
        rec = {"kind": "batch", "seed": seed, "iter": it, "total_steps": total, "threshold": thr,
               **st, **info, **{f"upd_{k}": v for k, v in up.items()}, "seconds": time.perf_counter() - clock}
        log(json.dumps(rec, default=float))
        if not all(np.isfinite([up.get("loss_first", 0.0), up.get("loss_last", 0.0)])):
            status = "failed"
            break
    off, cinfo = L.ceoff(val, env, _rng("calib", seed), calib_paths)
    final = copy.copy(val)
    final.offset = off
    total += cinfo["offset_steps"]
    kp = sample_mixture(env, kl_paths, _rng("kl", seed), ini, ini, mix=(1.0, 1e-300))
    kl_init = path_kl(drift_on(ini, eps, kp["X"]), drift_on(val, eps, kp["X"]), eps, env.dt)
    with open(L.out_dir()/"models"/f"polish-{seed}{tag}.pkl", "wb") as f:
        pickle.dump(final, f)
    fin = {"final": True, "seed": seed, "status": status if off is not None else "failed",
           "total_steps": total, "iterations": it, "rollbacks": rollbacks, "best_validated_ess": best,
           "n_validated": n_valid, "n_validated_updated": n_valid_upd, "validated_fraction": n_valid/max(it, 1),
           "no_polish": bool(val is ini), "kl_init_to_output": kl_init, **iinfo, **cinfo}
    log(json.dumps(fin, default=float))
    return fin


def train_task(seed: int, **kw) -> dict:
    folder = L.out_dir()/"train"
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder/f"polish-{seed}.jsonl", "w") as f:
        def log(line):
            f.write(line + "\n")
            f.flush()
            print(line[:400], flush=True)
        return train(seed, log, **kw)


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    seed = L.TASKS[int(argv[1])]
    if argv[0] == "train":
        train_task(seed)
    elif argv[0] == "chain":
        L.train_task(seed)
        train_task(seed)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
