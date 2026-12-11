"""Polishing of control-learning models on the gated diffusion (label-free), against the unpolished control.

Supports Section 4.5 (label-free training, Fig. 5) and Appendix A of the report. The saved summary used by the report
is results/gated_diffusion/label_free/polishing.json (``summary --group main``).

Methods per variant and seed. ``p0`` is the trained control-learning model plus its time offset (evaluation only).
``p1`` (polishing) starts from that model at eps = 0.1 and takes trust-region cross-entropy steps (KL <= 0.1 nat)
under the mixture M = 0.7 Q_cur + 0.3 Q_init, rolling back when the effective sample size drops. ``p2`` is the
cross-entropy method of ``control_learning`` with a similar rollback. Training uses only the simulator, terminal
outcomes, path noise and the protocol schedule. The exact solution is used only for evaluation: ``first``
(seeds 0-2, 50 AMS runs per model) and ``main`` (seeds 10-15, 200 runs per model).

Usage: ``python -m studies.rare_events.polishing {train-slice,eval,summary,tasks} [index] [--group first|main]
[--slices K] [--workers W]``. Outputs in $RARE_EVENTS_OUT/time_offset/<variant>/s2/.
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
from . import trust_region_ce as S1
from stochsim.streams import derive_seed
from studies.rare_events.common import SEED_KEYS

# seed keys (fixed strings): training, first evaluation round, main evaluation, offset calibration
KEY_TRAIN, KEY_FIRST, KEY_MAIN, KEY_CAL = (SEED_KEYS["polishing_train"], SEED_KEYS["polishing_first"],
                                           SEED_KEYS["polishing_main"], SEED_KEYS["polishing_calib"])
ARMS = ("p1", "p2")                 # trained arms
ALL_ARMS = ("p0", "p1", "p2")      # p0 = control: the p1 init + ceoff (evaluation only)
VARIANTS = ("base", "preload")
FIRST_SEEDS = (0, 1, 2)
MAIN_SEEDS = (10, 11, 12, 13, 14, 15)
FIRST_REPS, MAIN_REPS, BLOCK = 50, 200, 10
CALIB_PATHS = 2048

# p1
P1_EPS, P1_MIX, P1_PATHS, P1_BUDGET = 0.1, (0.7, 0.3, 0.0), 384, 1.0e8
P1_KL, P1_ADAM, P1_LR = 0.1, 10, 1e-3
P1_ROLL_ABS, P1_ROLL_REL = 0.05, 0.5
# p2
P2_ROLL, P2_LR_FLOOR = 0.05, L.LR/8


def variant() -> str:
    return L.variant()


def out_dir() -> Path:
    return T.out_dir()/"s2"


def _rng(key: str, *parts) -> np.random.Generator:
    return np.random.default_rng(derive_seed(T.ROOT, key, variant(), *parts))


def init_path(seed: int) -> Path:
    """p1 initial model: control-learning seed s (s = 0-2) or seed s - 10 (s = 10-15)."""
    if seed in FIRST_SEEDS:
        return T.out_dir().parent/"src_models"/variant()/f"lv2-{seed}.pkl"
    return T.out_dir().parent/"lv2c"/"src"/variant()/f"lv2-{seed - 10}.pkl"


def ceoff_calibrate(score, rng, n: int = CALIB_PATHS) -> tuple:
    """Time offset ceoff (``time_offset.offsets``) from n fresh controlled paths at eps = 0.1. Also reports the
    split-half RMS."""
    m = L.base_model(0.1)
    raw = T.with_offset(score, None)
    r = L.simulate(m, n, rng, L.learned_control(raw, m.eps), keep=True)
    V, S = T.path_terms(raw, r["X"], r["xiP"], m.eps, m.dt)
    c = T.offsets(V, S, r["hit"], r["log_w"])["ceoff"]
    h = n//2
    A = T.offsets(V[:h], S[:h], r["hit"][:h], r["log_w"][:h])["ceoff"]
    B = T.offsets(V[h:], S[h:], r["hit"][h:], r["log_w"][h:])["ceoff"]
    st = L.is_stats(r["log_w"], r["hit"])
    info = {"split_rms": float(np.sqrt(np.mean((A - B)**2))), "calib_ess": st["ess_frac"], "calib_hits": int(r["hit"].sum()),
            "calib_steps": int(r["steps"])}
    return T.with_offset(score, c), info


# --------------------------------------------------------------------------- p1: polish

def value_torch_feats(model, X, steps, mean, scale):
    """Standardized ``control_learning`` features (x, y, t/T, time left to each event / T) at the given steps, as torch."""
    import torch
    t = steps*model.dt
    T_ = model.horizon
    events = np.array([*model.edges, T_])
    rest = np.column_stack([t/T_, np.clip(events[None, :] - t[:, None], 0.0, None)/T_])
    rest_t = torch.tensor(rest, dtype=X.dtype).expand(X.shape[0], len(t), -1)
    F = torch.cat([X, rest_t], dim=-1)
    return (F - torch.as_tensor(mean, dtype=X.dtype))/torch.as_tensor(scale, dtype=X.dtype)


def p1_grad_step(net, opt, model, mean, scale, X, xiP, wt, rng) -> float:
    """``trust_region_ce.ce_grad_step`` on ``control_learning`` features (same stratified time subsample and chunking)."""
    import torch
    steps, sw = S1.loss_steps(model, rng)
    sig, sq, dt, eps = math.sqrt(2*model.eps), math.sqrt(model.dt), model.dt, model.eps
    swt = torch.tensor(sw)
    opt.zero_grad()
    total = 0.0
    for a in range(0, len(X), S1.CHUNK):
        Xt = torch.tensor(X[a:a + S1.CHUNK][:, steps], dtype=torch.float64, requires_grad=True)
        z = net(value_torch_feats(model, Xt, steps, mean, scale)).squeeze(-1)
        g = torch.autograd.grad(z.sum(), Xt, create_graph=True)[0]
        ax = torch.clamp(2*eps*g[..., 0], -L.DRIFT_CLIP, L.DRIFT_CLIP)/sig
        ay = torch.clamp(2*eps*g[..., 1], -L.DRIFT_CLIP, L.DRIFT_CLIP)/sig
        Pn = torch.tensor(xiP[a:a + S1.CHUNK][:, steps])
        r = (ax*Pn[..., 0] + ay*Pn[..., 1])*sq - 0.5*(ax*ax + ay*ay)*dt
        loss = -(torch.tensor(wt[a:a + S1.CHUNK])*(r*swt).sum(1)).sum()
        loss.backward()
        total += float(loss.detach())
    opt.step()
    return total


def p1_update(net, opt, model, mean, scale, kw, pool, X_inc, cur, rng) -> dict:
    Xs = np.concatenate([b["X"][b["hit"]] for b in pool])
    Ps = np.concatenate([b["xiP"][b["hit"]] for b in pool])
    lw = np.concatenate([b["log_w"][b["hit"]] for b in pool])
    if not len(lw):
        return {"mode": "skip"}
    wt = np.exp(lw - lw.max())
    wt /= wt.sum()
    old = S1._params(net)
    losses = [p1_grad_step(net, opt, model, mean, scale, Xs, Ps, wt, rng) for _ in range(P1_ADAM)]
    new = S1._params(net)
    u_old = S1.drift_on(cur, model.eps, X_inc)
    frac, kl = 1.0, None
    for k in range(S1.BACKTRACK + 1):
        frac = 0.5**k
        S1._set_params(net, [o + frac*(nw - o) for o, nw in zip(old, new)])
        kl = S1.path_kl(u_old, S1.drift_on(L._to_score(net, mean, scale, kw), model.eps, X_inc), model.eps, model.dt)
        if kl <= P1_KL:
            break
    else:
        S1._set_params(net, old)
        frac, kl = 0.0, 0.0
    return {"mode": "ce", "pool_fail": int(len(lw)), "pool_ess": float(1.0/np.sum(wt*wt)), "loss_first": losses[0],
            "loss_last": losses[-1], "kl": kl, "step_frac": frac}


def train_p1(seed: int, log=print, budget: float = P1_BUDGET, paths: int = P1_PATHS, calib_paths: int = CALIB_PATHS):
    import torch
    torch.set_num_threads(int(os.environ.get("POLISHING_THREADS", "1")))
    rng = _rng(KEY_TRAIN, "p1", seed)
    with open(init_path(seed), "rb") as fh:
        init = T.with_offset(pickle.load(fh), None)
    m = L.base_model(P1_EPS)
    kw, mean, scale = init.model_kw, init.mean, init.scale
    net = T._torch_net(init, 0)
    opt = torch.optim.Adam(net.parameters(), lr=P1_LR)
    cur, val, best = init, init, None
    pool, recs, total, it, rollbacks = [], [], 0, 0, 0
    n_valid, n_valid_upd = 0, 0
    status = "done"
    while total + paths*m.steps + calib_paths*m.steps <= budget:
        clock = time.perf_counter()
        b = S1.sample_mixture(m, paths, rng, cur, init, mix=P1_MIX)
        total += b["steps"]
        it += 1
        st = S1.batch_stats(b)
        thr = P1_ROLL_ABS if best is None else max(P1_ROLL_ABS, P1_ROLL_REL*best)
        info = {}
        if st["ess_frac"] >= thr:
            val = cur                                   # validated: the controller that generated this batch
            best = st["ess_frac"] if best is None else max(best, st["ess_frac"])
            info["validated"] = True
            n_valid += 1
            n_valid_upd += cur is not init
        else:
            rollbacks += 1
            cur = val
            S1._load_into(net, cur)
            opt = torch.optim.Adam(net.parameters(), lr=P1_LR)
            info["rollback"] = True
        pool = (pool + [b])[-S1.POOL:]
        inc = b["comp"] == 0
        up = p1_update(net, opt, m, mean, scale, kw, pool, b["X"][inc] if inc.any() else b["X"], cur, rng)
        cur = L._to_score(net, mean, scale, kw)
        r = {"kind": "batch", "arm": "p1", "seed": seed, "iter": it, "total_steps": total, "threshold": thr, **st,
             **info, **{f"upd_{k}": v for k, v in up.items()}, "seconds": time.perf_counter() - clock}
        recs.append(r)
        log(json.dumps(r, default=float))
        if not all(np.isfinite([up.get("loss_first", 0.0), up.get("loss_last", 0.0)])):
            status = "failed"
            break
    final, cinfo = ceoff_calibrate(val, _rng(KEY_CAL, "p1", seed), calib_paths)
    total += cinfo["calib_steps"]
    # reporting: path KL from the init to the output controller, on fresh init paths (not counted in the budget)
    kp = S1.sample_mixture(m, 128, _rng(KEY_CAL, "p1-kl", seed), init, init, mix=(1.0, 1e-300, 1e-300))
    kl_init = S1.path_kl(S1.drift_on(init, m.eps, kp["X"]), S1.drift_on(val, m.eps, kp["X"]), m.eps, m.dt)
    return final, recs, {"status": status, "total_steps": total, "iterations": it, "rollbacks": rollbacks,
                         "best_validated_ess": best, "n_validated": n_valid, "n_validated_updated": n_valid_upd,
                         "validated_fraction": n_valid/max(it, 1), "no_polish": bool(val is init),
                         "kl_init_to_output": kl_init, **cinfo}


def make_p0(seed: int, log=print, calib_paths: int = CALIB_PATHS):
    """Control p0: the p1 initial model + ceoff from a fresh draw under key KEY_CAL ("p0", seed)."""
    with open(init_path(seed), "rb") as fh:
        init = T.with_offset(pickle.load(fh), None)
    final, cinfo = ceoff_calibrate(init, _rng(KEY_CAL, "p0", seed), calib_paths)
    return final, [], {"status": "done", "total_steps": cinfo["calib_steps"], **cinfo}


# --------------------------------------------------------------------------- p2: ce + rollback

def train_p2(seed: int, log=print, max_outer: int = L.MAX_OUTER2, paths=(L.PATHS_CTRL, L.PATHS_FREE),
             gsteps: int = L.GSTEPS, batch: int = L.BATCH, calib_paths: int = CALIB_PATHS):
    """``control_learning.train_adaptive(arm="ce")`` plus a rollback. On a low-ESS batch it restores the last validated
    controller, drops the batch and halves the learning rate."""
    import torch
    torch.set_num_threads(int(os.environ.get("POLISHING_THREADS", "1")))
    rng = _rng(KEY_TRAIN, "p2", seed)
    target = L.base_model()
    kw = L._model_kw(target)
    net = opt = mean = scale = None
    eps, level, it_level, pool = L.EPS0, 0, 0, []
    records, total_steps = [], 0
    lr = L.LR                        # base rate: halved at each rollback, floored at LR/8
    decay = 1.0                      # x 0.3 for the last 20 outer iterations at eps = 0.1, as in control_learning
    snap = None                      # (state_dict copy, eps) of the last validated controller
    rollbacks = 0
    for k in range(max_outer):
        m = L.base_model(eps)
        if eps == L.EPS_TARGET and k == max_outer - 20 and opt is not None:
            decay = L.LR_DECAY[1]
            for grp in opt.param_groups:
                grp["lr"] = lr*decay
        clock = time.perf_counter()
        score = None if net is None else L._to_score(net, mean, scale, kw)
        pre = None if net is None else {kk: v.clone() for kk, v in net.state_dict().items()}
        ctrl = L.simulate(m, paths[0], rng, None if score is None else L.learned_control(score, eps), keep=True)
        free = L.simulate(m, paths[1], rng, None, keep=True)
        total_steps += ctrl["steps"] + free["steps"]
        bt = {key: np.concatenate([ctrl[key], free[key]]) for key in ("X", "xiP", "hit", "log_w")}
        if net is None:
            S = bt["X"][:, ::10].reshape(-1, 2)
            tt = np.broadcast_to((np.arange(0, m.steps + 1, 10)*m.dt)[None, :], bt["X"][:, ::10, 0].shape).ravel()
            F = L.features64(target, S[:, 0], S[:, 1], tt)
            mean, scale = F.mean(axis=0), F.std(axis=0) + 1e-6
            net = L._net(F.shape[1], 1000*seed + 7)
            opt = torch.optim.Adam(net.parameters(), lr=lr)
        st = L.is_stats(ctrl["log_w"], ctrl["hit"])
        ess = st.get("ess_frac") or 0.0
        rolled = False
        if score is not None and ess >= P2_ROLL:
            snap = (pre, eps)
        elif score is not None and snap is not None:          # rollback
            rolled = True
            rollbacks += 1
            state, e0 = snap
            net.load_state_dict(state)
            if e0 != eps:
                with torch.no_grad():
                    net[-1].weight.mul_(e0/eps)
                    net[-1].bias.mul_(e0/eps)
            lr = max(P2_LR_FLOOR, lr/2)
            opt = torch.optim.Adam(net.parameters(), lr=lr*decay)
        if not rolled:
            pool = (pool + [bt])[-L.POOL_ITERS:]
        P = ({key: np.concatenate([b[key] for b in pool]) for key in bt} if pool else
             {key: bt[key][:0] for key in bt})
        fail = np.flatnonzero(P["hit"])
        sim_sec = time.perf_counter() - clock
        losses, mode = [], "none"
        for _ in range(gsteps):
            if not len(fail):
                mode = "skip"
                break
            lw = P["log_w"][fail]
            pw = np.exp(lw - lw.max())
            pw /= pw.sum()
            idx = fail[rng.choice(len(fail), size=batch, replace=True, p=pw)]
            mode = "ce"
            opt.zero_grad()
            loss = L.ce_loss(net, m, mean, scale, P["X"][idx], P["xiP"][idx])
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        rec = {"kind": "batch", "arm": "p2", "seed": seed, "outer": k, "level": level, "eps": eps, "iter": it_level,
               "frac_hit_ctrl": st["frac_hit"], "frac_hit_free": float(free["hit"].mean()),
               "is_log_p_hat": st.get("log_p_hat"), "is_ess_frac": st.get("ess_frac"), "rollback": rolled, "lr": opt.param_groups[0]["lr"],
               "pool_fail": int(len(fail)), "pool": int(len(P["hit"])), "mode": mode,
               "loss_mean": float(np.mean(losses)) if losses else None, "sim_seconds": sim_sec,
               "seconds": time.perf_counter() - clock, "total_steps": total_steps}
        records.append(rec)
        log(json.dumps(rec, default=float))
        if losses and not all(np.isfinite(losses)):
            return None, records, {"status": "failed", "total_steps": total_steps, "rollbacks": rollbacks}
        it_level += 1
        lvl = [r for r in records if r.get("level") == level]
        if (eps > L.EPS_TARGET and it_level >= L.MIN_ITERS
                and np.mean([r["frac_hit_ctrl"] for r in lvl[-3:]]) >= L.ADV_FRAC):
            new = max(L.EPS_TARGET, round(eps*L.EPS_RATIO, 6))
            if new < L.EPS_TARGET*1.05:
                new = L.EPS_TARGET
            with torch.no_grad():
                net[-1].weight.mul_(eps/new)
                net[-1].bias.mul_(eps/new)
            eps, level, it_level, pool = new, level + 1, 0, []
    last = [r for r in records if r["level"] == level][-5:]
    final_ess = float(np.mean([r["is_ess_frac"] or 0.0 for r in last]))
    score = L._to_score(net, mean, scale, kw)
    status = "done" if eps == L.EPS_TARGET else "stalled"
    final, cinfo = ceoff_calibrate(score, _rng(KEY_CAL, "p2", seed), calib_paths)
    total_steps += cinfo["calib_steps"]
    return final, records, {"status": status, "eps_end": eps, "levels": level + 1, "total_steps": total_steps,
                            "rollbacks": rollbacks, "lr_end": opt.param_groups[0]["lr"], "final_ess_last5": final_ess,
                            "collapsed_final_ess_lt_0.05": bool(final_ess < 0.05), **cinfo}


# --------------------------------------------------------------------------- task driver

def train_tasks() -> list[tuple]:
    """First-round tasks, then the main tasks. Per (seed, variant): the p0 calibration, p1 and p2."""
    first = [(v, a, s) for s in FIRST_SEEDS for v in VARIANTS for a in ALL_ARMS]
    main = [(v, a, s) for s in MAIN_SEEDS for v in VARIANTS for a in ALL_ARMS]
    return first + main


def train_one(task) -> tuple:
    v, arm, s = task
    os.environ["GATED_VARIANT"] = v
    os.environ.setdefault("OMP_NUM_THREADS", os.environ.get("POLISHING_THREADS", "1"))
    name = f"{arm}-{s}"
    path = out_dir()/"train"/f"{name}.jsonl"
    if path.exists():
        return v, name, "skip"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    clock = time.perf_counter()
    try:
        with open(tmp, "w") as fh:
            def log(line):
                fh.write(line + "\n")
                fh.flush()
            final, _, summ = {"p0": make_p0, "p1": train_p1, "p2": train_p2}[arm](s, log=log)
            summ = {"kind": "final", "arm": arm, "seed": s, "variant": v, **summ,
                    "seconds": time.perf_counter() - clock}
            if final is not None:
                (out_dir()/"models").mkdir(parents=True, exist_ok=True)
                with open(out_dir()/"models"/f"{name}.pkl", "wb") as mf:
                    pickle.dump(final, mf)
            log(json.dumps(summ, default=float))
        tmp.replace(path)
        return v, name, summ["status"]
    except Exception as exc:
        import traceback
        traceback.print_exc()
        return v, name, f"error: {exc!r}"


def train_slice(i: int, k: int, workers: int) -> None:
    import multiprocessing as mp
    all_ = train_tasks()
    c = -(-len(all_)//k)                       # contiguous chunks: slices 0-5 hold the first-round trainings (k = 18)
    ts = all_[i*c:(i + 1)*c]
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(train_one, ts):
            print(json.dumps(r), flush=True)


# --------------------------------------------------------------------------- evaluation (exact solution only here)

def _gdir(group: str) -> Path:
    return out_dir()/("first" if group == "first" else "main")


def eval_blocks(group: str) -> list[dict]:
    out = []
    if group == "first":
        for v in VARIANTS:
            for name in ["oracle", *[f"{a}-{s}" for a in ALL_ARMS for s in FIRST_SEEDS]]:
                for b in range(0, FIRST_REPS, BLOCK):
                    out.append({"variant": v, "group": group, "score": name, "reps": list(range(b, b + BLOCK))})
        return out
    selected = main_pairs()
    for v in VARIANTS:
        arms = [a for vv, a in selected if vv == v]
        if "p1" in arms:
            arms = ["p0", *arms]           # p0 is evaluated whenever p1 is
        if not arms:
            continue
        for name in ["oracle", *[f"{a}-{s}" for a in arms for s in MAIN_SEEDS]]:
            for b in range(0, MAIN_REPS, BLOCK):
                out.append({"variant": v, "group": group, "score": name, "reps": list(range(b, b + BLOCK))})
    return out


def main_pairs() -> list[tuple]:
    """The (variant, arm) pairs of the main evaluation: first-round models not degraded on at least 2 of 3 seeds."""
    rd = summary("first")
    return [(v, a) for v in VARIANTS for a in ARMS if rd["variants"][v]["arms"][a]["main_eval"] is True]


def eval_block(t: dict) -> tuple:
    from . import four_well
    os.environ["GATED_VARIANT"] = t["variant"]
    key = KEY_FIRST if t["group"] == "first" else KEY_MAIN
    path = _gdir(t["group"])/"ams"/f"{t['score']}-{t['reps'][0]:03d}.jsonl"
    if path.exists():
        return t["variant"], t["score"], t["reps"][0], "skip"
    mp_ = out_dir()/"models"/f"{t['score']}.pkl"
    if t["score"] != "oracle" and not mp_.exists():
        return t["variant"], t["score"], t["reps"][0], "no model"
    model, ref = L.base_model(), L.reference()
    score = ref["committor"] if t["score"] == "oracle" else pickle.load(open(mp_, "rb"))
    rows = []
    for rep in t["reps"]:
        e = four_well.ams(model, L.N_EVAL, score, _rng(key, "ams", t["score"], rep), kill=L.KILL_EVAL)
        rows.append({"score": t["score"], "rep": rep, "p": ref["p"], "value": e.value, "steps": e.steps,
                     "seconds": e.seconds})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tmp.replace(path)
    return t["variant"], t["score"], t["reps"][0], "ok"


def _gw(t):
    try:
        return eval_block(t)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        return t["variant"], t["score"], t["reps"][0], f"error: {exc!r}"


def evaluate(i: int, k: int, workers: int, group: str) -> None:
    import multiprocessing as mp
    ts = eval_blocks(group)
    print(json.dumps({"group": group, "blocks": len(ts), "pairs": main_pairs() if group == "main" else None}),
          flush=True)
    ts = ts[i::k]
    ts.sort(key=lambda t: t["score"] != "oracle")
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(_gw, ts):
            print(json.dumps(r), flush=True)


def _final(name: str):
    p = out_dir()/"train"/f"{name}.jsonl"
    if not p.exists():
        return None
    f = [json.loads(l) for l in p.read_text().splitlines() if '"final"' in l]
    return f[-1] if f else None


def _lv2c_within(v: str) -> dict:
    """Control learning + ceoff (``control_learning_offset``) within 2x per seed, for comparison with p1."""
    g: dict = {}
    for f in sorted((T.out_dir().parent/"lv2c"/v/"ams").glob("*.jsonl")):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            g.setdefault(r["score"], []).append(r["value"]/r["p"])
    return {k.split("__")[0]: L._summ(x)["within_2x"] for k, x in g.items() if k != "oracle"}


def summary(group: str = "first") -> dict:
    """Summary per variant and arm. A seed is degraded if sd of log >= 2x the exact guide's, within-2x is 0.15
    lower, training failed, or p2 did not reach eps = 0.1. Exact-guide level: sd ratio <= 1.3 and within 2x >=
    the exact guide's - 0.05. For ``first``, ``main_eval`` marks the arms not degraded on at least 2 of 3 seeds."""
    seeds, reps = (FIRST_SEEDS, FIRST_REPS) if group == "first" else (MAIN_SEEDS, MAIN_REPS)
    out = {"group": group, "variants": {}}
    for v in VARIANTS:
        os.environ["GATED_VARIANT"] = v
        g: dict = {}
        for f in sorted((_gdir(group)/"ams").glob("*.jsonl")):
            for line in f.read_text().splitlines():
                r = json.loads(line)
                g.setdefault(r["score"], {})[r["rep"]] = r
        vals = {k: np.array([d[r]["value"]/d[r]["p"] for r in sorted(d)]) for k, d in g.items()}
        steps = {k: float(np.mean([d[r]["steps"] for r in d])) for k, d in g.items()}
        o = L._summ(vals["oracle"]) if "oracle" in vals else None
        lv2c = _lv2c_within(v)
        res = {"oracle": o, "arms": {}}
        for a in ALL_ARMS:
            per, n_deg, decided = {}, 0, True
            for s in seeds:
                name = f"{a}-{s}"
                fin = _final(name)
                row = {"train": None if fin is None else {k: fin.get(k) for k in (
                    "status", "eps_end", "total_steps", "iterations", "rollbacks", "best_validated_ess", "lr_end",
                    "final_ess_last5", "collapsed_final_ess_lt_0.05", "split_rms", "calib_ess", "n_validated",
                    "n_validated_updated", "validated_fraction", "no_polish", "kl_init_to_output")}}
                bad = fin is not None and fin.get("status") in ("failed", "stalled")
                if fin is None:
                    row["degraded"] = None
                    decided = False
                elif bad:
                    row["degraded"] = True
                    row["degraded_reason"] = fin.get("status")
                elif name in vals and o is not None and len(vals[name]) == reps and o["reps"] == reps:
                    e = L._summ(vals[name])
                    row.update(within_2x=e["within_2x"], sd_ratio=e["sd_log"]/o["sd_log"], zeros=e["zeros"],
                               mean_over_p=e["mean"], cost_vs_oracle=steps[name]/steps["oracle"],
                               degraded=L._degraded(e, o),
                               oracle_level=bool(e["sd_log"]/o["sd_log"] <= 1.3 and e["within_2x"] >= o["within_2x"] - 0.05))
                    if a == "p1":
                        k0 = f"lv2-{s if s in FIRST_SEEDS else s - 10}"
                        row["lv2c_same_init_within_2x"] = lv2c.get(k0)
                        if row["lv2c_same_init_within_2x"] is not None:
                            row["diff_vs_lv2c"] = e["within_2x"] - row["lv2c_same_init_within_2x"]
                else:
                    row["degraded"] = None
                    decided = False
                n_deg += bool(row["degraded"])
                per[name] = row
            ok = len(seeds) - n_deg
            res["arms"][a] = {"per_seed": per, "n_degraded": n_deg if decided else None}
            if group == "first":
                res["arms"][a]["main_eval"] = None if not decided else ok >= 2
            if group == "main":       # seeds 13-15: p1/p0 inits not shared with the first round (descriptive)
                fr = [per[f"{a}-{s}"].get("degraded") for s in (13, 14, 15)]
                res["arms"][a]["fresh_inits_13_15_n_degraded"] = (int(sum(map(bool, fr)))
                                                                   if all(x is not None for x in fr) else None)
        res["p1_minus_p0"] = _paired(vals, seeds, reps)
        out["variants"][v] = res
    return out


def _paired(vals: dict, seeds, reps: int, boots: int = 4000) -> dict | None:
    """p1 - p0 pooled within-2x over seeds where both exist, with a 95% bootstrap CI over seeds and then runs.
    ``polishing_helps`` is true if the CI is above 0."""
    pairs = [s for s in seeds if len(vals.get(f"p1-{s}", [])) == reps and len(vals.get(f"p0-{s}", [])) == reps]
    if not pairs:
        return None
    w = lambda x: (x > .5) & (x < 2)
    a = [w(vals[f"p1-{s}"]) for s in pairs]
    b = [w(vals[f"p0-{s}"]) for s in pairs]
    d = float(np.mean(np.concatenate(a)) - np.mean(np.concatenate(b)))
    rng = np.random.default_rng(20261206)
    bs = []
    for _ in range(boots):
        pick = rng.integers(len(pairs), size=len(pairs))
        x = np.concatenate([a[i][rng.integers(reps, size=reps)] for i in pick])
        y = np.concatenate([b[i][rng.integers(reps, size=reps)] for i in pick])
        bs.append(x.mean() - y.mean())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"seeds": list(pairs), "diff": d, "ci95": [float(lo), float(hi)], "polishing_helps": bool(lo > 0),
            "per_seed": {s: float(a[i].mean() - b[i].mean()) for i, s in enumerate(pairs)}}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("train-slice", "eval", "summary", "tasks"))
    ap.add_argument("index", nargs="?", type=int, default=0)
    ap.add_argument("--slices", type=int, default=1)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--group", default="first", choices=("first", "main"))
    a = ap.parse_args(argv)
    if a.command == "train-slice":
        train_slice(a.index, a.slices, a.workers)
    elif a.command == "eval":
        evaluate(a.index, a.slices, a.workers, a.group)
    elif a.command == "summary":
        print(json.dumps(summary(a.group), indent=1, default=float))
    else:
        print(len(train_tasks()), len(eval_blocks("first")))


if __name__ == "__main__":
    from studies.rare_events.polishing import main as _main
    _main(sys.argv[1:])
