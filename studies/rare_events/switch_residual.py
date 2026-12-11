"""Backward-equation residual training on the genetic switch, without labels (report Section 4.5 and Appendix A).

The network learns l = log q of the switch committor from the backward equation
dq/dt + sum_j a_j(x, t) (q(x + nu_j, t) - q(x, t)) = 0 alone. Changes from ``antibiotic_residual``:
(1) l = m(x) log s(tau) + g(x, tau) NN(x, t) with m(x) = max(0, B - 10) and s = tau/(tau + TAU_S), so the terminal
condition holds exactly. (2) A relative residual rho = R/D that is scale-free across the range of q.
(3) float64, Adam then L-BFGS. (4) A curriculum that moves the pulse end 25 -> 40 -> 55 -> 70 min.
(5) Collocation states from AMS guided by the current model, with phase weights, terminal-layer points and
residual-based adaptive resampling (RAR-D). Arms: ``pinn2`` (all of the above) and ``nocurr`` (no curriculum).

Usage (from the repository root):

  python -m studies.rare_events.switch_residual {tasks,run,analyze} STAGE [INDEX]
  python -m studies.rare_events.switch_residual report

Stages: ``train`` (6 tasks = arm x seed), ``eval`` (AMS n = 200, 5% removed per step, 50 runs per model) and ``diag``
(Spearman and log error against the exact q on states visited by AMS). Outputs in $RARE_EVENTS_OUT/switch_residual.
``report`` writes the summary. The copy used in the report is results/switch/label_free_residual.json.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from studies.rare_events.common import SEED_KEYS

OUT = Path(os.environ.get("RARE_EVENTS_OUT", "output"))/"switch_residual"
KEY = SEED_KEYS["switch_residual"]
ARMS = ("pinn2", "nocurr")
SEEDS = (0, 1, 2)
REPS, BLOCK, N, KILL = 50, 25, 200, 0.05

PULSE_AT, READ_AT, THRESHOLD, R1_PULSE_END = 10.0, 80.0, 10, 70.0
TAU_S = 10.0          # protein decay time (1/decay rate), min
TAU_MIN = 1e-3        # smallest time to read used in collocation, min
CURRICULUM = (25.0, 40.0, 55.0, 70.0)

CFG = dict(hidden=64, depth=3, rounds=(2, 2, 2, 3), harvest_runs=10, harvest_n=100, harvest_kill=0.1, keep=0.02,
           cap=30_000, pool_cap=60_000, colloc=4500, terminal=1000, rar_add=1500, rar_keep=2500,
           rar_candidates=20_000, adam_steps=1000, adam_lr=2e-3, rar_every=250, lbfgs_iter=200, jitter=5.0,
           diag_runs=5)


def arm_schedule(arm: str, cfg: dict) -> list[tuple[float, int]]:
    """(pulse_end, rounds) per curriculum step. ``nocurr`` runs the same total number of rounds, all at the switch's
    pulse end."""
    rounds = list(cfg["rounds"])
    stages = CURRICULUM[-len(rounds):] if len(rounds) < len(CURRICULUM) else CURRICULUM
    if arm == "pinn2":
        return list(zip(stages, rounds))
    if arm == "nocurr":
        return [(R1_PULSE_END, int(sum(rounds)))]
    raise ValueError(arm)


# Protocol

def stage_problem(pulse_end: float):
    """The switch protocol with the given pulse end (70 for the switch itself): Problem built from the simulator only, no
    references."""
    from stochsim.science.stochastic.toggle import ToggleProtocol
    from .estimators import Problem
    protocol = ToggleProtocol(pulse_at=PULSE_AT, pulse_end=float(pulse_end), read_at=READ_AT, threshold=THRESHOLD)
    return Problem(protocol.network, protocol.timeline(), protocol.initial_state(), condition="base")


def read_cursor(problem) -> int:
    return max(i for i, e in enumerate(problem.timeline.events) if type(e.operation).__name__ == "Read")


def condition_at(network, t: np.ndarray, pulse_end: float) -> np.ndarray:
    """The rate condition in force at time t (the induced pulse is [PULSE_AT, pulse_end))."""
    induced, base = network.condition_index("induced"), network.condition_index("base")
    return np.where((t >= PULSE_AT) & (t < pulse_end), induced, base).astype(np.int64)


def phase_at(t: np.ndarray, pulse_end: float) -> np.ndarray:
    return np.where(t < PULSE_AT, 0, np.where(t < pulse_end, 1, 2)).astype(np.int64)


def phase_weights(t: np.ndarray, pulse_end: float) -> np.ndarray:
    """Phase weights: inverse frequency over the protocol phase, clipped at 20, mean 1."""
    from .reweighting_ablation import inverse_frequency
    return inverse_frequency(phase_at(t, pulse_end)).astype(np.float64)


# The ansatz (NumPy and torch, same maths)

N_FEATURES = 10


def features_np(x: np.ndarray, t: np.ndarray, pulse_end: float) -> np.ndarray:
    """x: (m, 5) counts (A, B, O, OA, OB), t: (m,). Continuous in t (ramps with kinks at the event times)."""
    x = np.asarray(x, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    T = READ_AT
    return np.column_stack([np.log1p(x[:, 0])/4.0, np.log1p(x[:, 1])/4.0, x[:, 2], x[:, 3], x[:, 4], t/T,
                            np.maximum(PULSE_AT - t, 0.0)/T, np.maximum(pulse_end - t, 0.0)/T,
                            np.maximum(t - pulse_end, 0.0)/T, np.full(len(t), pulse_end/T)])


def features_torch(x, t, pulse_end: float):
    import torch
    T = READ_AT
    x = x.to(torch.float64)
    relu = torch.relu
    return torch.stack([torch.log1p(x[:, 0])/4.0, torch.log1p(x[:, 1])/4.0, x[:, 2], x[:, 3], x[:, 4], t/T,
                        relu(PULSE_AT - t)/T, relu(pulse_end - t)/T, relu(t - pulse_end)/T,
                        torch.full_like(t, pulse_end/T)], dim=1)


def distance_to_failure(x: np.ndarray) -> np.ndarray:
    """m(x) = max(0, B - threshold): the fewest reactions that bring free B to the failing read."""
    return np.maximum(np.asarray(x)[:, 1] - THRESHOLD, 0)


def build_net(cfg: dict, seed: int):
    import torch
    torch.manual_seed(seed)
    layers, width = [], N_FEATURES
    for _ in range(cfg["depth"]):
        layers += [torch.nn.Linear(width, cfg["hidden"]), torch.nn.Tanh()]
        width = cfg["hidden"]
    layers.append(torch.nn.Linear(width, 1))
    return torch.nn.Sequential(*layers).to(torch.float64)


def log_q_torch(net, x, t, pulse_end: float):
    """l(x, t) = m log s(tau) + g NN. x (m, 5) int64 tensor, t (m,) float64 tensor (may require grad)."""
    import torch
    tau = READ_AT - t
    m = torch.clamp(x[:, 1] - THRESHOLD, min=0).to(torch.float64)
    log_s = torch.log(tau) - torch.log(tau + TAU_S)
    g = torch.where(m > 0, torch.ones_like(tau), tau/(tau + TAU_S))
    return m*log_s + g*net(features_torch(x, t, pulse_end)).squeeze(-1)


@dataclass
class Pinn2Score:
    """AMS guide: l(x, t) (NumPy forward pass, float64), -1e300 after the read."""

    weights: list
    pulse_end: float
    read_cursor: int
    cost: dict = field(default_factory=dict)

    def log_q(self, x: np.ndarray, t: np.ndarray) -> np.ndarray:
        a = features_np(x, t, self.pulse_end)
        for w, b in self.weights[:-1]:
            a = np.tanh(a @ w.T + b)
        w, b = self.weights[-1]
        nn = (a @ w.T + b).ravel()
        tau = np.maximum(READ_AT - np.asarray(t, dtype=np.float64), 1e-300)
        m = distance_to_failure(x).astype(np.float64)
        s = tau/(tau + TAU_S)
        with np.errstate(divide="ignore"):
            out = np.where(m > 0, m*np.log(s) + nn, s*nn)
        return np.maximum(out, -1e300)

    def __call__(self, ens, indices: np.ndarray) -> np.ndarray:
        indices = np.asarray(indices, dtype=np.int64)
        if len(indices) == 0:
            return np.empty(0)
        out = self.log_q(ens.x[indices, 0, :], ens.t[indices])
        out[ens.cursor[indices] > self.read_cursor] = -1e300
        return out


def export(net, pulse_end: float, rc: int, cost: dict | None = None) -> Pinn2Score:
    import torch
    lin = [m for m in net if isinstance(m, torch.nn.Linear)]
    return Pinn2Score([(m.weight.detach().numpy().copy(), m.bias.detach().numpy().copy()) for m in lin],
                      float(pulse_end), rc, dict(cost or {}))


# Residual

class Colloc:
    """Collocation points with their reaction neighbours (only reactions with positive propensity)."""

    def __init__(self, network, x: np.ndarray, t: np.ndarray, pulse_end: float, w: np.ndarray | None = None):
        import torch
        x = np.asarray(x, dtype=np.int64)
        t = np.asarray(t, dtype=np.float64)
        cond = condition_at(network, t, pulse_end)
        a = network.propensities(x, cond, np.ones(len(x)))                       # (m, J)
        i, j = np.nonzero(a > 0)
        nb = np.maximum(x[i] + network.change[j], 0)
        self.n = len(x)
        self.x, self.t_np, self.pulse_end = x, t, float(pulse_end)
        self.X = torch.tensor(x)
        self.T = torch.tensor(t)
        self.a0 = torch.tensor(a.sum(axis=1))
        self.pi = torch.tensor(i)
        self.pa = torch.tensor(a[i, j])
        self.NB = torch.tensor(nb)
        self.w = torch.tensor(np.ones(len(x)) if w is None else np.asarray(w, dtype=np.float64))


FD_H = 1e-4  # min. Forward difference for the network part of dl/dt (right derivative at the pulse edges)


def _log_q_and_dt(net, x, t, pulse_end: float):
    """l and dl/dt: the terminal factor analytically, the network part by a forward difference (no double backward)."""
    import torch
    tau = READ_AT - t
    m = torch.clamp(x[:, 1] - THRESHOLD, min=0).to(torch.float64)
    log_s = torch.log(tau) - torch.log(tau + TAU_S)
    dlog_s = -1.0/tau + 1.0/(tau + TAU_S)
    pos = m > 0
    g = torch.where(pos, torch.ones_like(tau), tau/(tau + TAU_S))
    dg = torch.where(pos, torch.zeros_like(tau), -TAU_S/(tau + TAU_S)**2)
    both = net(features_torch(torch.cat([x, x]), torch.cat([t, t + FD_H]), pulse_end)).squeeze(-1)
    nn, nn_h = both[:len(t)], both[len(t):]
    return m*log_s + g*nn, m*dlog_s + dg*nn + g*(nn_h - nn)/FD_H


def residual(net, c: Colloc, create_graph: bool = True, exact_dt: bool = False):
    """(rho, l): the relative residual and log q at the collocation points. ``exact_dt``: dl/dt by autograd
    (double backward, used in tests to check the forward difference)."""
    import torch
    if exact_dt:
        t = c.T.clone().requires_grad_(True)
        l0 = log_q_torch(net, c.X, t, c.pulse_end)
        (dl,) = torch.autograd.grad(l0.sum(), t, create_graph=create_graph)
    else:
        l0, dl = _log_q_and_dt(net, c.X, c.T, c.pulse_end)
    lnb = log_q_torch(net, c.NB, c.T[c.pi], c.pulse_end)
    if not create_graph:
        l0, dl, lnb = l0.detach(), dl.detach(), lnb.detach()
    e = torch.exp(torch.clamp(lnb - l0[c.pi], max=300.0))
    S = torch.zeros(c.n, dtype=torch.float64).index_add(0, c.pi, c.pa*e)
    R = dl + S - c.a0
    D = (dl.abs() + S + c.a0).detach()
    return R/D, l0


def loss_fn(net, c: Colloc):
    import torch
    rho, l0 = residual(net, c)
    return torch.sum(c.w*rho**2)/torch.sum(c.w) + torch.mean(torch.relu(l0)**2)


# Collocation sampling

def _live(states, problem):
    rc = read_cursor(problem)
    keep = (states.cursor <= rc) & (states.t < READ_AT - TAU_MIN)
    return states.x[keep, 0, :].astype(np.int64), states.t[keep].astype(np.float64)


def _jitter(t: np.ndarray, rng, width: float) -> np.ndarray:
    jit = rng.random(len(t)) < 0.5
    out = np.where(jit, t + rng.uniform(-width, width, len(t)), t)
    return np.clip(out, 0.0, READ_AT - TAU_MIN)


def base_points(px, pt, n: int, rng, cfg) -> tuple[np.ndarray, np.ndarray]:
    i = rng.integers(0, len(px), size=n)
    return px[i].copy(), _jitter(pt[i], rng, cfg["jitter"])


def terminal_points(px, pt, n: int, pulse_end: float, rng) -> tuple[np.ndarray, np.ndarray]:
    """Terminal-layer points: pool states (post-pulse ones preferred), tau log-uniform in [TAU_MIN, 10], and half of
    them with free B redrawn uniformly in [0, 25] so both sides of the threshold are covered."""
    post = np.flatnonzero(pt >= pulse_end)
    src = post if len(post) >= 10 else np.arange(len(px))
    x = px[rng.choice(src, size=n)].copy()
    redraw = rng.random(n) < 0.5
    x[redraw, 1] = rng.integers(0, 26, size=int(redraw.sum()))
    tau = np.exp(rng.uniform(np.log(TAU_MIN), np.log(10.0), size=n))
    return x, READ_AT - tau


def candidates(network, px, pt, n: int, pulse_end: float, rng, cfg) -> tuple[np.ndarray, np.ndarray]:
    """RAR candidates: half pool states, half one-reaction neighbours of pool states (a reaction drawn with
    probability proportional to its propensity), all with time jitter."""
    h = n//2
    x1, t1 = base_points(px, pt, h, rng, cfg)
    x2, t2 = base_points(px, pt, n - h, rng, cfg)
    a = network.propensities(x2, condition_at(network, t2, pulse_end), np.ones(len(x2)))
    cum = np.cumsum(a, axis=1)
    u = rng.random(len(x2))*cum[:, -1]
    j = np.minimum((cum < u[:, None]).sum(axis=1), a.shape[1] - 1)
    x2 = np.maximum(x2 + network.change[j], 0)
    return np.concatenate([x1, x2]), np.concatenate([t1, t2])


def rar_select(net, network, cx, ct, n: int, pulse_end: float, rng) -> tuple[np.ndarray, np.ndarray, float]:
    """RAR-D (Wu et al. 2023): draw n candidates with probability proportional to rho^2/mean(rho^2) + 1."""
    import torch
    with torch.no_grad():
        rho = np.concatenate([residual(net, Colloc(network, cx[k:k + 5000], ct[k:k + 5000], pulse_end),
                                       create_graph=False)[0].numpy() for k in range(0, len(cx), 5000)])
    r2 = rho**2
    p = r2/max(r2.mean(), 1e-300) + 1.0
    p = p/p.sum()
    idx = rng.choice(len(cx), size=min(n, len(cx)), replace=False, p=p)
    return cx[idx], ct[idx], float(np.sqrt(r2.mean()))


# Training

def _hand_guide(problem):
    from .common import _r1_guide
    return _r1_guide(problem)


def _optimize(net, network, colloc_fn, rar: dict, pulse_end: float, rng, cfg: dict) -> dict:
    """Adam with RAR refreshes, one more RAR refresh, then L-BFGS (rolled back if it ends worse)."""
    import torch
    rec = {}
    opt = torch.optim.Adam(net.parameters(), lr=cfg["adam_lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg["adam_steps"], 1),
                                                       eta_min=cfg["adam_lr"]/10)
    c = colloc_fn(rar)
    rec["loss_start"] = float(loss_fn(net, c).detach())
    rar_rms = []
    for step in range(cfg["adam_steps"]):
        if step > 0 and step % cfg["rar_every"] == 0:
            rar_rms.append(_refresh(net, network, rar, pulse_end, rng, cfg))
            c = colloc_fn(rar)
        opt.zero_grad()
        loss = loss_fn(net, c)
        loss.backward()
        opt.step()
        sched.step()
    rar_rms.append(_refresh(net, network, rar, pulse_end, rng, cfg))
    c = colloc_fn(rar)
    rec["loss_after_adam"] = before = float(loss_fn(net, c).detach())
    saved = [p.detach().clone() for p in net.parameters()]
    lb = torch.optim.LBFGS(net.parameters(), lr=1.0, max_iter=cfg["lbfgs_iter"], history_size=50,
                           line_search_fn="strong_wolfe", tolerance_grad=1e-10, tolerance_change=1e-14)

    def closure():
        lb.zero_grad()
        value = loss_fn(net, c)
        value.backward()
        return value

    t0 = time.perf_counter()
    lb.step(closure)
    after = float(loss_fn(net, c).detach())
    rec["lbfgs_seconds"] = time.perf_counter() - t0
    if not np.isfinite(after) or after > before:
        with torch.no_grad():
            for p, s in zip(net.parameters(), saved):
                p.copy_(s)
        rec["lbfgs_rolled_back"] = True
        after = before
    rec["loss_after_lbfgs"] = after
    rec["rar_candidate_rms_rho"] = rar_rms
    return rec


def _refresh(net, network, rar: dict, pulse_end: float, rng, cfg) -> float:
    cx, ct = candidates(network, rar["px"], rar["pt"], cfg["rar_candidates"], pulse_end, rng, cfg)
    x, t, rms = rar_select(net, network, cx, ct, cfg["rar_add"], pulse_end, rng)
    rar["x"] = np.concatenate([rar["x"], x])[-cfg["rar_keep"]:]
    rar["t"] = np.concatenate([rar["t"], t])[-cfg["rar_keep"]:]
    return rms


def train(arm: str, seed: int, cfg: dict = CFG, save=None, log=print) -> tuple[Pinn2Score, list]:
    """Train one arm, one seed. Uses only the simulator, the hand-built guide and the protocol (no labels)."""
    import torch
    from .learned_scores import harvest_states
    from .common import _rng
    torch.set_default_dtype(torch.float64)
    rng = _rng(SEED_KEYS["switch_residual_train"], arm, seed)
    net = build_net(cfg, seed)
    records, model, total_reactions, t_start = [], None, 0, time.perf_counter()
    for stage, (pulse_end, rounds) in enumerate(arm_schedule(arm, cfg)):
        problem = stage_problem(pulse_end)
        network, rc = problem.network, read_cursor(problem)
        pool_x, pool_t = [], []
        for r in range(rounds):
            t0 = time.perf_counter()
            guide = _hand_guide(problem) if model is None else Pinn2Score(model.weights, pulse_end, rc)
            states, reactions = harvest_states(problem, guide, rng, runs=cfg["harvest_runs"], n=cfg["harvest_n"],
                                               keep=cfg["keep"], cap=cfg["cap"])
            total_reactions += reactions
            hx, ht = _live(states, problem)
            pool_x.append(hx)
            pool_t.append(ht)
            px, pt = np.concatenate(pool_x), np.concatenate(pool_t)
            if len(px) > cfg["pool_cap"]:
                keep = rng.choice(len(px), size=cfg["pool_cap"], replace=False)
                px, pt = px[keep], pt[keep]
            harvest_s = time.perf_counter() - t0
            bx, bt = base_points(px, pt, cfg["colloc"], rng, cfg)
            tx, tt = terminal_points(px, pt, cfg["terminal"], pulse_end, rng)
            rar = {"px": px, "pt": pt, "x": np.empty((0, 5), np.int64), "t": np.empty(0)}

            def colloc_fn(rar, bx=bx, bt=bt, tx=tx, tt=tt, network=network, pulse_end=pulse_end):
                x = np.concatenate([bx, tx, rar["x"]])
                t = np.concatenate([bt, tt, rar["t"]])
                return Colloc(network, x, t, pulse_end, phase_weights(t, pulse_end))

            opt_rec = _optimize(net, network, colloc_fn, rar, pulse_end, rng, cfg)
            model = export(net, pulse_end, rc)
            rec = {"arm": arm, "seed": seed, "stage": stage, "pulse_end": pulse_end, "round": r,
                   "harvest_reactions": int(reactions), "harvest_states": int(len(hx)),
                   "harvest_phase_counts": np.bincount(phase_at(ht, pulse_end), minlength=3).tolist(),
                   "harvest_min_B_post": int(hx[ht >= pulse_end, 1].min()) if np.any(ht >= pulse_end) else None,
                   "pool": int(len(px)), "harvest_seconds": harvest_s,
                   "round_seconds": time.perf_counter() - t0, "total_reactions": int(total_reactions), **opt_rec}
            records.append(rec)
            log(json.dumps(rec))
            if save is not None:
                save(f"s{stage}-r{r}", model)
    model.cost = {"training_reactions": int(total_reactions), "training_seconds": time.perf_counter() - t_start}
    return model, records


def diag_harvest(model: Pinn2Score, arm: str, seed: int, cfg: dict = CFG):
    """States visited by AMS runs on the switch guided by the final model (own stream). Saved for ``diag``."""
    from .learned_scores import harvest_states
    from .common import _rng
    problem = stage_problem(R1_PULSE_END)
    states, reactions = harvest_states(problem, model, _rng(SEED_KEYS["switch_residual_diag"], arm, seed),
                                       runs=cfg["diag_runs"], n=cfg["harvest_n"], keep=cfg["keep"], cap=cfg["cap"])
    return states, reactions


# Stages

def model_path(arm: str, seed: int, tag: str = "final") -> Path:
    return OUT/"models"/f"{arm}-{seed}-{tag}.pkl"


def _dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        pickle.dump(obj, f)
    os.replace(tmp, path)


def _write(folder: Path, index: int, rows: list) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder/f"{index:05d}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, default=float) + "\n")


def _rows(folder: Path) -> list[dict]:
    return [json.loads(l) for p in sorted(folder.glob("*.jsonl")) for l in p.read_text().splitlines() if l.strip()]


def score_names() -> list[str]:
    return ["oracle"] + [f"{a}:{s}" for a in ARMS for s in SEEDS]


def tasks(stage: str) -> list[dict]:
    if stage == "train":
        return [{"arm": a, "seed": s} for a in ARMS for s in SEEDS]
    if stage == "eval":
        return [{"score": n, "reps": list(range(a, a + BLOCK))} for n in score_names() for a in range(0, REPS, BLOCK)]
    if stage == "diag":
        return [{}]
    raise ValueError(stage)


def _load_score(name: str):
    arm, seed = name.split(":")
    with open(model_path(arm, int(seed)), "rb") as f:
        return pickle.load(f)


def run(stage: str, index: int) -> None:
    task = tasks(stage)[index]
    if stage == "train":
        arm, seed = task["arm"], task["seed"]
        cfg, out = CFG, OUT

        def save(tag, model):
            _dump(out/"models"/f"{arm}-{seed}-{tag}.pkl", model)

        model, recs = train(arm, seed, cfg, save=save)
        _dump(out/"models"/f"{arm}-{seed}-final.pkl", model)
        states, dreact = diag_harvest(model, arm, seed, cfg)
        (out/"diag_states").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out/"diag_states"/f"{arm}-{seed}.npz", x=states.x, t=states.t, cursor=states.cursor,
                            condition=states.condition, volume=states.volume)
        recs.append({"arm": arm, "seed": seed, "final": True, **model.cost, "diag_harvest_reactions": int(dreact)})
        _write(out/"train", index, recs)
        return
    from . import headroom
    from .estimators import ams
    from .common import _rng
    built = headroom.system("r1")
    problem, truth = built["problem"], built["truth"]
    if stage == "diag":
        rows = []
        for name in score_names()[1:]:
            arm, seed = name.split(":")
            path = OUT/"diag_states"/f"{arm}-{seed}.npz"
            if model_path(arm, int(seed)).exists() and path.exists():
                rows.append({"score": name, **diag_one(_load_score(name), path, built["oracle"])})
        _write(OUT/"diag", 0, rows)
        return
    score = built["oracle"] if task["score"] == "oracle" else _load_score(task["score"])
    rows = []
    for rep in task["reps"]:
        e = ams(problem, N, score, _rng(KEY, task["score"], rep), kill=KILL)
        rows.append({"score": task["score"], "rep": rep, "truth": truth, "value": e.value, "reactions": e.reactions,
                     "seconds": e.seconds})
    _write(OUT/"eval", index, rows)


# Diagnostic (not used in training)

TAU_BINS = (0.0, 1.0, 5.0, 10.0, 30.0, 70.0, 80.0)


def diag_one(model: Pinn2Score, path: Path, oracle=None) -> dict:
    """Diagnostic only. Spearman and log error of the model against the exact FSP q, by time to read."""
    from scipy.stats import spearmanr
    from stochsim.science.stochastic import Ensemble
    if oracle is None:
        from . import headroom
        oracle = headroom.system("r1")["oracle"]
    d = np.load(path)
    ens = Ensemble(d["x"], d["t"], d["condition"], d["volume"], d["cursor"])
    live = np.flatnonzero((d["cursor"] <= model.read_cursor) & (d["t"] < READ_AT))
    q = np.asarray(oracle(ens, live), dtype=float)
    lm = model(ens, live)
    ok = (q > 1e-300) & (lm > -1e299)
    lq, lm, tau = np.log(q[ok]), lm[ok], READ_AT - d["t"][live][ok]
    shift = float(np.median(lm - lq))
    out = {"states": int(ok.sum()), "spearman": float(spearmanr(lm, lq)[0]), "median_shift": shift,
           "median_abs_log_err": float(np.median(np.abs(lm - lq))),
           "median_abs_log_err_shifted": float(np.median(np.abs(lm - lq - shift))), "by_tau": {}}
    for lo, hi in zip(TAU_BINS, TAU_BINS[1:]):
        s = (tau >= lo) & (tau < hi)
        if s.sum() < 10:
            continue
        out["by_tau"][f"{lo:g}-{hi:g}"] = {
            "states": int(s.sum()), "spearman": float(spearmanr(lm[s], lq[s])[0]),
            "median_abs_log_err_shifted": float(np.median(np.abs(lm[s] - lq[s] - shift))),
            "median_signed_err_shifted": float(np.median(lm[s] - lq[s] - shift))}
    return out


# Summary

PLAIN_WITHIN_2X, MAX_ZEROS = 0.137, 0.10     # accuracy threshold per seed: plain training's within-2x rate, zeros


def _summ(v: np.ndarray) -> dict:
    floored = np.maximum(v, 1e-3)
    return {"reps": int(len(v)), "within_2x": float(np.mean((v > .5) & (v < 2))), "zeros": float(np.mean(v == 0)),
            "median": float(np.median(v)), "mean": float(v.mean()), "sd_log": float(np.std(np.log(floored)))}


def analyze(stage: str = "eval") -> dict:
    groups: dict = {}
    for r in _rows(OUT/stage):
        groups.setdefault(r["score"], []).append(r)
    out = {}
    for k, rs in sorted(groups.items()):
        rs = sorted(rs, key=lambda r: r["rep"])
        v = np.array([r["value"] for r in rs])/rs[0]["truth"]
        out[k] = {**_summ(v), "reactions_mean": float(np.mean([r["reactions"] for r in rs])),
                  "seconds_mean": float(np.mean([r["seconds"] for r in rs])), "values": v.tolist()}
    return out


def report() -> dict:
    """Per seed and arm: AMS accuracy (accurate when within-2x >= 13.7% and zeros <= 10%), whether it is degraded
        relative to the exact guide (sd of log >= 2x the exact guide's, or within-2x 0.15 lower), the training cost and
        the diagnostic.
    """
    ev = analyze("eval")
    train_rows = {(r["arm"], r["seed"]): r for r in _rows(OUT/"train") if r.get("final")}
    diag = {r["score"]: r for r in _rows(OUT/"diag")} if (OUT/"diag").exists() else {}
    o = ev.get("oracle")
    arms = {}
    for a in ARMS:
        per_seed, accurate = {}, []
        for s in SEEDS:
            k = f"{a}:{s}"
            if k not in ev:
                per_seed[s] = None
                continue
            e = ev[k]
            ok = bool(e["within_2x"] >= PLAIN_WITHIN_2X and e["zeros"] <= MAX_ZEROS)
            degraded = None if o is None else bool(e["sd_log"] >= 2*o["sd_log"] or
                                                    e["within_2x"] <= o["within_2x"] - 0.15)
            tr = train_rows.get((a, s), {})
            per_seed[s] = {**{kk: vv for kk, vv in e.items() if kk != "values"}, "degraded": degraded,
                           "training_reactions": tr.get("training_reactions"),
                           "training_seconds": tr.get("training_seconds"),
                           "diag_spearman": diag.get(k, {}).get("spearman"),
                           "diag_median_abs_log_err_shifted": diag.get(k, {}).get("median_abs_log_err_shifted")}
            accurate.append(ok)
        complete = len(accurate) == len(SEEDS)
        pooled = None
        if complete:
            pooled = {kk: vv for kk, vv in _summ(np.concatenate([ev[f"{a}:{s}"]["values"] for s in SEEDS])).items()}
        arms[a] = {"per_seed": per_seed, "seeds_accurate": int(sum(accurate)), "complete": complete, "pooled": pooled}
    return {"bar_within_2x": PLAIN_WITHIN_2X, "bar_zeros": MAX_ZEROS,
            "oracle": None if o is None else {k: v for k, v in o.items() if k != "values"}, "arms": arms}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("tasks", "run", "analyze", "report"))
    ap.add_argument("stage", nargs="?", default="eval")
    ap.add_argument("index", nargs="?", type=int)
    a = ap.parse_args(argv)
    if a.command == "tasks":
        print(len(tasks(a.stage)))
    elif a.command == "run":
        run(a.stage, a.index)
    elif a.command == "report":
        print(json.dumps(report(), indent=1))
    else:
        res = analyze(a.stage)
        print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "values"} for k, v in res.items()}, indent=1))


if __name__ == "__main__":
    # Run as a module so that pickled Pinn2Score objects load from any entry point.
    from studies.rare_events.switch_residual import main as _main
    _main(sys.argv[1:])
