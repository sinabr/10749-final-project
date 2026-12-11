"""Backward-equation residual training on the antibiotic system: learn l = log q without labels.

The loss is the mean squared residual of the log-space backward equation
    dl/dt + sum_j a_j(x) (exp(l(x + nu_j, t) - l(x, t)) - 1) = 0
on states collected from guided AMS runs. The terminal condition holds by construction, wells with no
cells have q = 0, and a penalty keeps q continuous across rate-condition changes.

Report Section 4.5: 300 cells, persister fraction 2e-3, drug from hour 1 for 20, 40, 60 or 80 hours.
Three networks per exposure, each evaluated with 50 AMS runs and 20 fixed-level splitting runs against
the exact committor (``BranchingReference``).

Usage::

    python -m studies.rare_events.antibiotic_residual tasks train      # number of tasks
    python -m studies.rare_events.antibiotic_residual run train INDEX   # one network
    python -m studies.rare_events.antibiotic_residual run eval INDEX    # one block of runs
    python -m studies.rare_events.antibiotic_residual analyze           # writes summary.json

Outputs go to $RARE_EVENTS_OUT/persister_residual/.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from dataclasses import dataclass, field

import numpy as np

from stochsim.science.stochastic import Checkpoint, Ensemble, Read, SetCondition, Thin

from .estimators import Problem
from .learned_scores import ProtocolFeatures, harvest_states
from studies.rare_events.common import SEED_KEYS


def _final_read(problem: Problem) -> Read:
    reads = [e.operation for e in problem.timeline.events if isinstance(e.operation, Read)]
    return reads[-1]


def _extinction_rule(problem: Problem) -> bool:
    """'At least one individual' reads on a pure branching model: empty wells stay empty (q = 0)."""
    read = _final_read(problem)
    return read.threshold == 1 and read.above


def _terminal_log_q(problem: Problem, x: np.ndarray, floor: float) -> np.ndarray:
    """l_T(x): 0 where the final read fails the sample, ``floor`` elsewhere (log of a tiny q)."""
    read = _final_read(problem)
    idx = [problem.network.species_index(name) for name in read.names]
    return np.where(read._meets(x[..., idx].sum(axis=-1)), 0.0, floor)


def _check_scope(problem: Problem) -> None:
    horizon = problem.timeline.horizon
    for e in problem.timeline.events:
        op = e.operation
        if isinstance(op, (Checkpoint, SetCondition)) or e.time == 0.0:
            continue  # events at t = 0 (dispensing) precede every collocation state
        if e.time != horizon:
            raise ValueError(f"residual training supports only condition changes before the horizon, not {op!r}")
        if isinstance(op, Thin) and op.keep != 1.0:
            raise ValueError("residual training needs wash/plate keep = 1")
        if isinstance(op, Read) and op.threshold is None:
            raise ValueError("residual training needs a threshold read at the horizon")


@dataclass
class PinnScore:
    """AMS guide: l(x, t) = (T - t)/T * NN(features) plus the terminal term, -1e300 for empty wells."""

    features: ProtocolFeatures
    weights: list
    mean: np.ndarray
    scale: np.ndarray
    cost: dict = field(default_factory=dict)
    problem: Problem = None
    extinction: bool = True
    floor: float = -40.0
    tau: float = None  # terminal term weight g(t) = exp(-(T - t)/tau). None: g = 1 at all times

    def __call__(self, ens: Ensemble, indices: np.ndarray) -> np.ndarray:
        indices = np.asarray(indices, dtype=np.int64)
        if len(indices) == 0:
            return np.empty(0)
        a = (self.features(ens, indices) - self.mean)/self.scale
        for w, b in self.weights[:-1]:
            a = np.tanh(a @ w.T + b)
        w, b = self.weights[-1]
        out = (a @ w.T + b).ravel()
        horizon = self.features.horizon
        x = ens.x[indices, 0, :]
        value = (horizon - ens.t[indices])/horizon*out
        if self.problem is not None:  # without a problem the guide has no terminal term
            g = 1.0 if self.tau is None else np.exp(-(horizon - ens.t[indices])/self.tau)
            value = value + g*_terminal_log_q(self.problem, x, self.floor)
        if not self.extinction:
            return value
        return np.where(x.sum(axis=1) > 0, value, -1e300)


def train_pinn(problem: Problem, guide, rng: np.random.Generator, *, runs: int = 20, steps: int = 4000,
               hidden: int = 64, lr: float = 3e-3, collocation: int = 20_000, continuity_weight: float = 10.0,
               seed: int = 0, floor: float = -40.0, tau: float = None, states=None,
               relative: bool = False) -> PinnScore:
    import torch
    _check_scope(problem)
    torch.manual_seed(seed)
    feats = ProtocolFeatures(problem)
    net = problem.network
    horizon = feats.horizon
    if states is None:
        states, initial_reactions = harvest_states(problem, guide, rng, runs=runs)
    else:  # collocation states supplied by the caller
        initial_reactions = 0
    x = states.x[:, 0, :].astype(np.int64)
    extinction = _extinction_rule(problem)
    alive = x.sum(axis=1) > 0 if extinction else np.ones(len(x), dtype=bool)
    keep = np.flatnonzero(alive & (states.t > 0.0) & (states.t < horizon - 1e-9))
    if len(keep) > collocation:
        keep = rng.choice(keep, size=collocation, replace=False)
    x, t = x[keep], states.t[keep]
    cond = states.condition[keep, 0]
    volume = states.volume[keep]
    change = net.change  # (reactions, species)
    a = net.propensities(states.x[keep], states.condition[keep], volume).reshape(len(keep), -1)  # (m, reactions)
    neighbours = x[:, None, :] + change[None, :, :]  # (m, reactions, species)
    nb_alive = neighbours.sum(axis=2) > 0 if extinction else np.ones(neighbours.shape[:2], dtype=bool)

    # Condition-change times before the horizon: continuity constraints.
    switches = [(e.time, net.condition_index(e.operation.condition)) for e in problem.timeline.events
                if isinstance(e.operation, SetCondition) and e.time < horizon]

    sample = feats(states, np.arange(len(states)))
    mean, scale = sample.mean(axis=0), sample.std(axis=0) + 1e-6
    T_mean, T_scale = torch.tensor(mean, dtype=torch.float32), torch.tensor(scale, dtype=torch.float32)
    event_times = torch.tensor(feats.event_times, dtype=torch.float32)
    n_cond = feats.n_conditions

    def features(counts: torch.Tensor, condition: torch.Tensor, time_: torch.Tensor) -> torch.Tensor:
        onehot = torch.nn.functional.one_hot(condition, n_cond).float()
        left = torch.clamp(event_times[None, :] - time_[:, None], min=0.0)/horizon
        f = torch.cat([torch.log1p(counts.float()), onehot, (time_/horizon)[:, None], left], dim=1)
        return (f - T_mean)/T_scale

    model = torch.nn.Sequential(torch.nn.Linear(len(mean), hidden), torch.nn.Tanh(),
                                torch.nn.Linear(hidden, hidden), torch.nn.Tanh(), torch.nn.Linear(hidden, 1))

    read = _final_read(problem)
    read_idx = torch.tensor([net.species_index(name) for name in read.names])

    def terminal(counts):
        total = counts[:, read_idx].sum(dim=1)
        meets = total >= read.threshold if read.above else total <= read.threshold
        return torch.where(meets, torch.zeros_like(total, dtype=torch.float32),
                           torch.full_like(total, floor, dtype=torch.float32))

    def log_q(counts, condition, time_):
        # Weight the terminal term only near the read. An always-on floor gives exp(40)-sized
        # residuals between neighbours at every time.
        g = 1.0 if tau is None else torch.exp(-(horizon - time_)/tau)
        return (horizon - time_)/horizon*model(features(counts, condition, time_)).squeeze(-1) + g*terminal(counts)

    X = torch.tensor(x)
    C = torch.tensor(cond, dtype=torch.int64)
    tt = torch.tensor(t, dtype=torch.float32, requires_grad=True)
    A = torch.tensor(a, dtype=torch.float32)
    NB = torch.tensor(neighbours.reshape(-1, x.shape[1]))
    NB_alive = torch.tensor(nb_alive.reshape(-1))
    r = change.shape[0]
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    start = time.perf_counter()
    history = []
    for step in range(steps):
        opt.zero_grad()
        l0 = log_q(X, C, tt)
        (dl,) = torch.autograd.grad(l0.sum(), tt, create_graph=True)
        lnb = log_q(torch.clamp(NB, min=0), C.repeat_interleave(r), tt.repeat_interleave(r)).reshape(-1, r)
        ratio = torch.where(NB_alive.reshape(-1, r), torch.exp(torch.clamp(lnb - l0[:, None], max=50.0)),
                            torch.zeros_like(lnb))
        residual = dl + torch.sum(A*(ratio - 1.0), dim=1)
        if relative:  # bound the stiff terms near a terminal discontinuity (log q -> -inf as t -> T)
            residual = residual/(1.0 + torch.sum(A*ratio, dim=1)).detach()
        loss = torch.mean(residual**2)
        for when, new in switches:
            # q is continuous across a condition change: compare both sides at the same states.
            tw = torch.full((len(X),), when, dtype=torch.float32)
            before = log_q(X, torch.zeros_like(C) + _previous_condition(problem, when), tw)
            after = log_q(X, torch.zeros_like(C) + new, tw)
            loss = loss + continuity_weight*torch.mean((before - after)**2)
        loss.backward()
        opt.step()
        if step % 500 == 0 or step == steps - 1:
            history.append((step, float(loss.detach())))
    seconds = time.perf_counter() - start
    layers = [m for m in model if isinstance(m, torch.nn.Linear)]
    weights = [(m.weight.detach().numpy().astype(np.float64), m.bias.detach().numpy().astype(np.float64))
               for m in layers]
    return PinnScore(feats, weights, mean.astype(np.float64), scale.astype(np.float64), cost={
        "states": int(len(keep)), "initial_reactions": int(initial_reactions), "label_reactions": 0,
        "train_seconds": seconds, "loss_history": history}, problem=problem, extinction=extinction, floor=floor,
        tau=tau)


def _previous_condition(problem: Problem, when: float) -> int:
    """The rate condition in force just before time ``when``."""
    net = problem.network
    condition = net.condition_index(problem.condition) if isinstance(problem.condition, str) else int(problem.condition)
    for e in problem.timeline.events:
        if e.time >= when:
            break
        if isinstance(e.operation, SetCondition):
            condition = net.condition_index(e.operation.condition)
    return condition


# Experiment

EXPOSURES = {"T20": 20.0, "T40": 40.0, "T60": 60.0, "T80": 80.0}  # p about 5e-3, 4e-5, 4e-7, 4e-9 (300 cells)
SIZE = {"seeds": 3, "reps": 50, "diag_reps": 20, "block": 10, "n": 200, "kill": 0.05, "runs": 20, "steps": 4000}


def _out():
    from .common import OUT
    return OUT/"persister_residual"


def persister_case(exposure: float, every):
    """(problem, exact reference, p) for 300 cells, persister fraction 2e-3, drug from hour 1 for ``exposure`` h."""
    from stochsim.science.stochastic.branching import BranchingReference
    from stochsim.science.stochastic.persisters import PersisterProtocol
    protocol = PersisterProtocol(drug_at=1.0, wash_at=1.0 + exposure, plate_at=1.0 + exposure, inoculum=300,
                                 persister_fraction=2e-3)
    timeline = protocol.timeline() if every is None else protocol.timeline().with_checkpoints(every)
    oracle = BranchingReference(protocol.network, timeline, condition="growth")
    x0 = protocol.initial_state()
    return Problem(protocol.network, timeline, x0, condition="growth"), oracle, oracle.probability(x0[0])


def _guide(problem: Problem):
    """The guide used to collect training states: a time-dependent hand-built guide."""
    from .scores import TimeLinearScore
    return TimeLinearScore(problem.network, {"N": 0.01, "P": 1.0}, 0.2)


def tasks(stage: str) -> list[dict]:
    if stage == "train":
        return [{"rarity": r, "seed": s} for r in EXPOSURES for s in range(SIZE["seeds"])]
    if stage == "eval":
        out = []
        for r in EXPOSURES:
            for seed in range(SIZE["seeds"]):
                for kind, reps in (("ams", SIZE["reps"]), ("diag", SIZE["diag_reps"])):
                    out += [{"rarity": r, "score": f"pinn-{seed}", "kind": kind,
                             "reps": list(range(a, a + SIZE["block"]))} for a in range(0, reps, SIZE["block"])]
        return out
    raise ValueError(stage)


def run_task(stage: str, index: int) -> None:
    from .common import _rng
    from .estimators import ams, fixed_splitting, initial_levels
    task = tasks(stage)[index]
    problem, oracle, truth = persister_case(EXPOSURES[task["rarity"]], 0.25)
    rows = []
    if stage == "train":
        score = train_pinn(problem, _guide(problem), _rng(SEED_KEYS["antibiotic_residual_train"], task["rarity"], task["seed"]),
                           runs=SIZE["runs"], steps=SIZE["steps"], seed=task["seed"])
        path = _out()/"models"/f"{task['rarity']}-pinn-{task['seed']}.pkl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(score, f)
        rows.append({**task, "name": f"pinn-{task['seed']}", "truth": truth, **score.cost})
    else:
        with open(_out()/"models"/f"{task['rarity']}-{task['score']}.pkl", "rb") as f:
            score = pickle.load(f)
        key = (task["rarity"], task["score"])
        if task["kind"] == "ams":
            for rep in task["reps"]:
                e = ams(problem, SIZE["n"], score, _rng(SEED_KEYS["antibiotic_residual_eval"], *key, "ams", rep), kill=SIZE["kill"])
                rows.append({**task, "reps": None, "rep": rep, "truth": truth, "value": e.value,
                             "reactions": e.reactions, "seconds": e.seconds})
        else:
            levels, _ = initial_levels(problem, 400, score, _rng(SEED_KEYS["antibiotic_residual_eval"], *key, "levels"), conditional=0.3)
            for rep in task["reps"]:
                e = fixed_splitting(problem, 300, score, levels, _rng(SEED_KEYS["antibiotic_residual_eval"], *key, "diag", rep), diagnostic=oracle)
                rows.append({**task, "reps": None, "rep": rep, "truth": truth, "value": e.value,
                             "reactions": e.reactions, "mean_cv2": e.diagnostics.get("mean_cv2"),
                             "n_levels": len(levels)})
    folder = _out()/stage
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder/f"{index:05d}.jsonl", "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def analyze() -> dict:
    """Per (exposure, network): estimate / p, relative MSE (zero-hit floor from ``headroom``), cost and <CV^2>."""
    from .headroom import _zero_floor
    load = lambda st: [json.loads(line) for path in sorted((_out()/st).glob("*.jsonl"))
                       for line in path.read_text().splitlines() if line]
    train = {f"{r['rarity']}/{r['name']}": r for r in load("train")}
    rows = load("eval")
    result = {}
    for key in sorted({(r["rarity"], r["score"]) for r in rows}):
        a = [r for r in rows if (r["rarity"], r["score"]) == key and r["kind"] == "ams"]
        d = [r for r in rows if (r["rarity"], r["score"]) == key and r["kind"] == "diag"]
        if not a:
            continue
        truth = a[0]["truth"]
        v = np.array([r["value"] for r in a])
        c = np.array([r["reactions"] for r in a], dtype=float)
        rel = max(float(np.mean((v - truth)**2)/truth**2), _zero_floor(v))
        cv2 = np.array([r["mean_cv2"] for r in d if r.get("mean_cv2") is not None and np.isfinite(r["mean_cv2"])])
        t = train.get(f"{key[0]}/{key[1]}")
        result[f"{key[0]}/{key[1]}"] = {
            "truth": truth, "reps": len(v), "mean_over_p": float(v.mean()/truth),
            "se_over_p": float(v.std(ddof=1)/np.sqrt(len(v))/truth), "rel_mse": rel,
            "zero_fraction": float(np.mean(v == 0)), "mean_reactions": float(c.mean()),
            "efficiency": rel*float(c.mean()), "mean_cv2": float(cv2.mean()) if len(cv2) else None,
            "training_reactions": (t["initial_reactions"] + t["label_reactions"]) if t else 0,
            "training": t}
    _out().mkdir(parents=True, exist_ok=True)
    (_out()/"summary.json").write_text(json.dumps(result, indent=1))
    return result


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Backward-equation residual training on the antibiotic system.")
    ap.add_argument("command", choices=("tasks", "run", "analyze"))
    ap.add_argument("stage", nargs="?", choices=("train", "eval"))
    ap.add_argument("index", nargs="?", type=int)
    a = ap.parse_args(argv)
    if a.command == "tasks":
        print(len(tasks(a.stage)))
    elif a.command == "run":
        run_task(a.stage, a.index)
    else:
        print(json.dumps(analyze(), indent=1))


if __name__ == "__main__":
    # Run as a module so that pickled PinnScore objects name ``studies.rare_events.antibiotic_residual``.
    from studies.rare_events.antibiotic_residual import main as _main
    _main(sys.argv[1:])
