"""Learned guides for the switch: a small MLP q_theta(x, t; protocol) used as an AMS guide.

Features (``ProtocolFeatures``): log(1 + count) per species of vessel 0, the
vessel's current rate condition (one-hot), t / horizon, and the time left to
each protocol event (not checkpoints), clipped at 0 and divided by the horizon.

``harvest_states`` collects training states from AMS runs, ``fit`` trains the
network on target logits, and ``train_score`` does both with exact committor labels.
The guide is the network's logit, which is increasing in q_theta, so AMS sees the
same level sets. Inference runs in NumPy.

Used by ``switch_learned``, ``cluster_reweighting``, ``reweighting_ablation`` and the
label-free modules (Sections 4.3 to 4.6 of the report). This module has no command line.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from stochsim.science.stochastic import Checkpoint, Ensemble

from .estimators import Problem, ams


class ProtocolFeatures:
    def __init__(self, problem: Problem) -> None:
        self.network = problem.network
        self.horizon = problem.timeline.horizon
        self.event_times = np.array([e.time for e in problem.timeline.events
                                     if not isinstance(e.operation, Checkpoint)])
        self.n_conditions = len(self.network.conditions) if hasattr(self.network, "conditions") else \
            int(self.network._compiled["rates"].shape[0])

    @property
    def size(self) -> int:
        return self.network.n_species + self.n_conditions + 1 + len(self.event_times)

    def __call__(self, ens: Ensemble, indices: np.ndarray) -> np.ndarray:
        x = ens.x[indices, 0, :].astype(float)
        t = ens.t[indices]
        cond = np.zeros((len(indices), self.n_conditions))
        cond[np.arange(len(indices)), ens.condition[indices, 0]] = 1.0
        left = np.clip(self.event_times[None, :] - t[:, None], 0.0, None)/self.horizon
        return np.column_stack([np.log1p(x), cond, t[:, None]/self.horizon, left]).astype(np.float32)


@dataclass
class TrainedScore:
    """AMS guide: the logit of a trained MLP (NumPy forward pass)."""

    features: ProtocolFeatures
    weights: list
    mean: np.ndarray
    scale: np.ndarray
    cost: dict = field(default_factory=dict)

    def logit(self, f: np.ndarray) -> np.ndarray:
        a = (f - self.mean)/self.scale
        for w, b in self.weights[:-1]:
            a = np.tanh(a @ w.T + b)
        w, b = self.weights[-1]
        return (a @ w.T + b).ravel()

    def __call__(self, ens: Ensemble, indices: np.ndarray) -> np.ndarray:
        indices = np.asarray(indices, dtype=np.int64)
        if len(indices) == 0:
            return np.empty(0)
        return self.logit(self.features(ens, indices))


class _Harvest:
    """Wraps a guide and keeps a random subset of the states it is evaluated on."""

    def __init__(self, score, rng: np.random.Generator, keep: float, cap: int) -> None:
        self.score, self.rng, self.keep, self.cap = score, rng, keep, cap
        self.rows: list[tuple] = []

    def __call__(self, ens: Ensemble, indices: np.ndarray) -> np.ndarray:
        if len(self.rows) < self.cap:
            for i in indices[self.rng.random(len(indices)) < self.keep]:
                self.rows.append((ens.x[i].copy(), float(ens.t[i]), int(ens.cursor[i]),
                                  ens.condition[i].copy(), ens.volume[i].copy()))
        return self.score(ens, indices)


def harvest_states(problem: Problem, guide, rng: np.random.Generator, *, runs: int = 20, n: int = 100,
                   keep: float = 0.02, cap: int = 60_000) -> tuple[Ensemble, int]:
    """States visited by AMS runs guided by ``guide`` (reaching rare regions), as one ensemble."""
    wrapper = _Harvest(guide, rng, keep, cap)
    reactions = 0
    for _ in range(runs):
        reactions += ams(problem, n, wrapper, rng, kill=0.1).reactions
        if len(wrapper.rows) >= cap:
            break
    rows = wrapper.rows
    ens = Ensemble(np.stack([r[0] for r in rows]), np.array([r[1] for r in rows]),
                   np.stack([r[3] for r in rows]), np.stack([r[4] for r in rows]), np.array([r[2] for r in rows]))
    return ens, reactions


def fit(features: np.ndarray, target: np.ndarray, *, loss: str, hidden: int = 64, steps: int = 3000,
        lr: float = 3e-3, seed: int = 0, weight: np.ndarray = None) -> tuple[list, np.ndarray, np.ndarray, float]:
    """Train a 2-hidden-layer tanh MLP on target logits (``loss='logit_mse'``), optionally weighted."""
    import torch
    if loss != "logit_mse":
        raise ValueError(f"unknown loss {loss!r}")
    torch.manual_seed(seed)
    mean, scale = features.mean(axis=0), features.std(axis=0) + 1e-6
    X = torch.tensor((features - mean)/scale)
    y = torch.tensor(target, dtype=torch.float32)
    w = torch.tensor(np.ones(len(target)) if weight is None else weight, dtype=torch.float32)
    model = torch.nn.Sequential(torch.nn.Linear(X.shape[1], hidden), torch.nn.Tanh(),
                                torch.nn.Linear(hidden, hidden), torch.nn.Tanh(), torch.nn.Linear(hidden, 1))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    start = time.perf_counter()
    for _ in range(steps):
        opt.zero_grad()
        out = model(X).squeeze(-1)
        if weight is not None:  # weighted logit MSE (reweighted training)
            value = torch.sum(w*(out - y)**2)/torch.sum(w)
        else:
            value = torch.mean((out - y)**2)
        value.backward()
        opt.step()
    seconds = time.perf_counter() - start
    layers = [m for m in model if isinstance(m, torch.nn.Linear)]
    weights = [(m.weight.detach().numpy().astype(np.float64), m.bias.detach().numpy().astype(np.float64))
               for m in layers]
    return weights, mean.astype(np.float64), scale.astype(np.float64), seconds


def train_score(problem: Problem, guide, rng: np.random.Generator, *, oracle, runs: int = 20,
                steps: int = 3000) -> TrainedScore:
    """Harvest states with ``guide``, label them with the exact logit of ``oracle``, fit the MLP."""
    feats = ProtocolFeatures(problem)
    states, initial_reactions = harvest_states(problem, guide, rng, runs=runs)
    q = np.clip(np.asarray(oracle(states, np.arange(len(states))), dtype=float), 1e-300, 1 - 1e-16)
    target = (np.log(q) - np.log1p(-q)).astype(np.float32)
    # Floor q so that states with q = 0 keep the lowest rank without dominating the squared error.
    target = np.clip(target, -40, 40)
    f = feats(states, np.arange(len(states)))
    weights, mean, scale, seconds = fit(f, target, loss="logit_mse", steps=steps)
    return TrainedScore(feats, weights, mean, scale, cost={
        "states": int(len(states)), "initial_reactions": int(initial_reactions),
        "label_reactions": 0, "train_seconds": seconds, "positives": None, "censored": None})
