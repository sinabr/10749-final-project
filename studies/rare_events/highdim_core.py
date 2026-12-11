"""Rotated 16-D copy of the gated diffusion: simulator and generalized AMS shared by the 16-D systems.

Provides the ambient-coordinate simulator (``simulate``), plain Monte Carlo (``monte_carlo``) and generalized AMS
(``ams``) used by ``gated16d`` (the 16-dimensional gated diffusion of report Section 4.5). ``HDGate`` is the gated
diffusion's x chain plus 15 passive OU coordinates (stiffness log-spaced 0.25..16), observed through a fixed random
rotation X = Q z. The chain is Euler-Maruyama in ambient coordinates with isotropic noise, so Q^T X follows the hidden
chain step for step in law. Failure: w . X_N > threshold, with w = Q e_1. Variants: "base" and "preload" (the path
starts in basin M and a stiff trap carries it to the start well before the gate). ``HDGate`` is used only to check
``ams``: at D = 2, Q = I it reproduces ``four_well.ams`` run for run (``tests/test_highdim_core.py``).
Library module (no command line).
"""
from __future__ import annotations

import functools
import math
import time
from dataclasses import dataclass

import numpy as np

from . import gated_diffusion
from stochsim.streams import derive_seed
from studies.rare_events.common import SEED_KEYS

ROOT = 20261206
D = 16
KS = tuple(float(k) for k in np.geomspace(0.25, 16.0, D - 1))   # stiffness of the 15 passive OU coordinates
VARIANTS = ("base", "preload")


def rng(*key) -> np.random.Generator:
    return np.random.default_rng(derive_seed(ROOT, SEED_KEYS["highdim_core"], *key))


def random_orthogonal(d: int, key: str) -> np.ndarray:
    """Haar-random orthogonal matrix (QR of a Gaussian with the sign of diag(R) fixed)."""
    a = rng("Q", key, d).standard_normal((d, d))
    q, r = np.linalg.qr(a)
    return q*np.sign(np.diag(r))[None, :]


@dataclass(frozen=True)
class HDGate:
    """The gated diffusion's x chain plus d - 1 passive OU coordinates, observed through X = Q z."""
    base: gated_diffusion.KickWell
    d: int = D
    ks: tuple = KS
    q_key: str = "v1"
    identity: bool = False          # Q = I (tests: d = 2, ks = (ky,) is the 2-D gated diffusion itself)

    def __post_init__(self) -> None:
        if len(self.ks) != self.d - 1:
            raise ValueError("need d - 1 OU stiffnesses")

    # Structure (used by the simulator)
    @functools.cached_property
    def Q(self) -> np.ndarray:
        return np.eye(self.d) if self.identity else random_orthogonal(self.d, self.q_key)

    @functools.cached_property
    def _k(self) -> np.ndarray:
        return np.asarray(self.ks, float)

    # Public description
    @property
    def w(self) -> np.ndarray:
        """Normal of the failure half-space {w . X > threshold}."""
        return self.Q[:, 0]

    @property
    def threshold(self) -> float:
        return self.base.threshold

    @property
    def x0(self) -> np.ndarray:
        """Ambient start state (hidden y = 0)."""
        return self.base.x0[0]*self.w

    @property
    def target_centre(self) -> np.ndarray:
        return self.base.c*self.w

    @property
    def steps(self) -> int:
        return self.base.steps

    @property
    def dt(self) -> float:
        return self.base.dt

    @property
    def horizon(self) -> float:
        return self.base.horizon

    @property
    def noise_scale(self) -> float:
        return self.base.noise_scale

    @functools.cached_property
    def codes(self) -> np.ndarray:
        """Protocol code of each step (the gate and loading schedule, public like the protocol)."""
        return self.base.step_tilts()

    def observable(self, X) -> np.ndarray:
        return np.asarray(X, float) @ self.w

    def failed(self, X) -> np.ndarray:
        return self.observable(X) > self.threshold

    # Dynamics
    def drift(self, X: np.ndarray, code: int) -> np.ndarray:
        """F(X) = Q b(Q^T X): rows of X are states."""
        Z = X @ self.Q
        B = np.empty_like(Z)
        B[..., 0] = self.base.force(Z[..., 0], int(code))
        B[..., 1:] = -self._k*Z[..., 1:]
        return B @ self.Q.T


def model(variant: str = "preload", **kw) -> HDGate:
    if variant not in VARIANTS:
        raise ValueError(variant)
    return HDGate(gated_diffusion.chosen_model(variant == "preload"), **kw)


# Simulation

def simulate(m: HDGate, states: np.ndarray, start: np.ndarray, noise: np.ndarray) -> np.ndarray:
    """Euler-Maruyama paths in the ambient coordinates from ``states`` (k, D) at steps ``start`` (k,) to the
    horizon. ``noise`` (k, N, D): standard normals, row s drives step s -> s + 1. Returns (k, N + 1, D). Entries
    before a path's start repeat its starting state (as ``four_well.simulate``)."""
    D_ = m.d
    states = np.asarray(states, dtype=float).reshape(-1, D_)
    start = np.asarray(start, dtype=np.int64).reshape(-1)
    k, n_steps = len(states), m.steps
    order = np.argsort(start, kind="stable")
    first = start[order]
    X = states[order].copy()
    sn = m.noise_scale*noise[order]
    out = np.empty((k, n_steps + 1, D_))
    out[:] = states[order][:, None, :]
    h, dt = m.codes, m.dt
    for s_ in range(int(first[0]) if k else n_steps, n_steps):
        a = int(np.searchsorted(first, s_, side="right"))
        F = m.drift(X[:a], h[s_])
        X[:a] = X[:a] + F*dt + sn[:a, s_]
        out[:a, s_ + 1] = X[:a]
    result = np.empty_like(out)
    result[order] = out
    return result


def path_scores(m: HDGate, score, traj: np.ndarray, first_step: int = 0) -> np.ndarray:
    """Guide value at every step of trajectories (k, L, D) covering steps first_step..first_step+L-1.

        Failure at step N gets +inf. ``score(X, t)``: X (..., D), t (...) -> (...).
    """
    steps = first_step + np.arange(traj.shape[1])
    t = np.broadcast_to(steps*m.dt, traj.shape[:2])
    values = np.array(score(traj, t), dtype=float)
    if steps[-1] == m.steps:
        values[m.failed(traj[:, -1]), -1] = np.inf
    return values


def _noise(r: np.random.Generator, m: HDGate, start) -> np.ndarray:
    noise = np.zeros((len(start), m.steps, m.d))
    for row, j in enumerate(start):
        noise[row, j:] = r.standard_normal((m.steps - j, m.d))
    return noise


@dataclass
class Run:
    value: float
    steps: int
    seconds: float
    iterations: int


def ams(m: HDGate, n: int, score, r: np.random.Generator, *, kill: float = 0.05,
        max_iterations: int = 200_000) -> Run:
    """``four_well.ams`` (generalized AMS with ties, at least ceil(kill n) killed per iteration) on the ambient
    chain. Cost in Euler-Maruyama steps of the D-dimensional chain."""
    clock = time.perf_counter()
    k = max(1, int(math.ceil(kill*n)))
    n_steps = m.steps
    traj = simulate(m, np.tile(m.x0, (n, 1)), np.zeros(n, dtype=np.int64), r.standard_normal((n, n_steps, m.d)))
    S = path_scores(m, score, traj)
    best = S.max(axis=1)
    cost, log_weight, it = n*n_steps, 0.0, 0
    while True:
        z = np.partition(best, k - 1)[k - 1]
        if z == np.inf:
            break
        if it >= max_iterations:
            raise RuntimeError("AMS did not finish")
        killed = np.flatnonzero(best <= z)
        if len(killed) == n:
            return Run(0.0, cost, time.perf_counter() - clock, it)
        survivors = np.flatnonzero(best > z)
        log_weight += math.log1p(-len(killed)/n)
        parents = survivors[r.integers(len(survivors), size=len(killed))]
        branch = np.argmax(S[parents] > z, axis=1).astype(np.int64)
        traj[killed], S[killed] = traj[parents], S[parents]
        resume = branch < n_steps
        if resume.any():
            ids, js = killed[resume], branch[resume]
            new = simulate(m, traj[ids, js], js, _noise(r, m, js))
            for row, (i, j) in enumerate(zip(ids, js)):
                traj[i, j + 1:] = new[row, j + 1:]
                S[i, j + 1:] = path_scores(m, score, new[row:row + 1, j + 1:], j + 1)[0]
            cost += int(np.sum(n_steps - js))
        best[killed] = S[killed].max(axis=1)
        it += 1
    hits = best == np.inf
    return Run(math.exp(log_weight)*float(np.mean(hits)), cost, time.perf_counter() - clock, it)


def monte_carlo(m: HDGate, n: int, r: np.random.Generator, *, start: np.ndarray | None = None, step0: int = 0,
                chunk: int = 50_000) -> dict:
    """Plain Monte Carlo estimate of P(failure) of the ambient chain from ``start`` (default x0) at step ``step0``."""
    t0 = time.perf_counter()
    start = m.x0 if start is None else np.asarray(start, float)
    hits = 0
    for lo in range(0, n, chunk):
        k = min(chunk, n - lo)
        X = np.tile(start, (k, 1))
        for s_ in range(step0, m.steps):
            X = X + m.drift(X, m.codes[s_])*m.dt + m.noise_scale*r.standard_normal((k, m.d))
        hits += int(np.sum(m.failed(X)))
    p = hits/n
    return {"n": n, "hits": hits, "p": p, "se": math.sqrt(max(p*(1 - p), 0.0)/n),
            "seconds": time.perf_counter() - t0}


# Hand-built guide

@dataclass(frozen=True)
class Proj:
    """w . X: the failure observable."""
    w: np.ndarray

    def __call__(self, X, t):
        return np.asarray(X, float) @ self.w


HAND = ("proj",)


def hand_score(m: HDGate, name: str):
    if name == "proj":
        return Proj(m.w.copy())
    raise ValueError(name)
