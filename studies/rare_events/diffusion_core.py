"""Pulsed two-dimensional double well: shared continuous-path code for AMS and the level-set diagnostic.

Holds the pieces that every continuous system uses: the reference committor table ``Committor``, path guides
(``path_scores``, ``_noise``), AMS (``ams``) and fixed-level splitting (``fixed_splitting``, ``initial_levels``).
The gated diffusion of Sections 4.3 to 4.5 (``gated_diffusion``) is built on them. The system is
dX = -grad V(X, t) dt + sqrt(2 eps) dW with V = (x^2 - 1)^2 + kappa y^2 + c x y - h(t) x, a tilt pulse h(t),
start (-1, 0), and failure x > 0.5 at the horizon. Estimates are unbiased for the Euler-Maruyama chain, and the
cost is counted in steps. For AMS with k = 1, n Var(p_hat)/p^2 -> (-log p)(1 + 2 <CV^2>) (Cerou et al. 2019).

Run ``python -m studies.rare_events.diffusion_core quick`` for a small variance-against-prediction table, ``... full`` for the
larger version, ``... validate`` for the PDE against Monte Carlo.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass, field, replace
from typing import Callable, Optional, Sequence

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from stochsim.streams import derive_seed
from studies.rare_events.common import SEED_KEYS

ROOT_SEED = 20261121

#: ``score(x, y, t) -> float array`` (same shape). Larger is closer to the target.
Score = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]


# Model.

@dataclass(frozen=True)
class Langevin:
    """The pulsed double-well SDE and its Euler-Maruyama discretization.

    Defaults give p ~ 1e-5 (``rare``) and ``moderate`` gives p ~ 1e-2. Pulse
    edges and the horizon must be multiples of ``dt``.
    """
    eps: float = 0.05
    kappa: float = 1.0
    coupling: float = 0.5
    h0: float = 0.6
    pulse: tuple[float, float] = (0.5, 2.0)
    horizon: float = 3.0
    dt: float = 1e-3
    x0: tuple[float, float] = (-1.0, 0.0)
    threshold: float = 0.5  # failure: x > threshold at the horizon

    def __post_init__(self) -> None:
        for name, value in (("horizon", self.horizon), ("pulse start", self.pulse[0]),
                            ("pulse end", self.pulse[1])):
            if abs(value/self.dt - round(value/self.dt)) > 1e-9:
                raise ValueError(f"{name} must be a multiple of dt")

    @property
    def steps(self) -> int:
        return int(round(self.horizon/self.dt))

    @property
    def noise_scale(self) -> float:
        return math.sqrt(2*self.eps*self.dt)

    def tilt(self, t) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        return np.where((t >= self.pulse[0]) & (t < self.pulse[1]), self.h0, 0.0)

    def step_tilts(self) -> np.ndarray:
        """h(t_s) for each Euler-Maruyama step s -> s+1, s = 0..N-1 (integer arithmetic)."""
        s = np.arange(self.steps)
        on = (s >= round(self.pulse[0]/self.dt)) & (s < round(self.pulse[1]/self.dt))
        return np.where(on, self.h0, 0.0)

    def drift(self, x, y, h):
        return -4.0*x*(x*x - 1.0) - self.coupling*y + h, -2.0*self.kappa*y - self.coupling*x


def rare(**changes) -> Langevin:
    """The main setting, p ~ 1e-5."""
    return replace(Langevin(), **changes)


def moderate(**changes) -> Langevin:
    """A less rare setting (stronger pulse), p ~ 1e-2, for validation and unbiasedness tests."""
    return replace(Langevin(h0=1.2), **changes)


# Simulation.

#: Batches up to this size use the per-path Python loop instead of numpy.
SCALAR_PATHS = 8


def simulate(model: Langevin, states: np.ndarray, start: np.ndarray, noise: np.ndarray) -> np.ndarray:
    """Euler-Maruyama paths from ``states`` (m, 2) at steps ``start`` (m,) to the horizon.

    ``noise`` (m, N, 2) holds standard normals. Row s drives step s -> s+1, and
    rows before a path's start are ignored. Returns (m, N+1, 2) trajectories, in
    which entries before a path's start repeat its starting state. Up to
    ``SCALAR_PATHS`` paths run as plain Python loops with the same arithmetic.
    """
    states = np.asarray(states, dtype=float).reshape(-1, 2)
    start = np.asarray(start, dtype=np.int64).reshape(-1)
    m, n_steps = len(states), model.steps
    if m <= SCALAR_PATHS:
        return np.stack([_simulate_one(model, states[i], int(start[i]), noise[i]) for i in range(m)])
    order = np.argsort(start, kind="stable")
    first = start[order]
    xs, ys = states[order, 0].copy(), states[order, 1].copy()
    sn = model.noise_scale*noise[order]
    out = np.empty((m, n_steps + 1, 2))
    out[:] = states[order][:, None, :]
    h, dt, c, k2 = model.step_tilts(), model.dt, model.coupling, 2.0*model.kappa
    for s in range(int(first[0]) if m else n_steps, n_steps):
        a = int(np.searchsorted(first, s, side="right"))  # paths started by step s (sorted prefix)
        x, y = xs[:a], ys[:a]
        bx = -4.0*x*(x*x - 1.0) - c*y + h[s]
        by = -k2*y - c*x
        xs[:a], ys[:a] = x + bx*dt + sn[:a, s, 0], y + by*dt + sn[:a, s, 1]
        out[:a, s + 1, 0], out[:a, s + 1, 1] = xs[:a], ys[:a]
    result = np.empty_like(out)
    result[order] = out
    return result


def _simulate_one(model: Langevin, state: np.ndarray, start: int, noise: np.ndarray) -> np.ndarray:
    n_steps = model.steps
    out = np.empty((n_steps + 1, 2))
    out[:start + 1] = state
    sn = model.noise_scale*noise[start:]
    x, y = float(state[0]), float(state[1])
    dt, c, k2 = model.dt, model.coupling, 2.0*model.kappa
    xs, ys = [], []
    for h, ex, ey in zip(model.step_tilts()[start:].tolist(), sn[:, 0].tolist(), sn[:, 1].tolist()):
        bx = -4.0*x*(x*x - 1.0) - c*y + h
        by = -k2*y - c*x
        x, y = x + bx*dt + ex, y + by*dt + ey
        xs.append(x)
        ys.append(y)
    out[start + 1:, 0], out[start + 1:, 1] = xs, ys
    return out


def path_scores(model: Langevin, score: Score, traj: np.ndarray, first_step: int = 0) -> np.ndarray:
    """Guide value at every step of trajectories (m, L, 2) covering steps first_step..first_step+L-1.

    The target (x > threshold at step N) gets +inf, and nothing else may.
    """
    steps = first_step + np.arange(traj.shape[1])
    t = np.broadcast_to(steps*model.dt, traj.shape[:2])
    values = np.array(score(traj[..., 0], traj[..., 1], t), dtype=float)
    if steps[-1] == model.steps:
        values[traj[:, -1, 0] > model.threshold, -1] = np.inf
    return values


def _noise(rng: np.random.Generator, model: Langevin, start: Sequence[int]) -> np.ndarray:
    """Fresh standard normals for paths resuming at ``start`` (only rows >= start are drawn)."""
    noise = np.zeros((len(start), model.steps, 2))
    for row, j in enumerate(start):
        noise[row, j:] = rng.standard_normal((model.steps - j, 2))
    return noise


# Reference committor.

@dataclass(frozen=True)
class Committor:
    """q(x, y, t) on a grid, stored as log q, interpolated (bi)linearly in (x, y) and linearly in t.

    Interpolating log q rather than q keeps relative accuracy where q is
    exponentially small. As a guide, it returns log q.
    """
    x: np.ndarray
    y: np.ndarray
    t: np.ndarray
    log_q: np.ndarray  # (len(t), len(x), len(y)), float32
    floor: float = -690.0

    def log(self, x, y, t) -> np.ndarray:
        x, y, t = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float), np.asarray(t, float))
        shape = x.shape
        parts = []
        for grid, value in ((self.t, t), (self.x, x), (self.y, y)):
            f = np.clip((value.ravel() - grid[0])/(grid[1] - grid[0]), 0.0, len(grid) - 1.0)
            i = np.minimum(f.astype(np.int64), len(grid) - 2)
            parts.append((i, f - i))
        (it, wt), (ix, wx), (iy, wy) = parts
        table = self.log_q
        out = np.zeros(it.shape)
        for dt_, at in ((0, 1 - wt), (1, wt)):
            for dx_, ax in ((0, 1 - wx), (1, wx)):
                for dy_, ay in ((0, 1 - wy), (1, wy)):
                    out += at*ax*ay*table[it + dt_, ix + dx_, iy + dy_]
        return out.reshape(shape)

    __call__ = log

    def q(self, x, y, t) -> np.ndarray:
        return np.exp(self.log(x, y, t))

    def probability(self, model: Langevin) -> float:
        return float(self.q(model.x0[0], model.x0[1], 0.0))


def generator(model: Langevin, h: float, x: np.ndarray, y: np.ndarray) -> sparse.csc_matrix:
    """Finite-difference generator L = b . grad + eps Laplacian on the grid, reflecting boundaries.

    Exponentially fitted central differences (Scharfetter-Gummel). In each direction
    the diffusion is raised to eps * Pe coth(Pe), Pe = b dx / (2 eps). This makes L
    an M-matrix at any grid Peclet number and reduces to central differences where
    Pe is small.
    """
    X, Y = np.meshgrid(x, y, indexing="ij")
    bx, by = model.drift(X, Y, h)
    nx, ny = X.shape
    index = np.arange(nx*ny).reshape(nx, ny)
    rows, cols, vals = [], [], []
    for b, d, axis in ((bx, x[1] - x[0], 0), (by, y[1] - y[0], 1)):
        pe = b*d/(2*model.eps)
        small = np.abs(pe) < 1e-8
        fitted = np.where(small, 1.0, pe/np.tanh(np.where(small, 1.0, pe)))
        up = model.eps*(fitted + pe)/d**2    # to the + neighbour
        down = model.eps*(fitted - pe)/d**2  # to the - neighbour
        n = X.shape[axis]
        idx = np.moveaxis(index, axis, 0)
        up, down = np.moveaxis(up, axis, 0).copy(), np.moveaxis(down, axis, 0).copy()
        # Reflecting (Neumann) boundaries: the ghost node mirrors the interior neighbour.
        up[0] += down[0]
        down[-1] += up[-1]
        for sl_from, sl_to, coef in ((slice(0, n - 1), slice(1, n), up[:-1]),
                                     (slice(1, n), slice(0, n - 1), down[1:])):
            rows.append(idx[sl_from].ravel())
            cols.append(idx[sl_to].ravel())
            vals.append(coef.ravel())
    rows, cols, vals = np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)
    off = sparse.coo_matrix((vals, (rows, cols)), shape=(nx*ny, nx*ny)).tocsr()
    return (off - sparse.diags(np.asarray(off.sum(axis=1)).ravel())).tocsc()


def solve_committor(model: Langevin, *, spacing: float = 0.025, dtau: float = 2.5e-3,
                    box: tuple = ((-2.0, 2.0), (-1.0, 1.0)), store_every: int = 2,
                    scheme: str = "implicit") -> Committor:
    """Backward Kolmogorov equation d_t q + L_t q = 0, q(., T) = 1{x > threshold}.

    Solved backward in tau = T - t. ``scheme="implicit"`` (backward Euler) is
    first order in time but keeps q positive, so log q stays meaningful in the
    tails. ``"cn"`` is Crank-Nicolson with four backward-Euler half steps at the
    start. Pulse edges must lie on the tau grid. The terminal indicator is 1/2 on
    a node exactly at the threshold.
    """
    (x_lo, x_hi), (y_lo, y_hi) = box
    x = np.linspace(x_lo, x_hi, int(round((x_hi - x_lo)/spacing)) + 1)
    y = np.linspace(y_lo, y_hi, int(round((y_hi - y_lo)/spacing)) + 1)
    n_tau = int(round(model.horizon/dtau))
    for edge in model.pulse:
        if abs(edge/dtau - round(edge/dtau)) > 1e-9 or abs(model.horizon/dtau - n_tau) > 1e-9:
            raise ValueError("pulse edges and horizon must be multiples of dtau")
    X = np.repeat(x[:, None], len(y), axis=1)
    q = np.where(np.isclose(X, model.threshold), 0.5, (X > model.threshold).astype(float)).ravel()
    eye = sparse.identity(len(q), format="csc")
    ops = {}
    for h in sorted({0.0, float(model.h0)}):
        L = generator(model, h, x, y)
        ops[h] = (splu((eye - 0.5*dtau*L).tocsc()), (eye + 0.5*dtau*L).tocsr(), splu((eye - dtau*L).tocsc()))
    floor = -690.0
    stored = [np.maximum(np.log(np.maximum(q, 1e-300)), floor).astype(np.float32)]
    times = [model.horizon]
    for k in range(n_tau):
        t_mid = model.horizon - (k + 0.5)*dtau
        half, explicit, full = ops[float(model.tilt(t_mid))]
        if scheme == "implicit":
            q = full.solve(q)
        elif scheme == "cn":
            q = half.solve(half.solve(q)) if k < 2 else half.solve(explicit @ q)
        else:
            raise ValueError(f"unknown scheme {scheme}")
        if (k + 1) % store_every == 0 or k + 1 == n_tau:
            stored.append(np.maximum(np.log(np.maximum(q, 1e-300)), floor).astype(np.float32))
            times.append(model.horizon - (k + 1)*dtau)
    if abs(times[-1]) > 1e-12 or (n_tau % store_every):
        raise ValueError("store_every must divide the number of time steps")
    log_q = np.stack(stored[::-1]).reshape(len(stored), len(x), len(y))
    return Committor(x, y, np.array(times[::-1]), log_q, floor)


# Guides.

def x_score(x, y, t):
    """The classical reaction coordinate: x alone (blind to y, time and the pulse)."""
    return np.asarray(x, dtype=float)


@dataclass(frozen=True)
class LinearScore:
    """x + beta*y. beta = -c/(2 kappa) follows the valley, and other values are misaligned."""
    beta: float

    def __call__(self, x, y, t):
        return np.asarray(x, dtype=float) + self.beta*np.asarray(y, dtype=float)


# Estimators.

@dataclass
class Estimate:
    value: float
    steps: int  # Euler-Maruyama steps simulated (the cost)
    seconds: float
    diagnostics: dict = field(default_factory=dict)


def monte_carlo(model: Langevin, n: int, rng: np.random.Generator, *, chunk: int = 50_000) -> Estimate:
    """Plain Monte Carlo of the chain, keeping only the current state (memory O(chunk))."""
    start, successes = time.perf_counter(), 0
    h, dt, c, k2, sig = model.step_tilts(), model.dt, model.coupling, 2.0*model.kappa, model.noise_scale
    for lo in range(0, n, chunk):
        m = min(chunk, n - lo)
        x, y = np.full(m, model.x0[0]), np.full(m, model.x0[1])
        for s in range(model.steps):
            e = rng.standard_normal((2, m))
            bx = -4.0*x*(x*x - 1.0) - c*y + h[s]
            by = -k2*y - c*x
            x, y = x + bx*dt + sig*e[0], y + by*dt + sig*e[1]
        successes += int(np.count_nonzero(x > model.threshold))
    p = successes/n
    return Estimate(p, n*model.steps, time.perf_counter() - start,
                    {"successes": successes, "se": math.sqrt(max(p*(1 - p), 0.0)/n)})


def ams(model: Langevin, n: int, score: Score, rng: np.random.Generator, *, k: int = 1,
        max_iterations: int = 1_000_000, diagnostic: Optional[Committor] = None) -> Estimate:
    """Adaptive multilevel splitting (generalized, with ties) for the Euler-Maruyama chain.

    Each iteration sets the level z to the k-th smallest path maximum of the
    guide, discards every path with maximum <= z (K >= k paths), multiplies the
    weight by (1 - K/n), and replaces each discarded path by a copy of a random
    survivor, branched at its first step above z. It stops when z = +inf and
    returns weight * (fraction of paths at the target). Unbiased for any guide
    (Brehier et al. 2016).

    ``diagnostic`` (the reference committor) records CV^2 of q over the survivors'
    entrance states at every level, weighted by -log(1 - K/n). These adaptive-level
    values can drift, so ``fixed_splitting`` is the better way to measure <CV^2>.
    """
    if not 1 <= k < n:
        raise ValueError("k must lie in [1, n)")
    start_clock = time.perf_counter()
    n_steps = model.steps
    traj = simulate(model, np.tile(model.x0, (n, 1)), np.zeros(n, dtype=np.int64),
                    rng.standard_normal((n, n_steps, 2)))
    S = path_scores(model, score, traj)
    best = S.max(axis=1)
    cost, log_weight, iterations, levels, spread = n*n_steps, 0.0, 0, [], []
    while True:
        z = np.partition(best, k - 1)[k - 1]
        if z == np.inf:
            break
        if iterations >= max_iterations:
            raise RuntimeError("AMS did not reach the target within max_iterations")
        killed = np.flatnonzero(best <= z)
        if len(killed) == n:
            return Estimate(0.0, cost, time.perf_counter() - start_clock,
                            _summary(iterations, levels, spread, diagnostic, extinct_at=float(z)))
        survivors = np.flatnonzero(best > z)
        log_weight += math.log1p(-len(killed)/n)
        levels.append(float(z))
        if diagnostic is not None:
            first = np.argmax(S[survivors] > z, axis=1)
            q = _entrance_q(model, diagnostic, traj[survivors, first], first, S[survivors, first])
            mean = q.mean()
            spread.append((-math.log1p(-len(killed)/n), float(q.var()/mean**2) if mean > 0 else np.nan,
                           float(mean), log_weight))
        parents = survivors[rng.integers(len(survivors), size=len(killed))]
        branch = np.array([int(np.argmax(S[p] > z)) for p in parents], dtype=np.int64)
        for i, p, j in zip(killed, parents, branch):
            traj[i, :j + 1], S[i, :j + 1] = traj[p, :j + 1], S[p, :j + 1]
        resume = branch < n_steps  # a branch point at step N is the target itself
        if resume.any():
            ids, js = killed[resume], branch[resume]
            new = simulate(model, traj[ids, js], js, _noise(rng, model, js))
            for row, (i, j) in enumerate(zip(ids, js)):
                traj[i, j + 1:] = new[row, j + 1:]
                S[i, j + 1:] = path_scores(model, score, new[row:row + 1, j + 1:], j + 1)[0]
            cost += int(np.sum(n_steps - js))
        best[killed] = S[killed].max(axis=1)
        iterations += 1
    value = math.exp(log_weight)*float(np.mean(best == np.inf))
    return Estimate(value, cost, time.perf_counter() - start_clock,
                    _summary(iterations, levels, spread, diagnostic, log_p=math.log(value) if value > 0 else None))


def _entrance_q(model: Langevin, committor: Committor, states: np.ndarray, steps: np.ndarray,
                scores: np.ndarray) -> np.ndarray:
    q = committor.q(states[:, 0], states[:, 1], steps*model.dt)
    q[np.isinf(scores)] = 1.0  # entered the target itself
    return q


def _summary(iterations, levels, spread, diagnostic, log_p=None, **extra) -> dict:
    """Per-level CV^2 and <CV^2> = sum(width * CV^2) / (-log p_hat) for adaptive levels."""
    out = {"iterations": iterations, "levels": levels, **extra}
    if diagnostic is not None and spread:
        widths = np.array([row[0] for row in spread])
        cv2 = np.array([row[1] for row in spread])
        ok = np.isfinite(cv2)
        total = -log_p if log_p is not None else float(np.sum(widths))
        mean_cv2 = float(np.sum(widths[ok]*cv2[ok])/total) if total > 0 else float("nan")
        out.update(level_cv2=cv2.tolist(), level_widths=widths.tolist(), mean_cv2=mean_cv2,
                   predicted_variance_ratio=1 + 2*mean_cv2,
                   level_mean_q=[row[2] for row in spread], level_log_weight=[row[3] for row in spread])
    return out


def fixed_splitting(model: Langevin, n: int, score: Score, levels: Sequence[float], rng: np.random.Generator,
                    *, diagnostic: Optional[Committor] = None) -> Estimate:
    """Fixed-effort multilevel splitting with levels fixed in advance.

    At each level, the n particles run until their guide value first reaches the
    level or the horizon. The estimate multiplies the surviving fractions, and
    survivors are resampled back to n from their crossing states. Particles
    already at the target count as successes at every later level. Unbiased for
    any levels and any guide.

    ``diagnostic`` (the reference committor) records CV^2 of q over each level's
    crossing states. With w_i = -log(fraction_i) and CV^2 = 0 at the start and
    the target, <CV^2> = sum_i w_i (CV^2_{i-1} + CV^2_i)/2 / (-log p_hat).
    """
    levels = [float(level) for level in levels]
    if any(b <= a for a, b in zip(levels, levels[1:])):
        raise ValueError("levels must increase strictly")
    start_clock = time.perf_counter()
    n_steps = model.steps
    states = np.tile(np.asarray(model.x0, dtype=float), (n, 1))
    start = np.zeros(n, dtype=np.int64)
    done = np.zeros(n, dtype=bool)
    cost, log_weight, fractions, cv2s, mean_q, log_weights = 0, 0.0, [], [], [], []
    for level in levels + [None]:
        live = np.flatnonzero(~done)
        success = done.copy()
        cross_state, cross_step, cross_target = states.copy(), start.copy(), done.copy()
        if len(live):
            traj = simulate(model, states[live], start[live], rng.standard_normal((len(live), n_steps, 2)))
            cost += int(np.sum(n_steps - start[live]))
            S = path_scores(model, score, traj)
            S[np.arange(n_steps + 1)[None, :] < start[live, None]] = -np.inf
            if level is None:
                success[live] = np.isinf(S[:, -1])
            else:
                hit = S >= level
                crossed = hit.any(axis=1)
                first = np.argmax(hit, axis=1)
                success[live] = crossed
                rows = np.flatnonzero(crossed)
                cross_state[live[rows]] = traj[rows, first[rows]]
                cross_step[live[rows]] = first[rows]
                cross_target[live[rows]] = np.isinf(S[rows, first[rows]])
        fraction = float(success.mean())
        fractions.append(fraction)
        if fraction == 0.0:  # extinct: no level-set diagnostic for this run
            return Estimate(0.0, cost, time.perf_counter() - start_clock,
                            {"fractions": fractions, "levels": levels, "extinct": True,
                             "mean_cv2": float("nan"), "predicted_variance_ratio": float("nan")})
        log_weight += math.log(fraction)
        if level is None:
            break
        winners = np.flatnonzero(success)
        if diagnostic is not None:
            q = np.ones(len(winners))
            moving = ~cross_target[winners]
            idx = winners[moving]
            q[moving] = diagnostic.q(cross_state[idx, 0], cross_state[idx, 1], cross_step[idx]*model.dt)
            m = q.mean()
            cv2s.append(float(q.var()/m**2) if m > 0 else float("nan"))
            mean_q.append(float(m))
            log_weights.append(log_weight)
        parents = winners[rng.integers(len(winners), size=n)]
        states, start, done = cross_state[parents], cross_step[parents], cross_target[parents]
    value = math.exp(log_weight)
    diagnostics = {"fractions": fractions, "levels": levels}
    if diagnostic is not None:
        widths = -np.log(np.array(fractions))
        ends = np.array([0.0] + cv2s + [0.0])  # CV^2 at start point, each level, target
        mean_cv2 = float(np.sum(widths*(ends[:-1] + ends[1:])/2)/(-log_weight)) if log_weight < 0 else float("nan")
        diagnostics.update(level_cv2=cv2s, level_widths=widths.tolist(), mean_cv2=mean_cv2,
                           predicted_variance_ratio=1 + 2*mean_cv2, level_mean_q=mean_q,
                           level_log_weight=log_weights,
                           level_p_estimates=(np.exp(log_weights)*np.array(mean_q)).tolist())
    return Estimate(value, cost, time.perf_counter() - start_clock, diagnostics)


def initial_levels(model: Langevin, n: int, score: Score, rng: np.random.Generator, *,
                 conditional: float = 0.2) -> tuple[list[float], int]:
    """Levels with roughly equal conditional probabilities, from an initial AMS run.

    The initial run removes a fraction 1 - conditional of paths per iteration, and
    its levels become the fixed levels. It needs its own random stream, and its cost
    is returned.
    """
    if not 0 < conditional < 1:
        raise ValueError("conditional must lie in (0, 1)")
    first = ams(model, n, score, rng, k=max(1, int(round((1 - conditional)*n))))
    levels = sorted(set(level for level in first.diagnostics["levels"] if np.isfinite(level)))
    return levels, first.steps


# Experiment.

def make_scores(model: Langevin, *, beta: float = 1.0, oracle: Optional[Committor] = None,
                **solver) -> tuple[dict[str, Score], Committor]:
    """The four guides of the double well and the reference committor (the exact guide, ``oracle``)."""
    oracle = oracle if oracle is not None else solve_committor(model, **solver)
    wrong = solve_committor(replace(model, h0=0.0), **solver)
    return {"oracle": oracle, "x": x_score, "misaligned": LinearScore(beta),
            "wrong_protocol": wrong}, oracle


def _rng(root: int, *key) -> np.random.Generator:
    return np.random.default_rng(derive_seed(root, SEED_KEYS["diffusion_core"], *key))


def _variance_se(values: np.ndarray) -> tuple[float, float]:
    """Sample variance and its standard error (fourth-moment formula, no normality assumed)."""
    r = len(values)
    d = values - values.mean()
    var = float(d @ d/(r - 1))
    m4 = float(np.mean(d**4))
    return var, math.sqrt(max(m4 - var**2*(r - 3)/(r - 1), 0.0)/r)


def variance_vs_prediction(model: Optional[Langevin] = None, *, scores: Optional[dict[str, Score]] = None,
                           oracle: Optional[Committor] = None, n: int = 50, repetitions: int = 40,
                           diag_n: int = 400, diag_repetitions: int = 4, initial_n: int = 400,
                           conditional: float = 0.2, adaptive_diagnostic: bool = True,
                           root: int = ROOT_SEED, beta: float = 1.0, verbose: bool = False) -> dict:
    """Measured AMS (k = 1) variance against the level-set prediction, per guide.

    ``repetitions`` AMS runs give mean/p and the ratio n Var / p^2 / (-log p),
    with p the PDE reference. ``diag_repetitions`` fixed-level splitting runs
    measure <CV^2>, which gives the prediction 1 + 2<CV^2>. Standard errors
    are reported throughout.
    """
    model = model if model is not None else rare()
    if scores is None:
        scores, oracle = make_scores(model, beta=beta, oracle=oracle)
    elif oracle is None:
        oracle = solve_committor(model)
    p = oracle.probability(model)
    rows = []
    for name, score in scores.items():
        clock = time.perf_counter()
        runs = [ams(model, n, score, _rng(root, "ams", name, rep), k=1,
                    diagnostic=oracle if adaptive_diagnostic else None) for rep in range(repetitions)]
        values = np.array([run.value for run in runs])
        var, var_se = _variance_se(values)
        scale = n/p**2/(-math.log(p))
        levels, _ = initial_levels(model, initial_n, score, _rng(root, SEED_KEYS["diffusion_initial_levels"], name), conditional=conditional)
        diag = [fixed_splitting(model, diag_n, score, levels, _rng(root, "fixed", name, rep), diagnostic=oracle)
                for rep in range(diag_repetitions)]
        cv2 = np.array([d.diagnostics["mean_cv2"] for d in diag])
        cv2 = cv2[np.isfinite(cv2)]  # extinct runs carry no diagnostic (counted below)
        adaptive = np.array([run.diagnostics.get("mean_cv2", np.nan) for run in runs])
        row = {"score": name, "n": n, "repetitions": repetitions, "p": p,
               "mean_over_p": float(values.mean()/p), "mean_over_p_se": float(values.std(ddof=1)/math.sqrt(repetitions)/p),
               "variance_ratio": var*scale, "variance_ratio_se": var_se*scale,
               "predicted": float(1 + 2*cv2.mean()) if len(cv2) else float("nan"),
               "predicted_se": float(2*cv2.std(ddof=1)/math.sqrt(len(cv2))) if len(cv2) > 1 else float("nan"),
               "predicted_adaptive": float(1 + 2*np.nanmean(adaptive)) if adaptive_diagnostic else float("nan"),
               "predicted_adaptive_se": (float(2*np.nanstd(adaptive, ddof=1)/math.sqrt(np.isfinite(adaptive).sum()))
                                         if adaptive_diagnostic else float("nan")),
               "levels": len(levels), "diag_n": diag_n, "diag_repetitions": diag_repetitions,
               "diag_extinct": int(sum(d.diagnostics.get("extinct", False) for d in diag)),
               "fixed_mean_over_p": float(np.mean([d.value for d in diag])/p),
               "iterations": float(np.mean([run.diagnostics["iterations"] for run in runs])),
               "steps_per_run": float(np.mean([run.steps for run in runs])),
               "seconds": time.perf_counter() - clock}
        rows.append(row)
        if verbose:
            print(_format_row(row), flush=True)
    return {"model": model, "p": p, "rows": rows}


def _format_row(row: dict) -> str:
    return (f"{row['score']:>15} {row['mean_over_p']:7.3f} +- {row['mean_over_p_se']:5.3f}"
            f"  {row['variance_ratio']:6.2f} +- {row['variance_ratio_se']:5.2f}"
            f"  {row['predicted']:6.3f} +- {row['predicted_se']:5.3f}"
            f"  {row['predicted_adaptive']:6.3f} +- {row['predicted_adaptive_se']:5.3f}"
            f"  {row['levels']:4d} {row['diag_extinct']:3d} {row['seconds']:7.1f}")


HEADER = (f"{'score':>15} {'mean/p':>16}  {'var ratio':>15}  {'1+2<CV2> fixed':>15}"
          f"  {'1+2<CV2> adapt':>15}  {'lvls':>4} {'ext':>3} {'seconds':>7}")


def validate(*, dts: Sequence[float] = (2e-2, 1e-2, 5e-3, 2.5e-3, 1e-3), n: int = 500_000, root: int = ROOT_SEED) -> list[dict]:
    """PDE p at two grids and two schemes vs Monte Carlo of the chain at several dt (moderate setting)."""
    model = moderate()
    out = []
    for spacing, dtau in ((0.05, 5e-3), (0.025, 2.5e-3), (0.0125, 1.25e-3)):
        for scheme in ("implicit", "cn"):
            p = solve_committor(model, spacing=spacing, dtau=dtau, scheme=scheme).probability(model)
            out.append({"kind": "pde", "spacing": spacing, "dtau": dtau, "scheme": scheme, "p": p})
            print(out[-1], flush=True)
    for dt in dts:
        est = monte_carlo(replace(model, dt=dt), n, _rng(root, "validate", dt))
        out.append({"kind": "mc", "dt": dt, "n": n, "p": est.value, "se": est.diagnostics["se"]})
        print(out[-1], flush=True)
    return out


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("quick", "full", "validate"))
    args = parser.parse_args(argv)
    if args.command == "validate":
        validate()
        return
    settings = {"quick": dict(n=32, repetitions=40, diag_n=300, diag_repetitions=3, initial_n=300),
                "full": dict(n=100, repetitions=200, diag_n=1000, diag_repetitions=8, initial_n=1000)}[args.command]
    model = rare()
    print(f"double well, {args.command}: eps={model.eps} kappa={model.kappa} c={model.coupling} h0={model.h0} "
          f"pulse={model.pulse} T={model.horizon} dt={model.dt}; {settings}", flush=True)
    clock = time.perf_counter()
    scores, oracle = make_scores(model)
    p = oracle.probability(model)
    print(f"reference p = {p:.4e} (-log p = {-math.log(p):.2f}); committors in {time.perf_counter() - clock:.1f} s")
    print(HEADER, flush=True)
    variance_vs_prediction(model, scores=scores, oracle=oracle, verbose=True, **settings)


if __name__ == "__main__":
    sys.exit(main())
