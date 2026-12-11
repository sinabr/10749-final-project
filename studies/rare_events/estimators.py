"""Rare-event estimators on the reaction networks: plain Monte Carlo, fixed-level splitting and AMS.

Each estimator returns one independent, unbiased estimate of p = P(target event by the horizon) for a ``Problem``,
with its cost in SSA reaction events (machine independent) and wall time. The target event is an absorbing operation
(a threshold ``Read``) and/or an optional first-passage ``target`` rule.

A guide maps a particle (state, time, cursor) to a number, larger meaning closer to the target. It is evaluated at
the start, after every reaction and at the start of every segment, so level crossings are stopping times and
splitting is unbiased for any guide. The guide only changes the variance.
This module has no command line.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np

from stochsim.science.stochastic import Ensemble, Network, Timeline, run
from stochsim.science.stochastic.ssa import StopRule

#: A guide: ``score(ensemble, indices) -> float array``, larger is closer to the target.
Score = Callable[[Ensemble, np.ndarray], np.ndarray]


@dataclass(frozen=True)
class Problem:
    network: Network
    timeline: Timeline
    x0: np.ndarray
    condition: object = 0
    volume: object = 1.0
    target: Optional[StopRule] = None  # first-passage target, if any

    def ensemble(self, n: int) -> Ensemble:
        x0 = np.asarray(self.x0)
        v = 1 if x0.ndim == 1 else x0.shape[0]
        condition = [self.network.condition_index(c) if isinstance(c, str) else int(c)
                     for c in np.broadcast_to(np.asarray(self.condition, dtype=object), (v,))]
        return Ensemble.replicate(x0, n, condition=condition, volume=self.volume)

    def reached(self, ensemble: Ensemble, indices: np.ndarray) -> np.ndarray:
        if self.target is None:
            return np.zeros(len(indices), dtype=bool)
        return np.asarray(self.target(ensemble, indices), dtype=bool)


@dataclass
class Estimate:
    value: float
    reactions: int
    seconds: float
    diagnostics: dict = field(default_factory=dict)


def monte_carlo(problem: Problem, n: int, rng: np.random.Generator) -> Estimate:
    start = time.perf_counter()
    ens = problem.ensemble(n)
    stopped, hit, reactions = run(problem.network, ens, problem.timeline, rng, stop=problem.target)
    done = hit | stopped
    return Estimate(float(done.mean()), reactions, time.perf_counter() - start, {"successes": int(done.sum())})


def fixed_splitting(problem: Problem, n: int, score: Score, levels: Sequence[float],
                    rng: np.random.Generator, *, diagnostic: Optional[Score] = None) -> Estimate:
    """Fixed-effort multilevel splitting with levels fixed in advance.

    At each level the n particles run until they cross the level, reach the target, or end. The estimate multiplies
    the surviving fractions, and the survivors are resampled multinomially back to n. Particles that already reached
    the target count as successes at every later level.

    ``diagnostic`` (normally the exact committor q) records CV^2 = Var(q)/E[q]^2 over the crossing states of each level
    (q = 1 for particles already at the target). With fixed levels, P(reach level) * E[q at entrance] = p holds at
    every level in expectation, so the diagnostic can be checked.
    """
    levels = [float(level) for level in levels]
    if any(b <= a for a, b in zip(levels, levels[1:])):
        raise ValueError("levels must increase strictly")
    start = time.perf_counter()
    ens = problem.ensemble(n)
    done = np.zeros(n, dtype=bool)
    reactions, log_weight, fractions, spread = 0, 0.0, [], []
    for level in levels + [None]:
        def stop(e, i, level=level):
            reached = problem.reached(e, i)
            return reached if level is None else reached | (np.asarray(score(e, i)) >= level)
        stopped, hit, count = run(problem.network, ens, problem.timeline, rng, stop=stop,
                                  which=np.flatnonzero(~done))
        reactions += count
        ids = np.flatnonzero(stopped)
        done |= hit
        done[ids[problem.reached(ens, ids)]] = True
        success = done if level is None else (done | stopped)
        fraction = float(success.mean())
        fractions.append(fraction)
        if fraction == 0.0:
            diagnostics = {"fractions": fractions}
            if diagnostic is not None:
                diagnostics.update(_ams_diagnostics(len(levels), list(levels), spread, diagnostic, extinct=True))
            return Estimate(0.0, reactions, time.perf_counter() - start, diagnostics)
        log_weight += np.log(fraction)
        if level is not None and diagnostic is not None:
            winners = np.flatnonzero(success)
            q = np.ones(len(winners))
            crossing = winners[~done[winners]]
            if len(crossing):
                q[~done[winners]] = np.asarray(diagnostic(ens, crossing), dtype=float)
            mean = q.mean()
            spread.append((-np.log(fraction), float(q.var()/mean**2) if mean > 0 else np.nan,
                           float(mean), float(log_weight)))
        if level is not None:
            parents = rng.choice(np.flatnonzero(success), size=n, replace=True)
            ens, done = ens.take(parents), done[parents]
    diagnostics = {"fractions": fractions}
    if diagnostic is not None:
        diagnostics.update(_ams_diagnostics(len(levels), list(levels), spread, diagnostic))
    return Estimate(float(np.exp(log_weight)), reactions, time.perf_counter() - start, diagnostics)


class _Tracker:
    """Running maximum of the guide along each path, and the states where it rose.

    The first crossing of any level z by a path is its first record above z,
    so AMS branches only from these record states.
    """

    def __init__(self, problem: Problem, score: Score, n: int) -> None:
        self.problem, self.score = problem, score
        self.best = np.full(n, -np.inf)
        self.records: list[list[tuple]] = [[] for _ in range(n)]

    def _record(self, ens: Ensemble, i: int, value: float) -> None:
        self.records[i].append((value, ens.x[i].copy(), float(ens.t[i]), int(ens.cursor[i]),
                                ens.condition[i].copy(), ens.volume[i].copy()))

    def __call__(self, ens: Ensemble, indices: np.ndarray) -> np.ndarray:
        values = np.asarray(self.score(ens, indices), dtype=float)
        reached = self.problem.reached(ens, indices)
        values = np.where(reached, np.inf, values)
        improved = values > self.best[indices]
        for i, value in zip(indices[improved], values[improved]):
            self._record(ens, int(i), float(value))
        self.best[indices[improved]] = values[improved]
        return reached  # only the target stops a path


def _entrance_ensemble(records: list[tuple]) -> Ensemble:
    """An ensemble holding the recorded states (value, x, t, cursor, condition, volume)."""
    return Ensemble(np.stack([r[1] for r in records]), np.array([r[2] for r in records]),
                    np.stack([r[4] for r in records]), np.stack([r[5] for r in records]),
                    np.array([r[3] for r in records]))


def ams(problem: Problem, n: int, score: Score, rng: np.random.Generator, *, kill: float = 0.1,
        max_iterations: int = 100_000, diagnostic: Optional[Score] = None,
        start: Optional[Ensemble] = None) -> Estimate:
    """Adaptive multilevel splitting (generalized, with ties).

    Each iteration sets the level z to the k-th smallest path maximum (k = max(1, kill * n)), discards every path
    whose maximum is <= z (K paths), multiplies the weight by (1 - K/n), and replaces each discarded path by a copy
    of a uniformly chosen survivor, branched at its first record above z. It stops when z reaches the target and
    returns weight * (fraction of paths at the target). This is unbiased for any guide (Brehier et al., 2016).

    ``diagnostic`` (normally the exact committor q) records CV_z^2 = Var(q)/E[q]^2 over the entrance states of each
    level, weighted by the level width -log(1 - K/n). Then 1 + 2<CV^2> is the variance ratio to the exact guide
    predicted by the AMS CLT (Cerou et al., 2019). It does not affect the estimate. With adaptive levels the per-level
    check P(reach level) * E[q at entrance] = p drifts, so use ``fixed_splitting`` for that check.

    ``start`` (a one-particle ensemble) starts every path there, so the estimate is of q at that state. The final
    diagnostics include ``log_weight``, the log of the weight reached.
    """
    if not 0 < kill < 1:
        raise ValueError("kill must lie in (0, 1)")
    origin = start
    start = time.perf_counter()
    ens = problem.ensemble(n) if origin is None else origin.take(np.zeros(n, dtype=np.int64))
    tracker = _Tracker(problem, score, n)
    done = np.zeros(n, dtype=bool)

    def simulate(ids: np.ndarray) -> int:
        stopped, hit, count = run(problem.network, ens, problem.timeline, rng, stop=tracker, which=ids)
        for i in np.flatnonzero(hit):  # absorbed by an operation (a threshold read)
            if tracker.best[i] < np.inf:
                tracker._record(ens, int(i), np.inf)
                tracker.best[i] = np.inf
        done[stopped | hit] = True
        return count

    reactions = simulate(np.arange(n))
    k = max(1, int(kill*n))
    log_weight, iterations, levels, spread = 0.0, 0, [], []
    while True:
        z = np.partition(tracker.best, k - 1)[k - 1]
        if z == np.inf:
            break
        if iterations >= max_iterations:
            raise RuntimeError("AMS did not reach the target within max_iterations")
        killed = np.flatnonzero(tracker.best <= z)
        if len(killed) == n:
            return Estimate(0.0, reactions, time.perf_counter() - start,
                            _ams_diagnostics(iterations, levels, spread, diagnostic, extinct_at=float(z),
                                             log_weight=log_weight))
        survivors = np.flatnonzero(tracker.best > z)
        log_weight += np.log1p(-len(killed)/n)
        levels.append(float(z))
        if diagnostic is not None:
            entrances = [next(r for r in tracker.records[i] if r[0] > z) for i in survivors]
            q = np.asarray(diagnostic(_entrance_ensemble(entrances), np.arange(len(entrances))), dtype=float)
            mean = q.mean()
            spread.append((-np.log1p(-len(killed)/n), float(q.var()/mean**2) if mean > 0 else np.nan,
                           float(mean), float(log_weight)))
        parents = rng.choice(survivors, size=len(killed), replace=True)
        resume = []
        for i, p in zip(killed, parents):
            history = tracker.records[p]
            j = next(j for j, record in enumerate(history) if record[0] > z)
            value, x, t, cursor, condition, volume = history[j]
            ens.x[i], ens.t[i], ens.cursor[i] = x, t, cursor
            ens.condition[i], ens.volume[i] = condition, volume
            tracker.records[i] = list(history[:j + 1])
            tracker.best[i] = value
            done[i] = value == np.inf
            if not done[i]:
                resume.append(i)
        if resume:
            reactions += simulate(np.array(resume))
        iterations += 1
    value = float(np.exp(log_weight)*done.mean())
    return Estimate(value, reactions, time.perf_counter() - start,
                    _ams_diagnostics(iterations, levels, spread, diagnostic, log_weight=log_weight))


def _ams_diagnostics(iterations, levels, spread, diagnostic, **extra) -> dict:
    diagnostics = {"iterations": iterations, "levels": levels, **extra}
    if diagnostic is not None:
        widths = np.array([row[0] for row in spread], dtype=float)
        cv2 = np.array([row[1] for row in spread], dtype=float)
        ok = np.isfinite(cv2)
        if not ok.any():
            mean_cv2 = float("nan")
        elif np.sum(widths[ok]) > 0:
            mean_cv2 = float(np.sum(widths[ok]*cv2[ok])/np.sum(widths[ok]))
        else:  # every level was crossed by all paths (zero width in log p)
            mean_cv2 = float(np.mean(cv2[ok]))
        # Consistency: P(reach level) * E[q at entrance] = p at every level, so
        # exp(level_log_weight) * level_mean_q estimates p level by level.
        diagnostics.update(level_cv2=cv2.tolist(), level_widths=widths.tolist(), mean_cv2=mean_cv2,
                           predicted_variance_ratio=1 + 2*mean_cv2,
                           level_mean_q=[row[2] for row in spread], level_log_weight=[row[3] for row in spread])
    return diagnostics


def initial_levels(problem: Problem, n: int, score: Score, rng: np.random.Generator, *,
                   conditional: float = 0.2) -> tuple[list[float], int]:
    """Interfaces with roughly equal conditional probabilities.

    An initial adaptive run keeps a fraction ``conditional`` of paths at each
    level, and its levels become fixed interfaces for ``ffs``. The run uses its
    own random stream. Its reaction count is returned so it can be added to the cost.
    """
    if not 0 < conditional < 1:
        raise ValueError("conditional must lie in (0, 1)")
    initial = ams(problem, n, score, rng, kill=1 - conditional)
    levels = sorted(set(level for level in initial.diagnostics["levels"] if np.isfinite(level)))
    return levels, initial.reactions


def ffs(problem: Problem, n: int, score: Score, levels: Sequence[float], rng: np.random.Generator) -> Estimate:
    """Forward flux sampling for a finite-horizon target, in fixed-effort form.

    Interfaces are the given guide levels (see ``initial_levels``). From each
    interface, n trial runs start from configurations stored at the previous
    one, chosen uniformly. This is fixed-level splitting with multinomial
    resampling and is unbiased for any interfaces and any guide.
    """
    return fixed_splitting(problem, n, score, levels, rng)
