"""Procedure timelines: SSA along a timeline, and exact piecewise FSP references.

A timeline is a laboratory procedure: operations at known times and a horizon.
It is fixed in advance and does not depend on the sample contents.

Segment k is the time interval before event k (segment n, after the last event,
ends at the horizon). A particle whose ``cursor`` is k lives in segment k: it
has applied events 0..k-1 and not yet event k. The committor of a particle is
therefore a function of (state, time, cursor).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.sparse.linalg import expm_multiply

from .ensemble import Ensemble
from .fsp import StateSpace, evolve, summarize
from .network import Network
from .operations import Operation
from .ssa import StopRule, advance


@dataclass(frozen=True)
class Event:
    time: float
    operation: Operation


@dataclass(frozen=True)
class Timeline:
    events: tuple[Event, ...]
    horizon: float

    def __post_init__(self) -> None:
        events = tuple(self.events)
        times = [e.time for e in events]
        if any(b < a for a, b in zip(times, times[1:])):
            raise ValueError("events must be sorted by time (ties keep their listed order)")
        if times and (times[0] < 0 or times[-1] > self.horizon):
            raise ValueError("event times must lie within [0, horizon]")
        object.__setattr__(self, "events", events)

    def __len__(self) -> int:
        return len(self.events)

    def segment_bounds(self, k: int) -> tuple[float, float]:
        start = 0.0 if k == 0 else self.events[k - 1].time
        end = self.horizon if k == len(self.events) else self.events[k].time
        return start, end

    def with_checkpoints(self, every: float) -> "Timeline":
        """This timeline plus a ``Checkpoint`` every ``every`` time units.

        Checkpoints fall on multiples of ``every`` strictly inside (0, horizon)
        and are skipped where an event already happens. They change no
        probability. They let splitting see a time-dependent guide rise.
        """
        from .operations import Checkpoint
        if not every > 0:
            raise ValueError("checkpoint spacing must be positive")
        taken = {e.time for e in self.events}
        times = [t for t in np.arange(1, int(np.ceil(self.horizon/every)))*every
                 if 0 < t < self.horizon and not any(abs(t - s) < 1e-9 for s in taken)]
        merged = sorted([(e.time, 0, i, e) for i, e in enumerate(self.events)] +
                        [(float(t), 1, i, Event(float(t), Checkpoint())) for i, t in enumerate(times)],
                        key=lambda row: row[:3])
        return Timeline(tuple(row[3] for row in merged), self.horizon)

    def configurations(self, network: Network, n_vessels: int, condition,
                       volume) -> list[tuple[np.ndarray, np.ndarray]]:
        """Deterministic (condition, volume) per vessel for each segment 0..n.

        ``condition`` and ``volume`` give the initial values, as one value for
        every vessel or one per vessel. Conditions may be names or indices.
        """
        names = np.broadcast_to(np.asarray(condition, dtype=object), (n_vessels,))
        condition = np.array([network.condition_index(c) if isinstance(c, str) else int(c)
                              for c in names], dtype=np.int64)
        volume = np.broadcast_to(np.asarray(volume, dtype=float), (n_vessels,)).copy()
        configs = [(condition, volume)]
        for event in self.events:
            condition, volume = event.operation.configure(network, condition.copy(), volume.copy())
            configs.append((condition, volume))
        return configs


# --- Monte Carlo along a timeline ----------------------------------------------

def run(network: Network, ensemble: Ensemble, timeline: Timeline, rng: np.random.Generator, *,
        until: Optional[float] = None, stop: Optional[StopRule] = None,
        which=None) -> tuple[np.ndarray, np.ndarray, int]:
    """Advance particles in place along the timeline up to ``until`` (default: horizon).

    Events at times <= ``until`` are applied. Returns (stopped, hit, reaction
    events): ``stopped`` marks particles halted by ``stop`` (a splitting level or
    a first-passage target), ``hit`` marks particles absorbed by an operation
    (a QC read). Both keep their exact state, time and cursor.
    """
    n = len(ensemble)
    until = timeline.horizon if until is None else float(until)
    active = np.zeros(n, dtype=bool)
    active[np.arange(n) if which is None else np.asarray(which, dtype=np.int64)] = True
    stopped = np.zeros(n, dtype=bool)
    hit = np.zeros(n, dtype=bool)
    reactions = 0
    for k, event in enumerate(timeline.events):
        if event.time > until:
            break
        selected = np.flatnonzero(active & (ensemble.cursor == k))
        if len(selected) == 0:
            continue
        halted, count = advance(network, ensemble, event.time, rng, stop=stop, which=selected)
        reactions += count
        stopped |= halted
        active &= ~halted
        go = selected[~halted[selected]]
        if len(go):
            absorbed = event.operation.apply(network, ensemble, go, rng)
            ensemble.cursor[go] = k + 1
            hit[go[absorbed]] = True
            active[go[absorbed]] = False
    rest = np.flatnonzero(active)
    if len(rest):
        halted, count = advance(network, ensemble, until, rng, stop=stop, which=rest)
        reactions += count
        stopped |= halted
    return stopped, hit, reactions


# --- Exact references ------------------------------------------------------------

class _Generators:
    def __init__(self, space: StateSpace) -> None:
        self.space, self._cache = space, {}

    def __call__(self, condition: np.ndarray, volume: np.ndarray):
        key = (tuple(int(c) for c in condition), tuple(float(v) for v in volume))
        if key not in self._cache:
            self._cache[key] = self.space.generator(list(key[0]), np.array(key[1]))
        return self._cache[key]


def forward(space: StateSpace, timeline: Timeline, x0, *, condition, volume=1.0) -> dict:
    """Exact probability of the target event by the horizon, starting from state x0."""
    configs = timeline.configurations(space.network, space.caps.shape[0], condition, volume)
    generator = _Generators(space)
    p = space.point_mass(x0)
    t = 0.0
    for k, event in enumerate(timeline.events):
        if event.time > t:  # zero-length segments need no generator
            p = evolve(generator(*configs[k]), p, event.time - t)
        p = event.operation.forward(space, p)
        t = event.time
    if timeline.horizon > t:
        p = evolve(generator(*configs[-1]), p, timeline.horizon - t)
    result = summarize(space, p)
    result["distribution"] = p
    return result


@dataclass
class Committor:
    """Exact committor q(x, t, cursor) = P(target event by the horizon | state x at t, cursor).

    ``ends[k]`` holds q at the end of segment k, before event k is applied
    (``ends[n]`` is the terminal value at the horizon). ``outside`` is the value
    assigned to truncated (overflow) mass: 0 gives a lower bound, 1 an upper one.
    """

    space: StateSpace
    timeline: Timeline
    configs: list
    ends: list
    initial: np.ndarray
    outside: float
    _generators: _Generators = field(repr=False, default=None)

    def at(self, cursor: int, t: float) -> np.ndarray:
        """Committor vector over transient states (plus sinks) at time t in segment ``cursor``."""
        start, end = self.timeline.segment_bounds(cursor)
        if not start - 1e-12 <= t <= end + 1e-12:
            raise ValueError(f"time {t} is outside segment {cursor} [{start}, {end}]")
        q = self.ends[cursor]
        q_matrix = self._generators(*self.configs[cursor])
        return q.copy() if end == t else expm_multiply(q_matrix.T*(end - t), q)

    def generator(self, cursor: int):
        """Column generator Q of segment ``cursor`` (the committor solves dq/ds = Q^T q backward)."""
        return self._generators(*self.configs[cursor])

    def grid(self, cursor: int, points: int) -> tuple[np.ndarray, np.ndarray]:
        """Committor on ``points`` equally spaced times of a segment: (times, values (points, states+2))."""
        start, end = self.timeline.segment_bounds(cursor)
        times = np.linspace(start, end, points)
        if end == start or points == 1:
            return times, np.repeat(self.ends[cursor][None], points, axis=0)
        # q(end - s) = exp(s Q^T) q(end) for s from 0 to end - start, reversed to ascending time.
        values = expm_multiply(self.generator(cursor).T, self.ends[cursor], start=0.0, stop=end - start,
                               num=points, endpoint=True)
        return times, np.ascontiguousarray(values[::-1])

    def value(self, x, cursor: int, t: float) -> np.ndarray:
        """Committor of states x (shape (m, V, S)) at (cursor, t)."""
        q = self.at(cursor, t)
        return q[self.space.destination(x)]


def backward(space: StateSpace, timeline: Timeline, *, condition, volume=1.0,
             outside: float = 0.0) -> Committor:
    """Solve the backward Kolmogorov equation through the timeline's operations."""
    configs = timeline.configurations(space.network, space.caps.shape[0], condition, volume)
    generator = _Generators(space)
    q = np.zeros(space.size + 2)
    q[space.target_sink] = 1.0
    q[space.overflow_sink] = outside
    n = len(timeline)
    ends = [None]*(n + 1)
    for k in range(n, -1, -1):
        ends[k] = q
        start, end = timeline.segment_bounds(k)
        if end > start:
            q = expm_multiply(generator(*configs[k]).T*(end - start), q)
        if k > 0:
            q = timeline.events[k - 1].operation.backward(space, q, outside)
    return Committor(space, timeline, configs, ends, q, outside, generator)
