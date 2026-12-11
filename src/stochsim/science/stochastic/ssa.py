"""Exact stochastic simulation (Gillespie direct method), vectorized over particles.

All vessels of a particle share one clock. Channels are the (vessel, reaction)
pairs, so vessels evolve independently between laboratory operations. The draw
order (one exponential per particle with positive total propensity, then one
uniform per executed reaction) is fixed, so a run with the same seed
reproduces its paths bit for bit.
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from .ensemble import Ensemble
from .network import Network

#: ``stop(ensemble, indices) -> bool mask``, evaluated at the starting state and
#: after every reaction of the listed particles. A stopped particle keeps its
#: exact state and time, as unbiased splitting requires.
StopRule = Callable[[Ensemble, np.ndarray], np.ndarray]


def advance(network: Network, ensemble: Ensemble, until, rng: np.random.Generator, *,
            stop: Optional[StopRule] = None, which=None) -> tuple[np.ndarray, int]:
    """Advance particles in place to time ``until`` or until ``stop`` fires.

    ``until`` is a scalar or an (N,) array. ``which`` optionally restricts the
    call to a subset of particle indices. Returns the (N,) mask of particles
    stopped by ``stop`` and the number of reaction events simulated.
    """
    n = len(ensemble)
    until = np.broadcast_to(np.asarray(until, dtype=float), (n,))
    selected = np.zeros(n, dtype=bool)
    selected[np.arange(n) if which is None else np.asarray(which, dtype=np.int64)] = True
    if np.any(ensemble.t[selected] > until[selected]):
        raise ValueError("cannot advance a particle backwards in time")
    stopped = np.zeros(n, dtype=bool)
    if stop is not None:
        ids = np.flatnonzero(selected)
        stopped[ids] = stop(ensemble, ids)
    active = selected & ~stopped & (ensemble.t < until)
    n_reactions = network.n_reactions
    change = network.change
    events = 0
    while active.any():
        ids = np.flatnonzero(active)
        a = network.propensities(ensemble.x[ids], ensemble.condition[ids], ensemble.volume[ids])
        a = a.reshape(len(ids), -1)
        total = a.sum(axis=1)
        waiting = np.full(len(ids), np.inf)
        positive = total > 0
        waiting[positive] = rng.exponential(size=positive.sum()) / total[positive]
        proposed = ensemble.t[ids] + waiting
        executes = proposed <= until[ids]
        ended = ids[~executes]
        ensemble.t[ended] = until[ended]
        active[ended] = False
        ids = ids[executes]
        if len(ids) == 0:
            continue
        a = a[executes]
        channel = (rng.random(len(ids))[:, None] * total[executes, None] >= a.cumsum(axis=1)).sum(axis=1)
        overshoot = channel >= a.shape[1]
        if overshoot.any():
            # Pairwise ``sum`` and sequential ``cumsum`` can differ in the last
            # bit. Fall back to the last channel that can actually fire.
            last_positive = a.shape[1] - 1 - np.argmax(a[overshoot, ::-1] > 0, axis=1)
            channel[overshoot] = last_positive
        vessel, reaction = np.divmod(channel, n_reactions)
        ensemble.x[ids, vessel] += change[reaction]
        ensemble.t[ids] = proposed[executes]
        events += len(ids)
        if stop is not None:
            fired = stop(ensemble, ids)
            stopped[ids[fired]] = True
            active[ids[fired]] = False
    return stopped, events
