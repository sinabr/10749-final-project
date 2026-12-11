"""Guides for splitting on the reaction networks.

* ``ProteinScore``: the largest protein count over the watched vessels divided
  by the threshold. It ignores template state, mRNA, time and the protocol.
* ``CommittorScore``: the exact committor q(x, t, cursor) from a backward FSP
  solve, tabulated on a time grid per segment and interpolated linearly in
  time. This is the exact guide. Interpolation error affects variance, not bias.
* ``LinearScore`` and ``TimeLinearScore``: the tuned hand-built guides.

Imported by the experiment modules. This module has no command line.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from stochsim.science.stochastic import Committor, Ensemble


class ProteinScore:
    def __init__(self, threshold: float, vessels: Sequence[int] = (0,), species: int = -1) -> None:
        self.threshold, self.vessels, self.species = float(threshold), list(vessels), species

    def __call__(self, ens: Ensemble, indices: np.ndarray) -> np.ndarray:
        counts = ens.x[indices][:, self.vessels, self.species]
        return counts.max(axis=1)/self.threshold


class LinearScore:
    """A fixed linear order parameter over one vessel's counts, e.g. A - B on the switch.

    ``weights`` maps species names to coefficients. The value is
    (w . x + offset) / scale. Offset and scale do not change AMS, which is
    invariant to increasing maps, but they keep fixed levels readable.
    """

    def __init__(self, network, weights: dict, vessel: int = 0, offset: float = 0.0, scale: float = 1.0) -> None:
        self.vessel, self.offset, self.scale = vessel, float(offset), float(scale)
        self.w = np.zeros(network.n_species)
        for name, value in weights.items():
            self.w[network.species_index(name)] = value

    def __call__(self, ens: Ensemble, indices: np.ndarray) -> np.ndarray:
        return (ens.x[indices, self.vessel, :] @ self.w + self.offset)/self.scale


class TimeLinearScore:
    """A time-aware hand-built guide: c * t + log(w . x), or plain w . x when c = 0.

    For failures that consist of staying in a state (a cell that does not
    switch, a persister that does not die), a count-only guide peaks at t = 0
    on almost every path and cannot split. The c * t term lets the value rise
    while the path stays. States with w . x <= 0 get -1e300.
    With c = 0 this is exactly ``LinearScore``.
    """

    def __init__(self, network, weights: dict, rate: float = 0.0, vessel: int = 0) -> None:
        self.linear = LinearScore(network, weights, vessel)
        self.rate = float(rate)

    def __call__(self, ens: Ensemble, indices: np.ndarray) -> np.ndarray:
        value = self.linear(ens, indices)
        if self.rate == 0.0:
            return value
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(value > 0, self.rate*ens.t[indices] + np.log(np.maximum(value, 1e-300)), -1e300)


class CommittorScore:
    def __init__(self, committor: Committor, points: int = 41) -> None:
        if points < 2:
            raise ValueError("use at least two grid points per segment")
        self.committor = committor
        self.space = committor.space
        self.grids = [committor.grid(k, points) for k in range(len(committor.timeline) + 1)]

    def __call__(self, ens: Ensemble, indices: np.ndarray) -> np.ndarray:
        indices = np.asarray(indices, dtype=np.int64)
        out = np.empty(len(indices))
        if len(indices) == 0:
            return out
        dest = self.space.destination(ens.x[indices])
        cursors = ens.cursor[indices]
        for k in np.unique(cursors):
            sel = np.flatnonzero(cursors == k)
            times, values = self.grids[k]
            t = ens.t[indices[sel]]
            if times[-1] == times[0]:
                out[sel] = values[0, dest[sel]]
                continue
            position = np.clip((t - times[0])/(times[1] - times[0]), 0, len(times) - 1)
            j = np.minimum(position.astype(np.int64), len(times) - 2)
            frac = position - j
            out[sel] = (1 - frac)*values[j, dest[sel]] + frac*values[j + 1, dest[sel]]
        return out
