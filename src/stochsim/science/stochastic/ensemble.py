"""A vectorized ensemble of sample paths: the core's whole mutable state.

Every particle carries counts for V vessels and S species, the rate condition
and volume of each vessel, its own clock, and a cursor into the procedure
timeline. Cloning a partial path is a row copy, which is what splitting and
adaptive multilevel splitting need.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Ensemble:
    x: np.ndarray          # (N, V, S) int64 molecule counts
    t: np.ndarray          # (N,) float model time
    condition: np.ndarray  # (N, V) int condition index per vessel
    volume: np.ndarray     # (N, V) float volume per vessel (rates are given at volume 1)
    cursor: np.ndarray     # (N,) int index of the next timeline event

    def __post_init__(self) -> None:
        # Copy inputs into writable, contiguous arrays. Arrays that already qualify are not copied.
        def own(value, dtype, shape=None):
            array = np.asarray(value, dtype=dtype)
            if shape is not None:
                array = array.reshape(shape)
            return np.require(array, requirements=("C", "W"))

        self.x = own(self.x, np.int64)
        if self.x.ndim != 3:
            raise ValueError("x must have shape (particles, vessels, species)")
        n, v, _ = self.x.shape
        self.t = own(self.t, float, n)
        self.condition = own(self.condition, np.int64, (n, v))
        self.volume = own(self.volume, float, (n, v))
        self.cursor = own(self.cursor, np.int64, n)
        if np.any(self.x < 0):
            raise ValueError("molecule counts must be non-negative")
        if np.any(self.volume < 0) or not np.all(np.isfinite(self.volume)):
            raise ValueError("volumes must be finite and non-negative")

    @classmethod
    def replicate(cls, x0, n: int, *, t0: float = 0.0, condition=0, volume=1.0, cursor: int = 0) -> "Ensemble":
        """N identical copies of one initial state x0 with shape (V, S) or (S,)."""
        x0 = np.asarray(x0, dtype=np.int64)
        if x0.ndim == 1:
            x0 = x0[None, :]
        v = x0.shape[0]
        return cls(np.repeat(x0[None], n, axis=0), np.full(n, t0),
                   np.broadcast_to(condition, (n, v)), np.broadcast_to(volume, (n, v)),
                   np.full(n, cursor))

    def __len__(self) -> int:
        return self.x.shape[0]

    @property
    def n_vessels(self) -> int:
        return self.x.shape[1]

    def take(self, indices) -> "Ensemble":
        """An independent copy of the selected particles (duplicates allowed)."""
        indices = np.asarray(indices, dtype=np.int64)
        return Ensemble(self.x[indices].copy(), self.t[indices].copy(),
                        self.condition[indices].copy(), self.volume[indices].copy(),
                        self.cursor[indices].copy())

    def put(self, indices, other: "Ensemble") -> None:
        """Overwrite the selected particles with ``other`` (same length)."""
        indices = np.asarray(indices, dtype=np.int64)
        if len(indices) != len(other):
            raise ValueError("index and ensemble lengths differ")
        self.x[indices] = other.x
        self.t[indices] = other.t
        self.condition[indices] = other.condition
        self.volume[indices] = other.volume
        self.cursor[indices] = other.cursor
