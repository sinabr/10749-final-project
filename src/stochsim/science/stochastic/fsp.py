"""Finite state projection (FSP): exact reference solutions of the CME.

The retained (transient) states are a box of counts, optionally filtered by a
validity rule (for example template conservation), minus an optional absorbing
target set. Probability that leaves the box goes to an *overflow* sink, whose
mass bounds the truncation error. Probability that enters the absorbing set
goes to a *target* sink. Generators are column generators: dp/dt = Q p.
"""
from __future__ import annotations

from typing import Callable, Optional, Sequence

import numpy as np
from scipy.sparse import coo_matrix, csc_matrix
from scipy.sparse.linalg import expm_multiply

from .network import Network

#: ``rule(states) -> bool mask`` for states with shape (k, V, S).
StateRule = Callable[[np.ndarray], np.ndarray]

MAX_BOX_STATES = 50_000_000


class StateSpace:
    def __init__(self, network: Network, caps, *, valid: Optional[StateRule] = None,
                 absorbing: Optional[StateRule] = None) -> None:
        caps = np.asarray(caps, dtype=np.int64)
        if caps.ndim == 1:
            caps = caps[None, :]
        if caps.shape[1] != network.n_species or np.any(caps < 0):
            raise ValueError("caps must have shape (vessels, species) with non-negative entries")
        self.network, self.caps, self.absorbing = network, caps, absorbing
        radix = (caps + 1).ravel()
        box = int(np.prod(radix, dtype=np.float64))
        if box > MAX_BOX_STATES:
            raise ValueError(f"state box has {box:.3g} points; generic FSP is infeasible here")
        self._strides = np.concatenate((np.cumprod(radix[::-1])[::-1][1:], [1])).astype(np.int64)
        grid = np.stack(np.unravel_index(np.arange(box), tuple(radix)), axis=-1).reshape(box, *caps.shape)
        is_valid = np.ones(box, dtype=bool) if valid is None else np.asarray(valid(grid), dtype=bool)
        is_absorbing = (np.zeros(box, dtype=bool) if absorbing is None
                        else np.asarray(absorbing(grid), dtype=bool))
        keep = is_valid & ~is_absorbing
        self.states = np.ascontiguousarray(grid[keep])
        self._lookup = np.full(box, -1, dtype=np.int64)
        self._lookup[np.flatnonzero(keep)] = np.arange(keep.sum())
        self._valid = valid
        # Box-tensor bookkeeping used by laboratory operations (see operations.py).
        self.box_shape = tuple(int(r) for r in radix)
        self._transient_flat = np.flatnonzero(keep)
        self._absorbing_box = is_absorbing
        self._invalid_box = ~is_valid & ~is_absorbing

    @property
    def size(self) -> int:
        """Number of transient states (sinks excluded)."""
        return len(self.states)

    @property
    def target_sink(self) -> int:
        return self.size

    @property
    def overflow_sink(self) -> int:
        return self.size + 1

    def index_of(self, x) -> np.ndarray:
        """Transient index of each state in x (shape (k, V, S)), or -1 if not retained."""
        x = np.asarray(x, dtype=np.int64).reshape(-1, *self.caps.shape)
        inside = np.all((x >= 0) & (x <= self.caps), axis=(1, 2))
        result = np.full(len(x), -1, dtype=np.int64)
        flat = x[inside].reshape(-1, self._strides.size) @ self._strides
        result[inside] = self._lookup[flat]
        return result

    def destination(self, x) -> np.ndarray:
        """Column index reached by states x: transient index, target sink or overflow sink."""
        x = np.asarray(x, dtype=np.int64).reshape(-1, *self.caps.shape)
        dest = self.index_of(x)
        if self.absorbing is not None:
            dest[np.asarray(self.absorbing(x), dtype=bool)] = self.target_sink
        dest[dest < 0] = self.overflow_sink
        return dest

    # Box tensors: one axis per (vessel, species), covering every count up to its cap.
    def axis(self, vessel: int, species: int) -> int:
        if not (0 <= vessel < self.caps.shape[0] and 0 <= species < self.caps.shape[1]):
            raise ValueError("vessel or species index outside the state space")
        return vessel*self.caps.shape[1] + species

    def to_box(self, p: np.ndarray) -> np.ndarray:
        """Scatter transient probability mass into a box tensor (sinks excluded)."""
        flat = np.zeros(int(np.prod(self.box_shape)))
        flat[self._transient_flat] = p[:self.size]
        return flat.reshape(self.box_shape)

    def from_box(self, tensor: np.ndarray, p_before: np.ndarray, *, overflow: float = 0.0,
                 target: float = 0.0, tolerance: float = 1e-12) -> np.ndarray:
        """Gather a box tensor back into a probability vector.

        Mass on absorbing box points moves to the target sink. Mass on invalid
        points means an operation left the declared valid set: the state space
        is misconfigured, so this raises instead of hiding it as truncation.
        """
        flat = tensor.ravel()
        invalid = float(flat[self._invalid_box].sum())
        if invalid > tolerance:
            raise ValueError(f"an operation moved {invalid:.3g} probability outside the valid "
                             "states; widen the state-space validity rule")
        p = np.empty(self.size + 2)
        p[:self.size] = flat[self._transient_flat]
        p[self.target_sink] = p_before[self.target_sink] + target + float(flat[self._absorbing_box].sum())
        p[self.overflow_sink] = p_before[self.overflow_sink] + overflow
        return p

    def values_to_box(self, q: np.ndarray) -> np.ndarray:
        """Scatter committor values into a box tensor. Absorbing points take the target value."""
        flat = np.zeros(int(np.prod(self.box_shape)))
        flat[self._transient_flat] = q[:self.size]
        flat[self._absorbing_box] = q[self.target_sink]
        return flat.reshape(self.box_shape)

    def values_from_box(self, tensor: np.ndarray, q_after: np.ndarray) -> np.ndarray:
        q = q_after.copy()
        q[:self.size] = tensor.ravel()[self._transient_flat]
        return q

    def point_mass(self, x0) -> np.ndarray:
        p = np.zeros(self.size + 2)
        p[self.destination(np.asarray(x0)[None])[0]] = 1.0
        return p

    def generator(self, condition: Sequence, volume=1.0) -> csc_matrix:
        """Column generator for fixed per-vessel conditions and volumes."""
        network, states = self.network, self.states
        v_count = self.caps.shape[0]
        condition = [network.condition_index(c) if isinstance(c, str) else int(c)
                     for c in np.broadcast_to(np.asarray(condition, dtype=object), (v_count,))]
        volume = np.broadcast_to(np.asarray(volume, dtype=float), (v_count,))
        n = self.size
        rows, cols, values = [], [], []
        source = np.arange(n)
        outflow = np.zeros(n)
        for v in range(v_count):
            a = network.propensities(states[:, v], np.int64(condition[v]), volume[v])
            for j in range(network.n_reactions):
                fires = a[:, j] > 0
                if not fires.any():
                    continue
                dest_states = states[fires].copy()
                dest_states[:, v] += network.change[j]
                rows.append(self.destination(dest_states))
                cols.append(source[fires])
                values.append(a[fires, j])
                outflow[fires] += a[fires, j]
        rows.append(source); cols.append(source); values.append(-outflow)
        q = coo_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
                       shape=(n + 2, n + 2))
        return q.tocsc()


def evolve(q: csc_matrix, p: np.ndarray, duration: float) -> np.ndarray:
    """Forward solution p(t + duration) = exp(Q duration) p(t)."""
    if duration < 0:
        raise ValueError("duration must be non-negative")
    return p.copy() if duration == 0 else expm_multiply(q*duration, p)


def summarize(space: StateSpace, p: np.ndarray) -> dict:
    return {"probability": float(p[space.target_sink]), "overflow": float(p[space.overflow_sink]),
            "mass_error": float(abs(p.sum() - 1.0)), "states": space.size}
