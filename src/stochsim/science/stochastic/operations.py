"""Laboratory operations as Markov kernels on sample state.

Each operation has two implementations that must agree. ``apply`` samples its effect on an ensemble of
particles (used by simulation-based estimators). ``forward``/``backward`` apply its exact linear map to an
FSP probability vector or, transposed, to a committor vector. Configuration changes (rate condition,
volume) are handled by ``configure``, shared by both sides.

Counts move only by binomial thinning, so transfers conserve molecules. Mass pushed beyond a state-space
cap goes to the FSP overflow sink. In the backward direction it takes the caller's ``outside`` value
(0 gives a lower bound on the committor, 1 an upper bound).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
from scipy.stats import binom, poisson

from .ensemble import Ensemble
from .fsp import StateSpace
from .network import Network


# Box-tensor primitives

def _axis_forward(tensor: np.ndarray, axis: int, matrix: np.ndarray) -> tuple[np.ndarray, float]:
    """new[y] = sum_x matrix[y, x] tensor[x] along ``axis``. Lost column mass overflows."""
    total = tensor.sum()
    result = np.moveaxis(np.tensordot(matrix, tensor, axes=([1], [axis])), 0, axis)
    return result, float(total - result.sum())


def _axis_backward(values: np.ndarray, axis: int, matrix: np.ndarray, outside: float) -> np.ndarray:
    """Adjoint of ``_axis_forward``: new[x] = sum_y matrix[y, x] values[y] + defect[x] * outside."""
    result = np.moveaxis(np.tensordot(matrix.T, values, axes=([1], [axis])), 0, axis)
    defect = 1.0 - matrix.sum(axis=0)
    shape = [1]*values.ndim
    shape[axis] = -1
    return result + np.clip(defect, 0.0, None).reshape(shape)*outside


def _binomial_matrix(cap: int, keep: float) -> np.ndarray:
    """matrix[k, x] = P(Binomial(x, keep) = k) for 0 <= k, x <= cap."""
    x = np.arange(cap + 1)
    return binom.pmf(x[:, None], x[None, :], keep)


def _at(ndim: int, a: int, a_index, b: int, b_index) -> tuple:
    """Index tuple selecting ``a_index`` on axis a and ``b_index`` on axis b."""
    index = [slice(None)]*ndim
    index[a], index[b] = a_index, b_index
    return tuple(index)


def _transfer_forward(tensor: np.ndarray, a: int, b: int, fraction: float) -> tuple[np.ndarray, float]:
    """Move Binomial(x_a, fraction) units from axis a to axis b. Lost units overflow."""
    cap_a, cap_b, n = tensor.shape[a] - 1, tensor.shape[b] - 1, tensor.ndim
    result = np.zeros_like(tensor)
    overflow = 0.0
    for x in range(cap_a + 1):
        weights = binom.pmf(np.arange(x + 1), x, fraction)
        for k in np.flatnonzero(weights):
            w = weights[k]
            kept = cap_b + 1 - k  # destination counts that stay within the cap
            if kept > 0:
                result[_at(n, a, x - k, b, slice(k, None))] += w*tensor[_at(n, a, x, b, slice(0, kept))]
            overflow += w*float(tensor[_at(n, a, x, b, slice(max(kept, 0), None))].sum())
    return result, overflow


def _transfer_backward(values: np.ndarray, a: int, b: int, fraction: float, outside: float) -> np.ndarray:
    """Adjoint of ``_transfer_forward``."""
    cap_a, cap_b, n = values.shape[a] - 1, values.shape[b] - 1, values.ndim
    result = np.zeros_like(values)
    for x in range(cap_a + 1):
        weights = binom.pmf(np.arange(x + 1), x, fraction)
        for k in np.flatnonzero(weights):
            w = weights[k]
            kept = cap_b + 1 - k
            if kept > 0:
                result[_at(n, a, x, b, slice(0, kept))] += w*values[_at(n, a, x - k, b, slice(k, None))]
            result[_at(n, a, x, b, slice(max(kept, 0), None))] += w*outside
    return result


# Operations

class Operation:
    """Base class: no change to counts or configuration."""

    def configure(self, network: Network, condition: np.ndarray, volume: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """New (condition, volume) arrays. The last axis indexes vessels."""
        return condition, volume

    def sample(self, network: Network, x: np.ndarray, rng: np.random.Generator) -> Optional[np.ndarray]:
        """Change counts x (shape (k, V, S)) in place. Return an absorbed mask or None."""
        return None

    def forward_box(self, space: StateSpace, tensor: np.ndarray) -> tuple[np.ndarray, float, float]:
        """Exact map on a probability box tensor: (tensor, overflow mass, target mass)."""
        return tensor, 0.0, 0.0

    def backward_box(self, space: StateSpace, values: np.ndarray, outside: float) -> np.ndarray:
        """Exact adjoint map on a value (committor) box tensor."""
        return values

    # Shared drivers
    def apply(self, network: Network, ensemble: Ensemble, indices, rng: np.random.Generator) -> np.ndarray:
        """Apply in place to the listed particles. Return their absorbed mask."""
        indices = np.asarray(indices, dtype=np.int64)
        x = ensemble.x[indices]
        absorbed = self.sample(network, x, rng)
        ensemble.x[indices] = x
        condition, volume = self.configure(network, ensemble.condition[indices].copy(),
                                           ensemble.volume[indices].copy())
        ensemble.condition[indices], ensemble.volume[indices] = condition, volume
        if np.any(ensemble.volume[indices] < 0):
            raise ValueError(f"{self!r} made a volume negative")
        return np.zeros(len(indices), dtype=bool) if absorbed is None else absorbed

    def forward(self, space: StateSpace, p: np.ndarray) -> np.ndarray:
        tensor, overflow, target = self.forward_box(space, space.to_box(p))
        return space.from_box(tensor, p, overflow=overflow, target=target)

    def backward(self, space: StateSpace, q: np.ndarray, outside: float) -> np.ndarray:
        return space.values_from_box(self.backward_box(space, space.values_to_box(q), outside), q)


@dataclass(frozen=True)
class Add(Operation):
    """Add ``count`` molecules, or Poisson(``mean``) molecules, of one species."""

    vessel: int
    species: str
    count: int = 0
    mean: Optional[float] = None
    volume: float = 0.0

    def __post_init__(self) -> None:
        if self.mean is not None and self.count != 0:
            raise ValueError("give either count or mean, not both")
        if self.count < 0 or (self.mean is not None and self.mean < 0) or self.volume < 0:
            raise ValueError("count, mean and volume must be non-negative")

    def _matrix(self, cap: int) -> np.ndarray:
        x = np.arange(cap + 1)
        jump = x[:, None] - x[None, :]
        if self.mean is None:
            return (jump == self.count).astype(float)
        return np.where(jump >= 0, poisson.pmf(np.maximum(jump, 0), self.mean), 0.0)

    def configure(self, network, condition, volume):
        volume = volume.copy()
        volume[..., self.vessel] += self.volume
        return condition, volume

    def sample(self, network, x, rng):
        s = network.species_index(self.species)
        x[:, self.vessel, s] += self.count if self.mean is None else rng.poisson(self.mean, len(x))
        return None

    def forward_box(self, space, tensor):
        axis = space.axis(self.vessel, space.network.species_index(self.species))
        result, overflow = _axis_forward(tensor, axis, self._matrix(space.box_shape[axis] - 1))
        return result, overflow, 0.0

    def backward_box(self, space, values, outside):
        axis = space.axis(self.vessel, space.network.species_index(self.species))
        return _axis_backward(values, axis, self._matrix(space.box_shape[axis] - 1), outside)


@dataclass(frozen=True)
class Thin(Operation):
    """Keep each molecule (or cell) of a vessel independently with probability ``keep``.

    Models removing part of a sample (wash, dilution, plating a fraction) and
    is the exact single-well marginal of aliquoting a source into several
    wells. With ``species`` set, only those species are thinned, e.g. cell
    division partitioning mRNA and protein but not the gene. The volume then
    stays unchanged.
    """

    vessel: int
    keep: float
    species: Optional[tuple[str, ...]] = None

    def __post_init__(self) -> None:
        if not 0 <= self.keep <= 1:
            raise ValueError("keep must lie in [0, 1]")
        if self.species is not None:
            object.__setattr__(self, "species", tuple(self.species))

    def _indices(self, network: Network) -> list[int]:
        if self.species is None:
            return list(range(network.n_species))
        return [network.species_index(name) for name in self.species]

    def configure(self, network, condition, volume):
        if self.species is not None:
            return condition, volume
        volume = volume.copy()
        volume[..., self.vessel] *= self.keep
        return condition, volume

    def sample(self, network, x, rng):
        idx = self._indices(network)
        x[:, self.vessel, idx] = rng.binomial(x[:, self.vessel, idx], self.keep)
        return None

    def forward_box(self, space, tensor):
        overflow = 0.0
        for s in self._indices(space.network):
            axis = space.axis(self.vessel, s)
            tensor, lost = _axis_forward(tensor, axis, _binomial_matrix(space.box_shape[axis] - 1, self.keep))
            overflow += lost
        return tensor, overflow, 0.0

    def backward_box(self, space, values, outside):
        for s in reversed(self._indices(space.network)):
            axis = space.axis(self.vessel, s)
            values = _axis_backward(values, axis, _binomial_matrix(space.box_shape[axis] - 1, self.keep), outside)
        return values


@dataclass(frozen=True)
class Convert(Operation):
    """Each unit of ``source`` in a vessel becomes ``target`` with probability ``fraction``.

    A binomial switch of type within one vessel, e.g. a stationary-phase
    inoculum in which each cell is independently a persister.
    """

    vessel: int
    source: str
    target: str
    fraction: float

    def __post_init__(self) -> None:
        if not 0 <= self.fraction <= 1 or self.source == self.target:
            raise ValueError("fraction must lie in [0, 1] and source must differ from target")

    def sample(self, network, x, rng):
        a, b = network.species_index(self.source), network.species_index(self.target)
        moved = rng.binomial(x[:, self.vessel, a], self.fraction)
        x[:, self.vessel, a] -= moved
        x[:, self.vessel, b] += moved
        return None

    def _axes(self, space):
        net = space.network
        return (space.axis(self.vessel, net.species_index(self.source)),
                space.axis(self.vessel, net.species_index(self.target)))

    def forward_box(self, space, tensor):
        tensor, overflow = _transfer_forward(tensor, *self._axes(space), self.fraction)
        return tensor, overflow, 0.0

    def backward_box(self, space, values, outside):
        return _transfer_backward(values, *self._axes(space), self.fraction, outside)


@dataclass(frozen=True)
class Transfer(Operation):
    """Move a ``fraction`` of vessel ``source`` (volume and molecules) into ``target``."""

    source: int
    target: int
    fraction: float

    def __post_init__(self) -> None:
        if not 0 <= self.fraction <= 1 or self.source == self.target:
            raise ValueError("fraction must lie in [0, 1] and source must differ from target")

    def configure(self, network, condition, volume):
        volume = volume.copy()
        moved = volume[..., self.source]*self.fraction
        volume[..., self.source] -= moved
        volume[..., self.target] += moved
        return condition, volume

    def sample(self, network, x, rng):
        moved = rng.binomial(x[:, self.source, :], self.fraction)
        x[:, self.source, :] -= moved
        x[:, self.target, :] += moved
        return None

    def forward_box(self, space, tensor):
        overflow = 0.0
        for s in range(space.network.n_species):
            tensor, lost = _transfer_forward(tensor, space.axis(self.source, s), space.axis(self.target, s),
                                             self.fraction)
            overflow += lost
        return tensor, overflow, 0.0

    def backward_box(self, space, values, outside):
        for s in reversed(range(space.network.n_species)):
            values = _transfer_backward(values, space.axis(self.source, s), space.axis(self.target, s),
                                        self.fraction, outside)
        return values


@dataclass(frozen=True)
class Aliquot(Operation):
    """Split ``fractions`` of a source among several targets (multinomial).

    Implemented as sequential binomial transfers with conditional fractions,
    which has exactly the multinomial distribution.
    """

    source: int
    targets: Sequence[int]
    fractions: Sequence[float]

    def __post_init__(self) -> None:
        fractions = np.asarray(self.fractions, dtype=float)
        if len(self.targets) != len(fractions) or len(fractions) == 0:
            raise ValueError("give one fraction per target")
        if np.any(fractions < 0) or fractions.sum() > 1 + 1e-12:
            raise ValueError("fractions must be non-negative and sum to at most one")
        object.__setattr__(self, "targets", tuple(int(t) for t in self.targets))
        object.__setattr__(self, "fractions", tuple(float(f) for f in fractions))

    @property
    def steps(self) -> tuple[Transfer, ...]:
        remaining, steps = 1.0, []
        for target, fraction in zip(self.targets, self.fractions):
            conditional = 0.0 if remaining <= 0 else min(fraction/remaining, 1.0)
            steps.append(Transfer(self.source, target, conditional))
            remaining -= fraction
        return tuple(steps)

    def configure(self, network, condition, volume):
        for step in self.steps:
            condition, volume = step.configure(network, condition, volume)
        return condition, volume

    def sample(self, network, x, rng):
        for step in self.steps:
            step.sample(network, x, rng)
        return None

    def forward_box(self, space, tensor):
        overflow = 0.0
        for step in self.steps:
            tensor, lost, _ = step.forward_box(space, tensor)
            overflow += lost
        return tensor, overflow, 0.0

    def backward_box(self, space, values, outside):
        for step in reversed(self.steps):
            values = step.backward_box(space, values, outside)
        return values


@dataclass(frozen=True)
class Dilute(Operation):
    """Multiply a vessel's volume by ``factor`` (adding buffer). Counts are unchanged."""

    vessel: int
    factor: float

    def __post_init__(self) -> None:
        if not self.factor > 0:
            raise ValueError("factor must be positive")

    def configure(self, network, condition, volume):
        volume = volume.copy()
        volume[..., self.vessel] *= self.factor
        return condition, volume


@dataclass(frozen=True)
class Checkpoint(Operation):
    """No change at all: a fixed time at which splitting re-evaluates every guide.

        A time-dependent guide can rise between reactions, so without checkpoints the rise is only seen at the
        next reaction. A checkpoint is a deterministic time, so a level crossing found there is still a stopping
        time and splitting stays unbiased.
    """

    vessel: int = 0


@dataclass(frozen=True)
class SetCondition(Operation):
    """Switch a vessel's rate regime, e.g. incubator, room temperature, quenched."""

    vessel: int
    condition: str

    def configure(self, network, condition, volume):
        condition = condition.copy()
        condition[..., self.vessel] = network.condition_index(self.condition)
        return condition, volume


@dataclass(frozen=True)
class Read(Operation):
    """Measure species in one vessel, optionally as a QC check that ends the path.

    ``species`` is one name or a tuple of names whose counts are summed (e.g.
    all cell types: "at least one viable cell"). With ``threshold`` set, a
    reading ``>= threshold`` (``above=True``) or ``<= threshold``
    (``above=False``) is the target event: the particle is absorbed (FSP: its
    mass moves to the target sink). Reading never changes counts. An ideal
    count measurement is assumed.
    """

    vessel: int
    species: object
    threshold: Optional[int] = None
    above: bool = True

    def __post_init__(self) -> None:
        names = (self.species,) if isinstance(self.species, str) else tuple(self.species)
        if not names:
            raise ValueError("read at least one species")
        object.__setattr__(self, "species", names[0] if len(names) == 1 else names)

    @property
    def names(self) -> tuple[str, ...]:
        return (self.species,) if isinstance(self.species, str) else tuple(self.species)

    def _meets(self, counts: np.ndarray) -> np.ndarray:
        return counts >= self.threshold if self.above else counts <= self.threshold

    def sample(self, network, x, rng):
        if self.threshold is None:
            return None
        idx = [network.species_index(name) for name in self.names]
        return self._meets(x[:, self.vessel, idx].sum(axis=1))

    def _mask(self, space: StateSpace) -> np.ndarray:
        total = np.zeros((1,)*len(space.box_shape), dtype=np.int64)
        for name in self.names:
            axis = space.axis(self.vessel, space.network.species_index(name))
            shape = [1]*len(space.box_shape)
            shape[axis] = -1
            total = total + np.arange(space.box_shape[axis]).reshape(shape)
        return np.broadcast_to(self._meets(total), space.box_shape)

    def forward_box(self, space, tensor):
        if self.threshold is None:
            return tensor, 0.0, 0.0
        mask = self._mask(space)
        absorbed = float(tensor[mask].sum())
        tensor = np.where(mask, 0.0, tensor)
        return tensor, 0.0, absorbed

    def backward_box(self, space, values, outside):
        # Assumes the target value is 1: the QC event has then happened.
        return values if self.threshold is None else np.where(self._mask(space), 1.0, values)
