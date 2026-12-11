"""Mass-action reaction networks with per-condition rate constants.

A network is a plain Python object. Rates are named, and each *condition*
(for example incubator, room temperature, quenched) assigns a value to every rate name. A vessel's condition is set by scheduled
operations, so the same network evolves with different constants as a sample
moves through a procedure.

Stochastic rate constants scale with vessel volume: c = k * volume**(1 - order),
where order is the total reactant stoichiometry and k is given at volume 1.
First-order reactions are therefore volume independent. Bimolecular reactions
slow down on dilution, and zeroth-order sources scale with volume. When any rate
depends on volume, a zero-volume (empty) vessel has no reactions at all.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import factorial
from typing import Mapping

import numpy as np


@dataclass(frozen=True)
class Reaction:
    """One reaction channel: integer stoichiometry and the name of its rate."""

    name: str
    reactants: Mapping[str, int]
    products: Mapping[str, int]
    rate: str


@dataclass(frozen=True)
class Network:
    species: tuple[str, ...]
    reactions: tuple[Reaction, ...]
    conditions: Mapping[str, Mapping[str, float]]
    _compiled: dict = field(default_factory=dict, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        species = tuple(self.species)
        if len(set(species)) != len(species) or not species:
            raise ValueError("species must be a non-empty tuple of unique names")
        if not self.reactions or not self.conditions:
            raise ValueError("a network needs at least one reaction and one condition")
        index = {name: i for i, name in enumerate(species)}
        rate_names = sorted({r.rate for r in self.reactions})
        names = [r.name for r in self.reactions]
        if len(set(names)) != len(names):
            raise ValueError("reaction names must be unique")
        change = np.zeros((len(self.reactions), len(species)), dtype=np.int64)
        terms, order, scale = [], [], []
        for j, reaction in enumerate(self.reactions):
            for label, side, sign in (("reactant", reaction.reactants, -1),
                                      ("product", reaction.products, 1)):
                for name, count in side.items():
                    if name not in index:
                        raise ValueError(f"{reaction.name}: unknown {label} species {name!r}")
                    if int(count) != count or count < 1:
                        raise ValueError(f"{reaction.name}: stoichiometry must be a positive integer")
                    change[j, index[name]] += sign*int(count)
            terms.append(tuple((index[n], int(c)) for n, c in reaction.reactants.items()))
            order.append(sum(int(c) for c in reaction.reactants.values()))
            # Combinatorial propensity h(x) = prod_i C(x_i, r_i) = prod x_i^(r_i falling) / r_i!.
            scale.append(1.0/np.prod([factorial(c) for _, c in terms[-1]]) if terms[-1] else 1.0)
        rates = np.zeros((len(self.conditions), len(self.reactions)))
        for c, (condition, values) in enumerate(self.conditions.items()):
            missing = set(rate_names) - set(values)
            extra = set(values) - set(rate_names)
            if missing or extra:
                raise ValueError(f"condition {condition!r}: missing rates {sorted(missing)}, "
                                 f"unknown rates {sorted(extra)}")
            for j, reaction in enumerate(self.reactions):
                value = float(values[reaction.rate])
                if not np.isfinite(value) or value < 0:
                    raise ValueError(f"condition {condition!r}: rate {reaction.rate!r} must be finite and >= 0")
                rates[c, j] = value*scale[j]
        object.__setattr__(self, "species", species)
        self._compiled.update(
            index=index, change=change, terms=tuple(terms), order=np.array(order),
            rates=rates, condition_index={name: i for i, name in enumerate(self.conditions)},
            volume_dependent=bool(np.any(np.array(order) != 1)))

    # Read-only compiled views.
    @property
    def change(self) -> np.ndarray:
        """State change per reaction, shape (J, S)."""
        return self._compiled["change"]

    @property
    def order(self) -> np.ndarray:
        return self._compiled["order"]

    def species_index(self, name: str) -> int:
        return self._compiled["index"][name]

    def condition_index(self, name: str) -> int:
        try:
            return self._compiled["condition_index"][name]
        except KeyError:
            raise ValueError(f"unknown condition {name!r}") from None

    @property
    def n_species(self) -> int:
        return len(self.species)

    @property
    def n_reactions(self) -> int:
        return len(self.reactions)

    def propensities(self, x: np.ndarray, condition: np.ndarray, volume: np.ndarray) -> np.ndarray:
        """Propensities with shape (..., J) for counts x with shape (..., S).

        ``condition`` (integer indices) and ``volume`` broadcast against x[..., 0].
        """
        x = np.asarray(x)
        a = self._compiled["rates"][np.asarray(condition)]
        a = np.array(np.broadcast_to(a, x.shape[:-1] + a.shape[-1:]), dtype=float)
        for j, terms in enumerate(self._compiled["terms"]):
            for s, r in terms:
                count = x[..., s]
                if r == 1:
                    a[..., j] *= count
                else:
                    falling = np.ones(count.shape, dtype=float)
                    for k in range(r):
                        falling *= np.maximum(count - k, 0)
                    a[..., j] *= falling
        if self._compiled["volume_dependent"]:
            volume = np.asarray(volume, dtype=float)[..., None]
            exponent = 1 - self._compiled["order"]
            with np.errstate(divide="ignore", invalid="ignore"):
                a *= np.where(volume > 0, volume, 1.0)**exponent
            # An empty (zero-volume) vessel holds nothing that can react.
            a = np.where(volume > 0, a, 0.0)
        return a
