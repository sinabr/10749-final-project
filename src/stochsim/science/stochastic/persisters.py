"""Persister survival under a scheduled antibiotic exposure (the antibiotic system).

Two cell types in one well: normal cells (N) divide and are killed quickly by
the drug. Persisters (P) are dormant, die slowly and switch back to normal.
This is the two-state model of Balaban et al. (2004). A protocol is: dispense
an inoculum (each cell is a persister with probability ``persister_fraction``),
grow until the drug is added, expose, wash, plate. Failure is at least one
viable cell plated, which would grow into a colony.

Rates are per hour. ``BALABAN_RATES`` are illustrative defaults of the orders of
magnitude reported in that literature: killing times of about 25 min (normal)
and 6 h (persister) under ampicillin, persister exit b of about 0.07 per hour,
a 30 min doubling time. Cells act independently, so the exact committor is
available at any inoculum size (``branching.py``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping, Optional

import numpy as np

from .branching import BranchingReference
from .fsp import StateSpace
from .network import Network, Reaction
from .operations import Add, Convert, Read, SetCondition, Thin
from .timeline import Event, Timeline

_GROWTH = {"divide_n": math.log(2)/0.5, "die_n": 0.0, "divide_p": 0.0, "die_p": 0.0,
           "to_persister": 1e-6, "to_normal": 0.07}
BALABAN_RATES = {
    "growth": _GROWTH,
    "drug": dict(_GROWTH, divide_n=0.0, die_n=60/25, die_p=1/6),
}


def persister_network(rates: Optional[Mapping[str, Mapping[str, float]]] = None) -> Network:
    rates = BALABAN_RATES if rates is None else rates
    return Network(("N", "P"), (
        Reaction("divide_n", {"N": 1}, {"N": 2}, "divide_n"),
        Reaction("die_n", {"N": 1}, {}, "die_n"),
        Reaction("divide_p", {"P": 1}, {"P": 2}, "divide_p"),
        Reaction("die_p", {"P": 1}, {}, "die_p"),
        Reaction("to_persister", {"N": 1}, {"P": 1}, "to_persister"),
        Reaction("to_normal", {"P": 1}, {"N": 1}, "to_normal"),
    ), {name: dict(values) for name, values in rates.items()})


@dataclass(frozen=True)
class PersisterProtocol:
    """One well's protocol, in hours from dispensing."""

    drug_at: float
    wash_at: float
    plate_at: float
    inoculum: int = 0
    inoculum_mean: Optional[float] = None
    persister_fraction: float = 1e-5
    wash_keep: float = 1.0
    plate_fraction: float = 1.0
    rates: Mapping[str, Mapping[str, float]] = field(default_factory=lambda: BALABAN_RATES)

    def __post_init__(self) -> None:
        if not 0 <= self.drug_at <= self.wash_at <= self.plate_at:
            raise ValueError("times must satisfy 0 <= drug_at <= wash_at <= plate_at")
        if (self.inoculum_mean is None) == (self.inoculum == 0) and self.inoculum_mean is None:
            raise ValueError("give a fixed inoculum or a Poisson inoculum mean")
        if self.inoculum_mean is not None and (self.inoculum != 0 or self.inoculum_mean < 0):
            raise ValueError("give either inoculum or inoculum_mean, not both")
        for name in ("persister_fraction", "wash_keep", "plate_fraction"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must lie in [0, 1]")

    @property
    def network(self) -> Network:
        return persister_network(self.rates)

    def initial_state(self) -> np.ndarray:
        return np.array([[self.inoculum, 0]], dtype=np.int64)

    def timeline(self) -> Timeline:
        events = []
        if self.inoculum_mean is not None:
            events.append(Event(0.0, Add(0, "N", mean=self.inoculum_mean)))
        events += [
            Event(0.0, Convert(0, "N", "P", self.persister_fraction)),
            Event(self.drug_at, SetCondition(0, "drug")),
            Event(self.wash_at, SetCondition(0, "growth")),
            Event(self.wash_at, Thin(0, self.wash_keep)),
            Event(self.plate_at, Thin(0, self.plate_fraction)),
            Event(self.plate_at, Read(0, ("N", "P"), threshold=1)),
        ]
        return Timeline(tuple(events), self.plate_at)

    def reference(self, rtol: float = 1e-12) -> BranchingReference:
        """Exact committor at any population size (also usable as the exact guide)."""
        return BranchingReference(self.network, self.timeline(), condition="growth", rtol=rtol)

    def probability(self) -> float:
        return self.reference().probability(self.initial_state()[0])

    def space(self, *, n_cap: int, p_cap: int) -> StateSpace:
        """Finite state projection (FSP) space for small inocula, used to check the branching reference."""
        return StateSpace(self.network, [[n_cap, p_cap]])
