"""Genetic toggle switch with an inducer pulse (the genetic switch).

The exclusive switch of Warren and ten Wolde with monomer repressors and
mass-action kinetics. Genes A and B share one operator (free O, A-bound OA, B-bound OB).
A bound repressor blocks the other gene and is protected from decay.
Cells start A-high. An inducer pulse from ``pulse_at`` to ``pulse_end`` flips them
to B, and the cell is read at ``read_at``. The rare failure is a cell that has not
switched (B at or below ``threshold``). Without a pulse, the failure is a spontaneous flip
(B at or above ``threshold``).
Rates are per minute and illustrative. The pulse length sets the rarity: exact FSP
at cap 88 (about 2.4e4 states) gives about 4e-3, 2e-4 and 5e-5 for 10, 40 and 60 min.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Optional

import numpy as np

from .fsp import StateSpace
from .network import Network, Reaction
from .operations import Read, SetCondition
from .timeline import Event, Timeline

_BASE = {"make": 4.0, "decay": 0.1, "bind_a": 5.0, "unbind_a": 0.001, "bind_b": 5.0, "unbind_b": 0.001}
TOGGLE_RATES = {
    "base": _BASE,
    # The inducer sequesters A: it barely binds the operator and is released fast.
    "induced": dict(_BASE, bind_a=0.005, unbind_a=1.0),
}
TOGGLE_SPECIES = ("A", "B", "O", "OA", "OB")


def toggle_network(rates: Optional[Mapping[str, Mapping[str, float]]] = None) -> Network:
    rates = TOGGLE_RATES if rates is None else rates
    return Network(TOGGLE_SPECIES, (
        Reaction("make_A_free", {"O": 1}, {"O": 1, "A": 1}, "make"),
        Reaction("make_A_own", {"OA": 1}, {"OA": 1, "A": 1}, "make"),
        Reaction("make_B_free", {"O": 1}, {"O": 1, "B": 1}, "make"),
        Reaction("make_B_own", {"OB": 1}, {"OB": 1, "B": 1}, "make"),
        Reaction("decay_A", {"A": 1}, {}, "decay"),
        Reaction("decay_B", {"B": 1}, {}, "decay"),
        Reaction("bind_A", {"O": 1, "A": 1}, {"OA": 1}, "bind_a"),
        Reaction("unbind_A", {"OA": 1}, {"O": 1, "A": 1}, "unbind_a"),
        Reaction("bind_B", {"O": 1, "B": 1}, {"OB": 1}, "bind_b"),
        Reaction("unbind_B", {"OB": 1}, {"O": 1, "B": 1}, "unbind_b"),
    ), {name: dict(values) for name, values in rates.items()})


def one_operator(states: np.ndarray) -> np.ndarray:
    return states[:, 0, 2] + states[:, 0, 3] + states[:, 0, 4] == 1


@dataclass(frozen=True)
class ToggleProtocol:
    """Times in minutes from the start of the protocol."""

    read_at: float
    threshold: int
    pulse_at: Optional[float] = None
    pulse_end: Optional[float] = None
    rates: Mapping[str, Mapping[str, float]] = field(default_factory=lambda: TOGGLE_RATES)

    def __post_init__(self) -> None:
        if (self.pulse_at is None) != (self.pulse_end is None):
            raise ValueError("give both pulse_at and pulse_end, or neither")
        if self.pulse_at is not None and not 0 <= self.pulse_at <= self.pulse_end <= self.read_at:
            raise ValueError("times must satisfy 0 <= pulse_at <= pulse_end <= read_at")
        if self.threshold < 0 or self.read_at < 0:
            raise ValueError("threshold and read_at must be non-negative")

    @property
    def pulsed(self) -> bool:
        return self.pulse_at is not None

    @property
    def network(self) -> Network:
        return toggle_network(self.rates)

    def initial_state(self) -> np.ndarray:
        base = self.rates["base"]
        a_high = int(round(base["make"]/base["decay"]))
        return np.array([[a_high, 0, 0, 1, 0]], dtype=np.int64)

    def timeline(self) -> Timeline:
        events = []
        if self.pulsed:
            events += [Event(self.pulse_at, SetCondition(0, "induced")), Event(self.pulse_end, SetCondition(0, "base"))]
        # Pulsed: failure = the switch to B did not happen. Unpulsed: failure = a spontaneous flip.
        events.append(Event(self.read_at, Read(0, "B", threshold=self.threshold, above=not self.pulsed)))
        return Timeline(tuple(events), self.read_at)

    def space(self, cap: int = 88) -> StateSpace:
        return StateSpace(self.network, [[cap, cap, 1, 1, 1]], valid=one_operator)

    def hand_score_weights(self) -> dict[str, float]:
        """The classical order parameter, oriented toward failure: A - B if pulsed, else B - A."""
        return {"A": 1.0, "B": -1.0} if self.pulsed else {"A": -1.0, "B": 1.0}
