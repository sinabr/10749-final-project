"""Plate cell-free expression assay: a multi-vessel test model.

A master mix (vessel 0) is split at time 0 into wells 1..W by a multinomial
with probabilities ``fill``. Wells wait, incubate and are read at ``read_times``.
The target event is a QC failure: some well's reading is at or above
``threshold`` (or at or below it when ``above=False``).

The exact reference uses that wells are independent given their template
counts: P(no failure) = E[prod_w (1 - p_w(N_w))]. Each p_w comes from a
single-well backward FSP solve and the expectation is computed by dynamic
programming. Rates are synthetic and in model time units.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Optional, Sequence

import numpy as np
from scipy.sparse.linalg import expm_multiply
from scipy.stats import binom, poisson

from .fsp import StateSpace
from .models import DEFAULT_RATES, telegraph
from .network import Network
from .operations import Add, Aliquot, Read, SetCondition
from .timeline import Event, Timeline, backward

AFTER_INCUBATION = ("room", "quenched")


def plate_conditions(rates: Mapping[str, float] = DEFAULT_RATES, room_factor: float = 0.25) -> dict:
    """Rate regimes: incubator, room temperature, quenched (no expression), frozen (inert)."""
    if not 0 <= room_factor:
        raise ValueError("room_factor must be non-negative")
    rates = dict(rates)
    return {"incubate": rates,
            "room": {k: v*room_factor for k, v in rates.items()},
            "quenched": dict(rates, transcription=0.0, translation=0.0),
            "frozen": {k: 0.0 for k in rates}}


@dataclass(frozen=True)
class PlateAssay:
    read_times: Sequence[float]
    incubation: float
    threshold: int
    above: bool = True
    templates: int = 0
    template_mean: Optional[float] = None
    fill: Optional[Sequence[float]] = None
    after_incubation: str = "room"
    rates: Mapping[str, float] = field(default_factory=lambda: dict(DEFAULT_RATES))
    room_factor: float = 0.25
    incubation_start: float = 0.0

    def __post_init__(self) -> None:
        reads = tuple(float(t) for t in self.read_times)
        if not reads:
            raise ValueError("a plate needs at least one well")
        if not 0 <= self.incubation_start <= self.incubation:
            raise ValueError("incubation must start at or after the split and before it ends")
        if min(reads) < self.incubation:
            raise ValueError("wells are read after incubation ends")
        if self.template_mean is None:
            if self.templates < 1:
                raise ValueError("give a positive fixed template count or a Poisson template mean")
        elif self.templates != 0 or self.template_mean < 0:
            raise ValueError("give either templates or a non-negative template_mean, not both")
        fill = (1.0/len(reads),)*len(reads) if self.fill is None else tuple(float(f) for f in self.fill)
        if len(fill) != len(reads) or min(fill) < 0 or sum(fill) > 1 + 1e-12:
            raise ValueError("give one non-negative fill fraction per well, summing to at most one")
        if self.after_incubation not in AFTER_INCUBATION:
            raise ValueError(f"after_incubation must be one of {AFTER_INCUBATION}")
        if self.threshold < 0:
            raise ValueError("threshold must be non-negative")
        object.__setattr__(self, "read_times", reads)
        object.__setattr__(self, "fill", fill)
        object.__setattr__(self, "rates", dict(self.rates))

    # --- Model --------------------------------------------------------------------
    @property
    def wells(self) -> int:
        return len(self.read_times)

    @property
    def n_vessels(self) -> int:
        return self.wells + 1

    @property
    def network(self) -> Network:
        return telegraph(plate_conditions(self.rates, self.room_factor))

    def initial_state(self) -> np.ndarray:
        """Counts with shape (vessels, species): templates in the master mix, all off."""
        x = np.zeros((self.n_vessels, 4), dtype=np.int64)
        x[0, 0] = self.templates
        return x

    def initial_volume(self) -> list[float]:
        return [1.0] + [0.0]*self.wells

    def _qc(self, vessel: int) -> Read:
        return Read(vessel, "P", threshold=self.threshold, above=self.above)

    def timeline(self) -> Timeline:
        """The full plate procedure (vessel 0 = master mix, vessel w+1 = well w)."""
        events = []
        if self.template_mean is not None:
            events.append(Event(0.0, Add(0, "G_off", mean=self.template_mean)))
        wells = tuple(range(1, self.n_vessels))
        events += [Event(0.0, Aliquot(0, wells, self.fill)), Event(0.0, SetCondition(0, "frozen"))]
        if self.incubation_start > 0:
            events += [Event(0.0, SetCondition(w, "room")) for w in wells]
            events += [Event(self.incubation_start, SetCondition(w, "incubate")) for w in wells]
        events += [Event(self.incubation, SetCondition(w, self.after_incubation)) for w in wells]
        reads = sorted(range(self.wells), key=lambda w: self.read_times[w])
        events += [Event(self.read_times[w], self._qc(w + 1)) for w in reads]
        events.sort(key=lambda e: e.time)  # stable: same-time events keep this order
        return Timeline(tuple(events), max(self.read_times))

    def well_timeline(self, well: int) -> Timeline:
        """One well on its own (single vessel), from the split at time 0 to its read."""
        events = []
        if self.incubation_start > 0:
            events += [Event(0.0, SetCondition(0, "room")), Event(self.incubation_start, SetCondition(0, "incubate"))]
        events += [Event(self.incubation, SetCondition(0, self.after_incubation)),
                   Event(self.read_times[well], Read(0, "P", threshold=self.threshold, above=self.above))]
        return Timeline(tuple(events), self.read_times[well])

    # --- Exact references ---------------------------------------------------------------
    def generic_space(self, *, max_templates: int, mrna_cap: int, protein_cap: int) -> StateSpace:
        """Generic FSP space over all vessels. Feasible only for a few wells and small caps."""
        n = max_templates
        caps = [[n, 0, 0, 0]] + [[n, n, mrna_cap, protein_cap]]*self.wells
        return StateSpace(self.network, caps, valid=lambda s: (s[:, :, 0] + s[:, :, 1]).sum(axis=1) <= n)

    def well_failure(self, well: int, *, max_templates: int, mrna_cap: int,
                     protein_cap: int) -> tuple[np.ndarray, np.ndarray]:
        """Bounds on p_w(m) for m = 0..max_templates (one backward FSP solve each bound)."""
        n = max_templates
        space = StateSpace(self.network, [n, n, mrna_cap, protein_cap],
                           valid=lambda s: s[:, 0, 0] + s[:, 0, 1] <= n)
        starts = np.zeros((n + 1, 1, 4), dtype=np.int64)
        starts[:, 0, 0] = np.arange(n + 1)
        index = space.destination(starts)
        bounds = []
        for outside in (0.0, 1.0):
            q = backward(space, self.well_timeline(well), condition="incubate", outside=outside).initial
            bounds.append(q[index])
        return bounds[0], bounds[1]

    def all_well_failures(self, *, max_templates: int, mrna_cap: int,
                          protein_cap: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """``well_failure`` for every well at once, sharing work across wells.

        The wait after incubation is solved backward once through the sorted
        read times. The incubation is solved forward from the n+1 possible
        starting loads, and p_w(m) = <P(state at incubation end | load m), q_w>.
        """
        n = max_templates
        space = StateSpace(self.network, [n, n, mrna_cap, protein_cap],
                           valid=lambda s: s[:, 0, 0] + s[:, 0, 1] <= n)
        read = Read(0, "P", threshold=self.threshold, above=self.above)
        wait = space.generator([self.after_incubation]).T.tocsr()
        incubate = space.generator(["incubate"])
        terminal = []
        for outside in (0.0, 1.0):
            q = np.zeros(space.size + 2)
            q[space.target_sink], q[space.overflow_sink] = 1.0, outside
            terminal.append(read.backward(space, q, outside))
        order = np.argsort(self.read_times, kind="stable")
        at_incubation_end = np.empty((space.size + 2, 2*self.wells))
        current, elapsed = np.column_stack(terminal), 0.0
        for w in order:
            delay = self.read_times[w] - self.incubation
            if delay > elapsed:
                current = expm_multiply(wait*(delay - elapsed), current)
                elapsed = delay
            at_incubation_end[:, [w, self.wells + w]] = current
        starts = np.zeros((n + 1, 1, 4), dtype=np.int64)
        starts[:, 0, 0] = np.arange(n + 1)
        loads = np.zeros((space.size + 2, n + 1))
        loads[space.destination(starts), np.arange(n + 1)] = 1.0
        if self.incubation_start > 0:
            loads = expm_multiply(space.generator(["room"])*self.incubation_start, loads)
        if self.incubation > self.incubation_start:
            loads = expm_multiply(incubate*(self.incubation - self.incubation_start), loads)
        rows = loads.T @ at_incubation_end  # (n + 1, 2W)
        return ([rows[:, w] for w in range(self.wells)],
                [rows[:, self.wells + w] for w in range(self.wells)])

    def reference(self, *, max_templates: int, mrna_cap: int, protein_cap: int) -> dict:
        """Structured exact reference: bounds on P(any well fails QC)."""
        if self.template_mean is None and self.templates > max_templates:
            raise ValueError("max_templates must cover the fixed template count")
        lower_fail, upper_fail = self.all_well_failures(max_templates=max_templates, mrna_cap=mrna_cap,
                                                        protein_cap=protein_cap)
        survive_low = [1.0 - u for u in upper_fail]   # pessimistic per-well survival
        survive_high = [1.0 - l for l in lower_fail]  # optimistic per-well survival
        if self.template_mean is None:
            none_low = _split_expectation(self.templates, self.fill, survive_low)
            none_high = _split_expectation(self.templates, self.fill, survive_high)
            loading_tail = 0.0
        else:
            m = np.arange(max_templates + 1)
            none_low, none_high, loading_tail = 1.0, 1.0, 0.0
            for f, low, high in zip(self.fill, survive_low, survive_high):
                weights = poisson.pmf(m, self.template_mean*f)
                tail = 1.0 - weights.sum()
                none_low *= weights @ low              # truncated loads counted as failures
                none_high *= weights @ high + tail     # ... or as survivals
                loading_tail = max(loading_tail, tail)
        return {"probability": float(1.0 - none_high), "upper": float(1.0 - none_low),
                "gap": float(none_high - none_low), "loading_tail": float(loading_tail),
                "well_failure_lower": [list(map(float, v)) for v in lower_fail],
                "well_failure_upper": [list(map(float, v)) for v in upper_fail]}


def _split_expectation(templates: int, fill: Sequence[float], survive: Sequence[np.ndarray]) -> float:
    """E[prod_w survive[w][N_w]] for a multinomial split of ``templates`` by ``fill``.

    Uses sequential binomial thinning and dynamic programming over the
    templates left in the master mix. Cost is O(W n^2).
    """
    n = templates
    after = np.ones(n + 1)  # value for the wells after the last one: 1 for any remainder
    remaining = 1.0 - np.cumsum((0.0,) + tuple(fill))[:-1]
    for w in reversed(range(len(fill))):
        c = 0.0 if remaining[w] <= 0 else min(fill[w]/remaining[w], 1.0)
        current = np.empty(n + 1)
        for r in range(n + 1):
            k = np.arange(r + 1)
            current[r] = np.sum(binom.pmf(k, r, c)*survive[w][k]*after[r - k])
        after = current
    return float(after[n])
