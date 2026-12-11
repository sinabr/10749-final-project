"""Exact committors for linear (branching) networks at any population size.

When every reaction has one reactant of order one (division, death, type switching), lineages evolve
independently. For the event "at least one individual is present at a check" the committor is
q = -expm1(C(t) + sum_i x_i log1p(-v_i(t))), where v_i(t) is the probability that the lineage of one
type-i individual alive at t causes a failure and C(t) accounts for individuals added later.
v solves the backward equation of a multi-type branching process, integrated backward in time with
jump conditions at Thin, Convert, Read and Add operations. Working with v = 1 - u keeps relative
accuracy for failure probabilities of 1e-12 and below. Only single-vessel linear networks with
"any individual present" checks are supported. The constructor rejects everything else.
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

from .ensemble import Ensemble
from .network import Network
from .operations import Add, Checkpoint, Convert, Dilute, Read, SetCondition, Thin
from .timeline import Timeline


class BranchingReference:
    def __init__(self, network: Network, timeline: Timeline, *, condition, rtol: float = 1e-12) -> None:
        self.network, self.timeline = network, timeline
        n_species = network.n_species
        reactant = np.empty(network.n_reactions, dtype=np.int64)
        products = np.zeros((network.n_reactions, n_species), dtype=np.int64)
        for j, reaction in enumerate(network.reactions):
            if len(reaction.reactants) != 1 or next(iter(reaction.reactants.values())) != 1:
                raise ValueError(f"reaction {reaction.name!r} is not first order in a single species; "
                                 "the branching reference needs a linear network")
            reactant[j] = network.species_index(next(iter(reaction.reactants)))
            for name, count in reaction.products.items():
                products[j, network.species_index(name)] = count
        self._reactant, self._products = reactant, products
        self._onehot = np.zeros((n_species, network.n_reactions))
        self._onehot[reactant, np.arange(network.n_reactions)] = 1.0
        for event in timeline.events:
            op = event.operation
            if getattr(op, "vessel", 0) != 0:
                raise ValueError("the branching reference covers a single vessel (vessel 0)")
            if isinstance(op, Read) and op.threshold is not None and not (op.threshold == 1 and op.above):
                raise ValueError("only 'at least one individual present' checks (threshold 1, above) "
                                 "have a product-form committor")
            if not isinstance(op, (Add, Checkpoint, Convert, Dilute, Read, SetCondition, Thin)):
                raise ValueError(f"{type(op).__name__} is not supported by the branching reference")
        self.configs = timeline.configurations(network, 1, condition, 1.0)
        self.rtol = rtol
        self._solve()

    # Backward solve
    def _rhs(self, rates: np.ndarray):
        products, onehot, reactant = self._products, self._onehot, self._reactant

        def f(_, v):
            v = np.clip(v, 0.0, 1.0)
            # log(1 - v), with a large finite stand-in for log(0) so that zero
            # product counts contribute exactly 0 and certain failure gives w = 1.
            with np.errstate(divide="ignore"):
                logs = np.where(v < 1.0, np.log1p(-v), -1e300)
            w = -np.expm1(products @ logs)
            return onehot @ (rates*(w - v[reactant]))
        return f

    def _jump(self, op, v: np.ndarray, constant: float) -> tuple[np.ndarray, float]:
        net = self.network
        v = v.copy()
        if isinstance(op, Thin):
            idx = range(net.n_species) if op.species is None else [net.species_index(n) for n in op.species]
            for i in idx:
                v[i] *= op.keep
        elif isinstance(op, Convert):
            a, b = net.species_index(op.source), net.species_index(op.target)
            v[a] = (1 - op.fraction)*v[a] + op.fraction*v[b]
        elif isinstance(op, Read) and op.threshold is not None:
            for name in op.names:
                v[net.species_index(name)] = 1.0
        elif isinstance(op, Add):
            s = net.species_index(op.species)
            if op.mean is None:
                constant += op.count*np.log1p(-v[s]) if v[s] < 1 else (-np.inf if op.count else 0.0)
            else:
                constant -= op.mean*v[s]
        return v, constant

    def _solve(self) -> None:
        n = len(self.timeline)
        v = np.zeros(self.network.n_species)
        constant = 0.0
        self.segments: list = [None]*(n + 1)
        for k in range(n, -1, -1):
            start, end = self.timeline.segment_bounds(k)
            rates = self.network._compiled["rates"][self.configs[k][0][0]]
            if end > start:
                sol = solve_ivp(self._rhs(rates), (0.0, end - start), v, method="DOP853",
                                rtol=self.rtol, atol=1e-300, dense_output=True)
                if not sol.success:
                    raise RuntimeError(sol.message)
                self.segments[k] = (start, end, sol, constant)
                v = np.clip(sol.y[:, -1], 0.0, 1.0)
            else:
                self.segments[k] = (start, end, None, constant, v.copy())
            if k > 0:
                v, constant = self._jump(self.timeline.events[k - 1].operation, v, constant)
        self._initial = (v, constant)

    # Queries
    def lineage(self, cursor: int, t: float) -> tuple[np.ndarray, float]:
        """(v(t), C) for particles in segment ``cursor`` at time t."""
        segment = self.segments[cursor]
        start, end = segment[0], segment[1]
        if not start - 1e-9 <= t <= end + 1e-9:
            raise ValueError(f"time {t} is outside segment {cursor} [{start}, {end}]")
        if segment[2] is None:
            return segment[4], segment[3]
        return np.clip(segment[2].sol(end - t), 0.0, 1.0), segment[3]

    @staticmethod
    def _committor(x: np.ndarray, v: np.ndarray, constant: float) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            logs = np.where(x > 0, x*np.log1p(-np.minimum(v, 1.0)), 0.0)
        return -np.expm1(constant + logs.sum(axis=-1))

    def committor(self, x, cursor: int, t: float) -> np.ndarray:
        """Exact committor of counts x (shape (m, S) or (m, 1, S)) at (cursor, t)."""
        x = np.asarray(x, dtype=float).reshape(-1, self.network.n_species)
        v, constant = self.lineage(cursor, t)
        return self._committor(x, v, constant)

    def probability(self, x0) -> float:
        """Exact failure probability from initial counts x0 at time 0, before any event."""
        return float(self.committor(np.asarray(x0)[None], 0, 0.0)[0])

    def __call__(self, ens: Ensemble, indices: np.ndarray) -> np.ndarray:
        """Guide interface: the exact committor of each listed particle."""
        indices = np.asarray(indices, dtype=np.int64)
        out = np.empty(len(indices))
        cursors = ens.cursor[indices]
        for k in np.unique(cursors):
            sel = np.flatnonzero(cursors == k)
            ids = indices[sel]
            segment = self.segments[int(k)]
            start, end, sol, constant = segment[:4]
            if sol is None:
                v = np.broadcast_to(segment[4][:, None], (self.network.n_species, len(ids)))
            else:
                v = np.clip(sol.sol(end - np.clip(ens.t[ids], start, end)), 0.0, 1.0)
            out[sel] = self._committor(ens.x[ids, 0, :].astype(float), v.T, constant)
        return out
