"""Gated diffusion: the improbable step of the reaction coordinate happens inside a short protocol window.

The system of Sections 4.3 to 4.5 (Figs. 4 and 5, Table 1, parameters and exact reference in Appendix A). x moves
in a piecewise-quadratic potential (start well A, ridge 1, basin M, ridge 2, target well C) and y is a passive
Ornstein-Uhlenbeck coordinate. A force kick during the gate [g1, g2) lowers ridge 1, so paths leave A only inside
the gate. Failure is x > threshold at the horizon. The rare region R (gate open, on the climb out of A) is where
paths gain committor, but samplers rarely visit it. Because y is passive, ``solve_chain`` computes the exact
committor of the Euler-Maruyama chain on a fine x grid. The "preload" variant adds a loading phase (``PRELOAD``)
under which the hand-built guide x fails. The ``scan`` to ``select`` commands chose the parameters (see ``select``).

Commands (``python -m studies.rare_events.gated_diffusion ...``): ``one`` (one grid setting, ``--set key=value ...``),
``scan``, ``scan-shares``, ``scan-damage``, ``select``, ``ref`` (cache the chosen reference), ``check``,
``validate`` (exact p against Monte Carlo of the chain at a larger eps), ``labels`` (exact labels against
Monte Carlo), ``damage``. ``--preload`` applies ``ref`` / ``check`` / ``validate`` / ``damage`` to the
chosen setting with the loading phase.
"""
from __future__ import annotations

import argparse
import functools
import itertools
import json
import math
import os
import pickle
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.special import log_ndtr

from . import diffusion_core, gated_four_well, four_well
from stochsim.streams import derive_seed
from studies.rare_events.common import SEED_KEYS

OUT = Path(os.environ.get("RARE_EVENTS_OUT", "output"))/"gated_diffusion"
ROOT = 20261128
PHASES = ("before", "window", "after")
Z_LO = 2.0                     # R starts 2 sigma_A to the right of the well centre
P_RANGE, MAX_SHARE, MIN_ORACLE, MAX_SECONDS = (1e-7, 1e-5), 0.005, 0.8, 15.0
LADDER = tuple(0.25*j for j in range(17))   # control edge: centre - LADDER[j] * sigma_A
HARVEST = dict(runs=20, n=100, kill=0.1, keep=0.002, cap=60_000)   # harvest with the hand-built guide x (round 0)
ORACLE = dict(runs=10, n=100, kill=0.1, keep=0.01)                 # AMS guided by the exact committor
DAMAGE = dict(reps=30, n=200, kill=0.05)
FLOOR = -690.0


def _rng(*key) -> np.random.Generator:
    return np.random.default_rng(derive_seed(ROOT, SEED_KEYS["gated_diffusion"], *key))


# Model.

def _knots(points, curvs):
    """Knots of the piecewise-linear force with zeros at ``points`` (well, ridge, well, ...) and slopes
    -/+ ``curvs``. Neighbouring pieces meet where their forces agree."""
    pts, ks = np.asarray(points, float), np.asarray(curvs, float)
    sign = np.where(np.arange(len(pts)) % 2 == 0, 1.0, -1.0)   # +1 well, -1 ridge
    joins = (ks[:-1]*pts[:-1] + ks[1:]*pts[1:])/(ks[:-1] + ks[1:])
    xk = np.concatenate([[pts[0] - 50.0], joins, [pts[-1] + 50.0]])
    seg = np.concatenate([[0], np.arange(len(joins)), [len(pts) - 1]])
    fk = -sign[seg]*ks[seg]*(xk - pts[seg])
    return xk, fk


@dataclass(frozen=True)
class KickWell:
    """The gated diffusion model. Its protocol code is 1 while the protocol force is on, else 0.

    With a loading phase, code 2 (t < load[0]) is a soft trap at M, where paths start, and code 3
    (load[0] <= t < load[1]) is a stiff trap that carries every path to the start well A."""
    eps: float = 0.1
    variant: str = "kick"
    a: float = -1.0
    d: float = 0.3            # ridge 1 at a + d
    k: float = 100.0          # curvature of the start well (kick) and of ridge 1
    m_gap: float = 0.7        # basin M at b1 + m_gap
    km: float = 8.0           # curvature of M, ridge 2 and C
    gap2: float = 0.6         # ridge 2 at m + gap2
    c_gap: float = 0.8        # C at b2 + c_gap
    thr_gap: float = 0.4      # threshold at b2 + thr_gap
    gate: tuple[float, float] = (1.0, 1.05)
    g0: float = 6.0           # kick force (kick variant)
    ktrap: float = 300.0      # trap stiffness before g1 (release variant)
    d_dead: float = 0.6       # dead basin at a - d_dead (release variant)
    ky: float = 2.0
    horizon: float = 3.0
    dt: float = 1e-3
    load: tuple[float, float] | None = None   # optional loading phase (kick variant), see ``PRELOAD``

    def __post_init__(self) -> None:
        if self.variant not in ("kick", "release"):
            raise ValueError(self.variant)
        edges = (("horizon", self.horizon), ("gate start", self.gate[0]), ("gate end", self.gate[1]))
        if self.load is not None:
            edges += (("load end", self.load[0]), ("transfer end", self.load[1]))
            if self.variant != "kick" or not (0 < self.load[0] < self.load[1] <= self.gate[0]):
                raise ValueError("loading phase: kick variant only, 0 < load end < transfer end <= g1")
        for name, v in edges:
            if abs(v/self.dt - round(v/self.dt)) > 1e-9:
                raise ValueError(f"{name} must be a multiple of dt")
        if not (0 < self.gate[0] < self.gate[1] < self.horizon - self.dt):
            raise ValueError("need 0 < g1 < g2 < T - dt")

    # geometry
    @property
    def b1(self) -> float:
        return self.a + self.d

    @property
    def m(self) -> float:
        return self.b1 + self.m_gap

    @property
    def b2(self) -> float:
        return self.m + self.gap2

    @property
    def c(self) -> float:
        return self.b2 + self.c_gap

    @property
    def threshold(self) -> float:
        return self.b2 + self.thr_gap

    @property
    def x0(self) -> tuple[float, float]:
        return (self.a if self.load is None else self.m, 0.0)

    @property
    def edges(self) -> tuple[float, ...]:
        """Protocol event times. Phases are the intervals between them (see ``phase_index``)."""
        return tuple(self.gate) if self.load is None else (*self.load, *self.gate)

    @property
    def phases(self) -> tuple[str, ...]:
        return PHASES if self.load is None else ("load", "transfer", *PHASES)

    @property
    def window_phase(self) -> int:
        return 1 if self.load is None else 3

    @property
    def steps(self) -> int:
        return int(round(self.horizon/self.dt))

    @property
    def noise_scale(self) -> float:
        return math.sqrt(2*self.eps*self.dt)

    @property
    def k_well(self) -> float:
        return self.k if self.variant == "kick" else self.ktrap

    @property
    def sigma_a(self) -> float:
        return math.sqrt(self.eps/self.k_well)

    @property
    def centre(self) -> float:
        """Centre of the start well while the window is open."""
        return self.a + self.g0/self.k if self.variant == "kick" else self.a

    @property
    def band(self) -> tuple[float, float]:
        return (self.centre + Z_LO*self.sigma_a, self.b1)

    @property
    def gate_nats(self) -> float:
        """Height of ridge 1 over the start point while the protocol is on, in units of eps (nominal G1)."""
        if self.variant == "kick":
            return self.k*(self.d - 2*self.g0/self.k)**2/(4*self.eps)
        return self.k*self.d**2/(2*self.eps)

    @functools.cached_property
    def _static(self):
        return _knots([self.a, self.b1, self.m, self.b2, self.c], [self.k, self.k, self.km, self.km, self.km])

    @functools.cached_property
    def _released(self):
        return _knots([self.a - self.d_dead, self.b1, self.m, self.b2, self.c],
                      [self.km, self.k, self.km, self.km, self.km])

    # protocol
    def tilt(self, t) -> np.ndarray:
        t = np.asarray(t, dtype=float) + 1e-9
        on = t >= self.gate[0]
        if self.variant == "kick":
            on = on & (t < self.gate[1])
        code = on.astype(np.int64)
        if self.load is not None:
            code = np.where(t < self.load[0], 2, np.where(t < self.load[1], 3, code))
        return code

    def step_tilts(self) -> np.ndarray:
        s = np.arange(self.steps)
        on = s >= round(self.gate[0]/self.dt)
        if self.variant == "kick":
            on = on & (s < round(self.gate[1]/self.dt))
        code = on.astype(np.int64)
        if self.load is not None:
            code = np.where(s < round(self.load[0]/self.dt), 2, np.where(s < round(self.load[1]/self.dt), 3, code))
        return code

    def force(self, x, code: int):
        if code == 2:      # loading: a soft trap at M
            return -self.km*(np.asarray(x, float) - self.m)
        if code == 3:      # transfer: a stiff trap at A
            return -self.k*(np.asarray(x, float) - self.a)
        if self.variant == "kick":
            f = np.interp(x, *self._static)
            return f + self.g0 if code else f
        return np.interp(x, *self._released) if code else -self.ktrap*(np.asarray(x, float) - self.a)

    def drift(self, x, y, h):
        return self.force(x, int(h)), -self.ky*np.asarray(y, float)


def phase_index(model: KickWell, t) -> np.ndarray:
    """Index into ``model.phases``: before / window / after, or load / transfer / before / window / after
    with a loading phase."""
    t = np.asarray(t, dtype=float) + 1e-9
    return np.searchsorted(np.array(model.edges), t, side="right")


def bottleneck(model: KickWell, S: np.ndarray) -> np.ndarray:
    """R: window open and x in the climb band. ``S``: rows (x, y, t)."""
    lo, hi = model.band
    return (phase_index(model, S[:, 2]) == model.window_phase) & (S[:, 0] > lo) & (S[:, 0] < hi)


def control_edge(model: KickWell, j: int) -> float:
    return model.centre - LADDER[j]*model.sigma_a


def region(model: KickWell, name: str, x, y, t, control_j: int | None = None) -> np.ndarray:
    """Named regions of (x, y, t): R, control (needs the ladder index), and descriptive ones."""
    x, t = np.asarray(x, float), np.asarray(t, float)
    ph = phase_index(model, t) - model.window_phase   # < 0 before, 0 window, 1 after
    lo, hi = model.band
    if name == "R":
        return (ph == 0) & (x > lo) & (x < hi)
    if name == "control":
        return (ph == 0) & (x < control_edge(model, control_j))
    if name == "pre_gate":            # the competing mass before the window
        return ph < 0
    if name == "window_core":         # window open, in the start well, in neither R nor beyond the ridge
        return (ph == 0) & (x <= lo)
    if name == "window_all":
        return ph == 0
    if name == "start_well_after":
        return (ph == 1) & (x < hi)
    if name == "basin_m":             # beyond ridge 1 once the window has opened
        return (ph >= 0) & (x >= hi) & (x < model.b2)
    if name == "right":
        return (ph >= 0) & (x >= model.b2)
    raise ValueError(name)


REGIONS = ("R", "pre_gate", "window_core", "window_all", "start_well_after", "basin_m", "right")


def features(model: KickWell, x, y, t) -> np.ndarray:
    """(x, y, t/T, time left to each protocol event / T): [load ends, transfer ends,] window opens, window
    closes, horizon."""
    x, y, t = (np.asarray(v, dtype=float).ravel() for v in (x, y, t))
    T = model.horizon
    events = np.array([*model.edges, T])
    left = np.clip(events[None, :] - t[:, None], 0.0, None)/T
    return np.column_stack([x, y, t/T, left]).astype(np.float32)


# Exact references.

def _xgrid(model: KickWell, dx: float) -> np.ndarray:
    lo = model.a - (model.d_dead + 1.0 if model.variant == "release" else 0.8)
    hi = model.c + 1.2
    n = int(round((hi - lo)/dx))
    return lo + dx*np.arange(n + 1)


def _kernel(model: KickWell, code: int, x: np.ndarray, zmax: float = 9.0) -> sparse.csr_matrix:
    """One Euler-Maruyama step in x as a row-stochastic matrix on the grid (Gaussian weights, normalized)."""
    dx, s = x[1] - x[0], model.noise_scale
    mu = x + model.force(x, code)*model.dt
    half = int(math.ceil(zmax*s/dx)) + 1
    j0 = np.rint((mu - x[0])/dx).astype(np.int64)
    cols = j0[:, None] + np.arange(-half, half + 1)[None, :]
    ok = (cols >= 0) & (cols < len(x))
    cc = np.clip(cols, 0, len(x) - 1)
    w = np.exp(-0.5*((x[cc] - mu[:, None])/s)**2)*ok
    w /= w.sum(axis=1, keepdims=True)
    rows = np.repeat(np.arange(len(x)), cols.shape[1])
    return sparse.csr_matrix((w.ravel()[ok.ravel()], (rows[ok.ravel()], cc.ravel()[ok.ravel()])), shape=(len(x),)*2)


def solve_chain(model: KickWell, *, dx: float = 0.002, stride: int = 2) -> diffusion_core.Committor:
    """Exact committor of the Euler-Maruyama chain, q_n(x) = P(x_N > threshold | x_n = x), at every step.

    Needs dx well below the step noise. Stored as log q on every ``stride``-th node with a 2-point y grid,
    so ``diffusion_core.Committor`` can interpolate it."""
    x = _xgrid(model, dx)
    if dx > model.noise_scale/3:
        raise ValueError("dx must be at most a third of the step noise")
    codes, N = model.step_tilts(), model.steps
    ker = {c: _kernel(model, c, x) for c in sorted(set(codes.tolist()))}
    keep = slice(None, None, stride)
    table = np.empty((N + 1, len(x[keep])), dtype=np.float32)
    table[N] = np.where(x[keep] > model.threshold, 0.0, FLOOR)
    mu = x + model.force(x, int(codes[N - 1]))*model.dt
    lq = log_ndtr((mu - model.threshold)/model.noise_scale)       # one step left: closed form
    q = np.exp(lq)
    table[N - 1] = np.maximum(lq[keep], FLOOR)
    for n in range(N - 2, -1, -1):
        q = ker[int(codes[n])] @ q
        table[n] = np.maximum(np.log(np.maximum(q[keep], 1e-300)), FLOOR)
    t = model.dt*np.arange(N + 1)
    return diffusion_core.Committor(x[keep].copy(), np.array([-100.0, 100.0]), t, np.repeat(table[:, :, None], 2, axis=2), FLOOR)


def solve_sde(model: KickWell, *, dx: float = 0.002, dtau: float = 2.5e-4, tau0: float = 0.005) -> float:
    """p of the SDE (dt -> 0): 1-D backward Kolmogorov equation, backward Euler, exponentially fitted, with the
    fixed-drift Gaussian terminal layer of ``gated_four_well`` for the last ``tau0``."""
    x = _xgrid(model, dx)
    n_tau, n0 = int(round(model.horizon/dtau)), int(round(tau0/dtau))
    code_T = int(model.tilt(model.horizon - 0.5*tau0))
    q = np.exp(log_ndtr((x + model.force(x, code_T)*tau0 - model.threshold)/math.sqrt(2*model.eps*tau0)))
    lus: dict = {}
    eye = sparse.identity(len(x), format="csc")
    for kk in range(n0, n_tau):
        code = int(model.tilt(model.horizon - (kk + 0.5)*dtau))
        if code not in lus:
            pe = model.force(x, code)*dx/(2*model.eps)
            small = np.abs(pe) < 1e-8
            fit = np.where(small, 1.0, pe/np.tanh(np.where(small, 1.0, pe)))
            up, down = model.eps*(fit + pe)/dx**2, model.eps*(fit - pe)/dx**2
            up[0] += down[0]
            down[-1] += up[-1]
            L = sparse.diags([down[1:], -(np.r_[up[:-1], 0.0] + np.r_[0.0, down[1:]]), up[:-1]], [-1, 0, 1])
            lus[code] = splu((eye - dtau*L).tocsc())
        q = lus[code].solve(q)
    return float(np.interp(model.x0[0], x, q))


def references(model: KickWell, *, dx: float = 0.002, stride: int = 2, sde: bool = False) -> dict:
    """Exact chain p and committor. With ``sde``, also the SDE's p (Richardson in the time step)."""
    t0 = time.perf_counter()
    q = solve_chain(model, dx=dx, stride=stride)
    out = {"model": asdict(model), "p": q.probability(model), "gate_nats_nominal": model.gate_nats,
           "band": model.band, "threshold": model.threshold,
           "log_q_centre_window_open": float(q.log(model.a, 0.0,
                                                   model.gate[0])),
           "log_q_ridge_window_close": float(q.log(model.b1, 0.0, model.gate[1])),
           "log_q_m_window_close": float(q.log(model.m, 0.0, model.gate[1])),
           "log_q_a_window_close": float(q.log(model.a, 0.0, model.gate[1])),
           "numerics": dict(dx=dx, stride=stride)}
    if sde:
        p1, p2 = solve_sde(model, dx=dx, dtau=2.5e-4), solve_sde(model, dx=dx, dtau=1.25e-4)
        out["p_sde"] = 2*p2 - p1
        out["p_sde_raw"] = (p1, p2)
        out["p_chain_over_p_sde"] = out["p"]/out["p_sde"]
    out["seconds"] = time.perf_counter() - t0
    out["committor"] = q
    return out


def _row(res: dict) -> dict:
    return {k: v for k, v in res.items() if k != "committor"}


# Guides and simulation helpers.

@dataclass
class RegionShift:
    """A guide shifted by ``delta`` nats on one named region (the damage edit)."""
    base: object
    model: KickWell
    name: str
    delta: float
    control_j: int | None = None

    def __call__(self, x, y, t):
        x, y, t = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float), np.asarray(t, float))
        v = np.array(self.base(x, y, t), dtype=float)
        return np.where(region(self.model, self.name, x, y, t, self.control_j), v + self.delta, v)


def monte_carlo(model: KickWell, n: int, rng: np.random.Generator, *, start=None, step0: int = 0,
                chunk: int = 200_000, q_end=None, step1: int | None = None) -> dict:
    """Brute-force Euler-Maruyama Monte Carlo from ``start`` (default x0) at step ``step0``.

    Default: P(x_N > threshold). With ``q_end`` (a committor) and ``step1``, the mean of q at step ``step1``,
    which must equal q at the start."""
    t0 = time.perf_counter()
    codes, dt, sig = model.step_tilts(), model.dt, model.noise_scale
    last = model.steps if step1 is None else step1
    start = model.x0 if start is None else start
    tot, tot2 = 0.0, 0.0
    for lo in range(0, n, chunk):
        m_ = min(chunk, n - lo)
        x, y = np.full(m_, float(start[0])), np.full(m_, float(start[1]))
        for s in range(step0, last):
            e = rng.standard_normal((2, m_))
            bx, by = model.drift(x, y, codes[s])
            x, y = x + bx*dt + sig*e[0], y + by*dt + sig*e[1]
        v = (x > model.threshold).astype(float) if q_end is None else q_end.q(x, y, np.full(m_, last*dt))
        tot, tot2 = tot + float(v.sum()), tot2 + float((v*v).sum())
    mean = tot/n
    return {"n": n, "p": mean, "se": math.sqrt(max(tot2/n - mean*mean, 0.0)/n), "seconds": time.perf_counter() - t0}


harvest_states = gated_four_well.harvest_states   # generic over the model (uses four_well.ams)


def share_report(model: KickWell, S: np.ndarray) -> dict:
    out = {"states": int(len(S)), "bottleneck": float(np.mean(bottleneck(model, S))),
           "bottleneck_count": int(np.sum(bottleneck(model, S)))}
    for name in REGIONS[1:]:
        out[name] = float(np.mean(region(model, name, S[:, 0], S[:, 1], S[:, 2])))
    return out


def pick_control(model: KickWell, S: np.ndarray) -> dict:
    """The control region: the ladder edge whose share of ``S`` is nearest in log to R's share."""
    r = float(np.mean(bottleneck(model, S)))
    shares = [float(np.mean(region(model, "control", S[:, 0], S[:, 1], S[:, 2], j))) for j in range(len(LADDER))]
    dist = [abs(math.log(max(s, 1e-12)/max(r, 1e-12))) for s in shares]
    j = int(np.argmin(dist))
    return {"control_j": j, "control_edge": control_edge(model, j), "control_share": shares[j], "r_share": r}


def _summary(values, p: float, seconds=None, steps=None) -> dict:
    v = np.asarray(values, float)/p
    out = {"reps": int(len(v)), "within_2x": float(np.mean((v > 0.5) & (v < 2))), "zeros": float(np.mean(v == 0)),
           "median": float(np.median(v)), "mean": float(v.mean()),
           "se_mean": float(v.std(ddof=1)/math.sqrt(len(v))) if len(v) > 1 else None}
    if seconds is not None:
        out["seconds_per_run"] = float(np.mean(seconds))
    if steps is not None:
        out["mean_steps"] = float(np.mean(steps))
    return out


def ams_runs(model: KickWell, score, reps, *, n: int = 200, kill: float = 0.05, key: tuple = ("damage",)) -> list[dict]:
    """AMS runs with random streams keyed by (key, rep) only, so every guide sees the same keys."""
    rows = []
    for rep in reps:
        r = four_well.ams(model, n, score, _rng(*key, rep), kill=kill)
        rows.append({"rep": int(rep), "value": r.value, "steps": r.steps, "seconds": r.seconds})
    return rows


def breaks(none: dict, arm: dict) -> bool:
    """'Breaks': within-2x down by >= 15 points, or the median divided by >= 2."""
    return bool(arm["within_2x"] <= none["within_2x"] - 0.15 + 1e-12 or arm["median"] <= none["median"]/2)


# Parameter scan.

#: Grid of the parameter scan. ``G1`` is the height of ridge 1 during the window in units of eps, ``H0_NATS``
#: the untilted height (kick) and ``gate_len`` = g2 - g1 (kick). See ``grid_model``. The kick G1 range stops at 8
#: because larger G1 gave p < 1e-7.
GRID: dict = dict(
    kick=dict(k=(60.0, 100.0, 150.0), gate_len=(0.03, 0.05, 0.1), G1=(5.0, 6.0, 7.0, 8.0), gap2=(0.5, 0.55, 0.6)),
    release=dict(k=(60.0, 100.0), ktrap=(300.0,), G1=(6.0, 8.0, 10.0), gap2=(0.5, 0.55, 0.6)),
)
EPS, G_START, H0_NATS = 0.1, 1.0, 22.5


def grid_model(variant: str, **v) -> KickWell:
    if variant == "kick":
        k = v["k"]
        d = math.sqrt(4*EPS*H0_NATS/k)
        g0 = k*(d - math.sqrt(4*EPS*v["G1"]/k))/2
        return KickWell(eps=EPS, variant="kick", k=k, d=round(d, 6), g0=round(g0, 6), gap2=v["gap2"],
                        gate=(G_START, round(G_START + v["gate_len"], 6)))
    k = v["k"]
    d = math.sqrt(2*EPS*v["G1"]/k)
    return KickWell(eps=EPS, variant="release", k=k, d=round(d, 6), ktrap=v["ktrap"], gap2=v["gap2"],
                    gate=(G_START, G_START + 0.1))


def grid_items() -> list[tuple[str, dict]]:
    return [(var, dict(zip(g, vals))) for var, g in GRID.items() for vals in itertools.product(*g.values())]


def _scan_p(item) -> dict:
    var, v = item
    m = grid_model(var, **v)
    r = _row(references(m))
    return {"variant": var, "grid": v, **{k_: r[k_] for k_ in ("p", "gate_nats_nominal", "log_q_centre_window_open",
                                                              "log_q_m_window_close", "log_q_a_window_close",
                                                              "seconds")}}


def _scan_share(item) -> dict:
    var, v = item
    m = grid_model(var, **v)
    ref = references(m)
    q = ref["committor"]
    ho = harvest_states(m, q, _rng("oracle-states", var, json.dumps(v, sort_keys=True)), **ORACLE)
    S = ho["states"]
    lq = q.log(S[:, 0], S[:, 1], S[:, 2])
    med = {name: (float(np.median(lq[mk])) if mk.any() else None)
           for name in REGIONS for mk in [region(m, name, S[:, 0], S[:, 1], S[:, 2])]}
    return {"variant": var, "grid": v, "p": ref["p"], "oracle": {**share_report(m, S),
            "mean_over_p": float(np.mean(ho["values"])/ref["p"]), "seconds_per_run": float(np.mean(ho["seconds"]))},
            "median_log_q": med, **pick_control(m, S)}


def _scan_damage(task) -> dict:
    var, v, control_j, arm, reps = task
    m = grid_model(var, **v)
    q = references(m)["committor"]
    score = {"none": q, "R-5": RegionShift(q, m, "R", -5.0), "R-2": RegionShift(q, m, "R", -2.0),
             "control-5": RegionShift(q, m, "control", -5.0, control_j)}[arm]
    rows = ams_runs(m, score, reps, n=DAMAGE["n"], kill=DAMAGE["kill"],
                    key=("damage", var, json.dumps(v, sort_keys=True)))
    return {"variant": var, "grid": v, "arm": arm, "rows": rows}


def _pool_map(fn, items, procs: int):
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(procs) as pool:
        for r in pool.imap(fn, items):
            yield r


def _jsonl(name: str) -> list[dict]:
    path = OUT/name
    return [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []


def scan(procs: int = 8) -> None:
    """Exact chain p on the whole grid -> OUT/scan_p.jsonl."""
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT/"scan_p.jsonl", "w") as f:
        for r in _pool_map(_scan_p, grid_items(), procs):
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(json.dumps({"variant": r["variant"], **r["grid"], "p": r["p"]}), flush=True)


def scan_shares(procs: int = 8) -> None:
    """Exact-guide region shares for every setting with p in range -> OUT/scan_shares.jsonl."""
    cand = [(r["variant"], r["grid"]) for r in _jsonl("scan_p.jsonl") if P_RANGE[0] <= r["p"] <= P_RANGE[1]]
    with open(OUT/"scan_shares.jsonl", "w") as f:
        for r in _pool_map(_scan_share, cand, procs):
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(json.dumps({"variant": r["variant"], **r["grid"], "p": r["p"], "R": r["oracle"]["bottleneck"],
                              "control": r["control_share"], "oracle_mean_over_p": r["oracle"]["mean_over_p"],
                              "sec": round(r["oracle"]["seconds_per_run"], 1)}), flush=True)


def damage_candidates(per_variant: int = 6) -> list[dict]:
    rows = [r for r in _jsonl("scan_shares.jsonl") if r["oracle"]["bottleneck"] < MAX_SHARE]
    out = []
    for var in GRID:
        out += sorted((r for r in rows if r["variant"] == var), key=lambda r: r["oracle"]["bottleneck"])[:per_variant]
    return out


def scan_damage(procs: int = 8, block: int = 5, only: int | None = None) -> None:
    """The damage test for the candidates of ``scan_shares`` -> OUT/scan_damage.jsonl (one row per arm block)."""
    cand = damage_candidates()
    if only is not None:
        cand = cand[only:only + 1]
    tasks = [(c["variant"], c["grid"], c["control_j"], arm, list(range(b, b + block)))
             for c in cand for arm in ("none", "R-5", "R-2", "control-5") for b in range(0, DAMAGE["reps"], block)]
    with open(OUT/"scan_damage.jsonl", "a") as f:
        for r in _pool_map(_scan_damage, tasks, procs):
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(json.dumps({"variant": r["variant"], **r["grid"], "arm": r["arm"],
                              "values": [x["value"] for x in r["rows"]]}), flush=True)


def damage_table(variant: str, grid: dict) -> dict | None:
    s2 = next((r for r in _jsonl("scan_shares.jsonl") if r["variant"] == variant and r["grid"] == grid), None)
    arms: dict = {}
    for r in _jsonl("scan_damage.jsonl"):
        if r["variant"] == variant and r["grid"] == grid:
            arms.setdefault(r["arm"], {}).update({x["rep"]: x for x in r["rows"]})
    if s2 is None or set(arms) != {"none", "R-5", "R-2", "control-5"}:
        return None
    tab = {a: _summary([x["value"] for _, x in sorted(rs.items())], s2["p"],
                       [x["seconds"] for x in rs.values()], [x["steps"] for x in rs.values()])
           for a, rs in arms.items()}
    none = tab["none"]
    checks = {"p_in_range": bool(P_RANGE[0] <= s2["p"] <= P_RANGE[1]),
              "share_below_max": bool(s2["oracle"]["bottleneck"] < MAX_SHARE),
              "oracle_ok": bool(none["within_2x"] >= MIN_ORACLE and none["seconds_per_run"] <= MAX_SECONDS),
              "R-5_breaks": breaks(none, tab["R-5"]), "control-5_does_not_break": not breaks(none, tab["control-5"])}
    return {"variant": variant, "grid": grid, "p": s2["p"], "r_share": s2["oracle"]["bottleneck"],
            "control_j": s2["control_j"], "control_share": s2["control_share"], "table": tab, "checks": checks,
            "qualifies": all(checks.values())}


def select() -> dict:
    """Pick the setting with the smallest R share among those that qualify, kick variant first.

    A setting qualifies if exact p is in [1e-7, 1e-5], R holds < 0.5% of exact-guide states, the exact guide
    gives within-2x >= 0.8 at <= 15 s per run, shifting the guide by -5 nats on R breaks AMS, and the same
    shift on the control region does not."""
    tabs = [t for c in damage_candidates() for t in [damage_table(c["variant"], c["grid"])] if t is not None]
    ok = [t for t in tabs if t["qualifies"]]
    chosen = None
    for var in GRID:   # kick first: the simpler variant wins if it has a qualifying setting
        best = min((t for t in ok if t["variant"] == var), key=lambda t: t["r_share"], default=None)
        if best is not None:
            chosen = best
            break
    res = {"scan_p_rows": len(_jsonl("scan_p.jsonl")), "scan_shares_rows": len(_jsonl("scan_shares.jsonl")),
           "damage_tested": len(tabs), "qualifying": len(ok),
           "chosen": {k_: chosen[k_] for k_ in ("variant", "grid", "control_j")} if chosen else None, "tables": tabs}
    (OUT/"selection.json").write_text(json.dumps(res, indent=1))
    return res


# The chosen setting.

#: Chosen by ``select``: R share 0.11% of exact-guide states. k = 150, d = 0.245, g0 = 8.89, gate [1.0, 1.03).
CHOSEN: dict | None = dict(variant="kick", grid=dict(k=150.0, gate_len=0.03, G1=6.0, gap2=0.6))
CONTROL_J: int | None = 3        # the control region at the chosen setting: gate open, x < centre - 0.75 sigma_A
P_CHOSEN = 2.7546e-07            # exact chain p (identical to 4 digits with the loading phase)

#: Optional loading phase (the "preload" variant). Paths start in a soft trap at M (t < 0.5), and a stiff trap
#: carries them to A (0.5 <= t < 0.7). From t = 0.7 on, the system is the chosen setting. The running maximum
#: of the hand-built guide x is set during loading, so x is blind to the gate crossing.
PRELOAD = (0.5, 0.7)


def chosen_model(preload: bool = False) -> KickWell:
    if CHOSEN is None:
        raise RuntimeError("no setting chosen yet")
    m = grid_model(CHOSEN["variant"], **CHOSEN["grid"])
    return replace(m, load=PRELOAD) if preload else m


_REF: dict = {}


def reference(preload: bool = False) -> dict:
    """Exact chain reference of the chosen setting (with the SDE's p), cached in OUT/reference[_preload].pkl."""
    if preload not in _REF:
        path = OUT/("reference_preload.pkl" if preload else "reference.pkl")
        if path.exists():
            with open(path, "rb") as f:
                _REF[preload] = pickle.load(f)
        else:
            r = references(chosen_model(preload), sde=True)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(f".{os.getpid()}.tmp")
            with open(tmp, "wb") as f:
                pickle.dump(r, f)
            tmp.replace(path)
            _REF[preload] = r
    return _REF[preload]


def damage_score(name: str, q=None, model: KickWell | None = None):
    """none / x / R-5 / R-2 / control-5 (any ``<region>-<nats>``) at the chosen setting."""
    model = model or chosen_model()
    q = q if q is not None else reference(model.load is not None)["committor"]
    if name == "none":
        return q
    if name == "x":
        return diffusion_core.x_score
    reg, delta = name.rsplit("-", 1)
    return RegionShift(q, model, reg, -float(delta), CONTROL_J if reg == "control" else None)


def _damage_task(args) -> dict:
    preload, arm, reps = args
    m = chosen_model(preload)
    q = references(m)["committor"]
    return {"arm": arm, "rows": ams_runs(m, damage_score(arm, q, m), reps, n=DAMAGE["n"], kill=DAMAGE["kill"],
                                         key=("chosen-damage", preload))}


def damage(preload: bool = False, reps: int = 50, procs: int = 8, block: int = 5,
           arms: tuple = ("none", "R-5", "R-2", "control-5", "R-8", "x")) -> dict:
    """The damage table at the chosen setting on new random keys, with extra arms R-8 and the hand-built guide x."""
    p = references(chosen_model(preload))["p"]
    tasks = [(preload, arm, list(range(b, min(b + block, reps)))) for arm in arms for b in range(0, reps, block)]
    got: dict = {}
    for r in _pool_map(_damage_task, tasks, procs):
        got.setdefault(r["arm"], []).extend(r["rows"])
    tab = {a: _summary([x["value"] for x in sorted(rs, key=lambda x: x["rep"])], p, [x["seconds"] for x in rs],
                       [x["steps"] for x in rs]) for a, rs in got.items()}
    out = {"preload": preload, "p": p, "reps": reps, "table": tab,
           "breaks": {a: breaks(tab["none"], tab[a]) for a in tab if a != "none"}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/f"damage{'_preload' if preload else ''}.json").write_text(json.dumps(out, indent=1))
    return out


def validate(eps: float = 0.2, n: int = 2_000_000, procs: int = 8, preload: bool = False, **changes) -> dict:
    """Exact chain p vs brute-force Monte Carlo of the same chain at a larger eps (same protocol and potential)."""
    m = replace(chosen_model(preload), eps=eps, **changes)
    ref = references(m, sde=True)
    parts = list(_pool_map(_mc_task, [(m, n//procs, ("validate", eps, preload, i)) for i in range(procs)], procs))
    tot = sum(r["n"] for r in parts)
    p = sum(r["p"]*r["n"] for r in parts)/tot
    se = math.sqrt(max(p*(1 - p), 0.0)/tot)
    return {"eps": eps, "preload": preload, "n": tot, "p_chain": ref["p"], "p_mc": p, "se": se,
            "z": (p - ref["p"])/se if se > 0 else None, "p_mc_over_p_chain": p/ref["p"],
            "p_sde": ref["p_sde"], "p_chain_over_p_sde": ref["p_chain_over_p_sde"]}


def _mc_task(args) -> dict:
    m, n, key = args
    return monte_carlo(m, n, _rng(*key))


def _sim_x(model: KickWell, x: np.ndarray, step0: int, step1: int, rng: np.random.Generator) -> np.ndarray:
    """The chain's x coordinate alone (y is passive) from step ``step0`` to ``step1``."""
    codes, dt, sig = model.step_tilts(), model.dt, model.noise_scale
    for s in range(step0, step1):
        x = x + model.force(x, int(codes[s]))*dt + sig*rng.standard_normal(len(x))
    return x


def two_stage(model: KickWell, x: float, step0: int, n1: int, n2: int, rng: np.random.Generator,
              chunk: int = 250_000) -> dict:
    """Label-free Monte Carlo of the committor at (x, step0): fixed-effort splitting at one time.

    First part: ``n1`` paths run to 0.15 after the window, and those beyond ridge 1 are kept. Second part: ``n2``
    paths from resampled kept states to the horizon. Estimate = (kept fraction) x (second-part hit fraction).
    Paths left in the start well are dropped (their committor is about 1e-10 of a kept path's). From a state past
    the cut time this is plain Monte Carlo with ``n2`` paths."""
    cut = int(round((model.gate[1] + 0.15)/model.dt))
    if step0 >= cut:
        hits = sum(int(np.count_nonzero(_sim_x(model, np.full(min(chunk, n2 - lo), x), step0, model.steps, rng)
                                        > model.threshold)) for lo in range(0, n2, chunk))
        est = hits/n2
        return {"kind": "direct", "mc": est, "hits": hits, "n": n2, "se_rel": 1/math.sqrt(hits) if hits else None}
    kept = []
    for lo in range(0, n1, chunk):
        end = _sim_x(model, np.full(min(chunk, n1 - lo), x), step0, cut, rng)
        kept.append(end[end > model.b1])
    kept = np.concatenate(kept)
    if len(kept) == 0:
        return {"kind": "two-stage", "mc": 0.0, "kept": 0, "hits": 0, "n": n1, "se_rel": None}
    hits = 0
    for lo in range(0, n2, chunk):
        start = kept[rng.integers(len(kept), size=min(chunk, n2 - lo))]
        hits += int(np.count_nonzero(_sim_x(model, start, cut, model.steps, rng) > model.threshold))
    est = len(kept)/n1*hits/n2
    return {"kind": "two-stage", "mc": est, "kept": int(len(kept)), "hits": hits, "n": n1,
            "se_rel": math.sqrt(1/len(kept) + 1/hits) if hits else None}


LABEL_REGIONS = (("R", 20), ("window_core", 8), ("pre_gate", 6), ("basin_m", 10), ("right", 6))


def label_states(model: KickWell, q, rng: np.random.Generator) -> list[dict]:
    """Exact-guide states from each region of ``LABEL_REGIONS`` for the label check.

    R states are spread evenly over their committor range, the others are random."""
    S = harvest_states(model, q, rng, runs=3, n=100, kill=0.1, keep=0.02)["states"]
    out = []
    for name, count in LABEL_REGIONS:
        idx = np.flatnonzero(region(model, name, S[:, 0], S[:, 1], S[:, 2]))
        if name == "R":
            idx = idx[np.argsort(q.log(*S[idx].T))][np.linspace(0, len(idx) - 1, min(count, len(idx))).astype(int)]
        else:
            idx = rng.permutation(idx)[:count]
        out += [{"region": name, "x": float(S[i, 0]), "y": float(S[i, 1]), "t": float(S[i, 2])} for i in idx]
    return out


def _label_task(args) -> dict:
    m, st, n1, n2, n_direct, i = args
    q = references(m)["committor"]
    exact = float(q.log(st["x"], st["y"], st["t"]))
    step0 = int(round(st["t"]/m.dt))
    if step0 < int(round(m.gate[0]/m.dt)):       # long first part: fewer paths
        n1 = n1//10
    if step0 >= int(round((m.gate[1] + 0.15)/m.dt)):
        n2 = n_direct
    mc = two_stage(m, st["x"], step0, n1, n2, _rng("labels", i))
    row = {**st, "log_q": exact, **mc}
    if mc["mc"] > 0:
        row["err_nats"] = math.log(mc["mc"]) - exact
        row["z"] = row["err_nats"]/mc["se_rel"]
    return row


def labels(n1: int = 40_000_000, n2: int = 4_000_000, n_direct: int = 12_000_000, procs: int = 8,
           max_se: float = 0.07) -> dict:
    """Committor labels vs label-free Monte Carlo (``two_stage``) at 50 exact-guide states, 20 of them in R.

    A state counts as checked if its Monte Carlo standard error is at most ``max_se`` nats. States whose
    committor is too small for this budget are listed with their z only."""
    m = chosen_model()
    q = reference()["committor"]
    states = label_states(m, q, _rng("label-states"))
    rows = list(_pool_map(_label_task, [(m, st, n1, n2, n_direct, i) for i, st in enumerate(states)], procs))
    done = [r for r in rows if "err_nats" in r]
    tight = [r for r in done if r["se_rel"] <= max_se]
    worst = lambda rs: max((abs(r["err_nats"]) for r in rs), default=None)
    sel = lambda rs, name: [r for r in rs if r["region"] == name]
    by = {name: {"states": len(sel(rows, name)), "checked": len(sel(tight, name)),
                 "worst_abs_err_nats_checked": worst(sel(tight, name)),
                 "log_q_range_checked": [min((r["log_q"] for r in sel(tight, name)), default=None),
                                         max((r["log_q"] for r in sel(tight, name)), default=None)],
                 "worst_abs_z_all": max((abs(r["z"]) for r in sel(done, name)), default=None)}
          for name, _ in LABEL_REGIONS}
    return {"states": len(rows), "with_estimate": len(done), "checked": len(tight), "max_se": max_se,
            "worst_abs_err_nats_checked": worst(tight), "by_region": by,
            "rms_z": float(np.sqrt(np.mean([r["z"]**2 for r in done]))) if done else None, "rows": rows}


def check(reps: int = 20, preload: bool = False) -> dict:
    """At the chosen setting: AMS with the exact guide and with x (n = 200, 5% removed per step), region shares
    and median exact log q in exact-guide states, and the R count in states harvested with the guide x."""
    ref = reference(preload)
    m, q = chosen_model(preload), ref["committor"]
    out = {"preload": preload, "p": ref["p"], "p_sde": ref.get("p_sde"),
           "p_chain_over_p_sde": ref.get("p_chain_over_p_sde")}
    ho = harvest_states(m, q, _rng("check-oracle-states", preload), **ORACLE)
    S = ho["states"]
    lq = q.log(S[:, 0], S[:, 1], S[:, 2])
    out["oracle_states"] = {**share_report(m, S), **pick_control(m, S),
                            "median_log_q": {nm: (float(np.median(lq[mk])) if mk.any() else None) for nm in REGIONS
                                             for mk in [region(m, nm, S[:, 0], S[:, 1], S[:, 2])]}}
    rl = lq[bottleneck(m, S)]
    out["oracle_states"]["R_log_q_percentiles_5_50_95"] = [float(v) for v in np.percentile(rl, [5, 50, 95])]
    hx = harvest_states(m, diffusion_core.x_score, _rng("x-states", preload), **HARVEST)
    out["x_harvest"] = {**share_report(m, hx["states"]), "runs": len(hx["values"]),
                        "median_over_p": float(np.median(hx["values"])/ref["p"])}
    for key, score in (("oracle", q), ("x", diffusion_core.x_score)):
        rows = ams_runs(m, score, range(reps), key=("check", key, preload))
        out[key] = _summary([r["value"] for r in rows], ref["p"], [r["seconds"] for r in rows],
                            [r["steps"] for r in rows])
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("one", "scan", "scan-shares", "scan-damage", "select", "ref", "check",
                                        "validate", "labels", "damage"))
    ap.add_argument("--variant", default="kick")
    ap.add_argument("--set", nargs="*", default=[], help="key=value grid values (one), e.g. k=100 gate_len=0.05")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--eps", type=float, default=0.2)
    ap.add_argument("--n", type=int, default=2_000_000)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--only", type=int, default=None)
    ap.add_argument("--preload", action="store_true", help="chosen setting with the optional loading phase")
    a = ap.parse_args(argv)
    # Work through the imported module, so that nothing pickled refers to ``__main__``.
    from studies.rare_events import gated_diffusion as mod
    if a.command == "one":
        v = {kv.split("=")[0]: float(kv.split("=")[1]) for kv in a.set}
        print(json.dumps(mod._row(mod.references(mod.grid_model(a.variant, **v), sde=True))))
    elif a.command == "scan":
        mod.scan(a.procs)
    elif a.command == "scan-shares":
        mod.scan_shares(a.procs)
    elif a.command == "scan-damage":
        mod.scan_damage(a.procs, only=a.only)
    elif a.command == "select":
        res = mod.select()
        print(json.dumps({k_: v for k_, v in res.items() if k_ != "tables"}))
        for t in res["tables"]:
            print(json.dumps({k_: t[k_] for k_ in ("variant", "grid", "r_share", "checks", "qualifies")}))
    elif a.command == "ref":
        print(json.dumps(mod._row(mod.reference(a.preload))))
    elif a.command == "validate":
        print(json.dumps(mod.validate(a.eps, a.n, a.procs, a.preload), indent=1))
    elif a.command == "labels":
        res = mod.labels(procs=a.procs)
        (mod.OUT/"labels.json").write_text(json.dumps(res, indent=1))
        print(json.dumps({k_: v for k_, v in res.items() if k_ != "rows"}, indent=1))
    elif a.command == "damage":
        print(json.dumps(mod.damage(a.preload, a.reps, a.procs), indent=1))
    else:
        print(json.dumps(mod.check(a.reps, a.preload), indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
