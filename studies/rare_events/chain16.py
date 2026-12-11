"""16-site chain: a stochastic Allen-Cahn chain with a timed nucleation protocol (report sections 4.5 and 4.6).

Each Euler-Maruyama step (dt = 0.01) from X = -1 updates
    X_i <- X_i + [kappa (X_{i+1} - 2 X_i + X_{i-1}) + X_i - X_i^3 + g_i(t_s)] dt + sqrt(2 eps dt) xi_i,
with free (Neumann) or periodic ends. The forcing g is a uniform bias below the spinodal 2/sqrt(27) plus
localized pulses (``Pulse``) during the gate. Failure is mean_i X_i(T) > ``threshold`` (0.5). The reference p
comes from plain Monte Carlo (``chain16_mc``) because no reduced exact solver exists.

``Env`` is the public simulator used by the learners. The forcing and drift are hidden (``_hidden`` is for the
reference and tests only). ``ams`` runs AMS on ``Env.advance``, ``HAND`` holds the hand-built guides, and
``seed_of`` and ``route_label`` give where and when the chain nucleated. Library module (no command line).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace

import numpy as np

from stochsim.streams import derive_seed
from studies.rare_events.common import SEED_KEYS

ROOT = 20261208
D = 16
PROFILE = (0.5, 1.0, 0.5)          # pulse weight on sites c-1, c, c+1
SPINODAL = 2.0/math.sqrt(27.0)     # uniform field above which the -1 well disappears (0.3849)
PHASES = ("rest", "gate", "drive")


def rng(*key) -> np.random.Generator:
    return np.random.default_rng(derive_seed(ROOT, SEED_KEYS["chain16"], *key))


# Hidden specification

@dataclass(frozen=True)
class Pulse:
    site: int
    amp: float
    t_on: float
    t_off: float


@dataclass(frozen=True)
class Spec:
    kappa: float = 2.0
    eps: float = 0.1
    h: float = 0.3                 # uniform bias, on for t >= t_bias
    t_bias: float = 1.0
    pulses: tuple = ()
    d: int = D
    dt: float = 0.01
    steps: int = 500
    threshold: float = 0.5
    bc: str = "neumann"
    x_start: float = -1.0

    def __post_init__(self):
        if self.bc not in ("neumann", "periodic"):
            raise ValueError(self.bc)
        if not 0 <= self.h < SPINODAL:
            raise ValueError("bias must be below the spinodal")

    @property
    def noise_scale(self) -> float:
        return math.sqrt(2*self.eps*self.dt)

    @property
    def horizon(self) -> float:
        return self.steps*self.dt

    def step_of(self, t: float) -> int:
        return int(round(t/self.dt))

    def forcing(self) -> np.ndarray:
        """(steps, d): g_i(t_s) at the left end t_s = s dt of each step."""
        t = np.arange(self.steps)*self.dt
        G = np.zeros((self.steps, self.d))
        G[t + 1e-9 >= self.t_bias] += self.h
        for p in self.pulses:
            on = (t + 1e-9 >= p.t_on) & (t + 1e-9 < p.t_off)
            for off, wgt in zip((-1, 0, 1), PROFILE):
                j = p.site + off
                if self.bc == "periodic":
                    j %= self.d
                if 0 <= j < self.d:
                    G[on, j] += p.amp*wgt
        return G

    def gate_steps(self) -> tuple[int, int]:
        """[first, last) step of the gate: from the first pulse on to the last pulse off."""
        if not self.pulses:
            s = self.step_of(self.t_bias)
            return s, s
        return (self.step_of(min(p.t_on for p in self.pulses)), self.step_of(max(p.t_off for p in self.pulses)))

    def phases(self) -> np.ndarray:
        """(steps + 1,) public phase code of each time index: 0 rest, 1 gate, 2 drive (after the gate)."""
        a, b = self.gate_steps()
        s = np.arange(self.steps + 1)
        return np.where(s < a, 0, np.where(s < b, 1, 2)).astype(np.int8)

    def site_coef(self) -> np.ndarray:
        """Coefficient of X_i in kappa * Laplacian + X: 1 - 2 kappa (1 - kappa at Neumann ends)."""
        c = np.full(self.d, 1.0 - 2*self.kappa)
        if self.bc == "neumann":
            c[0] = c[-1] = 1.0 - self.kappa
        return c


def _hidden(sp: Spec):
    """Drift F(X, step) with X (..., d): used by the reference and tests only."""
    G = sp.forcing()
    k = sp.kappa
    periodic = sp.bc == "periodic"

    def F(X, step):
        X = np.asarray(X, float)
        L = np.empty_like(X)
        if periodic:
            L[:] = np.roll(X, 1, -1) + np.roll(X, -1, -1) - 2*X
        else:
            L[..., 1:-1] = X[..., 2:] + X[..., :-2] - 2*X[..., 1:-1]
            L[..., 0] = X[..., 1] - X[..., 0]
            L[..., -1] = X[..., -2] - X[..., -1]
        return k*L + X - X**3 + G[int(step)]
    return F


#: System used in the report. Pulse amplitudes are 0.6 times the deterministic persistence-critical
#: amplitude (``chain16_eval.persist_amp``), stored to full precision.
CHOSEN: Spec | None = Spec(kappa=4.0, eps=0.017, h=0.3, t_bias=1.0,
                           pulses=(Pulse(4, 3.9628176324069497, 1.0, 1.4), Pulse(11, 3.6380781814455982, 1.4, 1.8)))


def spec(**override) -> Spec:
    if CHOSEN is None and not override:
        raise RuntimeError("no design chosen yet")
    base = CHOSEN if CHOSEN is not None else Spec()
    return replace(base, **override)


# Learner interface

class Env:
    """Public simulator. Attributes: d, steps, dt, horizon, noise_scale, threshold, x0, gate (first, last step of
    the gate), phase_codes (per time index 0..steps: 0 rest, 1 gate, 2 drive), name. Methods: observable (spatial
    mean), failed, time, phase, reset, advance, step, simulate, monte_carlo."""
    __slots__ = ("d", "steps", "dt", "horizon", "noise_scale", "threshold", "x0", "gate", "phase_codes", "name",
                 "_F")

    def __init__(self, sp: Spec, name: str = "chain16"):
        self.name = name
        self.d, self.steps, self.dt, self.horizon = sp.d, sp.steps, sp.dt, sp.horizon
        self.noise_scale = sp.noise_scale
        self.threshold = sp.threshold
        self.x0 = np.full(sp.d, sp.x_start)
        self.gate = sp.gate_steps()
        self.phase_codes = sp.phases()
        self._F = _hidden(sp)

    def observable(self, X) -> np.ndarray:
        return np.asarray(X, float).mean(axis=-1)

    def failed(self, X) -> np.ndarray:
        return self.observable(X) > self.threshold

    def time(self, step) -> np.ndarray:
        return np.asarray(step)*self.dt

    def phase(self, step) -> np.ndarray:
        return self.phase_codes[np.asarray(step)]

    def reset(self, n: int) -> np.ndarray:
        return np.tile(self.x0, (n, 1))

    def advance(self, X, step: int, control, noise) -> np.ndarray:
        """One step from time index ``step``: X + (F(X, t) + control) dt + sqrt(2 eps dt) noise, with the caller's
        drift ``control`` (rows, or None) and standard-normal ``noise``. F is applied inside, never returned."""
        X = np.asarray(X, float)
        b = self._F(X, step)
        if control is not None:
            b = b + control
        return X + b*self.dt + self.noise_scale*np.asarray(noise, float)

    def step(self, X, step: int, r: np.random.Generator) -> np.ndarray:
        X = np.asarray(X, float)
        return self.advance(X, step, None, r.standard_normal(X.shape))

    def simulate(self, states, start, noise) -> np.ndarray:
        """Paths from ``states`` (k, d) at time indices ``start`` (k,) to the horizon. ``noise`` (k, steps, d): row s
        drives step s -> s + 1. Returns (k, steps + 1, d). Entries before a path's start repeat its start state."""
        states = np.asarray(states, float).reshape(-1, self.d)
        start = np.asarray(start, np.int64).reshape(-1)
        k = len(states)
        order = np.argsort(start, kind="stable")
        first = start[order]
        X = states[order].copy()
        nz = noise[order]
        out = np.empty((k, self.steps + 1, self.d))
        out[:] = X[:, None, :]
        for s_ in range(int(first[0]) if k else self.steps, self.steps):
            a = int(np.searchsorted(first, s_, side="right"))
            X[:a] = self.advance(X[:a], s_, None, nz[:a, s_])
            out[:a, s_ + 1] = X[:a]
        res = np.empty_like(out)
        res[order] = out
        return res

    def monte_carlo(self, n: int, r: np.random.Generator, *, start=None, step0: int = 0, chunk: int = 20_000) -> dict:
        t0 = time.perf_counter()
        start = self.x0 if start is None else np.asarray(start, float)
        hits = 0
        for lo in range(0, n, chunk):
            k = min(chunk, n - lo)
            X = np.tile(start, (k, 1))
            for s_ in range(step0, self.steps):
                X = self.step(X, s_, r)
            hits += int(np.sum(self.failed(X)))
        p = hits/n
        return {"n": n, "hits": hits, "p": p, "se": math.sqrt(max(p*(1 - p), 0.0)/n),
                "seconds": time.perf_counter() - t0}


def make_env(**override) -> Env:
    return Env(spec(**override))


# AMS (highdim_core.ams on Env.advance)

def path_scores(env: Env, score, traj: np.ndarray, first_step: int = 0) -> np.ndarray:
    """Guide value at every time index of trajectories (k, L, d) covering first_step..first_step+L-1.

        Failure at the horizon gets +inf. ``score(X, t)``: X (..., d), t (...) times -> (...).
    """
    steps = first_step + np.arange(traj.shape[1])
    t = np.broadcast_to(steps*env.dt, traj.shape[:2])
    values = np.array(score(traj, t), dtype=float)
    if steps[-1] == env.steps:
        values[env.failed(traj[:, -1]), -1] = np.inf
    return values


def _noise(r: np.random.Generator, env: Env, start) -> np.ndarray:
    noise = np.zeros((len(start), env.steps, env.d))
    for row, j in enumerate(start):
        noise[row, j:] = r.standard_normal((env.steps - j, env.d))
    return noise


@dataclass
class Run:
    value: float
    steps: int
    seconds: float
    iterations: int
    hits: np.ndarray = field(default=None, repr=False)   # (m, steps + 1, d) final failing paths (for routes)


def ams(env: Env, n: int, score, r: np.random.Generator, *, kill: float = 0.05,
        max_iterations: int = 200_000, keep_hits: bool = False) -> Run:
    """Generalized AMS with ties (``highdim_core.ams``, at least ceil(kill n) killed per iteration). The estimate is
    (prod over iterations of (1 - killed/n)) * (fraction of final paths that fail). Cost in chain steps."""
    clock = time.perf_counter()
    k = max(1, int(math.ceil(kill*n)))
    N = env.steps
    traj = env.simulate(env.reset(n), np.zeros(n, dtype=np.int64), r.standard_normal((n, N, env.d)))
    S = path_scores(env, score, traj)
    best = S.max(axis=1)
    cost, log_weight, it = n*N, 0.0, 0
    while True:
        z = np.partition(best, k - 1)[k - 1]
        if z == np.inf:
            break
        if it >= max_iterations:
            raise RuntimeError("AMS did not finish")
        killed = np.flatnonzero(best <= z)
        if len(killed) == n:
            return Run(0.0, cost, time.perf_counter() - clock, it, traj[:0] if keep_hits else None)
        survivors = np.flatnonzero(best > z)
        log_weight += math.log1p(-len(killed)/n)
        parents = survivors[r.integers(len(survivors), size=len(killed))]
        branch = np.argmax(S[parents] > z, axis=1).astype(np.int64)
        traj[killed], S[killed] = traj[parents], S[parents]
        resume = branch < N
        if resume.any():
            ids, js = killed[resume], branch[resume]
            new = env.simulate(traj[ids, js], js, _noise(r, env, js))
            for row, (i, j) in enumerate(zip(ids, js)):
                traj[i, j + 1:] = new[row, j + 1:]
                S[i, j + 1:] = path_scores(env, score, new[row:row + 1, j + 1:], j + 1)[0]
            cost += int(np.sum(N - js))
        best[killed] = S[killed].max(axis=1)
        it += 1
    hit = best == np.inf
    return Run(math.exp(log_weight)*float(np.mean(hit)), cost, time.perf_counter() - clock, it,
               traj[hit].copy() if keep_hits else None)


# Hand-built guides (public information only)

@dataclass(frozen=True)
class Mean:
    """The failure observable: the spatial mean."""

    def __call__(self, X, t):
        return np.asarray(X, float).mean(axis=-1)


@dataclass(frozen=True)
class GatedMean:
    """The spatial mean once the gate has closed (public phase schedule), else a constant below any value."""
    t_close: float
    low: float = -100.0

    def __call__(self, X, t):
        m = np.asarray(X, float).mean(axis=-1)
        return np.where(np.asarray(t, float) + 1e-9 >= self.t_close, m, self.low)


def max_subarray(X) -> np.ndarray:
    """max over contiguous site windows [a, b] of sum_{i=a..b} X_i (Kadane, vectorized over leading axes): the
    signed mass of the largest +1 domain (a +1 site counts +1, a -1 site -1), continuous in X."""
    X = np.asarray(X, float)
    cur = X[..., 0].copy()
    best = cur.copy()
    for i in range(1, X.shape[-1]):
        cur = np.maximum(cur, 0.0) + X[..., i]
        np.maximum(best, cur, out=best)
    return best


@dataclass(frozen=True)
class Domain:
    """Hand-built guide: the signed mass of the largest contiguous +1 domain (``max_subarray``).

        A failing path has domain mass > d * threshold. It ranks a real nucleus above a diffuse rise of the mean.
    """

    def __call__(self, X, t):
        return max_subarray(X)


HAND = ("mean", "gated", "domain")


def hand_score(env: Env, name: str):
    if name == "mean":
        return Mean()
    if name == "gated":
        return GatedMean(env.gate[1]*env.dt)
    if name == "domain":
        return Domain()
    raise ValueError(name)


# Routes (where and when nucleation happened)

def seed_of(last_nonpos: np.ndarray, final: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Nucleation seed of each path: among the sites positive at the horizon, the one whose last non-positive time
    index is earliest (it became permanently positive first). ``last_nonpos`` (k, d) int time indices, ``final``
    (k, d) states at the horizon. Returns (site, time index of the up-crossing = last_nonpos + 1). Ties (several
    sites crossing in the same step) go to the lowest site index. Paths must have a positive site at the horizon."""
    big = np.iinfo(np.int64).max - 1
    lt = np.where(final > 0, last_nonpos.astype(np.int64), big)
    site = np.argmin(lt, axis=1)
    return site, lt[np.arange(len(site)), site] + 1


def last_nonpos_of(traj: np.ndarray) -> np.ndarray:
    """(k, d): last time index at which each site was <= 0, from full trajectories (k, steps + 1, d)."""
    neg = traj <= 0
    L = traj.shape[1]
    rev = np.argmax(neg[:, ::-1, :], axis=1)        # distance from the end to the last non-positive index
    out = (L - 1 - rev).astype(np.int64)
    out[~neg.any(axis=1)] = -1
    return out


def n_domains(final: np.ndarray) -> np.ndarray:
    """Number of contiguous runs of positive sites (open chain) at the horizon."""
    pos = np.asarray(final) > 0
    starts = pos[..., 1:] & ~pos[..., :-1]
    return starts.sum(axis=-1) + pos[..., 0]


def route_label(sp: Spec, site: np.ndarray, step: np.ndarray) -> np.ndarray:
    """Route of each nucleation seed: 'p<k>' if within one site of pulse k's centre, 'end' if within two sites of a
    free end (sites 0, 1, d-2, d-1), else 'bulk'. Suffixed by the phase of the step that produced the up-crossing
    (the step from time index step - 1 to step, whose forcing is G[step - 1]): 'rest', 'gate' or 'drive'."""
    site, step = np.asarray(site), np.asarray(step)
    where = np.full(site.shape, "bulk", dtype=object)
    if sp.bc == "neumann":
        where[(site <= 1) | (site >= sp.d - 2)] = "end"
    for k_, p in enumerate(sp.pulses):
        dist = np.abs(site - p.site)
        if sp.bc == "periodic":
            dist = np.minimum(dist, sp.d - dist)
        where[dist <= 1] = f"p{k_}"
    ph = sp.phases()[np.clip(step - 1, 0, sp.steps)]
    return np.array([f"{w}/{PHASES[q]}" for w, q in zip(where, ph)], dtype=object)
