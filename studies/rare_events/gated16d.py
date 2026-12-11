"""16-dimensional gated diffusion whose gate depends on a hidden slow coordinate u (report Section 4.5).

Hidden coordinates z = (x, u, y_1..y_14) are observed as X = Q z, with Q a fixed random orthogonal matrix. x follows
the gated diffusion's drift plus, while the gate [1.0, 1.03) is open, a kick g0 + beta * u. u is a slow hidden
coordinate (variant "ou": an OU process, variant "switch": a symmetric double well). The y are passive OU coordinates.
Failure: w . X_N > threshold with w = Q e_1. The failure observable never sees u, yet u sets the kick.

``Env`` (built by ``make_env``) is the public interface for learners: start state, protocol schedule, failure
observable, simulator and a black-box drift. ``_hidden`` is used only by the exact reference (``gated16d_reference``)
and tests. The hand-built guides (``HAND``) use only the public interface. This module has no command line.
"""
from __future__ import annotations

import functools
from dataclasses import dataclass, field

import numpy as np

from . import highdim_core, gated_diffusion
from stochsim.streams import derive_seed
from studies.rare_events.common import SEED_KEYS

ROOT = 20261207
D = 16
N_DECOY = 4
VARIANTS = ("ou", "switch")


def rng(*key) -> np.random.Generator:
    return np.random.default_rng(derive_seed(ROOT, SEED_KEYS["gated16d"], *key))


# --------------------------------------------------------------------------- hidden specification

@dataclass(frozen=True)
class Spec:
    variant: str
    g0: float                 # kick at u = 0 while the gate is open
    beta: float               # kick per unit u
    ku: float                 # OU stiffness ("ou") or well/ridge curvature ("switch")
    eps: float = 0.1
    u_ridge: float = 0.5      # switch only
    u_right: float = 1.0      # switch only
    q_key: str = "v1"
    kw: gated_diffusion.KickWell = field(default_factory=lambda: gated_diffusion.chosen_model(False))

    def __post_init__(self):
        if self.variant not in VARIANTS:
            raise ValueError(self.variant)
        if abs(self.kw.eps - self.eps) > 0:
            object.__setattr__(self, "kw", _with_eps(self.kw, self.eps))

    @property
    def ks(self) -> np.ndarray:
        rest = np.geomspace(0.25, 16.0, D - 2 - N_DECOY)
        return np.r_[np.full(N_DECOY, self.ku), rest]

    @functools.cached_property
    def _uknots(self):
        return gated_diffusion._knots([0.0, self.u_ridge, self.u_right], [self.ku, self.ku, self.ku])

    def u_force(self, u):
        u = np.asarray(u, float)
        if self.variant == "ou":
            return -self.ku*u
        return np.interp(u, *self._uknots)

    def x_force(self, x, u, code: int):
        f = self.kw.force(x, 0)
        return f + (self.g0 + self.beta*np.asarray(u, float)) if code else f


def _with_eps(kw, eps):
    from dataclasses import replace
    return replace(kw, eps=eps)


#: Settings used in the report: the top-ranked setting of each variant in the design scan of ``gated16d_eval``
#: (``scan`` / ``select``: p in [1e-8, 1e-6], at least half of p from paths with an extreme u, p closest to 1e-7).
#: Exact chain p: ou 1.196e-7, switch 1.060e-7.
CHOSEN: dict = {"ou": dict(ku=0.5, g0=0.0, beta=12.0), "switch": dict(ku=11.0, g0=3.0, beta=12.0)}


def spec(variant: str, **override) -> Spec:
    base = dict(CHOSEN.get(variant, {}))
    base.update(override)
    if not base:
        raise RuntimeError(f"no setting chosen for {variant}")
    return Spec(variant=variant, **base)


@functools.lru_cache(maxsize=16)
def _Q(q_key: str) -> np.ndarray:
    a = np.random.default_rng(derive_seed(ROOT, SEED_KEYS["gated16d"], "Q", q_key, D)).standard_normal((D, D))
    q, r = np.linalg.qr(a)
    return q*np.sign(np.diag(r))[None, :]


def _hidden(sp: Spec):
    """(Q, drift function in hidden coordinates), used only by the exact reference and tests."""
    Q = _Q(sp.q_key)
    ks = sp.ks

    def b(Z, code):
        B = np.empty_like(Z)
        B[..., 0] = sp.x_force(Z[..., 0], Z[..., 1], int(code))
        B[..., 1] = sp.u_force(Z[..., 1])
        B[..., 2:] = -ks*Z[..., 2:]
        return B
    return Q, b


# --------------------------------------------------------------------------- learner interface

class Env:
    """Public simulator. Attributes: d, steps, dt, horizon, noise_scale, codes (protocol code per step: 1 while
    the gate is open), gate (start, end step), x0, w, threshold. Methods: drift (black-box F), observable, failed,
    phase, reset, step, simulate, monte_carlo."""
    __slots__ = ("d", "steps", "dt", "horizon", "noise_scale", "codes", "gate", "x0", "w", "threshold", "_F",
                 "name")

    def __init__(self, sp: Spec, name: str):
        Q, b = _hidden(sp)
        kw = sp.kw
        self.name = name
        self.d, self.steps, self.dt, self.horizon = D, kw.steps, kw.dt, kw.horizon
        self.noise_scale = kw.noise_scale
        self.codes = kw.step_tilts()
        self.gate = (int(round(kw.gate[0]/kw.dt)), int(round(kw.gate[1]/kw.dt)))
        self.w = Q[:, 0].copy()
        self.threshold = kw.threshold
        self.x0 = kw.a*self.w

        def F(X, code):
            return b(np.asarray(X, float) @ Q, code) @ Q.T
        self._F = F

    def drift(self, X, code) -> np.ndarray:
        """Black-box drift F(X) under protocol code ``code`` (0 gate closed, 1 open)."""
        return self._F(X, code)

    def observable(self, X) -> np.ndarray:
        return np.asarray(X, float) @ self.w

    def failed(self, X) -> np.ndarray:
        return self.observable(X) > self.threshold

    def phase(self, step) -> np.ndarray:
        """0 before the gate, 1 while open, 2 after."""
        s = np.asarray(step)
        return np.where(s < self.gate[0], 0, np.where(s < self.gate[1], 1, 2))

    def reset(self, n: int) -> np.ndarray:
        return np.tile(self.x0, (n, 1))

    def step(self, X, step: int, r: np.random.Generator) -> np.ndarray:
        X = np.asarray(X, float)
        return X + self.drift(X, self.codes[step])*self.dt + self.noise_scale*r.standard_normal(X.shape)

    def advance(self, X, step: int, control, noise) -> np.ndarray:
        """One simulator step with an added drift ``control`` (rows) and the caller's standard-normal ``noise``:
        X + (F(X) + control) dt + sqrt(2 eps dt) noise. Learners access the simulator only through this method.
        F is applied inside and never returned."""
        X = np.asarray(X, float)
        b = self.drift(X, self.codes[step])
        if control is not None:
            b = b + control
        return X + b*self.dt + self.noise_scale*noise

    def simulate(self, states, start, noise) -> np.ndarray:
        return highdim_core.simulate(self, states, start, noise)

    def monte_carlo(self, n, r, **kw) -> dict:
        return highdim_core.monte_carlo(self, n, r, **kw)


def make_env(variant: str, **override) -> Env:
    return Env(spec(variant, **override), variant)


def ams(env: Env, n: int, score, r: np.random.Generator, *, kill: float = 0.05):
    return highdim_core.ams(env, n, score, r, kill=kill)


# --------------------------------------------------------------------------- hand-built guides (public information only)

@dataclass(frozen=True)
class Proj:
    """w . X, the failure observable."""
    w: np.ndarray

    def __call__(self, X, t):
        return np.asarray(X, float) @ self.w


@dataclass(frozen=True)
class GatedProj:
    """w . X once the gate has opened (protocol schedule), else a constant below any reachable value."""
    w: np.ndarray
    t_open: float
    low: float = -100.0

    def __call__(self, X, t):
        return np.where(np.asarray(t, float) + 1e-9 >= self.t_open, np.asarray(X, float) @ self.w, self.low)


@dataclass(frozen=True)
class KickForecast:
    """Kick-aware forecast of the failure observable, from the black-box drift only. Before and during the gate it is
    w.X + w.F_open(X) / k_hat, a Newton step to the gated equilibrium (k_hat = -d(w.F)/d(w.X) at the start state, by
    finite differences). After the gate it is w.X."""
    env: Env
    k_hat: float
    t_close: float

    def __call__(self, X, t):
        X = np.asarray(X, float)
        obs = X @ self.env.w
        fore = obs + (self.env.drift(X, 1) @ self.env.w)/self.k_hat
        return np.where(np.asarray(t, float) + 1e-9 < self.t_close, fore, obs)


def gate_push(env: Env, X) -> np.ndarray:
    """d(X) = w . [F_open(X) - F_closed(X)]: the extra push along w the open gate gives (public drift only)."""
    X = np.asarray(X, float)
    return (env.drift(X, 1) - env.drift(X, 0)) @ env.w


def k_hat(env: Env, h: float = 1e-4) -> float:
    Xp, Xm = env.x0 + h*env.w, env.x0 - h*env.w
    return -float(((env.drift(Xp[None], 0) - env.drift(Xm[None], 0)) @ env.w)[0])/(2*h)


def public_projection(env: Env, h: float = 1e-3, check: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """(A, c) with z = A X + c = (w . X, d(X)), the two public-drift features. grad d is taken by central differences
    at x0. Raises if d is not affine at ``check`` random states."""
    D_ = env.d
    E = np.eye(D_)
    gd = np.array([(gate_push(env, (env.x0 + h*E[i])[None]) - gate_push(env, (env.x0 - h*E[i])[None]))[0]/(2*h)
                   for i in range(D_)])
    c0 = float(gate_push(env, env.x0[None])[0] - gd @ env.x0)
    r = np.random.default_rng(0)
    Xr = env.x0 + 0.5*r.standard_normal((check, D_))
    if not np.allclose(gate_push(env, Xr), Xr @ gd + c0, atol=1e-8):
        raise ValueError("d(X) is not affine")
    return np.vstack([env.w, gd]), np.array([0.0, c0])


@dataclass(frozen=True)
class DForecast:
    """Two-feature hand-built guide from the public drift. Before the gate: the kick forecast with the gate push d
    replaced by a forecast of its value at the gate opening, d_hat = a_s + b_s d(X) (least squares on uncontrolled
    paths, per step). While open: the kick forecast. After: w . X."""
    env: Env
    k_hat: float
    a: np.ndarray            # (n_open,) forecast intercept per pre-gate step
    b: np.ndarray            # (n_open,) slope

    def __call__(self, X, t):
        X = np.asarray(X, float)
        env = self.env
        obs = X @ env.w
        step = np.rint(np.asarray(t, float)/env.dt).astype(np.int64)
        step = np.broadcast_to(step, obs.shape)
        closed = env.drift(X, 0) @ env.w
        d = (env.drift(X, 1) @ env.w) - closed
        s = np.clip(step, 0, len(self.a) - 1)
        pre = obs + (closed + self.a[s] + self.b[s]*d)/self.k_hat
        gate = obs + (closed + d)/self.k_hat
        return np.where(step < env.gate[0], pre, np.where(step < env.gate[1], gate, obs))


def fit_dforecast(env: Env, r: np.random.Generator, paths: int = 4000) -> tuple[np.ndarray, np.ndarray, int]:
    """Per pre-gate step s: least-squares d(X_open) ~ a_s + b_s d(X_s) on uncontrolled paths (simulator only).
    Returns (a, b, simulation steps used)."""
    n1 = env.gate[0]
    X = env.reset(paths)
    ds = np.empty((n1, paths))
    for s_ in range(n1):
        ds[s_] = gate_push(env, X)
        X = env.advance(X, s_, None, r.standard_normal(X.shape))
    d_open = gate_push(env, X)
    a, b = np.empty(n1), np.empty(n1)
    for s_ in range(n1):
        v = ds[s_].var()
        b[s_] = 0.0 if v < 1e-14 else np.cov(ds[s_], d_open, bias=True)[0, 1]/v
        a[s_] = d_open.mean() - b[s_]*ds[s_].mean()
    return a, b, paths*n1


HAND = ("proj", "gated", "kickfc", "dforecast")


def hand_score(env: Env, name: str):
    if name == "proj":
        return Proj(env.w.copy())
    if name == "gated":
        return GatedProj(env.w.copy(), env.gate[0]*env.dt)
    if name == "kickfc":
        return KickForecast(env, k_hat(env), env.gate[1]*env.dt)
    if name == "dforecast":
        a, b, _ = fit_dforecast(env, rng("dforecast-fit", env.name))
        return DForecast(env, k_hat(env), a, b)
    raise ValueError(name)
