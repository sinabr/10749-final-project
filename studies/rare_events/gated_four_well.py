"""Gated four-well diffusion: a continuous test system whose dominant route crosses in a brief time gate.

Not used for a report figure. ``harvest_states`` (states visited during guided AMS runs) is shared with the gated
diffusion (``gated_diffusion``, the system of Sections 4.3 to 4.5), whose SDE reference uses the same closed-form
terminal layer.

The system is ``four_well.FourWell`` plus a gate, a short shear kick in x proportional to y:

    dX = (-grad V(X) + h(t) u + g(t) (y, 0)) dt + sqrt(2 eps) dW,
    V(x, y) = (1 - b y) (x^2 - 1)^2 + w (y^2 - 1)^2 + a y + c x y,

with h(t) = h0 on the pulse [t1, t2), g(t) = g0 on the gate [g1, g2), g1 >= t2. Paths start at (-1, -1) and fail
if x > 0.5 at T. The shear pushes right only in the upper row, so the gate opens only the upper route.

``references`` solves the backward Kolmogorov equation for q. Near T it uses the fixed-drift Gaussian closed form,
and while the gate is on it uses central differences in x on a refined grid to avoid numerical diffusion.
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.special import log_ndtr

from . import diffusion_core, four_well
from .four_well import BOX, FourWell

PHASES = ("before", "pulse", "wait", "gate", "after")
BAND = (-0.6, 0.0)       # approach band of the bottleneck region
TAU0 = 0.02              # terminal layer handled in closed form


# --------------------------------------------------------------------------- model

@dataclass(frozen=True)
class GatedFourWell(FourWell):
    """FourWell with a shear gate. Protocol mode code: bit 0 = pulse on, bit 1 = gate on.

    ``four_well.simulate`` and ``four_well.ams`` work unchanged. For exact values use ``references`` below, since
    ``diffusion_core.solve_committor`` assumes two modes.
    """
    b: float = 0.0
    a: float = 0.5
    w: float = 0.8
    h0: float = 2.0
    gate: tuple[float, float] = (2.0, 2.1)
    g0: float = 8.0

    def __post_init__(self) -> None:
        for name, v in (("horizon", self.horizon), ("pulse start", self.pulse[0]), ("pulse end", self.pulse[1]),
                        ("gate start", self.gate[0]), ("gate end", self.gate[1])):
            if abs(v/self.dt - round(v/self.dt)) > 1e-9:
                raise ValueError(f"{name} must be a multiple of dt")
        if not (self.pulse[0] < self.pulse[1] <= self.gate[0] < self.gate[1] <= self.horizon - TAU0):
            raise ValueError("need pulse before gate, and the gate closed at least TAU0 before the horizon")

    def tilt(self, t) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        e = 1e-9  # edges are multiples of dt. Guard against float noise in t = step*dt
        pulse = (t >= self.pulse[0] - e) & (t < self.pulse[1] - e)
        gate = (t >= self.gate[0] - e) & (t < self.gate[1] - e)
        return pulse.astype(np.int64) + 2*gate.astype(np.int64)

    def step_tilts(self) -> np.ndarray:
        s = np.arange(self.steps)
        r = lambda v: round(v/self.dt)
        pulse = (s >= r(self.pulse[0])) & (s < r(self.pulse[1]))
        gate = (s >= r(self.gate[0])) & (s < r(self.gate[1]))
        return pulse.astype(np.int64) + 2*gate.astype(np.int64)

    def drift(self, x, y, h):
        code = int(h)
        hp = self.h0 if code & 1 else 0.0
        g = x*x - 1.0
        bx = -4.0*x*g*(1.0 - self.b*y) - self.c*y + hp*self.ux
        if code & 2:
            bx = bx + self.g0*y
        by = self.b*g*g - 4.0*self.w*y*(y*y - 1.0) - self.a - self.c*x + hp*self.uy
        return bx, by

    def upper_left_well(self) -> tuple[float, float]:
        """Minimum of V near (-1, +1) (no pulse, no gate), by a short gradient descent."""
        x, y = -1.0, 1.0
        for _ in range(20_000):
            bx, by = self.drift(x, y, 0)
            x, y = x + 1e-3*bx, y + 1e-3*by
        return float(x), float(y)


def phase_index(model: GatedFourWell, t) -> np.ndarray:
    """0..4 = before / pulse / wait / gate / after."""
    t = np.asarray(t, dtype=float) + 1e-9
    return np.searchsorted(np.array([model.pulse[0], model.pulse[1], model.gate[0], model.gate[1]]), t, side="right")


def bottleneck(model: GatedFourWell, S: np.ndarray) -> np.ndarray:
    """Gate open, upper-left, x in the approach band. ``S``: rows (x, y, t)."""
    return ((phase_index(model, S[:, 2]) == 3) & (S[:, 1] > 0) & (S[:, 0] > BAND[0]) & (S[:, 0] < BAND[1]))


# --------------------------------------------------------------------------- exact references

@dataclass(frozen=True)
class GateCommittor(diffusion_core.Committor):
    """``diffusion_core.Committor`` on t in [0, T - tau0] (every PDE slice stored) + the closed-form terminal layer."""
    model: GatedFourWell = None

    def log(self, x, y, t) -> np.ndarray:
        x, y, t = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float), np.asarray(t, float))
        out = np.array(diffusion_core.Committor.log(self, x, y, t), dtype=float)
        late = t > self.t[-1] + 1e-12
        if late.any():
            out[late] = terminal_log_q(self.model, x[late], y[late], self.model.horizon - t[late], self.floor)
        return out

    __call__ = log


def terminal_log_q(model, x, y, tau, floor: float = -690.0) -> np.ndarray:
    """log P(X_T > threshold | state (x, y), time tau left), fixed-drift Gaussian. tau = 0 gives the indicator."""
    x, y, tau = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float), np.asarray(tau, float))
    bx, _ = model.drift(x, y, int(model.tilt(model.horizon - 0.5*TAU0)))
    pos = tau > 1e-12
    safe = np.where(pos, tau, 1.0)
    val = log_ndtr((x + bx*safe - model.threshold)/np.sqrt(2*model.eps*safe))
    val = np.where(pos, val, np.where(x > model.threshold, 0.0, floor))
    return np.maximum(val, floor)


def _grid(spacing: float, refine: int = 1):
    """x grid with spacing ``spacing/refine`` (the kick advects in x), y grid with ``spacing``."""
    (x_lo, x_hi), (y_lo, y_hi) = BOX
    x = np.linspace(x_lo, x_hi, int(round((x_hi - x_lo)/spacing))*refine + 1)
    y = np.linspace(y_lo, y_hi, int(round((y_hi - y_lo)/spacing)) + 1)
    return x, y


def generator(model: GatedFourWell, code: int, x: np.ndarray, y: np.ndarray) -> sparse.csc_matrix:
    """As ``diffusion_core.generator`` (reflecting box), except in x while the gate is on.

    With the gate on, x uses the hybrid scheme with diffusion eps * max(1, |Pe|), Pe = b dx / (2 eps). This is
    central differences where |Pe| <= 1 and upwind elsewhere. Exponential fitting would add diffusion and inflate
    the gate-crossing probability. Choose ``refine`` so that g0 dx / (2 eps) < 1.
    """
    if not code & 2:
        return diffusion_core.generator(model, code, x, y)
    X, Y = np.meshgrid(x, y, indexing="ij")
    bx, by = model.drift(X, Y, code)
    nx, ny = X.shape
    index = np.arange(nx*ny).reshape(nx, ny)
    rows, cols, vals = [], [], []
    for b, d, axis in ((bx, x[1] - x[0], 0), (by, y[1] - y[0], 1)):
        pe = b*d/(2*model.eps)
        if axis == 0:
            fitted = np.maximum(1.0, np.abs(pe))
        else:
            small = np.abs(pe) < 1e-8
            fitted = np.where(small, 1.0, pe/np.tanh(np.where(small, 1.0, pe)))
        up, down = model.eps*(fitted + pe)/d**2, model.eps*(fitted - pe)/d**2
        n = X.shape[axis]
        idx = np.moveaxis(index, axis, 0)
        up, down = np.moveaxis(up, axis, 0).copy(), np.moveaxis(down, axis, 0).copy()
        up[0] += down[0]
        down[-1] += up[-1]
        for sl_from, sl_to, coef in ((slice(0, n - 1), slice(1, n), up[:-1]),
                                     (slice(1, n), slice(0, n - 1), down[1:])):
            rows.append(idx[sl_from].ravel())
            cols.append(idx[sl_to].ravel())
            vals.append(coef.ravel())
    rows, cols, vals = np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)
    off = sparse.coo_matrix((vals, (rows, cols)), shape=(nx*ny, nx*ny)).tocsr()
    return (off - sparse.diags(np.asarray(off.sum(axis=1)).ravel())).tocsc()


def auto_refine(model: GatedFourWell, spacing: float, pe_max: float = 1.05) -> int:
    """Smallest power-of-two x refinement with gate Peclet number g0 dx / (2 eps) <= pe_max (central in x)."""
    r = 1
    while abs(model.g0)*(spacing/r)/(2*model.eps) > pe_max and r < 64:
        r *= 2
    return r


def substeps(model: GatedFourWell, code: int, dtau: float, tol: float) -> int:
    """Backward-Euler substeps per stored interval so that its numerical diffusion v^2 dt / 2 <= tol * eps,
    v = the protocol force (h0 |u| on the pulse, g0 * 1 on the gate at y = 1)."""
    v = max(model.h0*math.hypot(model.ux, model.uy) if code & 1 else 0.0, abs(model.g0) if code & 2 else 0.0)
    return max(1, int(math.ceil(dtau*v*v/(2*tol*model.eps) - 1e-9)))


def solve_committor(model: GatedFourWell, *, spacing: float = 0.025, dtau: float = 2.5e-3,
                    refine: int | None = None, tol: float = 0.03) -> GateCommittor:
    """Backward Kolmogorov equation by backward Euler, which preserves positivity. Every interval dtau is stored on
    the y-spacing grid in both coordinates, with finer substeps while a protocol force is on."""
    refine = refine or auto_refine(model, spacing)
    x, y = _grid(spacing, refine)
    for v in (*model.pulse, *model.gate, model.horizon, TAU0):
        if abs(v/dtau - round(v/dtau)) > 1e-9:
            raise ValueError("protocol edges, horizon and TAU0 must be multiples of dtau")
    n_tau, n0 = int(round(model.horizon/dtau)), int(round(TAU0/dtau))
    X, Y = np.meshgrid(x, y, indexing="ij")
    floor = -690.0
    q = np.exp(terminal_log_q(model, X.ravel(), Y.ravel(), TAU0, floor))
    eye = sparse.identity(len(q), format="csc")
    lus: dict = {}

    def keep(q_):
        lq = np.maximum(np.log(np.maximum(q_, 1e-300)), floor).reshape(len(x), len(y))
        return lq[::refine].astype(np.float32)

    stored = [keep(q)]
    for k in range(n0, n_tau):
        code = int(model.tilt(model.horizon - (k + 0.5)*dtau))
        ns = substeps(model, code, dtau, tol)
        if code not in lus:
            lus[code] = splu((eye - (dtau/ns)*generator(model, code, x, y)).tocsc())
        for _ in range(ns):
            q = lus[code].solve(q)
        stored.append(keep(q))
    times = model.horizon - dtau*np.arange(n0, n_tau + 1)
    times[-1] = 0.0
    return GateCommittor(x[::refine].copy(), y, times[::-1].copy(), np.stack(stored[::-1]), floor, model)


def references(model: GatedFourWell, *, spacing: float = 0.025, dtau: float = 2.5e-3,
               refine: int | None = None, tol: float = 0.03) -> dict:
    """Exact p, the committor, and the route x phase split of p (first entry into x >= 0 decides both)."""
    t0 = time.perf_counter()
    refine = refine or auto_refine(model, spacing)
    q = solve_committor(model, spacing=spacing, dtau=dtau, refine=refine, tol=tol)
    x, y = _grid(spacing, refine)
    X, Y = np.meshgrid(x, y, indexing="ij")
    absorb = (X >= 0).ravel()
    interior = ~absorb
    xb, yb = X.ravel()[absorb], Y.ravel()[absorb]
    w_direct = np.where(yb < 0, 1.0, np.where(yb == 0, 0.5, 0.0))
    routes = ("direct", "detour")
    keys = [(r, ph) for r in routes for ph in PHASES]
    n_tau = int(round(model.horizon/dtau))
    eye = sparse.identity(int(interior.sum()), format="csc")
    ops: dict = {}
    U = np.zeros((int(interior.sum()), len(keys)))  # u(., T) = 0, since x < 0 at T is not a failure
    for k in range(n_tau):
        t_mid = model.horizon - (k + 0.5)*dtau
        code = int(model.tilt(t_mid))
        ns = substeps(model, code, dtau, tol)
        d = dtau/ns
        if code not in ops:
            L = generator(model, code, x, y).tocsr()
            ops[code] = (splu((eye - d*L[interior][:, interior]).tocsc()), L[interior][:, absorb].tocsr())
        lu, Lib = ops[code]
        ph = PHASES[int(phase_index(model, t_mid))]
        for i in range(ns):
            t_new = max(model.horizon - k*dtau - (i + 1)*d, 0.0)
            q_b = q.q(xb, yb, np.full(len(xb), t_new))
            src = {"direct": d*(Lib @ (q_b*w_direct)), "detour": d*(Lib @ (q_b*(1.0 - w_direct)))}
            for j, (r, ph_) in enumerate(keys):
                if ph_ == ph:
                    U[:, j] += src[r]
            live = np.flatnonzero(np.abs(U).max(axis=0) > 0)
            if len(live):
                U[:, live] = lu.solve(U[:, live])
    i0 = np.flatnonzero(interior)
    xi, yi = X.ravel()[i0], Y.ravel()[i0]
    j0 = int(np.argmin((xi - model.x0[0])**2 + (yi - model.x0[1])**2))
    p = q.probability(model)
    by_phase = {f"{r}/{ph}": float(U[j0, j]) for j, (r, ph) in enumerate(keys)}
    split = {r: sum(by_phase[f"{r}/{ph}"] for ph in PHASES) for r in routes}
    total = sum(split.values())
    ul = model.upper_left_well()
    return {"model": asdict(model), "p": p, "split": split, "by_phase": by_phase,
            "sum_over_p": total/p if p > 0 else None,
            "gated_share": (by_phase["detour/gate"] + by_phase["detour/after"])/total if total > 0 else None,
            "upper_left_well": ul, "log_q_ul_gate_open": float(q.log(ul[0], ul[1], model.gate[0])),
            "log_q_ul_pulse_end": float(q.log(ul[0], ul[1], model.pulse[1])),
            "numerics": dict(spacing=spacing, dtau=dtau, refine=refine, tol=tol,
                             gate_substeps=substeps(model, 2, dtau, tol),
                             gate_peclet=abs(model.g0)*(spacing/refine)/(2*model.eps)),
            "seconds": time.perf_counter() - t0, "committor": q}


def _row(res: dict) -> dict:
    return {k: v for k, v in res.items() if k != "committor"}


# --------------------------------------------------------------------------- simulation helpers

def monte_carlo(model: GatedFourWell, n: int, rng: np.random.Generator, *, chunk: int = 100_000) -> dict:
    """Brute-force Euler-Maruyama Monte Carlo with the route x phase of the first entry into x >= 0."""
    t0 = time.perf_counter()
    codes, dt, sig = model.step_tilts(), model.dt, model.noise_scale
    step_phase = phase_index(model, (np.arange(model.steps) + 1)*dt)  # phase at the time a step lands
    counts = {f"{r}/{ph}": 0 for r in ("direct", "detour") for ph in PHASES}
    fails = 0
    for lo in range(0, n, chunk):
        m = min(chunk, n - lo)
        x, y = np.full(m, model.x0[0]), np.full(m, model.x0[1])
        entry = np.full(m, -1, dtype=np.int64)   # route*5 + phase of the first entry
        for s in range(model.steps):
            e = rng.standard_normal((2, m))
            bx, by = model.drift(x, y, codes[s])
            x, y = x + bx*dt + sig*e[0], y + by*dt + sig*e[1]
            new = (entry < 0) & (x >= 0)
            if new.any():
                entry[new] = 5*(y[new] > 0) + step_phase[s]
        fail = x > model.threshold
        fails += int(fail.sum())
        for code, c in zip(*np.unique(entry[fail], return_counts=True)):
            counts[f"{('direct', 'detour')[code//5]}/{PHASES[code % 5]}"] += int(c)
    p = fails/n
    se = lambda k: math.sqrt(max(k/n*(1 - k/n), 0.0)/n)
    return {"n": n, "p": p, "se": se(fails), "by_phase": {k: v/n for k, v in counts.items()},
            "by_phase_se": {k: se(v) for k, v in counts.items()}, "seconds": time.perf_counter() - t0}


class Harvest:
    """Wraps a guide and keeps a random subset of the (x, y, t) it is evaluated on."""

    def __init__(self, score, rng, keep: float, cap: int = 10**7):
        self.score, self.rng, self.keep, self.cap, self.rows, self.count = score, rng, keep, cap, [], 0

    def __call__(self, x, y, t):
        if self.count < self.cap:
            xf, yf, tf = (np.broadcast_to(v, np.shape(x)).ravel() for v in (x, y, t))
            sel = self.rng.random(xf.size) < self.keep
            self.rows.append(np.column_stack([xf[sel], yf[sel], tf[sel]]))
            self.count += int(sel.sum())
        return self.score(x, y, t)

    def states(self) -> np.ndarray:
        return np.concatenate(self.rows)[:self.cap] if self.rows else np.zeros((0, 3))


def harvest_states(model, guide, rng, *, runs: int, n: int, kill: float, keep: float, cap: int = 10**7) -> dict:
    """States visited during AMS runs guided by ``guide`` (stops early at ``cap`` states)."""
    h = Harvest(guide, rng, keep, cap)
    values, seconds = [], []
    for _ in range(runs):
        r = four_well.ams(model, n, h, rng, kill=kill)
        values.append(r.value)
        seconds.append(r.seconds)
        if h.count >= cap:
            break
    return {"states": h.states(), "values": values, "seconds": seconds}


def share_report(model, S: np.ndarray) -> dict:
    ph = phase_index(model, S[:, 2])
    return {"states": int(len(S)), "bottleneck": float(np.mean(bottleneck(model, S))),
            "bottleneck_count": int(np.sum(bottleneck(model, S))),
            "gate_window": float(np.mean(ph == 3)),
            "gate_upper_left": float(np.mean((ph == 3) & (S[:, 0] < 0) & (S[:, 1] > 0)))}
