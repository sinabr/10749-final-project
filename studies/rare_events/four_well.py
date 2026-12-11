"""Four-well diffusion with two failure routes, and the AMS used by every continuous system.

``ams`` (generalized AMS with ties) and ``simulate`` (vectorized Euler-Maruyama for any model with ``drift``,
``step_tilts``, ``steps``, ``dt`` and ``noise_scale``) are the sampler of the gated diffusion experiments (Sections 4.3
to 4.5). ``FourWell`` is a two-route test system and the base class of ``gated_four_well``.

System: dX = (-grad V(X) + h(t) u) dt + sqrt(2 eps) dW, V(x, y) = (1 - b y) (x^2 - 1)^2 + w (y^2 - 1)^2 + a y + c x y,
with four wells near (+-1, +-1). Paths start at (-1, -1) and fail if x > 0.5 at the horizon T. h(t) = h0 on the
pulse [t1, t2), else 0. A path takes the direct route if it first enters x >= 0 at y < 0, else the detour route.
Exact references come from the backward Kolmogorov equation (``diffusion_core.solve_committor``).

Commands (``python -m studies.rare_events.four_well ...``): ``scan`` (grid of parameters -> p and route split),
``one`` (a single setting, ``--set key=value ...``).
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
from dataclasses import asdict, dataclass, replace

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from . import diffusion_core


@dataclass(frozen=True)
class FourWell:
    eps: float = 0.1
    w: float = 1.0
    b: float = 0.0
    a: float = 0.0
    c: float = 0.0
    h0: float = 1.0
    ux: float = 0.0
    uy: float = 1.0
    pulse: tuple[float, float] = (0.5, 1.5)
    horizon: float = 3.0
    dt: float = 1e-3
    x0: tuple[float, float] = (-1.0, -1.0)
    threshold: float = 0.5

    @property
    def steps(self) -> int:
        return int(round(self.horizon/self.dt))

    @property
    def noise_scale(self) -> float:
        return math.sqrt(2*self.eps*self.dt)

    def tilt(self, t) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        return np.where((t >= self.pulse[0]) & (t < self.pulse[1]), self.h0, 0.0)

    def step_tilts(self) -> np.ndarray:
        s = np.arange(self.steps)
        on = (s >= round(self.pulse[0]/self.dt)) & (s < round(self.pulse[1]/self.dt))
        return np.where(on, self.h0, 0.0)

    def drift(self, x, y, h):
        g = x*x - 1.0
        bx = -4.0*x*g*(1.0 - self.b*y) - self.c*y + h*self.ux
        by = self.b*g*g - 4.0*self.w*y*(y*y - 1.0) - self.a - self.c*x + h*self.uy
        return bx, by


BOX = ((-2.0, 2.0), (-2.0, 2.0))
PHASES = ("before", "during", "after")


def _phase(model, t) -> str:
    return "before" if t < model.pulse[0] else ("during" if t < model.pulse[1] else "after")


def references(model: FourWell, *, spacing: float = 0.025, dtau: float = 2.5e-3, store_every: int = 4) -> dict:
    """Exact p, the committor, and the route split (direct is a first entry into x >= 0 at y < 0, detour at y > 0)."""
    t0 = time.perf_counter()
    q = diffusion_core.solve_committor(model, spacing=spacing, dtau=dtau, box=BOX, store_every=store_every)
    (x_lo, x_hi), (y_lo, y_hi) = BOX
    x = np.linspace(x_lo, x_hi, int(round((x_hi - x_lo)/spacing)) + 1)
    y = np.linspace(y_lo, y_hi, int(round((y_hi - y_lo)/spacing)) + 1)
    X, Y = np.meshgrid(x, y, indexing="ij")
    absorb = (X >= 0).ravel()
    interior = ~absorb
    weight = {"direct": np.where(Y < 0, 1.0, np.where(Y == 0, 0.5, 0.0)).ravel(),
              "detour": np.where(Y > 0, 1.0, np.where(Y == 0, 0.5, 0.0)).ravel()}
    n_tau = int(round(model.horizon/dtau))
    eye = sparse.identity(int(interior.sum()), format="csc")
    ops = {}
    for h in sorted({0.0, float(model.h0)}):
        L = diffusion_core.generator(model, h, x, y).tocsr()
        Lii, Lib = L[interior][:, interior], L[interior][:, absorb]
        ops[h] = (splu((eye - dtau*Lii).tocsc()), Lib.tocsr())
    # u(., T) = 0 on x < 0. One solve per (route, phase of the first entry).
    u = {(r, ph): np.zeros(int(interior.sum())) for r in weight for ph in PHASES}
    for k in range(n_tau):
        t_new = model.horizon - (k + 1)*dtau
        t_mid = model.horizon - (k + 0.5)*dtau
        lu, Lib = ops[float(model.tilt(t_mid))]
        q_b = q.q(X.ravel()[absorb], Y.ravel()[absorb], np.full(int(absorb.sum()), t_new))
        ph = _phase(model, t_mid)
        for key in u:
            rhs = u[key] + dtau*(Lib @ (q_b*weight[key[0]][absorb])) if key[1] == ph else u[key]
            u[key] = lu.solve(rhs)
    i0 = np.flatnonzero(interior)
    xi, yi = X.ravel()[i0], Y.ravel()[i0]
    j = int(np.argmin((xi - model.x0[0])**2 + (yi - model.x0[1])**2))
    p = q.probability(model)
    by_phase = {f"{r}/{ph}": float(u[(r, ph)][j]) for r, ph in u}
    split = {r: sum(by_phase[f"{r}/{ph}"] for ph in PHASES) for r in weight}
    return {"model": asdict(model), "p": p, "split": split, "by_phase": by_phase,
            "sum_over_p": sum(split.values())/p if p > 0 else None,
            "detour_share": split["detour"]/sum(split.values()) if sum(split.values()) > 0 else None,
            "seconds": time.perf_counter() - t0, "committor": q}


# --------------------------------------------------------------------------- simulation and AMS

def simulate(model, states: np.ndarray, start: np.ndarray, noise: np.ndarray) -> np.ndarray:
    """Euler-Maruyama paths from ``states`` (m, 2) at steps ``start`` (m,) to the horizon (as ``diffusion_core.simulate``,
    with the model's own drift). Returns (m, N+1, 2). Entries before a path's start repeat its starting state."""
    states = np.asarray(states, dtype=float).reshape(-1, 2)
    start = np.asarray(start, dtype=np.int64).reshape(-1)
    m, n_steps = len(states), model.steps
    order = np.argsort(start, kind="stable")
    first = start[order]
    xs, ys = states[order, 0].copy(), states[order, 1].copy()
    sn = model.noise_scale*noise[order]
    out = np.empty((m, n_steps + 1, 2))
    out[:] = states[order][:, None, :]
    h, dt = model.step_tilts(), model.dt
    for s_ in range(int(first[0]) if m else n_steps, n_steps):
        a = int(np.searchsorted(first, s_, side="right"))
        bx, by = model.drift(xs[:a], ys[:a], h[s_])
        xs[:a], ys[:a] = xs[:a] + bx*dt + sn[:a, s_, 0], ys[:a] + by*dt + sn[:a, s_, 1]
        out[:a, s_ + 1, 0], out[:a, s_ + 1, 1] = xs[:a], ys[:a]
    result = np.empty_like(out)
    result[order] = out
    return result


@dataclass
class Run:
    value: float
    steps: int
    seconds: float
    iterations: int
    paths: np.ndarray | None = None  # final trajectories (n, N+1, 2), if kept
    hits: np.ndarray | None = None   # which final paths reached the target


def ams(model, n: int, score, rng: np.random.Generator, *, kill: float = 0.05, keep_paths: bool = False,
        max_iterations: int = 200_000) -> Run:
    """Generalized AMS with ties (as ``diffusion_core.ams``), killing at least ceil(kill*n) paths per iteration.

    ``score(x, y, t)`` is the guide: larger is closer to failure, and the target (x > threshold at step N) gets +inf.
    Returns weight * fraction at the target, with cost in Euler-Maruyama steps.
    """
    clock = time.perf_counter()
    k = max(1, int(math.ceil(kill*n)))
    n_steps = model.steps
    traj = simulate(model, np.tile(model.x0, (n, 1)), np.zeros(n, dtype=np.int64), rng.standard_normal((n, n_steps, 2)))
    S = diffusion_core.path_scores(model, score, traj)
    best = S.max(axis=1)
    cost, log_weight, it = n*n_steps, 0.0, 0
    while True:
        z = np.partition(best, k - 1)[k - 1]
        if z == np.inf:
            break
        if it >= max_iterations:
            raise RuntimeError("AMS did not finish")
        killed = np.flatnonzero(best <= z)
        if len(killed) == n:
            return Run(0.0, cost, time.perf_counter() - clock, it)
        survivors = np.flatnonzero(best > z)
        log_weight += math.log1p(-len(killed)/n)
        parents = survivors[rng.integers(len(survivors), size=len(killed))]
        branch = np.argmax(S[parents] > z, axis=1).astype(np.int64)
        traj[killed], S[killed] = traj[parents], S[parents]
        resume = branch < n_steps
        if resume.any():
            ids, js = killed[resume], branch[resume]
            new = simulate(model, traj[ids, js], js, diffusion_core._noise(rng, model, js))
            for row, (i, j) in enumerate(zip(ids, js)):
                traj[i, j + 1:] = new[row, j + 1:]
                S[i, j + 1:] = diffusion_core.path_scores(model, score, new[row:row + 1, j + 1:], j + 1)[0]
            cost += int(np.sum(n_steps - js))
        best[killed] = S[killed].max(axis=1)
        it += 1
    hits = best == np.inf
    value = math.exp(log_weight)*float(np.mean(hits))
    return Run(value, cost, time.perf_counter() - clock, it, traj if keep_paths else None, hits)


def route_of(model, traj: np.ndarray) -> np.ndarray:
    """'detour' if the path first enters x >= 0 at y > 0, else 'direct' (paths that never enter: 'none')."""
    entered = traj[..., 0] >= 0
    first = np.argmax(entered, axis=1)
    y = traj[np.arange(len(traj)), first, 1]
    return np.where(~entered.any(axis=1), "none", np.where(y > 0, "detour", "direct"))


def _row(res: dict) -> dict:
    return {k: v for k, v in res.items() if k != "committor"}


GRID = dict(eps=(0.06, 0.08, 0.1), b=(0.2, 0.3, 0.4), w=(0.5, 0.8), a=(0.0, 0.2), h0=(1.0, 2.0))


def scan(grid: dict = GRID, **fixed) -> list[dict]:
    keys = list(grid)
    out = []
    for vals in itertools.product(*(grid[k] for k in keys)):
        m = replace(FourWell(**fixed), **dict(zip(keys, vals)))
        r = _row(references(m, spacing=0.05, dtau=5e-3, store_every=2))
        out.append(r)
        print(json.dumps({**{k: r["model"][k] for k in keys}, "p": r["p"], "detour_share": r["detour_share"],
                          "sum_over_p": r["sum_over_p"], "seconds": round(r["seconds"], 1)}), flush=True)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("one", "scan"))
    ap.add_argument("--set", nargs="*", default=[], help="key=value overrides of FourWell")
    ap.add_argument("--coarse", action="store_true")
    a = ap.parse_args(argv)
    fixed = {}
    for kv in a.set:
        k, v = kv.split("=")
        fixed[k] = tuple(float(z) for z in v.split(",")) if "," in v else float(v)
    if a.command == "one":
        m = FourWell(**fixed)
        kw = dict(spacing=0.05, dtau=5e-3, store_every=2) if a.coarse else {}
        print(json.dumps(_row(references(m, **kw))))
    else:
        scan(**fixed)


if __name__ == "__main__":
    main(sys.argv[1:])
