"""Exact reference for the 16-dimensional gated diffusion (report Section 4.5, Appendix A).

Used for evaluation and reporting only. The learners never import it.

In hidden coordinates z = Q^T X the simulated chain X' = X + Q b(Q^T X, code) dt + sqrt(2 eps dt) xi has a committor
q_n(x, u) of the first two coordinates only: the y's are passive, x depends on u only on gate steps, and failure depends
on x_N only. The backward recursion is 1-D after the gate, 2-D on gate steps and separable before the gate. Each step
uses the exact Gaussian kernel of the Euler step on uniform grids (spacing about step noise / 4.4, normalized weights, as
in ``gated_diffusion.solve_chain``). It is exact up to quadrature, checked by halving the grid spacing
(``gated16d_eval refine``) and by Monte Carlo (``gated16d_eval verify``). Tables are stored as log q, interpolated
bilinearly in (x, u) and cached under $RARE_EVENTS_OUT/gated16d/ref. Library module (no command line).
"""
from __future__ import annotations

import functools
import math
import os
import pickle
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.special import log_ndtr

from . import gated_diffusion
from .gated16d import Env, Spec, _hidden

FLOOR = -690.0
CACHE = Path(os.environ.get("RARE_EVENTS_OUT", "output"))/"gated16d"/"ref"


def kernel(grid: np.ndarray, mu: np.ndarray, s: float, zmax: float = 9.0) -> sparse.csr_matrix:
    """Row-stochastic matrix of N(mu_i, s^2) restricted to the uniform ``grid`` (weights normalized)."""
    dx = grid[1] - grid[0]
    half = int(math.ceil(zmax*s/dx)) + 1
    j0 = np.rint((mu - grid[0])/dx).astype(np.int64)
    cols = j0[:, None] + np.arange(-half, half + 1)[None, :]
    ok = (cols >= 0) & (cols < len(grid))
    cc = np.clip(cols, 0, len(grid) - 1)
    w = np.exp(-0.5*((grid[cc] - mu[:, None])/s)**2)*ok
    w /= w.sum(axis=1, keepdims=True)
    rows = np.repeat(np.arange(len(mu)), cols.shape[1])
    return sparse.csr_matrix((w.ravel()[ok.ravel()], (rows[ok.ravel()], cc.ravel()[ok.ravel()])),
                             shape=(len(mu), len(grid)))


def _gate_step(xg, ug, R, mu0, beta_dt, s, zmax=9.0, chunk=64):
    """q(x_i, u_j) = sum_x' N(x'; mu0_i + beta dt u_j, s^2) R(x', u_j), normalized weights on the x grid."""
    dx = xg[1] - xg[0]
    half = int(math.ceil(zmax*s/dx)) + 1
    out = np.empty_like(R)
    n = len(xg)
    for lo in range(0, len(ug), chunk):
        J = slice(lo, min(lo + chunk, len(ug)))
        mu = mu0[:, None] + beta_dt*ug[None, J]
        j0 = np.rint((mu - xg[0])/dx).astype(np.int64)
        acc = np.zeros_like(mu)
        ws = np.zeros_like(mu)
        cols = np.arange(J.start, J.stop)[None, :]
        for o in range(-half, half + 1):
            idx = j0 + o
            ok = (idx >= 0) & (idx < n)
            ic = np.clip(idx, 0, n - 1)
            w = np.exp(-0.5*((xg[ic] - mu)/s)**2)*ok
            acc += w*R[ic, np.broadcast_to(cols, ic.shape)]
            ws += w
        out[:, J] = acc/ws
    return out


@dataclass
class Reference:
    spec: Spec
    n1: int
    n2: int
    x1: np.ndarray            # post-gate x nodes (stride applied)
    post: np.ndarray          # (N + 1 - n2, len(x1)) log q, rows n = n2..N
    xg2: np.ndarray           # gate-step x nodes
    ug2: np.ndarray           # u nodes (gate and pre-gate tables)
    gate: np.ndarray          # (n2 - n1, len(xg2), len(ug2)) log q
    xpre: np.ndarray
    pre: np.ndarray           # (n1, len(xpre), len(ug2)) log q
    p: float
    numerics: dict

    def log_q(self, x, u, step) -> np.ndarray:
        x, u, step = np.broadcast_arrays(np.asarray(x, float), np.asarray(u, float), np.asarray(step, np.int64))
        out = np.empty(x.shape)
        post = step >= self.n2
        gate = (step >= self.n1) & ~post
        pre = step < self.n1
        if post.any():
            out[post] = _interp1(self.x1, self.post, x[post], step[post] - self.n2)
        if gate.any():
            out[gate] = _interp2(self.xg2, self.ug2, self.gate, x[gate], u[gate], step[gate] - self.n1)
        if pre.any():
            out[pre] = _interp2(self.xpre, self.ug2, self.pre, x[pre], u[pre], step[pre])
        return out


def _frac(grid, v):
    f = np.clip((v - grid[0])/(grid[1] - grid[0]), 0.0, len(grid) - 1.0)
    i = np.minimum(f.astype(np.int64), len(grid) - 2)
    return i, f - i


def _interp1(xg, tab, x, k):
    i, w = _frac(xg, x)
    return (1 - w)*tab[k, i] + w*tab[k, i + 1]


def _interp2(xg, ug, tab, x, u, k):
    i, wx = _frac(xg, x)
    j, wu = _frac(ug, u)
    return ((1 - wx)*(1 - wu)*tab[k, i, j] + wx*(1 - wu)*tab[k, i + 1, j] + (1 - wx)*wu*tab[k, i, j + 1]
            + wx*wu*tab[k, i + 1, j + 1])


def u_range(sp: Spec) -> tuple[float, float]:
    if sp.variant == "ou":
        sd = math.sqrt(sp.eps/sp.ku)
        return (-4.5*sd, 8.0*sd)
    return (-0.6, sp.u_right + 0.6)


def _probe(xg, ug, Q, x, u) -> float:
    lq = np.log(np.maximum(Q, 1e-300))
    i, wx = _frac(xg, np.array([x]))
    j, wu = _frac(ug, np.array([u]))
    return float(((1 - wx)*(1 - wu)*lq[i, j] + wx*(1 - wu)*lq[i + 1, j] + (1 - wx)*wu*lq[i, j + 1]
                  + wx*wu*lq[i + 1, j + 1])[0])


def solve(sp: Spec, *, h: float = 0.0032, stride=(2, 4), store: bool = True, pre_x=(-0.3, 0.5),
          x2_hi: float | None = None, verbose: bool = False, probes=(), u_lim=None) -> Reference:
    """Backward recursion of the hidden (x, u) chain. Grid spacing h in x and u (both grids contain a and 0)."""
    t0 = time.perf_counter()
    kw = sp.kw
    s, dt, N = kw.noise_scale, kw.dt, kw.steps
    if h > s/3:
        raise ValueError("grid spacing must be at most a third of the step noise")
    codes = kw.step_tilts()
    n1, n2 = int(np.argmax(codes == 1)), int(len(codes) - np.argmax(codes[::-1] == 1))
    assert codes[n1:n2].all() and not codes[:n1].any() and not codes[n2:].any()
    # full 1-D x grid (contains a: a - 0.8 is on it when 0.8/h is an integer)
    lo, hi = kw.a - 0.8, kw.c + 1.2
    if abs(0.8/h - round(0.8/h)) > 1e-9:
        raise ValueError("0.8 / h must be an integer")
    xg = lo + h*np.arange(int(round((hi - lo)/h)) + 1)
    # post-gate: 1-D, code 0
    K0 = kernel(xg, xg + kw.force(xg, 0)*dt, s)
    sx, su = stride
    post = np.empty((N + 1 - n2, len(xg[::sx])), np.float32)
    post[N - n2] = np.where(xg[::sx] > kw.threshold, 0.0, FLOOR)
    lq = log_ndtr((xg + kw.force(xg, 0)*dt - kw.threshold)/s)
    q = np.exp(lq)
    post[N - 1 - n2] = np.maximum(lq[::sx], FLOOR)
    for n in range(N - 2, n2 - 1, -1):
        q = K0 @ q
        post[n - n2] = np.maximum(np.log(np.maximum(q[::sx], 1e-300)), FLOOR)
    # 2-D x sub-grid for the gate and pre-gate steps
    x2_hi = kw.b2 if x2_hi is None else x2_hi
    i_lo, i_hi = int(round((kw.a - 0.6 - lo)/h)), int(round((x2_hi - lo)/h)) + 1
    x2 = xg[i_lo:i_hi]
    ulo, uhi = u_range(sp) if u_lim is None else u_lim
    k_lo, k_hi = int(math.floor(ulo/h)), int(math.ceil(uhi/h))
    ug = h*np.arange(k_lo, k_hi + 1)
    Ku = kernel(ug, ug + sp.u_force(ug)*dt, s)
    KuT = Ku.T.tocsr()
    Q2 = np.repeat(q[i_lo:i_hi, None], len(ug), axis=1)          # q_{n2}(x), u-independent
    mu0 = x2 + (kw.force(x2, 0) + sp.g0)*dt
    probe_vals = [None]*len(probes)
    gate_tab = np.empty((n2 - n1, len(x2[::sx]), len(ug[::su])), np.float32) if store else None
    for n in range(n2 - 1, n1 - 1, -1):
        R = np.asarray(Q2 @ KuT)          # R(x', u) = sum_u' Ku(u, u') Q(x', u')
        Q2 = _gate_step(x2, ug, R, mu0, sp.beta*dt, s)
        if store:
            gate_tab[n - n1] = np.maximum(np.log(np.maximum(Q2[::sx, ::su], 1e-300)), FLOOR)
        for k, (ps, px_, pu_) in enumerate(probes):
            if ps == n:
                probe_vals[k] = _probe(x2, ug, Q2, px_, pu_)
        if verbose:
            print("gate", n, flush=True)
    K0s = kernel(x2, x2 + kw.force(x2, 0)*dt, s)
    j_lo, j_hi = int(round((kw.a + pre_x[0] - x2[0])/h)), int(round((kw.a + pre_x[1] - x2[0])/h)) + 1
    xpre = x2[j_lo:j_hi]
    pre_tab = np.empty((n1, len(xpre[::sx]), len(ug[::su])), np.float32) if store else None
    for n in range(n1 - 1, -1, -1):
        Q2 = K0s @ np.asarray(Q2 @ KuT)
        if store:
            pre_tab[n] = np.maximum(np.log(np.maximum(Q2[j_lo:j_hi:sx, ::su], 1e-300)), FLOOR)
        for k, (ps, px_, pu_) in enumerate(probes):
            if ps == n:
                probe_vals[k] = _probe(x2, ug, Q2, px_, pu_)
    ia = int(round((kw.a - x2[0])/h))
    iu = int(round(-ug[0]/h))
    assert abs(x2[ia] - kw.a) < 1e-9 and abs(ug[iu]) < 1e-9
    p = float(Q2[ia, iu])
    ref = Reference(sp, n1, n2, xg[::sx].copy(), post, x2[::sx].copy(), ug[::su].copy(), gate_tab,
                    xpre[::sx].copy(), pre_tab, p,
                    dict(h=h, stride=stride, nx2=len(x2), nu=len(ug), probes=probe_vals,
                         seconds=time.perf_counter() - t0))
    return ref


def u_split(sp: Spec, *, h: float = 0.0032, quantile: float = 1e-3) -> dict:
    """Share of p from paths whose u at the gate opening lies beyond the (1 - quantile) quantile of its law,
    computed exactly from q_{n1}(x, u) and the independent forward marginals."""
    kw = sp.kw
    s, dt, N = kw.noise_scale, kw.dt, kw.steps
    codes = kw.step_tilts()
    n1, n2 = int(np.argmax(codes == 1)), int(len(codes) - np.argmax(codes[::-1] == 1))
    lo = kw.a - 0.8
    xg = lo + h*np.arange(int(round((kw.c + 1.2 - lo)/h)) + 1)
    K0 = kernel(xg, xg + kw.force(xg, 0)*dt, s)
    q = np.exp(log_ndtr((xg + kw.force(xg, 0)*dt - kw.threshold)/s))
    for n in range(N - 2, n2 - 1, -1):
        q = K0 @ q
    i_lo, i_hi = int(round((kw.a - 0.6 - lo)/h)), int(round((kw.b2 - lo)/h)) + 1
    x2 = xg[i_lo:i_hi]
    ulo, uhi = u_range(sp)
    ug = h*np.arange(int(math.floor(ulo/h)), int(math.ceil(uhi/h)) + 1)
    Ku = kernel(ug, ug + sp.u_force(ug)*dt, s)
    KuT = Ku.T.tocsr()
    Q2 = np.repeat(q[i_lo:i_hi, None], len(ug), axis=1)
    mu0 = x2 + (kw.force(x2, 0) + sp.g0)*dt
    for n in range(n2 - 1, n1 - 1, -1):
        Q2 = _gate_step(x2, ug, np.asarray(Q2 @ KuT), mu0, sp.beta*dt, s)
    K0s = kernel(x2, x2 + kw.force(x2, 0)*dt, s)
    px = np.zeros(len(x2))
    px[int(round((kw.a - x2[0])/h))] = 1.0
    pu = np.zeros(len(ug))
    pu[int(round(-ug[0]/h))] = 1.0
    K0sT, KuTT = K0s.T.tocsr(), Ku.T.tocsr()
    for _ in range(n1):
        px, pu = K0sT @ px, KuTT @ pu
    contrib_u = px @ Q2                       # sum_x pi_x(x) q_{n1}(x, u), per u
    p = float(contrib_u @ pu)
    cdf = np.cumsum(pu)
    uq = float(ug[np.searchsorted(cdf, 1 - quantile)])
    tail = float(np.sum((contrib_u*pu)[ug >= uq]))/p
    # the same with u held at 0 (beta switched off): what a u-blind gate would give
    q0 = float(px @ Q2[:, int(round(-ug[0]/h))])
    u_star = float(ug[np.argmax(contrib_u*pu)])
    return {"p": p, "u_quantile": uq, "tail_share": tail, "q_gate_u0": q0, "u_mode_of_failures": u_star,
            "u_sd_gate": float(np.sqrt(pu @ ug**2 - (pu @ ug)**2))}


# Cached reference and the exact guide

def _cache_path(sp: Spec, h: float) -> Path:
    key = f"{sp.variant}_g{sp.g0}_b{sp.beta}_k{sp.ku}_e{sp.eps}_h{h}.pkl"
    return CACHE/key


@functools.lru_cache(maxsize=4)
def reference(sp: Spec, h: float = 0.0032) -> Reference:
    path = _cache_path(sp, h)
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    ref = solve(sp, h=h)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        pickle.dump(ref, f, protocol=4)
    tmp.replace(path)
    return ref


@dataclass(frozen=True)
class ExactScore:
    """log q_n(X) of the simulated ambient chain."""
    wx: np.ndarray
    wu: np.ndarray
    ref: Reference
    dt: float

    def __call__(self, X, t):
        X = np.asarray(X, float)
        step = np.rint(np.asarray(t, float)/self.dt).astype(np.int64)
        step = np.broadcast_to(step, X.shape[:-1])
        return self.ref.log_q(X @ self.wx, X @ self.wu, step)


def exact_score(env: Env, sp: Spec) -> ExactScore:
    Q, _ = _hidden(sp)
    return ExactScore(Q[:, 0].copy(), Q[:, 1].copy(), reference(sp), env.dt)
