"""16-site chain: fast plain Monte Carlo kernel for the reference p (report Section 4.5, Appendix A).

``batch`` simulates B independent paths of the ``chain16`` chain in a site-major (d, B) layout. The update is
the same as ``Env.advance`` up to floating-point summation order (checked in tests/test_chain16.py). For
failing paths it returns the final state and the last time index at which each site was <= 0, from which
``chain16.seed_of`` gives the nucleation site and time. ``run`` loops batches with one ``np.random.Generator``.
The learners never import this module. Library module (no command line).
"""
from __future__ import annotations

import math
import time

import numpy as np

from . import chain16 as ac


def batch(sp: ac.Spec, B: int, r: np.random.Generator, G: np.ndarray | None = None, *,
          track: bool = True, extra: tuple = ()) -> dict:
    """B paths from x_start to the horizon. Returns hits (mean > sp.threshold at the horizon), the final states
        (m, d) and last non-positive time index per site (m, d) of the hits, and ``counts``: the number of paths
        with final mean above each threshold in ``extra``.
    """
    d, N = sp.d, sp.steps
    G = sp.forcing() if G is None else G
    k, dt, sig = sp.kappa, sp.dt, sp.noise_scale
    coef = sp.site_coef()[:, None]
    Gt = np.ascontiguousarray(G.T)                 # (d, steps)
    X = np.full((d, B), sp.x_start)
    Z = np.empty((d, B))
    T = np.empty((d, B))
    Dr = np.empty((d, B))
    msk = np.empty((d, B), dtype=bool)
    last = np.zeros((d, B), dtype=np.int16) if track else None
    periodic = sp.bc == "periodic"
    for s in range(N):
        r.standard_normal(out=Z)
        np.multiply(X, X, out=T)
        T *= X                                      # X^3
        np.multiply(X, coef, out=Dr)                # (1 - 2k) X (Neumann ends 1 - k)
        Dr -= T
        np.multiply(X, k, out=T)                    # k X
        Dr[:-1] += T[1:]
        Dr[1:] += T[:-1]
        if periodic:
            Dr[0] += T[-1]
            Dr[-1] += T[0]
        Dr += Gt[:, s:s + 1]
        Dr *= dt
        Z *= sig
        X += Dr
        X += Z
        if track:
            np.less_equal(X, 0.0, out=msk)
            np.putmask(last, msk, s + 1)
    fail = X.mean(axis=0) > sp.threshold
    idx = np.flatnonzero(fail)
    out = {"hits": int(len(idx)), "final": X[:, idx].T.copy()}
    if extra:
        m = X.mean(axis=0)
        out["counts"] = [int(np.sum(m > c)) for c in extra]
    if track:
        out["last_nonpos"] = last[:, idx].T.astype(np.int64)
    return out


def run(sp: ac.Spec, n: int, r: np.random.Generator, *, B: int = 20_000, track: bool = True,
        extra: tuple = ()) -> dict:
    t0 = time.perf_counter()
    G = sp.forcing()
    hits, finals, lasts = 0, [], []
    counts = [0]*len(extra)
    done = 0
    while done < n:
        b = min(B, n - done)
        o = batch(sp, b, r, G, track=track, extra=extra)
        hits += o["hits"]
        if extra:
            counts = [a + c for a, c in zip(counts, o["counts"])]
        if o["hits"]:
            finals.append(o["final"])
            if track:
                lasts.append(o["last_nonpos"])
        done += b
    p = hits/n
    out = {"n": n, "hits": hits, "p": p, "se": math.sqrt(max(p*(1 - p), 0.0)/n),
           "seconds": time.perf_counter() - t0}
    if extra:
        out["counts"] = counts
    out["final"] = np.concatenate(finals) if finals else np.zeros((0, sp.d))
    if track:
        out["last_nonpos"] = np.concatenate(lasts) if lasts else np.zeros((0, sp.d), dtype=np.int64)
    return out
