"""16-site chain: three more hand-built guide built from public information (report Section 4.5).

They use only the environment's reset / simulate / failed, the protocol schedule and simulated outcomes.
The fitting simulations use their own stream key.

  posmass  mean_i max(X_i, 0), the positive mass.
  zdomain  the largest-domain mass (Kadane), z-scored per time index with moments from 4,000 plain paths.
  msm      a 1-D Markov-state model on L, the longest positive run. Transitions are counted on 20,000 plain and
           planted-domain paths, and the committor comes from a backward recursion. The guide is log q(t, L)
           plus 1e-3 x the domain mass as a tie-breaker.

Used by ``chain16_learned_eval`` (``build``). Library module (no command line).
"""
from __future__ import annotations

import numpy as np

from . import chain16 as ac
from studies.rare_events.common import SEED_KEYS

NAMES = ("posmass", "zdomain", "msm")


def longest_run(X):
    X = np.asarray(X, float)
    pos = X > 0
    cur = np.zeros(X.shape[:-1], np.int64)
    best = cur.copy()
    for i in range(X.shape[-1]):
        cur = (cur + 1)*pos[..., i]
        np.maximum(best, cur, out=best)
    return best


class PosMass:
    def __call__(self, X, t):
        return np.maximum(np.asarray(X, float), 0).mean(axis=-1)


class ZDomain:
    def __init__(self, env, n=4000, r=None):
        r = ac.rng(SEED_KEYS["chain16_hand_fit"], "zdomain") if r is None else r
        traj = env.simulate(env.reset(n), np.zeros(n, np.int64), r.standard_normal((n, env.steps, env.d)))
        K = ac.max_subarray(traj)
        self.mu = K.mean(0)
        self.sd = K.std(0) + 1e-6
        self.dt = env.dt

    def __call__(self, X, t):
        s = np.rint(np.asarray(t, float)/self.dt).astype(int)
        return (ac.max_subarray(X) - self.mu[s])/self.sd[s]


class MSM:
    def __init__(self, env, n_plain=20000, n_plant=400, r=None, win=10):
        r = ac.rng(SEED_KEYS["chain16_hand_fit"], "msm") if r is None else r
        d, N = env.d, env.steps
        g1 = env.gate[1]
        C = np.zeros((N, d + 1, d + 1))
        term = np.zeros((d + 1, 2))

        def add(traj, s0):
            L = longest_run(traj)
            for j in range(L.shape[1] - 1):
                np.add.at(C[s0 + j], (L[:, j], L[:, j + 1]), 1)
            if s0 + L.shape[1] - 1 == N:
                f = env.failed(traj[:, -1])
                np.add.at(term, (L[:, -1], f.astype(int)), 1)
        for c in range(0, n_plain, 5000):
            k = min(5000, n_plain - c)
            add(env.simulate(env.reset(k), np.zeros(k, np.int64), r.standard_normal((k, N, d))), 0)
        for s0 in range(g1, N, 40):
            for Lp in range(1, d + 1):
                X = -0.87 + 0.05*r.standard_normal((n_plant, d))
                a = r.integers(0, d - Lp + 1, n_plant)
                for i in range(n_plant):
                    X[i, a[i]:a[i] + Lp] = 1.0 + 0.05*r.standard_normal(Lp)
                tr = env.simulate(X, np.full(n_plant, s0), r.standard_normal((n_plant, N, d)))[:, s0:]
                add(tr, s0)
        drive = C[g1:].sum(0)
        P = np.zeros_like(C)
        for s in range(N):
            lo, hi = max(0, s - win), min(N, s + win + 1)
            Cs = C[lo:hi].sum(0) if s < g1 else drive
            for l in range(d + 1):
                row = Cs[l] if Cs[l].sum() >= 20 else drive[l]
                if row.sum() == 0:
                    row = np.eye(d + 1)[l]
                P[s, l] = row/row.sum()
        pf = (term[:, 1] + 0.5)/(term.sum(1) + 1.0)
        q = np.zeros((N + 1, d + 1))
        q[N] = pf
        for s in range(N - 1, -1, -1):
            q[s] = P[s] @ q[s + 1]
        self.logq = np.log(np.maximum(q, 1e-300))
        self.dt = env.dt
        self.pf = pf
        self.q = q

    def __call__(self, X, t):
        s = np.rint(np.asarray(t, float)/self.dt).astype(int)
        L = longest_run(X)
        return self.logq[s, L] + 1e-3*ac.max_subarray(X)


def build(env, name: str):
    if name == "posmass":
        return PosMass()
    if name == "zdomain":
        return ZDomain(env)
    if name == "msm":
        return MSM(env)
    raise ValueError(name)
