"""Reduced baselines on the 16-site chain: learners with smaller state features and reduced committor tables.

These baselines test whether the learned guide needs its full input or whether a low-dimensional, time-aware
estimate does as well. They feed the cost comparison of Section 4.6 of the report (``chain_cost_baselines``).

1. Learners trained by ``chain16_control_learning.train`` and ``chain16_polishing.train`` with the same constants,
   but with a smaller state feature map: raw (X only), tm (mean X) or tmd (mean X and largest-domain mass).
   ``patched(kind)`` swaps the feature map, stream key and output folder for one training process.
2. Reduced committor tables q(t, mean) and q(t, mean, domain mass), fitted from simulator outcomes only. A
   weighted-ensemble harvest on a (time slice x cell) grid gives cell-to-cell transition fractions, and q is
   composed backward with a monotone projection at every slice. Used as an AMS guide (log q plus 1e-3 mean).

Usage (from the repository root):
  python -m studies.rare_events.chain_cost_reduced train <task>     # TRAIN_TASKS[task] = (kind, seed): learn, then polish
  python -m studies.rare_events.chain_cost_reduced fit <task>       # FIT_TASKS[task] = (kind, seed) table, or the MSM
Outputs: $RARE_EVENTS_OUT/chain_cost_reduced/learn/<kind>/{models,train}/, .../tables/<kind>-<seed>.pkl (+ .json).
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

from . import chain16 as A
from . import chain16_control_learning as L
from studies.rare_events.common import SEED_KEYS

KINDS = ("raw", "tm", "tmd")
STATE_DIM = {"full": None, "raw": 0, "tm": 1, "tmd": 2}        # extra (summary) features. raw and full add X itself
TRAIN_KEY = {"raw": SEED_KEYS["chain_reduced_raw"], "tm": SEED_KEYS["chain_reduced_tm"], "tmd": SEED_KEYS["chain_reduced_tmd"]}
RAW_SEEDS = (0, 1, 2, 10, 11, 12, 13, 14, 15)                     # seeds 0-2 and held-out seeds 10-15
RED_SEEDS = (0, 1, 2)
TRAIN_TASKS = [("raw", s) for s in RAW_SEEDS] + [("tm", s) for s in RED_SEEDS] + [("tmd", s) for s in RED_SEEDS]

# restart tables
LAG = 10
BUDGET = 5.0e7
TABLE_KINDS = ("tm", "tmd")
TABLE_SEEDS = (0, 1, 2)
FIT_TASKS = [(k, s) for k in TABLE_KINDS for s in TABLE_SEEDS] + [("msm", 0)]
MEAN_EDGES = np.linspace(-1.1, 1.1, 45)                          # 44 bins of width 0.05 (0.5 is an edge)
DOM_EDGES = np.array([-0.6, -0.4, -0.2, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0])  # 15 bins
TIE = 1e-3


def root() -> Path:
    return Path(os.environ.get("RARE_EVENTS_OUT", "output"))/"chain_cost_reduced"


def kind_dir(kind: str) -> Path:
    return root()/"learn"/kind


# --------------------------------------------------------------------------- feature maps

def state_np(kind: str, X: np.ndarray):
    """State features (n, k) of X (n, d) and the domain-window mask (n, d) (None if unused)."""
    X = np.asarray(X, float)
    if kind == "raw":
        return X, None
    m = X.mean(axis=1, keepdims=True)
    if kind == "tm":
        return m, None
    dom, mask = L.domain_window(X)
    if kind == "tmd":
        return np.column_stack([m, dom]), mask
    if kind == "full":
        return np.column_stack([X, m, dom]), mask
    raise ValueError(kind)


def n_state(kind: str, d: int) -> int:
    return {"raw": d, "tm": 1, "tmd": 2, "full": d + 2}[kind]


def grad_to_X(kind: str, gf: np.ndarray, mask, d: int) -> np.ndarray:
    """Chain rule: d v / d X from d v / d (state features)."""
    if kind == "raw":
        return gf
    if kind == "tm":
        return np.repeat(gf[:, :1]/d, d, axis=1)
    if kind == "tmd":
        return gf[:, :1]/d + gf[:, 1:2]*mask
    return gf[:, :d] + gf[:, d:d + 1]/d + gf[:, d + 1:d + 2]*mask


def np_features(kind: str, proto, X, t) -> np.ndarray:
    X = np.asarray(X, float).reshape(-1, proto.d)
    S, _ = state_np(kind, X)
    return np.column_stack([S, L.time_features(proto, t)])


def torch_features(kind: str, env, X, steps, mean, scale):
    """Standardized features of X (B, Lsteps, d) at time indices ``steps`` (the torch twin of np_features)."""
    import torch
    tf = torch.tensor(L.time_features(env, steps*env.dt), dtype=X.dtype).expand(X.shape[0], len(steps), -1)
    m = X.mean(-1, keepdim=True)
    if kind == "raw":
        S = X
    elif kind == "tm":
        S = m
    elif kind == "tmd":
        S = torch.cat([m, L.torch_max_subarray(X).unsqueeze(-1)], dim=-1)
    elif kind == "full":
        S = torch.cat([X, m, L.torch_max_subarray(X).unsqueeze(-1)], dim=-1)
    else:
        raise ValueError(kind)
    F = torch.cat([S, tf], dim=-1)
    return (F - torch.as_tensor(mean, dtype=X.dtype))/torch.as_tensor(scale, dtype=X.dtype)


_BASE_SCORE = L.LV2Score


class ReducedScore(_BASE_SCORE):
    """``chain16_control_learning.LV2Score`` with the state feature map named by proto["feature_kind"] (default "full")."""

    @property
    def kind(self) -> str:
        return self.proto.get("feature_kind", "full")

    def value_grad(self, X, t, *, raw: bool = False):
        P = L._Proto(self.proto)
        d = P.d
        kind = self.kind
        X = np.asarray(X, float).reshape(-1, d)
        S, mask = state_np(kind, X)
        k = S.shape[1]
        F = np.column_stack([S, L.time_features(P, t)])
        a = (F - self.mean)/self.scale
        hs = []
        for w, b in self.weights[:-1]:
            a = np.tanh(a @ w.T + b)
            hs.append(a)
        w3, b3 = self.weights[-1]
        v = (a @ w3.T + b3).ravel()
        g = np.broadcast_to(w3[0], a.shape)
        for (w, _), hh in zip(reversed(self.weights[1:-1]), reversed(hs[1:])):
            g = (g*(1 - hh*hh)) @ w
        g = g*(1 - hs[0]**2)
        gf = (g @ self.weights[0][0][:, :k])/self.scale[:k]
        gX = grad_to_X(kind, gf, mask, d)
        if self.offset is not None and not raw:
            step = np.clip(np.rint(np.asarray(t, float).ravel()/self.proto["dt"]).astype(np.int64), 0,
                           len(self.offset) - 1)
            v = v + self.offset[step]
        return v, gX


@contextlib.contextmanager
def patched(kind: str):
    """Swap the feature map, training stream key and output folder inside chain16_control_learning (one process, one kind)."""
    if kind not in KINDS:
        raise ValueError(kind)
    names = ("features", "torch_feats", "LV2Score", "_proto", "KEY", "out_dir")
    saved = {n: getattr(L, n) for n in names}
    base_proto = saved["_proto"]
    L.features = lambda proto, X, t: np_features(kind, proto, X, t)
    L.torch_feats = lambda env, X, steps, mean, scale: torch_features(kind, env, X, steps, mean, scale)
    L.LV2Score = ReducedScore
    L._proto = lambda env: {**base_proto(env), "feature_kind": kind}
    L.KEY = TRAIN_KEY[kind]
    L.out_dir = lambda: kind_dir(kind)
    try:
        yield
    finally:
        for n, v in saved.items():
            setattr(L, n, v)


def train_chain(kind: str, seed: int, **kw) -> dict:
    """Control learning (with its time offset) then polishing for one seed, with the kind's feature map."""
    from . import chain16_polishing as PO
    with patched(kind):
        lv = L.train_task(seed, **kw.get("lv2", {}))
        po = PO.train_task(seed, **kw.get("polish", {}))
    return {"lv2": lv, "polish": po}


# --------------------------------------------------------------------------- restart tables (WE harvest + backward)

def _pava(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted isotonic (non-decreasing) regression, pool-adjacent-violators."""
    vals, wts, cnt = [], [], []
    for yi, wi in zip(y, w):
        vals.append(float(yi)); wts.append(float(wi)); cnt.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v2, w2, c2 = vals.pop(), wts.pop(), cnt.pop()
            v1, w1, c1 = vals.pop(), wts.pop(), cnt.pop()
            ww = w1 + w2
            vals.append((v1*w1 + v2*w2)/ww if ww > 0 else 0.5*(v1 + v2)); wts.append(ww); cnt.append(c1 + c2)
    return np.repeat(vals, cnt)


class RestartTable:
    """q(t, cell) for cells = mean bins (kind "tm") or (mean bin, domain bin) (kind "tmd"). See the module doc."""

    def __init__(self, env, rng: np.random.Generator, kind: str = "tm", *, budget: float = BUDGET, lag: int = LAG,
                 min_walkers: int = 1, log=None):
        if kind not in TABLE_KINDS:
            raise ValueError(kind)
        clock = time.perf_counter()
        self.kind, self.lag, self.dt, self.budget = kind, int(lag), env.dt, float(budget)
        N, d = env.steps, env.d
        if N % lag:
            raise ValueError("lag must divide the horizon")
        K = N//lag
        self.n_mean, self.n_dom = len(MEAN_EDGES) - 1, (len(DOM_EDGES) + 1 if kind == "tmd" else 1)
        nc = self.n_mean*self.n_dom
        per_slice = budget/K
        walkers_slice = max(1, int(per_slice//lag))
        X = env.reset(walkers_slice)
        w = np.full(walkers_slice, 1.0/walkers_slice)
        trans = []                     # per lag: (from cells, to cells) of the resampled walkers
        occ = np.zeros((K + 1, nc), bool)
        nwalk = np.zeros((K + 1, nc))
        steps_used = 0
        for k in range(K):
            c = self.cells(X)
            occ[k, np.unique(c)] = True
            # within-cell multinomial resampling to M_k walkers per occupied cell (weights W_c / M_k)
            cells_k = np.flatnonzero(occ[k])
            Mk = max(min_walkers, walkers_slice//len(cells_k))
            order = np.argsort(c, kind="stable")
            cs = c[order]
            starts = np.searchsorted(cs, cells_k, side="left")
            ends = np.searchsorted(cs, cells_k, side="right")
            newX, neww, fromc = [], [], []
            for cc, a, b in zip(cells_k, starts, ends):
                idx = order[a:b]
                Wc = w[idx].sum()
                pick = idx[rng.choice(len(idx), size=Mk, p=w[idx]/Wc)]
                newX.append(X[pick]); neww.append(np.full(Mk, Wc/Mk)); fromc.append(np.full(Mk, cc))
                nwalk[k, cc] = Mk
            X, w, fc = np.concatenate(newX), np.concatenate(neww), np.concatenate(fromc)
            s0 = k*lag
            for j in range(lag):
                X = env.advance(X, s0 + j, None, rng.standard_normal(X.shape))
            steps_used += len(X)*lag
            tc = self.cells(X)
            trans.append((fc, tc))
            if log is not None and k % 10 == 0:
                log(json.dumps({"slice": k, "occupied": int(len(cells_k)), "walkers_per_cell": int(Mk),
                                "steps": steps_used, "seconds": time.perf_counter() - clock}))
        cN = self.cells(X)
        fail = env.failed(X)
        occ[K, np.unique(cN)] = True
        self.we_p_hat = float(np.sum(w[fail]))                      # label-free WE estimate (report only)
        self.we_failing_walkers = int(fail.sum())
        # terminal values
        qN = self._default_terminal()
        Wtot = np.bincount(cN, weights=w, minlength=nc)
        Wf = np.bincount(cN, weights=w*fail, minlength=nc)
        seen = Wtot > 0
        qN[seen] = Wf[seen]/Wtot[seen]
        Q = np.zeros((K + 1, nc))
        Q[K] = qN
        for k in range(K - 1, -1, -1):
            fc, tc = trans[k]
            num = np.bincount(fc, weights=Q[k + 1][tc], minlength=nc)
            den = np.bincount(fc, minlength=nc).astype(float)
            q = np.where(den > 0, num/np.maximum(den, 1), 0.0)
            Q[k] = self._monotone(q, occ[k], nwalk[k])
        self.Q_raw_occupied = occ
        self.logq = np.log(np.maximum(self._fill(Q, occ), 1e-300))
        self.build_steps = int(steps_used)
        self.walkers_per_slice = walkers_slice
        self.occupied_per_slice = occ.sum(1).tolist()
        self.build_seconds = time.perf_counter() - clock

    # cells
    def cells(self, X) -> np.ndarray:
        X = np.asarray(X, float)
        mb = np.clip(np.searchsorted(MEAN_EDGES, X.mean(-1), side="right") - 1, 0, self.n_mean - 1)
        if self.kind == "tm":
            return mb
        db = np.searchsorted(DOM_EDGES, A.max_subarray(X), side="right")      # 0..len(DOM_EDGES)
        return mb*self.n_dom + db

    def _grid(self, v: np.ndarray) -> np.ndarray:
        return v.reshape(self.n_mean, self.n_dom)

    def _default_terminal(self) -> np.ndarray:
        centres = 0.5*(MEAN_EDGES[:-1] + MEAN_EDGES[1:])
        q = (centres > 0.5).astype(float)
        return np.repeat(q, self.n_dom)

    def _monotone(self, q: np.ndarray, occ: np.ndarray, wts: np.ndarray) -> np.ndarray:
        """Isotonic non-decreasing in the mean bin over occupied cells (tmd: per domain bin, then in the domain bin
        per mean bin, then the mean bin again)."""
        out = q.copy()
        if self.kind == "tm":
            i = np.flatnonzero(occ)
            if len(i):
                out[i] = _pava(q[i], wts[i])
            return out
        G, O, Wg = self._grid(out).copy(), self._grid(occ), self._grid(wts)
        for axis in (0, 1, 0):
            for j in range(G.shape[1 - axis]):
                sl = (slice(None), j) if axis == 0 else (j, slice(None))
                o = np.flatnonzero(O[sl])
                if len(o) > 1:
                    line = G[sl]
                    line[o] = _pava(line[o], Wg[sl][o])
                    G[sl] = line
        return G.ravel()

    def _fill(self, Q: np.ndarray, occ: np.ndarray) -> np.ndarray:
        """Values for cells not occupied at a slice. tm: outside the occupied range, the nearest end value. Gaps take
        the next lower occupied bin, which keeps monotonicity. tmd: the nearest occupied cell in L1 index distance,
        ties to the smaller value."""
        out = Q.copy()
        for k in range(Q.shape[0]):
            o = np.flatnonzero(occ[k])
            if not len(o):
                continue
            if self.kind == "tm":
                for c in range(self.n_mean):
                    if occ[k, c]:
                        continue
                    lower = o[o < c]
                    out[k, c] = Q[k, lower[-1]] if len(lower) else Q[k, o[0]]
            else:
                om, od = o//self.n_dom, o % self.n_dom
                allc = np.arange(self.n_mean*self.n_dom)
                miss = allc[~occ[k]]
                if len(miss):
                    dist = np.abs(miss[:, None]//self.n_dom - om[None, :]) + np.abs(miss[:, None] % self.n_dom - od[None, :])
                    best = np.argmin(dist + 1e-9*Q[k, o][None, :], axis=1)     # ties -> the smaller value
                    out[k, miss] = Q[k, o[best]]
        return out

    def __call__(self, X, t):
        X = np.asarray(X, float)
        s = np.rint(np.asarray(t, float)/self.dt).astype(np.int64)
        s = np.broadcast_to(s, X.shape[:-1])
        K = self.logq.shape[0] - 1
        k = np.minimum(s//self.lag, K - 1)
        a = (s - k*self.lag)/self.lag
        c = self.cells(X)
        return (1 - a)*self.logq[k, c] + a*self.logq[k + 1, c] + TIE*X.mean(-1)

    def info(self) -> dict:
        return {"kind": self.kind, "lag": self.lag, "budget": self.budget, "build_steps": self.build_steps,
                "walkers_per_slice": self.walkers_per_slice, "occupied_per_slice": self.occupied_per_slice,
                "we_p_hat_label_free": self.we_p_hat, "we_failing_walkers": self.we_failing_walkers,
                "build_seconds": self.build_seconds}


def table_path(kind: str, seed: int) -> Path:
    return root()/"tables"/f"{kind}-{seed}.pkl"


def fit_rng(kind: str, seed: int) -> np.random.Generator:
    return A.rng(SEED_KEYS["chain_reduced_table_fit"], kind, seed)


def fit(task: int) -> None:
    kind, seed = FIT_TASKS[task]
    env = A.make_env()
    folder = root()/"tables"
    folder.mkdir(parents=True, exist_ok=True)
    if kind == "msm":
        from . import importance_sampling as IS
        path = folder/"msm_mean.pkl"
        if path.exists():
            print("exists", path)
            return
        clock = time.perf_counter()
        sc = IS.MSMMean(env, A.rng(SEED_KEYS["chain_reduced_msm_fit"]))
        info = {"kind": "msm_mean", "build_steps": sc.build_steps, "build_seconds": time.perf_counter() - clock}
    else:
        path = table_path(kind, seed)
        if path.exists():
            print("exists", path)
            return
        sc = RestartTable(env, fit_rng(kind, seed), kind, log=lambda s: print(s, flush=True))
        info = sc.info()
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        pickle.dump(sc, f)
    tmp.replace(path)
    path.with_suffix(".json").write_text(json.dumps(info))
    print(json.dumps(info), flush=True)


def main(argv=None) -> None:
    if __name__ == "__main__":
        # Run through the importable module so pickled classes can be loaded by a later process.
        from studies.rare_events import chain_cost_reduced as M
        return M.main(argv)
    argv = sys.argv[1:] if argv is None else argv
    if argv[0] == "train":
        kind, seed = TRAIN_TASKS[int(argv[1])]
        train_chain(kind, seed)
    elif argv[0] == "fit":
        fit(int(argv[1]))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
