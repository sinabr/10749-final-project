"""Mueller-Brown check: does our Ito residual loss reproduce Pigeon, Stoltz and Lelievre (arXiv 2607.21425v2, Sec. III.1)?

Supports Section 4.5 of the report. ``ito_residual.residual_terms`` is called unchanged on hitting-time segments. A
segment stopped at R or P ends at 1_P of the stop state, as in the authors' masked network. Everything else follows the
paper and the authors' code (github.com/thomaspigeon/2dpotentials): beta = 0.05, dt = 1e-4, R/P disks of radius 0.1, a
2-20-20-1 tanh network with a sigmoid output, Adam 1e-3, patience 50, best of 100 trainings by test loss.
Saved copies used by the report: results/mueller_brown/reproduction_summary.json (OUT/summary.json) and
results/mueller_brown/delta_comparison.json (OUT/eps_comparison.json, the epsilon comparison).

Commands: ``python -m studies.rare_events.mueller_brown_check {ref,probe,train,extra,eval,ams,report} [INDEX]``. Outputs in
$RARE_EVENTS_OUT/mueller_brown_check (default output/mueller_brown_check).
- ``ref``: finite-difference committor at h = 0.01, 0.005, 0.0025 (convergence), the Boltzmann evaluation set
  (1e7-step EM trajectory) and the reactive set (10 AMS runs, N_rep = 200, k = 1, reference committor as guide).
- ``probe INDEX``: the (init 0, batch seed 0) training of setting INDEX (sorted names), which measures its cost.
- ``train INDEX``: task INDEX of N_TASKS. Runs its share of the remaining trainings (longest first, by probe cost)
  and writes one json per training.
- ``extra``: the trainings of the epsilon comparison (group ``eps``).
- ``eval``: metrics (Eqs. 40-41) of every trained model on both sets. Writes eval.json.
- ``ams``: optional p estimate with learned and reference guides.
- ``report``: per-setting tables against the paper's values (summary.json) and the epsilon comparison.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import ito_residual as ito

# The system (paper Eq. 39, Sec. III.1.1)

BETA, DT = 0.05, 1e-4
D = 1.0/BETA                       # generator -grad V . grad + (1/beta) Laplacian
NOISE = math.sqrt(2*DT/BETA)       # sqrt(2 dt / beta), Eq. 26
R_C = np.array([-0.55822364, 1.44172584])
P_C = np.array([0.6234994, 0.02803776])
RAD = 0.1
_A = np.array([-200.0, -100.0, -170.0, 15.0])
_a = np.array([-1.0, -1.0, -6.5, 0.7])
_b = np.array([0.0, 0.0, 11.0, 0.6])
_c = np.array([-10.0, -10.0, -6.5, 0.7])
_u = np.array([1.0, 0.0, -0.5, -1.0])
_v = np.array([0.0, 0.5, 1.5, 1.0])
UNIF_BOX = (-1.6, 1.2, -0.35, 2.0)
REF_BOX = (-2.5, 1.5, -1.0, 3.0)
REF_HS = (0.01, 0.005, 0.0025)
N_BOLTZ_TRAJ = 200_000             # training trajectory (paper: 2e5 steps, authors' code: from the P minimum)
N_BOLTZ_EVAL = 10_000_000          # evaluation trajectory (paper: 1e7 steps)
N_EVAL = 100_000                   # points per evaluation set (paper: N = 1e5)
REACT_RUNS, REACT_NREP = 10, 200   # paper: 10 AMS repetitions, N_rep = 200

# training (paper III.1.1 and the authors' code)
HIDDEN = 20
LR = 1e-3
N_WAIT = 50
MAX_EPOCHS = 10_000
N_INIT, N_BSEED = 10, 10
N_TASKS = 20
KEY = 20261205


def out_dir() -> Path:
    return Path(os.environ.get("RARE_EVENTS_OUT", "output"))/"mueller_brown_check"


def potential(x, y):
    x, y = np.asarray(x, float)[..., None], np.asarray(y, float)[..., None]
    dx, dy = x - _u, y - _v
    return (_A*np.exp(_a*dx**2 + _b*dx*dy + _c*dy**2)).sum(-1)


def grad_potential(x, y):
    x, y = np.asarray(x, float)[..., None], np.asarray(y, float)[..., None]
    dx, dy = x - _u, y - _v
    e = _A*np.exp(_a*dx**2 + _b*dx*dy + _c*dy**2)
    return (e*(2*_a*dx + _b*dy)).sum(-1), (e*(_b*dx + 2*_c*dy)).sum(-1)


def _grad_scalar(x: float, y: float):
    gx = gy = 0.0
    for k in range(4):
        dx, dy = x - _u[k], y - _v[k]
        e = _A[k]*math.exp(_a[k]*dx*dx + _b[k]*dx*dy + _c[k]*dy*dy)
        gx += e*(2*_a[k]*dx + _b[k]*dy)
        gy += e*(_b[k]*dx + 2*_c[k]*dy)
    return gx, gy


def in_R(X) -> np.ndarray:
    X = np.asarray(X)
    return ((X[..., 0] - R_C[0])**2 + (X[..., 1] - R_C[1])**2) < RAD**2


def in_P(X) -> np.ndarray:
    X = np.asarray(X)
    return ((X[..., 0] - P_C[0])**2 + (X[..., 1] - P_C[1])**2) < RAD**2


def em_chain(x0, n_steps: int, rng: np.random.Generator, chunk: int = 200_000) -> np.ndarray:
    """One Euler-Maruyama trajectory (n_steps + 1, 2) of Eq. 26 (no stopping)."""
    out = np.empty((n_steps + 1, 2))
    out[0] = x0
    x, y = float(x0[0]), float(x0[1])
    A, a, b, c, u, v = (_A.tolist(), _a.tolist(), _b.tolist(), _c.tolist(), _u.tolist(), _v.tolist())
    exp, s, dt = math.exp, NOISE, DT
    pos = 1
    while pos <= n_steps:
        m = min(chunk, n_steps + 1 - pos)
        G = rng.standard_normal((m, 2)).tolist()
        xs, ys = [], []
        for g0, g1 in G:
            gx = gy = 0.0
            for k in range(4):
                dx, dy = x - u[k], y - v[k]
                e = A[k]*exp(a[k]*dx*dx + b[k]*dx*dy + c[k]*dy*dy)
                gx += e*(2*a[k]*dx + b[k]*dy)
                gy += e*(b[k]*dx + 2*c[k]*dy)
            x, y = x - gx*dt + s*g0, y - gy*dt + s*g1
            xs.append(x)
            ys.append(y)
        out[pos:pos + m, 0], out[pos:pos + m, 1] = xs, ys
        pos += m
    return out


def short_trajs(starts: np.ndarray, L: int, rng: np.random.Generator):
    """L-step trajectories from each start, stopped on entering R or P (position held fixed, Gaussian 0, as in the authors' code).
    Returns X (K, L+1, 2), G (K, L, 2) standard Gaussians, length (K,) = L ^ stop step, hit (K,) 1_P(stop) or NaN."""
    K = len(starts)
    X = np.empty((K, L + 1, 2))
    G = np.zeros((K, L, 2))
    x = np.array(starts, float)
    X[:, 0] = x
    alive = np.ones(K, bool)
    length = np.full(K, L, np.int64)
    hit = np.full(K, np.nan)
    for l in range(L):
        g = rng.standard_normal((K, 2))
        idx = np.flatnonzero(alive)
        if len(idx) == 0:
            X[:, l + 1:] = x[:, None, :]
            break
        gx, gy = grad_potential(x[idx, 0], x[idx, 1])
        x[idx] = x[idx] - DT*np.column_stack([gx, gy]) + NOISE*g[idx]
        G[idx, l] = g[idx]
        X[:, l + 1] = x
        r, p = in_R(x[idx]), in_P(x[idx])
        stop = r | p
        if stop.any():
            s = idx[stop]
            alive[s] = False
            length[s] = l + 1
            hit[s] = p[stop].astype(float)
    return X, G, length, hit


# Data (paper III.1.1)

@dataclass
class Data:
    X: np.ndarray
    G: np.ndarray
    length: np.ndarray
    hit: np.ndarray
    L: int
    K: int          # train + validation trajectories (K * L = 1.6e4 or 1.6e5). 2K are drawn, K go to test

    def __len__(self):
        return len(self.length)

    def segments(self, idx) -> "ito.Segments":
        idx = np.asarray(idx)
        m = len(idx)
        return ito.Segments(self.X[idx], NOISE*self.G[idx], np.zeros(m, np.int64), self.length[idx], self.hit[idx],
                           np.ones(m))


def boltz_training_trajectory(data_seed: int) -> np.ndarray:
    return em_chain(P_C, N_BOLTZ_TRAJ, np.random.default_rng([KEY, 1, data_seed]))


def uniform_starts(n: int, rng: np.random.Generator) -> np.ndarray:
    xa, xb, ya, yb = UNIF_BOX
    out = np.empty((0, 2))
    while len(out) < n:
        P = np.column_stack([rng.uniform(xa, xb, 2*n), rng.uniform(ya, yb, 2*n)])
        out = np.concatenate([out, P[~(in_R(P) | in_P(P))]])
    return out[:n]


def make_data(kind: str, L: int, data_seed: int = 0, traj: np.ndarray | None = None) -> Data:
    K = (16_000 if kind == "boltz" else 160_000)//L
    rng = np.random.default_rng([KEY, 2, data_seed, L, 0 if kind == "boltz" else 1])
    if kind == "boltz":
        if traj is None:
            traj = boltz_training_trajectory(data_seed)
        pts = traj[~(in_R(traj) | in_P(traj))]
        starts = pts[rng.integers(len(pts), size=2*K)]
    elif kind == "unif":
        starts = uniform_starts(2*K, rng)
    else:
        raise ValueError(kind)
    X, G, length, hit = short_trajs(starts, L, rng)
    return Data(X, G, length, hit, L, K)


def split(data: Data, batch_seed: int):
    """The authors' split: random half to test (train_test_split, train_size=K), then KFold(2) halves -> train, validation.
        Global numpy state was set from the batch seed, so the split depends on the batch seed only.
    """
    rng = np.random.default_rng([KEY, 3, batch_seed])
    perm = rng.permutation(len(data))
    test, tv = perm[data.K:], perm[:data.K]
    tv = tv[rng.permutation(len(tv))]
    half = len(tv)//2
    return tv[half:], tv[:half], test, rng


# The loss

_MB = SimpleNamespace(eps=D, dt=DT)      # what ito_residual.residual_terms reads: model.eps (= D) and model.dt


@contextlib.contextmanager
def seg_len(L: int):
    old = ito.L_SEG
    ito.L_SEG = L
    try:
        yield
    finally:
        ito.L_SEG = old


def id_residual(f, gf, seg, L: int):
    """h = Id (a = 1, b = 0): f_end - f_0 - sum grad f . sigma dW (no drift term, h'' = 0). Not used by ``ito_residual``."""
    import torch
    m = len(seg)
    mask = torch.tensor((np.arange(L)[None, :] < seg.length[:, None]).astype(float), dtype=f.dtype)
    inc = torch.tensor(seg.inc, dtype=f.dtype)
    at_h = torch.as_tensor(~np.isnan(seg.hit))
    u_end = torch.where(at_h, torch.tensor(np.nan_to_num(seg.hit), dtype=f.dtype),
                        f[torch.arange(m), torch.as_tensor(seg.length)])
    mart = ((gf[:, :L]*inc).sum(-1)*mask).sum(1)
    return (u_end - f[:, 0] - mart)**2


def authors_log_residual(f: np.ndarray, gf: np.ndarray, X: np.ndarray, G: np.ndarray, length, hit, eps: float):
    """Transcription of the authors' ``log_ito_loss_term`` (train_committor.py), numpy, for the agreement test only.
    Their arrays are padded: after the stop the position is held fixed and the Gaussian is 0. Their masked net gives
    f = 1_P at the stopped point and zero gradient there."""
    f = f.copy()
    gf = gf.copy()
    for k in range(len(f)):
        if not np.isnan(hit[k]):
            f[k, length[k]:] = hit[k]
            gf[k, length[k]:] = 0.0
    out = np.zeros(len(f))
    for u, gu in ((f, gf), (1 - f, -gf)):
        lg = np.log(u + eps)
        grad_lg = gu/(u + eps)[..., None]
        integral = np.sum(grad_lg[:, :-1]*(-(DT/BETA)*grad_lg[:, :-1] + NOISE*G), axis=(1, 2))
        out += (lg[:, -1] - lg[:, 0] - integral)**2
    return out


def make_net(init_seed: int, hidden: int = HIDDEN):
    import torch
    torch.manual_seed(init_seed)
    return torch.nn.Sequential(torch.nn.Linear(2, hidden), torch.nn.Tanh(), torch.nn.Linear(hidden, hidden),
                               torch.nn.Tanh(), torch.nn.Linear(hidden, 1))


def residuals(net, data: Data, idx, h: str, eps: float, create_graph: bool, mean=None, scale=None):
    """Per-segment squared residual of Eq. 37 for segments ``idx``. h = 'ln' uses ito_residual.residual_terms."""
    import torch
    seg = data.segments(idx)
    X = torch.tensor(seg.X, dtype=torch.float32, requires_grad=True)
    inp = X if mean is None else (X - mean)/scale
    z = net(inp).squeeze(-1)
    gz = torch.autograd.grad(z.sum(), X, create_graph=create_graph)[0]
    z64 = z.double()
    f, fbar = torch.sigmoid(z64), torch.sigmoid(-z64)
    gf = (f*fbar)[..., None]*gz.double()
    if h == "ln":
        with seg_len(data.L):
            return ito.residual_terms(_MB, f, gf, seg, eps=eps, fbar=fbar)
    if h == "id":
        return id_residual(f, gf, seg, data.L)
    raise ValueError(h)


def _eval_loss(net, data, idx, h, eps, B, mean=None, scale=None) -> tuple:
    """Mean of batch means over consecutive batches of B (the code's DataLoader average), and the plain mean."""
    r = np.concatenate([residuals(net, data, idx[a:a + 2000], h, eps, False, mean, scale).detach().numpy()
                        for a in range(0, len(idx), 2000)])
    bm = [r[a:a + B].mean() for a in range(0, len(r), B)]
    return float(np.mean(bm)), float(np.mean(r))


def net_weights(net) -> list:
    import torch
    return [[m.weight.detach().numpy().astype(float).tolist(), m.bias.detach().numpy().astype(float).tolist()]
            for m in net if isinstance(m, torch.nn.Linear)]


def train_authors(data: Data, h: str, eps: float, B: int, init_seed: int, batch_seed: int, max_epochs=MAX_EPOCHS):
    """The authors' loop: shuffled minibatches without replacement, validation = mean of batch means, keep the best
    validation model, stop when the best is older than N_WAIT epochs. Returns the result record with weights."""
    import copy
    import torch
    torch.set_num_threads(1)
    tr, val, test, rng = split(data, batch_seed)
    net = make_net(init_seed)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    hist, best_state, clock = [], None, time.perf_counter()
    epoch = 0
    for epoch in range(max_epochs):
        perm = tr[rng.permutation(len(tr))]
        for a in range(0, len(perm), B):
            opt.zero_grad()
            loss = residuals(net, data, perm[a:a + B], h, eps, True).mean()
            loss.backward()
            opt.step()
        v, _ = _eval_loss(net, data, val, h, eps, B)
        if not np.isfinite(v):
            break
        hist.append(v)
        if v == min(hist):
            best_state = copy.deepcopy(net.state_dict())
        if epoch >= N_WAIT and min(hist) < min(hist[-N_WAIT:]):
            break
    if best_state is not None:
        net.load_state_dict(best_state)
    _, test_loss = _eval_loss(net, data, test, h, eps, B)
    return {"init": init_seed, "bseed": batch_seed, "epochs": epoch + 1, "best_val": float(min(hist)) if hist else None,
            "test_loss": test_loss, "seconds": time.perf_counter() - clock, "weights": net_weights(net),
            "n_train": int(len(tr)), "n_val": int(len(val)), "n_test": int(len(test))}


def train_ito_settings(data: Data, eps: float, seed: int):
    """The ``ito_residual.fit_ito`` choices on the same data (train and validation halves pooled): 2x64 net, input
        standardization, batch ``ito_residual.BATCH`` drawn with replacement, 10% validation, patience
        ``ito_residual.PATIENCE``, at most ``ito_residual.MAX_EPOCHS`` epochs.
    """
    import torch
    torch.set_num_threads(1)
    tr0, val0, test, _ = split(data, seed)
    pool = np.concatenate([tr0, val0])
    rng = np.random.default_rng(seed)
    perm = pool[rng.permutation(len(pool))]
    n_val = max(1, int(ito.VAL_FRAC*len(perm)))
    val, tr = perm[:n_val], perm[n_val:]
    S = data.X[tr][:, ::10].reshape(-1, 2)
    mean_np, scale_np = S.mean(0), S.std(0) + 1e-6
    mean, scale = torch.tensor(mean_np, dtype=torch.float32), torch.tensor(scale_np, dtype=torch.float32)
    net = make_net(seed, ito.HIDDEN)
    opt = torch.optim.Adam(net.parameters(), lr=ito.LR)
    per_epoch = max(1, int(math.ceil(len(tr)/ito.BATCH)))
    best, best_state, wait, clock = np.inf, None, 0, time.perf_counter()
    epoch = 0
    for epoch in range(1, ito.MAX_EPOCHS + 1):
        for _ in range(per_epoch):
            idx = tr[rng.choice(len(tr), size=ito.BATCH)]
            opt.zero_grad()
            loss = residuals(net, data, idx, "ln", eps, True, mean, scale).mean()
            loss.backward()
            opt.step()
        _, v = _eval_loss(net, data, val, "ln", eps, ito.BATCH, mean, scale)
        if v < best - 1e-12:
            best, wait = v, 0
            best_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
        else:
            wait += 1
        if wait >= ito.PATIENCE:
            break
    net.load_state_dict(best_state)
    _, test_loss = _eval_loss(net, data, test, "ln", eps, ito.BATCH, mean, scale)
    return {"init": seed, "bseed": seed, "epochs": epoch, "best_val": float(best), "test_loss": test_loss,
            "seconds": time.perf_counter() - clock, "weights": net_weights(net), "mean": mean_np.tolist(),
            "scale": scale_np.tolist()}


# Settings and units

def _settings() -> dict:
    S = {}
    for L in (10, 40, 100, 200):
        S[f"boltz-ln01-L{L}"] = dict(kind="boltz", L=L, h="ln", eps=0.01, data=0, group="main")
    for L in (50, 100, 200):
        S[f"unif-ln01-L{L}"] = dict(kind="unif", L=L, h="ln", eps=0.01, data=0, group="main")
    for L in (40, 100):
        S[f"boltz-id-L{L}"] = dict(kind="boltz", L=L, h="id", eps=0.0, data=0, group="other")
    for L in (100, 200):
        S[f"unif-id-L{L}"] = dict(kind="unif", L=L, h="id", eps=0.0, data=0, group="other")
    for L in (100, 160):
        S[f"boltz-ln1-L{L}"] = dict(kind="boltz", L=L, h="ln", eps=0.1, data=0, group="other")
    for d in (1, 2):
        S[f"boltz-ln01-L100-d{d}"] = dict(kind="boltz", L=100, h="ln", eps=0.01, data=d, group="luck")
    for kind in ("boltz", "unif"):
        S[f"pahp-{kind}-L100"] = dict(kind=kind, L=100, h="ln", eps=ito.EPS_LOG, data=0, group="pahp")
        S[f"pahpeps-{kind}-L100"] = dict(kind=kind, L=100, h="ln", eps=0.01, data=0, group="pahp")
    for kind in ("boltz", "unif"):            # epsilon comparison, seeds (i, i)
        S[f"eps8-{kind}-L100"] = dict(kind=kind, L=100, h="ln", eps=1e-8, data=0, group="eps")
        S[f"eps5-{kind}-L100"] = dict(kind=kind, L=100, h="ln", eps=1e-5, data=0, group="eps")
    for s in S.values():
        s["B"] = 10 if s["kind"] == "boltz" else 100
    return S


SETTINGS = _settings()

TARGETS = {   # (RMSE-b, RMSE-r, log-RMSE-b, log-RMSE-r), read off Figs. 3-4
    "boltz-ln01-L10": (0.028, 0.063, 0.97, 0.59), "boltz-ln01-L40": (0.0135, 0.032, 1.08, 0.30),
    "boltz-ln01-L100": (0.009, 0.0215, 1.40, 0.29), "boltz-ln01-L200": (0.028, 0.0675, 1.90, 0.63),
    "unif-ln01-L50": (0.0045, 0.0088, 1.53, 0.33), "unif-ln01-L100": (0.0069, 0.0150, 1.96, 0.38),
    "unif-ln01-L200": (0.0036, 0.0059, 1.90, 0.37),
    "boltz-id-L40": (0.0165, 0.0345, 2.63, 1.02), "boltz-id-L100": (0.0415, 0.087, 3.69, 1.00),
    "unif-id-L100": (0.018, 0.0305, 3.08, 0.77), "unif-id-L200": (0.0112, 0.0137, 2.93, 0.67),
    "boltz-ln1-L100": (0.0143, 0.033, 1.97, 1.68), "boltz-ln1-L160": (0.0075, 0.0165, 2.05, 0.42),
}
METRICS = ("rmse_b", "rmse_r", "lrmse_b", "lrmse_r")


def units() -> list:
    """One unit per training: (setting, init, batch seed). Groups ``pahp`` and ``eps`` use init 0-9 with batch seed = init."""
    U = []
    for name, s in SETTINGS.items():
        for i in range(N_INIT):
            for j in ((i,) if s["group"] in ("pahp", "eps") else range(N_BSEED)):
                U.append((name, i, j))
    return U


def probe_names() -> list:
    """Settings whose (init 0, batch seed 0) training is run first to measure the cost (the ``probe`` command)."""
    return sorted(SETTINGS)


def unit_cost(name: str) -> float:
    """Seconds of the probe training of ``name`` (falls back to a points-based guess if not probed yet)."""
    p = unit_path(name, 0, 0)
    if p.exists():
        return float(json.loads(p.read_text())["seconds"])
    s = SETTINGS[name]
    return (1.6e5 if s["kind"] == "unif" else 1.6e4)/1e3


def task_units(task: int, n_tasks: int = N_TASKS, costs: dict | None = None) -> list:
    """Longest-processing-time assignment of the units still to run, by probe cost (deterministic given costs)."""
    costs = {n: unit_cost(n) for n in SETTINGS} if costs is None else costs
    U = sorted(units(), key=lambda u: (-costs[u[0]], u[0], u[1], u[2]))
    load = np.zeros(n_tasks)
    mine = []
    for name, i, j in U:
        t = int(np.argmin(load))
        load[t] += costs[name]
        if t == task:
            mine.append((name, i, j))
    return mine


def unit_path(name: str, init: int, bseed: int) -> Path:
    return out_dir()/"train"/name/f"i{init}-b{bseed}.json"


_DATA_CACHE: dict = {}


def run_unit(name: str, init: int, bseed: int, max_epochs: int = MAX_EPOCHS) -> dict:
    s = SETTINGS[name]
    key = (s["kind"], s["L"], s["data"])
    if key not in _DATA_CACHE:
        _DATA_CACHE.clear()
        _DATA_CACHE[key] = make_data(*key)
    data = _DATA_CACHE[key]
    if s["group"] == "pahp":
        r = train_ito_settings(data, s["eps"], init)
    else:
        r = train_authors(data, s["h"], s["eps"], s["B"], init, bseed, max_epochs)
    r.update(setting=name, n_stopped=int(np.sum(~np.isnan(data.hit))), n_in_P=int(np.nansum(data.hit)))
    return r


def _save_unit(name, i, j, log, max_epochs=MAX_EPOCHS):
    p = unit_path(name, i, j)
    if p.exists():
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    r = run_unit(name, i, j, max_epochs)
    tmp = p.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(r))
    tmp.rename(p)
    log(json.dumps({"setting": name, **{k: r[k] for k in ("init", "bseed", "epochs", "best_val", "test_loss",
                                                            "seconds")}}))


# Reference committor (finite differences)

def solve_committor(pot, box, h: float, circles: list, vcut: float = 30.0):
    """Finite differences for div(exp(-beta V) grad q) = 0 on a grid of spacing h over ``box`` (no flux on the box
    edge). ``circles``: (center, radius, value, inside) Dirichlet sets (inside=True: the disk, False: its outside).
    Shortley-Weller arms where a grid arm crosses a circle. Weights exp(-beta (V - Vmin)) at arm midpoints.
    Nodes with beta (V - Vmin) >= vcut (density < e^-vcut of the minimum), or not connected to a Dirichlet set, are
    left out with no flux (their weights would underflow). They get the nearest computed value.
    Returns xs, ys, unknown mask, q (the given values) and qb (values 1 - value)."""
    from scipy import ndimage
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import splu
    xa, xb, ya, yb = box
    nx, ny = int(round((xb - xa)/h)) + 1, int(round((yb - ya)/h)) + 1
    xs, ys = xa + h*np.arange(nx), ya + h*np.arange(ny)
    XX, YY = np.meshgrid(xs, ys, indexing="ij")
    dir_mask = np.zeros((nx, ny), bool)
    bval = np.zeros((nx, ny))
    for C, r, val, inside in circles:
        d2 = (XX - C[0])**2 + (YY - C[1])**2
        m = d2 < r**2 if inside else d2 > r**2
        dir_mask |= m
        bval[m] = val
    Vg = pot(XX, YY)
    vmin = Vg.min()
    active = (BETA*(Vg - vmin) < vcut) | dir_mask
    lab, _ = ndimage.label(active)
    keep = np.isin(lab, np.unique(lab[dir_mask]))
    unk = keep & ~dir_mask
    node = unk | dir_mask
    idx = -np.ones((nx, ny), np.int64)
    idx[unk] = np.arange(unk.sum())
    I, J = np.nonzero(unk)
    n = len(I)
    rows, cols, vals = [], [], []
    rhs = np.zeros(n)
    diag = np.zeros(n)
    px, py = XX[I, J], YY[I, J]
    for axis in (0, 1):
        arms = []
        for sgn in (1, -1):
            ii, jj = I + (sgn if axis == 0 else 0), J + (sgn if axis == 1 else 0)
            iic, jjc = np.clip(ii, 0, nx - 1), np.clip(jj, 0, ny - 1)
            exists = (ii >= 0) & (ii < nx) & (jj >= 0) & (jj < ny) & node[iic, jjc]
            isdir = exists & dir_mask[iic, jjc]
            arm = np.full(n, h)
            bv = bval[iic, jjc].copy()
            if isdir.any():
                k = np.flatnonzero(isdir)
                e = np.array([sgn, 0.0]) if axis == 0 else np.array([0.0, sgn])
                tbest = np.full(len(k), np.inf)
                vbest = np.zeros(len(k))
                for C, r, val, inside in circles:
                    dx, dy = px[k] - C[0], py[k] - C[1]
                    b = dx*e[0] + dy*e[1]
                    c = dx*dx + dy*dy - r*r
                    disc = b*b - c
                    ok = disc >= 0
                    sq = np.sqrt(np.where(ok, disc, 0.0))
                    t = np.where(c > 0, -b - sq, -b + sq)
                    good = ok & (t > 0) & (t <= h*(1 + 1e-9)) & (t < tbest)
                    tbest[good], vbest[good] = t[good], val
                tbest = np.where(np.isfinite(tbest), tbest, h)
                arm[k] = np.clip(tbest, 1e-9*h, h)
                bv[k] = vbest
            mx = px + (sgn*arm/2 if axis == 0 else 0)
            my = py + (sgn*arm/2 if axis == 1 else 0)
            a = np.exp(-BETA*(pot(mx, my) - vmin))
            arms.append((exists, isdir, arm, a, bv, idx[iic, jjc]))
        (e1, d1, h1, a1, b1, n1), (e2, d2, h2, a2, b2, n2) = arms
        both = e1 & e2
        c1 = np.where(both, 2*a1/(h1*(h1 + h2)), np.where(e1, a1/(h*h1), 0.0))
        c2 = np.where(both, 2*a2/(h2*(h1 + h2)), np.where(e2, a2/(h*h2), 0.0))
        for c_, e_, d_, b_, n_ in ((c1, e1, d1, b1, n1), (c2, e2, d2, b2, n2)):
            diag -= c_
            free = e_ & ~d_
            rows.append(np.flatnonzero(free))
            cols.append(n_[free])
            vals.append(c_[free])
            rhs -= np.where(d_, c_*b_, 0.0)
    rows.append(np.arange(n))
    cols.append(np.arange(n))
    vals.append(diag)
    A = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsc()
    # second right-hand side, values 1 - value (q_b = 1 - q in exact arithmetic): rhs = -sum_dir c*bv, so
    # rhs_b = -sum_dir c*(1 - bv) = -c_dir - rhs, with c_dir = -diag - (sum of the free off-diagonal coefficients)
    offsum = np.zeros(n)
    np.add.at(offsum, np.concatenate(rows[:-1]), np.concatenate(vals[:-1]))
    rhs_b = -(-diag - offsum) - rhs
    lu = splu(A, permc_spec="COLAMD")
    sol = lu.solve(np.column_stack([rhs, rhs_b]))
    Q = np.where(dir_mask, bval, 0.0)
    QB = np.where(dir_mask, 1 - bval, 0.0)
    Q[unk], QB[unk] = sol[:, 0], sol[:, 1]
    out = ~node
    if out.any():
        _, (ni, nj) = ndimage.distance_transform_edt(out, return_indices=True)
        Q[out], QB[out] = Q[ni[out], nj[out]], QB[ni[out], nj[out]]
    return xs, ys, unk, Q, QB


class RefCommittor:
    """Interpolated FD committor: bilinear in ln q, ln(1 - q) away from the circles, P1 (Delaunay including circle
    points) on q and 1 - q within ``band``*h of a circle."""

    def __init__(self, xs, ys, Q, QB, h, band: float = 4.0):
        from scipy.interpolate import LinearNDInterpolator, RegularGridInterpolator
        self.h, self.band = h, band
        tiny = 1e-300
        lq = np.log(np.maximum(Q, tiny))
        l1q = np.log(np.maximum(QB, tiny))
        self.bulk = RegularGridInterpolator((xs, ys), np.stack([lq, l1q], -1), bounds_error=False, fill_value=None)
        XX, YY = np.meshgrid(xs, ys, indexing="ij")
        self.near = []
        for C, val in ((R_C, 0.0), (P_C, 1.0)):
            d = np.hypot(XX - C[0], YY - C[1])
            m = (d >= RAD) & (d < RAD + (band + 2)*h)
            nth = int(np.ceil(2*np.pi*RAD/(h/2)))
            th = 2*np.pi*np.arange(nth)/nth
            circ = np.column_stack([C[0] + RAD*np.cos(th), C[1] + RAD*np.sin(th)])
            pts = np.concatenate([np.column_stack([XX[m], YY[m]]), circ])
            vq = np.concatenate([Q[m], np.full(nth, val)])
            vb = np.concatenate([QB[m], np.full(nth, 1 - val)])
            self.near.append((C, LinearNDInterpolator(pts, np.column_stack([vq, vb]))))

    def logs(self, X) -> tuple:
        X = np.asarray(X, float).reshape(-1, 2)
        out = self.bulk(X)
        lq, l1q = out[:, 0].copy(), out[:, 1].copy()
        for C, interp in self.near:
            d = np.hypot(X[:, 0] - C[0], X[:, 1] - C[1])
            m = (d >= RAD) & (d < RAD + self.band*self.h)
            if m.any():
                v = interp(X[m])
                lq[m] = np.log(np.maximum(v[:, 0], 1e-300))
                l1q[m] = np.log(np.maximum(v[:, 1], 1e-300))
        lq[in_R(X)], l1q[in_R(X)] = -np.inf, 0.0
        lq[in_P(X)], l1q[in_P(X)] = 0.0, -np.inf
        return lq, l1q

    def q(self, X) -> np.ndarray:
        return np.exp(self.logs(X)[0])


def load_reference(h: float | None = None) -> RefCommittor:
    h = min(REF_HS) if h is None else h
    z = np.load(out_dir()/"ref"/f"fd_h{h:g}.npz")
    return RefCommittor(z["xs"], z["ys"], z["Q"], z["QB"], h)


# AMS (reactive set, optional rate)

def exit_points(n: int, rng: np.random.Generator, sigma: float = 1.0, chains: int = 64) -> np.ndarray:
    """First point outside the circle of radius sigma*RAD around R after each visit of R (the code's initial
    conditions for AMS). A chain that reaches P restarts at the R minimum."""
    x = np.tile(R_C, (chains, 1))
    armed = np.ones(chains, bool)
    out = []
    while len(out) < n:
        gx, gy = grad_potential(x[:, 0], x[:, 1])
        x = x - DT*np.column_stack([gx, gy]) + NOISE*rng.standard_normal((chains, 2))
        d2 = ((x - R_C)**2).sum(1)
        fire = armed & (d2 > (sigma*RAD)**2)
        if fire.any():
            out.extend(x[fire].tolist())
            armed[fire] = False
        armed |= d2 < RAD**2
        p = in_P(x)
        if p.any():
            x[p] = R_C
            armed[p] = True
    return np.array(out[:n])


def simulate_until(starts: np.ndarray, rng: np.random.Generator, max_steps: int = 2_000_000) -> list:
    """Paths from each start until R or P (start included). Returns a list of (len, 2) arrays."""
    m = len(starts)
    x = np.array(starts, float)
    alive = ~(in_R(x) | in_P(x))
    hist = [x.copy()]
    stop_at = np.where(alive, -1, 0)
    step = 0
    while alive.any() and step < max_steps:
        idx = np.flatnonzero(alive)
        gx, gy = grad_potential(x[idx, 0], x[idx, 1])
        x[idx] = x[idx] - DT*np.column_stack([gx, gy]) + NOISE*rng.standard_normal((len(idx), 2))
        step += 1
        hist.append(x.copy())
        s = in_R(x[idx]) | in_P(x[idx])
        stop_at[idx[s]] = step
        alive[idx[s]] = False
    H = np.stack(hist, 1)
    return [H[i, :stop_at[i] + 1] if stop_at[i] >= 0 else H[i] for i in range(m)]


def ams(score, x0s: np.ndarray, k: int, rng: np.random.Generator) -> dict:
    """AMS for P(reach P before R) from initial conditions x0s (one replica each), killing the k lowest maximal guide
        values per iteration (ties killed together). ``score`` maps (m, 2) -> (m,), called on states outside R and P.
        Returns the estimate, the final paths and the number of simulation steps.
    """
    n = len(x0s)

    def scores_of(path):
        s = np.empty(len(path))
        r, p = in_R(path), in_P(path)
        o = ~(r | p)
        s[r], s[p] = -np.inf, np.inf
        if o.any():
            s[o] = score(path[o])
        return s

    paths = simulate_until(x0s, rng)
    steps = sum(len(p) - 1 for p in paths)
    S = [scores_of(p) for p in paths]
    lev = np.array([s.max() for s in S])
    logw, iters = 0.0, 0
    while not np.all(lev == np.inf):
        z = np.partition(lev, k - 1)[k - 1]
        killed = np.flatnonzero(lev <= z)
        if len(killed) == n:
            return {"p": 0.0, "paths": paths, "steps": steps, "iters": iters}
        surv = np.flatnonzero(lev > z)
        logw += math.log1p(-len(killed)/n)
        parents = surv[rng.integers(len(surv), size=len(killed))]
        branch = [int(np.argmax(S[q] > z)) for q in parents]
        conts = simulate_until(np.array([paths[q][b] for q, b in zip(parents, branch)]), rng)
        new_paths, new_S = {}, {}
        for i, q, b, c in zip(killed, parents, branch, conts):
            new_paths[i] = np.concatenate([paths[q][:b + 1], c[1:]])
            new_S[i] = np.concatenate([S[q][:b + 1], scores_of(c[1:])]) if len(c) > 1 else S[q][:b + 1].copy()
            steps += len(c) - 1
        for i in killed:
            paths[i], S[i] = new_paths[i], new_S[i]
            lev[i] = S[i].max()
        iters += 1
    return {"p": math.exp(logw), "paths": paths, "steps": steps, "iters": iters}


# Evaluation

def mlp_logit(weights: list, X: np.ndarray, mean=None, scale=None) -> np.ndarray:
    H = np.asarray(X, float)
    if mean is not None:
        H = (H - np.asarray(mean))/np.asarray(scale)
    for li, (W, b) in enumerate(weights):
        H = H @ np.asarray(W).T + np.asarray(b)
        if li < len(weights) - 1:
            H = np.tanh(H)
    return H[:, 0]


def log_sigmoid(z):
    return -np.logaddexp(0.0, -z)


def metrics(lq: np.ndarray, l1q: np.ndarray, z: np.ndarray) -> tuple:
    """Eq. 40 RMSE and Eq. 41 log-RMSE (both log terms under one root)."""
    rmse = float(np.sqrt(np.mean((np.exp(lq) - 1/(1 + np.exp(-z)))**2)))
    lr = float(np.sqrt(np.mean((lq - log_sigmoid(z))**2 + (l1q - log_sigmoid(-z))**2)))
    return rmse, lr


# Commands

def run_ref(log=print, hs=REF_HS):
    od = out_dir()/"ref"
    od.mkdir(parents=True, exist_ok=True)
    conv = {}
    circles = [(R_C, RAD, 0.0, True), (P_C, RAD, 1.0, True)]
    probe = np.random.default_rng([KEY, 9]).uniform([-1.5, -0.3], [1.1, 1.9], (4000, 2))
    probe = probe[~(in_R(probe) | in_P(probe))]
    for h in hs:
        t0 = time.perf_counter()
        xs, ys, unk, Q, QB = solve_committor(potential, REF_BOX, h, circles)
        np.savez_compressed(od/f"fd_h{h:g}.npz", xs=xs, ys=ys, Q=Q, QB=QB)
        ref = RefCommittor(xs, ys, Q, QB, h)
        lq, l1q = ref.logs(probe)
        conv[h] = (lq, l1q)
        log(json.dumps({"h": h, "unknowns": int(unk.sum()), "seconds": time.perf_counter() - t0,
                        "max_abs_q_plus_qb_minus_1": float(np.abs(Q + QB - 1)[unk].max()),
                        "q_min": float(Q[unk].min()), "q_max": float(Q[unk].max())}))
    rec = {}
    for a, b in zip(hs[:-1], hs[1:]):
        rec[f"{a:g}->{b:g}"] = {"rms_dlogq": float(np.sqrt(np.mean((conv[a][0] - conv[b][0])**2))),
                                "rms_dlog1mq": float(np.sqrt(np.mean((conv[a][1] - conv[b][1])**2))),
                                "max_dq": float(np.max(np.abs(np.exp(conv[a][0]) - np.exp(conv[b][0]))))}
    log(json.dumps({"convergence_probe": rec}))
    ref = load_reference(hs[-1])
    # Boltzmann evaluation set
    t0 = time.perf_counter()
    traj = em_chain(P_C, N_BOLTZ_EVAL, np.random.default_rng([KEY, 10]))
    pts = traj[~(in_R(traj) | in_P(traj))]
    del traj
    B = pts[np.random.default_rng([KEY, 11]).integers(len(pts), size=N_EVAL)]
    log(json.dumps({"boltz_eval_seconds": time.perf_counter() - t0, "boltz_frac_outside": float(len(pts)/(N_BOLTZ_EVAL + 1))}))
    del pts
    # reactive set: 10 AMS runs, N_rep = 200, k = 1, reference committor as guide
    rng = np.random.default_rng([KEY, 12])
    react, ps = [], []
    for run in range(REACT_RUNS):
        t0 = time.perf_counter()
        x0 = exit_points(REACT_NREP, rng)
        res = ams(ref.q, x0, 1, rng)
        P = np.concatenate(res["paths"])
        react.append(P[~(in_R(P) | in_P(P))])
        ps.append(res["p"])
        log(json.dumps({"react_run": run, "p": res["p"], "iters": res["iters"], "steps": res["steps"],
                        "points": int(len(react[-1])), "seconds": time.perf_counter() - t0}))
    allr = np.concatenate(react)
    Rs = allr[np.random.default_rng([KEY, 13]).integers(len(allr), size=N_EVAL)]
    out = {}
    for name, S in (("boltz", B), ("react", Rs)):
        lq, l1q = ref.logs(S)
        out[name] = S
        out[name + "_lq"], out[name + "_l1q"] = lq, l1q
        for h in hs[:-1]:
            r2 = RefCommittor(**{k: v for k, v in np.load(od/f"fd_h{h:g}.npz").items()}, h=h)
            a, b = r2.logs(S)
            log(json.dumps({"set": name, "h": h, "vs_finest_rms_dlogq": float(np.sqrt(np.mean((a - lq)**2))),
                            "vs_finest_logrmse_term": float(np.sqrt(np.mean((a - lq)**2 + (b - l1q)**2))),
                            "vs_finest_rmse_q": float(np.sqrt(np.mean((np.exp(a) - np.exp(lq))**2)))}))
    np.savez_compressed(od/"eval_sets.npz", react_p=np.array(ps), **out)
    log(json.dumps({"react_p_mean": float(np.mean(ps)), "react_p_sd": float(np.std(ps, ddof=1))}))


def run_probe(index: int, log=print, max_epochs: int = MAX_EPOCHS):
    name = probe_names()[index]
    _save_unit(name, 0, 0, log, max_epochs)


def run_train(task: int, log=print, max_epochs: int = MAX_EPOCHS):
    costs = {n: unit_cost(n) for n in SETTINGS}
    log(json.dumps({"task": task, "costs": costs}))
    for name, i, j in task_units(task, costs=costs):
        _save_unit(name, i, j, log, max_epochs)


def run_extra(log=print):
    """The trainings of the epsilon comparison (group ``eps``), run after the main trainings."""
    for name, i, j in units():
        if SETTINGS[name]["group"] == "eps":
            _save_unit(name, i, j, log)


def run_eval(log=print):
    z = np.load(out_dir()/"ref"/"eval_sets.npz")
    rows = []
    for name, i, j in units():
        p = unit_path(name, i, j)
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        m = {}
        for s, tag in (("boltz", "b"), ("react", "r")):
            zz = mlp_logit(r["weights"], z[s], r.get("mean"), r.get("scale"))
            m["rmse_" + tag], m["lrmse_" + tag] = metrics(z[s + "_lq"], z[s + "_l1q"], zz)
        rows.append({"setting": name, "init": r["init"], "bseed": r["bseed"], "test_loss": r["test_loss"],
                     "best_val": r["best_val"], "epochs": r["epochs"], "seconds": r["seconds"], **m})
    (out_dir()/"eval.json").write_text(json.dumps(rows))
    log(json.dumps({"models": len(rows)}))
    return rows


def summarize(rows: list) -> dict:
    by = {}
    for r in rows:
        by.setdefault(r["setting"], []).append(r)
    S = {}
    for name, rs in by.items():
        rs = sorted(rs, key=lambda r: (r["init"], r["bseed"]))
        tl = np.array([r["test_loss"] if r["test_loss"] is not None and np.isfinite(r["test_loss"]) else np.inf
                       for r in rs])
        best = rs[int(np.argmin(tl))]
        first10 = [r for r in rs if r["init"] == r["bseed"]] or rs[:10]
        d = {"n": len(rs), "best_by_test_loss": {m: best[m] for m in METRICS},
             "best_init_bseed": [best["init"], best["bseed"]],
             "median_epochs": float(np.median([r["epochs"] for r in rs])),
             "median_seconds": float(np.median([r["seconds"] for r in rs]))}
        for m in METRICS:
            v = np.array([r[m] for r in rs])
            d[m] = {"min": float(v.min()), "q25": float(np.quantile(v, .25)), "median": float(np.median(v)),
                    "q75": float(np.quantile(v, .75)), "max": float(v.max()),
                    "first10_median": float(np.median([r[m] for r in first10])),
                    "first10_range": [float(min(r[m] for r in first10)), float(max(r[m] for r in first10))]}
        if name in TARGETS:
            d["target"] = dict(zip(METRICS, TARGETS[name]))
            d["ratio_best_over_target"] = {m: best[m]/t for m, t in zip(METRICS, TARGETS[name])}
        S[name] = d
    return S


def run_report(log=print):
    """Per-setting summary against the paper's values -> OUT/summary.json (saved as
    results/mueller_brown/reproduction_summary.json), and the epsilon comparison -> OUT/eps_comparison.json (saved
    as results/mueller_brown/delta_comparison.json)."""
    rows = json.loads((out_dir()/"eval.json").read_text())
    S = summarize(rows)
    (out_dir()/"summary.json").write_text(json.dumps({"settings": S}, indent=1))
    for name, d in S.items():
        t = d.get("target")
        line = f"{name:22s} n={d['n']:3d} "
        for m in METRICS:
            line += f"{m}: best {d['best_by_test_loss'][m]:.3g}" + (f" (paper {t[m]:.3g})" if t else "")
            line += f" med {d[m]['median']:.3g} [{d[m]['q25']:.3g},{d[m]['q75']:.3g}] min {d[m]['min']:.3g}; "
        log(line)
    E = eps_comparison(rows)
    (out_dir()/"eps_comparison.json").write_text(json.dumps(E, indent=1))
    for k, v in E.items():
        log(f"{k}: " + json.dumps(v))
    return S


def eps_comparison(rows: list) -> dict:
    """Paired seeds (init i, batch seed i), i = 0-9, at eps = 0.01 (main setting), 1e-5 and 1e-8."""
    out = {}
    for kind in ("boltz", "unif"):
        for tag, name in (("0.01", f"{kind}-ln01-L100"), ("1e-5", f"eps5-{kind}-L100"), ("1e-8", f"eps8-{kind}-L100")):
            rs = [r for r in rows if r["setting"] == name and r["init"] == r["bseed"]]
            if not rs:
                continue
            out[f"{kind}-L100 eps={tag}"] = {"n": len(rs), **{m: {"median": float(np.median([r[m] for r in rs])),
                                                                 "min": float(min(r[m] for r in rs)),
                                                                 "max": float(max(r[m] for r in rs))}
                                                             for m in METRICS}}
    return out


def run_ams(log=print, runs: int = 20, n: int = 200, kill: float = 0.05):
    """Optional, descriptive: p from the first exit of R, with the reference, best and median-test-loss models of
    Boltzmann L = 100 and Uniform L = 100 (main setting, h = ln, eps = 0.01)."""
    ref = load_reference()
    rows = json.loads((out_dir()/"eval.json").read_text())
    scores = {"reference": ref.q}
    picks = [("boltz-ln01-L100", ("best", "median")), ("unif-ln01-L100", ("best", "median")),
             ("eps8-unif-L100", ("median",)), ("pahp-unif-L100", ("median",))]
    for name, tags in picks:
        rs = sorted([r for r in rows if r["setting"] == name], key=lambda r: r["test_loss"])
        if not rs:
            continue
        for tag in tags:
            r = rs[0] if tag == "best" else rs[len(rs)//2]
            w = json.loads(unit_path(name, r["init"], r["bseed"]).read_text())
            scores[f"{name}-{tag}"] = (lambda W, M, S: (lambda X: mlp_logit(W, X, M, S)))(
                w["weights"], w.get("mean"), w.get("scale"))
    rng0 = np.random.default_rng([KEY, 20])
    x0all = exit_points(10_000, rng0)
    p_exact = float(np.mean(ref.q(x0all)))
    log(json.dumps({"p_exact_mean_q_over_exits": p_exact}))
    k = max(1, int(math.ceil(kill*n)))
    res = {"p_exact": p_exact}
    for tag, sc in scores.items():
        rng = np.random.default_rng([KEY, 21, len(tag)])
        est, steps = [], []
        for _ in range(runs):
            x0 = exit_points(n, rng)
            o = ams(sc, x0, k, rng)
            est.append(o["p"])
            steps.append(o["steps"])
        est = np.array(est)
        lr = np.log(np.maximum(est, 1e-3*p_exact)/p_exact)
        res[tag] = {"mean": float(est.mean()), "ci95": float(1.96*est.std(ddof=1)/math.sqrt(runs)),
                    "sd_log_ratio": float(lr.std(ddof=1)), "zeros": int(np.sum(est == 0)),
                    "mean_steps": float(np.mean(steps)), "est": est.tolist()}
        log(json.dumps({tag: {k2: v for k2, v in res[tag].items() if k2 != "est"}}))
    # The continuous-q value is below the dt = 1e-4 chain's probability (paths can step over R undetected).
    # So the AMS baseline is the reference-guide arm, which is unbiased for the chain.
    p_ref = res["reference"]["mean"]
    for tag in scores:
        est = np.array(res[tag]["est"])
        res[tag]["mean_over_ref_arm"] = float(est.mean()/p_ref)
        res[tag]["sd_log_ratio_ref_arm"] = float(np.log(np.maximum(est, 1e-3*p_ref)/p_ref).std(ddof=1))
        res[tag]["within_2x_of_ref_arm"] = int(np.sum(np.abs(np.log(np.maximum(est, 1e-300)/p_ref)) <= math.log(2)))
        log(json.dumps({tag: {k2: res[tag][k2] for k2 in ("mean_over_ref_arm", "sd_log_ratio_ref_arm",
                                                           "within_2x_of_ref_arm", "zeros")}}))
    (out_dir()/"ams.json").write_text(json.dumps(res, indent=1))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["ref", "probe", "train", "extra", "eval", "ams", "report"])
    ap.add_argument("index", nargs="?", type=int, default=0)
    a = ap.parse_args(argv)

    def log(s):
        print(s, flush=True)

    if a.command == "ref":
        run_ref(log)
    elif a.command == "probe":
        run_probe(a.index, log)
    elif a.command == "train":
        run_train(a.index, log)
    elif a.command == "extra":
        run_extra(log)
    elif a.command == "eval":
        run_eval(log)
    elif a.command == "report":
        run_report(log)
    elif a.command == "ams":
        run_ams(log)


if __name__ == "__main__":
    main(sys.argv[1:])
