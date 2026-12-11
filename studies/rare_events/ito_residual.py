"""Ito residual loss: label-free training of a guide on the gated diffusion (our adaptation of Pigeon, Stoltz &
Lelievre 2026, arXiv 2607.21425).

Supports Section 4.5 (label-free training, Fig. 5). The saved summaries are
results/gated_diffusion/label_free/ito_residual_{base,preload}.json (``summary``). No exact committor value enters
training. The guide f = sigmoid(network logit) is trained with the two-sided Ito-formula residual (their Eq. 37,
h = ln) on trajectory segments of at most L steps produced by the sampler itself (see ``residual_terms``). A segment
that reaches the horizon ends at the outcome 1{x_N > threshold}. Rounds 0-3 follow the exact-label guides
(``gated_diffusion_learned``). The loss is reused by ``mueller_brown_check``, ``ito_residual_restarts`` and
``ito_residual_short``.

Arms (seeds 0-2): ``pigeon`` (AMS replica trajectories cut into L-step segments, each with its replica's AMS weight,
plus terminal segments of the final ensemble), ``pigphase`` (``pigeon`` with phase reweighting), ``itoplain`` (segments
starting at the states AMS newly simulates, uniform weights) and ``itophase`` (``itoplain`` with phase reweighting).

Steps (``python -m studies.rare_events.ito_residual {tasks,run,analyze,summary} STEP [INDEX]``, per ``GATED_VARIANT``,
rows in $RARE_EVENTS_OUT/ito_residual/<variant>/<step>):
- ``check``: 1 task. The residual of the exact committor against perturbed guides on x-guided segments.
- ``train``: 12 tasks = 4 arms x 3 seeds. Models: gated_diffusion_<variant>/models/<arm>-<seed>-r<round>.pkl.
- ``eval``: AMS n = 200, kill 5%, 50 runs per guide in blocks of 10: the exact guide and the 12 models.
- ``diag``: 1 task. The overlap and Dpath (``gated_diffusion_learned.hdiag``) for the 12 final-round models.
``summary`` prints the per-variant summary (degraded counts, overlap prediction, per-model table).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from studies.rare_events.common import SEED_KEYS

ARMS = ("pigeon", "pigphase", "itoplain", "itophase")
SEEDS = (0, 1, 2)
L_SEG = 100                 # segment length in steps (0.1 time units)
EPS_LOG = 1e-8              # epsilon of the log residual, below the smallest p of interest (about 2.8e-7)
HARV = dict(runs=20, n=100, kill=0.1, cap=6000, keep_cut=0.01, keep_visit=2e-4)
BATCH, LR, MAX_EPOCHS, PATIENCE, VAL_FRAC, HIDDEN = 100, 1e-3, 100, 20, 0.1, 64
REPS, BLOCK, N_EVAL, KILL_EVAL = 50, 10, 200, 0.05
CLIP = 20.0
KEY = SEED_KEYS["ito_residual"]                     # seed key of the evaluation runs


def _sd():
    from .reweighting_ablation import _sd as ablation_sd
    return ablation_sd()


def out_dir() -> Path:
    return Path(os.environ.get("RARE_EVENTS_OUT", "output"))/"ito_residual"/_sd().VARIANT


# --------------------------------------------------------------------------- segments

@dataclass
class Segments:
    """Trajectory segments, padded to L_SEG steps. ``X`` (m, L+1, 2): states, padding repeats the last state.
    ``inc`` (m, L, 2): the noise sigma dW of each step, padding 0. ``start``: first step. ``length``: steps (1..L).
    ``hit``: the outcome 1{x_N > thr} if the segment ends at the horizon, else NaN. ``w``: the AMS replica weight."""
    X: np.ndarray
    inc: np.ndarray
    start: np.ndarray
    length: np.ndarray
    hit: np.ndarray
    w: np.ndarray

    def __len__(self) -> int:
        return len(self.start)

    def take(self, idx) -> "Segments":
        return Segments(*(a[idx] for a in (self.X, self.inc, self.start, self.length, self.hit, self.w)))

    @staticmethod
    def concat(parts: list) -> "Segments":
        return Segments(*(np.concatenate([getattr(p, k) for p in parts])
                          for k in ("X", "inc", "start", "length", "hit", "w")))

    @staticmethod
    def empty() -> "Segments":
        return Segments(np.zeros((0, L_SEG + 1, 2)), np.zeros((0, L_SEG, 2)), np.zeros(0, np.int64),
                        np.zeros(0, np.int64), np.zeros(0), np.zeros(0))


def drift_at(model, X: np.ndarray, steps: np.ndarray) -> np.ndarray:
    """Drift of the Euler-Maruyama step taken from state X (..., 2) at step ``steps`` (same leading shape)."""
    codes = model.step_tilts()[np.minimum(steps, model.steps - 1)]
    out = np.zeros_like(X, dtype=float)
    for c in np.unique(codes):
        m = codes == c
        bx, by = model.drift(X[m][:, 0], X[m][:, 1], int(c))
        out[m, 0], out[m, 1] = bx, by
    return out


def segments_from(model, path: np.ndarray, starts, weight: float) -> Segments:
    """Segments of one full path (N+1, 2) starting at the given steps, each L steps or to the horizon."""
    starts = np.asarray(starts, dtype=np.int64)
    N, L = model.steps, L_SEG
    m = len(starts)
    X, inc = np.empty((m, L + 1, 2)), np.zeros((m, L, 2))
    length = np.minimum(L, N - starts)
    hit = np.full(m, np.nan)
    for i, (s, ln) in enumerate(zip(starts, length)):
        seg = path[s:s + ln + 1]
        X[i, :ln + 1] = seg
        X[i, ln + 1:] = seg[-1]
        st = s + np.arange(ln)
        inc[i, :ln] = seg[1:] - seg[:-1] - drift_at(model, seg[:-1], st)*model.dt
        if s + ln == N:
            hit[i] = float(path[N, 0] > model.threshold)
    return Segments(X, inc, starts, length, hit, np.full(m, float(weight)))


class Recorder:
    """Collects segments during one AMS run, for one data measure (``cut`` or ``visit``)."""

    def __init__(self, model, measure: str, rng: np.random.Generator):
        self.model, self.measure, self.rng, self.parts = model, measure, rng, []

    def visited(self, path: np.ndarray, first_new: int) -> None:
        """States first_new..N-1 of ``path`` were newly simulated (or are the start state)."""
        if self.measure != "visit":
            return
        cand = np.arange(first_new, self.model.steps)
        keep = cand[self.rng.random(len(cand)) < HARV["keep_visit"]]
        if len(keep):
            self.parts.append(segments_from(self.model, path, keep, 1.0))

    def replica(self, path: np.ndarray, weight: float) -> None:
        """A whole replica trajectory with its AMS weight (killed, or in the final ensemble)."""
        if self.measure != "cut":
            return
        cand = np.arange(0, self.model.steps, L_SEG)
        keep = cand[self.rng.random(len(cand)) < HARV["keep_cut"]]
        if len(keep):
            self.parts.append(segments_from(self.model, path, keep, weight))

    def terminal(self, path: np.ndarray, weight: float) -> None:
        """P-side data (``cut`` only): the last L-step segment of a replica in the final ensemble, weighted 1/n."""
        if self.measure != "cut":
            return
        if self.rng.random() < HARV["keep_cut"]:
            self.parts.append(segments_from(self.model, path, [self.model.steps - L_SEG], weight))

    def segments(self) -> Segments:
        return Segments.concat(self.parts) if self.parts else Segments.empty()


def ams_recorded(model, n: int, score, rng: np.random.Generator, rec: Recorder, *, kill: float):
    """``four_well.ams`` (same random stream, same estimate) with a recorder of replica trajectories and weights."""
    from . import diffusion_core, four_well
    k = max(1, int(math.ceil(kill*n)))
    n_steps = model.steps
    traj = four_well.simulate(model, np.tile(model.x0, (n, 1)), np.zeros(n, dtype=np.int64),
                              rng.standard_normal((n, n_steps, 2)))
    for i in range(n):
        rec.visited(traj[i], 0)
    S = diffusion_core.path_scores(model, score, traj)
    best = S.max(axis=1)
    cost, log_weight, it = n*n_steps, 0.0, 0
    while True:
        z = np.partition(best, k - 1)[k - 1]
        if z == np.inf:
            break
        killed = np.flatnonzero(best <= z)
        w_now = math.exp(log_weight)/n
        if len(killed) == n:
            for i in range(n):
                rec.replica(traj[i], w_now)
            return 0.0, cost
        for i in killed:
            rec.replica(traj[i], w_now)
        survivors = np.flatnonzero(best > z)
        log_weight += math.log1p(-len(killed)/n)
        parents = survivors[rng.integers(len(survivors), size=len(killed))]
        branch = np.argmax(S[parents] > z, axis=1).astype(np.int64)
        traj[killed], S[killed] = traj[parents], S[parents]
        resume = branch < n_steps
        if resume.any():
            ids, js = killed[resume], branch[resume]
            new = four_well.simulate(model, traj[ids, js], js, diffusion_core._noise(rng, model, js))
            for row, (i, j) in enumerate(zip(ids, js)):
                traj[i, j + 1:] = new[row, j + 1:]
                S[i, j + 1:] = diffusion_core.path_scores(model, score, new[row:row + 1, j + 1:], j + 1)[0]
                rec.visited(traj[i], j + 1)
            cost += int(np.sum(n_steps - js))
        best[killed] = S[killed].max(axis=1)
        it += 1
    w_end = math.exp(log_weight)/n
    for i in range(n):
        rec.replica(traj[i], w_end)
    for i in range(n):
        rec.terminal(traj[i], 1.0/n)
    return math.exp(log_weight)*float(np.mean(best == np.inf)), cost


def harvest(guide, rng: np.random.Generator, keep_rng: np.random.Generator, measure: str) -> tuple:
    sd = _sd()
    parts, steps, runs = [], 0, 0
    for _ in range(HARV["runs"]):
        rec = Recorder(sd.MODEL, measure, keep_rng)
        _, c = ams_recorded(sd.MODEL, HARV["n"], guide, rng, rec, kill=HARV["kill"])
        steps, runs = steps + c, runs + 1
        parts.append(rec.segments())
        if sum(len(p) for p in parts) >= HARV["cap"]:
            break
    seg = Segments.concat(parts)
    return seg.take(np.arange(min(len(seg), HARV["cap"]))), {"harvest_steps": int(steps), "harvest_runs": runs}


# --------------------------------------------------------------------------- the Ito residual

def _feature_consts(model):
    return np.array([*model.edges, model.horizon], dtype=float), float(model.horizon)


def torch_features(model, X, steps):
    """``gated_diffusion.features`` in torch: (x, y, t/T, time left to each protocol event / T), differentiable in X."""
    import torch
    events, T = _feature_consts(model)
    t = steps*model.dt
    left = np.clip(events[None, None, :] - t[..., None], 0.0, None)/T
    rest = torch.tensor(np.concatenate([(t/T)[..., None], left], axis=-1), dtype=X.dtype)
    return torch.cat([X, rest], dim=-1)


def residual_terms(model, f, gf, seg: Segments, eps: float = EPS_LOG, fbar=None):
    """Squared two-sided log residual per segment. ``f`` (m, L+1): values in (0, 1). ``gf`` (m, L+1, 2): grad_x f.
    ``fbar`` = 1 - f (pass it when f can round to 1, e.g. sigmoid(-z)). Numpy arrays or torch tensors.

    Side (a, b) = (1, eps) uses u = f, side (-1, 1 + eps) uses u = 1 - f, grad u = -grad f. For each side, with
    g = u + eps:  ln(u_end + eps) - ln(u_0 + eps) + sum D |grad u|^2 / g^2 dt - sum (grad u . sigma dW) / g."""
    try:
        import torch
        tlib = isinstance(f, torch.Tensor)
    except ImportError:
        tlib = False
    xp = torch if tlib else np
    L = L_SEG
    m = len(seg)
    if fbar is None:
        fbar = 1 - f
    mask = (np.arange(L)[None, :] < seg.length[:, None]).astype(float)
    inc, hit = seg.inc, seg.hit
    rows, end_idx = np.arange(m), seg.length
    at_h = ~np.isnan(hit)
    hit0 = np.nan_to_num(hit)
    if tlib:
        mask, inc = (torch.tensor(a, dtype=f.dtype) for a in (mask, inc))
        rows, end_idx, at_h = torch.as_tensor(rows), torch.as_tensor(end_idx), torch.as_tensor(at_h)
        hit0 = torch.tensor(hit0, dtype=f.dtype)
    D, dt = model.eps, model.dt
    total = 0.0
    for u, gu, u_hit in ((f, gf, hit0), (fbar, -gf, 1 - hit0)):
        u_end = xp.where(at_h, u_hit, u[rows, end_idx])
        g = u[:, :L] + eps
        lhs = xp.log(u_end + eps) - xp.log(u[:, 0] + eps)
        drift = ((-1.0/g**2)*D*(gu[:, :L]**2).sum(-1)*dt*mask).sum(1)
        mart = ((1.0/g)*(gu[:, :L]*inc).sum(-1)*mask).sum(1)
        total = total + (lhs - drift - mart)**2
    return total


def exact_f_and_grad(q, model, seg: Segments, h: float = 0.004):
    """Exact committor and its x-gradient (central difference of the log table). The y-gradient is 0."""
    steps = seg.start[:, None] + np.arange(L_SEG + 1)[None, :]
    t = np.minimum(steps, model.steps)*model.dt
    x, y = seg.X[..., 0], seg.X[..., 1]
    lq = np.asarray(q.log(x, y, t), float)
    dl = (np.asarray(q.log(x + h, y, t), float) - np.asarray(q.log(x - h, y, t), float))/(2*h)
    f = np.exp(lq)
    gf = np.zeros(seg.X.shape)
    gf[..., 0] = f*dl
    return f, gf


# --------------------------------------------------------------------------- training

class _Net:
    def __init__(self, n_in: int, seed: int):
        import torch
        torch.manual_seed(seed)
        self.module = torch.nn.Sequential(torch.nn.Linear(n_in, HIDDEN), torch.nn.Tanh(), torch.nn.Linear(HIDDEN, HIDDEN),
                                          torch.nn.Tanh(), torch.nn.Linear(HIDDEN, 1))


def _batch_loss(model, net, mean, scale, seg: Segments, create_graph: bool):
    import torch
    steps = seg.start[:, None] + np.arange(L_SEG + 1)[None, :]
    steps = np.minimum(steps, model.steps)
    X = torch.tensor(seg.X, dtype=torch.float32, requires_grad=True)
    F = (torch_features(model, X, steps) - mean)/scale
    z = net(F).squeeze(-1)
    gz = torch.autograd.grad(z.sum(), X, create_graph=create_graph)[0]
    z64 = z.double()
    f, fbar = torch.sigmoid(z64), torch.sigmoid(-z64)
    gf = (f*fbar)[..., None]*gz.double()
    return residual_terms(model, f, gf, seg, fbar=fbar)


def fit_ito(seg: Segments, w: np.ndarray, seed: int, log=None) -> tuple:
    """Adam (lr 1e-3) on minibatches of BATCH segments drawn with probability proportional to ``w``, with early
    stopping on the weighted validation loss (patience PATIENCE epochs, at most MAX_EPOCHS)."""
    import torch
    sd = _sd()
    model = sd.MODEL
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(seg))
    n_val = max(1, int(VAL_FRAC*len(seg)))
    val, tr = perm[:n_val], perm[n_val:]
    sample_states = seg.X[tr][:, ::10].reshape(-1, 2)
    sample_steps = (seg.start[tr][:, None] + np.arange(0, L_SEG + 1, 10)[None, :]).reshape(-1)
    Fnp = sd.features(sample_states[:, 0], sample_states[:, 1], np.minimum(sample_steps, model.steps)*model.dt)
    mean_np, scale_np = Fnp.mean(axis=0), Fnp.std(axis=0) + 1e-6
    mean, scale = torch.tensor(mean_np), torch.tensor(scale_np)
    net = _Net(Fnp.shape[1], seed).module
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    p_tr = w[tr]/w[tr].sum()
    w_val = w[val]/w[val].sum()
    per_epoch = max(1, int(math.ceil(len(tr)/BATCH)))
    best, best_state, wait, epoch = np.inf, None, 0, 0
    clock = time.perf_counter()
    for epoch in range(1, MAX_EPOCHS + 1):
        for _ in range(per_epoch):
            idx = tr[rng.choice(len(tr), size=BATCH, p=p_tr)]
            opt.zero_grad()
            loss = _batch_loss(model, net, mean, scale, seg.take(idx), True).mean()
            loss.backward()
            opt.step()
        v = 0.0
        for a in range(0, len(val), 500):
            ids = val[a:a + 500]
            r = _batch_loss(model, net, mean, scale, seg.take(ids), False).detach().numpy()
            v += float(np.sum(w_val[a:a + 500]*r))
        if v < best - 1e-12:
            best, wait = v, 0
            best_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
        else:
            wait += 1
        if log is not None and epoch % 10 == 0:
            log(json.dumps({"epoch": epoch, "val": v, "best": best}))
        if wait >= PATIENCE:
            break
    if best_state is None:
        raise FloatingPointError("validation loss never finite")
    net.load_state_dict(best_state)
    layers = [m for m in net if isinstance(m, torch.nn.Linear)]
    weights = [(m.weight.detach().numpy().astype(np.float64), m.bias.detach().numpy().astype(np.float64))
               for m in layers]
    return weights, mean_np, scale_np, {"epochs": epoch, "best_val": best, "train_seconds": time.perf_counter() - clock,
                                        "train_segments": int(len(tr)), "val_segments": int(n_val)}


def arm_weights(arm: str, seg: Segments) -> np.ndarray:
    from .reweighting_ablation import inverse_frequency
    sd = _sd()
    ph = sd.phase(seg.start*sd.MODEL.dt)
    if arm == "pigeon":
        w = seg.w.copy()
    elif arm == "pigphase":
        tot = np.bincount(ph, weights=seg.w)
        c = 1.0/tot[ph]
        c = np.minimum(c/np.median(c), CLIP)
        w = seg.w*c
    elif arm == "itoplain":
        w = np.ones(len(seg))
    elif arm == "itophase":
        w = inverse_frequency(ph, CLIP).astype(float)
    else:
        raise ValueError(arm)
    return w/w.mean()


def measure_of(arm: str) -> str:
    return "cut" if arm.startswith("pig") else "visit"


def train(arm: str, seed: int, log=print) -> list:
    import pickle
    from . import diffusion_core
    from .four_well_learned import exact_logit
    sd = _sd()
    q = sd.reference()["committor"]
    rng = sd._rng(SEED_KEYS["ito_residual_harvest"], seed)            # same stream for all arms, so round 0 is shared
    keep_rng = sd._rng(SEED_KEYS["ito_residual_keep"], seed)
    pool, records, score = [], [], None
    for r in range(sd.ROUNDS + 1):
        guide = diffusion_core.x_score if score is None else score
        t0 = time.perf_counter()
        seg, info = harvest(guide, rng, keep_rng, measure_of(arm))
        rec = {"arm": arm, "seed": seed, "round": r, "variant": sd.VARIANT, "new_segments": int(len(seg)), **info,
               "harvest_seconds": time.perf_counter() - t0,
               "new_ending_in_target": int(np.nansum(seg.hit)),
               "new_frac_window_start": float(np.mean(sd.phase(seg.start*sd.MODEL.dt) == sd.MODEL.window_phase))}
        pool.append(seg)
        P = Segments.concat(pool)
        w = arm_weights(arm, P)
        weights, mean, scale, fit_info = fit_ito(P, w, seed=1000*seed + r)
        score = sd.MLPScore(weights, mean, scale)
        S_start = np.column_stack([P.X[:, 0, 0], P.X[:, 0, 1], P.start*sd.MODEL.dt])
        err = score.logit_f(sd.features(*S_start.T)) - exact_logit(q, *S_start.T)
        bn = sd.bottleneck(S_start)
        ph = sd.phase(P.start*sd.MODEL.dt)
        rec.update(pool=int(len(P)), pool_ending_in_target=int(np.nansum(P.hit)), **fit_info,
                   rmse_logit_starts=float(np.sqrt(np.mean(err**2))),
                   median_err_bottleneck_starts=float(np.median(err[bn])) if bn.any() else None,
                   pool_bottleneck_starts=int(bn.sum()),
                   weight_share_window=float(w[ph == sd.MODEL.window_phase].sum()/w.sum()),
                   max_weight=float(w.max()))
        records.append(rec)
        log(json.dumps(rec))
        path = sd.OUT/"models"/f"{arm}-{seed}-r{r}.pkl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(score, fh)
    return records


# --------------------------------------------------------------------------- check, eval, diag, summary

def _family(q, seg: Segments, R: np.ndarray, c: float = 0.0, s: float = 0.0):
    """ln f = (1 + s) ln q + c 1_R: the exact committor, steepened by s and shifted by c nats on R."""
    sd = _sd()
    f, gf = exact_f_and_grad(q, sd.MODEL, seg)
    f2 = np.exp((1 + s)*np.log(np.maximum(f, 1e-300)) + np.where(R, c, 0.0))
    g2 = gf*((1 + s)*f2/np.maximum(f, 1e-300))[..., None]
    return residual_terms(sd.MODEL, np.minimum(f2, 1 - 1e-9), g2, seg)


def _region_R(seg: Segments) -> np.ndarray:
    sd = _sd()
    steps = np.minimum(seg.start[:, None] + np.arange(L_SEG + 1), sd.MODEL.steps)
    S = np.column_stack([seg.X[..., 0].ravel(), seg.X[..., 1].ravel(), (steps*sd.MODEL.dt).ravel()])
    return sd.regions(S)["R"].reshape(steps.shape)


def check(gate_runs: int = 6, keep_gate: float = 0.03) -> dict:
    """Implementation check: is the exact committor (close to) the minimizer of the Ito loss?

    (1) x-guided segments of both measures: mean residual of the exact committor vs a constant (= p) guide.
    (2) Gate segments (starts in [g1 - 60, g2) steps, visited by exact-committor-guided AMS) that touch R: paired
    mean residual of ln f = (1 + s) ln q + c 1_R against c = s = 0. ``near_minimizer`` is true if the minimizing c
    over {-1, -0.5, 0, 0.5, 1} lies in [-0.5, 0.5] and the minimizing s over {-0.2, -0.1, 0, 0.1, 0.2} in
    [-0.1, 0.1]."""
    from . import diffusion_core
    sd = _sd()
    M = sd.MODEL
    q = sd.reference()["committor"]
    rng, keep_rng = sd._rng(SEED_KEYS["ito_residual_check"]), sd._rng(SEED_KEYS["ito_residual_check_keep"])
    out = {"variant": sd.VARIANT, "L": L_SEG, "eps": EPS_LOG}
    for measure in ("cut", "visit"):
        seg, info = harvest(diffusion_core.x_score, rng, keep_rng, measure)
        R = _region_R(seg)
        w = seg.w/seg.w.sum()
        exact = _family(q, seg, R)
        const = residual_terms(M, np.full((len(seg), L_SEG + 1), sd.reference()["p"]), np.zeros(seg.X.shape), seg)
        out[measure] = {"segments": int(len(seg)), "ending_in_target": int(np.nansum(seg.hit)),
                        "touching_R": int(R.any(1).sum()), **info,
                        "weighted_mean": {"exact": float(np.sum(w*exact)), "constant_p": float(np.sum(w*const))},
                        "median": {"exact": float(np.median(exact)), "constant_p": float(np.median(const))}}
    g1, g2 = (int(round(v/M.dt)) for v in M.gate)
    parts = []
    for _ in range(gate_runs):
        rec = Recorder(M, "visit", keep_rng)
        saved, HARV["keep_visit"] = HARV["keep_visit"], keep_gate
        try:
            ams_recorded(M, HARV["n"], q, rng, rec, kill=HARV["kill"])
        finally:
            HARV["keep_visit"] = saved
        s_ = rec.segments()
        parts.append(s_.take(np.flatnonzero((s_.start >= g1 - 60) & (s_.start < g2))))
    seg = Segments.concat(parts)
    R = _region_R(seg)
    seg = seg.take(np.flatnonzero(R.any(1)))
    R = R[R.any(1)]
    base = _family(q, seg, R)
    se = lambda d: float(d.std()/np.sqrt(len(d)))
    shift = {c: _family(q, seg, R, c=c) - base for c in (-1.0, -0.5, 0.5, 1.0)}
    power = {s: _family(q, seg, R, s=s) - base for s in (-0.2, -0.1, 0.1, 0.2)}
    best_c = min([0.0, *shift], key=lambda c: 0.0 if c == 0.0 else float(shift[c].mean()))
    best_s = min([0.0, *power], key=lambda s: 0.0 if s == 0.0 else float(power[s].mean()))
    out["gate"] = {"segments_touching_R": int(len(seg)), "exact_mean": float(base.mean()),
                   "exact_median": float(np.median(base)),
                   "mean_abs_dlnq": float(np.mean(np.abs(np.diff(np.log(np.maximum(exact_f_and_grad(q, M, seg)[0][:, [0, -1]],
                                                                                    1e-300)), axis=1)))),
                   "shift_diff": {str(c): [float(d.mean()), se(d)] for c, d in shift.items()},
                   "power_diff": {str(s): [float(d.mean()), se(d)] for s, d in power.items()},
                   "argmin_c": best_c, "argmin_s": best_s,
                   "near_minimizer": bool(abs(best_c) <= 0.5 and abs(best_s) <= 0.1)}
    return out


def score_names() -> list[str]:
    return ["oracle"] + [f"{a}-{s}" for a in ARMS for s in SEEDS]


def tasks(stage: str) -> list[dict]:
    if stage in ("check", "diag"):
        return [{}]
    if stage == "train":
        return [{"arm": a, "seed": s} for a in ARMS for s in SEEDS]
    if stage == "eval":
        return [{"score": n, "reps": list(range(a, a + BLOCK))} for n in score_names() for a in range(0, REPS, BLOCK)]
    raise ValueError(stage)


def run(stage: str, index: int) -> None:
    from .reweighting_ablation import _write
    from . import four_well
    sd = _sd()
    task = tasks(stage)[index]
    if stage == "check":
        rows = [check()]
    elif stage == "train":
        rows = train(task["arm"], task["seed"])
    elif stage == "diag":
        names = score_names()[1:]
        have = [n for n in names if (sd.OUT/"models"/f"{n}-r{sd.ROUNDS}.pkl").exists()]
        res = sd.hdiag(names=have)
        res["variant"], res["missing"] = sd.VARIANT, [n for n in names if n not in have]
        rows = [res]
    else:
        p = sd.reference()["p"]
        score = sd._score(task["score"])
        rows = []
        for rep in task["reps"]:
            e = four_well.ams(sd.MODEL, N_EVAL, score, sd._rng(KEY, task["score"], rep), kill=KILL_EVAL)
            rows.append({"score": task["score"], "rep": rep, "p": p, "variant": sd.VARIANT, "value": e.value,
                         "steps": e.steps, "seconds": e.seconds})
    _write(out_dir()/stage, index, rows)


def analyze(stage: str = "eval") -> dict:
    from .reweighting_ablation import _rows, _summ
    groups: dict = {}
    for r in _rows(out_dir()/stage):
        groups.setdefault(r["score"], []).append(r)
    res = {}
    for k, rs in sorted(groups.items()):
        rs = sorted(rs, key=lambda r: r["rep"])
        v = np.array([r["value"] for r in rs])/rs[0]["p"]
        res[k] = {**_summ(v), "values": v.tolist()}
    return res


def summary() -> dict:
    """Summary for this variant: per-model AMS table (degraded = sd of log estimate >= 2x the exact guide's, or
    within-2x lower by >= 0.15), degraded counts per arm, and how well overlap >= OVERLAP_THRESHOLD predicts
    degradation. Saved as results/gated_diffusion/label_free/ito_residual_<variant>.json."""
    from .reweighting_ablation import _summ
    sd = _sd()
    ev = analyze("eval")
    dpath = out_dir()/"diag"/"00000.jsonl"
    dg = json.loads(dpath.read_text().splitlines()[0])["models"] if dpath.exists() else {}
    o = ev.get("oracle")
    if o is None:
        return {"variant": sd.VARIANT, "note": "no oracle evaluation yet"}
    sd_o = sd._sd_log(o["values"])
    table, deg = {}, {}
    for a in ARMS:
        for s in SEEDS:
            k = f"{a}-{s}"
            if k not in ev:
                continue
            e, sdl = ev[k], sd._sd_log(ev[k]["values"])
            deg[k] = bool(sdl >= 2*sd_o or e["within_2x"] <= o["within_2x"] - 0.15)
            d = dg.get(k, {})
            table[k] = {**{kk: vv for kk, vv in e.items() if kk != "values"}, "sd_log": sdl,
                        "sd_ratio": sdl/sd_o if sd_o > 0 else None, "degraded": deg[k],
                        "overlap": d.get("overlap"), "Dpath": d.get("Dpath"),
                        "overlap_crossed": None if "overlap" not in d else bool(d["overlap"] >= sd.OVERLAP_THRESHOLD)}

    def count(a):
        ks = [f"{a}-{s}" for s in SEEDS]
        return None if any(k not in deg for k in ks) else int(sum(deg[k] for k in ks))

    n = {a: count(a) for a in ARMS}
    h2 = [(v["degraded"], v["overlap_crossed"]) for v in table.values() if v["overlap_crossed"] is not None]
    pooled = {a: (_summ(np.concatenate([ev[f"{a}-{s}"]["values"] for s in SEEDS]))
                  if all(f"{a}-{s}" in ev for s in SEEDS) else None) for a in ARMS}
    return {"variant": sd.VARIANT, "oracle": {**{k: v for k, v in o.items() if k != "values"}, "sd_log": sd_o},
            "degraded_count": n,
            "overlap_prediction": {"overlap_threshold": sd.OVERLAP_THRESHOLD, "models": len(h2),
                                   "agree": int(sum(d == c for d, c in h2)),
                                   "degraded": int(sum(d for d, _ in h2)), "crossed": int(sum(c for _, c in h2))},
            "pooled_by_arm": pooled, "table": table}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("tasks", "run", "analyze", "summary"))
    ap.add_argument("stage", nargs="?", default="eval", metavar="STEP")
    ap.add_argument("index", nargs="?", type=int)
    a = ap.parse_args(argv)
    if a.command == "tasks":
        print(len(tasks(a.stage)))
    elif a.command == "run":
        run(a.stage, a.index)
    elif a.command == "summary":
        print(json.dumps(summary(), indent=1))
    else:
        res = analyze(a.stage)
        print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "values"} for k, v in res.items()}, indent=1))


if __name__ == "__main__":
    # Run through the importable module so that pickled guides load from any entry point.
    from studies.rare_events.ito_residual import main as _main
    _main(sys.argv[1:])
