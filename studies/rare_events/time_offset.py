"""Time offsets for control-learning models on the gated diffusion, and code shared by the polishing modules.

A control-learning model v gives the right control (its gradient) but, used as an AMS guide, can be off by a
time-dependent constant. This module computes per-step offsets c_n from controlled paths: ``ceoff`` (the offset of the
cross-entropy arm, ``control_learning.ce_offset``) and ``suffix`` (a discrete suffix calibration,
log sum_hits exp(-S_n) - log sum exp(v_n)). ``path_terms``, ``offsets`` and ``with_offset`` are used by
``trust_region_ce``, ``polishing``, ``control_learning_offset`` and ``importance_sampling``. The calibration study runs
AMS with each model three ways (unchanged, + ceoff, + suffix) against the exact guide (Appendix A of the report).

Usage: ``python -m studies.rare_events.time_offset {copy-models,calib,slice,summary,tasks} [index]``. The variant comes
from GATED_VARIANT. Outputs go to $RARE_EVENTS_OUT/time_offset/<variant>/.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import pickle
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from . import control_learning as L
from stochsim.streams import derive_seed
from studies.rare_events.common import SEED_KEYS

ROOT = 20261206
KEY_CALIB = SEED_KEYS["time_offset"]

EB_MODELS = {"base": ["lv2-0", "lv2-1", "lv2-2", "ce-0", "ce-1"],
             "preload": ["lv2-0", "lv2-1", "lv2-2", "ce-0", "ce-2"]}
EB_ARMS = ("graded", "ceoff", "suffix")
CALIB_PATHS = 2048
SPLIT_RMS = 0.5
ORACLE_LEVEL_SD = 1.3
EB_REPS, EB_BLOCK, N_SLICES = 50, 10, 20
DIAG_PATHS, DIAG_WIN = 512, (950, 1060)


def variant() -> str:
    return L.variant()


def out_root() -> Path:
    return Path(os.environ.get("RARE_EVENTS_OUT", "output"))


def out_dir() -> Path:
    return out_root()/os.environ.get("TIME_OFFSET_DIR", "time_offset")/variant()


def src_dir() -> Path:
    return out_dir().parent/"src_models"/variant()


def _rng(key: str, *parts) -> np.random.Generator:
    return np.random.default_rng(derive_seed(ROOT, key, variant(), *parts))


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float))
    tmp.replace(path)


# --------------------------------------------------------------------------- inputs (copied, read-only)

def src_files(v: str) -> list[tuple[str, str]]:
    """(source folder name, file) of every ``control_learning`` model the calibration study reads."""
    return [("control_learning", f"{n}.pkl") for n in EB_MODELS[v]]


def copy_models() -> list:
    """Copy the ``control_learning`` models the calibration study needs into src_models/<variant>/ (sources untouched)."""
    copied = []
    for v in ("base", "preload"):
        os.environ["GATED_VARIANT"] = v
        dst = src_dir()
        dst.mkdir(parents=True, exist_ok=True)
        for folder, f in src_files(v):
            shutil.copy2(out_root()/folder/v/"models"/f, dst/f)
            copied.append(f"{v}/{f}")
    return copied


def load_src(f: str) -> L.DoobScore:
    with open(src_dir()/f, "rb") as fh:
        return pickle.load(fh)


def rescaled(score: L.DoobScore, factor: float) -> L.DoobScore:
    """Copy with the network output (last layer) multiplied by ``factor``, as in the eps rescaling of
    ``control_learning``. The offset is dropped."""
    s = copy.deepcopy(score)
    w, b = s.weights[-1]
    s.weights[-1] = (w*factor, b*factor)
    s.offset = None
    return s


# --------------------------------------------------------------------------- torch copy of a model

def _torch_net(score: L.DoobScore, seed: int):
    import torch
    net = L._net(len(score.mean), seed)
    lin = [m for m in net if isinstance(m, torch.nn.Linear)]
    with torch.no_grad():
        for m, (w, b) in zip(lin, score.weights):
            m.weight.copy_(torch.tensor(w))
            m.bias.copy_(torch.tensor(b))
    return net


# --------------------------------------------------------------------------- offsets and calibration

def path_terms(score: L.DoobScore, X: np.ndarray, xiP: np.ndarray, eps: float, dt: float, chunk: int = 16):
    """Per-step value v(t_n, X_n) without any offset and suffix sums S_n = sum_{m>=n}[a.xiP sqrt(dt) - |a|^2 dt/2]
    (a = clipped 2 eps grad v / sigma), both (B, N)."""
    raw = copy.copy(score)
    raw.offset = None
    B, N = X.shape[0], X.shape[1] - 1
    V, S = np.empty((B, N)), np.empty((B, N))
    tt = np.arange(N)*dt
    hit_dummy = np.ones(min(chunk, B), bool)
    for a in range(0, B, chunk):
        Xa = X[a:a + chunk, :-1]
        shp = Xa[..., 0].shape
        v, gx, gy = raw.value_grad(Xa[..., 0].ravel(), Xa[..., 1].ravel(), np.broadcast_to(tt, shp).ravel())
        v = v.reshape(shp)
        rho = L.residuals(v, gx.reshape(shp), gy.reshape(shp), xiP[a:a + chunk], hit_dummy[:shp[0]], eps, dt)
        V[a:a + chunk], S[a:a + chunk] = v, rho - v       # G = 0 on "hit" rows, so rho - v = S
    return V, S


def offsets(V: np.ndarray, S: np.ndarray, hit: np.ndarray, log_w: np.ndarray) -> dict:
    """Cross-entropy offset (formula of ``control_learning.ce_offset``) and the discrete suffix calibration, per step
    (length N)."""
    from scipy.special import logsumexp
    N = V.shape[1]
    out = {}
    if hit.any():
        w = np.exp(log_w[hit] - log_w[hit].max())
        w /= w.sum()
        out["ceoff"] = -(w[:, None]*(V[hit] + S[hit])).sum(0)
        out["suffix"] = logsumexp(-S[hit], axis=0) - logsumexp(V, axis=0)
    else:
        out["ceoff"] = out["suffix"] = np.full(N, np.nan)
    return out


def with_offset(score: L.DoobScore, c: np.ndarray | None) -> L.DoobScore:
    s = copy.copy(score)
    s.offset = None if c is None else np.append(c, c[-1])
    return s


def calib(name: str, n: int = CALIB_PATHS) -> dict:
    """Calibration of one trained model: writes scores/<name>__<arm>.pkl and calib/<name>.json."""
    path = out_dir()/"calib"/f"{name}.json"
    if path.exists():
        print(f"skip: {path}")
        return json.loads(path.read_text())
    clock = time.perf_counter()
    sc = load_src(f"{name}.pkl")
    m = L.base_model()
    raw = with_offset(sc, None)
    r = L.simulate(m, n, _rng(KEY_CALIB, "calib", name), L.learned_control(raw, m.eps), keep=True)
    V, S = path_terms(raw, r["X"], r["xiP"], m.eps, m.dt)
    hit, lw = r["hit"], r["log_w"]
    full = offsets(V, S, hit, lw)
    h = n//2
    A, B = offsets(V[:h], S[:h], hit[:h], lw[:h]), offsets(V[h:], S[h:], hit[h:], lw[h:])
    win = slice(*DIAG_WIN)
    split = {}
    for k in ("ceoff", "suffix"):
        d = A[k] - B[k]
        rms = float(np.sqrt(np.mean(d**2)))
        split[k] = {"rms": rms, "max_abs_gate": float(np.max(np.abs(d[win]))), "within_tol": bool(rms <= SPLIT_RMS)}
    st = L.is_stats(lw, hit)
    folder = out_dir()/"scores"
    folder.mkdir(parents=True, exist_ok=True)
    arms = {"graded": sc, "ceoff": with_offset(sc, full["ceoff"]), "suffix": with_offset(sc, full["suffix"])}
    for a, s in arms.items():
        with open(folder/f"{name}__{a}.pkl", "wb") as fh:
            pickle.dump(s, fh)
    stored = getattr(sc, "offset", None)
    res = {"name": name, "variant": variant(), "paths": n, "hits": int(hit.sum()), "ess_frac": st["ess_frac"],
           "is_log_p_hat": st.get("log_p_hat"), "split_half": split, "steps": int(n*m.steps),
           "offset_profile_every10": {k: [float(x) for x in full[k][::10]] for k in full},
           "graded_offset_every10": None if stored is None else [float(x) for x in stored[:-1][::10]],
           "seconds": time.perf_counter() - clock}
    _write_json(path, res)
    return res


def eb_score_names(v: str) -> list[str]:
    return [f"{n}__{a}" for n in EB_MODELS[v] for a in EB_ARMS]


def slice_tasks() -> list[dict]:
    """AMS blocks (exact guide and every calibrated guide, both variants), then the 2 diagnostic tasks."""
    out = []
    for v in ("base", "preload"):
        for s in ["oracle", *eb_score_names(v)]:
            for b in range(0, EB_REPS, EB_BLOCK):
                out.append({"variant": v, "kind": "ams", "score": s, "reps": list(range(b, b + EB_BLOCK))})
    out += [{"variant": v, "kind": "diag"} for v in ("base", "preload")]
    return out


def _load_eb(name: str):
    if name == "oracle":
        return L.reference()["committor"]
    with open(out_dir()/"scores"/f"{name}.pkl", "rb") as fh:
        return pickle.load(fh)


def ams_block(score_name: str, reps: list) -> None:
    from . import four_well
    path = out_dir()/"ams"/f"{score_name}-{reps[0]:03d}.jsonl"
    if path.exists():
        print(f"skip: {path}")
        return
    model = L.base_model()
    p = L.reference()["p"]
    score = _load_eb(score_name)
    rows = []
    for rep in reps:
        e = four_well.ams(model, L.N_EVAL, score, _rng(KEY_CALIB, "ams", score_name, rep), kill=L.KILL_EVAL)
        rows.append({"score": score_name, "rep": rep, "p": p, "value": e.value, "steps": e.steps, "seconds": e.seconds})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tmp.replace(path)


def diag(paths: int = DIAG_PATHS) -> dict:
    """Evaluation only (uses the exact log q): error profile of each calibrated guide on the failing paths at the gate."""
    path = out_dir()/"diag_reporting_only.json"
    if path.exists():
        return json.loads(path.read_text())
    m = L.base_model()
    q = L.reference()["committor"]
    r = L.simulate(m, paths, _rng(KEY_CALIB, "diag"), L.exact_control(q, m.eps), keep=True)
    X = r["X"][r["hit"]]
    steps = np.arange(DIAG_WIN[0], DIAG_WIN[1] + 1)
    xs, ys = X[:, steps, 0], X[:, steps, 1]
    ts = np.broadcast_to(steps*m.dt, xs.shape)
    lq = np.asarray(q.log(xs, ys, ts), float)
    out = {"note": "reporting only: exact log q", "variant": variant(), "tube_paths": int(len(X)),
           "t": [float(t) for t in steps*m.dt][::5], "scores": {}}
    for name in eb_score_names(variant()):
        s = _load_eb(name)
        v, gx, gy = s.value_grad(xs.ravel(), ys.ravel(), ts.ravel())
        err = v.reshape(xs.shape) - lq
        med = np.median(err, axis=0)
        out["scores"][name] = {"median_err_profile": [float(x) for x in med[::5]],
                               "swing": float(med.max() - med.min()), "rms": float(np.sqrt(np.mean(err**2))),
                               "median_abs_dvdy": float(np.median(np.abs(gy)))}
    _write_json(path, out)
    return out


def slice_run(i: int, k: int = N_SLICES) -> None:
    for t in slice_tasks()[i::k]:
        os.environ["GATED_VARIANT"] = t["variant"]
        clock = time.perf_counter()
        if t["kind"] == "ams":
            ams_block(t["score"], t["reps"])
        else:
            diag()
        print(json.dumps({"done": t, "seconds": round(time.perf_counter() - clock, 1)}), flush=True)


def summary() -> dict:
    out = {"variants": {}}
    pooled = {a: [] for a in EB_ARMS}
    sdr = {a: [] for a in EB_ARMS}
    lv2_level = {a: 0 for a in EB_ARMS}
    lv2_pool = {a: [] for a in EB_ARMS}
    ce_pool = {a: [] for a in EB_ARMS}
    ce_sd = {a: {} for a in EB_ARMS}
    complete = True
    for v in ("base", "preload"):
        os.environ["GATED_VARIANT"] = v
        g: dict = {}
        for f in sorted((out_dir()/"ams").glob("*.jsonl")):
            for line in f.read_text().splitlines():
                r = json.loads(line)
                g.setdefault(r["score"], []).append(r)
        summ = {k: {**L._summ([r["value"]/r["p"] for r in sorted(rs, key=lambda r: r["rep"])]),
                    "mean_steps": float(np.mean([r["steps"] for r in rs]))} for k, rs in g.items()}
        o = summ.get("oracle")
        tab = {}
        for name in EB_MODELS[v]:
            for a in EB_ARMS:
                k = f"{name}__{a}"
                if k not in summ or o is None or summ[k]["reps"] < EB_REPS or o["reps"] < EB_REPS:
                    complete = False
                    continue
                e = summ[k]
                row = {"within_2x": e["within_2x"], "sd_log": e["sd_log"], "sd_ratio": e["sd_log"]/o["sd_log"],
                       "zeros": e["zeros"], "mean_over_p": e["mean"], "cost_vs_oracle": e["mean_steps"]/o["mean_steps"],
                       "degraded": L._degraded(e, o)}
                row["oracle_level"] = bool(not row["degraded"] and row["sd_ratio"] <= ORACLE_LEVEL_SD)
                tab[k] = row
                vals = [r["value"]/r["p"] for r in g[k]]
                w2 = [float(.5 < x < 2) for x in vals]
                pooled[a] += w2
                sdr[a].append(row["sd_ratio"])
                if name.startswith("lv2"):
                    lv2_level[a] += row["oracle_level"]
                    lv2_pool[a] += w2
                else:
                    ce_pool[a] += w2
                    ce_sd[a][f"{v}/{name}"] = row["sd_ratio"]
        cal = {}
        for name in EB_MODELS[v]:
            p = out_dir()/"calib"/f"{name}.json"
            if p.exists():
                c = json.loads(p.read_text())
                cal[name] = {k: c[k] for k in ("hits", "ess_frac", "is_log_p_hat", "split_half")}
        dg = out_dir()/"diag_reporting_only.json"
        out["variants"][v] = {"oracle": o, "table": tab, "calib": cal,
                              "diag_reporting_only": ({k: {kk: vv for kk, vv in d.items() if kk != "median_err_profile"}
                                                       for k, d in json.loads(dg.read_text())["scores"].items()}
                                                      if dg.exists() else None)}
    out["complete"] = complete
    if not complete:
        return out
    mean = lambda x: float(np.mean(x))
    out["lv2_oracle_level_counts"] = lv2_level
    out["lv2_pooled_within_2x"] = {a: mean(lv2_pool[a]) for a in EB_ARMS}
    out["ce_pooled_within_2x"] = {a: mean(ce_pool[a]) for a in EB_ARMS}
    out["all_pooled_within_2x"] = {a: mean(pooled[a]) for a in EB_ARMS}
    out["mean_sd_ratio"] = {a: mean(sdr[a]) for a in EB_ARMS}
    best = max(("ceoff", "suffix"), key=lambda a: (lv2_level[a], out["lv2_pooled_within_2x"][a]))
    out["lv2_best_offset_arm"] = best
    d = out["ce_pooled_within_2x"]["suffix"] - out["ce_pooled_within_2x"]["ceoff"]
    sfx_lower = sum(ce_sd["suffix"][k] < ce_sd["ceoff"][k] for k in ce_sd["suffix"])
    out["ce_offset_comparison"] = {"suffix_minus_ceoff_pooled": d, "suffix_lower_sd_models": int(sfx_lower)}
    # the better offset over all models: pooled within-2x (by at least 0.02), else the lower mean sd ratio
    w = out["all_pooled_within_2x"]
    if abs(w["suffix"] - w["ceoff"]) >= 0.02:
        win = "suffix" if w["suffix"] > w["ceoff"] else "ceoff"
    elif out["mean_sd_ratio"]["suffix"] < out["mean_sd_ratio"]["ceoff"]:
        win = "suffix"
    else:
        win = "ceoff"
    out["better_offset"] = win
    return out


# --------------------------------------------------------------------------- CLI

def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("copy-models", "calib", "slice", "summary", "tasks"))
    ap.add_argument("index", nargs="?", type=int)
    ap.add_argument("--paths", type=int, default=CALIB_PATHS)
    a = ap.parse_args(argv)
    if a.command == "copy-models":
        print(json.dumps(copy_models(), indent=1))
    elif a.command == "calib":     # index over (variant, model) pairs
        pairs = [(v, n) for v in ("base", "preload") for n in EB_MODELS[v]]
        v, n = pairs[a.index]
        os.environ["GATED_VARIANT"] = v
        print(json.dumps(calib(n, a.paths), default=float)[:2000])
    elif a.command == "slice":
        slice_run(a.index)
    elif a.command == "summary":
        print(json.dumps(summary(), indent=1, default=float))
    else:
        print(len(slice_tasks()))


if __name__ == "__main__":
    from studies.rare_events.time_offset import main as _main
    _main(sys.argv[1:])
