"""Control-learning models plus a per-step time offset on the gated diffusion, evaluated at the main scale.

The six trained control-learning models (seeds 0-5) get a per-step offset (``time_offset.offsets``) fitted on 2,048
fresh controlled paths. Each is evaluated with 200 AMS runs against the exact guide. These models are the starting
points of polishing (``polishing``) and the comparison without polishing in Section 4.5 and Appendix A of the report.

Models: $RARE_EVENTS_OUT/time_offset/lv2c/src/<variant>/lv2-<s>.pkl (copies of the models of the main ``control_learning``
evaluation). Outputs: $RARE_EVENTS_OUT/time_offset/lv2c/<variant>/{scores,calib,ams}.
Usage: ``python -m studies.rare_events.control_learning_offset {slice,summary,tasks} [index] [--workers W]``.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

from . import control_learning as L
from . import time_offset as T
from stochsim.streams import derive_seed
from studies.rare_events.common import SEED_KEYS

KEY = SEED_KEYS["control_learning_offset"]
SEEDS = (0, 1, 2, 3, 4, 5)
FRESH = (3, 4, 5)
REPS, BLOCK, N_SLICES = 200, 10, 20
CALIB_PATHS = 2048


def root() -> Path:
    return Path(os.environ.get("RARE_EVENTS_OUT", "output"))/os.environ.get("TIME_OFFSET_DIR", "time_offset")/"lv2c"


def vdir(v: str) -> Path:
    return root()/v


def _rng(v: str, *parts) -> np.random.Generator:
    return np.random.default_rng(derive_seed(T.ROOT, KEY, v, *parts))


def calib(v: str, s: int, n: int = CALIB_PATHS) -> dict:
    os.environ["GATED_VARIANT"] = v
    out = vdir(v)/"calib"/f"lv2-{s}.json"
    if out.exists():
        return json.loads(out.read_text())
    clock = time.perf_counter()
    with open(root()/"src"/v/f"lv2-{s}.pkl", "rb") as fh:
        sc = pickle.load(fh)
    m = L.base_model()
    raw = T.with_offset(sc, None)
    r = L.simulate(m, n, _rng(v, "calib", s), L.learned_control(raw, m.eps), keep=True)
    V, S = T.path_terms(raw, r["X"], r["xiP"], m.eps, m.dt)
    c = T.offsets(V, S, r["hit"], r["log_w"])["ceoff"]
    h = n//2
    A = T.offsets(V[:h], S[:h], r["hit"][:h], r["log_w"][:h])["ceoff"]
    B = T.offsets(V[h:], S[h:], r["hit"][h:], r["log_w"][h:])["ceoff"]
    (vdir(v)/"scores").mkdir(parents=True, exist_ok=True)
    tmp = vdir(v)/"scores"/f".lv2-{s}.{os.getpid()}.tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(T.with_offset(sc, c), fh)
    tmp.replace(vdir(v)/"scores"/f"lv2-{s}__ceoff.pkl")
    st = L.is_stats(r["log_w"], r["hit"])
    res = {"variant": v, "seed": s, "paths": n, "hits": int(r["hit"].sum()), "ess_frac": st["ess_frac"],
           "split_rms": float(np.sqrt(np.mean((A - B)**2))), "steps": int(r["steps"]),
           "seconds": time.perf_counter() - clock}
    T._write_json(out, res)
    return res


def blocks() -> list[dict]:
    out = []
    for v in ("base", "preload"):
        for name in ["oracle", *[f"lv2-{s}__ceoff" for s in SEEDS]]:
            for b in range(0, REPS, BLOCK):
                out.append({"variant": v, "score": name, "reps": list(range(b, b + BLOCK))})
    return out


def ams_block(t: dict) -> str:
    from . import four_well
    v = t["variant"]
    os.environ["GATED_VARIANT"] = v
    path = vdir(v)/"ams"/f"{t['score']}-{t['reps'][0]:03d}.jsonl"
    if path.exists():
        return "skip"
    model, ref = L.base_model(), L.reference()
    if t["score"] == "oracle":
        score = ref["committor"]
    else:
        sp = vdir(v)/"scores"/f"{t['score']}.pkl"
        for _ in range(240):                     # wait (up to 2 h) for the calibrating task
            if sp.exists():
                break
            time.sleep(30)
        with open(sp, "rb") as fh:
            score = pickle.load(fh)
    rows = []
    for rep in t["reps"]:
        e = four_well.ams(model, L.N_EVAL, score, _rng(v, "ams", t["score"], rep), kill=L.KILL_EVAL)
        rows.append({"score": t["score"], "rep": rep, "p": ref["p"], "value": e.value, "steps": e.steps,
                     "seconds": e.seconds})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tmp.replace(path)
    return "ok"


def _worker(t):
    clock = time.perf_counter()
    try:
        st = ams_block(t)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        st = f"error: {exc!r}"
    return t["variant"], t["score"], t["reps"][0], st, round(time.perf_counter() - clock, 1)


def slice_run(i: int, workers: int = 1, k: int = N_SLICES) -> None:
    import multiprocessing as mp
    pairs = [(v, s) for v in ("base", "preload") for s in SEEDS]
    if i < len(pairs):
        print(json.dumps(calib(*pairs[i]), default=float), flush=True)
    ts = blocks()[i::k]
    ts.sort(key=lambda t: t["score"] != "oracle")          # exact-guide blocks first (no calibration needed)
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(_worker, ts):
            print(json.dumps(r), flush=True)


def summary(control_learning_rows: str | None = None) -> dict:
    """Per variant: AMS accuracy per seed and whether it is degraded relative to the exact guide, the degraded count
        over all six seeds and over seeds 3-5, and the pooled within-2x fraction with cluster-bootstrap CIs.
        ``control_learning_rows``: optional folder with the AMS rows of the main ``control_learning`` evaluation.
    """
    out = {"key": KEY, "variants": {}}
    for v in ("base", "preload"):
        os.environ["GATED_VARIANT"] = v
        g: dict = {}
        for f in sorted((vdir(v)/"ams").glob("*.jsonl")):
            for line in f.read_text().splitlines():
                r = json.loads(line)
                g.setdefault(r["score"], {})[r["rep"]] = r
        vals = {k: np.array([d[r]["value"]/d[r]["p"] for r in sorted(d)]) for k, d in g.items()}
        o = L._summ(vals["oracle"]) if "oracle" in vals else None
        doob = {}
        if control_learning_rows:
            p = Path(control_learning_rows)/f"ams_{v}.jsonl"
            if p.exists():
                dd: dict = {}
                for line in p.read_text().splitlines():
                    r = json.loads(line)
                    dd.setdefault(r["score"], []).append(r["value"]/r["p"])
                doob = {k: L._summ(x)["within_2x"] for k, x in dd.items()}
        per, complete = {}, o is not None and o["reps"] == REPS
        for s in SEEDS:
            k = f"lv2-{s}__ceoff"
            cal = vdir(v)/"calib"/f"lv2-{s}.json"
            row = {"calib": json.loads(cal.read_text()) if cal.exists() else None}
            if k in vals and o is not None:
                a = L._summ(vals[k])
                row.update(reps=a["reps"], within_2x=a["within_2x"], sd_ratio=a["sd_log"]/o["sd_log"], zeros=a["zeros"],
                           mean_over_p=a["mean"], degraded=L._degraded(a, o),
                           control_learning_within_2x=doob.get(f"lv2-{s}"))
                if row["control_learning_within_2x"] is not None:
                    row["diff_vs_control_learning"] = a["within_2x"] - row["control_learning_within_2x"]
                complete = complete and a["reps"] == REPS
            else:
                complete = False
            per[f"lv2-{s}"] = row
        res = {"oracle": o, "per_seed": per, "complete": complete}
        if complete:
            nd = sum(per[f"lv2-{s}"]["degraded"] for s in SEEDS)
            nf = sum(per[f"lv2-{s}"]["degraded"] for s in FRESH)
            pm = [vals[f"lv2-{s}__ceoff"] for s in SEEDS]
            pf = [vals[f"lv2-{s}__ceoff"] for s in FRESH]
            w = lambda xs: float(np.mean(np.concatenate([(x > .5) & (x < 2) for x in xs])))
            res.update(n_degraded=int(nd), fresh_n_degraded=int(nf),
                       pooled_within_2x=w(pm), pooled_ci95=L._cluster_ci(pm, np.random.default_rng(20261206)),
                       fresh_pooled_within_2x=w(pf), fresh_pooled_ci95=L._cluster_ci(pf, np.random.default_rng(20261207)),
                       oracle_minus_0_15=o["within_2x"] - 0.15)
        out["variants"][v] = res
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("slice", "summary", "tasks"))
    ap.add_argument("index", nargs="?", type=int)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--control-learning-rows", default=None)
    a = ap.parse_args(argv)
    if a.command == "slice":
        slice_run(a.index, a.workers)
    elif a.command == "summary":
        print(json.dumps(summary(a.control_learning_rows), indent=1, default=float))
    else:
        print(len(blocks()))


if __name__ == "__main__":
    from studies.rare_events.control_learning_offset import main as _main
    _main(sys.argv[1:])
