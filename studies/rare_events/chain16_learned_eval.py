"""16-site chain: AMS evaluation of the learned models and hand-built guide (report sections 4.5 and 4.6).

Two batches: seeds 0-2 (50 runs per guide) and seeds 10-15 (200 runs per guide), each with its own stream key,
n = 200 and 5% removed per step. Guides: ``lv2c-<seed>`` (control learning plus its time offset), ``polish-<seed>``
(polished), ``polishnoff-<seed>`` (polished, time offset removed) and the hand-built guide mean, gated, domain, posmass,
zdomain, msm. Within a batch all guides share one key, so comparisons are paired by run index. A guide counts as
accurate when within-2x >= 0.80, few runs return zero, the median p_hat/p lies in [0.67, 1.5] and training did not fail.

``python -m studies.rare_events.chain16_learned_eval {eval first|main <t>, report}``: each evaluation task runs
items[t::TASKS] (10-run blocks) on WORKERS processes. Rows: $RARE_EVENTS_OUT/chain16/learn/eval/<batch>/.
``report`` writes $RARE_EVENTS_OUT/chain16/learned.json. The saved copy used in the report is
results/chain_16site/learned.json.
"""
from __future__ import annotations

import json
import math
import os
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from . import chain16 as A
from . import chain16_eval as E
from . import chain16_hand_scores as H2
from . import chain16_control_learning as L
from studies.rare_events.common import SEED_KEYS

KEYS = {"first": SEED_KEYS["chain16_learned_first"], "main": SEED_KEYS["chain16_learned_main"]}
REPS = {"first": 50, "main": 200}
SEEDS = {"first": L.FIRST_SEEDS, "main": L.MAIN_SEEDS}
LEARNED = ("lv2c", "polish", "polishnoff")
BLOCK, TASKS, WORKERS = 10, 20, int(os.environ.get("CHAIN16_WORKERS", "4"))
ACC_W2 = 0.80
ZMAX = {"first": 1, "main": 4}              # zeros <= 1 of 50 / <= 4 of 200
MED_RANGE = (0.67, 1.5)                     # median p_hat/p in [0.67, 1.5]
HAND_ALL = tuple(A.HAND) + H2.NAMES
OUT = Path(os.environ.get("RARE_EVENTS_OUT", "output"))/"chain16"


def gdir(rnd: str) -> Path:
    return L.out_dir()/"eval"/rnd


def scores(rnd: str, learned: bool = True) -> list[str]:
    return ([f"{a}-{s}" for a in LEARNED for s in SEEDS[rnd]] if learned else []) + list(HAND_ALL)


def model_path(name: str) -> Path:
    arm, seed = name.split("-")
    return L.out_dir()/"models"/f"{'polish' if arm == 'polishnoff' else 'lv2' if arm == 'lv2c' else arm}-{seed}.pkl"


_H2: dict = {}


def hand2(env, name: str):
    """Build or load the cached extra hand-built guide. The cache is written atomically."""
    if name in _H2:
        return _H2[name]
    path = L.out_dir()/"eval"/f"hand2_{name}.pkl"
    if path.exists():
        with open(path, "rb") as f:
            _H2[name] = pickle.load(f)
    else:
        _H2[name] = H2.build(env, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".tmp{os.getpid()}")
        with open(tmp, "wb") as f:
            pickle.dump(_H2[name], f)
        tmp.rename(path)
    return _H2[name]


def load(env, name: str):
    if name in A.HAND:
        return A.hand_score(env, name)
    if name in H2.NAMES:
        return hand2(env, name)
    with open(model_path(name), "rb") as f:
        sc = pickle.load(f)
    if name.startswith("polishnoff"):
        sc.offset = None
    return sc


def items(rnd: str, learned: bool = True) -> list[dict]:
    return [{"round": rnd, "score": n, "lo": lo, "hi": lo + BLOCK}
            for n in scores(rnd, learned) for lo in range(0, REPS[rnd], BLOCK)]


def run_item(it: dict) -> str:
    name, rnd = it["score"], it["round"]
    folder = gdir(rnd)
    folder.mkdir(parents=True, exist_ok=True)
    if name not in HAND_ALL and not model_path(name).exists():
        E._append(folder/"missing.jsonl", {"score": name})
        return f"missing {name}"
    env = A.make_env()
    sp = A.spec()
    sc = load(env, name)
    path = folder/f"{name}.b{it['lo']:03d}.jsonl"
    done = {r["rep"] for r in E._rows(path)}
    for rep in range(it["lo"], it["hi"]):
        if rep in done:
            continue
        r = A.ams(env, 200, sc, A.rng(KEYS[rnd], rep), kill=0.05, keep_hits=True)
        routes = {}
        if len(r.hits):
            site, step = A.seed_of(A.last_nonpos_of(r.hits), r.hits[:, -1])
            routes = dict(Counter(A.route_label(sp, site, step).tolist()))
        E._append(path, {"score": name, "rep": rep, "value": r.value, "steps": r.steps, "seconds": r.seconds,
                         "iterations": r.iterations, "routes": routes})
    return f"done {name} {it['lo']}"


def round_rows(rnd: str, name: str) -> list[dict]:
    rows: dict = {}
    for f in sorted(gdir(rnd).glob(f"{name}.b*.jsonl")):
        for r in E._rows(f):
            rows.setdefault(r["rep"], r)
    return [rows[k] for k in sorted(rows)]


def train_info(name: str) -> dict:
    arm, seed = name.split("-")
    out = {}
    for which in ("lv2", "polish"):
        f = L.out_dir()/"train"/f"{which}-{seed}.jsonl"
        fin = [r for r in E._rows(f) if r.get("final")] if f.exists() else []
        out[which] = fin[0] if fin else None
    lv, po = out["lv2"], out["polish"]
    steps = (lv or {}).get("train_sim_steps") or 0
    if arm in ("polish", "polishnoff"):
        steps += (po or {}).get("total_steps") or 0
    failed = (lv is None or lv.get("stalled", True)) if arm == "lv2c" else (po is None or po.get("status") != "done")
    return {"train_steps": steps, "failed": bool(failed), "lv2_stalled": None if lv is None else lv.get("stalled"),
            "polish_status": None if po is None else po.get("status")}


def model_table(rnd: str, p: float) -> dict:
    out = {}
    for name in scores(rnd):
        rows = round_rows(rnd, name)
        if not rows:
            continue
        t = E.summarize(rows, p, A.spec().steps)
        vals = np.array([r["value"] for r in rows])/p
        t["n_zeros"] = int(np.sum(vals == 0))
        t["max_rel"] = float(vals.max())
        t["hill_alpha"] = hill(vals)
        t["accurate"] = bool(t["within_2x"] >= ACC_W2 and t["n_zeros"] <= ZMAX[rnd]
                             and MED_RANGE[0] <= t["median"] <= MED_RANGE[1])
        if name not in HAND_ALL:
            t.update(train_info(name))
            if t["failed"]:
                t["accurate"] = False
        t["_values"] = [r["value"] for r in rows]
        t["_steps"] = [r["steps"] for r in rows]
        out[name] = t
    return out


def hill(x: np.ndarray, frac: float = 0.15) -> float | None:
    """Hill tail index of the positive values of x from the top max(5, frac n) order statistics."""
    x = np.sort(np.asarray(x, float)[np.asarray(x) > 0])[::-1]
    k = max(5, int(round(frac*len(x))))
    if len(x) <= k:
        return None
    lg = np.log(x[:k]) - math.log(x[k])
    return float(1/lg.mean()) if lg.mean() > 0 else None


def accurate_seeds(tab: dict, rnd: str) -> dict:
    res = {}
    for a in LEARNED:
        names = [f"{a}-{s}" for s in SEEDS[rnd]]
        acc = [bool(tab.get(n, {}).get("accurate", False)) for n in names]   # a missing model is not accurate
        res[a] = {"accurate": dict(zip(names, acc)), "n_accurate": sum(acc)}
    return res


def paired_ratio(tab: dict, a: str, b: str, p: float, n_boot: int = 4000, mse: bool = False) -> dict | None:
    """WNRV (or WNMSE) ratio a / b, paired bootstrap over common run indices."""
    if a not in tab or b not in tab:
        return None
    va, vb = np.array(tab[a]["_values"]), np.array(tab[b]["_values"])
    sa, sb = np.array(tab[a]["_steps"], float), np.array(tab[b]["_steps"], float)
    n = min(len(va), len(vb))
    rng = np.random.default_rng(1)
    idx = rng.integers(n, size=(n_boot, n))

    def w(v, s, i):
        stat = ((v[i] - p)**2).mean(axis=-1) if mse else v[i].var(axis=-1, ddof=1)
        return s[i].mean(axis=-1)*stat
    r = w(va[:n], sa[:n], idx)/np.maximum(w(vb[:n], sb[:n], idx), 1e-300)
    point = w(va[:n], sa[:n], np.arange(n))/max(w(vb[:n], sb[:n], np.arange(n)), 1e-300)
    return {"ratio": float(point), "ci90": np.quantile(r, [0.05, 0.95]).tolist()}


def polish_minus_lv2c(tab: dict, rnd: str, n_boot: int = 4000, other: str = "lv2c") -> dict:
    """Pooled within-2x difference polish - other, paired by seed and run. Bootstrap over seeds, then runs."""
    seeds = [s for s in SEEDS[rnd] if f"polish-{s}" in tab and f"{other}-{s}" in tab]
    if not seeds:
        return {}
    pref = tab["_p"]
    D = []
    for s in seeds:
        a = np.array(tab[f"polish-{s}"]["_values"])/pref
        b = np.array(tab[f"{other}-{s}"]["_values"])/pref
        n = min(len(a), len(b))
        D.append(((a[:n] > 0.5) & (a[:n] < 2)).astype(float) - ((b[:n] > 0.5) & (b[:n] < 2)).astype(float))
    rng = np.random.default_rng(2)
    boots = []
    for _ in range(n_boot):
        ss = rng.integers(len(D), size=len(D))
        boots.append(np.mean(np.concatenate([D[i][rng.integers(len(D[i]), size=len(D[i]))] for i in ss])))
    per_seed = [float(d.mean()) for d in D]
    return {"diff": float(np.mean(np.concatenate(D))), "ci95": np.quantile(boots, [0.025, 0.975]).tolist(),
            "per_seed": dict(zip(map(str, seeds), per_seed)), "n_positive_seeds": int(sum(x > 0 for x in per_seed))}


def evaluate(rnd: str, task: int) -> None:
    todo = items(rnd)[task::TASKS]
    if WORKERS <= 1:
        for it in todo:
            print(run_item(it), flush=True)
    else:
        from multiprocessing import Pool
        with Pool(WORKERS) as pool:
            for msg in pool.imap_unordered(run_item, todo):
                print(msg, flush=True)


def report(write: bool = True) -> dict:
    R = E.refsum()
    p = R["pooled"]["p"]
    steps = A.spec().steps
    out = {"p_ref": p, "mc_wnrv": steps*(1 - p)/p, "mc_steps_10pct": steps*(1 - p)/(p*0.01)}
    for rnd in ("first", "main"):
        tab = model_table(rnd, p)
        if not tab:
            continue
        tab["_p"] = p
        st = {"polish_minus_lv2c": polish_minus_lv2c(tab, rnd),
              "polish_minus_polishnoff": polish_minus_lv2c(tab, rnd, other="polishnoff")}
        hands = [h for h in HAND_ALL if h in tab]
        ok = [h for h in hands if tab[h]["accurate"]]
        best = min(ok or hands, key=lambda h: tab[h]["wnrv"]) if hands else None
        best_m = min(ok or hands, key=lambda h: tab[h]["wnmse"]) if hands else None
        # best accurate hand-built guide (if none is accurate, best over all hand-built guide and a flag)
        st["best_hand"] = {"by_wnrv_descriptive": best, "by_wnmse": best_m, "flag": not ok}
        st["vs_best_hand"] = {n: {"wnmse": paired_ratio(tab, n, best_m, p, mse=True),
                                  "wnrv_descriptive": paired_ratio(tab, n, best, p)}
                              for n in tab if n not in HAND_ALL and not n.startswith("_") and best}
        st["cost"] = {n: {"train_steps": t["train_steps"], "total_with_50_queries": t["train_steps"] + 50*t["mean_steps"],
                          "steps_for_10pct": t["wnrv"]/0.01, "steps_for_10pct_incl_training":
                              t["train_steps"] + t["wnrv"]/0.01}
                      for n, t in tab.items() if not n.startswith("_") and n not in HAND_ALL}
        st["models"] = {n: {k: v for k, v in t.items() if not k.startswith("_")} for n, t in tab.items()
                        if not n.startswith("_")}
        out[rnd] = st
    out["mc_routes"] = R.get("routes")
    if write:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT/"learned.json").write_text(json.dumps(out, indent=1, default=float))
    return out


def _print(out: dict) -> None:
    print(f"p_ref {out['p_ref']:.4e}; plain MC WNRV {out['mc_wnrv']:.3g}; MC steps for 10% {out['mc_steps_10pct']:.3g}")
    for rnd in ("first", "main"):
        if rnd not in out:
            continue
        st = out[rnd]
        print(f"\n## {rnd}")
        print("| model | runs | within 2x | zeros | median/p | mean/p | max/p | Hill a | accurate | sd log | WNMSE | WNRV (descr.) | mean steps | train steps |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for n, t in st["models"].items():
            ha = "-" if t["hill_alpha"] is None else f"{t['hill_alpha']:.2f}"
            print(f"| {n} | {t['reps']} | {t['within_2x']:.2f} | {t['n_zeros']} | {t['median']:.3g} | {t['mean']:.3g} | "
                  f"{t['max_rel']:.3g} | {ha} | {t['accurate']} | {t['sd_log']:.3f} | {t['wnmse']:.3g} | "
                  f"{t['wnrv']:.3g} | {t['mean_steps']:.3g} | {t.get('train_steps', 0):.3g} |")
        for a, v in accurate_seeds(st["models"], rnd).items():
            print(f"{a}: {v['n_accurate']}/{len(v['accurate'])} accurate")
        print("best hand:", json.dumps(st["best_hand"]))
        print("polish - lv2c within 2x:", json.dumps(st["polish_minus_lv2c"]))
        print("polish - polishnoff within 2x:", json.dumps(st["polish_minus_polishnoff"]))
        for n, v in st["vs_best_hand"].items():
            print(f"{n} vs best hand: {json.dumps(v)}")
        for n, v in st["models"].items():
            print(f"routes {n}: {json.dumps({k: round(x, 3) for k, x in v['routes'].items()})}")
    print("MC routes:", json.dumps({k: round(x, 3) for k, x in (out.get("mc_routes") or {}).items()}))


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv[0] == "eval":
        evaluate(argv[1], int(argv[2]))
    elif argv[0] == "report":
        _print(report())
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
