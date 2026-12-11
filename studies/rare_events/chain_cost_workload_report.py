"""Evaluation of the multi-query workload on the 16-site chain (Section 4.6 of the report).

Compares the rows of ``chain_cost_workload`` with the references of ``chain_cost_references``.

  python -m studies.rare_events.chain_cost_workload_report report [calib.json]
      -> $RARE_EVENTS_OUT/chain_cost_workload_report/workload_report.json (+ printed tables)

For each query, arm and model seed: relMSE = mean (p_hat/p - 1)^2 over 50 runs, and the cost to reach 10% relative
RMSE is C = (mean steps per run) * max(1, relMSE/0.01). Plain Monte Carlo costs (steps per path) (1 - p)/(0.01 p).
Importance sampling and plain Monte Carlo answer all thresholds of family T from one bank, so they pay only the
largest cost so far. AMS pays for each threshold. Training (5.9328e7 steps) is charged once to every arm that uses
the model. Wall time = steps x calibrated seconds per step, plus the measured training time.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np

from . import chain_cost_workload as Q
from . import chain_cost_references as R

N_BOOT = 2000
BOOT_SEED = 20261209
ACC_W2, ACC_Z, MED = 0.80, 1, (0.67, 1.5)
FLOOR = 1e-3
TRAIN_LV2 = 42_752_000
TRAIN_STEPS = TRAIN_LV2 + 16_576_000
TRAIN_WALL = {10: 10311, 11: 10118, 12: 10092, 13: 10131, 14: 10032, 15: 8503}   # measured training wall, s/seed
RULE = {"hits_min": 20, "ess_min": 0.05, "maxw_max": 0.25}                      # weight-diagnostic fallback rule
RULE_EXTENDED = {"hill_min": 1.5, "rc_max": 0.4}                               # extra conditions of the extended rule
T_QUERIES = [f"T{int(round(a*100)):03d}" for a in Q.THRESHOLDS]
T_ORDER = ["T050", "T040", "T060", "T025", "T070", "T010", "T080", "T085"]   # fixed accrual order


def a_of(q: str) -> float:
    return int(q[1:])/100


# Loading.

def arm_rows(q: str, arm: str, seed: int) -> list[dict]:
    folder = Q.out_root()/"arms"/(Q.setting_of(q) if arm != "ams" else q)
    rows = {}
    for f in sorted(folder.glob(f"{arm}-{seed}.b*.jsonl")):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            rows.setdefault(r["rep"], r)
    return [rows[k] for k in sorted(rows)]


def raw_paths(q: str, arm: str, seed: int) -> dict:
    """{rep: dict of arrays} from the importance-sampling npz files (paths above the lowest threshold)."""
    folder = Q.out_root()/"arms"/Q.setting_of(q)
    out = {}
    for f in sorted(folder.glob(f"{arm}-{seed}.b*.npz")):
        z = np.load(f)
        lo = 0
        for rep, ln in zip(z["reps"], z["lens"]):
            out[int(rep)] = {k: z[k][lo:lo + ln] for k in ("log_w", "mean", "comp", "seed_site", "seed_step")}
            lo += ln
    return out


def units(q: str, arm: str, seed: int) -> dict | None:
    rows = arm_rows(q, arm, seed)
    if not rows:
        return None
    if arm == "ams":
        return {"v": np.array([r["value"] for r in rows]), "c": np.array([r["steps"] for r in rows], float),
                "sec": np.array([r["seconds"] for r in rows]), "n": len(rows)}
    key = f"{a_of(q):g}" if q.startswith("T") else f"{Q.query_spec(q).threshold:g}"
    b = [r["by_threshold"][key] for r in rows]
    return {"v": np.array([x["value"] for x in b]), "c": np.array([r["steps"] for r in rows], float),
            "se": np.array([x["se"] for x in b]), "hits": np.array([x["hits"] for x in b]),
            "ess": np.array([x["ess_frac"] for x in b]), "maxw": np.array([x["max_w_share"] for x in b]),
            "hill": np.array([np.nan if x["hill_q"] is None else x["hill_q"] for x in b]),
            "sec": np.array([r["seconds"] for r in rows]), "n": len(rows), "reps": [r["rep"] for r in rows]}


# Statistics per (query, arm, seed).

def cell_stats(u: dict, p: float, arm: str, ref_hw90: float = 0.0) -> dict:
    """Accuracy, cost and coverage of one (query, arm, seed).

    ref_hw90 is the reference's relative 90% half-width. The widened coverage adds it in quadrature to the
    interval's half-width."""
    v = u["v"]/p
    out = {"n": int(u["n"]), "within_2x": float(np.mean((v > 0.5) & (v < 2))), "zeros": int(np.sum(v == 0)),
           "median": float(np.median(v)), "mean": float(np.mean(v)),
           "sd_log": float(np.std(np.log(np.maximum(v, FLOOR)), ddof=1)) if len(v) > 1 else None,
           "rel_mse": float(np.mean((v - 1)**2)), "unit_steps": float(u["c"].mean()),
           "unit_sec_raw": float(u["sec"].mean())}
    out["accurate"] = bool(out["n"] >= Q.REPS and out["within_2x"] >= ACC_W2 and out["zeros"] <= ACC_Z
                           and MED[0] <= out["median"] <= MED[1])
    out["C"] = out["unit_steps"]*max(1.0, out["rel_mse"]/0.01)
    out["C_unfloored"] = out["unit_steps"]*out["rel_mse"]/0.01
    out["rel_mse_ref_corrected"] = out["rel_mse"] - (ref_hw90/1.645)**2      # sensitivity
    if arm != "ams":
        out["coverage90"] = float(np.mean(np.abs(u["v"] - p) <= 1.645*u["se"]))
        out["coverage90_widened"] = float(np.mean(np.abs(u["v"] - p) <=
                                                  np.sqrt((1.645*u["se"])**2 + (ref_hw90*p)**2)))
        fire = (u["hits"] < RULE["hits_min"]) | (u["ess"] < RULE["ess_min"]) | (u["maxw"] > RULE["maxw_max"])
        out["fire_rate"] = float(fire.mean())
        out["diag"] = {"hits_med": float(np.median(u["hits"])), "ess_med": float(np.median(u["ess"])),
                       "maxw_max": float(np.max(u["maxw"])), "hill_med": float(np.nanmedian(u["hill"]))
                       if np.isfinite(u["hill"]).any() else None}
        out["_fire"] = fire
    else:
        k = len(v)//10
        if k:
            g = u["v"][:10*k].reshape(k, 10)
            m, s = g.mean(1), g.std(1, ddof=1)/math.sqrt(10)
            out["coverage90_groups10"] = float(np.mean(np.abs(m - p) <= 1.833*s))     # t_{9, 0.95}
            out["coverage90_groups10_widened"] = float(np.mean(np.abs(m - p) <= np.sqrt((1.833*s)**2 +
                                                                                         (ref_hw90*p)**2)))
    return out


def route_proxy(q: str, arm: str, seed: int) -> list[float]:
    """Per run, the total-variation distance between the unweighted and the weighted site-class mix of failing paths.

    Needs no reference."""
    raw = raw_paths(q, arm, seed)
    sp = Q.query_spec(q if not q.startswith("T") else q)
    a = a_of(q) if q.startswith("T") else sp.threshold
    out = []
    for rep in sorted(raw):
        x = raw[rep]
        m = (x["mean"] > a) & (x["seed_site"] >= 0)
        if m.sum() < 2:
            out.append(1.0)
            continue
        cls = R.site_class(sp, x["seed_site"][m])
        w = np.exp(x["log_w"][m] - x["log_w"][m].max())
        tv = 0.0
        for c in set(cls.tolist()):
            k = cls == c
            tv += abs(k.mean() - w[k].sum()/w.sum())
        out.append(0.5*tv)
    return out


def route_coverage(q: str, ref: dict, arm: str, n_boot: int = 500) -> dict | None:
    """Weighted site-class mix of failing paths, pooled over seeds and runs, against the reference mix.

    A class is under-covered if its reference share is >= 0.05 and the weighted share is below half of it
    by more than 2 combined standard errors."""
    rc = ref[q].get("route_counts") or {}
    tot = sum(rc.values())
    if not tot:
        return None
    sp = Q.query_spec(q)
    a = a_of(q) if q.startswith("T") else sp.threshold
    classes = sorted(rc)
    contrib = []                                        # per unit: weighted mass per class (unnormalized)
    for s in Q.SEEDS:
        raw = raw_paths(q, arm, s)
        for rep_ in sorted(raw):
            x = raw[rep_]
            m = (x["mean"] > a) & (x["seed_site"] >= 0)
            row = dict.fromkeys(classes, 0.0)
            if m.any():
                cls = R.site_class(sp, x["seed_site"][m])
                w = np.exp(x["log_w"][m])
                for c in set(cls.tolist()):
                    row[c] = row.get(c, 0.0) + float(w[cls == c].sum())
            contrib.append(row)
    if not contrib:
        return None
    allc = sorted(set(classes) | {c for r in contrib for c in r})
    M = np.array([[r.get(c, 0.0) for c in allc] for r in contrib])
    share = M.sum(0)/max(M.sum(), 1e-300)
    rng = np.random.default_rng(BOOT_SEED)
    bs = []
    for _ in range(n_boot):
        Mb = M[rng.integers(len(M), size=len(M))]
        bs.append(Mb.sum(0)/max(Mb.sum(), 1e-300))
    se_is = np.std(bs, axis=0)
    out = {}
    for i, c in enumerate(allc):
        r_sh = rc.get(c, 0)/tot
        se_r = math.sqrt(r_sh*(1 - r_sh)/tot)
        under = bool(r_sh >= 0.05 and share[i] < 0.5*r_sh and (r_sh - share[i]) > 2*math.hypot(se_r, se_is[i]))
        out[c] = {"ref_share": r_sh, "is_share": float(share[i]), "se_ref": se_r, "se_is": float(se_is[i]),
                  "undercovered": under}
    return {"classes": out, "any_undercovered": any(v["undercovered"] for v in out.values())}


# Query order and costs.

def panel_order() -> list[str]:
    """T (fixed order), S first round (priority order), S second round, I first round, I second round."""
    sel = json.loads(Q.panel_path().read_text())
    p2 = Q.panel_path().with_name("panel2.json")
    s2 = json.loads(p2.read_text()) if p2.exists() else {"S": [], "I": []}
    return T_ORDER + sel["S"] + s2["S"] + sel["I"] + s2["I"]


def references() -> dict:
    """References from complete banks only. Queries with incomplete banks are listed separately."""
    rs = R.refsum()
    ref, incomplete = {}, []
    for fam in ("T", "Q"):
        for q, v in rs[fam].items():
            if v.get("status") == "reference incomplete":
                incomplete.append(q)
                continue
            ref[q] = {"p": v["p"], "se": v["p"]*v["rel_se"], "rel_hw95": v["rel_halfwidth95"],
                      "rel_hw90": 1.645*v["rel_se"], "route_counts": v.get("route_counts", {}),
                      "p_new": (v.get("new") or {}).get("p")}
    return {"p": ref, "refsum": rs, "incomplete": incomplete}


def steps_per_path(q: str) -> int:
    return Q.query_spec(q).steps - Q.start_state(q)[1]


def collect(order: list[str], ref: dict) -> dict:
    data = {}
    for q in order:
        if q not in ref:
            continue
        for arm in Q.ARMS:
            for s in Q.SEEDS:
                u = units(q, arm, s)
                if u is not None:
                    data[(q, arm, s)] = u
    return data


def costs_from(data: dict, ref: dict, order: list[str], seeds, idx=None, pdraw=None, floor=True,
               train=None) -> dict:
    """Cumulative cost curves (steps, mean over seeds) of every arm along ``order``.

    ``idx`` optionally resamples runs per (q, arm, seed) and ``pdraw`` optionally redraws the reference p."""
    key = "C" if floor else "C_unfloored"
    curves = {a: [] for a in ("pmix", "dp", "ams", "mc", "switch", "switch_ams")}
    per_seed = {a: np.zeros(len(seeds)) for a in curves}
    for a in ("pmix", "dp", "ams", "switch"):
        per_seed[a] += TRAIN_STEPS if train is None else train.get(a, TRAIN_STEPS)
    t_run = {a: np.zeros(len(seeds)) for a in ("pmix", "dp", "mc", "switch")}   # family-T running max
    t_ams_sum = np.zeros(len(seeds))
    for q in order:
        p = (pdraw or {}).get(q, ref[q]["p"])
        for j, s in enumerate(seeds):
            cell = {}
            for arm in ("pmix", "dp", "ams"):
                u = data.get((q, arm, s))
                if u is None:
                    cell[arm] = None
                    continue
                if idx is not None:
                    # Family T shares one bank, so it is resampled jointly when idx has a ("T", arm, j) entry.
                    ii = idx.get(("T", arm, j)) if (q.startswith("T") and arm != "ams") else None
                    ii = idx[(q, arm, j)] if ii is None else ii
                    u = {k: (v[ii] if isinstance(v, np.ndarray) else v) for k, v in u.items()}
                cell[arm] = cell_stats(u, p, arm)
            c_mc = steps_per_path(q)*(1 - p)/(0.01*p)
            if any(cell[a] is None for a in ("pmix", "ams")):
                return {"incomplete": q}
            f = cell["pmix"]["fire_rate"]
            unit = cell["pmix"]["unit_steps"]
            c_sw_is = unit + (1 - f)*max(0.0, cell["pmix"][key] - unit)
            c_sw_ams = f*cell["ams"][key]
            if q.startswith("T"):
                for a, c in (("pmix", cell["pmix"][key]), ("dp", (cell["dp"] or {}).get(key, np.nan)),
                             ("mc", c_mc), ("switch", c_sw_is)):
                    new = max(t_run[a][j], c)
                    per_seed[a][j] += new - t_run[a][j]
                    t_run[a][j] = new
                per_seed["ams"][j] += cell["ams"][key]
                per_seed["switch"][j] += c_sw_ams
                per_seed["switch_ams"][j] += c_sw_ams
            else:
                per_seed["pmix"][j] += cell["pmix"][key]
                per_seed["dp"][j] += (cell["dp"] or {}).get(key, np.nan)
                per_seed["ams"][j] += cell["ams"][key]
                per_seed["mc"][j] += c_mc
                per_seed["switch"][j] += c_sw_is + c_sw_ams
                per_seed["switch_ams"][j] += c_sw_ams
        for a in curves:
            curves[a].append(float(np.mean(per_seed[a])))
    return {"curves": curves}


def break_even(cur_a: list, cur_b: list) -> int | None:
    """First query count k (1-based) at which arm a's cumulative cost is <= arm b's, or None."""
    for k, (x, y) in enumerate(zip(cur_a, cur_b), 1):
        if x <= y:
            return k
    return None


def to_wall(curves: dict, order: list[str], data: dict, calib: dict, seeds) -> dict:
    """Wall-time curves: steps x calibrated seconds per step, plus mean training time."""
    tw = float(np.mean([TRAIN_WALL[s] for s in seeds]))
    spu = {a: calib[a]["sec_per_step"] for a in ("pmix", "dp", "ams", "mc")}
    out = {}
    for a in ("pmix", "dp", "ams"):
        out[a] = [(x - TRAIN_STEPS)*spu[a] + tw for x in curves[a]]
    out["mc"] = [x*spu["mc"] for x in curves["mc"]]
    out["switch"] = [(x - y - TRAIN_STEPS)*spu["pmix"] + y*spu["ams"] + tw
                     for x, y in zip(curves["switch"], curves["switch_ams"])]
    return out


def bootstrap(data: dict, ref: dict, order: list[str], calib: dict | None, n_boot: int = N_BOOT,
              shared_t: bool = True) -> dict:
    """Bootstrap over seeds, runs and reference p of the cost ratios and break-even counts.

    With ``shared_t``, all T thresholds use the same run resample, which keeps the correlation of the shared bank."""
    rng = np.random.default_rng(BOOT_SEED)
    seeds = list(Q.SEEDS)
    ratios = {k: [] for k in ("pmix/mc", "pmix/ams", "dp/mc", "dp/ams", "switch/pmix", "switch/mc",
                              "wall pmix/mc", "wall pmix/ams", "wall dp/mc")}
    be = {"pmix_vs_mc": [], "pmix_vs_ams": [], "wall_pmix_vs_mc": [], "wall_pmix_vs_ams": []}
    for _ in range(n_boot):
        ss = [seeds[i] for i in rng.integers(len(seeds), size=len(seeds))]
        idx = {}
        for q in order:
            for arm in Q.ARMS:
                for j, s in enumerate(ss):
                    u = data.get((q, arm, s))
                    if u is not None:
                        idx[(q, arm, j)] = rng.integers(u["n"], size=u["n"])
        if shared_t:
            for arm in ("pmix", "dp"):
                for j, s in enumerate(ss):
                    u = data.get(("T050", arm, s))
                    if u is not None:
                        idx[("T", arm, j)] = rng.integers(u["n"], size=u["n"])
        # Repeated seeds are fine. costs_from averages over the drawn list.
        pdraw = {q: max(ref[q]["p"] + ref[q]["se"]*rng.standard_normal(), 1e-300) for q in order if q in ref}
        res = costs_from(data, ref, order, ss, idx, pdraw)
        if "incomplete" in res:
            return {"incomplete": res["incomplete"]}
        c = res["curves"]
        for a, b in (("pmix", "mc"), ("pmix", "ams"), ("dp", "mc"), ("dp", "ams"), ("switch", "pmix"),
                     ("switch", "mc")):
            ratios[f"{a}/{b}"].append(c[a][-1]/c[b][-1])
        be["pmix_vs_mc"].append(break_even(c["pmix"], c["mc"]) or len(order) + 1)
        be["pmix_vs_ams"].append(break_even(c["pmix"], c["ams"]) or len(order) + 1)
        if calib:
            w = to_wall(c, order, data, calib, ss)
            ratios["wall pmix/mc"].append(w["pmix"][-1]/w["mc"][-1])
            ratios["wall pmix/ams"].append(w["pmix"][-1]/w["ams"][-1])
            ratios["wall dp/mc"].append(w["dp"][-1]/w["mc"][-1])
            be["wall_pmix_vs_mc"].append(break_even(w["pmix"], w["mc"]) or len(order) + 1)
            be["wall_pmix_vs_ams"].append(break_even(w["pmix"], w["ams"]) or len(order) + 1)
    q90 = (lambda x: np.nanquantile(x, [0.05, 0.95]).tolist() if len(x) else None)
    return {"ratio_ci90": {k: q90(v) for k, v in ratios.items()},
            "break_even_ci90": {k: q90(v) for k, v in be.items()}, "n_boot": n_boot,
            "shared_t_bank": shared_t, "note": "break-even = len(order)+1 means never within the panel"}


# Fallback to AMS.

def fallback(cells: dict, route_flags: dict | None = None) -> dict:
    """Does the weight diagnostic (RULE) flag the (query, seed) pairs where importance sampling does badly?

    Bad means costlier than AMS, 90% coverage below 0.75, or not accurate. The rule fires when its fire rate is
    >= 0.5. AMS recovers when it is accurate and cheaper."""
    tab, conf = [], {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for (q, s), c in sorted(cells.items()):
        ip, am = c.get("pmix"), c.get("ams")
        if ip is None or am is None:
            continue
        bad = bool(ip["C"] > am["C"] or ip["coverage90"] < 0.75 or not ip["accurate"])
        bad_w = bool(ip["C"] > am["C"] or ip.get("coverage90_widened", ip["coverage90"]) < 0.75 or not ip["accurate"])
        fires = bool(ip["fire_rate"] >= 0.5)
        rec = bool(am["accurate"] and am["C"] < ip["C"])
        conf[{(True, True): "tp", (False, True): "fp", (True, False): "fn", (False, False): "tn"}[(bad, fires)]] += 1
        tab.append({"q": q, "seed": s, "is_bad": bad, "fires": fires, "fire_rate": ip["fire_rate"],
                    "ams_recovers": rec, "C_is": ip["C"], "C_ams": am["C"], "is_cov": ip["coverage90"],
                    "is_accurate": ip["accurate"], "reference_limited": bool(bad and not bad_w),
                    "is_cov_widened": ip.get("coverage90_widened"),
                    "route_undercovered": bool((route_flags or {}).get(q))})
    n_bad = conf["tp"] + conf["fn"]
    n_good = conf["fp"] + conf["tn"]
    out = {"confusion": conf, "cells": tab,
           "sensitivity": conf["tp"]/n_bad if n_bad else None, "specificity": conf["tn"]/n_good if n_good else None,
           "ams_recovers_on_fired_bad": (sum(t["ams_recovers"] for t in tab if t["is_bad"] and t["fires"])
                                         / max(conf["tp"], 1)) if conf["tp"] else None}
    badq = sorted({t["q"] for t in tab if t["is_bad"]})
    out["distinct_is_bad_queries"] = badq
    out["reference_limited_cells"] = [(t["q"], t["seed"]) for t in tab if t["reference_limited"]]
    out["false_negatives"] = [(t["q"], t["seed"], t["route_undercovered"]) for t in tab
                              if t["is_bad"] and not t["fires"]]
    out["false_negatives_on_undercovered_routes"] = sum(1 for t in tab if t["is_bad"] and not t["fires"]
                                                         and t["route_undercovered"])
    out["scope"] = ("The fallback check tests detection of within-support degeneracy only (few hits, weight "
                    "concentration). The diagnostics, including the route-coverage proxy, see only sampled "
                    "failures: a never-sampled route shows up as IS-bad with the diagnostic silent (a false "
                    "negative).")
    if len(badq) == 1:
        out["scope"] += f" Exercised on one query only ({badq[0]}): not a general fallback result."
    if not n_bad:
        out["outcome"] = "not exercised: IS never lost accuracy or efficiency on this panel"
    else:
        ok = (out["sensitivity"] >= 0.8 and (out["specificity"] is None or out["specificity"] >= 0.8)
              and (out["ams_recovers_on_fired_bad"] or 0) >= 0.8)
        out["outcome"] = "detects and recovers" if ok else "does not detect or recover"
    return out


# Report.

def report(calib_path: str | None = None, write: bool = True) -> dict:
    refs = references()
    ref = refs["p"]
    full_order = panel_order()
    order = [q for q in full_order if q in ref]
    data = collect(order, ref)
    calib = json.loads(Path(calib_path).read_text()) if calib_path else None
    out = {"panel_order": full_order, "order": order, "reference_incomplete": refs["incomplete"],
           "references": refs["refsum"], "calib": calib}
    cells, per_query = {}, {}
    route_cov = {}
    for q in order:
        p = ref[q]["p"]
        hw = ref[q]["rel_hw90"]
        per_query[q] = {"p_ref": p, "ref_rel_hw95": ref[q]["rel_hw95"], "mc_C": steps_per_path(q)*(1 - p)/(0.01*p)}
        for arm in Q.ARMS:
            tabs = {}
            for s in Q.SEEDS:
                u = data.get((q, arm, s))
                if u is None:
                    continue
                st = cell_stats(u, p, arm, hw)
                if arm != "ams":
                    rc = route_proxy(q, arm, s)
                    st["rc_med"] = float(np.median(rc))
                    f2 = st["_fire"] | (np.nan_to_num(u["hill"], nan=0.0) < RULE_EXTENDED["hill_min"]) | \
                        (np.array(rc[:len(u['v'])]) > RULE_EXTENDED["rc_max"])
                    st["fire_rate_extended"] = float(f2.mean())
                    if ref[q].get("p_new") and q.startswith("T") and a_of(q) >= 0.6:
                        st["mean_vs_new_bank_only"] = float(np.mean(u["v"])/ref[q]["p_new"])
                st.pop("_fire", None)
                tabs[s] = st
                cells.setdefault((q, s), {})[arm] = st
            if tabs:
                per_query[q][arm] = {"n_accurate": sum(t["accurate"] for t in tabs.values()), "seeds": len(tabs),
                                     "accurate_5of6": sum(t["accurate"] for t in tabs.values()) >= 5,
                                     "per_seed": {str(k): v for k, v in tabs.items()}}
        route_cov[q] = {arm: route_coverage(q, ref, arm) for arm in ("pmix", "dp")}
    out["per_query"] = per_query
    out["route_coverage_vs_reference"] = route_cov
    flags = {q: bool((v.get("pmix") or {}).get("any_undercovered")) for q, v in route_cov.items()}
    out["fallback"] = fallback(cells, flags)
    held = [q for q in order if not q.startswith("T")]
    out["accuracy_split"] = {"T_thresholds (T050 = trained query, not transfer)":
                       {q: per_query[q].get("pmix", {}).get("n_accurate") for q in order if q.startswith("T")},
                       "held_out_settings": {q: per_query[q].get("pmix", {}).get("n_accurate") for q in held}}
    if refs["incomplete"] and any(q in refs["incomplete"] for q in full_order):
        out["totals"] = ("withheld: reference incomplete for " + ", ".join(q for q in full_order
                                                                           if q in refs["incomplete"]))
        if write:
            _write(out)
        return out
    seeds = list(Q.SEEDS)
    point = costs_from(data, ref, order, seeds)
    out["cost_steps"] = point
    if "incomplete" not in point:
        c = point["curves"]
        out["totals_steps"] = {a: v[-1] for a, v in c.items()}
        out["break_even_steps"] = {"pmix_vs_mc": break_even(c["pmix"], c["mc"]),
                                   "pmix_vs_ams (degenerate: training cancels)": break_even(c["pmix"], c["ams"]),
                                   "dp_vs_mc": break_even(c["dp"], c["mc"])}
        out["cost_steps_unfloored"] = costs_from(data, ref, order, seeds, floor=False)
        if calib:
            w = to_wall(c, order, data, calib, seeds)
            out["cost_wall"] = w
            out["totals_wall"] = {a: v[-1] for a, v in w.items()}
            out["break_even_wall"] = {"pmix_vs_mc": break_even(w["pmix"], w["mc"]),
                                      "pmix_vs_ams (degenerate: training cancels)": break_even(w["pmix"], w["ams"])}
        out["bootstrap"] = bootstrap(data, ref, order, calib, shared_t=True)
        out["bootstrap_sensitivity_independent_T"] = bootstrap(data, ref, order, calib, shared_t=False)
        out["sensitivities"] = sensitivities(data, ref, order, calib, c)
        b = out["bootstrap"].get("ratio_ci90", {})
        out["summary"] = {
            "steps_pmix_below_mc": bool(c["pmix"][-1] < c["mc"][-1] and (b.get("pmix/mc") or [9, 9])[1] < 1),
            "wall_pmix_below_mc": bool(calib and out["totals_wall"]["pmix"] < out["totals_wall"]["mc"]
                                          and (b.get("wall pmix/mc") or [9, 9])[1] < 1),
            "steps_pmix_below_ams": bool(c["pmix"][-1] < c["ams"][-1] and (b.get("pmix/ams") or [9, 9])[1] < 1),
            "wall_pmix_below_ams": bool(calib and out["totals_wall"]["pmix"] < out["totals_wall"]["ams"]
                                           and (b.get("wall pmix/ams") or [9, 9])[1] < 1),
            "queries_pmix_accurate_5of6": {q: per_query[q].get("pmix", {}).get("accurate_5of6") for q in order},
            "fallback": out["fallback"]["outcome"], "fallback_scope": out["fallback"]["scope"]}
    if write:
        _write(out)
    return out


def _write(out: dict) -> None:
    folder = Path(os.environ.get("RARE_EVENTS_OUT", "output"))/"chain_cost_workload_report"
    folder.mkdir(parents=True, exist_ok=True)
    (folder/"workload_report.json").write_text(json.dumps(out, indent=1, default=float))


def sensitivities(data: dict, ref: dict, order: list[str], calib: dict | None, c: dict, n_orders: int = 200) -> dict:
    """Break-even without family T and over random query orders, AMS charged only for control learning,
    and the cost of retraining per query."""
    seeds = list(Q.SEEDS)
    out = {}
    si = [q for q in order if not q.startswith("T")]
    if si:
        cs = costs_from(data, ref, si, seeds)
        if "curves" in cs:
            out["SI_subpanel_break_even_steps_vs_mc"] = break_even(cs["curves"]["pmix"], cs["curves"]["mc"])
            if calib:
                ws = to_wall(cs["curves"], si, data, calib, seeds)
                out["SI_subpanel_break_even_wall_vs_mc"] = break_even(ws["pmix"], ws["mc"])
    rng = np.random.default_rng(BOOT_SEED + 1)
    be = []
    for _ in range(n_orders):
        o = [order[i] for i in rng.permutation(len(order))]
        cr = costs_from(data, ref, o, seeds)["curves"]
        if calib:
            wr = to_wall(cr, o, data, calib, seeds)
            be.append(break_even(wr["pmix"], wr["mc"]) or len(o) + 1)
    if be:
        out["random_orders_wall_break_even_vs_mc"] = {"median": float(np.median(be)),
                                                      "q05_q95": np.quantile(be, [0.05, 0.95]).tolist(),
                                                      "n_orders": n_orders}
    out["pmix_vs_ams_charged_control_training_steps"] = {"pmix": c["pmix"][-1],
                                                 "ams": c["ams"][-1] - TRAIN_STEPS + TRAIN_LV2}
    if calib:
        w = to_wall(c, order, data, calib, seeds)
        tw = float(np.mean([TRAIN_WALL[s] for s in seeds]))
        out["pmix_vs_ams_charged_control_training_wall"] = {"pmix": w["pmix"][-1],
                                                    "ams": w["ams"][-1] - tw + tw*TRAIN_LV2/TRAIN_STEPS}
        out["retrain_per_query_counterfactual_wall"] = {
            "note": "assumes retraining per query succeeds", "train_wall_x_queries": tw*len(order)}
    out["retrain_per_query_counterfactual_steps"] = TRAIN_STEPS*len(order)
    return out


def _print(out: dict) -> None:
    print("order:", out["order"])
    print("| query | p_ref | ref hw95 | arm | acc seeds | within2x (min) | median range | relMSE med | cov90 med | "
          "C med (steps) | fire med |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for q, v in out["per_query"].items():
        for arm in Q.ARMS:
            if arm not in v:
                continue
            ps = v[arm]["per_seed"].values()
            cov = [t.get("coverage90", t.get("coverage90_groups10")) for t in ps]
            cov = [x for x in cov if x is not None]
            print(f"| {q} | {v['p_ref']:.3e} | {v['ref_rel_hw95']:.3f} | {arm} | {v[arm]['n_accurate']}/{v[arm]['seeds']}"
                  f" | {min(t['within_2x'] for t in ps):.2f} | {min(t['median'] for t in ps):.2f}-"
                  f"{max(t['median'] for t in ps):.2f} | {np.median([t['rel_mse'] for t in ps]):.3g} | "
                  f"{np.median(cov) if cov else float('nan'):.2f} | {np.median([t['C'] for t in ps]):.3g} | "
                  f"{np.median([t.get('fire_rate', np.nan) for t in ps]):.2f} |")
    for k in ("totals_steps", "break_even_steps", "totals_wall", "break_even_wall", "summary"):
        if k in out:
            print(k, json.dumps(out[k], default=float))
    if "bootstrap" in out:
        print("bootstrap", json.dumps(out["bootstrap"], default=float))
    for k in ("reference_incomplete", "totals", "accuracy_split", "sensitivities",
              "bootstrap_sensitivity_independent_T"):
        if k in out:
            print(k, json.dumps(out[k], default=float))
    f = out["fallback"]
    print("fallback", json.dumps({k: v for k, v in f.items() if k != "cells"}, default=float))
    for q, v in out.get("route_coverage_vs_reference", {}).items():
        pm = v.get("pmix")
        if pm:
            print("route coverage", q, json.dumps({c: [round(x["ref_share"], 3), round(x["is_share"], 3),
                                                       x["undercovered"]] for c, x in pm["classes"].items()}))


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv[0] == "report":
        _print(report(argv[1] if len(argv) > 1 else None))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
