"""Evaluation of the cost comparison on the 16-site chain (Section 4.6 of the report).

Scores the rows of ``chain_cost_baselines`` against the references of ``chain_cost_references``, selects the
validation queries, and computes training-inclusive costs of the learned guide, weighted-ensemble splitting
and the other cheap baselines over the 15-query workload.

  python -m studies.rare_events.chain_cost_report select-validation <calib.json>   # after the AMS and fit rows: writes
      validation_queries.json once
  python -m studies.rare_events.chain_cost_report report <calib.json>
      -> $RARE_EVENTS_OUT/chain_cost_report/cost_vs_weighted_ensemble.json
         (saved copy used by the report: results/chain_16site/cost_vs_weighted_ensemble.json)

Per query and model, C = (mean steps per unit) x max(1, relMSE/0.01). Arm totals add a one-time training (learned
arms) or tuning (cheap arms) charge to the sum of C over the queries. Wall time = steps x calibrated seconds per step.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np

from . import chain_cost_workload as Q
from . import chain_cost_baselines as W

N_BOOT = 2000
BOOT_SEED = 20261210
ACC_W2, ACC_Z, MED = 0.80, 1, (0.67, 1.5)
FLOOR = 1e-3
TRAIN_STEPS = 42_752_000 + 16_576_000
# measured training wall time in seconds per seed (seeds 10-15, all on the same node)
TRAIN_WALL = {10: 10311, 11: 10118, 12: 10092, 13: 10131, 14: 10032, 15: 8503}
# AMS timing runs on the training node. The calibration run repeats them to get the node-speed ratio.
TRAIN_NODE_CALIB_AMS = {"seconds": 31.735008804593235, "steps": 2565876}
# one-time tuning charge in chain steps: the base-query runs used to choose the table variant and the AMS n
TUNING_FIT_STEPS = 49991070 + 49993120 + 49992850 + 49981460 + 49979610 + 49975440
TUNING = {"table": {"fit_we5": TUNING_FIT_STEPS, "ams": 50*4341235.16 + 1250*718382.5088 + 50*3581020.76},
          "msm": {"fit_msm": 19216000, "ams": 50*785487.74 + 1250*776807.8496 + 50*3864974.3},
          "we5": {"fit_we5": TUNING_FIT_STEPS}, "we1": {"fit_we5": TUNING_FIT_STEPS}}
ARMS = ("full", "raw", "tmL", "table", "msm", "we5", "we1")
CHEAP = ("table", "msm", "we5", "we1")             # eligible as "best cheap arm" (main comparison)
CHEAP_AMS_ONLY = ("table", "msm")                  # additional comparison: cheap AMS-guide arms only
PANELS = {"all": list(W.PANEL), "no_T085": [q for q in W.PANEL if q != "T085"], "SI": list(W.SI)}
VAL_QUERIES = ("T085", "S_sites")
VAL_R, VAL_CAP, VAL_KMAX = 30, 3000, 300


# --------------------------------------------------------------------------- loading

def models(arm: str) -> tuple:
    return (0,) if arm in W.WE_BUDGET else W.models_of(arm)


def units(arm: str, q: str, m: int) -> dict | None:
    if arm in W.WE_BUDGET:
        st, a = Q.setting_of(q), f"{Q.query_spec(q).threshold:g}"
        recs = [json.loads(p.read_text()) for s in range(W.WE_RUNS) if (p := W.fit_path(arm, st, s)).exists()]
        if not recs:
            return None
        return {"v": np.array([r["we"][a] for r in recs]), "c": np.array([r["steps"] for r in recs], float),
                "sec": np.array([r["seconds"] for r in recs]), "n": len(recs)}
    folder = W.out_root()/W.KEY/"arms"/q
    rows = {}
    for f in sorted(folder.glob(f"{arm}-{m}.b*.jsonl")):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            rows.setdefault(r["rep"], r)
    if not rows:
        return None
    rs = [rows[k] for k in sorted(rows)]
    return {"v": np.array([r["value"] for r in rs]), "c": np.array([r["steps"] for r in rs], float),
            "sec": np.array([r["seconds"] for r in rs]), "n": len(rs)}


def n_required(arm: str) -> int:
    return W.WE_RUNS if arm in W.WE_BUDGET else W.REPS


def fit_record(arm: str, setting: str, m: int) -> dict | None:
    kind = "we5" if arm == "table" else "msm"
    p = W.fit_path(kind, setting, m)
    return json.loads(p.read_text()) if p.exists() else None


def references() -> dict:
    """The complete reference banks of chain_cost_references.refsum (refsum.json is not rewritten)."""
    from . import chain_cost_references as R
    rs = R.refsum(write=False)
    ref, incomplete = {}, []
    for fam in ("T", "Q"):
        for q, v in rs[fam].items():
            if v.get("status") == "reference incomplete":
                incomplete.append(q)
                continue
            ref[q] = {"p": v["p"], "se": v["p"]*v["rel_se"], "rel_hw90": 1.645*v["rel_se"]}
    return {"p": ref, "incomplete": incomplete}


def collect() -> tuple[dict, dict, list]:
    data, fits, missing = {}, {}, []
    for arm in ARMS:
        for q in W.PANEL:
            for m in models(arm):
                u = units(arm, q, m)
                if u is None or u["n"] < n_required(arm):
                    missing.append([arm, q, m, 0 if u is None else u["n"]])
                if u is not None:
                    data[(arm, q, m)] = u
    for arm in ("table", "msm"):
        for st in W.SETTINGS:
            for m in models(arm):
                r = fit_record(arm, st, m)
                if r is None:
                    missing.append([arm, f"fit:{st}", m, 0])
                else:
                    fits[(arm, st, m)] = r
    return data, fits, missing


def load_calib(path: str) -> dict:
    """path: the calibration JSON, or its folder (then exactly one calib_*.json must be in it)."""
    p = Path(path)
    if p.is_dir():
        files = sorted(p.glob("calib_*.json"))
        if len(files) != 1:
            raise SystemExit(f"expected exactly one calib_*.json in {p}, found {len(files)}")
        p = files[0]
    c = json.loads(p.read_text())
    rate = {a: c[a]["sec_per_step"] for a in ("full", "raw", "tmL", "table", "msm")}
    rate["we5"], rate["we1"] = c["fit_we5"]["sec_per_step"], c["fit_we1"]["sec_per_step"]
    rate["fit_we5"], rate["fit_msm"] = c["fit_we5"]["sec_per_step"], c["fit_msm"]["sec_per_step"]
    rate["mc"] = c["mc"]["sec_per_step"]
    rep = c["workload_replay_ams"]
    node_ratio = (rep["seconds"]/rep["steps"])/(TRAIN_NODE_CALIB_AMS["seconds"]/TRAIN_NODE_CALIB_AMS["steps"])
    return {"rate": rate, "node_ratio": node_ratio, "replay_steps_match": rep["steps"] == TRAIN_NODE_CALIB_AMS["steps"],
            "host": c["host"], "raw": c}


# --------------------------------------------------------------------------- per-cell statistics

def cell(u: dict, p: float, arm: str) -> dict:
    v = u["v"]/p
    out = {"n": int(u["n"]), "within_2x": float(np.mean((v > 0.5) & (v < 2))), "zeros": int(np.sum(v == 0)),
           "median": float(np.median(v)), "mean": float(np.mean(v)), "rel_mse": float(np.mean((v - 1)**2)),
           "unit_steps": float(u["c"].mean()), "unit_sec_raw": float(u["sec"].mean())}
    out["accurate"] = bool(out["n"] >= n_required(arm) and out["within_2x"] >= ACC_W2 and out["zeros"] <= ACC_Z
                           and MED[0] <= out["median"] <= MED[1])
    out["C"] = out["unit_steps"]*max(1.0, out["rel_mse"]/0.01)
    out["C_unfloored"] = out["unit_steps"]*out["rel_mse"]/0.01
    g, t = (10, 1.833) if arm not in W.WE_BUDGET else (5, 2.132)       # t_{9,.95}, t_{4,.95}
    k = len(v)//g
    if k:
        x = u["v"][:g*k].reshape(k, g)
        mu, s = x.mean(1), x.std(1, ddof=1)/math.sqrt(g)
        out["coverage90"] = float(np.mean(np.abs(mu - p) <= t*s))
    return out


# --------------------------------------------------------------------------- totals

def fixed_cost(arm: str, cal: dict, *, tuning: bool = True, scale_train: bool = True) -> tuple[float, float]:
    """(steps, wall) charged once per arm: training (learned) or tuning (cheap)."""
    rate = cal["rate"]
    if arm in W.LEARNED:
        tw = float(np.mean(list(TRAIN_WALL.values())))*(cal["node_ratio"] if scale_train else 1.0)
        return float(TRAIN_STEPS), tw
    if not tuning:
        return 0.0, 0.0
    t = TUNING[arm]
    steps = sum(t.values())
    wall = t.get("fit_we5", 0)*rate["fit_we5"] + t.get("fit_msm", 0)*rate["fit_msm"] + t.get("ams", 0)*rate[arm]
    return float(steps), float(wall)


def arm_total(arm: str, panel: list, data: dict, fits: dict, ref: dict, cal: dict, *, ms=None, idx=None,
              pdraw=None, floor: bool = True, tuning: bool = True, scale_train: bool = True,
              rate_override: dict | None = None, train_wall_override: float | None = None) -> dict:
    """Mean over (drawn) models of the training/tuning-inclusive cost of answering every query of the panel to 10%
    relative RMSE. Returns {"steps", "wall", "query_steps"} (query_steps: sum of C only, no fixed or fit cost)."""
    rate = dict(cal["rate"], **(rate_override or {}))
    key = "C" if floor else "C_unfloored"
    ms = list(models(arm)) if ms is None else ms
    f_steps, f_wall = fixed_cost(arm, cal, tuning=tuning, scale_train=scale_train)
    if train_wall_override is not None and arm in W.LEARNED:
        f_wall = train_wall_override
    tot_s, tot_w, tot_q = [], [], []
    for j, m in enumerate(ms):
        s_fit = 0.0
        if arm in ("table", "msm"):
            for st in sorted({Q.setting_of(q) for q in panel}):
                s_fit += fits[(arm, st, m)]["steps"]
        w_fit = s_fit*(rate["fit_we5"] if arm == "table" else rate.get("fit_msm", 0.0))
        tmax, s_q = 0.0, 0.0
        for q in panel:
            u = data[(arm, q, m)]
            if idx is not None:
                shared = arm in W.WE_BUDGET and q.startswith("T")
                ii = idx[(arm, "T", j)] if shared else idx[(arm, q, j)]
                u = {k: (v[ii] if isinstance(v, np.ndarray) else v) for k, v in u.items()}
            p = (pdraw or {}).get(q, ref[q]["p"])
            C = cell(u, p, arm)[key]
            if arm in W.WE_BUDGET and q.startswith("T"):
                tmax = max(tmax, C)
            else:
                s_q += C
        s_q += tmax
        tot_q.append(s_q)
        tot_s.append(f_steps + s_fit + s_q)
        tot_w.append(f_wall + w_fit + s_q*rate[arm])
    return {"steps": float(np.mean(tot_s)), "wall": float(np.mean(tot_w)), "query_steps": float(np.mean(tot_q))}


def mc_total(panel: list, ref: dict, cal: dict, pdraw=None) -> dict:
    tmax, s = 0.0, 0.0
    for q in panel:
        p = (pdraw or {}).get(q, ref[q]["p"])
        c = (Q.query_spec(q).steps - Q.start_state(q)[1])*(1 - p)/(0.01*p)
        if q.startswith("T"):
            tmax = max(tmax, c)
        else:
            s += c
    return {"steps": s + tmax, "wall": (s + tmax)*cal["rate"]["mc"]}


def all_totals(data, fits, ref, cal, **kw) -> dict:
    out = {}
    for name, panel in PANELS.items():
        out[name] = {a: arm_total(a, panel, data, fits, ref, cal, **kw) for a in ARMS}
        out[name]["mc"] = mc_total(panel, ref, cal, kw.get("pdraw"))
    return out


def best_of(tot: dict, eligible, metric: str = "wall") -> str:
    return min(eligible, key=lambda a: (tot[a][metric], a))


# --------------------------------------------------------------------------- bootstrap

def draw(data: dict, ref: dict, rng: np.random.Generator) -> tuple[dict, dict, dict]:
    """One bootstrap draw. Models are resampled within each arm (the same draw for every query), units within each
    cell, weighted-ensemble harvests jointly across thresholds, and reference p ~ Normal(p, se) is shared by all arms."""
    ms, idx = {}, {}
    for arm in ARMS:
        K = len(models(arm))
        ms[arm] = [models(arm)[i] for i in rng.integers(K, size=K)]
        for q in W.PANEL:
            for j, m in enumerate(ms[arm]):
                n = data[(arm, q, m)]["n"]
                idx[(arm, q, j)] = rng.integers(n, size=n)
        if arm in W.WE_BUDGET:
            n = data[(arm, "T050", 0)]["n"]
            idx[(arm, "T", 0)] = rng.integers(n, size=n)
    pdraw = {q: max(ref[q]["p"] + ref[q]["se"]*rng.standard_normal(), 1e-300) for q in W.PANEL}
    return ms, idx, pdraw


def bootstrap(data, fits, ref, cal, best: dict, n_boot: int = N_BOOT, **kw) -> dict:
    rng = np.random.default_rng(BOOT_SEED)
    rat = {}

    def put(k, x):
        rat.setdefault(k, []).append(x)
    for _ in range(n_boot):
        ms, idx, pdraw = draw(data, ref, rng)
        for name, panel in PANELS.items():
            tot = {a: arm_total(a, panel, data, fits, ref, cal, ms=ms[a], idx=idx, pdraw=pdraw, **kw) for a in ARMS}
            mc = mc_total(panel, ref, cal, pdraw)
            for metric in ("wall", "steps"):
                f = tot["full"][metric]
                for a in ARMS[1:]:
                    put(f"{name}|{metric}|full/{a}", f/tot[a][metric])
                put(f"{name}|{metric}|full/best", f/tot[best[name]][metric])
                put(f"{name}|{metric}|full/best_ams_only", f/tot[best[f"{name}|ams_only"]][metric])
                put(f"{name}|{metric}|full/min_in_draw", f/min(tot[a][metric] for a in CHEAP))
                put(f"{name}|{metric}|full/mc", f/mc[metric] if mc[metric] > 0 else np.nan)
            for a in ("raw", "tmL"):
                put(f"{name}|query_steps|{a}/full", tot[a]["query_steps"]/tot["full"]["query_steps"])
    q = lambda x, lo, hi: np.nanquantile(x, [lo, hi]).tolist()
    return {"ci90": {k: q(v, 0.05, 0.95) for k, v in rat.items()},
            "ci95": {k: q(v, 0.025, 0.975) for k, v in rat.items()}, "n_boot": n_boot}


# --------------------------------------------------------------------------- per-query tables, bias, transfer

def per_query(data, ref, cal) -> dict:
    out = {}
    rng = np.random.default_rng(BOOT_SEED + 1)
    for q in W.PANEL:
        p, se = ref[q]["p"], ref[q]["se"]
        for arm in ARMS:
            cs = {m: cell(data[(arm, q, m)], p, arm) for m in models(arm)}
            allv = np.concatenate([data[(arm, q, m)]["v"] for m in models(arm)])/p
            pooled_mse = float(np.mean((allv - 1)**2))
            unit_steps = float(np.mean([c["unit_steps"] for c in cs.values()]))
            # pooled bias: models and units resampled, reference drawn (400 draws)
            bs = []
            for _ in range(400):
                mm = [models(arm)[i] for i in rng.integers(len(models(arm)), size=len(models(arm)))]
                vv = np.concatenate([data[(arm, q, m)]["v"][rng.integers(data[(arm, q, m)]["n"],
                                                                         size=data[(arm, q, m)]["n"])] for m in mm])
                bs.append(vv.mean()/max(p + se*rng.standard_normal(), 1e-300) - 1)
            out[f"{q}|{arm}"] = {
                "accurate_models": int(sum(c["accurate"] for c in cs.values())), "K": len(cs),
                "within2x_min": min(c["within_2x"] for c in cs.values()),
                "median_range": [min(c["median"] for c in cs.values()), max(c["median"] for c in cs.values())],
                "rel_mse_median": float(np.median([c["rel_mse"] for c in cs.values()])),
                "rel_mse_pooled": pooled_mse, "unit_steps": unit_steps,
                "coverage90_median": float(np.median([c.get("coverage90", np.nan) for c in cs.values()])),
                "C_median": float(np.median([c["C"] for c in cs.values()])),
                "pooled_bias": float(allv.mean() - 1), "pooled_bias_ci90": np.quantile(bs, [0.05, 0.95]).tolist(),
                "rel_rmse_at_600s": math.sqrt(pooled_mse*unit_steps*cal["rate"][arm]/600.0),
                "unit_wall_calibrated": unit_steps*cal["rate"][arm],
                "per_model": {str(m): {k: c[k] for k in ("accurate", "within_2x", "median", "rel_mse", "C",
                                                       "unit_steps") } for m, c in cs.items()}}
    return out


def n_accurate_queries(pq: dict, arm: str) -> int:
    K = len(models(arm))
    need = math.ceil(5*K/6) if arm not in W.WE_BUDGET else 1
    return sum(pq[f"{q}|{arm}"]["accurate_models"] >= need for q in W.PANEL)


def transfer_status(arm: str, pq: dict, boot: dict) -> dict:
    acc_a, acc_f = n_accurate_queries(pq, arm), n_accurate_queries(pq, "full")
    lo, hi = boot["ci90"][f"all|query_steps|{arm}/full"]
    if acc_a >= acc_f - 1 and hi < 2:
        st = "matches"
    elif acc_a < acc_f - 1 or lo > 2:
        st = "degraded"
    else:
        st = "inconclusive"
    return {"accurate_queries": acc_a, "full_accurate_queries": acc_f, "query_cost_ratio_ci90": [lo, hi],
            "status": st}


def reading(boot: dict, best: dict, label: str = "best") -> dict:
    ci = boot["ci90"]
    a, b = ci[f"all|wall|full/{label}"], ci[f"no_T085|wall|full/{label}"]
    if a[1] < 1 and b[1] < 1:
        r = "repays"
    elif a[0] > 1 and b[0] > 1:
        r = "splitting cheaper"
    else:
        r = "tie"
    si = ci[f"SI|wall|full/{label}"]
    return {"reading": r, "all": a, "no_T085": b, "SI": si,
            "SI_reading": "repays" if si[1] < 1 else ("splitting cheaper" if si[0] > 1 else "tie")}


# --------------------------------------------------------------------------- validation queries and their evaluation

def select_validation(calib_path: str) -> dict:
    path = W.validation_queries_path()
    if path.exists():
        raise SystemExit(f"{path} exists (written once)")
    data, fits, missing = collect()
    if missing:
        raise SystemExit(f"AMS and fit rows incomplete: {missing[:10]} ...")
    R = references()
    ref, cal = R["p"], load_calib(calib_path)
    tot = all_totals(data, fits, ref, cal)
    best = best_of(tot["all"], CHEAP)
    its, info = [], {}
    for arm in ("full", best):
        for q in VAL_QUERIES:
            v = np.concatenate([data[(arm, q, m)]["v"] for m in models(arm)])/ref[q]["p"]
            mse = float(np.mean((v - 1)**2))
            k = max(1, math.ceil(mse/0.01))
            Rb = VAL_R if k*VAL_R <= VAL_CAP else max(10, VAL_CAP//k)
            info[f"{arm}|{q}"] = {"rel_mse_pooled": mse, "k": k, "R": Rb, "projected_rel_rmse": math.sqrt(mse/k),
                                  "affordable": k <= VAL_KMAX}
            if k <= VAL_KMAX:
                its += [{"arm": arm, "q": q, "b": b, "k": k} for b in range(Rb)]
    chosen = {"best_cheap_all_wall": best, "totals_wall_all": {a: tot["all"][a]["wall"] for a in ARMS},
            "info": info, "items": its}
    W._atomic_write(path, json.dumps(chosen, indent=1))
    print(json.dumps({k: v for k, v in chosen.items() if k != "items"} | {"n_items": len(its)}), flush=True)
    return chosen


def val_evaluate(ref: dict) -> dict | None:
    path = W.validation_queries_path()
    if not path.exists():
        return None
    chosen = json.loads(path.read_text())
    rng = np.random.default_rng(BOOT_SEED + 2)
    out = {"best_cheap": chosen["best_cheap_all_wall"]}
    for key, inf in chosen["info"].items():
        arm, q = key.split("|")
        if not inf["affordable"]:
            out[key] = {**inf, "status": "not affordable (k > 300)"}
            continue
        means, n_units = [], 0
        for b in range(inf["R"]):
            f = W.val_path({"arm": arm, "q": q, "b": b})
            if not f.exists():
                continue
            rows = [json.loads(x) for x in f.read_text().splitlines()]
            if len(rows) == inf["k"]:
                means.append(np.mean([r["value"] for r in rows]))
                n_units += len(rows)
        means = np.array(means)
        p, se = ref[q]["p"], ref[q]["se"]
        if len(means) < inf["R"]:
            out[key] = {**inf, "status": f"incomplete ({len(means)}/{inf['R']} batches)"}
            continue
        emp = float(np.sqrt(np.mean((means/p - 1)**2)))
        bs = [float(np.sqrt(np.mean((means[rng.integers(len(means), size=len(means))]
                                     /max(p + se*rng.standard_normal(), 1e-300) - 1)**2))) for _ in range(N_BOOT)]
        lo, hi = np.quantile(bs, [0.05, 0.95]).tolist()
        out[key] = {**inf, "batches": len(means), "units": n_units, "empirical_rel_rmse": emp, "ci90": [lo, hi],
                    "batch_mean_bias": float(means.mean()/p - 1),
                    "status": "projection holds" if lo <= inf["projected_rel_rmse"] else "projection optimistic"}
    return out


# --------------------------------------------------------------------------- report

def row_rates(data: dict, fits: dict) -> dict:
    """Sensitivity: seconds per step from the rows' own (mixed-node) timings."""
    out = {}
    for arm in ARMS:
        s = sum(float(u["sec"].sum()) for (a, _, _), u in data.items() if a == arm)
        n = sum(float(u["c"].sum()) for (a, _, _), u in data.items() if a == arm)
        out[arm] = s/n
    for arm, key in (("table", "fit_we5"), ("msm", "fit_msm")):
        s = sum(r["seconds"] for (a, _, _), r in fits.items() if a == arm)
        n = sum(r["steps"] for (a, _, _), r in fits.items() if a == arm)
        out[key] = s/n
    return out


def train_wall_from_logs() -> dict:
    """Sensitivity: mean training wall time per arm, summed from the per-iteration seconds of control learning and
    polishing."""
    out = {}
    for arm in W.LEARNED:
        tot = []
        for s in W.models_of(arm):
            d = W.learned_file(arm, s).parent.parent/"train"
            sec = 0.0
            for name in (f"lv2-{s}.jsonl", f"polish-{s}.jsonl"):
                f = d/name
                if f.exists():
                    for line in f.read_text().splitlines():
                        r = json.loads(line)
                        sec += float(r.get("seconds", 0.0) or 0.0) if not r.get("final") else 0.0
            tot.append(sec)
        out[arm] = float(np.mean(tot))
    return out


def report(calib_path: str, write: bool = True) -> dict:
    R = references()
    ref, cal = R["p"], load_calib(calib_path)
    out = {"calibration": {k: v for k, v in cal.items() if k != "raw"}, "reference_incomplete": R["incomplete"]}
    data, fits, missing = collect()
    out["missing"] = missing
    if missing or R["incomplete"]:
        out["status"] = "incomplete: totals withheld"
        if write:
            _write(out)
        print(json.dumps(out, default=float)[:4000])
        return out
    pq = per_query(data, ref, cal)
    out["per_query"] = pq
    tot = all_totals(data, fits, ref, cal)
    out["totals"] = tot
    best = {}
    for name in PANELS:
        best[name] = best_of(tot[name], CHEAP)
        best[f"{name}|ams_only"] = best_of(tot[name], CHEAP_AMS_ONLY)
    out["best_cheap"] = best
    boot = bootstrap(data, fits, ref, cal, best)
    out["bootstrap"] = boot
    out["transfer"] = {a: transfer_status(a, pq, boot) for a in ("raw", "tmL")}
    out["accurate_queries"] = {a: n_accurate_queries(pq, a) for a in ARMS}
    # sensitivities: point totals, with intervals only for the no-tuning-charge case
    sens = {"no_tuning_charge": all_totals(data, fits, ref, cal, tuning=False),
            "train_wall_unscaled": all_totals(data, fits, ref, cal, scale_train=False),
            "unfloored_C": all_totals(data, fits, ref, cal, floor=False),
            "row_second_rates": all_totals(data, fits, ref, cal, rate_override=row_rates(data, fits),
                                           scale_train=False)}
    tl = train_wall_from_logs()
    sens["train_wall_from_logs"] = {"logged_seconds": tl}
    out["sensitivity_point_ratios"] = {
        k: {name: {a: v[name]["full"]["wall"]/v[name][a]["wall"] for a in ARMS[1:] + ("mc",)} for name in PANELS}
        for k, v in sens.items() if k != "train_wall_from_logs"}
    out["sensitivity_point_ratios"]["train_wall_from_logs"] = {
        name: {a: arm_total("full", PANELS[name], data, fits, ref, cal, train_wall_override=tl["full"])["wall"]
               / arm_total(a, PANELS[name], data, fits, ref, cal,
                           train_wall_override=tl.get(a))["wall"] for a in ARMS[1:]} for name in PANELS}
    sens_boot = bootstrap(data, fits, ref, cal, best, n_boot=500, tuning=False)
    out["sensitivity_no_tuning_readings"] = reading(sens_boot, best, "best")
    out["validation"] = val_evaluate(ref)
    out["row_rates"] = row_rates(data, fits)
    if write:
        _write(out)
    _print(out)
    return out


def _write(out: dict) -> None:
    folder = Path(os.environ.get("RARE_EVENTS_OUT", "output"))/"chain_cost_report"
    folder.mkdir(parents=True, exist_ok=True)
    (folder/"cost_vs_weighted_ensemble.json").write_text(json.dumps(out, indent=1, default=float))


def _print(out: dict) -> None:
    print("| query | arm | acc | w2x min | median range | relMSE pooled | cov90 med | C med | bias [90%] | "
          "relRMSE@600s |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for key, c in out["per_query"].items():
        q, arm = key.split("|")
        print(f"| {q} | {arm} | {c['accurate_models']}/{c['K']} | {c['within2x_min']:.2f} | "
              f"{c['median_range'][0]:.2f}-{c['median_range'][1]:.2f} | {c['rel_mse_pooled']:.3g} | "
              f"{c['coverage90_median']:.2f} | {c['C_median']:.3g} | {c['pooled_bias']:+.3f} "
              f"[{c['pooled_bias_ci90'][0]:+.3f}, {c['pooled_bias_ci90'][1]:+.3f}] | {c['rel_rmse_at_600s']:.3f} |")
    for name, t in out["totals"].items():
        print(name, json.dumps({a: [f"{v['steps']:.3g}", f"{v['wall']:.4g}"] for a, v in t.items()}))
    print("best_cheap", json.dumps(out["best_cheap"]))
    ci = out["bootstrap"]["ci90"]
    for name in PANELS:
        for metric in ("wall", "steps"):
            print(name, metric, {k.split("|")[2]: [round(x, 3) for x in v] for k, v in ci.items()
                                 if k.startswith(f"{name}|{metric}|")})
    print("transfer", json.dumps(out["transfer"]))
    print("accurate_queries", json.dumps(out["accurate_queries"]))
    print("sensitivity_point_ratios", json.dumps(out["sensitivity_point_ratios"]))
    print("sensitivity_no_tuning_readings", json.dumps(out["sensitivity_no_tuning_readings"]))
    print("validation", json.dumps(out["validation"], indent=1))
    print("calibration", json.dumps(out["calibration"]))


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv[0] == "select-validation":
        select_validation(argv[1])
    elif argv[0] == "report":
        report(argv[1])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
