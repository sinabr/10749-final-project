"""16-site chain: design scan, brute-force Monte Carlo reference and hand-built guide AMS (report Section 4.5, Appendix A).

Commands (``python -m studies.rare_events.chain16_eval <command> ...``), outputs under $RARE_EVENTS_OUT/chain16:
  scan <round> <t> <nt>   design scan round (``ROUNDS``: s1, s1b, s2), settings [t::nt] -> scan_<round>.jsonl
  scansum <round>         summarize a scan round (per setting: p at each eps, Arrhenius fit, route mix)
  mkcand <name> <kappa> <h> <f> <eps>
                          write a candidate design -> candidates/<name>.json
  candidate-mc <name> <shard> <n>
                          plain Monte Carlo of candidate ``name`` -> candmc_<name>.jsonl
  candidate-sum           summarize the candidate Monte Carlo runs
  design <name> <arm> <shard> <reps>
                          hand-built guide AMS on candidate ``name`` -> design_<name>.jsonl
  designsum               summarize the candidate AMS runs
  ref <set> <a> <b> <w>   reference shards a..b-1 of shard set ``set`` (A, B, C) on w worker processes -> ref/<set>/
  refsum                  merge the reference shards -> table (per set and pooled), route mix
  ams <t>                 t = 0..(arms*shards-1): hand-built guide AMS, 50 runs per arm in ``AMS['shards']`` shards
  report                  everything -> $RARE_EVENTS_OUT/chain16/reference.json, printed
The saved copy used in the report is results/chain_16site/reference.json.
"""
from __future__ import annotations

import itertools
import json
import math
import os
import socket
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from . import chain16 as ac
from . import chain16_mc as mc
from stochsim.streams import derive_seed
from studies.rare_events.common import SEED_KEYS

OUT = Path(os.environ.get("RARE_EVENTS_OUT", "output"))/"chain16"
EXTRA = (0.0, 0.25, 0.5)


def _append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")
        f.flush()


def _rows(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []


def spec_to_dict(sp: ac.Spec) -> dict:
    d = {k: getattr(sp, k) for k in ("kappa", "eps", "h", "t_bias", "d", "dt", "steps", "threshold", "bc", "x_start")}
    d["pulses"] = [[p.site, p.amp, p.t_on, p.t_off] for p in sp.pulses]
    return d


def spec_from_dict(d: dict) -> ac.Spec:
    d = dict(d)
    d["pulses"] = tuple(ac.Pulse(int(a), float(b), float(c), float(e)) for a, b, c, e in d["pulses"])
    return ac.Spec(**d)


# --------------------------------------------------------------------------- design scan

def det_final(sp: ac.Spec) -> np.ndarray:
    F = ac._hidden(sp)
    X = np.full(sp.d, sp.x_start)
    for s in range(sp.steps):
        X = X + F(X, s)*sp.dt
    return X


def persist_amp(base: dict, site: int, t_on: float, t_off: float, hi: float = 12.0) -> float:
    """Deterministic (eps = 0) critical amplitude of a single pulse for its centre site to stay positive at T."""
    lo = 0.0
    for _ in range(30):
        m = 0.5*(lo + hi)
        X = det_final(ac.Spec(**base, pulses=(ac.Pulse(site, m, t_on, t_off),)))
        lo, hi = (lo, m) if X[site] > 0 else (m, hi)
    return hi


def _round1():
    out = []
    for kap, h, f in itertools.product((1.0, 2.0, 3.0), (0.25, 0.3, 0.35), (0.6, 0.8)):
        out.append(dict(name=f"k{kap}_h{h}_f{f}", kappa=kap, h=h, f=f, eps=(0.15, 0.2, 0.3), n=200_000))
    return out


def _round1b():
    """Design round 1 again with lower eps (at eps 0.15, round 1 gave p 0.05 to 0.5 for every setting)."""
    return [dict(r, eps=(0.05, 0.07, 0.10)) for r in _round1()]


def _round2():
    """Refine near p = 1e-5, with one (setting, eps) per row."""
    out = []
    for kap, h, f in ((3.0, 0.25, 0.6), (3.0, 0.3, 0.6), (2.0, 0.3, 0.6), (2.0, 0.25, 0.6), (3.0, 0.3, 0.5),
                      (4.0, 0.3, 0.6)):
        for e in (0.03, 0.035, 0.04):
            out.append(dict(name=f"k{kap}_h{h}_f{f}", kappa=kap, h=h, f=f, eps=(e,), n=2_000_000))
    return out


ROUNDS = {"s1": _round1, "s1b": _round1b, "s2": _round2}
PULSE_SITES = ((4, 1.0, 1.4), (11, 1.4, 1.8))


def scan_spec(row: dict, eps: float) -> ac.Spec:
    base = dict(kappa=row["kappa"], h=row["h"], t_bias=1.0, steps=row.get("steps", 500),
                threshold=row.get("threshold", 0.5), bc=row.get("bc", "neumann"))
    pulses = []
    for (site, a, b), f in zip(row.get("sites", PULSE_SITES), row.get("fs", (row["f"], row["f"]))):
        pulses.append(ac.Pulse(site, f*persist_amp(base, site, a, b), a, b))
    return ac.Spec(**base, eps=eps, pulses=tuple(pulses))


def route_counts(sp: ac.Spec, last: np.ndarray, final: np.ndarray) -> dict:
    if len(final) == 0:
        return {}
    site, step = ac.seed_of(last, final)
    return dict(Counter(ac.route_label(sp, site, step).tolist()))


def scan(rnd: str, task: int, nt: int) -> None:
    for row in ROUNDS[rnd]()[task::nt]:
        for eps in row["eps"]:
            sp = scan_spec(row, eps)
            o = mc.run(sp, row["n"], np.random.default_rng(derive_seed(ac.ROOT, SEED_KEYS["chain16"], "scan", rnd,
                                                                       row["name"], eps)), extra=EXTRA)
            res = {"round": rnd, **{k: v for k, v in row.items() if k != "eps"}, "eps": eps,
                   "spec": spec_to_dict(sp), "n": o["n"], "hits": o["hits"], "p": o["p"],
                   "counts": dict(zip(map(str, EXTRA), o["counts"])), "seconds": o["seconds"],
                   "routes": route_counts(sp, o["last_nonpos"], o["final"]),
                   "domains": dict(Counter(ac.n_domains(o["final"]).tolist()))}
            _append(OUT/f"scan_{rnd}.jsonl", res)
            print(json.dumps(res), flush=True)


def arrhenius(eps, p, n):
    """Weighted fit log p = a - b / eps over the eps with hits. Returns (a, b)."""
    e = np.asarray(eps, float)
    p = np.asarray(p, float)
    n = np.asarray(n, float)
    ok = p > 0
    if ok.sum() < 2:
        return None
    w = np.sqrt(p[ok]*n[ok])                    # 1 / relative SE
    A = np.c_[np.ones(ok.sum()), -1/e[ok]]*w[:, None]
    coef, *_ = np.linalg.lstsq(A, np.log(p[ok])*w, rcond=None)
    return float(coef[0]), float(coef[1])


def scansum(rnd: str) -> list[dict]:
    rows = _rows(OUT/f"scan_{rnd}.jsonl")
    by: dict = {}
    for r in rows:
        by.setdefault(r["name"], []).append(r)
    out = []
    for name, rs in by.items():
        rs.sort(key=lambda r: r["eps"])
        line = {"name": name, "amps": [p[1] for p in rs[0]["spec"]["pulses"]]}
        for thr in map(str, EXTRA):
            ps = [r["counts"][thr]/r["n"] for r in rs]
            fit = arrhenius([r["eps"] for r in rs], ps, [r["n"] for r in rs])
            line[f"p>{thr}"] = ps
            if fit:
                a, b = fit
                line[f"eps_1e-5>{thr}"] = b/(a - math.log(1e-5)) if a > math.log(1e-5) else None
        line["eps"] = [r["eps"] for r in rs]
        line["routes"] = [r["routes"] for r in rs]
        out.append(line)
        print(json.dumps(line))
    return out


# --------------------------------------------------------------------------- candidate designs

def cand_spec(name: str) -> ac.Spec:
    return spec_from_dict(json.loads((OUT/"candidates"/f"{name}.json").read_text()))


def write_cand(name: str, sp: ac.Spec) -> None:
    (OUT/"candidates").mkdir(parents=True, exist_ok=True)
    (OUT/"candidates"/f"{name}.json").write_text(json.dumps(spec_to_dict(sp)))


def candidate_mc(name: str, shard: int, n: int) -> None:
    """Plain Monte Carlo of candidate ``name`` -> candmc_<name>.jsonl (own stream key, separate from the reference)."""
    sp = cand_spec(name)
    # fixed seed key, so results stay reproducible
    o = mc.run(sp, n, np.random.default_rng(derive_seed(ac.ROOT, SEED_KEYS["chain16"], SEED_KEYS["chain16_candidates"], name, shard)),
               extra=EXTRA)
    row = {"cand": name, "shard": shard, "n": o["n"], "hits": o["hits"], "seconds": o["seconds"],
           "counts": dict(zip(map(str, EXTRA), o["counts"])), "routes": route_counts(sp, o["last_nonpos"], o["final"]),
           "host": socket.gethostname()}
    _append(OUT/f"candmc_{name}.jsonl", row)
    print(json.dumps(row), flush=True)


def design_ams(name: str, arm: str, shard: int, reps: int) -> None:
    """Hand-built guide AMS on candidate ``name`` (stream key 'design', separate from the evaluation key)."""
    sp = cand_spec(name)
    env = ac.Env(sp)
    score = ac.hand_score(env, arm)
    for rep in range(reps*shard, reps*(shard + 1)):
        r = ac.ams(env, 200, score, ac.rng("design", name, arm, rep), kill=0.05, keep_hits=True)
        routes = {}
        if len(r.hits):
            site, step = ac.seed_of(ac.last_nonpos_of(r.hits), r.hits[:, -1])
            routes = dict(Counter(ac.route_label(sp, site, step).tolist()))
        row = {"cand": name, "arm": arm, "rep": rep, "value": r.value, "steps": r.steps, "seconds": r.seconds,
               "iterations": r.iterations, "routes": routes}
        _append(OUT/f"design_{name}.jsonl", row)
        print(json.dumps(row), flush=True)


# --------------------------------------------------------------------------- reference (brute-force plain MC)

REF = dict(shard_n=int(os.environ.get("CHAIN16_REF_N", 2_000_000)), B=20_000)


def ref_seed(set_: str, shard: int) -> int:
    return derive_seed(ac.ROOT, SEED_KEYS["chain16"], "mc", set_, shard)


def _ref_shard(args) -> dict:
    set_, shard = args
    sp = ac.spec()
    path = OUT/"ref"/set_/f"shard_{shard:05d}.json"
    if path.exists():
        row = json.loads(path.read_text())
        if row["n"] != REF["shard_n"]:
            raise RuntimeError(f"{path}: existing shard has n {row['n']} != {REF['shard_n']}")
        return row
    seed = ref_seed(set_, shard)
    o = mc.run(sp, REF["shard_n"], np.random.default_rng(seed), B=REF["B"])
    site, step = ac.seed_of(o["last_nonpos"], o["final"]) if o["hits"] else (np.zeros(0, int), np.zeros(0, int))
    row = {"set": set_, "shard": shard, "seed": seed, "n": o["n"], "hits": o["hits"], "seconds": o["seconds"],
           "host": socket.gethostname(), "spec": spec_to_dict(sp),
           "hit_site": site.tolist(), "hit_step": step.tolist(),
           "hit_domains": ac.n_domains(o["final"]).tolist(), "hit_mean": o["final"].mean(axis=1).tolist(),
           "hit_final": np.round(o["final"], 4).tolist()}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(row))
    tmp.rename(path)
    return row


def ref(set_: str, a: int, b: int, workers: int) -> None:
    from multiprocessing import Pool
    todo = [(set_, s) for s in range(a, b)]
    t0 = time.perf_counter()
    if workers <= 1:
        res = [_ref_shard(x) for x in todo]
    else:
        with Pool(workers) as pool:
            res = list(pool.imap_unordered(_ref_shard, todo))
    print(json.dumps({"set": set_, "shards": [a, b], "n": sum(r["n"] for r in res),
                      "hits": sum(r["hits"] for r in res), "wall": time.perf_counter() - t0}), flush=True)


def wilson(h: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    p = h/n
    den = 1 + z*z/n
    c = (p + z*z/(2*n))/den
    w = z*math.sqrt(p*(1 - p)/n + z*z/(4*n*n))/den
    return c - w, c + w


def refsum(sets=("A", "B", "C")) -> dict:
    sp = ac.spec()
    out = {"spec": spec_to_dict(sp), "sets": {}}
    sites, steps = [], []
    for s in sets:
        rows = [json.loads(f.read_text()) for f in sorted((OUT/"ref"/s).glob("shard_*.json"))]
        if not rows:
            continue
        assert all(r["spec"] == spec_to_dict(sp) for r in rows), "spec drift between shards"
        n, h = sum(r["n"] for r in rows), sum(r["hits"] for r in rows)
        lo, hi = wilson(h, n)
        secs = sum(r["seconds"] for r in rows)
        out["sets"][s] = {"shards": len(rows), "n": n, "hits": h, "p": h/n, "rel_se": 1/math.sqrt(max(h, 1)),
                          "ci95": [lo, hi], "core_seconds": secs, "paths_per_core_s": n/secs}
        for r in rows:
            sites += r["hit_site"]
            steps += r["hit_step"]
    if out["sets"]:
        n = sum(v["n"] for v in out["sets"].values())
        h = sum(v["hits"] for v in out["sets"].values())
        out["pooled"] = {"n": n, "hits": h, "p": h/n, "rel_se": 1/math.sqrt(max(h, 1)), "ci95": list(wilson(h, n))}
        have = list(out["sets"])
        out["agreement"] = {}
        for i, ka in enumerate(have):
            for kb in have[i + 1:]:
                a, b = out["sets"][ka], out["sets"][kb]
                se = math.sqrt(a["p"]*(1 - a["p"])/a["n"] + b["p"]*(1 - b["p"])/b["n"])
                out["agreement"][f"{ka}-{kb}"] = {
                    "z": (a["p"] - b["p"])/se if se > 0 else float("nan"),
                    "ci_overlap": bool(a["ci95"][0] <= b["ci95"][1] and b["ci95"][0] <= a["ci95"][1])}
        labels = ac.route_label(sp, np.array(sites, int), np.array(steps, int))
        out["routes"] = {k: v/len(labels) for k, v in sorted(Counter(labels.tolist()).items(), key=lambda x: -x[1])}
        out["route_sites"] = dict(sorted(Counter(sites).items()))
        tb = np.array(steps)*sp.dt
        out["route_time_quantiles"] = np.quantile(tb, [0.05, 0.25, 0.5, 0.75, 0.95]).tolist() if len(tb) else []
    return out


# --------------------------------------------------------------------------- hand-built guide AMS baselines

AMS = dict(n=200, kill=0.05, reps=50, shards=5)
ARMS = ac.HAND
FLOOR = 1e-3


def ams_task(task: int) -> None:
    ai, sh = np.unravel_index(task, (len(ARMS), AMS["shards"]))
    arm = ARMS[ai]
    env = ac.make_env()
    sp = ac.spec()
    score = ac.hand_score(env, arm)
    per = AMS["reps"]//AMS["shards"]
    path = OUT/f"ams_{arm}.s{sh}.jsonl"
    done = {r["rep"] for r in _rows(path)}
    for rep in range(per*sh, per*(sh + 1)):
        if rep in done:
            continue
        r = ac.ams(env, AMS["n"], score, ac.rng(SEED_KEYS["chain16_hand_eval"], rep), kill=AMS["kill"], keep_hits=True)
        if len(r.hits):
            site, step = ac.seed_of(ac.last_nonpos_of(r.hits), r.hits[:, -1])
            routes = dict(Counter(ac.route_label(sp, site, step).tolist()))
        else:
            routes = {}
        row = {"arm": arm, "rep": rep, "value": r.value, "steps": r.steps, "seconds": r.seconds,
               "iterations": r.iterations, "n_hit": int(len(r.hits)), "routes": routes}
        _append(path, row)
        print(json.dumps(row), flush=True)


def arm_rows(arm: str) -> list[dict]:
    rows: dict = {}
    for f in sorted(OUT.glob(f"ams_{arm}.s*.jsonl")):
        for r in _rows(f):
            rows.setdefault(r["rep"], r)
    return [rows[k] for k in sorted(rows)]


def summarize(rows: list[dict], p: float, steps_per_path: int) -> dict:
    v = np.array([r["value"] for r in rows], float)
    rel = v/p
    lr = np.log(np.maximum(rel, FLOOR))
    cost = float(np.mean([r["steps"] for r in rows]))
    var_rel = float(np.var(v, ddof=1))/p**2
    wnrv = cost*var_rel
    wnrv_mc = steps_per_path*(1 - p)/p
    routes: Counter = Counter()
    for r in rows:   # route mix weighted by each run's estimate (its hits share its value equally)
        tot = sum(r["routes"].values())
        for k, c in r["routes"].items():
            routes[k] += r["value"]*c/tot if tot else 0
    tot = sum(routes.values())
    bs = np.random.default_rng(0)
    idx = bs.integers(len(v), size=(2000, len(v)))
    steps_arr = np.array([r["steps"] for r in rows], float)
    boot = steps_arr[idx].mean(axis=1)*v[idx].var(axis=1, ddof=1)/p**2
    mse_rel = float(np.mean((v - p)**2))/p**2
    boot_m = steps_arr[idx].mean(axis=1)*((v[idx] - p)**2).mean(axis=1)/p**2
    return {"wnrv_ci90": np.quantile(boot, [0.05, 0.95]).tolist(), "mse_rel": mse_rel, "wnmse": cost*mse_rel,
            "wnmse_ci90": np.quantile(boot_m, [0.05, 0.95]).tolist(), "reps": int(len(v)), "within_2x": float(np.mean((rel > 0.5) & (rel < 2))), "zeros": float(np.mean(v == 0)),
            "median": float(np.median(rel)), "mean": float(rel.mean()), "sd_log": float(lr.std(ddof=1)),
            "rel_var": var_rel, "mean_steps": cost, "wnrv": wnrv, "wnrv_mc": wnrv_mc, "gain_vs_mc": wnrv_mc/wnrv if wnrv > 0 else float("inf"),
            "mc_steps_10pct": steps_per_path*(1 - p)/(p*0.01),
            "ams_steps_10pct": wnrv/0.01,
            "seconds_per_run": float(np.mean([r["seconds"] for r in rows])),
            "median_iterations": float(np.median([r["iterations"] for r in rows])),
            "routes": {k: c/tot for k, c in sorted(routes.items(), key=lambda x: -x[1])} if tot else {}}


def report() -> dict:
    out: dict = {"reference": refsum(), "ams": {}}
    if "pooled" in out["reference"]:
        p = out["reference"]["pooled"]["p"]
        sp = ac.spec()
        for arm in ARMS:
            rows = arm_rows(arm)
            if rows:
                out["ams"][arm] = summarize(rows, p, sp.steps)
        if out["ams"]:
            ok = [a for a, t in out["ams"].items() if t["within_2x"] >= 0.80 and t["zeros"] <= 0.02]
            pool = ok or list(out["ams"])          # if no hand-built arm is accurate, pick from all arms
            out["best_hand"] = {"by_wnrv": min(pool, key=lambda a: out["ams"][a]["wnrv"]),
                                "by_wnmse": min(pool, key=lambda a: out["ams"][a]["wnmse"]),
                                "accurate": bool(ok)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/"reference.json").write_text(json.dumps(out, indent=1, default=float))
    return out


def _print(out: dict) -> None:
    R = out["reference"]
    print(json.dumps(R.get("spec")))
    for s, v in R.get("sets", {}).items():
        print(f"set {s}: shards {v['shards']} n {v['n']:.4g} hits {v['hits']} p {v['p']:.4e} rel SE {v['rel_se']:.4f} "
              f"95% CI [{v['ci95'][0]:.4e}, {v['ci95'][1]:.4e}] paths/core-s {v['paths_per_core_s']:.0f} "
              f"core-h {v['core_seconds']/3600:.1f}")
    if "pooled" in R:
        v = R["pooled"]
        print(f"pooled: n {v['n']:.4g} hits {v['hits']} p {v['p']:.4e} rel SE {v['rel_se']:.4f} "
              f"95% CI [{v['ci95'][0]:.4e}, {v['ci95'][1]:.4e}]")
        for k, a in R.get("agreement", {}).items():
            print(f"agreement {k}: z {a['z']:+.2f}, 95% CIs overlap {a['ci_overlap']}")
        print("MC routes:", json.dumps({k: round(x, 3) for k, x in R["routes"].items()}))
        print("MC seed sites:", R["route_sites"], "seed time quantiles", [round(x, 2) for x in R["route_time_quantiles"]])
    if out["ams"]:
        print("\n| arm | runs | within 2x | zeros | median/p | mean/p | sd log | Var/p^2 | mean steps | WNRV [90% CI] | WNRV_MC/WNRV | WNMSE [90% CI] | s/run | med iter |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for arm, t in out["ams"].items():
            print(f"| {arm} | {t['reps']} | {t['within_2x']:.2f} | {t['zeros']:.2f} | {t['median']:.3g} | {t['mean']:.3g} | "
                  f"{t['sd_log']:.3f} | {t['rel_var']:.3g} | {t['mean_steps']:.3g} | {t['wnrv']:.3g} "
                  f"[{t['wnrv_ci90'][0]:.3g}, {t['wnrv_ci90'][1]:.3g}] | {t['gain_vs_mc']:.3g} | {t['wnmse']:.3g} "
                  f"[{t['wnmse_ci90'][0]:.3g}, {t['wnmse_ci90'][1]:.3g}] | {t['seconds_per_run']:.0f} | {t['median_iterations']:.0f} |")
        print("best hand:", json.dumps(out.get("best_hand")))
        t0 = next(iter(out["ams"].values()))
        print(f"plain MC WNRV {t0['wnrv_mc']:.3g}; plain MC steps to 10% rel. error {t0['mc_steps_10pct']:.3g}")
        for arm, t in out["ams"].items():
            print(f"routes {arm}:", json.dumps({k: round(x, 3) for k, x in t["routes"].items()}))


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    cmd = argv[0]
    if cmd == "scan":
        scan(argv[1], int(argv[2]), int(argv[3]))
    elif cmd == "scansum":
        scansum(argv[1])
    elif cmd == "mkcand":      # mkcand NAME KAPPA H F EPS
        sp = scan_spec(dict(kappa=float(argv[2]), h=float(argv[3]), f=float(argv[4])), float(argv[5]))
        write_cand(argv[1], sp)
        print(json.dumps(spec_to_dict(sp)))
    elif cmd == "candidate-sum":
        for f in sorted(OUT.glob("candmc_*.jsonl")):
            rows = _rows(f)
            n, h = sum(r["n"] for r in rows), sum(r["hits"] for r in rows)
            rt: Counter = Counter()
            for r in rows:
                rt.update(r["routes"])
            site = Counter()
            for k, v in rt.items():
                site[k.split("/")[0]] += v
            print(json.dumps({"cand": f.stem[7:], "shards": len(rows), "n": n, "hits": h, "p": h/n if n else None,
                              "ci95": wilson(h, n) if n else None,
                              "site_mix": {k: round(v/max(h, 1), 3) for k, v in site.most_common()},
                              "routes": {k: round(v/max(h, 1), 3) for k, v in rt.most_common()}}))
    elif cmd == "designsum":
        for f in sorted(OUT.glob("design_*.jsonl")):
            rows = _rows(f)
            name = f.stem[7:]
            pr = _rows(OUT/f"candmc_{name}.jsonl")
            p = sum(r["hits"] for r in pr)/sum(r["n"] for r in pr)
            for arm in ac.HAND:
                rs = [r for r in rows if r["arm"] == arm]
                if rs:
                    t = summarize(rs, p, 500)
                    print(name, arm, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in t.items()
                                                 if k not in ("mc_steps_10pct",)}))
    elif cmd == "candidate-mc":
        candidate_mc(argv[1], int(argv[2]), int(argv[3]))
    elif cmd == "design":
        design_ams(argv[1], argv[2], int(argv[3]), int(argv[4]))
    elif cmd == "ref":
        ref(argv[1], int(argv[2]), int(argv[3]), int(argv[4]))
    elif cmd == "refsum":
        print(json.dumps(refsum(), indent=1))
    elif cmd == "ams":
        ams_task(int(argv[1]))
    elif cmd == "report":
        _print(report())
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
