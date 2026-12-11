"""16-dimensional gated diffusion: design scan, exact-reference checks and hand-guide AMS (report Section 4.5,
Appendix A).

Commands (``python -m studies.rare_events.gated16d_eval <command> ...``), outputs under
$RARE_EVENTS_OUT/gated16d:
  scan <t>            t = 0..15: settings SCAN[t::16] -> scan.jsonl (exact p, share of p from extreme u)
  select              rank the scan (p in P_RANGE, tail share >= TAIL_MIN, p closest to P_TARGET) -> candidates.json
  candidate <rank> <t>
                      t = 0..7: exact-guide AMS on candidate ``rank`` (variant t // 4, reps 5 (t % 4) ..+5)
  refine <t>          t = 0, 1: full solve at h and h/2 for VARIANTS[t], log q at the check states -> refine.jsonl
  verify <t>          t = 0..7: Monte Carlo check of p (variant t // 4, eps 0.25, 250k paths). t = 8..19: of q at
                      check state (t - 8) % 6 of variant (t - 8) // 6, 1e6 paths
  ams <t>             t = 0..49: (variant, arm, shard) = unravel(t, (2, 5, 5)), reps 10 shard ..+10
  expand <t>          t = 0, 1: expanded-domain check of the 2-D solve -> expand.jsonl
  report              everything -> $RARE_EVENTS_OUT/gated16d/report.json, printed
The saved copy used in the report is results/gated_diffusion_16d/reference.json.
"""
from __future__ import annotations

import itertools
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

from . import gated16d as h
from . import gated16d_reference as tr
from studies.rare_events.common import SEED_KEYS

OUT = Path(os.environ.get("RARE_EVENTS_OUT", "output"))/"gated16d"
ARMS = ("exact", "proj", "gated", "kickfc", "dforecast")
AMS = dict(n=200, kill=0.05, reps=50, shards=5)
FLOOR = 1e-3
P_RANGE, TAIL_MIN, P_TARGET = (1e-8, 1e-6), 0.5, 1e-7
SCAN = ([("ou", dict(ku=k, g0=g, beta=b)) for k, g, b in itertools.product((0.5, 1.0, 2.0), (0.0, 3.0, 6.0),
                                                                           (6.0, 9.0, 12.0, 16.0))]
        + [("switch", dict(ku=k, g0=g, beta=b)) for k, g, b in itertools.product((8.0, 11.0, 14.0), (0.0, 3.0, 6.0),
                                                                                (6.0, 9.0, 12.0))])
EPS_CHECK, N_P, N_Q = 0.25, 250_000, 1_000_000
#: q check states: (step, target q, kind). Pre-gate: x = a + 0.01, u by bisection. Gate: u = failure mode, x by
#: bisection. Pre-gate targets stay below the largest q reachable before the gate.
Q_STATES = ((500, 1e-5, "u"), (900, 1e-4, "u"), (990, 3e-4, "u"),
            (1000, 1e-3, "x"), (1015, 1e-1, "x"),
            (1020, 1e-4, "x"))


def _append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")
        f.flush()


def _rows(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []


# --------------------------------------------------------------------------- design scan and selection

def scan(task: int) -> None:
    for variant, par in SCAN[task::16]:
        sp = h.Spec(variant=variant, **par)
        r = tr.u_split(sp)
        row = {"variant": variant, **par, **r}
        _append(OUT/"scan.jsonl", row)
        print(json.dumps(row), flush=True)


def select() -> dict:
    rows = _rows(OUT/"scan.jsonl")
    out = {}
    for variant in h.VARIANTS:
        ok = [r for r in rows if r["variant"] == variant and P_RANGE[0] <= r["p"] <= P_RANGE[1]
              and r["tail_share"] >= TAIL_MIN]
        ok.sort(key=lambda r: (abs(math.log(r["p"]/P_TARGET)), -r["tail_share"]))
        out[variant] = [{k: r[k] for k in ("ku", "g0", "beta", "p", "tail_share", "u_quantile",
                                          "u_mode_of_failures", "q_gate_u0", "u_sd_gate")} for r in ok]
        print(variant, f"{len(ok)} of {sum(r['variant'] == variant for r in rows)} settings meet the p range and "
              "tail-share criteria")
        for r in out[variant][:6]:
            print("  ", json.dumps(r))
    (OUT/"candidates.json").write_text(json.dumps(out, indent=1))
    return out


def candidate(variant: str, rank: int) -> h.Spec:
    c = json.loads((OUT/"candidates.json").read_text())[variant][rank]
    return h.Spec(variant=variant, ku=c["ku"], g0=c["g0"], beta=c["beta"])


def candidate_ams(rank: int, task: int) -> None:
    """Exact-guide AMS on a scan candidate (design check)."""
    variant = h.VARIANTS[task//4]
    sp = candidate(variant, rank)
    env = h.Env(sp, variant)
    score = tr.exact_score(env, sp)
    p = tr.reference(sp).p
    for rep in range(5*(task % 4), 5*(task % 4) + 5):
        # fixed seed key, do not change
        r = h.ams(env, AMS["n"], score, h.rng(SEED_KEYS["gated16d_candidates"], variant, rank, rep), kill=AMS["kill"])
        row = {"variant": variant, "rank": rank, "ku": sp.ku, "g0": sp.g0, "beta": sp.beta, "rep": rep,
               "value": r.value, "ratio": r.value/p, "steps": r.steps, "seconds": r.seconds, "iterations": r.iterations}
        _append(OUT/"candidate_ams.jsonl", row)
        print(json.dumps(row), flush=True)


# --------------------------------------------------------------------------- reference checks

def q_state(variant: str, j: int) -> dict:
    """q check state j: hidden (x, u) and ambient X (hidden y at twice the stationary spread), with exact q."""
    sp = h.spec(variant)
    ref = tr.reference(sp)
    step, target, kind = Q_STATES[j]
    kw = sp.kw
    lt = math.log(target)
    if kind == "u":
        x, lo, hi = kw.a + 0.01, float(ref.ug2[0]), float(ref.ug2[-1]) - 0.2
        f = lambda v: ref.log_q(np.array([x]), np.array([v]), np.array([step]))[0]
    else:
        u = tr.u_split(sp)["u_mode_of_failures"]
        lo, hi = kw.a - 0.3, kw.b2
        f = lambda v: ref.log_q(np.array([v]), np.array([u]), np.array([step]))[0]
    for _ in range(80):
        mid = 0.5*(lo + hi)
        lo, hi = (mid, hi) if f(mid) < lt else (lo, mid)
    v = 0.5*(lo + hi)
    x, u = (x, v) if kind == "u" else (v, u)
    Q, _ = h._hidden(sp)
    ys = 2*np.sqrt(sp.eps/sp.ks)*h.rng("qstate", variant, j).standard_normal(h.D - 2)
    X = Q @ np.r_[x, u, ys]
    qv = float(np.exp(tr.exact_score(h.Env(sp, variant), sp)(X[None], np.array([step*kw.dt]))[0]))
    return {"step": step, "x": float(x), "u": float(u), "X": X, "q_exact": qv}


def refine(task: int) -> None:
    variant = h.VARIANTS[task]
    sp = h.spec(variant)
    states = [q_state(variant, j) for j in range(len(Q_STATES))]
    probes = [(s["step"], s["x"], s["u"]) for s in states]
    for hh in (0.0032, 0.0016):
        ref = tr.solve(sp, h=hh, store=False, probes=probes)
        row = {"variant": variant, "h": hh, "p": ref.p, "probe_log_q": ref.numerics["probes"],
               "seconds": ref.numerics["seconds"]}
        _append(OUT/"refine.jsonl", row)
        print(json.dumps(row), flush=True)


def expand(task: int) -> None:
    """Expanded-domain check: the 2-D solve with the x sub-grid widened to the target well C and the u range
    widened by half its width on each side, against the default domain. Compares p and log q at the q check states."""
    variant = h.VARIANTS[task]
    sp = h.spec(variant)
    states = [q_state(variant, j) for j in range(len(Q_STATES))]
    probes = [(s["step"], s["x"], s["u"]) for s in states]
    lo, hi = tr.u_range(sp)
    wide = (lo - 0.5*(hi - lo), hi + 0.5*(hi - lo))
    for name, kw in (("default", {}), ("expanded", dict(x2_hi=sp.kw.c, u_lim=wide))):
        ref = tr.solve(sp, store=False, probes=probes, **kw)
        row = {"variant": variant, "domain": name, "p": ref.p, "probe_log_q": ref.numerics["probes"],
               "nx2": ref.numerics["nx2"], "nu": ref.numerics["nu"], "seconds": ref.numerics["seconds"]}
        _append(OUT/"expand.jsonl", row)
        print(json.dumps(row), flush=True)


def verify(task: int) -> None:
    if task < 8:
        variant = h.VARIANTS[task//4]
        base = h.spec(variant)
        sp = h.Spec(variant=variant, ku=base.ku, g0=base.g0, beta=base.beta, eps=EPS_CHECK)
        env = h.Env(sp, variant)
        p = tr.solve(sp, store=False).p
        mc = env.monte_carlo(N_P, h.rng("verify-p", variant, task))
        row = {"kind": "p", "variant": variant, "eps": EPS_CHECK, "task": task, "p_exact": p, **mc}
    else:
        variant, j = h.VARIANTS[(task - 8)//6], (task - 8) % 6
        st = q_state(variant, j)
        env = h.make_env(variant)
        mc = env.monte_carlo(N_Q, h.rng("verify-q", variant, j), start=st["X"], step0=st["step"])
        row = {"kind": "q", "variant": variant, "state": j, **{k: v for k, v in st.items() if k != "X"}, **mc}
    _append(OUT/"verify.jsonl", row)
    print(json.dumps(row), flush=True)


# --------------------------------------------------------------------------- AMS baselines

def score_for(env: h.Env, variant: str, arm: str):
    return tr.exact_score(env, h.spec(variant)) if arm == "exact" else h.hand_score(env, arm)


def ams_task(task: int) -> None:
    vi, ai, sh = np.unravel_index(task, (len(h.VARIANTS), len(ARMS), AMS["shards"]))
    variant, arm = h.VARIANTS[vi], ARMS[ai]
    env = h.make_env(variant)
    score = score_for(env, variant, arm)
    per = AMS["reps"]//AMS["shards"]
    path = OUT/f"ams_{variant}_{arm}.s{sh}.jsonl"
    done = {r["rep"] for r in _rows(path)}
    for rep in range(per*sh, per*(sh + 1)):
        if rep in done:
            continue
        r = h.ams(env, AMS["n"], score, h.rng("eval", variant, rep), kill=AMS["kill"])
        row = {"variant": variant, "arm": arm, "rep": rep, "value": r.value, "steps": r.steps,
               "seconds": r.seconds, "iterations": r.iterations}
        _append(path, row)
        print(json.dumps(row), flush=True)


def arm_rows(variant: str, arm: str) -> list[dict]:
    rows: dict = {}
    for f in sorted(OUT.glob(f"ams_{variant}_{arm}.s*.jsonl")):
        for r in _rows(f):
            rows.setdefault(r["rep"], r)
    return [rows[k] for k in sorted(rows)]


def summarize(values, p, steps, seconds, iters) -> dict:
    v = np.asarray(values, float)/p
    lr = np.log(np.maximum(v, FLOOR))
    return {"reps": int(len(v)), "within_2x": float(np.mean((v > 0.5) & (v < 2))), "zeros": float(np.mean(v == 0)),
            "median": float(np.median(v)), "mean": float(v.mean()), "sd_log": float(lr.std(ddof=1)),
            "mean_steps": float(np.mean(steps)), "seconds_per_run": float(np.mean(seconds)),
            "median_iterations": float(np.median(iters))}


def degraded(arm: dict, exact: dict) -> dict:
    sd = arm["sd_log"] >= 2*exact["sd_log"]
    w2 = arm["within_2x"] <= exact["within_2x"] - 0.15 + 1e-12
    return {"degraded": bool(sd or w2), "sd_clause": bool(sd), "w2_clause": bool(w2),
            "sd_ratio": arm["sd_log"]/exact["sd_log"]}


def report() -> dict:
    out: dict = {"chosen": {v: h.CHOSEN.get(v) for v in h.VARIANTS}, "verify": {}, "refine": {}, "ams": {}}
    V = _rows(OUT/"verify.jsonl")
    for variant in h.VARIANTS:
        rows = [r for r in V if r["kind"] == "p" and r["variant"] == variant]
        if rows:
            n, hits, p = sum(r["n"] for r in rows), sum(r["hits"] for r in rows), rows[0]["p_exact"]
            se = math.sqrt(p*(1 - p)/n)
            out["verify"][f"p_{variant}"] = {
                "eps": EPS_CHECK, "n": n, "hits": hits, "p_mc": hits/n, "p_exact": p, "ratio": hits/n/p,
                "z": (hits/n - p)/se,
                "z_per_task": [(r["p"] - p)/math.sqrt(p*(1 - p)/r["n"]) for r in sorted(rows, key=lambda r: r["task"])]}
        qs = sorted((r for r in V if r["kind"] == "q" and r["variant"] == variant), key=lambda r: r["state"])
        out["verify"][f"q_{variant}"] = [{"state": r["state"], "step": r["step"], "x": r["x"], "u": r["u"],
                                          "q_exact": r["q_exact"], "q_mc": r["p"], "n": r["n"],
                                          "z": (r["p"] - r["q_exact"])/math.sqrt(r["q_exact"]*(1 - r["q_exact"])/r["n"])}
                                         for r in qs]
    for variant in h.VARIANTS:
        rows = {r["h"]: r for r in _rows(OUT/"refine.jsonl") if r["variant"] == variant}
        if len(rows) == 2:
            a, b = rows[0.0032], rows[0.0016]
            out["refine"][variant] = {"p_h": a["p"], "p_h2": b["p"], "dlog_p": math.log(b["p"]/a["p"]),
                                      "max_abs_dlog_q": float(np.max(np.abs(np.subtract(b["probe_log_q"],
                                                                                        a["probe_log_q"]))))}
    for variant in h.VARIANTS:
        rows = {r["domain"]: r for r in _rows(OUT/"expand.jsonl") if r["variant"] == variant}
        if len(rows) == 2:
            a, b = rows["default"], rows["expanded"]
            out.setdefault("expand", {})[variant] = {
                "p": a["p"], "p_expanded": b["p"], "dlog_p": math.log(b["p"]/a["p"]),
                "max_abs_dlog_q": float(np.max(np.abs(np.subtract(b["probe_log_q"], a["probe_log_q"]))))}
    for variant in h.VARIANTS:
        if variant not in h.CHOSEN:
            continue
        sp = h.spec(variant)
        p = tr.reference(sp).p
        tab = {}
        for arm in ARMS:
            rows = arm_rows(variant, arm)
            if rows:
                tab[arm] = summarize([r["value"] for r in rows], p, [r["steps"] for r in rows],
                                     [r["seconds"] for r in rows], [r["iterations"] for r in rows])
        if "exact" in tab:
            for arm in tab:
                if arm != "exact":
                    tab[arm].update(degraded(tab[arm], tab["exact"]))
            s = tab["exact"]["sd_log"]
            tab["plain_mc_steps_for_exact_accuracy"] = sp.kw.steps*(1 - p)/(p*s*s)
        out["ams"][variant] = {"p": p, "table": tab}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/"report.json").write_text(json.dumps(out, indent=1, default=float))
    return out


def _print(out: dict) -> None:
    print(json.dumps(out["chosen"]))
    for k, v in out["verify"].items():
        if k.startswith("p_"):
            print(f"{k}: n {v['n']} hits {v['hits']} MC {v['p_mc']:.4e} exact {v['p_exact']:.4e} ratio {v['ratio']:.4f} "
                  f"z {v['z']:+.2f} per task {[round(z, 2) for z in v['z_per_task']]}")
        else:
            for r in v:
                print(f"{k} state {r['state']}: step {r['step']} x {r['x']:+.4f} u {r['u']:+.4f} exact {r['q_exact']:.3e} "
                      f"MC {r['q_mc']:.3e} z {r['z']:+.2f}")
    for k, v in out["refine"].items():
        print(f"refine {k}: p {v['p_h']:.5e} -> {v['p_h2']:.5e} dlog p {v['dlog_p']:+.4f}; max |dlog q| probes "
              f"{v['max_abs_dlog_q']:.4f}")
    for k, v in out.get("expand", {}).items():
        print(f"expand {k}: p {v['p']:.5e} -> {v['p_expanded']:.5e} dlog p {v['dlog_p']:+.5f}; max |dlog q| "
              f"{v['max_abs_dlog_q']:.5f}")
    for variant, d in out["ams"].items():
        print(f"\n## AMS {variant} (p = {d['p']:.4e})")
        print("| arm | runs | within 2x | zeros | median/p | mean/p | sd log | sd ratio | mean steps | s/run | med iter | degraded |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for arm, t in d["table"].items():
            if not isinstance(t, dict):
                continue
            print(f"| {arm} | {t['reps']} | {t['within_2x']:.2f} | {t['zeros']:.2f} | {t['median']:.3g} | {t['mean']:.3g} | "
                  f"{t['sd_log']:.3f} | {t.get('sd_ratio', 1):.2f} | {t['mean_steps']:.3g} | {t['seconds_per_run']:.0f} | "
                  f"{t['median_iterations']:.0f} | {t.get('degraded', '-')} |")
        if "plain_mc_steps_for_exact_accuracy" in d["table"]:
            print(f"plain MC steps for the exact arm's accuracy: {d['table']['plain_mc_steps_for_exact_accuracy']:.3g}")


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    cmd = argv[0]
    if cmd == "scan":
        scan(int(argv[1]))
    elif cmd == "select":
        select()
    elif cmd == "candidate":
        candidate_ams(int(argv[1]), int(argv[2]))
    elif cmd == "refine":
        refine(int(argv[1]))
    elif cmd == "expand":
        expand(int(argv[1]))
    elif cmd == "verify":
        verify(int(argv[1]))
    elif cmd == "ams":
        ams_task(int(argv[1]))
    elif cmd == "report":
        _print(report())
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
