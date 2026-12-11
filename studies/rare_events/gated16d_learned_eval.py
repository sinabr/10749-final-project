"""16-dimensional gated diffusion: AMS evaluation of the learned models (report Section 4.5).

Two batches, each with its own stream key, use AMS with n = 200 and 5% removed per step. Seeds 0-2 get 50 runs per
guide and variant (control-learning models with time offset ``lv2c``, ``lv2proj``, polished models ``polish`` and the
guides exact, proj, gated, kickfc, dforecast). Seeds 10-15 get 200 runs per guide (polish, lv2c, exact).

A guide is degraded when its sd of log(p_hat / p) is at least twice the exact guide's or its within-2x fraction is
at least 0.15 lower (``gated16d_eval.degraded``). A model whose training stalled or failed counts as degraded.

``python -m studies.rare_events.gated16d_learned_eval {eval first|main <t>, report}``. Each evaluation task runs
its share of 10-run items (``items[t::20]``) on WORKERS processes. Rows: $RARE_EVENTS_OUT/gated16d/lv2/eval/<batch>/.
``report`` writes $RARE_EVENTS_OUT/gated16d/learned.json. The copy used in the report is
results/gated_diffusion_16d/learned.json.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np

from . import gated16d as H
from . import gated16d_eval as E
from . import gated16d_control_learning as L
from . import gated16d_control_energy as V
from . import gated16d_polishing as P
from . import gated16d_reference as tr
from studies.rare_events.common import SEED_KEYS

KEYS = {"first": SEED_KEYS["gated16d_learned_first"], "main": SEED_KEYS["gated16d_learned_main"]}
REPS = {"first": 50, "main": 200}
BLOCK, TASKS, WORKERS = 10, 20, int(os.environ.get("GATED16D_WORKERS", "4"))
FIRST_SCORES = ("lv2c-0", "lv2c-1", "lv2c-2", "lv2proj-0", "lv2proj-1", "lv2proj-2", "polish-0", "polish-1",
                "polish-2", "exact", "proj", "gated", "kickfc", "dforecast")
MAIN_SCORES = tuple(f"{a}-{s}" for a in ("polish", "lv2c") for s in P.MAIN_SEEDS) + ("exact",)
OUT = Path(os.environ.get("RARE_EVENTS_OUT", "output"))/"gated16d"
ORACLE_SD, ORACLE_W2 = 1.3, 0.05


def gdir(rnd: str) -> Path:
    return L.out_dir()/"eval"/rnd


def model_path(variant: str, name: str) -> Path:
    arm, seed = name.split("-")
    file_arm = "lv2" if arm == "lv2c" else arm
    return L.out_dir()/"models"/f"{file_arm}-{variant}-{seed}.pkl"


def load(env, variant: str, name: str):
    if name == "exact":
        return tr.exact_score(env, H.spec(variant))
    if name in H.HAND:
        return H.hand_score(env, name)
    return P.load_model(model_path(variant, name))


def items(rnd: str, variants) -> list[dict]:
    scores = FIRST_SCORES if rnd == "first" else MAIN_SCORES
    out = [{"kind": "ams", "round": rnd, "variant": v, "score": n, "lo": lo, "hi": lo + BLOCK}
           for v in variants for n in scores for lo in range(0, REPS[rnd], BLOCK)]
    if rnd == "first":
        out += [{"kind": "offspan", "round": rnd, "variant": v, "score": f"{a}-{s}"}
                for v in variants for a in ("lv2c", "lv2proj", "polish") for s in P.FIRST_SEEDS]
    return out


def run_item(it: dict) -> str:
    variant, name = it["variant"], it["score"]
    env = H.make_env(variant)
    folder = gdir(it["round"])
    folder.mkdir(parents=True, exist_ok=True)
    if name not in ("exact",) + H.HAND and not model_path(variant, name).exists():
        E._append(folder/f"missing.jsonl", {"variant": variant, "score": name})
        return f"missing {variant} {name}"
    score = load(env, variant, name)
    if it["kind"] == "offspan":
        r = L.simulate(env, 256, H.rng("offspan", variant, name), score, keep=True)
        E._append(folder/"offspan.jsonl", {"variant": variant, "score": name, "frac_hit": float(r["hit"].mean()),
                                           "clip_frac": r["clip_frac"],
                                           **V.energy_split(variant, score, r["X"], 0.1)})
        return f"offspan {variant} {name}"
    path = folder/f"{variant}_{name}.b{it['lo']}.jsonl"
    done = {r["rep"] for r in E._rows(path)}
    for rep in range(it["lo"], it["hi"]):
        if rep in done:
            continue
        r = H.ams(env, E.AMS["n"], score, H.rng(KEYS[it["round"]], variant, rep), kill=E.AMS["kill"])
        E._append(path, {"variant": variant, "score": name, "rep": rep, "value": r.value, "steps": r.steps,
                         "seconds": r.seconds, "iterations": r.iterations})
    return f"ams {variant} {name} {it['lo']}"


def evaluate(rnd: str, task: int) -> None:
    mine = items(rnd, H.VARIANTS)[task::TASKS]
    with mp.get_context("spawn").Pool(WORKERS) as pool:
        for msg in pool.imap_unordered(run_item, mine):
            print(msg, flush=True)


# Reading

def score_rows(rnd: str, variant: str, name: str) -> list[dict]:
    rows = {}
    for f in sorted(gdir(rnd).glob(f"{variant}_{name}.b*.jsonl")):
        for r in E._rows(f):
            rows.setdefault(r["rep"], r)
    return [rows[k] for k in sorted(rows)]


def _train_final(arm: str, variant: str, seed: int) -> dict | None:
    file_arm = "lv2" if arm == "lv2c" else arm
    path = L.out_dir()/"train"/f"{file_arm}-{variant}-{seed}.jsonl"
    fin = [r for r in E._rows(path) if r.get("final")]
    return fin[-1] if fin else None


def _bad(arm: str, fin: dict | None) -> bool:
    """Stalled (lv2c, lv2proj) or failed (polish) training, or none: counts as degraded."""
    if fin is None:
        return True
    if arm == "polish":
        return fin.get("status") != "done"
    return bool(fin.get("stalled", True))


def read_round(rnd: str) -> dict:
    scores = FIRST_SCORES if rnd == "first" else MAIN_SCORES
    seeds = P.FIRST_SEEDS if rnd == "first" else P.MAIN_SEEDS
    out = {}
    for variant in H.VARIANTS:
        rows = {n: score_rows(rnd, variant, n) for n in scores}
        if not rows.get("exact"):
            continue
        p = tr.reference(H.spec(variant)).p
        tab = {n: E.summarize([r["value"] for r in rs], p, [r["steps"] for r in rs], [r["seconds"] for r in rs],
                              [r["iterations"] for r in rs]) for n, rs in rows.items() if rs}
        ex = tab["exact"]
        for n, t in tab.items():
            if n == "exact":
                continue
            t.update(E.degraded(t, ex))
            t["oracle_level"] = bool(t["sd_ratio"] <= ORACLE_SD and t["within_2x"] >= ex["within_2x"] - ORACLE_W2)
            for ref in ("gated", "dforecast"):
                if ref in tab and n != ref:
                    t[f"beats_{ref}"] = bool(t["within_2x"] > tab[ref]["within_2x"] and t["sd_log"] < tab[ref]["sd_log"])
        res = {"p": p, "reps": REPS[rnd], "table": tab}
        for arm in ("lv2c", "lv2proj", "polish"):
            names = [f"{arm}-{s}" for s in seeds]
            if not any(n in scores for n in names):
                continue
            per = {}
            for n, s in zip(names, seeds):
                fin = _train_final(arm, variant, s)
                bad = _bad(arm, fin)
                t = tab.get(n)
                per[n] = {"graded": t is not None, "train_bad": bad,
                          "counts_as_degraded": bool(bad or t is None or t["degraded"]),
                          "oracle_level": bool(t is not None and not bad and t["oracle_level"])}
                if fin is not None:
                    keep = ("validated_fraction", "rollbacks", "kl_init_to_output", "no_polish", "init_eps_end",
                            "total_steps", "train_sim_steps", "eps_end", "stalled", "status", "final_ess_last5",
                            "final_frac_hit_ctrl_last5")
                    per[n]["train"] = {k: fin[k] for k in keep if k in fin}
            nd = sum(not v["counts_as_degraded"] for v in per.values())
            deg = len(per) - nd
            res[arm] = {"per_seed": per, "not_degraded": nd, "degraded": deg,
                        "oracle_level": sum(v["oracle_level"] for v in per.values())}
        if "polish" in res and "lv2c" in res:
            vals = {}
            for s in seeds:
                for arm in ("polish", "lv2c"):
                    rs = rows.get(f"{arm}-{s}") or []
                    vals[(arm, s)] = np.array([(r["value"]/p > 0.5) and (r["value"]/p < 2) for r in rs], float)
            res["polish_minus_lv2c"] = paired(vals, seeds)
        out[variant] = res
    return out


def paired(vals: dict, seeds, boots: int = 4000) -> dict | None:
    """Pooled within-2x difference polish - lv2c, cluster bootstrap: resample seeds, then runs within each model."""
    ok = [s for s in seeds if len(vals.get(("polish", s), [])) and len(vals.get(("lv2c", s), []))]
    if not ok:
        return None
    diff = float(np.mean([vals[("polish", s)].mean() - vals[("lv2c", s)].mean() for s in ok]))
    r = np.random.default_rng(20261207)
    bs = []
    for _ in range(boots):
        ss = r.choice(ok, size=len(ok), replace=True)
        d = []
        for s in ss:
            a, b = vals[("polish", s)], vals[("lv2c", s)]
            d.append(r.choice(a, len(a)).mean() - r.choice(b, len(b)).mean())
        bs.append(np.mean(d))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"diff": diff, "ci95": [float(lo), float(hi)], "seeds": [int(s) for s in ok], "helps": bool(lo > 0)}


def report() -> dict:
    out = {"first": read_round("first"), "main": read_round("main")}
    off = E._rows(gdir("first")/"offspan.jsonl")
    out["offspan"] = off
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/"learned.json").write_text(json.dumps(out, indent=1, default=float))
    for rnd in ("first", "main"):
        for variant, d in out[rnd].items():
            print(f"\n## {rnd} {variant} (p = {d['p']:.4e}, {d['reps']} runs)")
            for arm in ("lv2c", "lv2proj", "polish"):
                if arm in d:
                    a = d[arm]
                    print(f"{arm}: not degraded {a['not_degraded']}, degraded {a['degraded']}, oracle-level "
                          f"{a['oracle_level']}")
            if d.get("polish_minus_lv2c"):
                print("polish - lv2c within 2x:", json.dumps(d["polish_minus_lv2c"]))
            print("| score | within 2x | zeros | median/p | mean/p | sd log | sd ratio | degraded | oracle | beats gated | "
                  "beats dforecast | mean steps |")
            print("|---|---|---|---|---|---|---|---|---|---|---|---|")
            for n, t in d["table"].items():
                print(f"| {n} | {t['within_2x']:.2f} | {t['zeros']:.2f} | {t['median']:.3g} | {t['mean']:.3g} | "
                      f"{t['sd_log']:.3f} | {t.get('sd_ratio', 1):.2f} | {t.get('degraded', '-')} | "
                      f"{t.get('oracle_level', '-')} | {t.get('beats_gated', '-')} | {t.get('beats_dforecast', '-')} | "
                      f"{t['mean_steps']:.3g} |")
            for arm in ("lv2c", "lv2proj", "polish"):
                for n, v in d.get(arm, {}).get("per_seed", {}).items():
                    print(n, json.dumps(v, default=float))
    for r in off:
        print("offspan", r["variant"], r["score"], {k: round(r[k], 3) for k in ("off_span", "x", "u", "decoy", "other_y")
                                                     if r.get(k) is not None})
    return out


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv[0] == "eval":
        evaluate(argv[1], int(argv[2]))
    elif argv[0] == "report":
        report()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
