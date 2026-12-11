"""Training and sampling cost on the genetic switch (Section 4.6), training included.

Cost of one query to 10% relative error: K = relMSE/0.01 independent runs, each costing the mean reactions and
seconds per run. Learned guides (plain training, round 3) add a one-time training cost. Break-even number of queries
against the best hand-built guide = training / (per-query saving). The measured FSP solve times are constants below.
Inputs: the ``headroom`` main runs and analysis, and the ``plain-train`` and ``plain`` stages of ``switch_learned``.

    python -m studies.rare_events.switch_cost

writes $RARE_EVENTS_OUT/switch_cost.json. The saved copy used by the report is results/switch/cost.json.
"""
from __future__ import annotations

import glob
import json

import numpy as np

from .common import OUT as OUT_ROOT

TARGET = 0.01  # relative MSE (10% relative error)


def _rows(pattern: str) -> list[dict]:
    return [json.loads(l) for p in sorted(glob.glob(str(pattern))) for l in open(p)]


def _stats(rows: list[dict], truth: float, rng) -> dict:
    v = np.array([r["value"] for r in rows])/truth
    rx = np.array([r["reactions"] for r in rows], dtype=float)
    sec = np.array([r["seconds"] for r in rows], dtype=float)
    rel = float(np.mean((v - 1)**2))
    boots = [np.mean((v[i] - 1)**2) for i in (rng.integers(0, len(v), len(v)) for _ in range(2000))]
    k = rel/TARGET
    return {"runs": len(v), "mean_over_p": float(v.mean()), "zeros": float(np.mean(v == 0)),
            "within_2x": float(np.mean((v > .5) & (v < 2))), "rel_mse": rel,
            "rel_mse_ci90": [float(np.quantile(boots, .05)), float(np.quantile(boots, .95))],
            "reactions_per_run": float(rx.mean()), "seconds_per_run": float(sec.mean()),
            "query_reactions": float(k*rx.mean()), "query_seconds": float(k*sec.mean())}


def ledger() -> dict:
    from . import headroom as headroom
    rng = np.random.default_rng(0)
    main = [r for r in _rows(headroom.OUT/"main"/"*.jsonl") if r["system"] == "r1"]
    plain_rows = _rows(OUT_ROOT/"switch_learned"/"plain"/"*.jsonl")
    train_rows = _rows(OUT_ROOT/"switch_learned"/"plain-train"/"*.jsonl")
    truth = plain_rows[0]["truth"]
    out = {"truth": truth, "target_rel_mse": TARGET, "methods": {}}
    # Hand-built and exact guides use the floored relative error of ``headroom``. The raw relMSE of a mostly-zero
    # estimator saturates near 1 and would understate its cost.
    h0 = json.loads((headroom.OUT/"analysis.json").read_text())["r1"]["cells"]
    for score in ("hand", "linear", "timed", "oracle"):
        for est in ("ams", "ffs"):
            rs = [r for r in main if r["score"] == score and r["estimator"] == est]
            if not rs:
                continue
            st = _stats(rs, truth, rng)
            c = h0[f"{score}/{est}"]
            floored = c["efficiency"]/c["mean_reactions"]
            # seconds use the same floored relative error as reactions
            st.update(rel_mse_floored=floored, query_reactions=c["cost_to_10pct"],
                      query_seconds=floored*st["seconds_per_run"]/TARGET)
            out["methods"][f"{score} {est.upper()}"] = st
    hand_best = min((v for k, v in out["methods"].items() if not k.startswith("oracle")),
                    key=lambda v: v["query_reactions"])
    out["best_hand"] = next(k for k, v in out["methods"].items() if v is hand_best)
    for seed in range(3):
        # per-round training records of this seed (rounds 0 to 3 lead to the round-3 model)
        recs = [r for r in train_rows if r["seed"] == seed and r["round"] <= 3]
        rs = [r for r in plain_rows if r["seed"] == seed and r["round"] == 3]
        if not rs or not recs:
            continue
        st = _stats(rs, truth, rng)
        train_rx = float(sum(r["harvest_reactions"] for r in recs))
        train_s = float(sum(r["train_seconds"] for r in recs))
        # Harvest wall time was not recorded. Estimate it from seconds per reaction in this guide's AMS runs.
        sec_per_rx = st["seconds_per_run"]/st["reactions_per_run"]
        harvest_s = train_rx*sec_per_rx
        st.update(train_reactions=train_rx, train_fit_seconds=train_s, train_harvest_seconds_est=harvest_s,
                  train_total_seconds=train_s + harvest_s + 20.0,
                  label_note="exact labels: one FSP backward solve (about 18-20 s) reused for every round")
        for unit in ("reactions", "seconds"):
            saving = hand_best[f"query_{unit}"] - st[f"query_{unit}"]
            train = train_rx if unit == "reactions" else st["train_total_seconds"]
            st[f"break_even_queries_{unit}"] = float(train/saving) if saving > 0 else None
        out["methods"][f"plain training, round 3, seed {seed}"] = st
    # Measured wall time of the exact FSP solves on the switch (forward: p, backward: the committor).
    out["fsp_reference"] = {"forward_seconds_r1": 30.7, "backward_seconds_r1": 17.8}
    # Break-even number of protocols against the forward FSP solve = training / (FSP s - query s).
    for k, v in out["methods"].items():
        if "train_total_seconds" in v:
            gap = out["fsp_reference"]["forward_seconds_r1"] - v["query_seconds"]
            v["break_even_protocols_vs_fsp"] = float(v["train_total_seconds"]/gap) if gap > 0 else None
    return out


if __name__ == "__main__":
    res = ledger()
    (OUT_ROOT/"switch_cost.json").write_text(json.dumps(res, indent=1))
    for k, v in res["methods"].items():
        be = v.get("break_even_queries_reactions")
        print(f"{k:24s} runs={v['runs']:4d} zeros={v['zeros']:.2f} relMSE={v['rel_mse']:.3g} "
              f"query: {v['query_reactions']:.3g} rx / {v['query_seconds']:.3g} s"
              + (f" | train {v['train_reactions']:.3g} rx + {v['train_fit_seconds']:.0f} s fit;"
                 f" break-even {be if be is None else round(be, 3)} queries (rx),"
                 f" {v['break_even_queries_seconds'] if v['break_even_queries_seconds'] is None else round(v['break_even_queries_seconds'], 3)} (s)"
                 if "train_reactions" in v else ""))
    print("best hand:", res["best_hand"])
