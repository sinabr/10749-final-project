"""Per-draw cost components for the break-even analysis (analysis only, no simulation). Supports Section 4.6 of the report.

For the point estimate and each bootstrap draw of ``chain_cost_report.draw`` (same resampling and seed), record per arm
the wall time W (s) and the simulator transitions N on a panel, both including training and tuning, with the
weighted-ensemble tuning charged and not charged. Also record the deployment cost per new setting and the learned
arm's T085 query steps. The sweep itself is in ``analyze.py``.

Usage (from the repository root, RARE_EVENTS_OUT set to the output root holding the workload rows):
  python -m studies.rare_events.cost_sweep.draws $RARE_EVENTS_OUT/chain_cost_baselines/calib <draws.json> [n_boot]
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

from studies.rare_events import chain_cost_report as R
from studies.rare_events import chain_cost_baselines as W

ARMS = ("full", "we1", "we5", "table")
PANELS = {"all": R.PANELS["all"], "no_T085": R.PANELS["no_T085"]}
SI = list(W.SI)


def components(data, fits, ref, cal, ms=None, idx=None, pdraw=None) -> dict:
    out = {}
    for arm in ARMS:
        kw = dict(ms=None if ms is None else ms[arm], idx=idx, pdraw=pdraw)
        for pname, panel in PANELS.items():
            for tun in (True, False):
                if arm == "full" and not tun:
                    continue                      # tuning flag does not touch the learned arm
                t = R.arm_total(arm, panel, data, fits, ref, cal, tuning=tun, **kw)
                tag = "tune" if tun else "notune"
                out[f"{pname}|{tag}|{arm}|W"] = t["wall"]
                out[f"{pname}|{tag}|{arm}|N"] = t["steps"]
                out[f"{pname}|{tag}|{arm}|Nq"] = t["query_steps"]
        # per-new-setting deployment cost on the 7 S/I settings (fits included, training and tuning excluded)
        t = R.arm_total(arm, SI, data, fits, ref, cal, tuning=False, **kw)
        if arm in W.LEARNED:
            out[f"SI|{arm}|W"] = t["query_steps"]*cal["rate"][arm]
            out[f"SI|{arm}|N"] = t["query_steps"]
        else:
            out[f"SI|{arm}|W"] = t["wall"]
            out[f"SI|{arm}|N"] = t["steps"]
    t = R.arm_total("full", ["T085"], data, fits, ref, cal, ms=None if ms is None else ms["full"], idx=idx,
                    pdraw=pdraw)
    out["T085|full|Nq"] = t["query_steps"]
    # family-T deployment without training or tuning. WE: max over thresholds (one harvest). AMS: sum over thresholds.
    for arm in ARMS:
        t = R.arm_total(arm, T, data, fits, ref, cal, tuning=False, ms=None if ms is None else ms[arm], idx=idx,
                        pdraw=pdraw)
        out[f"T|{arm}|Nq"] = t["query_steps"]
        out[f"T|{arm}|W"] = t["query_steps"]*cal["rate"][arm] if arm in W.LEARNED else t["wall"]
    # optimistic case for the learned guide (an upper bound on its savings): one learned AMS run per model answers
    # all 8 thresholds at the cost of its most expensive threshold (mean over drawn models of max_q C_qm), with no
    # variance penalty
    out["T|full|Nq_maxreuse"] = learned_T_max(data, ref, ms, idx, pdraw)
    return out


T = [q for q in W.PANEL if q.startswith("T")]


def learned_T_max(data, ref, ms, idx, pdraw, arm="full") -> float:
    mlist = list(R.models(arm)) if ms is None else ms[arm]
    vals = []
    for j, m in enumerate(mlist):
        best = 0.0
        for q in T:
            u = data[(arm, q, m)]
            if idx is not None:
                ii = idx[(arm, q, j)]
                u = {k: (v[ii] if isinstance(v, np.ndarray) else v) for k, v in u.items()}
            p = (pdraw or {}).get(q, ref[q]["p"])
            best = max(best, R.cell(u, p, arm)["C"])
        vals.append(best)
    return float(np.mean(vals))


def main(argv):
    calib, out_path = argv[0], argv[1]
    n_boot = int(argv[2]) if len(argv) > 2 else R.N_BOOT
    t0 = time.time()
    cal = R.load_calib(calib)
    ref_all = R.references()
    assert not ref_all["incomplete"], ref_all["incomplete"]
    ref = ref_all["p"]
    data, fits, missing = R.collect()
    assert not missing, missing[:5]
    point = components(data, fits, ref, cal)
    # consistency check: full/we1 wall ratio, all panel, same draws as the bootstrap of chain_cost_report
    rng = np.random.default_rng(R.BOOT_SEED)
    draws = {k: [] for k in point}
    for _ in range(n_boot):
        ms, idx, pdraw = R.draw(data, ref, rng)
        c = components(data, fits, ref, cal, ms=ms, idx=idx, pdraw=pdraw)
        for k, v in c.items():
            draws[k].append(v)
    ratio = np.array(draws["all|tune|full|W"])/np.array(draws["all|tune|we1|W"])
    out = {"calib": {"rate": cal["rate"], "node_ratio": cal["node_ratio"], "host": cal["host"]},
           "train_wall_scaled": float(np.mean(list(R.TRAIN_WALL.values())))*cal["node_ratio"],
           "train_wall_unscaled": float(np.mean(list(R.TRAIN_WALL.values()))),
           "train_steps": R.TRAIN_STEPS, "n_boot": n_boot, "boot_seed": R.BOOT_SEED,
           "check_full_over_we1_wall_all_ci90": np.quantile(ratio, [0.05, 0.95]).tolist(),
           "point": point, "draws": draws, "seconds": time.time() - t0}
    with open(out_path, "w") as f:
        json.dump(out, f)
    print(json.dumps({k: out[k] for k in ("check_full_over_we1_wall_all_ci90", "n_boot", "seconds")}))
    print(json.dumps({k: f"{v:.5g}" for k, v in point.items()}))


if __name__ == "__main__":
    main(sys.argv[1:])
