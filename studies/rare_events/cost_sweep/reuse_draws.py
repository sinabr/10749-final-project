"""Optimistic threshold-reuse scenario for the learned guide in the break-even analysis (Section 4.6 of the report).

Gives an upper bound on the savings from stored rows only, with no new AMS runs. One learned AMS run to the
hardest threshold a = 0.85 is assumed to answer all 8 family-T thresholds, each with the relative MSE of its
own dedicated run. Per model m:
  shared   = c_{T085,m} * max(1, max_q relMSE_{q,m} / 0.01)   (cost of the a = 0.85 run, scaled for the worst q)
  maxC     = max_q C_{q,m}                                     (more optimistic accounting)
The mean over models uses the same bootstrap draws as ``chain_cost_report``.

Usage (from the repository root, RARE_EVENTS_OUT set):
  python -m studies.rare_events.cost_sweep.reuse_draws <reuse_draws.json> [n_boot]
"""
from __future__ import annotations

import json
import sys

import numpy as np

from studies.rare_events import chain_cost_report as R
from studies.rare_events import chain_cost_baselines as W

T = [q for q in W.PANEL if q.startswith("T")]


def reuse(data, ref, ms=None, idx=None, pdraw=None, arm="full") -> dict:
    mlist = list(R.models(arm)) if ms is None else ms[arm]
    shared, maxc, rels = [], [], []
    for j, m in enumerate(mlist):
        C, rel, c = {}, {}, {}
        for q in T:
            u = data[(arm, q, m)]
            if idx is not None:
                ii = idx[(arm, q, j)]
                u = {k: (v[ii] if isinstance(v, np.ndarray) else v) for k, v in u.items()}
            p = (pdraw or {}).get(q, ref[q]["p"])
            x = R.cell(u, p, arm)
            C[q], rel[q], c[q] = x["C"], x["rel_mse"], x["unit_steps"]
        shared.append(c["T085"]*max(1.0, max(rel.values())/0.01))
        maxc.append(max(C.values()))
        rels.append([rel[q] for q in T])
    return {"shared": float(np.mean(shared)), "maxC": float(np.mean(maxc)),
            "rel_mse_mean_over_models": np.mean(rels, axis=0).tolist()}


def main(argv):
    out_path = argv[0]
    n_boot = int(argv[1]) if len(argv) > 1 else R.N_BOOT
    ref = R.references()["p"]
    data, fits, missing = R.collect()
    assert not missing
    point = reuse(data, ref)
    rng = np.random.default_rng(R.BOOT_SEED)
    draws = {"shared": [], "maxC": []}
    for _ in range(n_boot):
        ms, idx, pdraw = R.draw(data, ref, rng)
        r = reuse(data, ref, ms, idx, pdraw)
        draws["shared"].append(r["shared"])
        draws["maxC"].append(r["maxC"])
    json.dump({"thresholds": T, "point": point, "draws": draws, "n_boot": n_boot}, open(out_path, "w"))
    print(json.dumps(point))


if __name__ == "__main__":
    main(sys.argv[1:])
