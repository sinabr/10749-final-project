"""Print the main numbers quoted in the report text, computed from the saved summaries in ``results/``.

    python studies/rare_events/report_numbers.py

Every value is read or computed from a file under ``results/``. Nothing is typed in by hand. The printed label
names the report section that quotes each number.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[2]/"results"


def _load(rel: str) -> dict:
    return json.loads((RESULTS/rel).read_text())


# training variants as named in the results files -> names used in the report
ARM_LABELS = {"self": "plain training", "plain": "plain training", "balanced": "site reweighting",
              "kbal": "cluster reweighting", "phase": "phase reweighting", "feat": "phase as input"}


def _show(label: str, value) -> None:
    print(f"  {label}: {value}")


def gain() -> None:
    print("Section 4.1 (Figure 1), results/switch/headroom.json")
    h = _load("switch/headroom.json")
    t = h["r1"]["cells"]["timed/ffs"]
    _show("switch, best hand-built guide (timed, fixed levels), gain over plain MC", f"{t['gain_over_mc']:.1f}")
    for sysid, name in (("r1", "switch"), ("r2l", "antibiotic system")):
        r = h[sysid]["headroom"]["timed"]
        lo, hi = r["ratio_ci95"]
        _show(f"{name}, exact guide over best hand-built guide", f"{r['ratio']:.2f} (95% CI {lo:.2f} to {hi:.2f})")


def guide_errors() -> None:
    print("Sections 4.2 and 4.3, results/switch/guide_errors.json")
    g = _load("switch/guide_errors.json")
    s = g["summary"]
    _show("Spearman(predicted, measured variance), 18 guides", f"{s['spearman(predicted, measured)']:.2f}")
    sc = g["scores"]
    adv, orc = sc["adv:12.0"], sc["oracle"]
    _show("exact guide raised 1.6e5-fold before the pulse: variance / exact guide's",
          f"{adv['measured_ratio']/orc['measured_ratio']:.1f}")
    _show("  share of zero estimates", f"{adv['zeros']:.3f}")


def rare_region() -> None:
    print("Section 4.3 (Figure 3), results/switch/rare_region_edit.json")
    e = _load("switch/rare_region_edit.json")
    d = {k: v for k, v in e["damage"]["target"].items() if isinstance(v, dict)}
    none = sum(v["none"] for v in d.values())/len(d)
    edit = sum(v["edit"] for v in d.values())/len(d)
    _show("share within 2x, mean over the exact guide and 4 site-reweighted networks, unchanged -> lowered",
          f"{none:.3f} -> {edit:.3f}")


def ablation() -> None:
    print("Section 4.4 (Table 1), results/switch/reweighting_ablation.json, "
          "results/gated_diffusion/reweighting_ablation_{base,preload}.json")
    a = _load("switch/reweighting_ablation.json")
    for arm, row in a["table"].items():
        other = ", ".join(f"{row['within_2x_by_seed'][str(s)]:.2f}" for s in row["pooled_other"]["seeds"])
        _show(f"switch, {ARM_LABELS[arm]}: within 2x, pooled poor seeds / other seeds",
              f"{row['pooled_poor']['within_2x']:.3f} / {other}")
    for v in ("base", "preload"):
        g = _load(f"gated_diffusion/reweighting_ablation_{v}.json")
        for arm, row in g["pooled_by_arm"].items():
            _show(f"gated diffusion ({v}), {ARM_LABELS[arm]}: within 2x pooled, degraded models of 3",
                  f"{row['within_2x']:.3f}, {g['degraded_count'][arm]}")


def overlap() -> None:
    print("Section 4.3 (Figure 4), results/gated_diffusion/overlap_{base,preload}.json and reweighting_ablation_*.json")
    ok = tot = 0
    for v in ("base", "preload"):
        d = _load(f"gated_diffusion/overlap_{v}.json")
        n = len(d["models"])
        ok, tot = ok + round(d["overlap_accuracy"]*n), tot + n
    _show("overlap prediction agrees with degraded, plain and cluster-reweighted models of rounds 0-2", f"{ok} of {tot}")
    ok = tot = 0
    for v in ("base", "preload"):
        table = _load(f"gated_diffusion/reweighting_ablation_{v}.json")["table"]
        for name, m in table.items():
            if name.split("-")[0] in ("phase", "feat"):   # models trained for the ablation (Figure 4 squares)
                ok, tot = ok + ((m["overlap"] >= 0.05) == bool(m["degraded"])), tot + 1
    _show("overlap >= 0.05 agrees with degraded, phase-reweighted and phase-input models", f"{ok} of {tot}")


def label_free() -> None:
    print("Section 4.5 (Figure 5), results/gated_diffusion/label_free/ and results/mueller_brown/")
    m = _load("mueller_brown/reproduction_summary.json")["settings"]
    ok = tot = 0
    for name, d in m.items():
        if "-ln01-" not in name or not d.get("target"):
            continue
        for k in ("rmse_b", "rmse_r", "lrmse_b", "lrmse_r"):
            tot += 1
            ok += abs(math.log(d["best_by_test_loss"][k]/d["target"][k])) <= math.log(2)
    _show("Mueller-Brown: reported accuracy values reproduced within 2x", f"{ok} of {tot}")
    for v in ("base", "preload"):
        c = _load(f"gated_diffusion/label_free/control_learning_{v}.json")
        _show(f"control learning ({v}): pooled within 2x, degraded models",
              f"{c['pooled_within_2x']:.3f}, {c['n_degraded']} of {c['n_models_graded']}")
    p = _load("gated_diffusion/label_free/polishing.json")
    for v, d in p["variants"].items():
        p1 = d["arms"]["p1"]["per_seed"]
        exact = sum(s["oracle_level"] for s in p1.values())
        diff = d["p1_minus_p0"]
        n_up = sum(x > 0 for x in diff["per_seed"].values())
        n = len(diff["per_seed"])
        sign_p = 2*sum(math.comb(n, k) for k in range(n_up, n + 1))/2**n
        _show(f"polishing ({v}): degraded, as good as exact guide, gain in pooled within 2x, sign-test p",
              f"{d['arms']['p1']['n_degraded']}, {exact} of {len(p1)}, {diff['diff']:+.3f}, {min(sign_p, 1.0):.3f}")


def cost() -> None:
    print("Section 4.6, results/switch/cost.json and results/chain_16site/")
    ledger = _load("switch/cost.json")
    c = ledger["methods"]
    _show("switch, projected sampling seconds to 10% relative error: exact guide (AMS) / best hand-built guide (fixed levels)",
          f"{c['oracle AMS']['query_seconds']:.0f} / {c['timed FFS']['query_seconds']:.0f}")
    _show("switch, seconds for one direct solve of the backward equation",
          f"{ledger['fsp_reference']['backward_seconds_r1']:.1f}")
    for k, v in c.items():
        if k.startswith("plain training"):
            _show(f"switch, {k}: query seconds, training seconds, break-even queries against the best hand-built guide",
                  f"{v['query_seconds']:.0f}, {v['train_total_seconds']:.0f}, {v['break_even_queries_seconds']:.2f}")
    e = _load("chain_16site/cost_vs_weighted_ensemble.json")
    ci = e["bootstrap"]["ci90"]
    w_lo, w_hi = ci["all|wall|full/we1"]
    s_lo, s_hi = ci["all|steps|full/we1"]
    _show("chain, accurate queries (learned guide, weighted ensemble)",
          f"{e['accurate_queries']['full']}, {e['accurate_queries']['we1']} of 15")
    _show("chain, wall time learned / weighted ensemble, 90% CI", f"{w_lo:.1f} to {w_hi:.1f}")
    _show("chain, fewer simulation steps for the learned guide, 90% CI", f"{1/s_hi:.1f} to {1/s_lo:.1f}")
    b = _load("chain_16site/cost_break_even.json")
    share = b["inputs"]["train_wall_scaled_s"]/e["totals"]["all"]["full"]["wall"]
    _show("chain, training share of the learned guide's time", f"{share:.2f}")
    _show("chain, added seconds per simulation step at break-even", f"{b['step_cost']['all|standard|tune']['we1']['point_us']*1e-6:.2g}")
    _show("chain, break-even number of further queries", f"{b['query_count']['all|tune']['we1']['Q_star']:.0f}")


if __name__ == "__main__":
    for f in (gain, guide_errors, rare_region, ablation, overlap, label_free, cost):
        f()
