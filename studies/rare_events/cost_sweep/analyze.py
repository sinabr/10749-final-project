"""Break-even step cost Δ* and query count Q* of the cost comparison on the 16-site chain (Section 4.6).

Reads the bootstrap draws written by ``draws.py``. With W the measured wall time (training and tuning included)
and N the number of simulator steps, an arm costs W + N Δ when each step costs Δ more.
Δ* = (W_full - W_arm) / (N_arm - N_full) is where the learned arm (full) catches up with arm.
Q* = (W_full - W_arm) / (s_arm - s_full) is the number of extra new-setting queries needed, with s the
measured cost per query. Intervals are 5% and 95% quantiles over 2,000 draws. A draw with no crossover
gives +inf.

Usage (from the repository root):
  python -m studies.rare_events.cost_sweep.analyze <draws.json> <out_dir> [reuse_draws.json [report.json]]
      -> <out_dir>/cost_break_even.json, wall_vs_step_cost.png, wall_vs_new_queries.png
         (saved copy used by the report: results/chain_16site/cost_break_even.json)
report.json is the output of ``chain_cost_report report`` (default $RARE_EVENTS_OUT/chain_cost_report/
cost_vs_weighted_ensemble.json). Its validation of the learned arm at T085 sets the precision sensitivity.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

N_SI = 7
COMPARATORS = ("we1", "we5", "table")
REPORT = Path(os.environ.get("RARE_EVENTS_OUT", "output"))/"chain_cost_report"/"cost_vs_weighted_ensemble.json"
OFFSET_FIT_STEPS = 0.51e6 + 1.02e6          # time-offset fit steps per model, not in chain_cost_report.TRAIN_STEPS


def q90(x):
    x = np.asarray(x, float)
    return [float(np.quantile(x, 0.05)), float(np.quantile(x, 0.95))]


def frac_inf(x):
    return float(np.mean(~np.isfinite(np.asarray(x, float))))


def cross(Wf, Nf, Wa, Na):
    Wf, Nf, Wa, Na = (np.asarray(v, float) for v in (Wf, Nf, Wa, Na))
    den = Na - Nf
    num = Wf - Wa
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.where(den > 0, num/den, np.inf)
    return np.where(num <= 0, 0.0, d)        # full already cheaper at Δ = 0, so crossover 0


def get(src, key):
    return np.asarray(src[key], float)


def t085_inflation(report: dict) -> float:
    """Squared ratio of measured to projected relative RMSE of the learned arm at threshold 0.85."""
    v = report["validation"]["full|T085"]
    return (v["empirical_rel_rmse"]/v["projected_rel_rmse"])**2


def analyze(D: dict, Rz: dict | None = None, t085_inflate: float = 1.0) -> dict:
    P, B = D["point"], D["draws"]
    rate = D["calib"]["rate"]
    res = {"inputs": {"n_boot": D["n_boot"], "boot_seed": D["boot_seed"],
                      "check_full_over_we1_wall_all_ci90": D["check_full_over_we1_wall_all_ci90"],
                      "train_wall_scaled_s": D["train_wall_scaled"], "train_steps": D["train_steps"],
                      "node_ratio": D["calib"]["node_ratio"], "rates_s_per_step": rate}}

    # Step-cost sweep.
    def full_WN(src, panel, variant):
        W, N = get(src, f"{panel}|tune|full|W"), get(src, f"{panel}|tune|full|N")
        if variant == "train_unscaled":
            W = W - D["train_wall_scaled"] + D["train_wall_unscaled"]
        elif variant == "offset_steps":
            N = N + OFFSET_FIT_STEPS
        elif variant == "t085_validated":
            extra = (t085_inflate - 1)*get(src, "T085|full|Nq")
            W, N = W + extra*rate["full"], N + extra
        return W, N

    step = {}
    for panel in ("all", "no_T085"):
        for variant in ("standard", "train_unscaled", "offset_steps", "t085_validated"):
            if panel == "no_T085" and variant == "t085_validated":
                continue
            for tag in ("tune", "notune"):
                key = f"{panel}|{variant}|{tag}"
                Wp, Np = full_WN(P, panel, variant)
                Wb, Nb = full_WN(B, panel, variant)
                row, env_p, env_b = {}, [], []
                for a in COMPARATORS:
                    dp = float(cross(Wp, Np, P[f"{panel}|{tag}|{a}|W"], P[f"{panel}|{tag}|{a}|N"]))
                    db = cross(Wb, Nb, get(B, f"{panel}|{tag}|{a}|W"), get(B, f"{panel}|{tag}|{a}|N"))
                    row[a] = {"point_us": dp*1e6, "ci90_us": [v*1e6 for v in q90(db)], "frac_no_cross": frac_inf(db)}
                    env_p.append(dp)
                    env_b.append(db)
                # Full must beat every comparator, so take the largest crossover.
                eb = np.max(np.vstack(env_b), axis=0)
                row["envelope"] = {"point_us": max(env_p)*1e6, "ci90_us": [v*1e6 for v in q90(eb)],
                                   "frac_no_cross": frac_inf(eb)}
                step[key] = row
    res["step_cost"] = step

    # Query-count sweep.
    def per_q(src, arm):
        return get(src, f"SI|{arm}|W")/N_SI, get(src, f"SI|{arm}|N")/N_SI

    sf_p, nf_p = per_q(P, "full")
    sf_b, nf_b = per_q(B, "full")
    qres = {"per_new_setting_query": {}}
    for arm in ("full",) + COMPARATORS:
        sp, npp = per_q(P, arm)
        sb, _ = per_q(B, arm)
        qres["per_new_setting_query"][arm] = {"wall_s": float(sp), "wall_ci90": q90(sb), "steps": float(npp),
                                              "SI_total_wall_s": float(P[f"SI|{arm}|W"])}
    for panel in ("all", "no_T085"):
        for tag in ("tune", "notune"):
            row = {}
            for a in COMPARATORS:
                defp = float(P[f"{panel}|tune|full|W"] - P[f"{panel}|{tag}|{a}|W"])
                defb = get(B, f"{panel}|tune|full|W") - get(B, f"{panel}|{tag}|{a}|W")
                sap, _ = per_q(P, a)
                sab, _ = per_q(B, a)
                savp, savb = float(sap - sf_p), sab - sf_b
                with np.errstate(divide="ignore", invalid="ignore"):
                    qb = np.where(savb > 0, defb/savb, np.inf)
                qb = np.where(defb <= 0, 0.0, qb)
                row[a] = {"deficit_s": defp, "deficit_ci90": q90(defb), "saving_per_query_s": savp,
                          "saving_ci90": q90(savb), "Q_star": defp/savp if savp > 0 else float("inf"),
                          "Q_star_ci90": q90(qb), "frac_no_cross": frac_inf(qb)}
            qres[f"{panel}|{tag}"] = row
    # Q* as a function of Δ against we1 (point estimate).
    front = {}
    for tag in ("tune", "notune"):
        fr = []
        for d_us in (0, 1, 2, 5, 10, 13.6, 20):
            d = d_us*1e-6
            Tf = P["all|tune|full|W"] + P["all|tune|full|N"]*d
            Ta = P[f"all|{tag}|we1|W"] + P[f"all|{tag}|we1|N"]*d
            sav = (P["SI|we1|W"] + P["SI|we1|N"]*d - P["SI|full|W"] - P["SI|full|N"]*d)/N_SI
            fr.append({"delta_us": d_us, "deficit_s": Tf - Ta, "saving_per_query_s": sav,
                       "Q_star": max(0.0, (Tf - Ta)/sav)})
        front[tag] = fr
    qres["frontier_we1_all"] = front
    res["query_count"] = qres

    # Split by query type (deployment only).
    split = {}
    for fam in ("T", "SI"):
        for a in COMPARATORS:
            rp = P[f"{fam}|full|W"]/P[f"{fam}|{a}|W"]
            rb = get(B, f"{fam}|full|W")/get(B, f"{fam}|{a}|W")
            split[f"{fam}|full/{a}"] = {"point": rp, "ci90": q90(rb)}
        split[f"{fam}|wall_s"] = {a: P[f"{fam}|{a}|W"] for a in ("full",) + COMPARATORS}
        split[f"{fam}|steps"] = {a: P[f"{fam}|{a}|Nq" if fam == "T" else f"{fam}|{a}|N"]
                                 for a in ("full",) + COMPARATORS}
    dep_p = P["all|tune|full|Nq"]*rate["full"]/P["all|notune|we1|W"]
    dep_b = get(B, "all|tune|full|Nq")*rate["full"]/get(B, "all|notune|we1|W")
    split["all_deploy|full/we1"] = {"point": dep_p, "ci90": q90(dep_b)}
    res["query_type_split"] = split

    # Threshold reuse: an upper bound on the savings of the learned guide. One AMS run to a = 0.85 answers
    # all 8 thresholds with no variance penalty (the variance of reuse is not modelled).
    #   shared: c_T085 * max(1, max_q relMSE_q/0.01)  (from reuse_draws.py, same draws)
    #   maxC:   max_q C_q                              (more optimistic)
    variants = {"maxC": (P["T|full|Nq_maxreuse"], get(B, "T|full|Nq_maxreuse"))}
    if Rz is not None:
        assert Rz["n_boot"] == D["n_boot"]
        variants["shared"] = (Rz["point"]["shared"], np.asarray(Rz["draws"]["shared"], float))
        assert abs(Rz["point"]["maxC"] - P["T|full|Nq_maxreuse"]) < 1e-6*P["T|full|Nq_maxreuse"]
        assert np.allclose(Rz["draws"]["maxC"], B["T|full|Nq_maxreuse"])     # same draws
    reuse = {"rel_mse_by_threshold_point": None if Rz is None else dict(zip(Rz["thresholds"],
                                                                         Rz["point"]["rel_mse_mean_over_models"]))}
    for vname, (nq_p, nq_b) in variants.items():
        def reuse_WN(src, nq):
            saved = get(src, "T|full|Nq") - nq
            return get(src, "all|tune|full|W") - saved*rate["full"], get(src, "all|tune|full|N") - saved
        Wr_p, Nr_p = (float(v) for v in reuse_WN(P, nq_p))
        Wr_b, Nr_b = reuse_WN(B, nq_b)
        v = {"T_full_wall_s": float(nq_p*rate["full"]), "T_full_steps": float(nq_p),
             "T_full/we1": {"point": float(nq_p*rate["full"]/P["T|we1|W"]),
                            "ci90": q90(nq_b*rate["full"]/get(B, "T|we1|W"))},
             "deploy_all_full/we1": {"point": float((P["all|tune|full|Nq"] - P["T|full|Nq"] + nq_p)*rate["full"]
                                                    / P["all|notune|we1|W"]),
                                     "ci90": q90((get(B, "all|tune|full|Nq") - get(B, "T|full|Nq") + nq_b)
                                                 * rate["full"]/get(B, "all|notune|we1|W"))}}
        sav_p = float((P["SI|we1|W"] - P["SI|full|W"])/N_SI)
        sav_b = (get(B, "SI|we1|W") - get(B, "SI|full|W"))/N_SI
        for tag in ("tune", "notune"):
            Wa_p, Na_p = P[f"all|{tag}|we1|W"], P[f"all|{tag}|we1|N"]
            Wa_b, Na_b = get(B, f"all|{tag}|we1|W"), get(B, f"all|{tag}|we1|N")
            defb = Wr_b - Wa_b
            with np.errstate(divide="ignore", invalid="ignore"):
                qb = np.where(defb <= 0, 0.0, np.where(sav_b > 0, defb/sav_b, np.inf))
            db = cross(Wr_b, Nr_b, Wa_b, Na_b)
            v[f"all|{tag}"] = {"full_total_wall_s": Wr_p, "ratio_full/we1": {"point": Wr_p/Wa_p,
                                                                              "ci90": q90(Wr_b/Wa_b)},
                               "deficit_s": Wr_p - Wa_p,
                               "Q_star": max(0.0, (Wr_p - Wa_p)/sav_p), "Q_star_ci90": q90(qb),
                               "delta_star_us": float(cross(Wr_p, Nr_p, Wa_p, Na_p))*1e6,
                               "delta_star_ci90_us": [x*1e6 for x in q90(db)]}
        reuse[vname] = v
    res["threshold_reuse_upper_bound"] = reuse

    # Δ* as multiples of the measured per-step costs.
    d1 = step["all|standard|tune"]["we1"]["point_us"]*1e-6
    d2 = step["all|standard|notune"]["we1"]["point_us"]*1e-6
    res["context"] = {f"delta_star_{t}_over_{k}": d/rate[k] for t, d in (("tune", d1), ("notune", d2))
                      for k in ("we1", "mc", "full")}
    res["context"]["t085_inflation_factor"] = t085_inflate
    return res


# Figures.
OKABE = {"full": "#2a78d6", "we1": "#eb6834", "table": "#1baf7a", "we5": "#6b6a66"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e0"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=INK2, labelsize=9, width=0.8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def fig_delta(D, res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    P, B = D["point"], D["draws"]
    x = np.linspace(0, 40e-6, 401)
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=200)
    _style(ax)
    series = [("full", "tune", "Learned score + AMS (training charged)", "-", 2.2),
              ("we1", "tune", "WE (t, mean, domain mass), tuning charged", "-", 2.0),
              ("we1", "notune", "WE, tuning already paid", "--", 2.0),
              ("we5", "tune", "WE at 5e7 budget (check), tuning charged", ":", 1.4),
              ("table", "tune", "Restart-table AMS, tuning charged", "-", 1.4)]
    for arm, tag, lab, ls, lw in series:
        Wp, Np = P[f"all|{tag}|{arm}|W"], P[f"all|{tag}|{arm}|N"]
        Wb, Nb = get(B, f"all|{tag}|{arm}|W"), get(B, f"all|{tag}|{arm}|N")
        if arm in ("full", "we1"):
            Y = (Wb[:, None] + Nb[:, None]*x[None, :])/3600
            ax.fill_between(x*1e6, np.quantile(Y, .05, 0), np.quantile(Y, .95, 0), color=OKABE[arm],
                            alpha=0.16 if tag == "tune" else 0.10, linewidth=0)
        ax.plot(x*1e6, (Wp + Np*x)/3600, color=OKABE[arm], ls=ls, lw=lw, label=lab)
    ymax = (P["all|tune|we1|W"] + P["all|tune|we1|N"]*x[-1])/3600
    for tag, txt, yfrac in (("tune", "WE tuning charged", 0.17), ("notune", "WE tuning paid", 0.17)):
        r = res["step_cost"][f"all|standard|{tag}"]["we1"]
        lo, hi = r["ci90_us"]
        ax.axvspan(lo, hi, color=INK2, alpha=0.08, linewidth=0)
        ax.axvline(r["point_us"], color=INK2, lw=0.9, ls="-" if tag == "tune" else "--")
        ax.text(r["point_us"] + 0.4, ymax*yfrac,
                f"Δ* = {r['point_us']:.1f} μs\n{txt}\n90% [{lo:.1f}, {hi:.1f}]",
                fontsize=8.5, color=INK, va="top")
    ax.set_xlim(0, 40)
    ax.set_ylim(0, ymax*1.02)
    ax.set_xlabel("Δ: added cost per simulator transition (μs)", color=INK, fontsize=10)
    ax.set_ylabel("Total single-core wall time, 15 queries (h)", color=INK, fontsize=10)
    ax.set_title("Chain workload: total wall time to 10% relative RMSE vs simulator step cost",
                 fontsize=10.5, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left", labelcolor=INK)
    fig.text(0.01, 0.008, "Projected from the measured rows: T(Δ) = measured total (all overheads kept) + transitions × Δ; "
             "both arms kept at their tuning.\nBands: 90% bootstrap (2,000 draws). "
             "Grey spans: 90% interval of Δ* against WE (1e7 budget).", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def fig_q(D, res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    P, B = D["point"], D["draws"]
    q = np.linspace(0, 250, 251)
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=200)
    _style(ax)
    series = [("full", "tune", "Learned score + AMS (training charged)", "-", 2.2),
              ("we1", "tune", "WE (t, mean, domain mass), tuning charged", "-", 2.0),
              ("we1", "notune", "WE, tuning already paid", "--", 2.0),
              ("we5", "tune", "WE at 5e7 budget (check), tuning charged", ":", 1.4)]
    for arm, tag, lab, ls, lw in series:
        Wp, sp = P[f"all|{tag}|{arm}|W"], P[f"SI|{arm}|W"]/N_SI
        Wb, sb = get(B, f"all|{tag}|{arm}|W"), get(B, f"SI|{arm}|W")/N_SI
        if arm in ("full", "we1"):
            Y = (Wb[:, None] + sb[:, None]*q[None, :])/3600
            ax.fill_between(q, np.quantile(Y, .05, 0), np.quantile(Y, .95, 0), color=OKABE[arm],
                            alpha=0.16 if tag == "tune" else 0.10, linewidth=0)
        ax.plot(q, (Wp + sp*q)/3600, color=OKABE[arm], ls=ls, lw=lw, label=lab)
    ymax = (P["all|tune|we1|W"] + P["SI|we1|W"]/N_SI*q[-1])/3600
    for tag, txt, yfrac in (("tune", "tuning charged", 0.30), ("notune", "tuning paid", 0.16)):
        r = res["query_count"][f"all|{tag}"]["we1"]
        lo, hi = r["Q_star_ci90"]
        ax.axvspan(lo, min(hi, 250), color=INK2, alpha=0.08, linewidth=0)
        ax.axvline(r["Q_star"], color=INK2, lw=0.9, ls="-" if tag == "tune" else "--")
        hi_txt = f"{hi:.0f}" if np.isfinite(hi) else "∞"
        ax.text(r["Q_star"] + 2, ymax*yfrac, f"Q* = {r['Q_star']:.0f} ({txt})\n90% [{lo:.0f}, {hi_txt}]",
                fontsize=8.5, color=INK, va="top")
    ax.set_xlim(0, 250)
    ax.set_ylim(0, ymax*1.05)
    ax.set_xlabel("Q: additional queries on new settings (new schedule or initial state)", color=INK, fontsize=10)
    ax.set_ylabel("Cumulative single-core wall time (h)", color=INK, fontsize=10)
    ax.set_title("Chain workload extended by new-setting queries (current chain step cost, Δ = 0)",
                 fontsize=10.5, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left", labelcolor=INK)
    pq = res["query_count"]["per_new_setting_query"]
    fig.text(0.01, 0.008, "Projected: each added query costs the arm's measured mean S/I deployment cost "
             f"(learned {pq['full']['wall_s']:.0f} s, WE {pq['we1']['wall_s']:.0f} s per query);\n"
             "assumes this marginal saving persists. Bands: 90% bootstrap (2,000 draws). "
             "Grey spans: 90% interval of Q* against WE (1e7 budget).", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def main(argv):
    D = json.loads(Path(argv[0]).read_text())
    out = Path(argv[1])
    out.mkdir(parents=True, exist_ok=True)
    Rz = json.loads(Path(argv[2]).read_text()) if len(argv) > 2 else None
    report = Path(argv[3]) if len(argv) > 3 else REPORT
    res = analyze(D, Rz, t085_inflation(json.loads(report.read_text())))
    (out/"cost_break_even.json").write_text(json.dumps(res, indent=1))
    fig_delta(D, res, out/"wall_vs_step_cost.png")
    fig_q(D, res, out/"wall_vs_new_queries.png")
    s = res["step_cost"]
    for k in ("all|standard|tune", "all|standard|notune"):
        print(k, {a: (round(v["point_us"], 2), [round(x, 2) for x in v["ci90_us"]], v["frac_no_cross"])
                  for a, v in s[k].items()})
    for k in ("all|tune", "all|notune"):
        print("Q", k, {a: (round(v["Q_star"], 1), [round(x, 1) for x in v["Q_star_ci90"]])
                       for a, v in res["query_count"][k].items()})
    print("split", json.dumps(res["query_type_split"], default=float))
    print("reuse", json.dumps(res["threshold_reuse_upper_bound"], default=float))


if __name__ == "__main__":
    main(sys.argv[1:])
