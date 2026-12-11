"""Figures 1 to 5 of the report, drawn from the saved results in ``results/``.

fig_headroom   Figure 1. Work reduction over plain Monte Carlo on the switch and the antibiotic system (``headroom``).
fig_variance   Figure 2. Predicted against measured AMS variance, and variance against the size of a guide error
               (``switch_learned``).
fig_rare       Figure 3. Lowering the guide on the rare region, and the under-estimate of q there against accuracy
               (``rare_region_edit``, ``cluster_reweighting``).
fig_overlap    Figure 4. Overlap statistic against the share of estimates within 2x of p on the gated diffusion
               (``gated_diffusion_learned``, ``reweighting_ablation``).
fig_labelfree  Figure 5. Share within 2x per training seed for exact-label and label-free guides on the gated
               diffusion. The values are read from the per-method result summaries in results/gated_diffusion/.

Usage: python studies/rare_events/report_figures.py OUTDIR
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT/"results"
SWITCH = RESULTS/"switch"
GATED = RESULTS/"gated_diffusion"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "font.family": "serif",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})
OK, BAD = "#2a6fb0", "#d1495b"
THRESH = 0.05


def _load(path: Path) -> dict:
    return json.loads(path.read_text())


def _overlap_points():
    pts = []        # (variant, set, overlap, within_2x, degraded), set is 'rounds 0-2' or 'ablation'
    for v in ("base", "preload"):
        d = _load(GATED/f"overlap_{v}.json")
        for name, m in d["models"].items():
            pts.append((v, "rounds 0-2", m["overlap"], m["within_2x"], m["degraded"]))
        e = _load(GATED/f"reweighting_ablation_{v}.json")
        for name, m in e["table"].items():
            if name.split("-")[0] in ("phase", "feat"):   # the 12 models of the reweighting ablation
                pts.append((v, "ablation", m["overlap"], m["within_2x"], m["degraded"]))
    return pts


def fig_overlap(out: Path) -> None:
    pts = _overlap_points()
    assert len(pts) == 48, len(pts)
    fig, ax = plt.subplots(figsize=(2.9, 2.15))
    for setname, marker in (("rounds 0-2", "o"), ("ablation", "s")):
        for deg, col in ((False, OK), (True, BAD)):
            xs = [max(p[2], 1e-3) for p in pts if p[1] == setname and p[4] == deg]
            ys = [p[3] for p in pts if p[1] == setname and p[4] == deg]
            ax.scatter(xs, ys, s=16, marker=marker, facecolor=col if setname == "rounds 0-2" else "white",
                       edgecolor=col, linewidth=0.9, zorder=3,
                       label=f"{setname}, {'degraded' if deg else 'fine'}")
    ax.axvline(THRESH, color="0.3", ls="--", lw=0.8)
    ax.text(THRESH*1.08, 0.03, "threshold 0.05", fontsize=6.5, color="0.3")
    ax.set_xscale("log")
    ax.set_xlim(7e-4, 1.2)
    ax.set_ylim(0, 1.02)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("overlap (0 for the exact guide)")
    ax.set_ylabel("share within 2$\\times$ of $p$")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.1), frameon=True, framealpha=1, edgecolor="white", fontsize=6.5, handletextpad=0.2, borderaxespad=0.2)
    fig.tight_layout(pad=0.3)
    fig.savefig(out/"fig_overlap.pdf")
    plt.close(fig)


# Rows of Figure 5: (label, family, result file stem, how to read the per-seed values). Files are in
# results/gated_diffusion/ (exact labels) and results/gated_diffusion/label_free/, one per variant.
LABELFREE_ROWS = [
    ("plain training", "exact labels", "reweighting_ablation", "table", "plain-{s}", (0, 1, 2)),
    ("phase reweighting", "exact labels", "reweighting_ablation", "table", "phase-{s}", (0, 1, 2)),
    ("Itô residual (Pigeon et al. data)", "label-free", "label_free/ito_residual", "table", "pigeon-{s}", (0, 1, 2)),
    ("Itô residual", "label-free", "label_free/ito_residual", "table", "itoplain-{s}", (0, 1, 2)),
    ("Itô residual + restarts", "label-free", "label_free/ito_restarts", "table", "anchor-{s}", (0, 1, 2)),
    ("Itô residual, short segments", "label-free", "label_free/ito_short_segments", "table", "short_eps8-{s}",
     (0, 1, 2)),
    ("Bellman targets", "label-free", "label_free/bellman", "table", "btd-{s}-r1", (0, 1, 2)),
    ("control learning", "label-free", "label_free/control_learning", "ams", "lv2-{s}", (0, 1, 2, 3, 4, 5)),
    ("control learning + polishing", "label-free", "label_free/polishing", None, "p1-{s}", (10, 11, 12, 13, 14, 15)),
]


def labelfree_values() -> list[tuple]:
    """(label, family, base seeds, base exact, preload seeds, preload exact) for each row of Figure 5."""
    rows = []
    for label, family, stem, section, pattern, seeds in LABELFREE_ROWS:
        vals = []
        for v in ("base", "preload"):
            if section is None:                       # polishing: one file with both variants
                d = _load(GATED/f"{stem}.json")["variants"][v]
                per = d["arms"]["p1"]["per_seed"]
                vals += [[per[pattern.format(s=s)]["within_2x"] for s in seeds], d["oracle"]["within_2x"]]
            else:
                d = _load(GATED/f"{stem}_{v}.json")
                exact = d[section]["oracle"]["within_2x"] if "oracle" in d[section] else d["oracle"]["within_2x"]
                vals += [[d[section][pattern.format(s=s)]["within_2x"] for s in seeds], exact]
        rows.append((label, family, *vals))
    return rows


def fig_labelfree(out: Path) -> None:
    LABELFREE = labelfree_values()
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 1.65), sharey=True)
    n = len(LABELFREE)
    for ax, (title, si, ei) in zip(axes, (("base variant", 2, 3), ("preload variant", 4, 5))):
        for i, row in enumerate(LABELFREE):
            y = n - 1 - i
            col = "0.35" if row[1] == "exact labels" else ("#2a9d8f" if row[0].startswith("control") else BAD)
            seeds = row[si]
            jitter = [(-0.18 + 0.36*j/(len(seeds) - 1)) for j in range(len(seeds))]
            ax.scatter(seeds, [y + dj for dj in jitter], s=11, color=col, zorder=3)
            ax.plot([row[ei]]*2, [y - 0.32, y + 0.32], color="black", lw=1.4, zorder=2)
        ax.axhline(n - 2.5, color="0.75", lw=0.6)
        ax.set_xlim(-0.03, 1.03)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.set_title(title)
        ax.grid(axis="x", color="0.92", lw=0.5)
    axes[0].set_yticks(range(n))
    axes[0].set_yticklabels([r[0] for r in LABELFREE][::-1])
    axes[0].tick_params(axis="y", length=0)
    axes[0].plot([], [], color="black", lw=1.4, label="exact guide,\nsame evaluation")
    axes[0].legend(loc="center", bbox_to_anchor=(0.5, 0.33), frameon=False)
    fig.supxlabel("share of estimates within 2$\\times$ of $p$ (one dot per training seed)", fontsize=8, y=0.02)
    fig.tight_layout(pad=0.3, w_pad=0.8)
    fig.savefig(out/"fig_labelfree.pdf")
    plt.close(fig)


BLUE, ORANGE, GREEN, YELLOW, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#a8a6a0"
FAM = {"exact committor": BLUE, "random noise on log q": ORANGE, "one-sided over-scoring": GREEN,
       "learned (guarded)": YELLOW, "hand / tuned": "#e87ba4"}


def _fam(name: str) -> str:
    """Family of a guide in the guide-error experiment, from its name."""
    if name == "oracle":
        return "exact committor"
    if name.startswith("sigma:"):
        return "random noise on log q"
    if name.startswith("adv:"):
        return "one-sided over-scoring"
    if name.startswith("cap:"):
        return "learned (guarded)"
    return "hand / tuned"


def _wilson(frac: float, n: int, z: float = 1.96):
    import numpy as np
    k = frac*n
    c = (k + z*z/2)/(n + z*z)
    h = z*np.sqrt(k*(n - k)/n + z*z/4)/(n + z*z)
    return c - h, c + h


def fig_headroom(out: Path) -> None:
    rep = _load(SWITCH/"headroom.json")
    systems = [("r1", "Genetic switch"), ("r2l", "Antibiotic system")]
    order = ["hand", "hand_total", "linear", "timed", "oracle"]
    labels = {"hand": "hand-built", "hand_total": "hand-built (total cells)", "linear": "tuned linear",
              "timed": "tuned, time-dependent", "oracle": "exact guide"}
    style = {"ams": (BLUE, "o", "standard AMS"), "ffs": (ORANGE, "s", "fixed-level splitting")}
    fig, axs = plt.subplots(1, 2, figsize=(5.5, 1.6), sharex=True)
    for ax, (s, title) in zip(axs, systems):
        cells = rep[s]["cells"]
        ax.axvline(1, color="0.4", lw=0.7, ls=(0, (2, 2)))
        for y, name in enumerate(order):
            for off, est in ((-0.15, "ams"), (0.15, "ffs")):
                c = cells.get(f"{name}/{est}")
                if c is None:
                    continue
                color, marker, _ = style[est]
                hollow = c["variance_unresolved"]
                ax.plot(max(c["gain_over_mc"], 1e-3), y + off, marker=marker, ms=4.5, ls="none",
                        mfc="white" if hollow else color, mec=color, mew=1)
        ax.set_yticks(range(len(order)), [labels[n] for n in order] if s == "r1" else [""]*len(order))
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(-0.6, len(order) - 0.4)
        ax.invert_yaxis()
        ax.set_xscale("log")
        ax.set_xticks([1, 1e2, 1e4], ["1", "100", "$10^4$"])
        ax.minorticks_off()
        ax.grid(axis="x", color="0.92", lw=0.5)
        ax.set_title(f"{title}, $p={rep[s]['truth']*1e7:.1f}\\times10^{{-7}}$", loc="left")
    fig.supxlabel("reduction in simulation work over plain Monte Carlo at equal error (log scale)", fontsize=8, y=0.15)
    handles = [plt.Line2D([], [], marker=m, color=c, ls="none", ms=4.5, label=l) for c, m, l in style.values()]
    handles.append(plt.Line2D([], [], marker="o", mfc="white", mec="0.4", mew=1, ls="none", ms=4.5,
                              label="hollow: under 10 non-zero estimates"))
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02), columnspacing=1.2, handletextpad=0.3)
    fig.subplots_adjust(left=0.22, right=0.99, top=0.88, bottom=0.40, wspace=0.06)
    fig.savefig(out/"fig_headroom.pdf")
    plt.close(fig)


def fig_variance(out: Path) -> None:
    import numpy as np
    from matplotlib.lines import Line2D
    from matplotlib.ticker import LogLocator, NullLocator
    sc = _load(SWITCH/"guide_errors.json")["scores"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(5.5, 1.85))
    # Left: predicted vs measured normalized variance.
    pts = [(n, s) for n, s in sc.items() if s["predicted_ratio"] is not None]
    vals = [s["predicted_ratio"] for _, s in pts] + [s["measured_ratio"] for _, s in pts]
    lo = min(vals + [s["measured_ci90"][0] for _, s in pts])/1.6
    hi = max(vals)*2.2
    yhi = max(hi, max(s["measured_ci90"][1] for _, s in pts)*1.6)
    ax.plot((lo, hi), (lo, hi), color="0.4", lw=0.7, ls="--", zorder=1)
    for name, s in sorted(pts, key=lambda kv: kv[0] == "oracle"):
        c = FAM[_fam(name)]
        hollow = s["zeros"] > 0.05
        x, y = s["predicted_ratio"], s["measured_ratio"]
        l, h = s["measured_ci90"]
        ax.errorbar(x, y, yerr=[[max(y - l, 0)], [max(h - y, 0)]], fmt="none", ecolor=c, elinewidth=0.8, alpha=0.8)
        big = name == "oracle"
        ax.scatter(x, y, s=26 if big else 14, facecolor="white" if hollow else c, edgecolor="black" if big else c,
                   linewidth=0.9, zorder=5 if big else 3)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(lo, yhi)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(LogLocator(base=10, numticks=6)); axis.set_minor_locator(NullLocator())
    ax.set_xlabel("predicted variance (from $\\langle\\mathrm{CV}^2\\rangle$)")
    ax.set_ylabel("measured variance")
    names = {"exact committor": "exact guide", "random noise on log q": "exact + random error",
             "one-sided over-scoring": "exact, raised where\nfailing runs never visit", "learned (guarded)": "learned networks"}
    hs = [Line2D([], [], marker="o", ls="", ms=4, mfc=FAM[f], mec=FAM[f], label=lab) for f, lab in names.items()]
    hs.append(Line2D([], [], marker="o", ls="", ms=4, mfc="white", mec="0.4", label="over 5% zero estimates"))
    ax.legend(handles=hs, loc="lower right", frameon=False, fontsize=6, handletextpad=0.2, labelspacing=0.35,
              borderaxespad=0.1)
    # Right: variance vs size of error.
    base = sc["oracle"]["measured_ratio"]
    kinds = ["random, independent per state", "random, smooth across states", "random, time only"]
    series = [(kinds, ORANGE, ("o", "s", "D"),
               [[(sg, f"sigma:{k}:{sg}") for sg in (0.1, 0.3, 1.0, 3.0)] for k in ("rough", "smooth", "time")]),
              (["raised where failing runs never visit"], GREEN, ("o",), [[(k, f"adv:{k}") for k in (3.0, 6.0, 12.0)]])]
    for labs, color, markers, groups in series:
        for gi, (marker, g) in enumerate(zip(markers, groups)):
            x = np.exp(np.array([a for a, _ in g]))
            y = np.array([sc[n]["measured_ratio"]/base for _, n in g])
            l = np.array([sc[n]["measured_ci90"][0]/base for _, n in g])
            h = np.array([sc[n]["measured_ci90"][1]/base for _, n in g])
            a = 1.0 if gi == 0 else 0.5
            bx.plot(x, y, color=color, alpha=a, lw=1, zorder=2)
            bx.errorbar(x, y, yerr=[y - l, h - y], fmt="none", ecolor=color, elinewidth=0.7, alpha=0.6)
            zh = np.array([sc[n]["zeros"] > 0.05 for _, n in g])
            bx.scatter(x[~zh], y[~zh], s=13, marker=marker, color=color, alpha=a, zorder=3, label=labs[gi])
            bx.scatter(x[zh], y[zh], s=13, marker=marker, facecolor="white", edgecolor=color, linewidth=1, zorder=3)
            if color == GREEN:
                for xi, yi, (_, n) in zip(x, y, g):
                    if sc[n]["zeros"] > 0.05:
                        bx.annotate(f"{sc[n]['zeros']:.0%} zero", (xi, yi), xytext=(-5, 4), ha="right",
                                    textcoords="offset points", fontsize=6.5, color="0.3")
    bx.axhline(1.0, color="0.4", lw=0.7, ls="--", zorder=1)
    bx.set_xscale("log"); bx.set_yscale("log")
    bx.set_xticks([1, 10, 100, 1e3, 1e4, 1e5], ["1", "10", "$10^2$", "$10^3$", "$10^4$", "$10^5$"])
    bx.minorticks_off()
    bx.set_xlabel("size of the error in $q$ (factor)")
    bx.set_ylabel("variance / exact guide's", fontsize=7)
    bx.set_ylim(0.5, 1e6)
    bx.set_yticks([1, 10, 100, 1e3, 1e4], ["$10^0$", "$10^1$", "$10^2$", "$10^3$", "$10^4$"])
    bx.legend(loc="upper right", frameon=False, fontsize=6, handletextpad=0.2, labelspacing=0.35, borderaxespad=0.1)
    for a_ in (ax, bx):
        a_.grid(color="0.92", lw=0.5)
    fig.tight_layout(pad=0.3, w_pad=1.2)
    fig.savefig(out/"fig_variance.pdf")
    plt.close(fig)


def fig_rare(out: Path) -> None:
    import numpy as np
    import matplotlib.ticker as mt
    dmg = _load(SWITCH/"rare_region_edit.json")["damage"]
    diag = _load(SWITCH/"cluster_reweighting_diag.json")["models"]
    ev = _load(SWITCH/"cluster_reweighting_eval.json")
    bases = [("oracle", "exact")] + [(f"abl:balanced:{s}", f"net {i}") for i, s in enumerate((13, 14, 15, 16), 1)]
    series = [("unchanged", "none", BLUE), ("other region lowered", "control", GREY),
              ("rare region lowered", "target", ORANGE)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.5, 1.75), gridspec_kw=dict(width_ratios=[1.15, 1]))
    w = 0.27
    for j, (label, key, color) in enumerate(series):
        for i, (bk, _) in enumerate(bases):
            v = dmg["target"][bk]["none"] if key == "none" else dmg[key][bk]["edit"]
            lo, hi = _wilson(v, 100)
            x = i + (j - 1)*w
            a.bar(x, v, width=w - 0.04, color=color, label=label if i == 0 else None, zorder=2)
            a.plot([x, x], [lo, hi], color="0.3", lw=0.7, zorder=3)
    a.set_xticks(range(len(bases)), [lab for _, lab in bases])
    a.set_ylim(0, 0.7)
    a.yaxis.set_major_formatter(mt.PercentFormatter(1.0, decimals=0))
    a.set_ylabel("share within 2$\\times$ of $p$")
    a.legend(frameon=False, loc="upper left", ncol=3, fontsize=6, columnspacing=0.8, handlelength=1.0,
             handletextpad=0.3, borderaxespad=0.1)
    a.grid(axis="y", color="0.92", lw=0.5); a.set_axisbelow(True)
    for arm, label, color in (("self", "plain training", ORANGE), ("kbal", "cluster reweighting", GREEN)):
        xs = [float(np.exp(-diag[f"abl:{arm}:{s}"]["cursor2/O"])) for s in range(10, 18)]
        ys = [ev[f"abl:{arm}:{s}"]["within_2x"] for s in range(10, 18)]
        b.scatter(xs, ys, s=14, color=color, label=label, zorder=3)
    b.axhline(ev["oracle"]["within_2x"], color="0.4", lw=0.7, ls="--", zorder=1)
    b.annotate("exact guide", (1.5e4, ev["oracle"]["within_2x"]), xytext=(0, 3), textcoords="offset points",
               fontsize=6.5, color="0.35", ha="right")
    b.set_xscale("log"); b.set_xlim(0.6, 2e4)
    b.set_xticks([1, 10, 100, 1e3, 1e4], ["1", "10", "$10^2$", "$10^3$", "$10^4$"]); b.minorticks_off()
    b.set_ylim(-0.02, 0.58)
    b.yaxis.set_major_formatter(mt.PercentFormatter(1.0, decimals=0))
    b.set_xlabel("under-estimate of $q$ (factor)")
    b.legend(frameon=False, loc="upper right", fontsize=6, handletextpad=0.2, borderaxespad=0.1)
    b.grid(color="0.92", lw=0.5)
    fig.tight_layout(pad=0.3, w_pad=1.2)
    fig.savefig(out/"fig_rare.pdf")
    plt.close(fig)


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    out.mkdir(parents=True, exist_ok=True)
    fig_overlap(out)
    fig_labelfree(out)
    fig_headroom(out)
    fig_variance(out)
    fig_rare(out)
    print("wrote five figures to", out)
