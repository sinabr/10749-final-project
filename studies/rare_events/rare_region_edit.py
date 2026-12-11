"""Rare-region edit on the switch: lower or repair the guide on one region and measure AMS accuracy (Figure 3, left).

A region ("cell") is a pair (protocol phase, site state), with phase 0, 1, 2 = before, during and after the pulse and
site state O (free), OA (A bound) or OB (B bound). The target is the free site after the pulse (phase 2, O), the
region where failing paths first separate from the others. The control is phase 1, O, the region whose share of the
states visited by AMS with the exact guide is closest to the target's on a log scale.

- Lowering: for the exact guide and four site-reweighted networks, the guide is lowered by 5 nats (about 150-fold)
  on the target or on the control region.
- Repair: for four plainly trained networks that under-estimate q on the target, the guide is replaced by the exact
  value on the target or on the control region.

AMS uses n = 200 particles, removes 5% per step, and runs 100 calls per guide in blocks of 10. Every edit of a base
guide uses the base's random numbers (common random numbers), so differences come from the edit only.

Usage:
  python -m studies.rare_events.rare_region_edit tasks          # number of tasks
  python -m studies.rare_events.rare_region_edit run INDEX      # one block of 10 calls
  python -m studies.rare_events.rare_region_edit analyze        # per-guide summary and the lowering/repair table
Outputs go to $RARE_EVENTS_OUT/rare_region_edit/. The saved summary is results/switch/rare_region_edit.json.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from .common import OUT as OUT_ROOT, _rng
from .estimators import ams
from studies.rare_events.common import SEED_KEYS

OUT = OUT_ROOT/"rare_region_edit"
KEY = SEED_KEYS["rare_region_edit"]            # fixed seed key, do not change
TARGET = (2, 0)             # after the pulse, site free
CONTROL = (1, 0)            # during the pulse, site free (share-matched to the target)
WORKING = ("oracle", "abl:balanced:13", "abl:balanced:14", "abl:balanced:15", "abl:balanced:16")
POOR = ("abl:self:11", "abl:self:13", "abl:self:14", "abl:self:17")
DELTA = -5.0                # the smallest median deficit on the target among plainly trained poor seeds
REPS, BLOCK, N = 100, 10, 200


def _cell_mask(ens, indices, cell) -> np.ndarray:
    k, o = cell
    return (ens.cursor[indices] == k) & (ens.x[indices, 0, 2 + o] == 1)


class CellEdit:
    """A guide with one region shifted by ``delta`` nats or replaced by the exact value.

    ``units`` is "q" for the exact committor (values are probabilities) and "logit" for trained networks.
    """

    def __init__(self, base, cell, mode: str, delta: float = 0.0, oracle=None, units: str = "logit"):
        self.base, self.cell, self.mode, self.delta, self.oracle, self.units = base, tuple(cell), mode, delta, oracle, units

    def __call__(self, ens, indices):
        indices = np.asarray(indices, dtype=np.int64)
        out = np.asarray(self.base(ens, indices), dtype=float).copy()
        sel = _cell_mask(ens, indices, self.cell)
        if not sel.any():
            return out
        if self.mode == "shift":
            out[sel] = out[sel]*np.exp(self.delta) if self.units == "q" else out[sel] + self.delta
        elif self.mode == "exact":
            q = np.clip(np.asarray(self.oracle(ens, indices[sel]), dtype=float), 1e-300, 1 - 1e-16)
            out[sel] = q if self.units == "q" else np.clip(np.log(q) - np.log1p(-q), -40, 40)
        else:
            raise ValueError(self.mode)
        return out


def scores() -> list[dict]:
    out = []
    for b in WORKING:
        out.append({"base": b, "edit": "none"})
        out += [{"base": b, "edit": "shift", "cell": list(c), "delta": DELTA} for c in (TARGET, CONTROL)]
    for b in POOR:
        out += [{"base": b, "edit": "none"}] + [{"base": b, "edit": "exact", "cell": list(c)} for c in (TARGET, CONTROL)]
    return out


def label(s: dict) -> str:
    if s["edit"] == "none":
        return f"{s['base']}|none"
    tag = "target" if tuple(s["cell"]) == TARGET else "control"
    return f"{s['base']}|{s['edit']}:{tag}" + (f":{s['delta']:+g}" if s["edit"] == "shift" else "")


def build_score(problem, oracle, s: dict):
    from .switch_learned import _named_score
    base = oracle if s["base"] == "oracle" else _named_score(problem, oracle, s["base"])
    if s["edit"] == "none":
        return base
    units = "q" if s["base"] == "oracle" else "logit"
    return CellEdit(base, s["cell"], s["edit"], s.get("delta", 0.0), oracle=oracle, units=units)


def tasks() -> list[dict]:
    return [{"score": s, "reps": list(range(a, a + BLOCK))} for s in scores() for a in range(0, REPS, BLOCK)]


def run(index: int) -> None:
    from . import headroom
    built = headroom.system("r1")
    problem, oracle, truth = built["problem"], built["oracle"], built["truth"]
    task = tasks()[index]
    s = task["score"]
    score = build_score(problem, oracle, s)
    rows = []
    for rep in task["reps"]:
        e = ams(problem, N, score, _rng(KEY, s["base"], rep), kill=0.05)   # same key for every edit of a base
        rows.append({"label": label(s), **s, "rep": rep, "truth": truth, "value": e.value,
                     "reactions": e.reactions, "seconds": e.seconds})
    (OUT/"runs").mkdir(parents=True, exist_ok=True)
    with open(OUT/"runs"/f"{index:05d}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def per_guide() -> dict:
    rows = [json.loads(l) for p in sorted((OUT/"runs").glob("*.jsonl")) for l in p.read_text().splitlines()]
    groups: dict = {}
    for r in rows:
        groups.setdefault(r["label"], []).append(r)
    out = {}
    for k, rs in sorted(groups.items()):
        rs = sorted(rs, key=lambda r: r["rep"])
        v = np.array([r["value"] for r in rs])/rs[0]["truth"]
        out[k] = {"reps": len(v), "within_2x": float(np.mean((v > .5) & (v < 2))), "zeros": float(np.mean(v == 0)),
                  "median": float(np.median(v)), "mean": float(v.mean())}
    return out


def analyze() -> dict:
    """Share within 2x without and with the edit, per base guide, for the lowering and repair arms."""
    g = per_guide()
    out = {}
    for part, bases, edit in (("damage", WORKING, f"shift:{{}}:{DELTA:+g}"), ("repair", POOR, "exact:{}")):
        out[part] = {}
        for region in ("target", "control"):
            out[part][region] = {}
            for b in bases:
                none, ed = g[f"{b}|none"], g[f"{b}|" + edit.format(region)]
                out[part][region][b] = {"none": none["within_2x"], "edit": ed["within_2x"],
                                        "dz": ed["zeros"] - none["zeros"], "med_none": none["median"],
                                        "med_edit": ed["median"]}
    out["per_guide"] = g
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/"summary.json").write_text(json.dumps(out, indent=1))
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("tasks", "run", "analyze"))
    ap.add_argument("index", nargs="?", type=int)
    a = ap.parse_args(argv)
    if a.command == "tasks":
        print(len(tasks()))
    elif a.command == "run":
        run(a.index)
    else:
        print(json.dumps({k: v for k, v in analyze().items() if k != "per_guide"}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
