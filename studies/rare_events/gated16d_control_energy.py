"""16-dimensional gated diffusion: control-energy diagnostics of the control-learning models (report Section 4.5).

``energy_split`` splits the control energy of a model over the hidden directions (x, u, decoys, other y). It uses
the hidden rotation and is for reporting only (``gated16d_learned_eval`` reports it for every learned model).

``python -m studies.rare_events.gated16d_control_energy ...``:
  prediag <t>          t = 0, 1: diagnostic run of ambient control learning at fixed eps 0.25, 50 outer
                       iterations, seed 0, variant t. Writes per iteration the controlled hit rate, hit-weight ESS,
                       clip occupancy and the off-span control-energy fraction -> lv2/prediag/<variant>.jsonl
  prediag-summary      per variant, means over the last 10 iterations. A variant with off-span >= 0.4 or hit rate
                       < 0.3 is trained with the control-energy penalty (``gated16d_control_learning train-main``: "ou")
"""
from __future__ import annotations

import json
import sys

import numpy as np

from . import gated16d as H
from . import gated16d_eval as E
from . import gated16d_control_learning as L

DIAG_OFFSPAN, DIAG_HIT, DIAG_LAST = 0.4, 0.3, 10


# --------------------------------------------------------------------------- control-energy diagnostics

def energy_split(variant: str, score, X: np.ndarray, eps: float, every: int = 10) -> dict:
    """Control energy |u|^2 (u = norm-clipped 2 eps grad v) over states X (n, N+1, D) every ``every`` steps, split
    over hidden directions: x (= w), u, the 4 decoys, the other 10 y. off_span = 1 - (x + u) share."""
    Q, _ = H._hidden(H.spec(variant))
    n, N1, D_ = X.shape
    steps = np.arange(0, N1 - 1, every)
    S = X[:, steps].reshape(-1, D_)
    t = np.tile(steps*L.H.make_env(variant).dt, n)
    _, g = score.value_grad(S, t, raw=True)
    u = L.clip_norm(2*eps*g)[0]
    z = u @ Q                               # hidden components of the control
    e = z*z
    tot = e.sum()
    if tot <= 0:
        return {"off_span": None}
    nd = H.N_DECOY
    return {"off_span": float(1 - (e[:, 0].sum() + e[:, 1].sum())/tot), "x": float(e[:, 0].sum()/tot),
            "u": float(e[:, 1].sum()/tot), "decoy": float(e[:, 2:2 + nd].sum()/tot),
            "other_y": float(e[:, 2 + nd:].sum()/tot), "mean_sq": float(tot/len(S))}


def prediag(task: int) -> None:
    variant = H.VARIANTS[task]
    folder = L.out_dir()/"prediag"
    folder.mkdir(parents=True, exist_ok=True)

    def hook(score, ctrl, eps):
        return energy_split(variant, score, ctrl["X"], eps)
    with open(folder/f"{variant}.jsonl", "w") as f:
        def log(line):
            f.write(line + "\n")
            f.flush()
            print(line[:400], flush=True)
        L.train(variant, 0, log, arm="lv2", fixed_eps=0.25, max_outer=50, save=False, hook=hook)


def prediag_summary() -> dict:
    out = {}
    for variant in H.VARIANTS:
        rows = [r for r in E._rows(L.out_dir()/"prediag"/f"{variant}.jsonl") if not r.get("final")]
        if not rows:
            continue
        last = rows[-DIAG_LAST:]
        off = [r["diag"]["off_span"] for r in last if r["diag"].get("off_span") is not None]
        res = {"iterations": len(rows), "hit_rate_last10": float(np.mean([r["frac_hit_ctrl"] for r in last])),
               "ess_last10": float(np.mean([r["is_ess_frac"] for r in last])),
               "clip_frac_last10": float(np.mean([r["clip_frac"] for r in last])),
               "off_span_last10": float(np.mean(off)) if off else None,
               "u_share_last10": float(np.mean([r["diag"]["u"] for r in last if "u" in r["diag"]])),
               "x_share_last10": float(np.mean([r["diag"]["x"] for r in last if "x" in r["diag"]])),
               "steps": rows[-1]["total_steps"]}
        res["no_penalty_needed"] = bool(res["off_span_last10"] is not None and res["off_span_last10"] < DIAG_OFFSPAN
                                        and res["hit_rate_last10"] >= DIAG_HIT)
        out[variant] = res
        print(variant, json.dumps(res))
    (L.out_dir()/"prediag"/"summary.json").write_text(json.dumps(out, indent=1))
    return out


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    cmd = argv[0]
    if cmd == "prediag":
        prediag(int(argv[1]))
    elif cmd == "prediag-summary":
        prediag_summary()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
