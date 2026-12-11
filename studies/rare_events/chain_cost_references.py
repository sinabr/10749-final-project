"""Brute-force references for the multi-query workload on the 16-site chain (Section 4.6 of the report).

Plain Monte Carlo scan of candidate queries, selection of the queries by rarity window, and reference banks
(shards of 2e6 paths) for the queries defined in ``chain_cost_workload``. The threshold family T uses 2.4e9
base paths, pooled with the 8e8 paths of the chain reference for thresholds >= 0.5. Each selected query gets
min(ceil(4300/p_scan), 1e9) paths. Workers claim shards from manifest files, and ``refsum`` summarizes only
banks whose shards all pass the integrity check.

Usage (from the repository root):
  python -m studies.rare_events.chain_cost_references scan <task> <ntasks>
  python -m studies.rare_events.chain_cost_references scansum
  python -m studies.rare_events.chain_cost_references select
  python -m studies.rare_events.chain_cost_references scan2 <task> <ntasks>
  python -m studies.rare_events.chain_cost_references select2
  python -m studies.rare_events.chain_cost_references manifest T | panel | panel2
  python -m studies.rare_events.chain_cost_references worker <task>
  python -m studies.rare_events.chain_cost_references refsum
Outputs under $RARE_EVENTS_OUT/chain_cost_workload/ (scan/, ref/, panel.json, panel2.json, refsum.json).
"""
from __future__ import annotations

import json
import math
import os
import socket
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from stochsim.streams import derive_seed

from . import chain16 as A
from . import chain_cost_workload as Q
from studies.rare_events.common import SEED_KEYS

SHARD = 2_000_000
B = 20_000
SCAN_SHARDS = 5
T_SHARDS = 1200
T_TRACK = min(Q.THRESHOLDS)
HITS_TARGET = 4300                  # ~ +-3% relative 95% CI
REF_CAP = 1.0e9
W1, W2 = (3e-6, 1e-4), (1e-6, 3e-4)
STALE_S = 3*3600        # a claim older than 3 h without its shard file is from a dead worker (shards take < 1 h)


def root() -> Path:
    return Path(os.environ.get("RARE_EVENTS_OUT", "output"))/"chain_cost_workload"


def spec_dict(sp: A.Spec) -> dict:
    d = {k: getattr(sp, k) for k in ("kappa", "eps", "h", "t_bias", "d", "dt", "steps", "threshold", "bc", "x_start")}
    d["pulses"] = [[p.site, p.amp, p.t_on, p.t_off] for p in sp.pulses]
    return d


# Simulation from a start state (X0, s0).

def batch_start(sp: A.Spec, Bn: int, r: np.random.Generator, X0: np.ndarray, s0: int, track: float,
                G: np.ndarray | None = None) -> dict:
    """``chain16_mc.batch`` started from X0 at step s0.

    For paths with final mean > ``track``, returns the final mean, final state and last non-positive step per site."""
    d, N = sp.d, sp.steps
    G = sp.forcing() if G is None else G
    k, dt, sig = sp.kappa, sp.dt, sp.noise_scale
    coef = sp.site_coef()[:, None]
    Gt = np.ascontiguousarray(G.T)
    X = np.repeat(np.asarray(X0, float)[:, None], Bn, axis=1)
    Z = np.empty((d, Bn))
    T = np.empty((d, Bn))
    Dr = np.empty((d, Bn))
    msk = np.empty((d, Bn), dtype=bool)
    last = np.where(X <= 0, s0, -1).astype(np.int16)
    for s in range(s0, N):
        r.standard_normal(out=Z)
        np.multiply(X, X, out=T)
        T *= X
        np.multiply(X, coef, out=Dr)
        Dr -= T
        np.multiply(X, k, out=T)
        Dr[:-1] += T[1:]
        Dr[1:] += T[:-1]
        if sp.bc == "periodic":
            Dr[0] += T[-1]
            Dr[-1] += T[0]
        Dr += Gt[:, s:s + 1]
        Dr *= dt
        Z *= sig
        X += Dr
        X += Z
        np.less_equal(X, 0.0, out=msk)
        np.putmask(last, msk, s + 1)
    m = X.mean(axis=0)
    idx = np.flatnonzero(m > track)
    return {"mean": m[idx], "final": X[:, idx].T.copy(), "last_nonpos": last[:, idx].T.astype(np.int64)}


def mc_shard(q: str, n: int, seed: int, track: float) -> dict:
    """n plain paths of query q from its start state, with records of the paths above ``track``."""
    sp = Q.query_spec(q)
    X0, s0 = Q.start_state(q)
    G = sp.forcing()
    r = np.random.default_rng(seed)
    t0 = time.perf_counter()
    means, sites, steps = [], [], []
    done = 0
    while done < n:
        b = min(B, n - done)
        o = batch_start(sp, b, r, X0, s0, track, G)
        if len(o["mean"]):
            pos = (o["final"] > 0).any(axis=1)
            site = np.full(len(o["mean"]), -1)
            step = np.full(len(o["mean"]), -1)
            if pos.any():
                si, st = A.seed_of(o["last_nonpos"][pos], o["final"][pos])
                site[pos], step[pos] = si, st
            means.append(o["mean"])
            sites.append(site)
            steps.append(step)
        done += b
    cat = (lambda xs, dt_: np.concatenate(xs) if xs else np.zeros(0, dt_))
    return {"q": q, "n": n, "seed": seed, "track": track, "seconds": time.perf_counter() - t0,
            "host": socket.gethostname(), "spec": spec_dict(sp), "x0": np.asarray(X0).round(6).tolist(), "s0": s0,
            "hit_mean": np.round(cat(means, float), 6).tolist(), "hit_site": cat(sites, int).tolist(),
            "hit_step": cat(steps, int).tolist()}


def _write(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(row))
    tmp.replace(path)


# Scan and selection of queries.

def candidates() -> list[str]:
    return ["base"] + list(Q.SCHED) + list(Q.INITS)


def candidates2() -> list[str]:
    return list(Q.SCHED2) + list(Q.INITS2)


def scan(task: int, ntasks: int, cands=None) -> None:
    todo = [(q, s) for q in (cands or candidates()) for s in range(SCAN_SHARDS)][task::ntasks]
    for q, s in todo:
        path = root()/"scan"/q/f"shard_{s:03d}.json"
        if path.exists():
            continue
        row = mc_shard(q, SHARD, derive_seed(Q.ROOT_WORKLOAD, SEED_KEYS["chain_workload"], SEED_KEYS["chain_workload_scan"], q, s), 0.0)
        _write(path, row)
        print(q, s, len(row["hit_mean"]), f"{row['seconds']:.0f}s", flush=True)


def site_class(sp: A.Spec, site: np.ndarray) -> np.ndarray:
    lab = A.route_label(sp, np.asarray(site, int), np.full(len(site), 1))
    return np.array([x.split("/")[0] for x in lab], dtype=object)


def scansum(cands=None) -> dict:
    out = {}
    for q in (cands or candidates()):
        rows = [json.loads(f.read_text()) for f in sorted((root()/"scan"/q).glob("shard_*.json"))]
        if not rows:
            continue
        n = sum(r["n"] for r in rows)
        m = np.concatenate([np.array(r["hit_mean"]) for r in rows]) if rows else np.zeros(0)
        site = np.concatenate([np.array(r["hit_site"], int) for r in rows])
        sp = Q.query_spec(q)
        rec = {"shards": len(rows), "n": n, "hits": {f"{a:g}": int((m > a).sum()) for a in (0.0, 0.25, 0.5)},
               "core_seconds": sum(r["seconds"] for r in rows)}
        rec["p05"] = rec["hits"]["0.5"]/n
        rec["p00"] = rec["hits"]["0"]/n
        for tag, msk in (("routes00", (m > 0.0) & (site >= 0)), ("routes05", (m > 0.5) & (site >= 0))):
            c = Counter(site_class(sp, site[msk]).tolist())
            tot = sum(c.values())
            rec[tag] = {k: v/tot for k, v in sorted(c.items(), key=lambda x: -x[1])} if tot else {}
        rec["dominant00"] = next(iter(rec["routes00"]), None)
        out[q] = rec
    return out


def select_rule(ss: dict) -> dict:
    """Pick schedule (S) and start-state (I) queries whose p at threshold 0.5 lies in window W1, then W2.

    Takes up to N_SCHED schedules in SCHED order, making sure at least one changes the dominant route class
    of the base query. Start-state queries (up to N_INIT) have no route condition."""
    base_dom = ss["base"]["dominant00"]

    def shift(q):
        return ss[q]["dominant00"] is not None and ss[q]["dominant00"] != base_dom

    def inwin(q, w):
        return q in ss and ss[q]["hits"]["0.5"] >= 1 and w[0] <= ss[q]["p05"] <= w[1]

    notes = []
    S = [q for q in Q.SCHED if inwin(q, W1)][:Q.N_SCHED]
    if len(S) < Q.N_SCHED:
        S += [q for q in Q.SCHED if q not in S and inwin(q, W2)][:Q.N_SCHED - len(S)]
        notes.append("S filled from W2")
    if not any(shift(q) for q in S):
        cand = [q for q in Q.SCHED if q not in S and inwin(q, W1) and shift(q)] or \
               [q for q in Q.SCHED if q not in S and inwin(q, W2) and shift(q)]
        if cand:
            if len(S) == Q.N_SCHED:
                notes.append(f"route shift: {S[-1]} replaced by {cand[0]}")
                S[-1] = cand[0]
            else:
                S.append(cand[0])
        else:
            notes.append("NO route-shift schedule found in W1 or W2")
    I = [q for q in Q.INITS if inwin(q, W1)][:Q.N_INIT]
    if len(I) < Q.N_INIT:
        I += [q for q in Q.INITS if q not in I and inwin(q, W2)][:Q.N_INIT - len(I)]
        notes.append("I filled from W2")
    order = {q: i for i, q in enumerate(list(Q.SCHED) + list(Q.INITS))}
    S.sort(key=order.get)
    I.sort(key=order.get)
    sizes = {q: int(min(math.ceil(HITS_TARGET/ss[q]["p05"]/SHARD)*SHARD, REF_CAP)) for q in S + I}
    return {"selected": S + I, "S": S, "I": I, "route_shift": {q: shift(q) for q in S}, "base_dominant00": base_dom,
            "ref_paths": sizes, "notes": notes}


def select() -> dict:
    ss = scansum()
    sel = select_rule(ss)
    sel["scan"] = ss
    sel["written"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    p = root()/"panel.json"
    if p.exists():
        raise SystemExit(f"{p} exists: the panel is already written")
    _write(p, sel)
    print(json.dumps({k: v for k, v in sel.items() if k != "scan"}, indent=1))
    return sel


def select2_rule(ss: dict, n_s: int, n_i: int) -> dict:
    """Second round. Fill the n_s and n_i empty slots from SCHED2 and INITS2 in order, W1 first, then W2."""
    def inwin(q, w):
        return q in ss and ss[q]["hits"]["0.5"] >= 1 and w[0] <= ss[q]["p05"] <= w[1]

    out = {}
    for fam, cands, k in (("S", list(Q.SCHED2), n_s), ("I", list(Q.INITS2), n_i)):
        got = [q for q in cands if inwin(q, W1)][:k]
        if len(got) < k:
            got += [q for q in cands if q not in got and inwin(q, W2)][:k - len(got)]
        got.sort(key=cands.index)
        out[fam] = got
    sizes = {q: int(min(math.ceil(HITS_TARGET/ss[q]["p05"]/SHARD)*SHARD, REF_CAP)) for q in out["S"] + out["I"]}
    return {"selected": out["S"] + out["I"], "S": out["S"], "I": out["I"], "ref_paths": sizes}


def select2() -> dict:
    p1 = json.loads((root()/"panel.json").read_text())
    ss = scansum(candidates2())
    sel = select2_rule(ss, Q.N_SCHED - len(p1["S"]), Q.N_INIT - len(p1["I"]))
    sel["scan"] = ss
    sel["written"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    p = root()/"panel2.json"
    if p.exists():
        raise SystemExit(f"{p} exists: the panel is already written")
    _write(p, sel)
    print(json.dumps({k: v for k, v in sel.items() if k != "scan"}, indent=1))
    return sel


# Reference banks, run by workers that claim shards.

def manifest(which: str) -> None:
    """Write a manifest of reference shards: T (the threshold family) or panel/panel2 (the selected queries)."""
    if which == "T":
        shards = [{"q": "base", "shard": s, "track": T_TRACK} for s in range(T_SHARDS)]
    else:
        sel = json.loads((root()/("panel.json" if which == "panel" else "panel2.json")).read_text())
        shards = [{"q": q, "shard": s, "track": Q.query_spec(q).threshold}
                  for q in sel["selected"] for s in range(sel["ref_paths"][q]//SHARD)]
    p = root()/"ref"/f"manifest_{which}.json"
    if p.exists():
        raise SystemExit(f"{p} exists")
    _write(p, {"shards": shards})
    print(which, len(shards), "shards")


def shard_path(q: str, s: int) -> Path:
    return root()/"ref"/q/f"shard_{s:05d}.json"


def pending() -> list[dict]:
    out = []
    for f in sorted((root()/"ref").glob("manifest_*.json")):
        out += [x for x in json.loads(f.read_text())["shards"] if not shard_path(x["q"], x["shard"]).exists()]
    return out


def worker(task: int) -> None:
    """Claim and run pending shards until none is left (re-reading the manifests each time)."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    tag = f"{os.environ.get('SLURM_JOB_ID', 'local')}_{task}_{socket.gethostname()}"
    rng = np.random.default_rng(task)
    while True:
        todo = pending()
        if not todo:
            print("nothing left", flush=True)
            return
        got = None
        for j in rng.permutation(len(todo)):
            x = todo[j]
            claim = shard_path(x["q"], x["shard"]).with_suffix(".claim")
            claim.parent.mkdir(parents=True, exist_ok=True)
            try:
                if claim.exists() and time.time() - claim.stat().st_mtime > STALE_S:
                    os.rename(claim, claim.with_name(f"{claim.name}.stale.{os.getpid()}"))   # one winner
            except OSError:
                pass
            try:
                fd = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                continue
            os.write(fd, tag.encode())
            os.close(fd)
            got = x
            break
        if got is None:
            print("all pending shards claimed", flush=True)
            return
        seed = derive_seed(Q.ROOT_WORKLOAD, SEED_KEYS["chain_workload"], SEED_KEYS["chain_workload_ref"], got["q"], got["shard"])
        row = mc_shard(got["q"], SHARD, seed, got["track"])
        row["shard"] = got["shard"]
        _write(shard_path(got["q"], got["shard"]), row)
        print(got["q"], got["shard"], len(row["hit_mean"]), f"{row['seconds']:.0f}s", flush=True)


# Reference summaries.

def wilson(h: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    p = h/n
    den = 1 + z*z/n
    c = (p + z*z/(2*n))/den
    w = z*math.sqrt(p*(1 - p)/n + z*z/(4*n*n))/den
    return c - w, c + w


def old_ab_means() -> tuple[int, np.ndarray]:
    """The chain reference (sets A and B, 8e8 paths, base dynamics). Returns n and the means of hits (> 0.5)."""
    folder = Path(os.environ.get("RARE_EVENTS_OUT", "output"))/"chain16"/"ref"
    n, ms = 0, []
    for s in ("A", "B"):
        for f in sorted((folder/s).glob("shard_*.json")):
            r = json.loads(f.read_text())
            assert r["spec"]["threshold"] == 0.5 and r["spec"]["kappa"] == A.CHOSEN.kappa
            n += r["n"]
            ms += r["hit_mean"]
    return n, np.array(ms)


def _est(h: int, n: int) -> dict:
    lo, hi = wilson(h, n)
    p = h/n
    return {"n": n, "hits": h, "p": p, "rel_se": 1/math.sqrt(max(h, 1)), "ci95": [lo, hi],
            "rel_halfwidth95": (hi - lo)/(2*p) if p > 0 else None}


def check_manifests() -> dict:
    """Check that every manifest entry has exactly one shard file with the expected seed, spec, start and track.

    Also flags files outside the manifests and seeds used twice. Returns per-query counts and the
    verified rows (key '_rows')."""
    exp: dict = {}
    dup_manifest = []
    for f in sorted((root()/"ref").glob("manifest_*.json")):
        for x in json.loads(f.read_text())["shards"]:
            d = exp.setdefault(x["q"], {})
            if x["shard"] in d:
                dup_manifest.append((x["q"], x["shard"]))
            d[x["shard"]] = x["track"]
    out, seeds = {}, Counter()
    for q, shards in exp.items():
        sp = spec_dict(Q.query_spec(q))
        X0, s0 = Q.start_state(q)
        files = {int(f.stem.split("_")[1]): f for f in (root()/"ref"/q).glob("shard_*.json")}
        missing = sorted(k for k in shards if k not in files)
        extra = sorted(k for k in files if k not in shards)
        bad, rows = [], []
        for k in sorted(shards):
            if k not in files:
                continue
            r = json.loads(files[k].read_text())
            seed = derive_seed(Q.ROOT_WORKLOAD, SEED_KEYS["chain_workload"], SEED_KEYS["chain_workload_ref"], q, k)
            ok = (r.get("q") == q and r.get("shard") == k and r.get("n") == SHARD and r.get("seed") == seed
                  and r.get("spec") == sp and r.get("s0") == s0 and r.get("track") == shards[k]
                  and r.get("x0") == np.asarray(X0).round(6).tolist()
                  and len(r["hit_mean"]) == len(r["hit_site"]) == len(r["hit_step"]))
            seeds[r.get("seed")] += 1
            if ok:
                rows.append(r)
            else:
                bad.append(k)
        claims = list((root()/"ref"/q).glob("shard_*.claim"))
        out[q] = {"expected": len(shards), "present": len(rows), "missing": len(missing), "bad": bad,
                  "extra": extra, "complete": not missing and not bad and not extra,
                  "live_claims_without_shard": sum(not c.with_suffix(".json").exists() for c in claims),
                  "stale_claims_moved": len(list((root()/"ref"/q).glob("shard_*.claim.stale.*"))),
                  "_rows": rows}
    dup_seeds = [k for k, v in seeds.items() if v > 1]
    for q in out:
        if dup_manifest or dup_seeds:
            out[q]["complete"] = False
    out["_meta"] = {"duplicate_manifest_entries": dup_manifest, "duplicate_seeds": len(dup_seeds)}
    return out


INCOMPLETE = {"status": "reference incomplete"}


def refsum(write: bool = True) -> dict:
    """Reference estimates from complete banks only. Incomplete banks are marked 'reference incomplete'.

    Also counts hits per route class at each query's threshold."""
    chk = check_manifests()
    meta = chk.pop("_meta")
    out = {"T": {}, "Q": {}, "integrity": {q: {k: v for k, v in c.items() if k != "_rows"} for q, c in chk.items()},
           "integrity_meta": meta}
    base = chk.get("base")
    if base is None or not base["complete"]:
        for a in Q.THRESHOLDS:
            out["T"][f"T{int(round(a*100)):03d}"] = dict(INCOMPLETE)
    else:
        rows = base["_rows"]
        n_new = sum(r["n"] for r in rows)
        m_new = np.concatenate([np.array(r["hit_mean"]) for r in rows])
        site_new = np.concatenate([np.array(r["hit_site"], int) for r in rows])
        n_old, m_old = old_ab_means()
        out["T_bank"] = {"shards": len(rows), "n_new": n_new, "n_old": n_old,
                         "core_seconds": sum(r["seconds"] for r in rows)}
        cls_new = site_class(A.CHOSEN, np.maximum(site_new, 0))
        for a in Q.THRESHOLDS:
            q = f"T{int(round(a*100)):03d}"
            h_new = int((m_new > a).sum())
            msk = (m_new > a) & (site_new >= 0)
            rc = dict(Counter(cls_new[msk].tolist()))
            if a >= 0.5:
                h_old = int((m_old > a).sum())
                out["T"][q] = {"a": a, **_est(h_new + h_old, n_new + n_old), "new": _est(h_new, n_new),
                               "old": _est(h_old, n_old)}
                pn, po = h_new/n_new, h_old/n_old
                se = math.sqrt(pn*(1 - pn)/n_new + po*(1 - po)/n_old)
                out["T"][q]["z_new_old"] = (pn - po)/se if se > 0 else None
            else:
                out["T"][q] = {"a": a, **_est(h_new, n_new)}
            out["T"][q]["route_counts"] = rc
    for q in [x for x in chk if x != "base"]:
        c = chk[q]
        if not c["complete"]:
            out["Q"][q] = dict(INCOMPLETE)
            continue
        rows = c["_rows"]
        n = sum(r["n"] for r in rows)
        thr = Q.query_spec(q).threshold
        m = np.concatenate([np.array(r["hit_mean"]) for r in rows])
        site = np.concatenate([np.array(r["hit_site"], int) for r in rows])
        h = int((m > thr).sum())
        msk = (m > thr) & (site >= 0)
        cnt = Counter(site_class(Q.query_spec(q), site[msk]).tolist())
        out["Q"][q] = {**_est(h, n), "shards": len(rows), "core_seconds": sum(r["seconds"] for r in rows),
                       "route_counts": dict(cnt),
                       "routes": {k: v/max(sum(cnt.values()), 1) for k, v in cnt.most_common()}}
    if write:
        _write(root()/"refsum.json", out)
    return out


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    cmd = argv[0]
    if cmd == "scan":
        scan(int(argv[1]), int(argv[2]))
    elif cmd == "scan2":
        scan(int(argv[1]), int(argv[2]), candidates2())
    elif cmd == "select2":
        select2()
    elif cmd == "scansum":
        print(json.dumps(scansum(), indent=1))
    elif cmd == "select":
        select()
    elif cmd == "manifest":
        manifest(argv[1])
    elif cmd == "worker":
        worker(int(argv[1]))
    elif cmd == "refsum":
        print(json.dumps(refsum(), indent=1, default=float))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
