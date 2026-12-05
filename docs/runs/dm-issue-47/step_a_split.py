"""#47, step A's follow-up (Code's, post hoc, not declared): where step A's sigma^ selection goes wrong. On step A's R3
run (step_a_r3.json, at 458ec06) the share right does not reach the bar at any bound and is lower at the tightest
bounds (0.75-1 %) than at 2 %. This splits the same curve by where each feature lies, using MF3a's arrays as they are:
    by the true edge    tedge: the distance to the nearest sharp true edge (<= 2 px, 3-4 px, 5-12 px, > 12 px)
    by MF1b's zone      ring: the distance to MF1's nearest flow jump (<= 12 px: inside MF1b's zone; > 12 px: outside)
Each subset's points are fused on their own (e2e.fuse_fast, no confirmation) and judged as step A's (stage 9's metric);
a subset's coverage is not comparable to the bar and is given only as a count of cells.

It reuses step_a.py's functions unchanged (features, unconfirmed) and changes no setting.
Check: the all-features row reproduces step_a_r3.json's curve (cells and share right) at every bound; control: the
features more than 12 px from a true edge, at no bound, must differ from it.

    .venv/bin/python docs/runs/dm-issue-47/step_a_split.py --workers 12 --out docs/runs/dm-issue-47/step_a_split_r3.txt
"""
import argparse
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("step_a", HERE / "step_a.py")
sa = importlib.util.module_from_spec(spec)
sys.modules["step_a"] = sa                                # so the worker functions pickle
spec.loader.exec_module(sa)
ROOT = sa.ROOT
from deep import assess as asx, e2e, mtrack as mk, oracle as orc, straight as st  # noqa: E402

STEP_A = "docs/runs/dm-issue-47/step_a_r3.json"
SUBSETS = (("all", lambda A: np.ones(len(A["j"]), bool)),
           ("true edge <= 2 px", lambda A: A["tedge"] == 0),
           ("true edge 3-4 px", lambda A: A["tedge"] == 1),
           ("true edge 5-12 px", lambda A: A["tedge"] == 2),
           ("true edge > 12 px", lambda A: A["tedge"] == 3),
           ("inside MF1b's zone (jump <= 12 px)", lambda A: A["ring"] < 3),
           ("outside it (jump > 12 px)", lambda A: A["ring"] == 3))
lines = []


def say(m=""):
    print(m, flush=True)
    lines.append(m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arrays", default="runs/mf3a")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t0 = time.perf_counter()
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "deep", "motion"], capture_output=True, text=True,
                                cwd=ROOT).stdout.strip())
    ref_rec = json.loads((ROOT / STEP_A).read_text())
    rec = {"script": "docs/runs/dm-issue-47/step_a_split.py", "by": "Code, post hoc, not declared", "source": STEP_A,
           "bounds": sa.BOUNDS, "paths": {}, "checks": []}
    for name, (r128, r1024) in sa.R3.items():
        t1 = time.perf_counter()
        _, L = orc.load(r128)
        refs = asx.references(len(L))
        l128, truth, fan, _ = e2e.render_path(r128, refs=refs)
        l1024, _, _, _ = e2e.render_path(r1024, refs=refs)
        A = dict(np.load(Path(a.arrays) / f"edge_zone_cost_{name}.npz"))
        F = sa.features(l1024, l128, truth, refs, a.workers, None)
        same = np.array_equal(A["j"], F["j"]) and np.array_equal(A["rt"], F["rt"], equal_nan=True)
        rec["checks"].append({"check": f"join ({name})", "ok": bool(same)})
        say(f"== {name}: {len(F['j']):,} features recomputed ({time.perf_counter() - t1:.0f} s); "
            f"{'PASS' if same else 'FAIL'} join")
        if not same:
            continue
        per_ref = {j: mk.per_ref_entry(np.asarray(l1024[j][1], float), np.asarray(l1024[j][2], float), truth[j][1])
                   for j in refs}
        rep = st.surface_band(per_ref, truth, l1024, None)[1]
        tracked = (A["rungs"] >= 1) & np.isfinite(A["rho"]) & (A["rho"] > 0)          # as step_a.py's
        X = F["O"] + F["D"] * (1.0 / np.where(tracked, A["rho"], 1.0))[:, None]
        tracked &= np.all(np.isfinite(X), 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            srel = np.where(tracked & np.isfinite(A["sigma"]), A["sigma"] / np.where(tracked, A["rho"], 1.0), np.inf)
        out = {}
        say("   subset: tracked features | per bound on sigma^/rho^ (0.5, 0.75, 1, 1.5, 2, 3, 5, 10 %, none): "
            "features kept; cells; share right")
        for sname, fn in SUBSETS:
            sub = tracked & fn(A)
            rows = []
            for b in sa.BOUNDS:
                keep = sub & (srel <= (np.inf if b is None else b))
                r = sa.unconfirmed(X[keep], A["j"][keep], per_ref, truth, fan, rep)
                rows.append({"bound": b, "features": int(keep.sum()), "cells": r["cells"], "right": r["right"]})
            out[sname] = {"tracked": int(sub.sum()), "curve": rows}
            say(f"   {sname}: {int(sub.sum()):,} tracked")
            say("      " + "; ".join(
                f"{'none' if r['bound'] is None else format(100 * r['bound'], '.2g') + ' %'}: {r['features']:,} / "
                f"{r['cells']:,} / {'-' if r['right'] is None else format(100 * r['right'], '.2f') + ' %'}"
                for r in rows))
        ref_curve = ref_rec["paths"][name]["curve"]
        ok = all(r["cells"] == q["cells"] and r["features"] == q["features"]
                 and ((r["right"] is None and q["right"] is None) or abs(r["right"] - q["right"]) < 1e-12)
                 for r, q in zip(out["all"]["curve"], ref_curve))
        far, q_none = out["true edge > 12 px"]["curve"][-1], ref_curve[-1]
        ctrl_fails = far["cells"] != q_none["cells"] or abs(far["right"] - q_none["right"]) > 1e-12
        rec["checks"].append({"check": f"the all-features row reproduces {STEP_A}'s curve ({name})", "ok": bool(ok),
                              "control": "features > 12 px from a true edge, no bound: must differ",
                              "control_fails": bool(ctrl_fails)})
        say(f"   {'PASS' if ok else 'FAIL'} the all-features row reproduces {STEP_A}'s curve at every bound; control "
            f"(> 12 px from a true edge, no bound: {far['cells']:,} cells, {100 * far['right']:.2f} %): "
            f"{'differs, as it must' if ctrl_fails else 'SAME'}")
        rec["paths"][name] = out
    rec.update({"computed_by": {"deep-motion": {"commit": git, "deep_motion_clean": not dirty}}, "machine": "as run",
                "seconds": round(time.perf_counter() - t0, 1)})
    say(f"== {rec['seconds']} s; deep-motion {git[:7]} (deep/, motion/ clean: {not dirty})")
    if a.out:
        p = Path(a.out)
        p.write_text("\n".join(lines) + "\n")
        p.with_suffix(".json").write_text(json.dumps(rec, indent=1, default=float))
    return 0 if all(c["ok"] and c.get("control_fails", True) for c in rec["checks"]) else 1


if __name__ == "__main__":
    sys.exit(main())
