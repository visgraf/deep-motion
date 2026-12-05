"""#43, MF3a, Code's addendum: the flow-jump ring crossed with the distance to the true depth edge, from the per-feature
arrays edge_zone_cost.py saved (runs/mf3a/edge_zone_cost_{straight,turn}.npz). It reads the truth's classes already in
the arrays, judges nothing and changes no setting.

Per cell of the cross-tab (features with a true range): the seeds, their share of the ring, T1's share tracked, and over
the tracked ones T1's share within 10 %, its calibration (|rho - rho_true| <= 1.96 sigma^) and its median signed error
rho / rho_true - 1 (rho is inverse range, so + means estimated too near: a background feature taking the foreground's
flow reads +). The jump ring is what each variant adds: 12 px keeps "> 12", 6 px adds "7-12", no zone adds "3-6" and
"<= 2".

The check: the cross-tab's margins over the ring reproduce edge_zone_cost_r3.json's by_true_edge (seeds, tracked share,
within 10 %, calibrated), exactly. Control: the same margins with the true-edge classes permuted at random must not.

    .venv/bin/python docs/runs/dm-issue-43/edge_zone_crosstab.py --out docs/runs/dm-issue-43/edge_zone_crosstab_r3.txt
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
REC = "docs/runs/dm-issue-43/edge_zone_cost_r3.json"
RINGS = ("jump <= 2 px", "jump 3-6 px", "jump 7-12 px", "jump > 12 px (MF1b keeps)")
TEDGE = ("true edge <= 2 px", "true edge 3-4 px", "true edge 5-12 px", "true edge > 12 px")
lines = []


def say(m=""):
    print(m, flush=True)
    lines.append(m)


def stats(A, m, tracked, rel, cal):
    t = tracked & m
    return {"seeds": int(m.sum()), "tracked_share": float(t.sum() / max(m.sum(), 1)),
            "t1_within_10pc": float(np.mean(np.abs(rel[t]) <= 0.10)) if t.any() else None,
            "t1_calibrated": float(np.mean(cal[t])) if t.any() else None,
            "t1_median_signed": float(np.median(rel[t])) if t.any() else None}


def margins(A, tedge, has, tracked, rel, cal):
    return {nm: stats(A, has & (tedge == i), tracked, rel, cal) for i, nm in enumerate(TEDGE)}


def same(mine, rec):
    keys = ("seeds", "tracked_share", "t1_within_10pc", "t1_calibrated")
    return all(mine[nm][k] == rec[nm][k] for nm in TEDGE for k in keys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arrays", default="runs/mf3a")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rec = json.loads((ROOT / REC).read_text())
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    out = {"script": "docs/runs/dm-issue-43/edge_zone_crosstab.py", "record": REC, "paths": {}, "checks": []}
    f = lambda x, d=3: "-" if x is None else f"{x:.{d}f}"
    for name in ("straight", "turn"):
        A = dict(np.load(ROOT / a.arrays / f"edge_zone_cost_{name}.npz"))
        has = np.isfinite(A["rt"])
        tracked = (A["rungs"] >= 1) & np.isfinite(A["rho"]) & has
        with np.errstate(invalid="ignore", divide="ignore"):
            rel = A["rho"] / A["rt"] - 1
            cal = np.abs(A["rho"] - A["rt"]) <= 1.96 * A["sigma"]
        mine = margins(A, A["tedge"], has, tracked, rel, cal)
        ok = same(mine, rec["paths"][name]["by_true_edge"])
        perm = np.random.default_rng(0).permutation(A["tedge"])
        ctrl = same(margins(A, perm, has, tracked, rel, cal), rec["paths"][name]["by_true_edge"])
        out["checks"].append({"check": f"the margins reproduce {REC}'s by_true_edge ({name})", "ok": bool(ok),
                              "control": "true-edge classes permuted at random: must not reproduce",
                              "control_fails": not ctrl})
        tab = {}
        say(f"== {name}: {int(has.sum()):,} features with a true range; "
            f"{'PASS' if ok else 'FAIL'} margins reproduce the record's by_true_edge; "
            f"control (permuted): {'does not reproduce, as it must' if not ctrl else 'REPRODUCES'}")
        say("   jump ring x true edge: seeds (share of the ring) | tracked | T1 within 10 %, calibrated, "
            "median signed error (+ = too near)")
        for i, rn in enumerate(RINGS):
            nring = int((has & (A["ring"] == i)).sum())
            tab[rn] = {}
            for t, tn in enumerate(TEDGE):
                st = stats(A, has & (A["ring"] == i) & (A["tedge"] == t), tracked, rel, cal)
                st["share_of_ring"] = st["seeds"] / max(nring, 1)
                tab[rn][tn] = st
                sg = "-" if st["t1_median_signed"] is None else f"{st['t1_median_signed']:+.4f}"
                say(f"   {rn:>26} x {tn:<18}: {st['seeds']:>7,} ({f(st['share_of_ring'])}) | "
                    f"{f(st['tracked_share'])} | {f(st['t1_within_10pc'])}, {f(st['t1_calibrated'])}, {sg}")
        near = has & (A["tedge"] == 0)
        kept = {"zone 12 px (MF1b)": A["ring"] == 3, "zone 6 px": A["ring"] >= 2, "no zone": np.ones(len(has), bool)}
        keep_near = {k: int((near & v).sum()) for k, v in kept.items()}
        say(f"   features within 2 px of a true edge: {int(near.sum()):,}; kept by "
            + "; ".join(f"{k}: {v:,} ({v / max(near.sum(), 1):.3f})" for k, v in keep_near.items()))
        out["paths"][name] = {"features_with_truth": int(has.sum()), "crosstab": tab, "margins": mine,
                              "true_edge_le2_kept": keep_near, "true_edge_le2": int(near.sum())}
    out["computed_by"] = {"deep-motion": {"commit": git}}
    if a.out:
        p = Path(a.out)
        p.write_text("\n".join(lines) + "\n")
        p.with_suffix(".json").write_text(json.dumps(out, indent=1))
    return 0 if all(c["ok"] and c["control_fails"] for c in out["checks"]) else 1


if __name__ == "__main__":
    sys.exit(main())
