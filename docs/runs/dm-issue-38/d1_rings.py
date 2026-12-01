"""#38, Code: D1's calibration by the distance to the nearest depth edge and by sector, over every reference (diagnostic,
not a check; reads the truth; no setting changed; d1_cause.py's part 4 at all twelve references).

MF1 runs as stage15 runs it (deep/mflow.py's detect, SETTINGS, the measured noise; no controls). Each detected feature is
classed by the nearest depth edge (deep/mflow.py's ratio test on the true range at +/-2 px, D1's edge class; at +/-4 and
+/-7 px) and by S2's sector of psi; the table gives the calibrated share (|rho^ - rho| <= 1.96 sigma^) and the count.

    .venv/bin/python docs/runs/dm-issue-38/d1_rings.py --out docs/runs/dm-issue-38/d1_rings.txt
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from deep import assess as asx, e2e, mflow as mf, standard as sd  # noqa: E402

PATHS = {"straight": ("runs/r3-straight", "runs/r3-straight-1024"), "turn": ("runs/r3-turn", "runs/r3-turn-1024")}
RINGS = ("edge within 2 px (D1's edge class)", "edge within 3-4 px", "edge within 5-7 px", "no edge within 7 px")


def edge_within(rng, r):
    mx, mn = np.zeros(rng.shape), np.full(rng.shape, np.inf)
    for dr in range(-r, r + 1):
        for dc in range(-r, r + 1):
            sh = mf._shift(rng, dr, dc)
            mx, mn = np.fmax(mx, sh), np.fmin(mn, sh)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (mx / mn) > mf.mt.EDGE_RATIO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    s = mf.SETTINGS
    rec, lines = {"settings": s, "paths": {}}, []
    say = lambda m: (print(m, flush=True), lines.append(m))
    secs = list(sd.SECTORS)
    for name, (r128, r1024) in PATHS.items():
        from deep import oracle as orc
        _, L = orc.load(r128)
        refs = asx.references(len(L))
        l128, truth, _, _ = e2e.render_path(r128, refs=refs)
        l1024, _, _, _ = e2e.render_path(r1024, refs=refs)
        cnt = {(r, k): [0, 0] for r in RINGS + ("all",) for k in secs + ["all"]}
        for j in refs:
            c = np.asarray(l1024[j][1], float)
            nz = mf.noise_model(np.asarray(l1024[j][3], float), np.asarray(l128[j][3], float), s)
            o = mf.detect(l1024, j, nz, s)
            rng, e2 = mf._truth_arrays(truth, j, c)
            e4, e7 = edge_within(rng, 4), edge_within(rng, 7)
            det = o["detected"] & np.isfinite(rng)
            with np.errstate(invalid="ignore"):
                cal = np.abs(o["rho"] - 1.0 / rng) <= s["cov_z"] * o["sigma"]
            ring = {RINGS[0]: e2, RINGS[1]: ~e2 & e4, RINGS[2]: ~e4 & e7, RINGS[3]: ~e7, "all": np.ones_like(e2)}
            for k in secs + ["all"]:
                lo, hi = sd.SECTORS[k] if k != "all" else (-1.0, 999.0)
                ms = det & (o["psi"] >= lo) & (o["psi"] < hi)
                for r, mr in ring.items():
                    m = ms & mr
                    cnt[(r, k)][0] += int(m.sum())
                    cnt[(r, k)][1] += int((m & cal).sum())
            say(f"[d1_rings] {name} reference {j}: {int(det.sum())} detected")
        tab = {r: {k: {"detected": cnt[(r, k)][0],
                       "calibrated": (cnt[(r, k)][1] / cnt[(r, k)][0]) if cnt[(r, k)][0] else None}
                   for k in secs + ["all"]} for r in RINGS + ("all",)}
        # the cumulative classes: beyond 2 px and beyond 4 px of any depth edge
        for lab, rs in (("beyond 2 px of any depth edge", RINGS[1:]), ("beyond 4 px of any depth edge", RINGS[2:])):
            tab[lab] = {}
            for k in secs + ["all"]:
                n = sum(cnt[(r, k)][0] for r in rs)
                ok = sum(cnt[(r, k)][1] for r in rs)
                tab[lab][k] = {"detected": n, "calibrated": ok / n if n else None}
        rec["paths"][name] = {"references": refs, "table": tab}
        say(f"== {name}: calibrated share (detected) by the nearest depth edge (rows) and sector of psi (columns)")
        say("| | " + " | ".join(secs) + " | all |")
        say("|---|" + "---|" * (len(secs) + 1))
        for r, row in tab.items():
            cells = [f"{v['calibrated']:.3f} ({v['detected']:,})" if v["detected"] else "- (0)"
                     for v in (row[k] for k in secs + ["all"])]
            say(f"| {r} | " + " | ".join(cells) + " |")
        n_all = tab["all"]["all"]["detected"]
        misses = n_all - round(tab["all"]["all"]["calibrated"] * n_all)
        for r in RINGS:
            v = tab[r]["all"]
            mr = v["detected"] - round(v["calibrated"] * v["detected"]) if v["detected"] else 0
            say(f"  {r}: {v['detected'] / n_all:.3f} of the detected, {mr / max(misses, 1):.3f} of the misses")
    if a.out:
        Path(a.out).write_text("\n".join(lines) + "\n")
        Path(a.out).with_suffix(".json").write_text(json.dumps(rec, indent=1, default=float))


if __name__ == "__main__":
    main()
