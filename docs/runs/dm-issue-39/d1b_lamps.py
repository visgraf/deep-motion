"""#39, Code: the lamps under MF1b (reported, not gated; reads the truth; no setting changed). #38's d1_cause.py split
(part 5) at every reference of R3's two paths and the fresh path: the features within 7 px of a lamp pixel (the
reference's luminance >= 2 of the run's p99 scale; the lamps plateau at 2.56-2.68 on R3) before the edge zone and kept by
it, their count and calibrated share, against the rest. MF1b runs as stage15 --variant b runs it (deep/mflow.py's
detect with SETTINGS_B, the measured noise; no controls).

    .venv/bin/python docs/runs/dm-issue-39/d1b_lamps.py --out docs/runs/dm-issue-39/d1b_lamps.txt
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from deep import assess as asx, e2e, mflow as mf, oracle as orc  # noqa: E402

PATHS = {"straight": ("runs/r3-straight", "runs/r3-straight-1024"), "turn": ("runs/r3-turn", "runs/r3-turn-1024"),
         "fresh": ("runs/r4-fresh", "runs/r4-fresh-1024")}
LAMP, NEAR = 2.0, 7


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    s = mf.SETTINGS_B
    rec, lines = {"settings": s, "lamp_luminance": LAMP, "near_px": NEAR, "paths": {}}, []
    say = lambda m: (print(m, flush=True), lines.append(m))
    for name, (r128, r1024) in PATHS.items():
        _, L = orc.load(r128)
        refs = asx.references(len(L))
        l128, truth, _, _ = e2e.render_path(r128, refs=refs)
        l1024, _, _, _ = e2e.render_path(r1024, refs=refs)
        t = {k: [0, 0] for k in ("before, near a lamp", "before, not", "kept, near a lamp", "kept, not")}
        plateau = []
        for j in refs:
            c = np.asarray(l1024[j][1], float)
            nz = mf.noise_model(np.asarray(l1024[j][3], float), np.asarray(l128[j][3], float), s)
            o = mf.detect(l1024, j, nz, s)
            rng, _ = mf._truth_arrays(truth, j, c)
            hit = np.isfinite(rng)
            with np.errstate(invalid="ignore"):
                cal = np.abs(o["rho"] - 1.0 / rng) <= s["cov_z"] * o["sigma"]
            I = np.nan_to_num(np.asarray(l1024[j][3], float))
            lamp = I >= LAMP
            if lamp.any():
                plateau.append(float(np.bincount(np.round(I[lamp] * 1000).astype(int)).argmax() / 1000))
            near = mf._maxf(lamp.astype(np.float64), NEAR) > 0
            for lab, m in (("before", o["detected_before_zone"] & hit), ("kept", o["detected"] & hit)):
                for side, mm in ((", near a lamp", m & near), (", not", m & ~near)):
                    t[lab + side][0] += int(mm.sum())
                    t[lab + side][1] += int((mm & cal).sum())
            say(f"[d1b_lamps] {name} reference {j}: {int((o['detected'] & hit).sum())} kept, "
                f"{int((o['detected'] & hit & near).sum())} near a lamp")
        tab = {k: {"features": v[0], "calibrated": (v[1] / v[0]) if v[0] else None} for k, v in t.items()}
        rec["paths"][name] = {"references": refs, "lamp_plateaus": plateau, "table": tab}
        say(f"== {name}: lamp plateau (median over the references) {np.median(plateau) if plateau else None}")
        for k, v in tab.items():
            say(f"  {k}: {v['features']:,} features, calibrated "
                f"{'-' if v['calibrated'] is None else format(v['calibrated'], '.3f')}")
    if a.out:
        Path(a.out).write_text("\n".join(lines) + "\n")
        Path(a.out).with_suffix(".json").write_text(json.dumps(rec, indent=1, default=float))


if __name__ == "__main__":
    main()
