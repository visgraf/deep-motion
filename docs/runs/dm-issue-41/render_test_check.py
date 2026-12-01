"""#41, the render test: what the floor-diffuse renders changed against R3's turn (Code; a diagnostic of the renders).

1. The same path: each look's pose (c, R, s) and geometry (distance, instance) equal the original's, at every look of
   both renders (128 and 1024 spp). Fails on any difference.
2. The pipeline reproduces the original renders: looks 50-52 of the original scene rendered again at 82ef388 (same
   seeds) against the stored ones; the rms difference against the render noise (rms of the 128 - 1024 spp image).
   Fails above 1 % of the noise.
3. What the change did, per look of the 128-spp render against the original: the rms difference on the floor's pixels
   (instance 178) and on the rest, against the noise, and the floor's mean luminance change. The control that must
   fail: the floor's pixels must differ beyond check 2's level (else the change did not reach the render).

    .venv/bin/python docs/runs/dm-issue-41/render_test_check.py --out docs/runs/dm-issue-41/render_test_check.txt
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "external" / "fov-render"))
from deep import match as mt  # noqa: E402
from deep import oracle as orc  # noqa: E402

PAIRS = {"128": ("runs/r3-turn", "runs/r3-turn-floordiffuse"), "1024": ("runs/r3-turn-1024", "runs/r3-turn-floordiffuse-1024")}
REPRO = "runs/r3-turn-repro"
FLOOR = 178
REPRO_TOL = 0.01


def lum(rec):
    return rec.value.astype(np.float64) @ mt.LUM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    lines, rec = [], {}
    say = lambda m: (print(m, flush=True), lines.append(m))
    ok_all = True

    # 1. the same path and geometry
    rec["same_path"] = {}
    for spp, (orig, var) in PAIRS.items():
        _, A = orc.load(orig)
        _, B = orc.load(var)
        bad = []
        if len(A) != len(B):
            bad.append(f"{len(A)} looks against {len(B)}")
        for k, ((pa, ca, Ra, sa), (pb, cb, Rb, sb)) in enumerate(zip(A, B)):
            if not (np.array_equal(ca, cb) and np.array_equal(Ra, Rb) and sa == sb):
                bad.append(f"look {k}: pose")
                continue
            ra, rb = orc.record(pa), orc.record(pb)
            if not (np.array_equal(ra.distance_m, rb.distance_m, equal_nan=True)
                    and np.array_equal(ra.instance_id, rb.instance_id)):
                bad.append(f"look {k}: geometry")
        rec["same_path"][spp] = {"looks": len(B), "differences": bad, "ok": not bad}
        ok_all &= not bad
        say(f"== 1. {spp} spp: {len(B)} looks; the same poses and geometry as {orig}: {not bad} {bad[:5]}")

    # 2. reproducibility
    _, R = orc.load(REPRO)
    first = json.loads((Path(REPRO) / "run.json").read_text())["looks_of_path"][0]
    _, A = orc.load(PAIRS["128"][0])
    _, H = orc.load(PAIRS["1024"][0])
    rec["reproducibility"] = {}
    for i, (pr, cr, Rr, _) in enumerate(R):
        k = first + i
        assert np.array_equal(cr, A[k][1]) and np.array_equal(Rr, A[k][2]), f"look {k}: not the original's pose"
        vr, va, vh = (orc.record(p).value.astype(np.float64) for p in (pr, A[k][0], H[k][0]))
        okp = np.isfinite(vr).all(-1) & np.isfinite(va).all(-1) & np.isfinite(vh).all(-1)
        d = float(np.sqrt(np.mean((vr - va)[okp] ** 2)))
        noise = float(np.sqrt(np.mean((va - vh)[okp] ** 2)))
        r = {"rms_diff": d, "rms_noise": noise, "ratio": d / noise, "bitwise": bool(np.array_equal(vr, va)),
             "ok": d / noise <= REPRO_TOL}
        rec["reproducibility"][k] = r
        ok_all &= r["ok"]
        say(f"== 2. look {k}: the original scene rendered again: rms difference {d:.2e} against the noise {noise:.2e} "
            f"({d / noise:.1e}; bitwise {r['bitwise']}); within {REPRO_TOL:.0%} of the noise: {r['ok']}")
    repro_max = max(r["ratio"] for r in rec["reproducibility"].values())

    # 3. what the change did (128 spp, every look)
    _, B = orc.load(PAIRS["128"][1])
    per = []
    for k in range(len(A)):
        ra, rb, rh = orc.record(A[k][0]), orc.record(B[k][0]), orc.record(H[k][0])
        la, lb, lh = lum(ra), lum(rb), lum(rh)
        okp = np.isfinite(la) & np.isfinite(lb) & np.isfinite(lh)
        fl = okp & (np.asarray(ra.instance_id) == FLOOR)
        ot = okp & ~fl
        noise = float(np.sqrt(np.mean((la - lh)[okp] ** 2)))
        per.append({"look": k, "floor_px": int(fl.sum()),
                    "floor_rms_over_noise": float(np.sqrt(np.mean((lb - la)[fl] ** 2)) / noise) if fl.any() else None,
                    "rest_rms_over_noise": float(np.sqrt(np.mean((lb - la)[ot] ** 2)) / noise),
                    "floor_mean_change": float(lb[fl].mean() / la[fl].mean() - 1) if fl.any() else None})
    fr = np.array([p["floor_rms_over_noise"] for p in per if p["floor_rms_over_noise"] is not None])
    rr = np.array([p["rest_rms_over_noise"] for p in per])
    mc = np.array([p["floor_mean_change"] for p in per if p["floor_mean_change"] is not None])
    control = bool(fr.min() > 10 * repro_max)
    rec["change"] = {"per_look": per, "floor_rms_over_noise": [float(fr.min()), float(np.median(fr)), float(fr.max())],
                     "rest_rms_over_noise": [float(rr.min()), float(np.median(rr)), float(rr.max())],
                     "floor_mean_change": [float(mc.min()), float(np.median(mc)), float(mc.max())],
                     "control_floor_changed": control}
    ok_all &= control
    say(f"== 3. 128 spp, {len(per)} looks: the floor's rms change over the noise min / median / max "
        f"{fr.min():.3f} / {np.median(fr):.3f} / {fr.max():.3f}; the rest's {rr.min():.3f} / {np.median(rr):.3f} / "
        f"{rr.max():.3f}; the floor's mean luminance change {mc.min():+.2%} / {np.median(mc):+.2%} / {mc.max():+.2%}")
    say(f"  control: the floor changed beyond 10 x check 2's largest ratio ({repro_max:.1e}) at every look: {control}")
    for k in (50, 80, 110, 140, 170, 200):
        p = per[k]
        say(f"  look {k}: floor {p['floor_px']:,} px, rms over noise {p['floor_rms_over_noise']:.3f}, mean "
            f"{p['floor_mean_change']:+.2%}; the rest {p['rest_rms_over_noise']:.3f}")
    rec["ok"] = bool(ok_all)
    say(f"== all: {ok_all}")
    if a.out:
        Path(a.out).write_text("\n".join(lines) + "\n")
        Path(a.out).with_suffix(".json").write_text(json.dumps(rec, indent=1))
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
