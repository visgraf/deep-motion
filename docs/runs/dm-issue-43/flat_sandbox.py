"""#43, P-D24 (Luiz, 2026-12-05, in Chat): does the sandbox reproduce R3's edge errors? Chat sandbox, not gated: it
reads the truth to measure and judges nothing.

The step-edge room (edge_sandbox.txt) did not: its panels carried the walls' texture, so their outlines were hardly
intensity edges, and MF1 found 43-91 features within 1 px of one (0.07 %), mostly right. On R3 (edge_classes_r3.txt),
191,847 of 762,893 tracked features (straight) lie within 1 px of a sharp edge, 48-49 % within 10 %, +5.9 to +6.6 %
too near, and the damage falls off over about 4 px (3-4 px: 75-79 %; 5-12 px: 94-95 %).

The room: deep/medges.py FlatPanelRoom: the same four panels made nearly flat (albedo 0.80, 0.22, 0.78, 0.25; the
walls' texture deviation x amp, 0.1 here) against the textured walls (f_hi 30 /m, ss 4); the line, references 50 and
100, the dry runs' noise. MF1 (SETTINGS_B, before its zone) and T1 (MF2 as merged, P-D19's sigma^ model) on every
detected feature within 12 px of a sharp edge (adjacent-pixel range jump > 1.10) and a sample of 5,000 elsewhere.

Reported, by the distance to the sharp edge (0-1, 2, 3-4, 5-12, > 12 px):
- the features' counts (all detected) and the share MF1b's zone rejects;
- MF1's seeds and T1: the share within 10 %, the median signed error (> 0: too near), T1's calibration at 1.96 sigma^;
- within 4 px of an edge, by side: "near" (the feature's true range is within 5 % of the smallest in its 5 x 5) or
  "far" (it is not: the window holds a nearer surface). Fattening predicts the far side's features read too near.

The sandbox reproduces R3's edge errors if, at 0-1 px, T1 is within 10 % for at most 70 % of its features and reads
too near by a median of at least +2 %, with at least 200 such features per reference (declared before the run).

    .venv/bin/python docs/runs/dm-issue-43/flat_sandbox.py --out docs/runs/dm-issue-43/flat_sandbox.txt
    .venv/bin/python docs/runs/dm-issue-43/flat_sandbox.py --room walls --out docs/runs/dm-issue-43/flat_walls_sandbox.txt

Run 1 (FlatPanelRoom, 38d6656): edge damage at 0-2 px but the opposite sign to R3 (the flat panels' edge pixels read
the textured walls' depth, -48 to -51 %): not reproduced. Run 2 is the inverse room, FlatWallRoom (deep/medges.py),
under the same declared test.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from deep import medges as me, mflow as mf, mtrack as mk, straight as st  # noqa: E402

SIGMA = "docs/runs/dm-issue-41/sigma-model/sigma_model_r3.json"
CLASSES = (("0-1 px", 0, 1), ("2 px", 2, 2), ("3-4 px", 3, 4), ("5-12 px", 5, 12), ("> 12 px", 13, 99))
NEAR, FAR_SAMPLE, SIDE_RATIO = 12, 5000, 1.05
REPRO = {"within_10pc_max": 0.70, "median_signed_min": 0.02, "n_min": 200}
lines = []


def say(m=""):
    print(m, flush=True)
    lines.append(m)


def tracker_settings():
    rec = json.loads((ROOT / SIGMA).read_text())
    return dict(mk.TRACK, sigma_model=("M2+Q", rec["fitted"]["M2+Q"]))


def stats(est, rt, keep, sig=None):
    m = keep & np.isfinite(est)
    if m.sum() < 20:
        return {"n": int(m.sum())}
    rel = est[m] / rt[m] - 1.0
    out = {"n": int(m.sum()), "within_10pc": float(np.mean(np.abs(rel) <= 0.10)),
           "median_signed": float(np.median(rel)), "median_abs": float(np.median(np.abs(rel)))}
    if sig is not None:
        out["calibrated"] = float(np.mean(np.abs(est[m] - rt[m]) <= 1.96 * sig[m]))
    return out


def run_reference(room, j, s):
    t0 = time.perf_counter()
    sig = st.DRY_NOISE["1024"]
    hi = mk._room_imgs(room, sig, 1)
    lo = mk._room_imgs(room, sig * np.sqrt(8), 2)
    _, c, R, I, _ = hi[j]
    c = np.asarray(c, float)
    nz = mf.noise_model(np.asarray(I, float), np.asarray(lo[j][3], float), mf.SETTINGS_B)
    o = mf.detect(hi, j, nz, mf.SETTINGS_B)
    rng = mk._truth_range({j: room.truth(j)}, j, c)
    ed = me.edge_distance(rng, rmax=NEAR)
    localmin = -mf._maxf(np.where(np.isfinite(rng), -rng, -np.inf), 2)
    far_side = rng > SIDE_RATIO * localmin
    det0 = o["detected_before_zone"] & (o["rho"] > 0) & np.isfinite(rng)
    r_all, c_all = np.nonzero(det0)
    rt_all = 1.0 / rng[r_all, c_all]
    cls_all = np.minimum(ed[r_all, c_all], 13)
    zone_all = o["zone"][r_all, c_all]
    counts = {nm: int(((cls_all >= a) & (cls_all <= b)).sum()) for nm, a, b in CLASSES}
    zone_share = {nm: float(np.mean(zone_all[(cls_all >= a) & (cls_all <= b)])) for nm, a, b in CLASSES
                  if ((cls_all >= a) & (cls_all <= b)).any()}
    near = np.flatnonzero(cls_all <= NEAR)
    far = np.flatnonzero(cls_all > NEAR)
    far = np.sort(np.random.default_rng(j).choice(far, min(FAR_SAMPLE, len(far)), replace=False))
    sel = np.sort(np.concatenate([near, far]))
    rr, cc, rt, cls = r_all[sel], c_all[sel], rt_all[sel], cls_all[sel]
    side = far_side[rr, cc]
    seeds = {"rows": rr, "cols": cc, "rho0": o["rho"][rr, cc], "sig0": o["sigma"][rr, cc],
             "sig0_noise": o["sigma_noise"][rr, cc]}
    tr = mk.track_reference(hi, j, nz, seeds, s=s, mode="real", imgs={})
    tracked = (tr["rungs"] >= 1) & np.isfinite(tr["rho"]) & (tr["rho"] > 0)
    est = {"MF1": seeds["rho0"], "T1": np.where(tracked, tr["rho"], np.nan)}
    sg = {"MF1": seeds["sig0"], "T1": tr["sigma"]}
    by_class, by_side = {}, {}
    for tier in ("MF1", "T1"):
        by_class[tier] = {nm: stats(est[tier], rt, (cls >= a) & (cls <= b), sg[tier]) for nm, a, b in CLASSES}
        by_side[tier] = {f"{nm}, {sn}": stats(est[tier], rt, (cls >= a) & (cls <= b) & (side == sv), sg[tier])
                         for nm, a, b in CLASSES[:3] for sn, sv in (("near side", False), ("far side", True))}
    t1 = by_class["T1"]["0-1 px"]
    repro = (t1.get("n", 0) >= REPRO["n_min"] and t1.get("within_10pc", 1.0) <= REPRO["within_10pc_max"]
             and t1.get("median_signed", 0.0) >= REPRO["median_signed_min"])
    return {"reference": j, "detected": int(len(r_all)), "tracked_set": int(len(rr)), "tracked": int(tracked.sum()),
            "counts": counts, "zone_share": zone_share, "by_class": by_class, "by_side": by_side,
            "reproduces": bool(repro), "seconds": round(time.perf_counter() - t0, 1)}


def show(r):
    f = lambda x: "-" if x is None else f"{x:.2f}"
    say(f"== reference {r['reference']}: {r['detected']:,} detected by MF1 (before the zone), {r['tracked_set']:,} "
        f"tracked by T1 ({r['tracked']:,} with >= 1 rung; {r['seconds']:.0f} s)")
    say(f"   detected by distance to the sharp edge: {r['counts']}")
    say("   MF1b's zone rejects: " + ", ".join(f"{k} {100 * v:.0f} %" for k, v in r["zone_share"].items()))
    for tier in ("MF1", "T1"):
        say(f"   {tier} by class: n / within 10 % / median signed" + (" / calibrated" if tier == "T1" else ""))
        say("      " + " | ".join(
            f"{k} {v['n']:,}" + ("" if "within_10pc" not in v else
                                 f" / {f(v['within_10pc'])} / {v['median_signed']:+.4f}"
                                 + (f" / {f(v.get('calibrated'))}" if tier == "T1" else ""))
            for k, v in r["by_class"][tier].items()))
        say(f"   {tier} by side (near: the window's nearest surface; far: a nearer one is in the window):")
        say("      " + " | ".join(f"{k} {v['n']:,}" + ("" if "within_10pc" not in v else
                                                      f" / {f(v['within_10pc'])} / {v['median_signed']:+.4f}")
                                 for k, v in r["by_side"][tier].items()))
    say(f"   reproduces R3's edge errors (declared: at 0-1 px, T1 within 10 % <= {REPRO['within_10pc_max']:.0%}, median "
        f"signed >= {REPRO['median_signed_min']:+.0%}, n >= {REPRO['n_min']}): {'YES' if r['reproduces'] else 'NO'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", nargs="*", type=int, default=[50, 100])
    ap.add_argument("--amp", type=float, default=0.1)
    ap.add_argument("--room", choices=("panels", "walls"), default="panels",
                    help="panels: FlatPanelRoom (flat panels, textured walls); walls: FlatWallRoom (the inverse)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t0 = time.perf_counter()
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "deep", "motion"], capture_output=True, text=True,
                                cwd=ROOT).stdout.strip())
    s = tracker_settings()
    cls = me.FlatWallRoom if a.room == "walls" else me.FlatPanelRoom
    room = cls("line", cache="runs/stage15-dry/room", noise=False, amp=a.amp)
    rec = {"script": "docs/runs/dm-issue-43/flat_sandbox.py", "machine": "Chat sandbox", "room": a.room, "amp": a.amp,
           "albedo": me.FLAT_WALLS if a.room == "walls" else me.FLAT_ALBEDO, "settings": s, "detector": mf.SETTINGS_B, "classes": CLASSES, "repro": REPRO,
           "references": {}}
    for j in a.refs:
        r = run_reference(room, j, s)
        rec["references"][j] = r
        show(r)
    rec.update({"computed_by": {"deep-motion": {"commit": git, "deep_motion_clean": not dirty}},
                "seconds": round(time.perf_counter() - t0, 1)})
    say(f"== {rec['seconds']} s; deep-motion {git[:7]} (deep/, motion/ clean: {not dirty})")
    if a.out:
        p = Path(a.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(lines) + "\n")
        p.with_suffix(".json").write_text(json.dumps(rec, indent=1, default=float))


if __name__ == "__main__":
    main()
