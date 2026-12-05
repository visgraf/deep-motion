"""#43, P-D28 (Luiz, 2026-12-05, in Chat: "Yes, agreed with (a)"): MF3c's first candidate, the occluding edge located at
pixel scale and only its far side refused. A post-hoc screen on MF1's seeds in the sandbox rooms; Chat sandbox, not
gated: it reads the truth to measure and decides nothing.

What is left after MF1c (P-D27): its 6 px zone around the flow's jumps removes the edge band. In it, the near side's
features are mostly right (R3, 0-1 px: 82-84 % within 10 %), and the far side's read the near surface's depth. Own
support (3 x 3 over 9 x 9) cleans 2-4 px beyond the edge but not the edge itself, because there the near surface's
texture lies inside the feature's own 3 x 3 (own_support_r3.txt). The same idea at pixel scale: a pixel on the far side
of an occluding edge carries little of the texture its window measured, and a pixel on the textured side carries its
share. The edge is located where the image's own texture stops.

    pixel support P(x) = E(x) / mean_{9x9} E,  E = |grad|^2 by central differences on the look (raw, or blurred 0.5 px)
Candidates (keep masks over MF1's detected features before any zone):
    no zone; MF1b (zone 12 px); zone 6 px; MF1c (zone 6 px + own support >= 0.04)
    oracle: refuse the far side within 4 px of a sharp true edge (a bound; reads the truth)
    P: outside MF1b's 12 px zone keep (MF1b's set); inside it, keep where P >= t, outside a small zone of z px around the
       jumps (z 0 or 2), at blur 0 or 0.5 px, t 0.1-0.5
    S: the same with MF1c's own support (3 x 3) in place of P; S & P: both
Judged with S2's surface metric (within 10 % of the true range at any pixel of the 3 x 3), by the sharp edge's
distance (0-1, 2-4, 5-12, > 12 px) and side ("far": a surface 5 % nearer within 6 px; "near": none), in three rooms:
FlatWallRoom (textured panels before near-flat walls, R3's sign), FlatPanelRoom (the inverse) and the step-edge room
(texture on both sides). References 50 and 100.

    .venv/bin/python docs/runs/dm-issue-43/side_screen.py --out docs/runs/dm-issue-43/side_screen.txt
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
from deep import match as mt, medges as me, mflow as mf, mtrack as mk, straight as st  # noqa: E402

ROOMS = {"walls": lambda: me.FlatWallRoom("line", cache="runs/stage15-dry/room", noise=False, amp=0.1),
         "panels": lambda: me.FlatPanelRoom("line", cache="runs/stage15-dry/room", noise=False, amp=0.1),
         "step-edge": lambda: me.EdgeRoom("line", cache="runs/stage15-dry/room", noise=False)}
GROUPS = ("0-1 px, far", "0-1 px, near", "2-4 px, far", "2-4 px, near", "5-12 px", "> 12 px")
P_BLUR, P_T, P_ZONE = (0.0, 0.5), (0.1, 0.2, 0.3, 0.5), (0, 2)
SIDE_HALF, SIDE_RATIO = 6, 1.05
lines = []


def say(m=""):
    print(m, flush=True)
    lines.append(m)


def pixel_support(I, blur):
    B = np.asarray(I, np.float64) if blur == 0 else mt._gauss(np.asarray(I, np.float64), blur)
    gx = 0.5 * (mf._shift(B, 0, 1) - mf._shift(B, 0, -1))
    gy = 0.5 * (mf._shift(B, 1, 0) - mf._shift(B, -1, 0))
    E = gx * gx + gy * gy
    with np.errstate(invalid="ignore", divide="ignore"):
        return E / (mf._box(E, 4) / 81.0)


def screen(room, j):
    t0 = time.perf_counter()
    sig = st.DRY_NOISE["1024"]
    hi = mk._room_imgs(room, sig, 1)
    lo = mk._room_imgs(room, sig * np.sqrt(8), 2)
    _, c, R, I, _ = hi[j]
    c = np.asarray(c, float)
    s = mf.SETTINGS_B
    nz = mf.noise_model(np.asarray(I, float), np.asarray(lo[j][3], float), s)
    o = mf.detect(hi, j, nz, s)
    rng = mk._truth_range({j: room.truth(j)}, j, c)
    H, W = rng.shape
    ed = np.minimum(me.edge_distance(rng, rmax=12), 13)
    localmin = -mf._maxf(np.where(np.isfinite(rng), -rng, -np.inf), SIDE_HALF)
    farmap = rng > SIDE_RATIO * localmin
    det0 = o["detected_before_zone"] & (o["rho"] > 0) & np.isfinite(rng)
    r_, c_ = np.nonzero(det0)
    jump = o["jump"].astype(np.float64)
    zone = {z: (mf._maxf(jump, z) > 0)[r_, c_] if z else np.zeros(len(r_), bool) for z in (0, 2, 6, 12)}
    S = mf.own_support(I, mf.SETTINGS_C)[r_, c_]
    with np.errstate(invalid="ignore"):
        S_ok = np.isfinite(S) & (S >= 0.04)
    P = {b: pixel_support(I, b)[r_, c_] for b in P_BLUR}
    cls = ed[r_, c_]
    far = farmap[r_, c_]
    nb3 = np.stack([rng[np.clip(r_ + dr, 0, H - 1), (c_ + dc) % W] for dr in (-1, 0, 1) for dc in (-1, 0, 1)], -1)
    with np.errstate(invalid="ignore", divide="ignore"):
        rel = np.abs((1.0 / o["rho"][r_, c_])[:, None] / nb3 - 1.0)
    right = np.nanmin(np.where(np.isfinite(rel), rel, np.inf), axis=1) <= 0.10
    grp = {"0-1 px, far": (cls <= 1) & far, "0-1 px, near": (cls <= 1) & ~far,
           "2-4 px, far": (cls >= 2) & (cls <= 4) & far, "2-4 px, near": (cls >= 2) & (cls <= 4) & ~far,
           "5-12 px": (cls >= 5) & (cls <= 12), "> 12 px": cls > 12}
    out12 = ~zone[12]
    cand = {"no zone": np.ones(len(r_), bool), "MF1b (zone 12 px)": out12, "zone 6 px": ~zone[6],
            "MF1c (zone 6 px + S)": ~zone[6] & S_ok, "oracle: far side within 4 px refused": ~(far & (cls <= 4))}
    for z in P_ZONE:
        cand[f"S inside the 12 px zone, zone {z} px"] = out12 | (~zone[z] & S_ok)
        for b in P_BLUR:
            for t in P_T:
                with np.errstate(invalid="ignore"):
                    pk = np.isfinite(P[b]) & (P[b] >= t)
                cand[f"P(blur {b:g}) >= {t:g} inside, zone {z} px"] = out12 | (~zone[z] & pk)
                cand[f"S & P(blur {b:g}) >= {t:g} inside, zone {z} px"] = out12 | (~zone[z] & pk & S_ok)
    res = {}
    for k, keep in cand.items():
        row = {"kept": int(keep.sum()), "right": int((keep & right).sum()), "wrong": int((keep & ~right).sum()),
               "wrong_within_4": int((keep & ~right & (cls <= 4)).sum()),
               "right_within_4": int((keep & right & (cls <= 4)).sum())}
        for g, m in grp.items():
            mm = keep & m
            row[g] = (float(mm.sum() / max(m.sum(), 1)), float(right[mm].mean()) if mm.sum() >= 20 else None)
        res[k] = row
    sides = {g: {"n": int(m.sum()), "MF1_right": float(right[m].mean()) if m.sum() >= 20 else None,
                 "P_median": {str(b): float(np.nanmedian(P[b][m])) if m.sum() else None for b in P_BLUR},
                 "S_median": float(np.nanmedian(S[m])) if m.sum() else None} for g, m in grp.items()}
    return {"reference": j, "features": int(len(r_)), "groups": sides, "candidates": res,
            "seconds": round(time.perf_counter() - t0, 1)}


def show(room, r):
    f = lambda x: "-" if x is None else f"{x:.2f}"
    say(f"== {room}, reference {r['reference']}: {r['features']:,} features MF1 detects before any zone "
        f"({r['seconds']:.0f} s)")
    say("   groups: n; MF1 right (S2's metric); median P at blur 0 / 0.5; median S")
    for g, v in r["groups"].items():
        say(f"      {g:>13}: {v['n']:,}; {f(v['MF1_right'])}; {f(v['P_median']['0.0'])} / {f(v['P_median']['0.5'])}; "
            f"{f(v['S_median'])}")
    say("   candidate: kept / wrong (within 4 px) / right within 4 px | share kept, share right: " + " | ".join(GROUPS))
    for k, v in r["candidates"].items():
        say(f"   {k:>40}: {v['kept']:,} / {v['wrong']:,} ({v['wrong_within_4']:,}) / {v['right_within_4']:,} | "
            + " | ".join(f"{v[g][0]:.2f}, {f(v[g][1])}" for g in GROUPS))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rooms", nargs="*", default=list(ROOMS))
    ap.add_argument("--refs", nargs="*", type=int, default=[50, 100])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t0 = time.perf_counter()
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "deep", "motion"], capture_output=True, text=True,
                                cwd=ROOT).stdout.strip())
    rec = {"script": "docs/runs/dm-issue-43/side_screen.py", "machine": "Chat sandbox", "rooms": {}}
    for room in a.rooms:
        rm = ROOMS[room]()
        rec["rooms"][room] = {}
        for j in a.refs:
            r = screen(rm, j)
            rec["rooms"][room][j] = r
            show(room, r)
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
