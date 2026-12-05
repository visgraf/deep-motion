"""#43, P-D30 (Luiz, 2026-12-05, in Chat: "Let's go with option (1)"): MF3d, depth edges as an output. First, as MF3a was
for the zone, a measurement on R3 (development) of what the tracker's estimates already say about where the depth
edges are. It reads MF3a's per-feature arrays (runs/mf3a/edge_zone_cost_{path}.npz) and the truth, changes no setting,
tracks nothing and judges nothing.

The truth, per reference: the sharp depth edges (an adjacent-pixel range jump > 1.10, medges.jump_pixels), and among
their pixels the occluding contour, the near side's (a pixel with an 8-neighbour whose range is > 1.10 times its own),
inside S2's ray set (MF1b's psi 15-165 deg, |lat| < 70 deg).

The detected edge pixels, three ways (each inside the ray set):
    MF1's jumps     MF1b's own map (mflow.edge_zone: two of MF1's detected features within 9 x 9 whose bounds
                    rho^ -/+ 2 sigma^ differ by more than 1.10): what MF1b's zone grows from
    T1's jumps 9x9  the same test on T1's tracked estimates (MF2, as in MF3a's arrays)
    T1's jumps 5x5  the same on a 5 x 5 window
Reported per path and way, over the references:
    precision at d   the share of detected pixels within d px (Chebyshev) of a true edge pixel (either side), d 2, 4, 6
    recall at d      the share of the occluding contour's pixels within d px of a detected pixel
    band             detected pixels per contour pixel
    support          for the contour pixels recalled at 4 px: the share with a tracked near-side feature within 2 px,
                     and with a tracked far-side feature 5-12 px away (the two ranges' sources; sides from the truth)
Control (must fail): each detected map shifted by 16 columns: its precision at 4 px must stay below the map's own.
Checks: the join of MF3a's arrays with the recomputed features (reference and true inverse range), with its control;
and the jump test: run on MF1's own estimates, t1_jumps must give MF1b's jump map (control: on 5 x 5 it differs).

    .venv/bin/python docs/runs/dm-issue-43/mf3d_r3.py --r3 --workers 12 --out docs/runs/dm-issue-43/mf3d_r3.txt
    .venv/bin/python docs/runs/dm-issue-43/mf3d_r3.py --dry --workers 2 --chat --out docs/runs/dm-issue-43/mf3d_dry.txt
"""
import argparse
import json
import multiprocessing as mp
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "external" / "fov-render"))
from deep import assess as asx, e2e, medges as me, mflow as mf, mtrack as mk  # noqa: E402

R3 = {"straight": ("runs/r3-straight", "runs/r3-straight-1024"), "turn": ("runs/r3-turn", "runs/r3-turn-1024")}
DS = (2, 4, 6)
SHIFT = 16
CTX = {}
lines = []


def say(m=""):
    print(m, flush=True)
    lines.append(m)


def dist_to(mask, rmax=7):
    """Chebyshev distance (px) of every pixel to the nearest True pixel of mask; rmax + 1 beyond rmax."""
    out = np.where(mask, 0, rmax + 1)
    grown = mask.astype(np.float64)
    for r in range(1, rmax + 1):
        grown = mf._maxf(grown, 1)
        out = np.where((out > rmax) & (grown > 0), r, out)
    return out


def t1_jumps(shape, rows, cols, rho, sigma, ok, h, s=mf.SETTINGS_B):
    """MF1b's jump test (mflow.edge_zone) on the tracked estimates at their pixels, over a (2h+1)^2 window."""
    k = s["edge_bound_z"]
    L = np.full(shape, -np.inf)
    U = np.full(shape, np.inf)
    L[rows[ok], cols[ok]] = rho[ok] - k * sigma[ok]
    U[rows[ok], cols[ok]] = rho[ok] + k * sigma[ok]
    maxL, minU = mf._maxf(L, h), -mf._maxf(-U, h)
    with np.errstate(invalid="ignore"):
        return np.isfinite(maxL) & np.isfinite(minU) & (minU > 0) & (maxL > s["edge_ratio"] * minU)


def one_reference(j):
    looks, lo, truth, max_seeds, A = (CTX[k] for k in ("hi", "lo", "truth", "max_seeds", "A"))
    _, c, R, I, _ = looks[j]
    c = np.asarray(c, float)
    rng = mk._truth_range(truth, j, c)
    nz = mf.noise_model(np.asarray(I, float), np.asarray(lo[j][3], float), mf.SETTINGS_B)
    o = mf.detect(looks, j, nz, mf.SETTINGS_B)
    det0 = o["detected_before_zone"] & (o["rho"] > 0)
    r_, c_ = np.nonzero(det0)
    if max_seeds and len(r_) > max_seeds:
        sel = np.sort(np.random.default_rng(j).choice(len(r_), max_seeds, replace=False))
        r_, c_ = r_[sel], c_[sel]
    m = A["j"] == j
    rt = 1.0 / rng[r_, c_]
    join = bool(m.sum() == len(r_) and np.array_equal(A["rt"][m], rt, equal_nan=True))
    shifted = bool(len(rt) > 1 and np.array_equal(A["rt"][m][1:], rt[:-1], equal_nan=True))
    out = {"j": j, "join": join, "join_shifted_agrees": shifted}
    if not join:
        return out
    # the jump test used on T1 is MF1b's: on MF1's own estimates it must give MF1's own map
    dz = o["detected_before_zone"]
    rr, cc = np.nonzero(dz)
    allm = np.ones(len(rr), bool)
    same9 = np.array_equal(t1_jumps(rng.shape, rr, cc, o["rho"][rr, cc], o["sigma"][rr, cc], allm, 4), o["jump"])
    same5 = np.array_equal(t1_jumps(rng.shape, rr, cc, o["rho"][rr, cc], o["sigma"][rr, cc], allm, 2), o["jump"])
    out.update({"jump_test_same": bool(same9), "jump_test_5x5_same": bool(same5)})
    rho, sigma, rungs = A["rho"][m], A["sigma"][m], A["rungs"][m]
    ok = (rungs >= 1) & np.isfinite(rho) & (rho > 0) & np.isfinite(sigma)
    ray = o["ray_set"]
    J = me.jump_pixels(rng) & ray
    near_pix = np.zeros(rng.shape, bool)
    for dr, dc in me.NB8:
        sh = mf._shift(rng, dr, dc)
        with np.errstate(invalid="ignore"):
            near_pix |= sh > mf.mt.EDGE_RATIO * rng
    C = J & near_pix
    dJ, dC = dist_to(J), dist_to(C)
    det = {"MF1's jumps": o["jump"] & ray,
           "T1's jumps 9x9": t1_jumps(rng.shape, r_, c_, rho, sigma, ok, 4) & ray,
           "T1's jumps 5x5": t1_jumps(rng.shape, r_, c_, rho, sigma, ok, 2) & ray}
    # the two ranges' sources: tracked features by truth side
    localmin = -mf._maxf(np.where(np.isfinite(rng), -rng, -np.inf), 6)
    far_map = rng > 1.05 * localmin
    trk_near = np.zeros(rng.shape, bool)
    trk_far = np.zeros(rng.shape, bool)
    fr = far_map[r_, c_]
    trk_near[r_[ok & ~fr], c_[ok & ~fr]] = True
    trk_far[r_[ok & fr], c_[ok & fr]] = True
    near_within2 = dist_to(trk_near, 2) <= 2
    tf = trk_far.astype(np.float64)
    far_5_12 = (mf._box(tf, 12) - mf._box(tf, 4)) > 0.5       # a far-side feature 5-12 px away (Chebyshev)
    out.update({"contour": int(C.sum()), "true_edge": int(J.sum()), "ways": {}})
    for name, D in det.items():
        dD = dist_to(D)
        Ds = np.roll(D, SHIFT, axis=1)
        w = {"detected": int(D.sum()),
             "precision": {d: int((dJ[D] <= d).sum()) for d in DS},
             "recall": {d: int((dD[C] <= d).sum()) for d in DS},
             "shifted_precision_4": int((dJ[Ds] <= 4).sum()), "shifted_detected": int(Ds.sum())}
        rec4 = C & (dD <= 4)
        w["recalled_4"] = int(rec4.sum())
        w["support_near"] = int((rec4 & near_within2).sum())
        w["support_far_5_12"] = int((rec4 & far_5_12).sum())
        w["support_both"] = int((rec4 & near_within2 & far_5_12).sum())
        out["ways"][name] = w
    return out


def summarize(name, parts):
    say(f"   {name}: true occluding-contour pixels {sum(p['contour'] for p in parts):,} (sharp edge pixels "
        f"{sum(p['true_edge'] for p in parts):,}) over {len(parts)} references")
    say("      way: detected; band; precision at 2 / 4 / 6 px; recall at 2 / 4 / 6 px; shifted precision at 4 px; "
        "recalled at 4 px with a near-side feature within 2 px / a far-side one 5-12 px away / both")
    res = {}
    C = sum(p["contour"] for p in parts)
    for way in parts[0]["ways"]:
        g = lambda k: sum(p["ways"][way][k] for p in parts)
        gd = lambda k, d: sum(p["ways"][way][k][d] for p in parts)
        det = g("detected")
        r = {"detected": det, "band": det / max(C, 1),
             "precision": {d: gd("precision", d) / max(det, 1) for d in DS},
             "recall": {d: gd("recall", d) / max(C, 1) for d in DS},
             "shifted_precision_4": g("shifted_precision_4") / max(g("shifted_detected"), 1)}
        rc = g("recalled_4")
        r.update({"support_near": g("support_near") / max(rc, 1), "support_far_5_12": g("support_far_5_12") / max(rc, 1),
                  "support_both": g("support_both") / max(rc, 1)})
        r["control_fails"] = None if det == 0 else bool(r["shifted_precision_4"] < r["precision"][4])
        res[way] = r
        say(f"      {way:>15}: {det:,}; {r['band']:.2f}; " + " / ".join(f"{100 * r['precision'][d]:.1f}" for d in DS)
            + " %; " + " / ".join(f"{100 * r['recall'][d]:.1f}" for d in DS) + f" %; {100 * r['shifted_precision_4']:.1f} % "
            f"({'not applicable' if r['control_fails'] is None else 'below, as it must' if r['control_fails'] else 'NOT BELOW'}); "
            f"{100 * r['support_near']:.0f} / "
            f"{100 * r['support_far_5_12']:.0f} / {100 * r['support_both']:.0f} %")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r3", action="store_true")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--arrays", default="runs/mf3a")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--chat", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t0 = time.perf_counter()
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "deep", "motion"], capture_output=True, text=True,
                                cwd=ROOT).stdout.strip())
    rec = {"script": "docs/runs/dm-issue-43/mf3d_r3.py", "mode": "r3" if a.r3 else "dry",
           "constants": {"ds": DS, "shift": SHIFT}, "paths": {}, "checks": []}
    if a.r3:
        from deep import oracle as orc
        todo = []
        for name, (r128, r1024) in R3.items():
            _, L = orc.load(r128)
            refs = asx.references(len(L))
            l128, truth, fan, _ = e2e.render_path(r128, refs=refs)
            l1024, _, _, _ = e2e.render_path(r1024, refs=refs)
            todo.append((name, l1024, l128, truth, refs, None))
    else:
        hi = mf.RoomLooks("line", K=170, cache="runs/stage15-dry/room", level="1024")
        lo = mf.RoomLooks("line", K=170, cache="runs/stage15-dry/room", level="128", shared=hi)
        refs = [50, 100]
        todo = [("dry", hi, lo, {j: hi.truth(j) for j in refs}, refs, 1500)]
    for name, looks, lo, truth, refs, ms_ in todo:
        t1 = time.perf_counter()
        A = dict(np.load(Path(a.arrays) / f"edge_zone_cost_{name}.npz"))
        CTX.update(hi=looks, lo=lo, truth=truth, max_seeds=ms_, A=A)
        if a.workers > 1:
            with ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context("fork")) as ex:
                parts = list(ex.map(one_reference, refs))
        else:
            parts = [one_reference(j) for j in refs]
        jok = all(p["join"] for p in parts)
        jctl = not any(p["join_shifted_agrees"] for p in parts)
        rec["checks"].append({"check": f"join ({name}): MF3a's arrays and the recomputed features agree, reference by "
                                       "reference (true inverse range, feature by feature)", "ok": jok,
                              "control": "shifted by one, they must not agree", "control_fails": jctl})
        say(f"== {name} ({time.perf_counter() - t1:.0f} s): {'PASS' if jok else 'FAIL'} join; control (shifted by one): "
            f"{'disagrees, as it must' if jctl else 'AGREES'}")
        if not jok:
            continue
        tok = all(p["jump_test_same"] for p in parts)
        tctl = not any(p["jump_test_5x5_same"] for p in parts)
        rec["checks"].append({"check": f"jump test ({name}): t1_jumps on MF1's own estimates gives MF1b's jump map",
                              "ok": tok, "control": "on a 5 x 5 window it must differ", "control_fails": tctl})
        say(f"   {'PASS' if tok else 'FAIL'} jump test ({name}): on MF1's estimates it reproduces MF1b's map; control "
            f"(5 x 5): {'differs, as it must' if tctl else 'DOES NOT DIFFER'}")
        res = summarize(name, parts)
        rec["paths"][name] = {"ways": res, "references": parts}
        for way, r in res.items():
            rec["checks"].append({"check": f"location control ({name}, {way}): shifted {SHIFT} columns, the detected "
                                           "map's precision at 4 px falls", "ok": True,
                                  "control": "the shifted map's precision at 4 px stays below the map's own",
                                  "control_fails": r["control_fails"],
                                  "value": {"precision_4": r["precision"][4], "shifted": r["shifted_precision_4"]}})
    rec.update({"computed_by": {"deep-motion": {"commit": git, "deep_motion_clean": not dirty}},
                "machine": "Chat sandbox" if a.chat else "as run", "seconds": round(time.perf_counter() - t0, 1)})
    say(f"== {rec['seconds']} s; deep-motion {git[:7]} (deep/, motion/ clean: {not dirty})")
    if a.out:
        p = Path(a.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(lines) + "\n")
        p.with_suffix(".json").write_text(json.dumps(rec, indent=1, default=float))
    return 0 if all(c["ok"] and c.get("control_fails", True) is not False for c in rec["checks"]) else 1


if __name__ == "__main__":
    sys.exit(main())
