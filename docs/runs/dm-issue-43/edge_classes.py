"""#43, MF3b's target re-measured (P-D22): what MF3a's errors on R3 are made of. A diagnostic: it reads the truth to
classify, judges nothing, changes no setting, and tracks nothing (it reads MF3a's per-feature arrays).

Why: MF3a's "true edge" classes (t0_cause.py's edge_within, a range ratio > 1.10 over a (2r+1)^2 window) are also
tripped by smooth surfaces seen at a grazing angle: on R3 94 % of the features fall within 12 px of such an "edge".
In Chat's step-edge room (edge_sandbox.txt), with the edge defined sharply, the panels' silhouettes hardly hurt, and
the flow's jumps sit mostly away from them: they mark MF1's local outliers rather than depth edges.

Per reference: MF1 (SETTINGS_B) gives the features MF3a tracked, in the same order (np.nonzero over the features
before the zone); the truth gives each one:
    edge    its Chebyshev distance to the nearest adjacent-pixel range jump > 1.10 (deep/medges.py edge_distance):
            0-1, 2, 3-4, 5-12, > 12 px;
    graze   the angle between its ray and the true surface's normal (from the truth's positions, central differences;
            unknown where a neighbour is missing or across a jump): < 60, 60-75, 75-85, > 85 deg, unknown.
Joined to MF3a's arrays (runs/mf3a/edge_zone_cost_{path}.npz). The join is checked: the arrays' reference and true
inverse range equal the recomputed ones, feature by feature. Control: the same arrays shifted by one feature must not.

Reported per path, over T1's tracked features with a true range: T1 within 10 %, calibrated and its median signed
error (+: too near) by edge class x the flow-jump ring (MF3a's), and by grazing class x ring; T1's misses (not within
10 %) in each ring split into: at a sharp edge (<= 2 px), near one (3-4 px), grazing (> 75 deg, not within 4 px of an
edge), and neither; and MF3a's coarse "true edge <= 2 px" class crossed with the sharp classes and grazing.

    .venv/bin/python docs/runs/dm-issue-43/edge_classes.py --r3 --workers 12 --out docs/runs/dm-issue-43/edge_classes_r3.txt
    .venv/bin/python docs/runs/dm-issue-43/edge_classes.py --dry --chat --out docs/runs/dm-issue-43/edge_classes_dry.txt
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
from deep import medges as me, mflow as mf, mtrack as mk  # noqa: E402

R3 = {"straight": ("runs/r3-straight", "runs/r3-straight-1024"), "turn": ("runs/r3-turn", "runs/r3-turn-1024")}
RINGS = ("jump <= 2 px", "jump 3-6 px", "jump 7-12 px", "jump > 12 px")
EDGE = (("0-1 px", 0, 1), ("2 px", 2, 2), ("3-4 px", 3, 4), ("5-12 px", 5, 12), ("> 12 px", 13, 99))
GRAZE = (("< 60", 0, 60), ("60-75", 60, 75), ("75-85", 75, 85), ("> 85", 85, 91))
COARSE = ("true edge <= 2 px", "true edge 3-4 px", "true edge 5-12 px", "true edge > 12 px")
CTX = {}
lines = []


def say(m=""):
    print(m, flush=True)
    lines.append(m)


def grazing(Pmap, rng, c):
    """The angle (deg) between each pixel's ray and the true surface's normal; nan where a neighbour is missing or
    across a range jump."""
    def sh(a, dr, dc):
        out = np.full_like(a, np.nan)
        H = a.shape[0]
        r0, r1 = max(dr, 0), H + min(dr, 0)
        out[r0 - dr:r1 - dr] = np.roll(a, -dc, axis=1)[r0:r1]
        return out
    du = sh(Pmap, 0, 1) - sh(Pmap, 0, -1)
    dv = sh(Pmap, 1, 0) - sh(Pmap, -1, 0)
    n = np.cross(du, dv)
    nn = np.linalg.norm(n, axis=-1)
    d = Pmap - c
    dd = np.linalg.norm(d, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cosang = np.abs(np.sum(n * d, -1)) / (nn * dd)
    ang = np.degrees(np.arccos(np.clip(cosang, 0, 1)))
    bad = me.jump_pixels(rng) | ~np.isfinite(ang) | (nn <= 0)
    return np.where(bad, np.nan, ang)


def one_reference(j):
    looks, lo, truth, max_seeds = (CTX[k] for k in ("hi", "lo", "truth", "max_seeds"))
    _, c, R, I, _ = looks[j]
    c = np.asarray(c, float)
    nz = mf.noise_model(np.asarray(I, float), np.asarray(lo[j][3], float), mf.SETTINGS_B)
    o = mf.detect(looks, j, nz, mf.SETTINGS_B)
    rng = mk._truth_range(truth, j, c)
    det0 = o["detected_before_zone"] & (o["rho"] > 0)
    r_, c_ = np.nonzero(det0)
    if max_seeds and len(r_) > max_seeds:
        sel = np.sort(np.random.default_rng(j).choice(len(r_), max_seeds, replace=False))
        r_, c_ = r_[sel], c_[sel]
    P, idx = truth[j]
    Pmap = np.full(idx.shape + (3,), np.nan)
    ok = idx >= 0
    Pmap[ok] = np.asarray(P)[idx[ok]]
    ed = me.edge_distance(rng, rmax=12)
    gz = grazing(Pmap, rng, c)
    return {"j": np.full(len(r_), j), "rt": 1.0 / rng[r_, c_], "edge": np.minimum(ed[r_, c_], 13), "graze": gz[r_, c_]}


def classify(name, looks, lo, truth, refs, workers, max_seeds):
    CTX.update(hi=looks, lo=lo, truth=truth, max_seeds=max_seeds)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as ex:
            parts = list(ex.map(one_reference, refs))
    else:
        parts = [one_reference(j) for j in refs]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def stats(m, t1ok, cal, rel):
    t = m & t1ok
    return {"n": int(t.sum()), "within_10pc": float(np.mean(np.abs(rel[t]) <= 0.10)) if t.sum() >= 20 else None,
            "calibrated": float(np.mean(cal[t])) if t.sum() >= 20 else None,
            "median_signed": float(np.median(rel[t])) if t.sum() >= 20 else None}


def analyse(name, A, C):
    out = {}
    same_j = np.array_equal(A["j"], C["j"])
    same_rt = np.array_equal(A["rt"], C["rt"], equal_nan=True)
    ctl = np.array_equal(A["rt"][1:], C["rt"][:-1], equal_nan=True)
    out["join"] = {"check": f"MF3a's arrays and the recomputed features agree ({name}: reference and true inverse range, "
                            "feature by feature)", "ok": bool(same_j and same_rt), "features": int(len(C["rt"])),
                   "control": "the arrays shifted by one feature must not agree", "control_fails": not ctl}
    say(f"   {'PASS' if out['join']['ok'] else 'FAIL'} {out['join']['check']}: {len(C['rt']):,} features; control "
        f"(shifted by one): {'disagrees, as it must' if not ctl else 'AGREES'}")
    if not out["join"]["ok"]:
        return out
    has = np.isfinite(A["rt"])
    t1ok = (A["rungs"] >= 1) & np.isfinite(A["rho"]) & has
    rel = A["rho"] / A["rt"] - 1
    cal = np.abs(A["rho"] - A["rt"]) <= 1.96 * A["sigma"]
    miss = t1ok & (np.abs(rel) > 0.10)
    ring, edge, gz = A["ring"], C["edge"], C["graze"]
    ecls = {nm: (edge >= lo) & (edge <= hi) for nm, lo, hi in EDGE}
    gcls = {nm: (gz >= lo) & (gz < hi) for nm, lo, hi in GRAZE}
    gcls["unknown"] = ~np.isfinite(gz)
    for key, cls in (("by_edge", ecls), ("by_graze", gcls)):
        out[key] = {}
        say(f"   T1 by {'the distance to the sharp edge' if key == 'by_edge' else 'the grazing angle (deg)'} x the flow "
            f"jump ring: tracked n / within 10 % / calibrated / median signed (rows: {', '.join(RINGS)}; all)")
        for nm, m in cls.items():
            row = {RINGS[i]: stats(m & (ring == i), t1ok, cal, rel) for i in range(4)}
            row["all"] = stats(m, t1ok, cal, rel)
            out[key][nm] = row
            say(f"   {nm:>10}: " + " | ".join(
                f"{x['n']:,}/{'-' if x['within_10pc'] is None else format(x['within_10pc'], '.2f')}/"
                f"{'-' if x['calibrated'] is None else format(x['calibrated'], '.2f')}/"
                f"{'-' if x['median_signed'] is None else format(x['median_signed'], '+.3f')}" for x in row.values()))
    near_e, mid_e = edge <= 2, (edge >= 3) & (edge <= 4)
    graz = (gz > 75) & ~(edge <= 4)
    parts = {"at a sharp edge (<= 2 px)": near_e, "near one (3-4 px)": mid_e,
             "grazing (> 75 deg, not within 4 px)": graz & ~near_e & ~mid_e, "neither": ~(near_e | mid_e | graz)}
    out["misses"] = {}
    say("   T1's misses (not within 10 %) in each ring, split: " + ", ".join(parts))
    for i in range(4):
        m = miss & (ring == i)
        r = {k: float((m & v).sum() / max(m.sum(), 1)) for k, v in parts.items()}
        r["misses"], r["tracked"] = int(m.sum()), int((t1ok & (ring == i)).sum())
        out["misses"][RINGS[i]] = r
        say(f"   {RINGS[i]:>12}: {r['misses']:,} misses of {r['tracked']:,} tracked: " + ", ".join(
            f"{100 * r[k]:.1f} %" for k in parts))
    coarse = (A["tedge"] == 0) & t1ok
    if not coarse.any():
        out["coarse_le2"] = {"tracked": 0}
        say("   MF3a's coarse 'true edge <= 2 px': no tracked feature")
        return out
    out["coarse_le2"] = {"tracked": int(coarse.sum()),
                         "share_sharp_edge_le2": float(np.mean(near_e[coarse])),
                         "share_sharp_edge_3_4": float(np.mean(mid_e[coarse])),
                         "share_grazing_gt75": float(np.mean((gz > 75)[coarse])),
                         "share_neither": float(np.mean(~(near_e | mid_e | (gz > 75))[coarse]))}
    c2 = out["coarse_le2"]
    say(f"   MF3a's coarse 'true edge <= 2 px' ({c2['tracked']:,} tracked): sharp edge <= 2 px "
        f"{100 * c2['share_sharp_edge_le2']:.1f} %, 3-4 px {100 * c2['share_sharp_edge_3_4']:.1f} %, grazing > 75 deg "
        f"{100 * c2['share_grazing_gt75']:.1f} %, neither {100 * c2['share_neither']:.1f} %")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r3", action="store_true")
    ap.add_argument("--dry", action="store_true", help="the fixture room's line, references 50 and 100 (plumbing)")
    ap.add_argument("--arrays", default="runs/mf3a")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--chat", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t0 = time.perf_counter()
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "deep", "motion"], capture_output=True, text=True,
                                cwd=ROOT).stdout.strip())
    rec = {"script": "docs/runs/dm-issue-43/edge_classes.py", "mode": "r3" if a.r3 else "dry", "paths": {}, "checks": []}
    if a.r3:
        from deep import assess as asx, e2e, oracle as orc
        todo = []
        for name, (r128, r1024) in R3.items():
            _, L = orc.load(r128)
            refs = asx.references(len(L))
            l128, truth, _, _ = e2e.render_path(r128, refs=refs)
            l1024, _, _, _ = e2e.render_path(r1024, refs=refs)
            todo.append((name, l1024, l128, truth, refs, None))
    else:
        hi = mf.RoomLooks("line", K=170, cache="runs/stage15-dry/room", level="1024")
        lo = mf.RoomLooks("line", K=170, cache="runs/stage15-dry/room", level="128", shared=hi)
        refs = [50, 100]
        todo = [("dry", hi, lo, {j: hi.truth(j) for j in refs}, refs, 1500)]
    for name, looks, lo, truth, refs, ms_ in todo:
        t1 = time.perf_counter()
        f = Path(a.arrays) / f"edge_zone_cost_{name}.npz"
        A = dict(np.load(f))
        C = classify(name, looks, lo, truth, refs, a.workers, ms_)
        say(f"== {name}: {len(C['rt']):,} features recomputed ({time.perf_counter() - t1:.0f} s)")
        res = analyse(name, A, C)
        rec["paths"][name] = res
        rec["checks"].append(res["join"])
    rec.update({"computed_by": {"deep-motion": {"commit": git, "deep_motion_clean": not dirty}},
                "machine": "Chat sandbox" if a.chat else "as run", "seconds": round(time.perf_counter() - t0, 1)})
    say(f"== {rec['seconds']} s; deep-motion {git[:7]} (deep/, motion/ clean: {not dirty})")
    if a.out:
        p = Path(a.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(lines) + "\n")
        p.with_suffix(".json").write_text(json.dumps(rec, indent=1, default=float))
    return 0 if all(c["ok"] and c["control_fails"] for c in rec["checks"]) else 1


if __name__ == "__main__":
    sys.exit(main())
