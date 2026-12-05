"""#43, P-D30 follow-up (Code, post hoc on mf3d_r3, not declared, judges nothing): baselines for mf3d_r3's columns.

mf3d_r3.txt reports, for the contour pixels recalled at 4 px, a far-side tracked feature 5-12 px away in 100 % of them,
on both paths and all three ways. The far side there is own_support.py's ("a surface 5 % nearer within 6 px"), which a
sloped surface meets without any depth edge. This asks how often the same tests hold at any pixel:
    support baselines   over the ray set's pixels, and over those more than 6 px from any sharp edge: the share with a
                        tracked near-side feature within 2 px, and with a tracked far-side feature 5-12 px away
    chance precision    the share of the ray set's pixels within 2, 4 and 6 px of a sharp edge (what a detected map
                        placed at random would score; the 16-column shift is one such placement)
    far features        the share of the tracked features that the far test calls far, by distance to a sharp edge
It reuses mf3d_r3.py's functions and formulas unchanged.
Check: recomputed here, the support counts for MF1's jumps equal mf3d_r3.json's, reference by reference. Control: with
the near-side radius at 3 px instead of 2 they differ.

    .venv/bin/python docs/runs/dm-issue-43/mf3d_baseline.py --workers 12 --out docs/runs/dm-issue-43/mf3d_baseline_r3.txt
"""
import argparse
import importlib.util
import json
import multiprocessing as mp
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("mf3d_r3", HERE / "mf3d_r3.py")
m3 = importlib.util.module_from_spec(spec)
sys.modules["mf3d_r3"] = m3
spec.loader.exec_module(m3)
from deep import assess as asx, e2e, medges as me, mflow as mf, mtrack as mk, oracle as orc  # noqa: E402

CTX = {}
lines = []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


def one(j):
    looks, lo, truth, A = (CTX[k] for k in ("hi", "lo", "truth", "A"))
    _, c, R, I, _ = looks[j]
    c = np.asarray(c, float)
    rng = mk._truth_range(truth, j, c)
    nz = mf.noise_model(np.asarray(I, float), np.asarray(lo[j][3], float), mf.SETTINGS_B)
    o = mf.detect(looks, j, nz, mf.SETTINGS_B)
    det0 = o["detected_before_zone"] & (o["rho"] > 0)
    r_, c_ = np.nonzero(det0)
    m = A["j"] == j
    assert m.sum() == len(r_) and np.array_equal(A["rt"][m], 1.0 / rng[r_, c_], equal_nan=True)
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
    dJ = m3.dist_to(J, 12)
    localmin = -mf._maxf(np.where(np.isfinite(rng), -rng, -np.inf), 6)
    far_map = rng > 1.05 * localmin
    fr = far_map[r_, c_]
    trk_near = np.zeros(rng.shape, bool)
    trk_far = np.zeros(rng.shape, bool)
    trk_near[r_[ok & ~fr], c_[ok & ~fr]] = True
    trk_far[r_[ok & fr], c_[ok & fr]] = True
    near2 = m3.dist_to(trk_near, 2) <= 2
    near3 = m3.dist_to(trk_near, 3) <= 3
    tf = trk_far.astype(np.float64)
    far512 = (mf._box(tf, 12) - mf._box(tf, 4)) > 0.5
    D = o["jump"] & ray
    rec4 = C & (m3.dist_to(D) <= 4)
    off = ray & (dJ > 6)
    ed = np.minimum(dJ[r_, c_], 13)
    out = {"j": j,
           "repro": {"support_near": int((rec4 & near2).sum()), "support_far_5_12": int((rec4 & far512).sum()),
                     "support_near_3px": int((rec4 & near3).sum())},
           "ray": int(ray.sum()), "off": int(off.sum()),
           "ray_near2": int((ray & near2).sum()), "ray_far512": int((ray & far512).sum()),
           "ray_both": int((ray & near2 & far512).sum()),
           "off_near2": int((off & near2).sum()), "off_far512": int((off & far512).sum()),
           "off_both": int((off & near2 & far512).sum()),
           "ray_within": {d: int((ray & (dJ <= d)).sum()) for d in m3.DS},
           "tracked": {}, "far": {}}
    for nm, a, b in (("0-2 px", 0, 2), ("3-6 px", 3, 6), ("7-12 px", 7, 12), ("> 12 px", 13, 99)):
        k = ok & (ed >= a) & (ed <= b)
        out["tracked"][nm] = int(k.sum())
        out["far"][nm] = int((k & fr).sum())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arrays", default="runs/mf3a")
    ap.add_argument("--record", default=str(HERE / "mf3d_r3.json"))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t0 = time.perf_counter()
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=m3.ROOT).stdout.strip()
    rec0 = json.loads(Path(a.record).read_text())
    rec = {"script": "docs/runs/dm-issue-43/mf3d_baseline.py", "post_hoc": True, "paths": {}, "checks": []}
    for name, (r128, r1024) in m3.R3.items():
        t1 = time.perf_counter()
        _, L = orc.load(r128)
        refs = asx.references(len(L))
        lo, truth, _, _ = e2e.render_path(r128, refs=refs)
        hi, _, _, _ = e2e.render_path(r1024, refs=refs)
        CTX.update(hi=hi, lo=lo, truth=truth, A=dict(np.load(Path(a.arrays) / f"edge_zone_cost_{name}.npz")))
        with ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context("fork")) as ex:
            parts = list(ex.map(one, refs))
        theirs = {p["j"]: p["ways"]["MF1's jumps"] for p in rec0["paths"][name]["references"]}
        ok = all(p["repro"]["support_near"] == theirs[p["j"]]["support_near"] and
                 p["repro"]["support_far_5_12"] == theirs[p["j"]]["support_far_5_12"] for p in parts)
        ctl = any(p["repro"]["support_near_3px"] != theirs[p["j"]]["support_near"] for p in parts)
        rec["checks"].append({"check": f"repro ({name}): the support counts for MF1's jumps equal mf3d_r3.json's, "
                                       "reference by reference", "ok": bool(ok),
                              "control": "with the near-side radius at 3 px they must differ", "control_fails": bool(ctl)})
        say(f"== {name} ({time.perf_counter() - t1:.0f} s): {'PASS' if ok else 'FAIL'} repro of mf3d_r3's support counts "
            f"(MF1's jumps); control (near side within 3 px): {'differs, as it must' if ctl else 'DOES NOT DIFFER'}")
        g = lambda k: sum(p[k] for p in parts)
        ray, off = g("ray"), g("off")
        res = {"ray_pixels": ray, "off_edge_pixels": off,
               "ray": {"near2": g("ray_near2") / ray, "far512": g("ray_far512") / ray, "both": g("ray_both") / ray},
               "off_edge": {"near2": g("off_near2") / off, "far512": g("off_far512") / off, "both": g("off_both") / off},
               "chance_precision": {d: sum(p["ray_within"][d] for p in parts) / ray for d in m3.DS},
               "far_share": {}}
        for nm in parts[0]["tracked"]:
            t = sum(p["tracked"][nm] for p in parts)
            res["far_share"][nm] = {"tracked": t, "far": sum(p["far"][nm] for p in parts) / max(t, 1)}
        rec["paths"][name] = {"summary": res, "references": parts}
        say(f"   support at any pixel of the ray set ({ray:,} pixels): near-side within 2 px {100 * res['ray']['near2']:.0f} %; "
            f"far-side 5-12 px away {100 * res['ray']['far512']:.1f} %; both {100 * res['ray']['both']:.0f} %")
        say(f"   support more than 6 px from any sharp edge ({off:,} pixels): near-side {100 * res['off_edge']['near2']:.0f} %; "
            f"far-side {100 * res['off_edge']['far512']:.1f} %; both {100 * res['off_edge']['both']:.0f} %")
        say("   chance precision (ray-set pixels within 2 / 4 / 6 px of a sharp edge): "
            + " / ".join(f"{100 * res['chance_precision'][d]:.1f}" for d in m3.DS) + " %")
        say("   tracked features the far test calls far, by distance to a sharp edge: " + "; ".join(
            f"{k} {100 * v['far']:.0f} % of {v['tracked']:,}" for k, v in res["far_share"].items()))
    rec.update({"computed_by": {"deep-motion": {"commit": git}}, "machine": "as run",
                "seconds": round(time.perf_counter() - t0, 1)})
    say(f"== {rec['seconds']} s; deep-motion {git[:7]}")
    if a.out:
        p = Path(a.out)
        p.write_text("\n".join(lines) + "\n")
        p.with_suffix(".json").write_text(json.dumps(rec, indent=1, default=float))
    return 0 if all(c["ok"] and c["control_fails"] for c in rec["checks"]) else 1


if __name__ == "__main__":
    sys.exit(main())
