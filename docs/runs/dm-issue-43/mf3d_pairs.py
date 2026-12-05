"""#43, P-D31 (Luiz, 2026-12-05, in Chat: "Sure, let's go with the flow..."): MF3d's second measurement on R3 (development),
the two ranges from each detected edge's own jump. It reads MF3a's per-feature arrays and the truth, changes no setting,
tracks nothing and judges nothing.

mf3d_r3.txt located the depth edges with T1's jump test on 9 x 9 (precision at 4 px 79.6 / 64.8 %, recall 84.2 / 86.2 %,
straight / turn), but its far-side measure held on slopes too (Code's mf3d_baseline_r3.txt) and could not say whether
each edge can be ranged from both sides. Here each detected pixel x of T1's 9 x 9 jump map (inside the ray set) takes
its window's own pair:
    near member n   the tracked feature with the largest rho^ - 2 sigma^ in x's 9 x 9 (the most confidently near)
    far member f    the one with the smallest rho^ + 2 sigma^ (the most confidently far)
Their estimates are the edge's two ranges. Against the truth at their own pixels:
    near right, far right, both right   within 10 % of the true range at n's and at f's pixel
    true pair        a true depth edge lies between them: the true range at f over that at n > 1.10
    false edge       not a true pair (both on one surface, or the order reversed)
Reported per path, over the detected pixels and over the distinct pairs: those shares; the false edges by the sector of
psi (15-60, 60-120, 120-165 deg) and by the elevation of x (below -20 deg, the floor ahead; -20 to 20; above 20); the
pairs' separation (Chebyshev px); and, for the detected pixels within 4 px of a true edge (mf3d_r3's precision), the
same shares.
Control (must fail): the far member's truth taken 16 columns away: the share of true pairs and of both right must fall.
Checks: the join (as mf3d_r3.py), and the pair: n's rho^ - 2 sigma^ equals the window's maximum, f's rho^ + 2 sigma^
its minimum, at every detected pixel (control: n and f swapped must fail).

    .venv/bin/python docs/runs/dm-issue-43/mf3d_pairs.py --r3 --workers 12 --out docs/runs/dm-issue-43/mf3d_pairs_r3.txt
    .venv/bin/python docs/runs/dm-issue-43/mf3d_pairs.py --dry --workers 2 --chat --out docs/runs/dm-issue-43/mf3d_pairs_dry.txt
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
from deep import assess as asx, e2e, medges as me, mflow as mf, mtrack as mk  # noqa: E402
import mf3d_r3 as m3  # noqa: E402

R3 = m3.R3
H_WIN = 4
SHIFT = 16
SECTORS = (("15-60", 15, 60), ("60-120", 60, 120), ("120-165", 120, 165.001))
ELEV = (("below -20 deg", -90, -20), ("-20 to 20 deg", -20, 20), ("above 20 deg", 20, 90.001))
CTX = {}
lines = []


def say(m=""):
    print(m, flush=True)
    lines.append(m)


def argext(V, h, largest):
    """For every pixel: the (row, col) of the window's extreme value of V over (2h+1)^2 (rows clamp, columns wrap), the
    first in offset order on a tie; and the extreme value."""
    ext = mf._maxf(V, h) if largest else -mf._maxf(-V, h)
    H, W = V.shape
    rr = np.full(V.shape, -1)
    cc = np.full(V.shape, -1)
    R0, C0 = np.mgrid[0:H, 0:W]
    for dr in range(-h, h + 1):
        for dc in range(-h, h + 1):
            hit = (rr < 0) & (mf._shift(V, dr, dc) == ext) & np.isfinite(ext)
            rr = np.where(hit, np.clip(R0 + dr, 0, H - 1), rr)
            cc = np.where(hit, (C0 + dc) % W, cc)
    return rr, cc, ext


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
    rho, sigma, rungs = A["rho"][m], A["sigma"][m], A["rungs"][m]
    ok = (rungs >= 1) & np.isfinite(rho) & (rho > 0) & np.isfinite(sigma)
    k = mf.SETTINGS_B["edge_bound_z"]
    H, W = rng.shape
    L = np.full((H, W), -np.inf)
    U = np.full((H, W), np.inf)
    RHO = np.full((H, W), np.nan)
    L[r_[ok], c_[ok]] = rho[ok] - k * sigma[ok]
    U[r_[ok], c_[ok]] = rho[ok] + k * sigma[ok]
    RHO[r_[ok], c_[ok]] = rho[ok]
    D = m3.t1_jumps((H, W), r_, c_, rho, sigma, ok, H_WIN) & o["ray_set"]
    nr, ncl, maxL = argext(L, H_WIN, True)
    fr, fcl, minU = argext(U, H_WIN, False)
    xr, xc = np.nonzero(D)
    n_r, n_c, f_r, f_c = nr[xr, xc], ncl[xr, xc], fr[xr, xc], fcl[xr, xc]
    pair_ok = bool(np.all(L[n_r, n_c] == maxL[xr, xc]) and np.all(U[f_r, f_c] == minU[xr, xc]))
    swapped = bool(np.all(L[f_r, f_c] == maxL[xr, xc]))
    rho_n, rho_f = RHO[n_r, n_c], RHO[f_r, f_c]
    tn, tf = rng[n_r, n_c], rng[f_r, f_c]
    tf_s = rng[f_r, (f_c + SHIFT) % W]
    with np.errstate(invalid="ignore", divide="ignore"):
        near_ok = np.abs((1.0 / rho_n) / tn - 1.0) <= 0.10
        far_ok = np.abs((1.0 / rho_f) / tf - 1.0) <= 0.10
        far_ok_s = np.abs((1.0 / rho_f) / tf_s - 1.0) <= 0.10
        true_pair = tf / tn > mf.mt.EDGE_RATIO
        true_pair_s = tf_s / tn > mf.mt.EDGE_RATIO
    dJ = m3.dist_to(me.jump_pixels(rng) & o["ray_set"])
    near_edge = dJ[xr, xc] <= 4
    psi, lat = o["psi"][xr, xc], o["lat"][xr, xc]
    sep = np.maximum(np.abs(n_r - f_r), np.minimum(np.abs(n_c - f_c), W - np.abs(n_c - f_c)))
    pid = (n_r.astype(np.int64) * W + n_c) * (H * W) + (f_r.astype(np.int64) * W + f_c)
    _, first = np.unique(pid, return_index=True)
    out.update({"pair_ok": pair_ok, "pair_swapped_ok": swapped, "n": int(len(xr)), "arrays": {
        "near_ok": near_ok, "far_ok": far_ok, "far_ok_s": far_ok_s, "true_pair": true_pair, "true_pair_s": true_pair_s,
        "near_edge": near_edge, "psi": psi, "lat": lat, "sep": sep, "first": np.isin(np.arange(len(xr)), first)}})
    return out


def shares(a, m):
    n = int(m.sum())
    if not n:
        return {"n": 0}
    return {"n": n, "true_pair": float(a["true_pair"][m].mean()), "near_right": float(a["near_ok"][m].mean()),
            "far_right": float(a["far_ok"][m].mean()), "both_right": float((a["near_ok"] & a["far_ok"])[m].mean()),
            "both_right_true_pair": float((a["near_ok"] & a["far_ok"] & a["true_pair"])[m].mean()),
            "control_true_pair": float(a["true_pair_s"][m].mean()),
            "control_both_right": float((a["near_ok"] & a["far_ok_s"])[m].mean())}


def summarize(name, parts):
    a = {k: np.concatenate([p["arrays"][k] for p in parts]) for k in parts[0]["arrays"]}
    allm = np.ones(len(a["psi"]), bool)
    res = {"pixels": shares(a, allm), "distinct pairs": shares(a, a["first"]),
           "pixels within 4 px of a true edge": shares(a, a["near_edge"]),
           "pixels more than 4 px from one": shares(a, ~a["near_edge"])}
    false = ~a["true_pair"]
    res["false edges by sector"] = {nm: {"pixels": int(((a["psi"] >= lo) & (a["psi"] < hi)).sum()),
                                         "false_share": float(false[(a["psi"] >= lo) & (a["psi"] < hi)].mean())
                                         if ((a["psi"] >= lo) & (a["psi"] < hi)).any() else None}
                                    for nm, lo, hi in SECTORS}
    res["false edges by elevation"] = {nm: {"pixels": int(((a["lat"] >= lo) & (a["lat"] < hi)).sum()),
                                            "false_share": float(false[(a["lat"] >= lo) & (a["lat"] < hi)].mean())
                                            if ((a["lat"] >= lo) & (a["lat"] < hi)).any() else None}
                                       for nm, lo, hi in ELEV}
    res["separation_px"] = {"median": float(np.median(a["sep"])) if len(a["sep"]) else None,
                            "p90": float(np.percentile(a["sep"], 90)) if len(a["sep"]) else None}
    say(f"   {name}: {len(a['psi']):,} detected pixels (T1's jumps, 9 x 9), {int(a['first'].sum()):,} distinct pairs; "
        f"separation median {res['separation_px']['median']} px, p90 {res['separation_px']['p90']}")
    say("      set: n; true pair; near right; far right; both right; both right and a true pair | control (far member's "
        f"truth {SHIFT} columns away): true pair; both right")
    pc = lambda x: "-" if x is None else f"{100 * x:.1f}"
    for k in ("pixels", "distinct pairs", "pixels within 4 px of a true edge", "pixels more than 4 px from one"):
        v = res[k]
        if not v["n"]:
            say(f"      {k:>34}: 0")
            continue
        say(f"      {k:>34}: {v['n']:,}; {pc(v['true_pair'])}; {pc(v['near_right'])}; {pc(v['far_right'])}; "
            f"{pc(v['both_right'])}; {pc(v['both_right_true_pair'])} % | {pc(v['control_true_pair'])}; "
            f"{pc(v['control_both_right'])} %")
    say("      false edges (no true pair) by sector: " + "; ".join(
        f"{k} {pc(v['false_share'])} % of {v['pixels']:,}" for k, v in res["false edges by sector"].items()))
    say("      false edges by elevation: " + "; ".join(
        f"{k} {pc(v['false_share'])} % of {v['pixels']:,}" for k, v in res["false edges by elevation"].items()))
    v = res["pixels"]
    res["control_fails"] = (None if not v["n"] else
                            bool(v["control_true_pair"] < v["true_pair"] and v["control_both_right"] < v["both_right"]))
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
    rec = {"script": "docs/runs/dm-issue-43/mf3d_pairs.py", "mode": "r3" if a.r3 else "dry",
           "constants": {"h_win": H_WIN, "shift": SHIFT}, "paths": {}, "checks": []}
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
        rec["checks"].append({"check": f"join ({name})", "ok": jok, "control": "shifted by one, they must not agree",
                              "control_fails": jctl})
        say(f"== {name} ({time.perf_counter() - t1:.0f} s): {'PASS' if jok else 'FAIL'} join; control (shifted by one): "
            f"{'disagrees, as it must' if jctl else 'AGREES'}")
        if not jok:
            continue
        pok = all(p["pair_ok"] for p in parts)
        npix = sum(p["n"] for p in parts)
        pctl = None if npix == 0 else not all(p["pair_swapped_ok"] for p in parts)
        rec["checks"].append({"check": f"pair ({name}): at every detected pixel, n holds the window's largest "
                                       "rho^ - 2 sigma^ and f its smallest rho^ + 2 sigma^", "ok": pok,
                              "control": "n and f swapped must fail", "control_fails": pctl})
        say(f"   {'PASS' if pok else 'FAIL'} pair ({name}); control (swapped): "
            + ("not applicable (no detected pixel)" if pctl is None else
               "fails, as it must" if pctl else "DOES NOT FAIL"))
        res = summarize(name, parts)
        rec["paths"][name] = res
        rec["checks"].append({"check": f"far member's control ({name})", "ok": True,
                              "control": f"with the far member's truth {SHIFT} columns away, the shares of true pairs "
                                         "and of both right fall", "control_fails": res["control_fails"]})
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
