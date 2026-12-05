"""#41, Code: why T0 on R3 selects no model term (diagnostic, not a check; reads the truth; no setting changed).

T0 (the oracle: each rung's Gauss-Newton starts at the window centre's true rho) runs as `stage16 --tiers T0` runs it
(deep/mtrack.py's track_reference, TRACK with the planar window, the model term 1.5 %; MF1b's seeds with a true point),
at the 12 references of R3's two paths. It first reproduces stage16_T0.json (tracked features and calibration at
1.5 %), then splits T0's tracked features by what the truth says about each one:
- the term each feature needs: t_i = sqrt(max(0, (|rho^ - rho| / 1.96)^2 - sigma_noise^2)) / rho^, so a feature is
  calibrated at the term t when t >= t_i; the term at which 95 % would be calibrated is t_i's 95th percentile;
- the nearest true depth edge (deep/mflow.py's ratio test on the true range, at +/-2, 4, 7, 12 px);
- the window's non-planarity: the rms residual of a plane fitted to the true inverse range over the 9 x 9 pixels about
  the feature (the 5 x 5 window and the 1.5 px blur), relative to rho; a miss in the 9 x 9 is its own class;
- a lamp within 7 px (#38's split: the reference's luminance >= 2);
- the surface (the record's instance_id at the feature's pixel);
- the error after each rung, for the tracks that reach 64 cm (rho^ fused over the seed and the rungs so far).

    .venv/bin/python docs/runs/dm-issue-41/t0_cause.py --out docs/runs/dm-issue-41/t0_cause.txt
On another T0 record (#41's render test, the turn with the floor diffuse): --record, --turn128, --turn1024, --arrays.
The arrays carry, where the tracker records them (from 82ef388), each accepted rung's q, the stopping rung's q and the
window's final gradients (per pixel, relative to rho).
"""
import argparse
import json
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from deep import assess as asx, e2e, mflow as mf, mtrack as mk, oracle as orc  # noqa: E402

PATHS = {"straight": ("runs/r3-straight", "runs/r3-straight-1024"), "turn": ("runs/r3-turn", "runs/r3-turn-1024")}
RECORD = "docs/runs/dm-issue-41/stage16_T0.json"
RINGS = (2, 4, 7, 12)
PLANE_BINS = {"< 0.1 %": (0.0, 0.001), "0.1-0.5 %": (0.001, 0.005), "0.5-2 %": (0.005, 0.02), ">= 2 %": (0.02, np.inf)}
LAMP, NEAR = 2.0, 7
CTX = {}


def edge_within(rng, r):
    mx, mn = np.zeros(rng.shape), np.full(rng.shape, np.inf)
    for dr in range(-r, r + 1):
        for dc in range(-r, r + 1):
            sh = mf._shift(rng, dr, dc)
            mx, mn = np.fmax(mx, sh), np.fmin(mn, sh)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (mx / mn) > mf.mt.EDGE_RATIO


def nonplanarity(rho_t, rows, cols, h=4):
    """rms residual of a plane fitted to the true rho over the (2h+1)^2 pixels about each feature, over rho; nan if the
    window holds a miss."""
    Y = mk._window(rho_t, rows, cols, h)                                       # (n, 81)
    off = np.array(mk._offsets(h), float)
    X = np.stack([np.ones(len(off)), off[:, 1], off[:, 0]], 1)                 # (81, 3)
    coef = Y @ np.linalg.pinv(X).T
    res = Y - coef @ X.T
    out = np.sqrt(np.mean(res ** 2, 1)) / Y[:, len(off) // 2]
    out[~np.all(np.isfinite(Y), 1)] = np.nan
    return out


def one_reference(j):
    hi, lo, truth, s, l1024_paths = (CTX[k] for k in ("hi", "lo", "truth", "s", "rec_paths"))
    _, c, R, I, _ = hi[j]
    c = np.asarray(c, float)
    nz = mf.noise_model(np.asarray(I, float), np.asarray(lo[j][3], float), mf.SETTINGS_B)
    o = mf.detect(hi, j, nz, mf.SETTINGS_B)
    rng = mk._truth_range(truth, j, c)
    keep = o["detected"] & (o["rho"] > 0)
    r_, c_ = np.nonzero(keep)
    rt = 1.0 / rng[r_, c_]
    hit = np.isfinite(rt)
    r_, c_, rt = r_[hit], c_[hit], rt[hit]
    seeds = {"rows": r_, "cols": c_, "rho0": o["rho"][r_, c_], "sig0": o["sigma"][r_, c_],
             "sig0_noise": o["sigma_noise"][r_, c_]}
    tr = mk.track_reference(hi, j, nz, seeds, s=s, mode="oracle", truth_rho=rt)
    edges = {r: edge_within(rng, r)[r_, c_] for r in RINGS}
    lum = np.nan_to_num(np.asarray(I, float))
    near_lamp = mf._maxf((lum >= LAMP).astype(np.float64), NEAR)[r_, c_] > 0
    H, W = rng.shape
    iid = np.asarray(orc.record(l1024_paths[j]).instance_id).reshape(H, W)[r_, c_]
    with np.errstate(divide="ignore", invalid="ignore"):
        rho_t = 1.0 / rng
    npl = nonplanarity(rho_t, r_, c_)
    return {"j": np.full(len(r_), j), "rows": r_, "cols": c_, "psi": o["psi"][r_, c_], "rng": rng[r_, c_], "rt": rt,
            "rho0": seeds["rho0"], "rho": tr["rho"], "sigma": tr["sigma"], "sigma_noise": tr["sigma_noise"],
            "rungs": tr["rungs"], "stop": tr["stop"], "hist": tr["hist"], "lamp": near_lamp, "iid": iid,
            "nonplanar": npl, **{f"edge{r}": e for r, e in edges.items()},
            **{k: tr[k] for k in ("q", "q_stop", "grad") if k in tr}}


def share(m, x):
    return float(x[m].mean()) if m.any() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", default=None)
    ap.add_argument("--record", default=RECORD, help="the T0 record to reproduce")
    ap.add_argument("--turn128", default=PATHS["turn"][0])
    ap.add_argument("--turn1024", default=PATHS["turn"][1])
    ap.add_argument("--arrays", default="runs/s16-logs/t0_cause_arrays.npz", help="where the per-feature arrays go")
    a = ap.parse_args()
    paths = dict(PATHS, turn=(a.turn128, a.turn1024))
    rec0 = json.loads(Path(a.record).read_text())
    for name, (r128, r1024) in paths.items():
        assert rec0["sources"][{"straight": "r128", "turn": "turn128"}[name]] == r128, f"{name}: not the record's renders"
        assert rec0["sources"][{"straight": "r1024", "turn": "turn1024"}[name]] == r1024, f"{name}: not the record's renders"
    s = dict(mk.TRACK)
    assert json.loads(json.dumps(s)) == rec0["settings"], "TRACK differs from the T0 record's settings"
    rec = {"record": a.record, "renders": paths, "settings": s, "paths": {}}
    lines = []
    say = lambda m: (print(m, flush=True), lines.append(m))
    t0 = time.perf_counter()
    pooled = []
    for name, (r128, r1024) in paths.items():
        _, L = orc.load(r128)
        refs = asx.references(len(L))
        l128, truth, _, _ = e2e.render_path(r128, refs=refs)
        l1024, _, _, _ = e2e.render_path(r1024, refs=refs)
        _, L1024 = orc.load(r1024)
        CTX.clear()
        CTX.update(hi=l1024, lo=l128, truth=truth, s=s, rec_paths={j: L1024[j][0] for j in refs})
        with ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context("fork")) as ex:
            parts = list(ex.map(one_reference, refs))
        A = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        A["path"] = np.full(len(A["j"]), name)
        tracked = (A["rungs"] >= 1) & np.isfinite(A["rho"])
        e = np.abs(A["rho"] - A["rt"])
        cal = e <= 1.96 * A["sigma"]
        r0 = rec0["paths"][name]["calibration"]["T0"]
        repro = {"tracked": [int(tracked.sum()), r0["tracked"]],
                 "calibrated_1.5%": [float(cal[tracked].mean()), r0["calibrated"]]}
        ok = repro["tracked"][0] == repro["tracked"][1] and abs(repro["calibrated_1.5%"][0] - r0["calibrated"]) < 1e-12
        say(f"== {name}: reproduces {a.record}: {ok} {repro} ({time.perf_counter() - t0:.0f} s)")
        rec["paths"][name] = {"reproduces": ok, "reproduction": repro}
        pooled.append({k: v[tracked] for k, v in A.items()})
    P = {k: np.concatenate([p[k] for p in pooled]) for k in pooled[0]}
    e = np.abs(P["rho"] - P["rt"])
    rel = e / P["rt"]
    with np.errstate(invalid="ignore"):
        need = np.sqrt(np.maximum(0.0, (e / 1.96) ** 2 - P["sigma_noise"] ** 2)) / P["rho"]
    zn = (P["rho"] - P["rt"]) / P["sigma_noise"]

    def row(m):
        n = int(m.sum())
        if n == 0:
            return {"features": 0}
        return {"features": n, "share": n / len(m), "median_rel_err": float(np.median(rel[m])),
                "p95_rel_err": float(np.percentile(rel[m], 95)),
                "calibrated_1.5%": float((need[m] <= 0.015).mean()), "calibrated_2%": float((need[m] <= 0.02).mean()),
                "term_for_95%": float(np.percentile(need[m], 95)),
                "share_of_misses_2%": float((m & (need > 0.02)).sum() / max(1, (need > 0.02).sum()))}

    out = {}
    say(f"\n== pooled (both paths): {len(e)} tracked features")
    say(f"  calibrated at 1.5 % / 2 %: {(need <= 0.015).mean():.4f} / {(need <= 0.02).mean():.4f}; the term for 95 %: "
        f"{np.percentile(need, 95):.4f}; for 90 %: {np.percentile(need, 90):.4f}")
    say(f"  relative error: median {np.median(rel):.4f}, 68th {np.percentile(rel, 68):.4f}, 90th "
        f"{np.percentile(rel, 90):.4f}, 95th {np.percentile(rel, 95):.4f}, 99th {np.percentile(rel, 99):.4f}")
    say(f"  z on the noise part alone: median |z| {np.median(np.abs(zn)):.2f} (a Gaussian's 0.67), |z| <= 1.96 "
        f"{(np.abs(zn) <= 1.96).mean():.3f}; median sigma_noise / rho {np.median(P['sigma_noise'] / P['rho']):.4f}")
    out["pooled"] = {"tracked": int(len(e)), "calibrated_1.5%": float((need <= 0.015).mean()),
                     "calibrated_2%": float((need <= 0.02).mean()), "term_for_95%": float(np.percentile(need, 95)),
                     "term_for_90%": float(np.percentile(need, 90)),
                     "rel_err_percentiles": {str(q): float(np.percentile(rel, q)) for q in (50, 68, 90, 95, 99)},
                     "median_abs_z_noise": float(np.median(np.abs(zn))),
                     "z_noise_within_1.96": float((np.abs(zn) <= 1.96).mean())}
    classes = {}
    for name in PATHS:
        classes[f"path: {name}"] = P["path"] == name
    prev = np.zeros(len(e), bool)
    for r in RINGS:
        classes[f"edge: within {r} px" if r == 2 else f"edge: within {RINGS[RINGS.index(r) - 1] + 1}-{r} px"] = P[f"edge{r}"] & ~prev
        prev = prev | P[f"edge{r}"]
    classes[f"edge: none within {RINGS[-1]} px"] = ~prev
    npl = P["nonplanar"]
    classes["nonplanar: a miss in the 9 x 9"] = ~np.isfinite(npl)
    for k, (lo_, hi_) in PLANE_BINS.items():
        classes[f"nonplanar: {k}"] = np.isfinite(npl) & (npl >= lo_) & (npl < hi_)
    classes["lamp within 7 px"] = P["lamp"]
    classes["no lamp within 7 px"] = ~P["lamp"]
    for k, (lo_, hi_) in mf.RANGE_BINS.items():
        classes[f"range: {k}"] = (P["rng"] >= lo_) & (P["rng"] < hi_)
    for k, nrg in mk.RUNG_BINS.items():
        if nrg:
            classes[f"last rung: {k}"] = P["rungs"] == nrg
    clean = ~prev & np.isfinite(npl) & (npl < 0.005) & ~P["lamp"]
    classes["no edge within 12 px, plane residual < 0.5 %, no lamp"] = clean
    say("\n== by class (pooled): features, share, median rel err, 95th rel err, calibrated at 1.5 % / 2 %, the term "
        "for 95 %, share of the misses at 2 %")
    for k, m in classes.items():
        r = row(m)
        out.setdefault("classes", {})[k] = r
        if r["features"]:
            say(f"  {k}: {r['features']:,} ({r['share']:.1%}); {r['median_rel_err']:.4f}, {r['p95_rel_err']:.4f}; "
                f"{r['calibrated_1.5%']:.3f} / {r['calibrated_2%']:.3f}; {r['term_for_95%']:.4f}; "
                f"{r['share_of_misses_2%']:.1%}")
    # the surfaces: the instances with the most misses at 2 %
    miss = need > 0.02
    ids, cnt = np.unique(P["iid"][miss], return_counts=True)
    top = ids[np.argsort(-cnt)][:12]
    say("\n== the surfaces (instance_id) with the most misses at 2 %: id, features, misses (share of all misses), "
        "calibrated at 2 %, median rel err")
    out["instances"] = {}
    for i in top:
        m = P["iid"] == i
        r = {"features": int(m.sum()), "misses_2%": int((m & miss).sum()), "share_of_misses": float((m & miss).sum() / miss.sum()),
             "calibrated_2%": float((~miss[m]).mean()), "median_rel_err": float(np.median(rel[m]))}
        out["instances"][int(i)] = r
        say(f"  {int(i)}: {r['features']:,}, {r['misses_2%']:,} ({r['share_of_misses']:.1%}), {r['calibrated_2%']:.3f}, "
            f"{r['median_rel_err']:.4f}")
    # the error after each rung, the tracks that reach 64 cm
    full = P["rungs"] == len(s["rungs_cm"])
    hist = np.abs(P["hist"][full] / P["rt"][full][:, None] - 1)
    sgn = P["hist"][full] / P["rt"][full][:, None] - 1
    say(f"\n== the tracks that reach 64 cm ({int(full.sum()):,}): |rel err| of rho^ after each rung (median; 90th)")
    out["after_each_rung_full_tracks"] = {}
    for i, kcm in enumerate(s["rungs_cm"]):
        v = {"median": float(np.median(hist[:, i])), "p90": float(np.percentile(hist[:, i], 90)),
             "median_signed": float(np.median(sgn[:, i]))}
        out["after_each_rung_full_tracks"][f"{kcm} cm"] = v
        say(f"  {kcm} cm: {v['median']:.4f}; {v['p90']:.4f} (signed median {v['median_signed']:+.4f})")
    d = P["hist"][full][:, -1] - P["hist"][full][:, 1]
    say(f"  the change from 8 to 64 cm, relative to rho: median |.| {np.median(np.abs(d / P['rt'][full])):.4f}")
    rec.update(out)
    rec["seconds"] = round(time.perf_counter() - t0, 1)
    if a.out:
        Path(a.out).write_text("\n".join(lines) + "\n")
        Path(a.out).with_suffix(".json").write_text(json.dumps(rec, indent=1, default=float))
        np.savez_compressed(Path(a.arrays), **{k: v for k, v in P.items()})


if __name__ == "__main__":
    main()
