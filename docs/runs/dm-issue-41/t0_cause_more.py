"""#41, Code: why T0 on R3 selects no model term, part 2 (diagnostic, not a check; reads the truth; no setting changed).

Reads the per-feature arrays t0_cause.py saved (runs/s16-logs/t0_cause_arrays.npz: T0's tracked features on R3, both
paths, reproduced from stage16_T0.json) and the 1024-spp records, and asks five questions:
1. A bias of the geometry? The signed error by psi (a rotation or a convention error flips sign with cot psi) and its
   regression on the true rho's gradient across the pixel (a sub-pixel offset between the image and the truth).
2. Does the error scale with the noise part? |e| against sigma_noise, by decile of sigma_noise.
3. Occlusion: the share of the window's 25 true points visible (M1.3's test, deep/oracle.py visible) in every look
   whose rung was accepted; the centre's alone.
4. The change of scale between the reference and the last accepted rung: |ln(r_ref / r_rung)| of the true point.
5. The surfaces: the instance names of the surfaces with the most misses (fov-render info --catalogue).
A miss is a feature not calibrated at the grid's largest term, 2 %: t_i > 2 % (t_i as in t0_cause.py).

    .venv/bin/python docs/runs/dm-issue-41/t0_cause.py --out docs/runs/dm-issue-41/t0_cause.txt      # first
    .venv/bin/python -m fov_render info --blend scenes/classroom/classroom_eye.blend --catalogue \
        --json runs/s16-logs/classroom_info.json
    .venv/bin/python docs/runs/dm-issue-41/t0_cause_more.py --catalogue runs/s16-logs/classroom_info.json \
        --out docs/runs/dm-issue-41/t0_cause_more.txt
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from deep import mtrack as mk, oracle as orc, sensor as sn  # noqa: E402

ARRAYS = "runs/s16-logs/t0_cause_arrays.npz"
R1024 = {"straight": "runs/r3-straight-1024", "turn": "runs/r3-turn-1024"}
RUNGS = mk.TRACK["rungs_cm"]
MISS_TERM = 0.02


def main():
    global ARRAYS, R1024
    ap = argparse.ArgumentParser()
    ap.add_argument("--arrays", default=ARRAYS, help="t0_cause.py's per-feature arrays")
    ap.add_argument("--turn1024", default=R1024["turn"], help="the turn's 1024-spp run (its records)")
    ap.add_argument("--catalogue", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    ARRAYS, R1024 = a.arrays, dict(R1024, turn=a.turn1024)
    P = dict(np.load(ARRAYS, allow_pickle=True))
    n = len(P["rho"])
    rel = P["rho"] / P["rt"] - 1
    e = np.abs(rel)
    with np.errstate(invalid="ignore"):
        need = np.sqrt(np.maximum(0.0, (np.abs(P["rho"] - P["rt"]) / 1.96) ** 2 - P["sigma_noise"] ** 2)) / P["rho"]
    zn = np.abs(P["rho"] - P["rt"]) / P["sigma_noise"]
    miss = ~(need <= MISS_TERM)
    lines, rec = [], {"arrays": ARRAYS, "features": int(n), "miss_term": MISS_TERM}
    say = lambda m: (print(m, flush=True), lines.append(m))

    def row(m):
        k = int(m.sum())
        if k == 0:
            return {"features": 0}
        return {"features": k, "share": k / n, "median_rel_err": float(np.median(e[m])),
                "p95_rel_err": float(np.percentile(e[m], 95)), "median_abs_z_noise": float(np.median(zn[m])),
                "calibrated_1.5%": float((need[m] <= 0.015).mean()), "calibrated_2%": float((need[m] <= 0.02).mean()),
                "term_for_95%": float(np.percentile(need[m], 95)), "share_of_misses": float((m & miss).sum() / miss.sum())}

    def show(label, r):
        if r["features"]:
            say(f"  {label}: {r['features']:,} ({r['share']:.1%}); median |e| {r['median_rel_err']:.4f}, 95th "
                f"{r['p95_rel_err']:.4f}; median |z_noise| {r['median_abs_z_noise']:.2f}; calibrated at 1.5 % / 2 % "
                f"{r['calibrated_1.5%']:.3f} / {r['calibrated_2%']:.3f}; the term for 95 % {r['term_for_95%']:.4f}; "
                f"{r['share_of_misses']:.1%} of the misses")

    # per-feature geometry from the records: the true rho's gradient, the window's visibility, the scale change
    grad = np.full((n, 2), np.nan)
    minvis = np.ones(n)
    ctr_vis = np.ones(n, bool)
    scale = np.full(n, np.nan)
    fan = None
    for name, rdir in R1024.items():
        _, L = orc.load(rdir)
        m = P["path"] == name
        for j in np.unique(P["j"][m]):
            rj = orc.record(L[j][0])
            H, W = (int(x) for x in rj.raster_shape)
            fan = fan or sn.SlitFan(width=W)
            cj = np.asarray(L[j][1], float)
            pos = rj.position_w.astype(np.float64).reshape(H, W, 3)
            rt = np.where(np.isfinite(rj.distance_m), 1.0 / np.linalg.norm(rj.position_w - cj, axis=-1),
                          np.nan).reshape(H, W)
            k = np.flatnonzero(m & (P["j"] == j))
            r, c = P["rows"][k], P["cols"][k]
            assert np.allclose(rt[r, c], P["rt"][k], rtol=1e-9), "the truth differs from t0_cause's"
            grad[k, 0] = (rt[np.clip(r + 1, 0, H - 1), c] - rt[np.clip(r - 1, 0, H - 1), c]) / 2 / P["rt"][k]
            grad[k, 1] = (rt[r, (c + 1) % W] - rt[r, (c - 1) % W]) / 2 / P["rt"][k]
            win = np.stack([pos[np.clip(r + dr, 0, H - 1), (c + dc) % W] for dr, dc in mk._offsets(2)], 1)
            fin = np.all(np.isfinite(win), 2)
            for ir, kcm in enumerate(RUNGS):
                act = P["rungs"][k] > ir
                if not act.any():
                    continue
                reck = orc.record(L[j + kcm][0])
                Pw = win[act].reshape(-1, 3)
                ok = np.all(np.isfinite(Pw), 1)
                v = np.zeros(len(Pw), bool)
                v[ok] = orc.visible(reck, np.asarray(L[j + kcm][1], float), np.asarray(L[j + kcm][2], float), Pw[ok], fan)
                v = v.reshape(-1, 25)
                frac = (v & fin[act]).sum(1) / np.maximum(fin[act].sum(1), 1)
                ka = k[act]
                minvis[ka] = np.minimum(minvis[ka], frac)
                ctr_vis[ka] &= v[:, 12]
            last = np.array([RUNGS[t - 1] for t in P["rungs"][k]])
            ck = np.stack([np.asarray(L[j + t][1], float) for t in last])
            X = pos[r, c]
            scale[k] = np.linalg.norm(X - cj, axis=1) / np.linalg.norm(X - ck, axis=1)

    # 1. a bias of the geometry
    say("== 1. a bias of the geometry? the signed error by psi (median), against the median |e|")
    rec["signed_by_psi"] = {}
    for name in R1024:
        for lo in range(15, 165, 15):
            m = (P["path"] == name) & (P["psi"] >= lo) & (P["psi"] < lo + 15)
            if m.sum() >= 500:
                rec["signed_by_psi"][f"{name} {lo}-{lo + 15}"] = {"features": int(m.sum()),
                                                                  "median_signed": float(np.median(rel[m])),
                                                                  "median_abs": float(np.median(e[m]))}
                say(f"  {name}, psi {lo}-{lo + 15}: {int(m.sum()):,}; signed {np.median(rel[m]):+.4f}, |e| "
                    f"{np.median(e[m]):.4f}")
    rec["gradient_regression"] = {}
    for name in R1024:
        m = (P["path"] == name) & np.all(np.isfinite(grad), 1) & (e < 0.2)
        d, _, _, _ = np.linalg.lstsq(grad[m], rel[m], rcond=None)
        expl = 1 - np.var(rel[m] - grad[m] @ d) / np.var(rel[m])
        rec["gradient_regression"][name] = {"dr_px": float(d[0]), "dc_px": float(d[1]), "variance_explained": float(expl)}
        say(f"  {name}: the signed error regressed on the true rho's gradient (|e| < 20 %): offset {d[0]:+.3f} px in "
            f"rows, {d[1]:+.3f} px in columns; variance explained {expl:.4f}")
    # 2. the noise
    say("== 2. does the error scale with the noise part? by decile of sigma_noise / rho")
    sn_ = P["sigma_noise"] / P["rho"]
    qs = np.percentile(sn_, [0, 10, 25, 50, 75, 90, 100])
    rec["by_sigma_noise"] = {}
    for lo, hi in zip(qs[:-1], qs[1:]):
        m = (sn_ >= lo) & (sn_ <= hi)
        v = {"features": int(m.sum()), "median_sigma_noise": float(np.median(sn_[m])),
             "median_rel_err": float(np.median(e[m])), "ratio": float(np.median(e[m]) / np.median(sn_[m])),
             "within_1.96_sigma_noise": float((e[m] <= 1.96 * sn_[m]).mean())}
        rec["by_sigma_noise"][f"{lo:.4f}-{hi:.4f}"] = v
        say(f"  sigma_noise {lo:.4f}-{hi:.4f}: {v['features']:,}; median sigma_noise {v['median_sigma_noise']:.4f}, "
            f"median |e| {v['median_rel_err']:.4f} (ratio {v['ratio']:.2f}; a Gaussian's 0.67); within 1.96 "
            f"sigma_noise {v['within_1.96_sigma_noise']:.3f}")
    # 3. occlusion
    say("== 3. occlusion: the window's true points visible in every look whose rung was accepted")
    cls = {"the centre occluded in some accepted rung": ~ctr_vis, "window fully visible": minvis >= 1,
           "window 80-100 % visible": (minvis >= 0.8) & (minvis < 1), "window < 80 % visible": minvis < 0.8}
    for name in R1024:
        cls[f"{name}, window fully visible"] = (P["path"] == name) & (minvis >= 1)
    rec["occlusion"] = {}
    for k, m in cls.items():
        rec["occlusion"][k] = row(m)
        show(k, rec["occlusion"][k])
    # 4. the change of scale
    ls = np.abs(np.log(scale))
    bins = ((0, 0.02), (0.02, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 0.4), (0.4, 9.0))
    rec["scale_change"] = {}
    for label, sel in (("every tracked feature, window fully visible (at its last rung)", minvis >= 1),
                       ("the tracks that reach 64 cm, window fully visible", (P["rungs"] == len(RUNGS)) & (minvis >= 1)),
                       ("the tracks that reach 64 cm, window fully visible, psi 60-120",
                        (P["rungs"] == len(RUNGS)) & (minvis >= 1) & (P["psi"] >= 60) & (P["psi"] < 120))):
        say(f"== 4. {label}; by the change of scale |ln(r_ref / r_last rung)|")
        rec["scale_change"][label] = {}
        for lo, hi in bins:
            m = sel & (ls >= lo) & (ls < hi)
            if m.sum():
                rec["scale_change"][label][f"{lo:g}-{hi:g}"] = row(m)
                show(f"{lo:g}-{hi:g}", rec["scale_change"][label][f"{lo:g}-{hi:g}"])
    # 5. the surfaces
    names = {}
    if a.catalogue:
        cat = json.loads(Path(a.catalogue).read_text())["instances"]["entries"]
        names = {int(x["id"]): x["name"] for x in cat}
    ids, cnt = np.unique(P["iid"][miss], return_counts=True)
    say("== 5. the surfaces with the most misses (instance_id, name)")
    rec["surfaces"] = {}
    for i in ids[np.argsort(-cnt)][:12]:
        r = row(P["iid"] == i)
        r["name"] = names.get(int(i))
        rec["surfaces"][int(i)] = r
        show(f"{int(i)} {r['name']}", r)
    # 6. terms beyond P-D16's grid (for the decision only; the grid is P-D16's and unchanged): calibration and the
    # sigma-halved control (stage16's _calib: |e| <= 1.96 sigma and <= 0.98 sigma) per path, pooled
    say("== 6. terms beyond the grid (for the decision only): calibrated / sigma halved, straight, turn, pooled")
    rec["beyond_grid"] = {}
    for t in (0.02, 0.025, 0.03, 0.035, 0.04):
        sg = np.sqrt(P["sigma_noise"] ** 2 + (t * P["rho"]) ** 2)
        d = np.abs(P["rho"] - P["rt"])
        v = {}
        for name, m in (("straight", P["path"] == "straight"), ("turn", P["path"] == "turn"),
                        ("pooled", np.ones(n, bool))):
            v[name] = {"calibrated": float((d[m] <= 1.96 * sg[m]).mean()), "halved": float((d[m] <= 0.98 * sg[m]).mean())}
        rec["beyond_grid"][f"{t:g}"] = v
        say(f"  {t:.1%}: " + "; ".join(f"{k} {x['calibrated']:.3f} / {x['halved']:.3f}" for k, x in v.items()))
    if a.out:
        Path(a.out).write_text("\n".join(lines) + "\n")
        Path(a.out).with_suffix(".json").write_text(json.dumps(rec, indent=1, default=float))


if __name__ == "__main__":
    main()
