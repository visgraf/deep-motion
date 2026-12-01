"""#41, T0 on R3 under P-D17: why the turn stays below the straight path (Code, the workstation; a diagnostic, not a
check: it reads the truth and changes no setting).

Reads the per-feature arrays t0_cause.py saved (runs/s16-logs/t0_cause_arrays.npz, T0's tracked features on R3
reproduced from stage16_T0.json), the 1024-spp records, and the surfaces' materials t0_materials.py printed (run in
Blender). Asks:
1. the window's scale: the tracker takes it from the centre's depth alone (scale_from "depth"); the true window lies on
   its surface. |ln(s_true / s_used)| at the last accepted rung, and the true map's anisotropy ln(sv1 / sv2).
2. a registration error between the images and the poses: the signed error regressed on the 64 cm rung's epipolar
   direction (a pixel offset (dr, dc) there gives d rho = J.(dr, dc) / |J|^2), per path and per reference.
3. the last rung and the stops, per path.
4. the surfaces, per path; and the floor against the rest, per reference.
5. the floor by the ray's world azimuth (0 = +X, the window wall).
A miss: not calibrated at 2 % (as t0_cause.py)."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "external" / "fov-render"))
from deep import mflow as mf  # noqa: E402
from deep import mtrack as mk  # noqa: E402
from deep import oracle as orc  # noqa: E402

ARRAYS = "runs/s16-logs/t0_cause_arrays.npz"
R1024 = {"straight": "runs/r3-straight-1024", "turn": "runs/r3-turn-1024"}
RUNGS = [4, 8, 16, 32, 64]
FLOOR = 178
SURFACES = {178: "sol", 110: "beams", 210: "wall.008", 120: "ceilingAirVent.003", 224: "woodBase", 111: "blackBoard"}


def main():
    global ARRAYS, R1024
    ap = argparse.ArgumentParser()
    ap.add_argument("--arrays", default=ARRAYS, help="t0_cause.py's per-feature arrays")
    ap.add_argument("--turn1024", default=R1024["turn"], help="the turn's 1024-spp run (its records)")
    ap.add_argument("--materials", default=None, help="t0_materials.py's output (JSON lines after 'MAT ')")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    ARRAYS, R1024 = a.arrays, dict(R1024, turn=a.turn1024)
    P = dict(np.load(ARRAYS, allow_pickle=True))
    n = len(P["rho"])
    need = np.sqrt(np.maximum(0, (np.abs(P["rho"] - P["rt"]) / 1.96) ** 2 - P["sigma_noise"] ** 2)) / P["rho"]
    cal = need <= 0.02
    e = np.abs(P["rho"] / P["rt"] - 1)
    zn = np.abs(P["rho"] - P["rt"]) / P["sigma_noise"]
    lines, rec = [], {}

    def say(s):
        print(s)
        lines.append(s)

    def row(m):
        return {"features": int(m.sum()), "calibrated_2%": float(cal[m].mean()) if m.any() else None,
                "median_rel_err": float(np.median(e[m])) if m.any() else None,
                "median_abs_z_noise": float(np.median(zn[m])) if m.any() else None,
                "share_of_misses": float((m & ~cal).sum() / max((~cal).sum(), 1))}

    def show(label, r):
        if r["features"] >= 300:
            say(f"  {label}: {r['features']:,}; calibrated at 2 % {r['calibrated_2%']:.3f}; median |e| "
                f"{r['median_rel_err']:.4f}; median |z_noise| {r['median_abs_z_noise']:.2f}; "
                f"{r['share_of_misses']:.1%} of the misses")

    # geometry from the records
    offs = np.array(mk._offsets(2), float)
    s_true, s_used, sv = np.full(n, np.nan), np.full(n, np.nan), np.full((n, 2), np.nan)
    J = np.full((n, 2), np.nan)
    waz = np.full(n, np.nan)
    for name, rdir in R1024.items():
        _, L = orc.load(rdir)
        m = P["path"] == name
        for j in np.unique(P["j"][m]):
            rj = orc.record(L[j][0])
            H, W = (int(x) for x in rj.raster_shape)
            pos = rj.position_w.astype(np.float64).reshape(H, W, 3)
            cj, Rj = np.asarray(L[j][1], float), np.asarray(L[j][2], float)
            dirs = mf.local_dirs(W)[0] @ Rj.T
            k = np.flatnonzero(m & (P["j"] == j))
            r, c = P["rows"][k], P["cols"][k]
            d0 = dirs[r, c]
            waz[k] = np.degrees(np.arctan2(d0[:, 1], d0[:, 0]))
            kt = k[P["rungs"][k] >= 1]
            rt_, ct_ = P["rows"][kt], P["cols"][kt]
            win = np.stack([pos[np.clip(rt_ + dr, 0, H - 1), (ct_ + dc) % W] for dr, dc in mk._offsets(2)], 1)
            D = np.stack([dirs[np.clip(rt_ + dr, 0, H - 1), (ct_ + dc) % W] for dr, dc in mk._offsets(2)], 1)
            Xc = cj + D / P["rt"][kt][:, None, None]
            last = np.array([RUNGS[t - 1] for t in P["rungs"][kt]])
            for kcm in RUNGS:
                q = last == kcm
                if not q.any():
                    continue
                ck, Rk = np.asarray(L[j + kcm][1], float), np.asarray(L[j + kcm][2], float)
                st, svt = mk.window_scale(*mf.pixel_of((win[q] - ck) @ Rk, W), offs, W)
                su, _ = mk.window_scale(*mf.pixel_of((Xc[q] - ck) @ Rk, W), offs, W)
                s_true[kt[q]], s_used[kt[q]], sv[kt[q]] = st, su, svt
            kf = k[P["rungs"][k] == 5]
            if len(kf):
                ck, Rk = np.asarray(L[j + 64][1], float), np.asarray(L[j + 64][2], float)
                d = dirs[P["rows"][kf], P["cols"][kf]]
                b, rho = ck - cj, P["rt"][kf]
                eps = 1e-4 * rho
                rp, cp = mf.pixel_of((d - (rho + eps)[:, None] * b) @ Rk, W)
                rm, cm = mf.pixel_of((d - (rho - eps)[:, None] * b) @ Rk, W)
                J[kf, 0] = (rp - rm) / (2 * eps)
                J[kf, 1] = ((cp - cm + W / 2) % W - W / 2) / (2 * eps)

    # 1. the window's scale
    ls = np.abs(np.log(s_true / s_used))
    an = np.log(sv[:, 0] / sv[:, 1])
    rec["scale"] = {}
    for name in R1024:
        m = (P["path"] == name) & np.isfinite(ls) & np.isfinite(an)
        rec["scale"][name] = {"median_scale_err": float(np.median(ls[m])), "p90_scale_err": float(np.percentile(ls[m], 90)),
                              "median_anisotropy": float(np.median(an[m])), "p90_anisotropy": float(np.percentile(an[m], 90)),
                              "by_scale_err": {}, "by_anisotropy": {}}
        say(f"== 1. {name}: the depth-only scale's error |ln(s_true / s_used)| at the last rung: median "
            f"{np.median(ls[m]):.4f}, 90th {np.percentile(ls[m], 90):.4f}; the true map's anisotropy ln(sv1 / sv2): "
            f"median {np.median(an[m]):.4f}, 90th {np.percentile(an[m], 90):.4f}")
        for lo, hi in ((0, .02), (.02, .05), (.05, .1), (.1, .2), (.2, 9)):
            r_ = row(m & (ls >= lo) & (ls < hi))
            rec["scale"][name]["by_scale_err"][f"{lo:g}-{hi:g}"] = r_
            show(f"scale error {lo:g}-{hi:g}", r_)
        for lo, hi in ((0, .05), (.05, .1), (.1, .2), (.2, .4), (.4, 9)):
            r_ = row(m & (an >= lo) & (an < hi))
            rec["scale"][name]["by_anisotropy"][f"{lo:g}-{hi:g}"] = r_
            show(f"anisotropy {lo:g}-{hi:g}", r_)
        r_ = row(m & (ls < 0.02) & (an < 0.05))
        rec["scale"][name]["scale_err<0.02_and_anisotropy<0.05"] = r_
        show("scale error < 0.02 and anisotropy < 0.05", r_)

    # 2. registration
    dr_ = P["rho"] - P["rt"]

    def fit(mm):
        X = J[mm] / (J[mm] ** 2).sum(1)[:, None]
        d, *_ = np.linalg.lstsq(X, dr_[mm], rcond=None)
        return {"dr_px": float(d[0]), "dc_px": float(d[1]),
                "variance_explained": float(1 - (dr_[mm] - X @ d).var() / dr_[mm].var()), "features": int(mm.sum())}

    rec["registration"] = {}
    for name in R1024:
        m = (P["path"] == name) & np.all(np.isfinite(J), 1) & (e < 0.2)
        f = fit(m)
        rec["registration"][name] = {"all": f, "by_reference": {}}
        say(f"== 2. {name} (tracks to 64 cm, |e| < 20 %): an offset in the 64 cm look of {f['dr_px']:+.3f} px in rows, "
            f"{f['dc_px']:+.3f} px in columns; variance explained {f['variance_explained']:.4f}")
        for j in np.unique(P["j"][m]):
            fj = fit(m & (P["j"] == j))
            rec["registration"][name]["by_reference"][int(j)] = fj
            say(f"  reference {j}: {fj['dr_px']:+.3f} rows, {fj['dc_px']:+.3f} columns; explained "
                f"{fj['variance_explained']:.3f}")

    # 3. the last rung and the stops
    rec["last_rung"] = {}
    for name in R1024:
        say(f"== 3. {name}: by the last accepted rung (stops: q / latitude / end of path / not finite)")
        rec["last_rung"][name] = {}
        for t in range(1, 6):
            m = (P["path"] == name) & (P["rungs"] == t)
            bc = np.bincount(P["stop"][m], minlength=7)
            r_ = dict(row(m), stops={"q": int(bc[2]), "latitude": int(bc[3]), "end of path": int(bc[0]),
                                     "not finite": int(bc[4])})
            rec["last_rung"][name][f"{RUNGS[t - 1]} cm"] = r_
            show(f"{RUNGS[t - 1]} cm (stops {bc[2]:,} / {bc[3]:,} / {bc[0]:,} / {bc[4]:,})", r_)

    # 4. the surfaces, per path; the floor against the rest, per reference
    rec["surfaces"] = {}
    say("== 4. the surfaces, per path (all tracked; full tracks)")
    for iid, nm in SURFACES.items():
        for name in R1024:
            m = (P["path"] == name) & (P["iid"] == iid)
            rec["surfaces"][f"{nm} {name}"] = {"all": row(m), "full": row(m & (P["rungs"] == 5))}
            show(f"{nm}, {name}", rec["surfaces"][f"{nm} {name}"]["all"])
            show(f"{nm}, {name}, full tracks", rec["surfaces"][f"{nm} {name}"]["full"])
    rec["floor_by_reference"] = {}
    for name in R1024:
        say(f"== 4. {name}: the floor and the rest, per reference")
        for j in np.unique(P["j"][P["path"] == name]):
            m = (P["path"] == name) & (P["j"] == j)
            fl, ot = row(m & (P["iid"] == FLOOR)), row(m & (P["iid"] != FLOOR))
            rec["floor_by_reference"][f"{name} {j}"] = {"floor": fl, "other": ot}
            say(f"  reference {j}: floor {fl['calibrated_2%']:.3f} ({fl['features']:,}; median |z_noise| "
                f"{fl['median_abs_z_noise']:.2f}); the rest {ot['calibrated_2%']:.3f} ({ot['features']:,})")

    # 5. the floor by world azimuth
    rec["floor_by_world_azimuth"] = {}
    for name in R1024:
        say(f"== 5. {name}: the floor by the ray's world azimuth (0 = +X, the window wall; 90 = +Y)")
        for lo in range(-180, 180, 45):
            r_ = row((P["path"] == name) & (P["iid"] == FLOOR) & (waz >= lo) & (waz < lo + 45))
            rec["floor_by_world_azimuth"][f"{name} {lo}-{lo + 45}"] = r_
            show(f"{lo}..{lo + 45}", r_)

    if a.materials:
        rec["materials"] = [json.loads(ln[4:]) for ln in Path(a.materials).read_text().splitlines()
                            if ln.startswith("MAT ")]
        say("== the materials (t0_materials.py, from the scene)")
        for mt in rec["materials"]:
            say(f"  {mt}")
    if a.out:
        Path(a.out).write_text("\n".join(lines) + "\n")
        Path(a.out).with_suffix(".json").write_text(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
