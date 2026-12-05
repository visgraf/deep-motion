"""#41, after T0 on R3 found no model term: does matching the rung's blur to the window's scale fix the tracker's
measurement model? Chat sandbox, synthetic rooms (ray-cast, Lambertian), not gated; reads the truth, judges nothing.

For each room (MF1's band-limited room, f_hi 3 /m; and a detailed one, f_hi 30 /m; both rendered at ss 4), on the
straight path at reference 50, MF1b's seeds are tracked by T0 (the oracle) and T1 (the tracker), with the rung's blur
as declared (1.5 px in the rung's own pixels) and matched to the scale (1.5 px times the window's scale there). It
reports the reach, the error, the calibration at several model terms, and both by the change of scale between the
reference and the last accepted rung, |ln(r_ref / r_rung)| from the truth (as Code's t0_cause_more.py, part 4).
It also checks the noise part alone: on the same seeds tracked on clean and on noisy images, (rho^_noisy -
rho^_clean) / sigma_noise should have an rms near 1 where both accept the same rungs.

Usage: python docs/runs/dm-issue-41/scale_blur_sandbox.py [--rooms 3 30] [--seeds 4000]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from deep import mflow as mf, mtrack as mk, straight as st          # noqa: E402

BINS = [(0, 0.02), (0.02, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 0.4), (0.4, 9)]
TERMS = (0.005, 0.01, 0.015, 0.02)


def run(f_hi, n_seeds, j=50, cache="runs/stage15-dry/room", log=print):
    room = mf.RoomLooks("line", K=130, cache=cache, noise=False, f_hi=f_hi, ss=4)
    sig = st.DRY_NOISE["1024"]
    hi, lo = mk._room_imgs(room, sig, 1), mk._room_imgs(room, sig * np.sqrt(8), 2)
    clean = mk._room_imgs(room, 0.0, 0)
    nz = mf.noise_model(np.asarray(hi[j][3], float), np.asarray(lo[j][3], float), mf.SETTINGS_B)
    o = mf.detect(hi, j, nz, mf.SETTINGS_B)
    c, _ = room.pose(j)
    P, idx = room.truth(j)
    rng = mk._truth_range({j: (P, idx)}, j, c)
    det = o["detected"] & (o["rho"] > 0) & np.isfinite(rng)
    r_, c_ = np.nonzero(det)
    if len(r_) > n_seeds:
        sel = np.sort(np.random.default_rng(0).choice(len(r_), n_seeds, replace=False))
        r_, c_ = r_[sel], c_[sel]
    rt = 1.0 / rng[r_, c_]
    Xt = P[idx[r_, c_]]
    seeds = {"rows": r_, "cols": c_, "rho0": o["rho"][r_, c_], "sig0": o["sigma"][r_, c_],
             "sig0_noise": o["sigma_noise"][r_, c_]}
    log(f"== room f_hi {f_hi:g} /m, ss 4, straight, reference {j}: {len(r_)} seeds (of {int(det.sum())}); "
        f"seeds' median error {np.median(np.abs(seeds['rho0'] / rt - 1)):.4f}")
    rec = {}
    for sb in (False, True):
        s = dict(mk.TRACK, scale_blur=sb)
        res = {}
        for label, L, mode in (("T0 clean", clean, "oracle"), ("T0", hi, "oracle"), ("T1", hi, "real")):
            t0 = time.perf_counter()
            res[label] = mk.track_reference(L, j, nz, seeds, s=s, mode=mode, truth_rho=rt if mode == "oracle" else None)
            res[label]["seconds"] = time.perf_counter() - t0
        name = "scale-matched blur" if sb else "blur as declared"
        rec[name] = {}
        for label, tr in res.items():
            m = (tr["rungs"] >= 1) & np.isfinite(tr["rho"])
            e = np.abs(tr["rho"] / rt - 1)
            sgn = tr["sigma_noise"] / rt
            last = np.array([s["rungs_cm"][k - 1] if k >= 1 else 0 for k in tr["rungs"]]) / 100.0
            ck = np.array([room.pose(j + int(round(x * 100)))[0] if x > 0 else c for x in last])
            lnsc = np.abs(np.log(np.linalg.norm(Xt - c, axis=1) / np.linalg.norm(Xt - ck, axis=1)))
            row = {"tracked": int(m.sum()), "seconds": round(tr["seconds"], 1),
                   "reach": [round(float(np.mean(tr["rungs"] >= k)), 3) for k in range(1, 6)],
                   "median_err": float(np.median(e[m])), "p95_err": float(np.percentile(e[m], 95)),
                   "median_err_over_noise": float(np.median(e[m] / sgn[m])),
                   "calibrated": {f"{t:g}": float(np.mean(e[m] <= 1.96 * np.sqrt(sgn[m] ** 2 + t ** 2))) for t in TERMS},
                   "halved": {f"{t:g}": float(np.mean(e[m] <= 0.98 * np.sqrt(sgn[m] ** 2 + t ** 2))) for t in TERMS},
                   "by_scale": {}}
            for lo_, hi_ in BINS:
                b = m & (lnsc >= lo_) & (lnsc < hi_)
                if b.sum() >= 30:
                    row["by_scale"][f"{lo_}-{hi_}"] = {
                        "n": int(b.sum()), "median_err": float(np.median(e[b])),
                        "median_err_over_noise": float(np.median(e[b] / sgn[b])),
                        "calibrated_1pc": float(np.mean(e[b] <= 1.96 * np.sqrt(sgn[b] ** 2 + 0.01 ** 2)))}
            rec[name][label] = row
            log(f"  {name}, {label}: tracked {row['tracked']}, reach {row['reach']}, median error {row['median_err']:.4f}"
                f" (95th {row['p95_err']:.4f}), over the noise part {row['median_err_over_noise']:.2f}; calibrated "
                + ", ".join(f"{k}: {v:.3f}/{row['halved'][k]:.3f}" for k, v in row["calibrated"].items())
                + f" (halved after the slash); {row['seconds']} s")
            for k, v in row["by_scale"].items():
                log(f"      |ln scale| {k}: {v['n']}, median error {v['median_err']:.4f}, over the noise part "
                    f"{v['median_err_over_noise']:.2f}, calibrated at 1 % {v['calibrated_1pc']:.3f}")
        # the noise part alone: the same seeds on clean and noisy images (T0), where both accepted the same rungs
        a, b = res["T0 clean"], res["T0"]
        same = (a["rungs"] == b["rungs"]) & (a["rungs"] >= 1) & np.isfinite(a["rho"]) & np.isfinite(b["rho"])
        z = (b["rho"][same] - a["rho"][same]) / b["sigma_noise"][same]
        rec[name]["noise part"] = {"n": int(same.sum()), "rms_z": float(np.sqrt(np.mean(z ** 2))),
                                   "rms_z_trimmed_1pc": float(np.sqrt(np.mean(np.sort(z ** 2)[: int(0.99 * len(z))])))}
        log(f"  {name}, the noise part alone (T0 noisy - T0 clean, same rungs): n {same.sum()}, rms z "
            f"{rec[name]['noise part']['rms_z']:.3f} (without the top 1 %: {rec[name]['noise part']['rms_z_trimmed_1pc']:.3f})")
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rooms", nargs="*", type=float, default=[3.0, 30.0])
    ap.add_argument("--seeds", type=int, default=4000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    import json
    import subprocess
    out = {"script": "docs/runs/dm-issue-41/scale_blur_sandbox.py", "machine": "Chat sandbox",
           "commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
           "rooms": {}}
    for f in a.rooms:
        out["rooms"][f"{f:g}"] = run(f, a.seeds)
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1, default=float))
