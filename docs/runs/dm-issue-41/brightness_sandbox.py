"""#41, P-D18 item 1: three ways to deal with view-dependent shading, compared. Chat sandbox, synthetic rooms, not gated;
reads the truth, judges nothing.

The sheen of photometric_sandbox.py (amplitudes 0, 0.15, 0.5) on the band-limited room (f_hi 3 /m) and the detailed
room (f_hi 30 /m), straight path, reference 50, 2,500 of MF1b's seeds. T0 (the oracle) with:
  - none: no brightness model (the tracker as at 82ef388);
  - offset, gain_offset: a brightness model fitted per window and rung beside rho;
  - band-pass 8: matching images each minus its own low part (a Gaussian of 8 px, matched to the window's scale);
  - test 3, test 2.5: rho without a brightness model, a rung refused where an offset fitted beside it as a test only
    exceeds 3 (2.5) times its sigma.
Reported: calibration with the model term at 1 % (all, the floor), the median and 95th-percentile error, sigma's noise
part, the reach, the noise part alone ((noisy - clean) / sigma_noise, same rungs).
Then V1's Monte Carlo (rungs 4-8 cm, 20 draws) for none and offset, split into the features both keep and the ones only
the offset keeps, with their q.

Usage: python docs/runs/dm-issue-41/brightness_sandbox.py [--out FILE]
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from deep import mflow as mf, mtrack as mk, straight as st          # noqa: E402
import photometric_sandbox as ps                                    # noqa: E402

METHODS = {"none": {}, "offset": {"photometric": "offset"}, "gain_offset": {"photometric": "gain_offset"},
           "band-pass 8": {"highpass_px": 8.0}, "test 3": {"offset_test_k": 3.0}, "test 2.5": {"offset_test_k": 2.5}}


def compare(log=print, cache="runs/stage15-dry/room"):
    out = {}
    for f_hi in (3.0, 30.0):
        room = mf.RoomLooks("line", K=130, cache=cache, noise=False, f_hi=f_hi, ss=4)
        j, sig = 50, st.DRY_NOISE["1024"]
        c, _ = room.pose(j)
        P, idx = room.truth(j)
        rng = mk._truth_range({j: (P, idx)}, j, c)
        _, pid = ps.sheen(room, j, 1.0)
        for amp in (0.0, 0.15, 0.5):
            hi, lo, cl = ps.Looks(room, amp, sig, 1), ps.Looks(room, amp, sig * np.sqrt(8), 2), ps.Looks(room, amp, 0.0, 0)
            nz = mf.noise_model(np.asarray(hi[j][3], float), np.asarray(lo[j][3], float), mf.SETTINGS_B)
            o = mf.detect(hi, j, nz, mf.SETTINGS_B)
            det = o["detected"] & (o["rho"] > 0) & np.isfinite(rng)
            r_, c_ = np.nonzero(det)
            sel = np.sort(np.random.default_rng(0).choice(len(r_), 2500, replace=False))
            r_, c_ = r_[sel], c_[sel]
            rt = 1 / rng[r_, c_]
            floor = pid[r_, c_] == 0
            seeds = {"rows": r_, "cols": c_, "rho0": o["rho"][r_, c_], "sig0": o["sigma"][r_, c_],
                     "sig0_noise": o["sigma_noise"][r_, c_]}
            for name, kw in METHODS.items():
                s = dict(mk.TRACK, **kw)
                tr = mk.track_reference(hi, j, nz, seeds, s=s, mode="oracle", truth_rho=rt)
                tc = mk.track_reference(cl, j, nz, seeds, s=s, mode="oracle", truth_rho=rt)
                m = (tr["rungs"] >= 1) & np.isfinite(tr["rho"])
                e = np.abs(tr["rho"] - rt)
                cal = e <= 1.96 * np.sqrt(tr["sigma_noise"] ** 2 + (0.01 * tr["rho"]) ** 2)
                same = (tc["rungs"] == tr["rungs"]) & m & np.isfinite(tc["rho"])
                z = (tr["rho"][same] - tc["rho"][same]) / tr["sigma_noise"][same]
                row = {"calibrated_1pc": float(cal[m].mean()), "calibrated_1pc_floor": float(cal[m & floor].mean()),
                       "median_err": float(np.median((e / rt)[m])), "p95_err": float(np.percentile((e / rt)[m], 95)),
                       "median_sigma_noise": float(np.median((tr["sigma_noise"] / rt)[m])),
                       "reach_16_32_64": [round(float(np.mean(tr["rungs"] >= k)), 3) for k in (3, 4, 5)],
                       "noise_part_rms_z": float(np.sqrt(np.mean(z ** 2))), "stopped_brightness": int(np.sum(tr["stop"] == 7))}
                out[f"f_hi {f_hi:g}, sheen {amp:g}, {name}"] = row
                log(f"f_hi {f_hi:g}, sheen {amp:g}, {name:>12}: calibrated at 1 % {row['calibrated_1pc']:.3f} (floor "
                    f"{row['calibrated_1pc_floor']:.3f}); median error {row['median_err']:.4f}, 95th {row['p95_err']:.4f}; "
                    f"sigma_noise {row['median_sigma_noise']:.4f}; reach 16/32/64 {row['reach_16_32_64']}; noise part rms z "
                    f"{row['noise_part_rms_z']:.3f}; stopped by the brightness test {row['stopped_brightness']}")
    return out


def selection(log=print, cache="runs/stage15-dry/room"):
    room = mf.RoomLooks("line", K=130, cache=cache, noise=False, f_hi=3.0, ss=4)
    j, sig = 50, st.DRY_NOISE["1024"]
    hi0, lo0 = mk._room_imgs(room, sig, 1), mk._room_imgs(room, sig * np.sqrt(8), 2)
    nz = mf.noise_model(np.asarray(hi0[j][3], float), np.asarray(lo0[j][3], float), mf.SETTINGS_B)
    o = mf.detect(hi0, j, nz, mf.SETTINGS_B)
    c, _ = room.pose(j)
    rng = mk._truth_range({j: room.truth(j)}, j, c)
    det = o["detected"] & (o["rho"] > 0) & np.isfinite(rng)
    r_, c_ = np.nonzero(det)
    sel = np.sort(np.random.default_rng(0).choice(len(r_), 600, replace=False))
    r_, c_ = r_[sel], c_[sel]
    rt = 1 / rng[r_, c_]
    seeds = {"rows": r_, "cols": c_, "rho0": rt, "sig0": 0.02 * rt, "sig0_noise": 0.02 * rt}
    res = {}
    for ph in ("none", "offset"):
        s = dict(mk.TRACK, rungs_cm=[4, 5, 6, 7, 8], photometric=ph)
        E, S, Q, full = [], [], [], np.ones(len(r_), bool)
        for d in range(20):
            L = mk._room_imgs(room, sig, 10 + d)
            tr = mk.track_reference(L, j, nz, seeds, s=s, mode="oracle", truth_rho=rt, fuse_seed=False)
            E.append(tr["rho"]); S.append(tr["sigma_noise"])
            Q.append(np.where(tr["rungs"] < 5, tr["q_stop"], np.nanmax(np.where(np.isfinite(tr["q"]), tr["q"], -1), 1)))
            full &= tr["rungs"] == 5
        res[ph] = (np.array(E), np.array(S), np.array(Q), full)
    both, only = res["none"][3] & res["offset"][3], res["offset"][3] & ~res["none"][3]
    out = {}
    for ph, lab, m in (("none", "both keep", both), ("offset", "both keep", both), ("offset", "only the offset keeps", only)):
        E, S, Q, _ = res[ph]
        z = (E[:, m] - E[:, m].mean(0)) * np.sqrt(20 / 19) / S[:, m]
        out[f"{ph}, {lab}"] = {"n": int(m.sum()), "rms_z": float(np.sqrt(np.mean(z ** 2))),
                               "median_sigma_noise": float(np.median(S[:, m] / rt[m])),
                               "median_qmax_none": float(np.median(np.max(res["none"][2][:, m], 0))),
                               "median_qmax_offset": float(np.median(np.max(res["offset"][2][:, m], 0)))}
        log(f"V1's Monte Carlo, {ph}, {lab}: {out[f'{ph}, {lab}']}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rec = {"script": "docs/runs/dm-issue-41/brightness_sandbox.py", "machine": "Chat sandbox",
           "commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()}
    rec["compare"] = compare()
    rec["selection"] = selection()
    if a.out:
        Path(a.out).write_text(json.dumps(rec, indent=1, default=float))
