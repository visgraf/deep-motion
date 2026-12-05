"""#41, the turn's floor: does a brightness model in the match (a gain and an offset per window and rung) remove what a
view-dependent sheen does to the tracker? Chat sandbox, synthetic room, not gated; reads the truth, judges nothing.

The detailed room (f_hi 30 /m, ss 4, as scale_blur_sandbox.py), straight path, reference 50. To each look's clean
image a sheen is added: a glossy lobe, A * max(0, r . l)^p, with r the view ray reflected about the surface's normal
and l the direction from the surface point to a bright point on the +X wall (as the Classroom's windows), p 4 (a
lobe ~32 deg wide at half height, as a rough gloss under a large window). It moves with the viewpoint, not with the texture, as a glossy reflection does.
The sheen is evaluated at the pixel's centre ray (it is smooth at the pixel scale). Noise is added after it.

For sheen amplitudes A (the image: mean ~0.5, std ~0.17) and the brightness models none / offset / gain_offset,
MF1b's seeds on the sheened images are tracked by T0 (the oracle; on noisy and on clean images) and T1. Reported: the
reach, the error (median, 95th percentile, signed median: a sheen can bias), the calibration with the model term at
1 % and 2 %, the noise part alone ((noisy - clean) / sigma_noise, same rungs), and the floor apart from the rest.

Usage: python docs/runs/dm-issue-41/photometric_sandbox.py [--amps 0 0.15 0.5] [--seeds 4000] [--out FILE]
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from deep import mflow as mf, mtrack as mk, straight as st          # noqa: E402
from motion import flow_fixtures as fx                              # noqa: E402

LIGHT = np.array([2.45, 0.6, 0.6])            # a bright point just off the +X wall, above eye level
LOBE_P = 4.0
MODELS = ("none", "offset", "gain_offset")


def sheen(room, k, amp):
    c, R = room.pose(k)
    vloc, _ = mf.local_dirs(room.W)
    d = (vloc @ R.T).reshape(-1, 3)
    rng, pid, _ = fx._hit(room.planes, c, d)
    ok = np.isfinite(rng) & (pid >= 0)
    nrm = np.array([p["n"] for p in room.planes])[np.maximum(pid, 0)]
    nrm = np.where((np.sum(nrm * d, 1) > 0)[:, None], -nrm, nrm)              # facing the look
    X = c + d * np.where(ok, rng, 0.0)[:, None]
    r = d - 2 * np.sum(d * nrm, 1)[:, None] * nrm
    l = LIGHT - X
    l /= np.linalg.norm(l, axis=1, keepdims=True)
    val = amp * np.clip(np.sum(r * l, 1), 0, None) ** LOBE_P
    return np.where(ok, val, 0.0).reshape(room.W // 2, room.W), pid.reshape(room.W // 2, room.W)


class Looks:
    """The room's clean looks plus the sheen, plus noise of std sig drawn once per look (seed)."""

    def __init__(self, room, amp, sig, seed):
        self.room, self.amp, self.sig, self.seed, self.c = room, amp, sig, seed, {}

    def __len__(self):
        return len(self.room)

    def __getitem__(self, k):
        if k not in self.c:
            img = self.room.clean(k) + (sheen(self.room, k, self.amp)[0] if self.amp else 0.0)
            if self.sig:
                img = img + np.random.default_rng(self.seed * 100003 + k).normal(scale=self.sig, size=img.shape)
            self.c[k] = img
        c, R = self.room.pose(k)
        return (self.room.step * k, c, R, self.c[k], None)


def summary(tr, rt, floor, clean_tr=None):
    m = (tr["rungs"] >= 1) & np.isfinite(tr["rho"])
    e = tr["rho"] / rt - 1
    sgn = tr["sigma_noise"] / rt
    out = {"tracked": int(m.sum()), "reach": [round(float(np.mean(tr["rungs"] >= k)), 3) for k in range(1, 6)]}
    for part, mm in (("all", m), ("floor", m & floor), ("other", m & ~floor)):
        if mm.sum() < 30:
            continue
        a = np.abs(e[mm])
        out[part] = {"n": int(mm.sum()), "median_err": float(np.median(a)), "p95_err": float(np.percentile(a, 95)),
                     "signed_median": float(np.median(e[mm])),
                     "calibrated_1pc": float(np.mean(a <= 1.96 * np.sqrt(sgn[mm] ** 2 + 0.01 ** 2))),
                     "calibrated_2pc": float(np.mean(a <= 1.96 * np.sqrt(sgn[mm] ** 2 + 0.02 ** 2))),
                     "median_sigma_noise": float(np.median(sgn[mm]))}
    if clean_tr is not None:
        same = (clean_tr["rungs"] == tr["rungs"]) & m & np.isfinite(clean_tr["rho"])
        z = (tr["rho"][same] - clean_tr["rho"][same]) / tr["sigma_noise"][same]
        out["noise_part_rms_z"] = float(np.sqrt(np.mean(z ** 2))) if same.any() else None
    if np.isfinite(tr["gain"]).any():
        out["median_abs_gain"] = float(np.nanmedian(np.abs(tr["gain"])))
        out["median_abs_offset_in_sdT"] = float(np.nanmedian(np.abs(tr["offset"])))
    return out


def run(amps, n_seeds, j=50, cache="runs/stage15-dry/room", log=print):
    room = mf.RoomLooks("line", K=130, cache=cache, noise=False, f_hi=30.0, ss=4)
    sig = st.DRY_NOISE["1024"]
    c, _ = room.pose(j)
    P, idx = room.truth(j)
    rng = mk._truth_range({j: (P, idx)}, j, c)
    _, pid = sheen(room, j, 1.0)
    rec = {}
    for amp in amps:
        hi, lo, clean = Looks(room, amp, sig, 1), Looks(room, amp, sig * np.sqrt(8), 2), Looks(room, amp, 0.0, 0)
        nz = mf.noise_model(np.asarray(hi[j][3], float), np.asarray(lo[j][3], float), mf.SETTINGS_B)
        o = mf.detect(hi, j, nz, mf.SETTINGS_B)
        det = o["detected"] & (o["rho"] > 0) & np.isfinite(rng)
        r_, c_ = np.nonzero(det)
        if len(r_) > n_seeds:
            sel = np.sort(np.random.default_rng(0).choice(len(r_), n_seeds, replace=False))
            r_, c_ = r_[sel], c_[sel]
        rt = 1.0 / rng[r_, c_]
        floor = pid[r_, c_] == 0
        sh, _ = sheen(room, j, amp) if amp else (np.zeros_like(rng), None)
        seeds = {"rows": r_, "cols": c_, "rho0": o["rho"][r_, c_], "sig0": o["sigma"][r_, c_],
                 "sig0_noise": o["sigma_noise"][r_, c_]}
        e0 = np.abs(seeds["rho0"] / rt - 1)
        key = f"{amp:g}"
        rec[key] = {"seeds": len(r_), "floor_share": float(floor.mean()),
                    "sheen_at_seeds": {"median": float(np.median(sh[r_, c_])), "p95": float(np.percentile(sh[r_, c_], 95))},
                    "seed_median_err": {"all": float(np.median(e0)), "floor": float(np.median(e0[floor]))}, "models": {}}
        log(f"== sheen A {amp:g}: {len(r_)} seeds ({floor.mean():.0%} on the floor); sheen at the seeds median "
            f"{rec[key]['sheen_at_seeds']['median']:.3f}, 95th {rec[key]['sheen_at_seeds']['p95']:.3f}; seeds' median "
            f"error {np.median(e0):.4f} (floor {np.median(e0[floor]):.4f})")
        for model in MODELS:
            s = dict(mk.TRACK, photometric=model)
            t0c = mk.track_reference(clean, j, nz, seeds, s=s, mode="oracle", truth_rho=rt)
            t0 = mk.track_reference(hi, j, nz, seeds, s=s, mode="oracle", truth_rho=rt)
            t1 = mk.track_reference(hi, j, nz, seeds, s=s, mode="real")
            rr = {"T0 clean": summary(t0c, rt, floor), "T0": summary(t0, rt, floor, t0c), "T1": summary(t1, rt, floor)}
            rec[key]["models"][model] = rr
            for lab, x in rr.items():
                parts = "; ".join(f"{p}: med {x[p]['median_err']:.4f} 95th {x[p]['p95_err']:.4f} signed "
                                  f"{x[p]['signed_median']:+.4f} cal 1%/2% {x[p]['calibrated_1pc']:.3f}/{x[p]['calibrated_2pc']:.3f}"
                                  for p in ("all", "floor") if p in x)
                extra = (f"; noise part rms z {x['noise_part_rms_z']:.3f}" if x.get("noise_part_rms_z") else "") + \
                        (f"; |gain| {x['median_abs_gain']:.3f}, |offset| {x['median_abs_offset_in_sdT']:.3f} sdT"
                         if "median_abs_gain" in x else "")
                log(f"  {model:>11} {lab:>8}: reach {x['reach']}; {parts}{extra}")
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--amps", nargs="*", type=float, default=[0.0, 0.15, 0.5])
    ap.add_argument("--seeds", type=int, default=4000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = {"script": "docs/runs/dm-issue-41/photometric_sandbox.py", "machine": "Chat sandbox",
           "commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
           "light": LIGHT.tolist(), "lobe_p": LOBE_P, "amps": {}}
    out["amps"] = run(a.amps, a.seeds)
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1, default=float))
