"""#43, MF3b's sandbox (P-D22): the error profile at depth edges in the step-edge room, and shifted windows tested
post hoc. Chat sandbox, not gated: it reads the truth to measure and judges nothing.

The room: deep/medges.py EdgeRoom (the fixture room plus four textured panels, f_hi 30 /m, ss 4), the line, references
50 and 100, the same noise as the dry runs (st.DRY_NOISE). The true depth edge: an adjacent-pixel range jump > 1.10
(medges.jump_pixels); each feature's distance class to it (Chebyshev px): 0-1, 2, 3-4, 5-12, > 12.

1. The profile. MF1 (SETTINGS_B, before its zone) at every pixel; MF1's seeds, T0 (the oracle start) and T1 (the
   tracker), MF2 as merged (TRACK and P-D19's sigma^ model), on every detected feature within 14 px of a true edge and
   a sample of 3,000 elsewhere. By distance class: the share within 10 %, the median |error|, the median signed error
   (> 0: too near), and T0's and T1's calibration at 1.96 sigma^.
2. Shifted windows, post hoc. A feature at p is covered by the windows centred at p + s, |s| <= 2 px (25 of them,
   its own included). Each candidate is read at p through its own plane (MF1: its rho at the centre; the tracker:
   rho_n (1 + g_c dc + g_r dr), its recorded gradient). Which one:
     q       the best fit: MF1, the lowest q among the captured candidates; the tracker, the lowest mean q over the
             accepted rungs among the candidates tracked at least as far as the feature itself
     random  a random candidate among the same (the control: it must not do what q does)
     oracle  the candidate nearest the truth (an upper bound: what shifted windows could give at best; not a method)
   Reported beside the centred window, by distance class, on the same features (MF1: every detected feature; the
   tracker: those the centred window tracked).

    .venv/bin/python docs/runs/dm-issue-43/edge_sandbox.py --out docs/runs/dm-issue-43/edge_sandbox.txt
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from deep import medges as me, mflow as mf, mtrack as mk, straight as st  # noqa: E402

SIGMA = "docs/runs/dm-issue-41/sigma-model/sigma_model_r3.json"
CLASSES = (("0-1 px", 0, 1), ("2 px", 2, 2), ("3-4 px", 3, 4), ("5-12 px", 5, 12), ("> 12 px", 13, 99))
NEAR, FAR_SAMPLE = 14, 3000
SHIFTS = [(dr, dc) for dr in range(-2, 3) for dc in range(-2, 3)]
lines = []


def say(m=""):
    print(m, flush=True)
    lines.append(m)


def tracker_settings():
    rec = json.loads((ROOT / SIGMA).read_text())
    return dict(mk.TRACK, sigma_model=("M2+Q", rec["fitted"]["M2+Q"]))


def neighbours(idx_map, rows, cols):
    """For each feature, the indices of the features centred at p + s for every s in SHIFTS (-1 where none): (n, 25)."""
    H, W = idx_map.shape
    out = np.full((len(rows), len(SHIFTS)), -1)
    for k, (dr, dc) in enumerate(SHIFTS):
        rr, cc = rows + dr, (cols + dc) % W
        ok = (rr >= 0) & (rr < H)
        out[ok, k] = idx_map[rr[ok], cc[ok]]
    return out


def choose(cands, score, rng_seed, truth_val=None, value=None):
    """Per feature, one candidate column: the lowest score (q), a random valid one, or the nearest the truth (oracle).
    cands: (n, 25) valid mask; score, value: (n, 25)."""
    n = cands.shape[0]
    sc = np.where(cands, score, np.inf)
    q_pick = np.argmin(sc, 1)
    r = np.random.default_rng(rng_seed).random(cands.shape)
    rnd_pick = np.argmax(np.where(cands, r, -1.0), 1)
    picks = {"q": q_pick, "random": rnd_pick}
    if truth_val is not None:
        err = np.where(cands, np.abs(value / truth_val[:, None] - 1), np.inf)
        picks["oracle"] = np.argmin(err, 1)
    has = cands.any(1)
    return picks, has


def profile(est, rt, cls, keep, sig=None):
    out = {}
    rel = est / rt - 1
    for nm, lo, hi in CLASSES:
        m = keep & (cls >= lo) & (cls <= hi) & np.isfinite(rel)
        if m.sum() < 20:
            out[nm] = {"n": int(m.sum())}
            continue
        r = {"n": int(m.sum()), "within_10pc": float(np.mean(np.abs(rel[m]) <= 0.10)),
             "median_abs": float(np.median(np.abs(rel[m]))), "median_signed": float(np.median(rel[m]))}
        if sig is not None:
            r["calibrated"] = float(np.mean(np.abs(est[m] - rt[m]) <= 1.96 * sig[m]))
        out[nm] = r
    return out


def run_reference(room, lo_room, j, s):
    t0 = time.perf_counter()
    sig = st.DRY_NOISE["1024"]
    hi = mk._room_imgs(room, sig, 1)
    lo = mk._room_imgs(room, sig * np.sqrt(8), 2)
    _, c, R, I, _ = hi[j]
    c, R = np.asarray(c, float), np.asarray(R, float)
    nz = mf.noise_model(np.asarray(I, float), np.asarray(lo[j][3], float), mf.SETTINGS_B)
    o = mf.detect(hi, j, nz, mf.SETTINGS_B)
    rng = mk._truth_range({j: room.truth(j)}, j, c)
    ed = me.edge_distance(rng, rmax=NEAR)
    det0 = o["detected_before_zone"] & (o["rho"] > 0) & np.isfinite(rng)
    H, W = rng.shape
    # MF1's seeds, centred and shifted (every detected pixel is a candidate; MF1's maps hold every window)
    r_all, c_all = np.nonzero(det0)
    rt_all = 1.0 / rng[r_all, c_all]
    cls_all = np.minimum(ed[r_all, c_all], 13)
    idx_mf1 = np.full((H, W), -1)
    idx_mf1[r_all, c_all] = np.arange(len(r_all))
    nb = neighbours(idx_mf1, r_all, c_all)
    rho_map = o["rho"][r_all, c_all]
    val = np.where(nb >= 0, rho_map[np.maximum(nb, 0)], np.nan)
    qv = np.where(nb >= 0, o["q"][r_all, c_all][np.maximum(nb, 0)], np.inf)
    cands = (nb >= 0) & np.isfinite(val)
    picks, has = choose(cands, qv, 41 + j, rt_all, val)
    seeds = {"centred": rho_map}
    for k, p in picks.items():
        seeds[k] = np.where(has, val[np.arange(len(r_all)), p], np.nan)
    mf1 = {k: profile(v, rt_all, cls_all, np.ones(len(r_all), bool)) for k, v in seeds.items()}
    # the tracker: every detected feature within NEAR px of a true edge, and a sample elsewhere
    near = cls_all <= NEAR
    far = np.flatnonzero(~near)
    far = np.sort(np.random.default_rng(j).choice(far, min(FAR_SAMPLE, len(far)), replace=False))
    sel = np.sort(np.concatenate([np.flatnonzero(near), far]))
    rr, cc, rt, cls = r_all[sel], c_all[sel], rt_all[sel], cls_all[sel]
    sd_ = {"rows": rr, "cols": cc, "rho0": o["rho"][rr, cc], "sig0": o["sigma"][rr, cc],
           "sig0_noise": o["sigma_noise"][rr, cc]}
    trk = {}
    for tier, mode in (("T0", "oracle"), ("T1", "real")):
        tr = mk.track_reference(hi, j, nz, sd_, s=s, mode=mode, truth_rho=rt if mode == "oracle" else None, imgs={})
        tracked = (tr["rungs"] >= 1) & np.isfinite(tr["rho"])
        idx_t = np.full((H, W), -1)
        idx_t[rr[tracked], cc[tracked]] = np.flatnonzero(tracked)
        nbt = neighbours(idx_t, rr, cc)
        okn = nbt >= 0
        n_ = np.maximum(nbt, 0)
        dr = np.array([d[0] for d in SHIFTS])[None, :]
        dc = np.array([d[1] for d in SHIFTS])[None, :]
        # read at p through the neighbour's plane: p = n - s, so the offset from n's centre is (-dr, -dc)
        g = tr["grad"]
        valt = tr["rho"][n_] * (1 - g[n_, 0] * dc - g[n_, 1] * dr)
        sigt = tr["sigma"][n_]
        qmean = np.array([np.nanmean(x) if np.isfinite(x).any() else np.inf for x in tr["q"]])
        reach = tr["rungs"]
        cand = okn & np.isfinite(valt) & (reach[n_] >= np.where(tracked, reach, 1)[:, None])
        pk, hs = choose(cand, qmean[n_], 7 + j, rt, valt)
        est = {"centred": np.where(tracked, tr["rho"], np.nan)}
        sg = {"centred": tr["sigma"]}
        for k, p in pk.items():
            est[k] = np.where(hs, valt[np.arange(len(rr)), p], np.nan)
            sg[k] = np.where(hs, sigt[np.arange(len(rr)), p], np.nan)
        # every variant on the same features: those the centred window tracked
        trk[tier] = {k: profile(est[k], rt, cls, tracked, sig=sg[k]) for k in est}
        trk[tier]["tracked_share_by_class"] = {nm: float(np.mean(tracked[(cls >= lo_) & (cls <= hi_)]))
                                               for nm, lo_, hi_ in CLASSES if ((cls >= lo_) & (cls <= hi_)).any()}
    return {"reference": j, "detected": int(len(r_all)), "tracked_features": int(len(rr)),
            "by_class_counts": {nm: int(((cls_all >= lo_) & (cls_all <= hi_)).sum()) for nm, lo_, hi_ in CLASSES},
            "mf1": mf1, "T0": trk["T0"], "T1": trk["T1"], "seconds": round(time.perf_counter() - t0, 1)}


def show(r):
    f = lambda x, d=3: "-" if x is None else f"{x:.{d}f}"
    say(f"== reference {r['reference']}: {r['detected']:,} detected by MF1 (before the zone), {r['tracked_features']:,} "
        f"tracked ({r['seconds']:.0f} s); by distance to the true edge: {r['by_class_counts']}")
    for name in ("mf1", "T0", "T1"):
        say(f"   {name}: within 10 % / median |e| / median signed" + (" / calibrated" if name != "mf1" else "")
            + " by class " + ", ".join(nm for nm, _, _ in CLASSES))
        for variant in ("centred", "q", "random", "oracle"):
            row = r[name][variant]
            cells = []
            for nm, _, _ in CLASSES:
                x = row.get(nm, {})
                if "within_10pc" not in x:
                    cells.append("-")
                    continue
                cells.append(f"{f(x['within_10pc'], 2)}/{f(x['median_abs'], 4)}/{x['median_signed']:+.4f}"
                             + (f"/{f(x['calibrated'], 2)}" if "calibrated" in x else ""))
            say(f"   {variant:>9}: " + " | ".join(cells))
        if name != "mf1":
            say(f"   tracked share by class: {r[name]['tracked_share_by_class']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", nargs="*", type=int, default=[50, 100])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t0 = time.perf_counter()
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "deep", "motion"], capture_output=True, text=True,
                                cwd=ROOT).stdout.strip())
    s = tracker_settings()
    room = me.EdgeRoom("line", cache="runs/stage15-dry/room", noise=False)
    rec = {"script": "docs/runs/dm-issue-43/edge_sandbox.py", "machine": "Chat sandbox", "settings": s,
           "detector": mf.SETTINGS_B, "classes": CLASSES, "references": {}}
    for j in a.refs:
        r = run_reference(room, None, j, s)
        rec["references"][j] = r
        show(r)
    rec.update({"computed_by": {"deep-motion": {"commit": git, "deep_motion_clean": not dirty}},
                "seconds": round(time.perf_counter() - t0, 1)})
    say(f"== {rec['seconds']} s; deep-motion {git[:7]} (deep/, motion/ clean: {not dirty})")
    if a.out:
        p = Path(a.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(lines) + "\n")
        p.with_suffix(".json").write_text(json.dumps(rec, indent=1, default=float))


if __name__ == "__main__":
    main()
