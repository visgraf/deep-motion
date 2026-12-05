"""#43, P-D24: a post-hoc screen of edge-aware window candidates on MF1's linear step, in a sandbox room that reproduces
R3's edge errors (flat_sandbox.py). Chat sandbox, not gated: it reads the truth to measure and decides nothing; a
candidate that looks good here is then declared, built into MF1 and MF2, and tested in a run of its own.

What the flat-panel room showed (flat_sandbox.txt): the 5 x 5 window does not spread the nearer surface as such; it
follows the surface that carries more of the window's gradient energy, which can be either side of an edge. So the
candidates look at where the window's signal lies, not at which side is nearer.

At every feature MF1 detects (SETTINGS_B, before its zone), from MF1's own maps re-derived here (the rungs at +/-1 and
+/-2 cm, derotated, the 5-point gradient along each rung's flow, rung 2 where MF1 uses it):
    linear       the unweighted linear estimate rho = -sum g D / sum g^2 (MF1's first step, without its EIV term and
                 Gauss-Newton steps): the baseline the weighted variant is compared with
    MF1          MF1's own rho (its Gauss-Newton steps), as detected
    zone 12 px   MF1b (the features MF1b keeps)
    zone 6 px    the same jumps, grown 6 px
    oracle > 4   the features more than 4 px from a sharp true edge (a bound: a perfect per-feature edge test)
    centroid <= d  keep a feature if its window's gradient-energy centroid (sum g^2 a / sum g^2, a the offset) lies
                 within d px of its centre: the estimate describes where the signal is
    attribute    every feature, its estimate given to the pixel nearest its centroid (judged against that pixel's
                 truth)
    split <= t   keep a feature if no split of its window (4 vertical, 4 horizontal and 2 diagonal lines) explains
                 what MF1's rho leaves (each offset's change resampled at the exact projection for that rho, as MF1's
                 Gauss-Newton does) better than one depth by more than t: max over splits of the drop in the
                 residual, S_A^2/G_A + S_B^2/G_B - S^2/G, over the changes' noise (2 var, var the blurred noise's)
    bilateral tau  the linear estimate with each window pixel weighted by exp(-(B(x+a) - B(x))^2 / (2 tau^2)), B the
                 blurred reference
    own support >= r  keep a feature if its own 3 x 3 holds at least r of the gradient energy in its 9 x 9 (the
                 reference blurred at 0.7 px): a window whose texture comes from beyond an edge has little of its own
    MF1 at blur b, w x w  MF1 rerun with a narrower footprint (its noise model recomputed), its own detections
Judged (--metric) with S2's surface metric (default: within 10 % of the true range at any pixel of the 3 x 3,
mt.surface_right) or at the feature's own pixel. Reported per candidate and reference, by the distance to the sharp edge (0-1, 2, 3-4, 5-12, > 12 px): the features
kept and the share within 10 %; and overall: kept, right (within 10 %), share right. And, by class and side ("far": a
surface 5 % nearer lies within 6 px, so the feature is behind an edge; "near": none does), where the window's signal
lies (the centroid's offset) and how much the split explains.

    .venv/bin/python docs/runs/dm-issue-43/window_screen.py --room walls --out docs/runs/dm-issue-43/window_screen_walls.txt
    .venv/bin/python docs/runs/dm-issue-43/window_screen.py --room walls --metric pixel \
        --out docs/runs/dm-issue-43/window_screen_walls_pixel.txt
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
from deep import match as mt, medges as me, mflow as mf, mtrack as mk, straight as st  # noqa: E402

CLASSES = (("0-1 px", 0, 1), ("2 px", 2, 2), ("3-4 px", 3, 4), ("5-12 px", 5, 12), ("> 12 px", 13, 99))
CENTROID_D = (0.5, 0.75, 1.0, 1.5)
SPLIT_T = (4.0, 9.0, 16.0, 25.0, 50.0)
TAUS = (0.02, 0.05, 0.1)
SUPPORT_R = (0.02, 0.04, 0.06, 0.08)
SHARP_PX, OWN_HALF, AROUND_HALF = 0.7, 1, 4
METRIC = ["s2"]     # "s2": S2's surface metric (3 x 3, mt.surface_right); "pixel": the feature's own pixel (--metric)
SIDE_HALF = 6        # the side's window (13 x 13): wide enough to hold the edge for every class up to 5-12 px's start
lines = []


def say(m=""):
    print(m, flush=True)
    lines.append(m)


def offsets(h=2):
    return [(dr, dc) for dr in range(-h, h + 1) for dc in range(-h, h + 1)]


def splits(h=2):
    """Each split as a boolean over offsets(): side A."""
    offs = offsets(h)
    out = {}
    for k in (-1.5, -0.5, 0.5, 1.5):
        out[f"col<{k:+.1f}"] = np.array([dc < k for dr, dc in offs])
        out[f"row<{k:+.1f}"] = np.array([dr < k for dr, dc in offs])
    out["diag"] = np.array([dr + dc < 0 or (dr + dc == 0 and dr < 0) for dr, dc in offs])
    out["anti"] = np.array([dr - dc < 0 or (dr - dc == 0 and dr < 0) for dr, dc in offs])
    return out


def rungs(looks, j, s):
    """MF1's rung maps at reference j: per rung p, (D, g, mask), and the blurred reference B."""
    _, c_r, R_r, I_r, _ = looks[j]
    c_r, R_r = np.asarray(c_r, float), np.asarray(R_r, float)
    W = np.asarray(I_r).shape[1]
    vloc, _ = mf.local_dirs(W)
    blur = lambda im: mt._gauss(np.asarray(im, np.float64), s["blur_px"]).astype(np.float64)
    imgs, J = {}, {}
    for p in s["pairs_cm"]:
        for sg in (1, -1):
            _, c_k, R_k, I_k, _ = looks[j + sg * p]
            imgs[sg * p] = mf.derotate(blur(I_k), np.asarray(R_k, float), R_r, vloc)
            J[sg * p] = mf.jacobian(R_r, vloc, np.asarray(c_k, float) - c_r)
    B = blur(I_r)
    gr, gc = mf._grad5(B)
    out = {}
    rho1 = None
    for p in s["pairs_cm"]:
        u = (J[p][0] - J[-p][0], J[p][1] - J[-p][1])
        D = imgs[p] - imgs[-p]
        g = gr * u[0] + gc * u[1]
        if rho1 is None:
            m = np.ones(D.shape, bool)
        else:
            disp = np.abs(rho1) * np.hypot(*J[p])
            m = np.isfinite(disp) & (disp <= s["lin_px"])
        out[p] = (np.where(m, D, 0.0), np.where(m, g, 0.0))
        if rho1 is None:
            with np.errstate(invalid="ignore", divide="ignore"):
                rho1 = -mf._box(g * D, 2) / mf._box(g * g, 2)
    return out, B


def gn_residuals(looks, j, s, rho, R_):
    """The changes left at MF1's rho: each window offset's pair difference with both looks sampled at the exact
    projection of the point at the centre's rho along that offset's ray (MF1's Gauss-Newton resampling), and the
    reference's gradient there; summed over the rungs as g * r and g * g stacks (25, H, W)."""
    _, c_r, R_r, I_r, _ = looks[j]
    c_r, R_r = np.asarray(c_r, float), np.asarray(R_r, float)
    W = np.asarray(I_r).shape[1]
    vloc, _ = mf.local_dirs(W)
    dirs = vloc @ R_r.T
    blur = lambda im: mt._gauss(np.asarray(im, np.float64), s["blur_px"]).astype(np.float64)
    raw = {}
    for p in s["pairs_cm"]:
        for sg in (1, -1):
            _, c_k, R_k, I_k, _ = looks[j + sg * p]
            raw[sg * p] = (blur(I_k), np.asarray(c_k, float) - c_r, np.asarray(R_k, float))
    rho_c = np.nan_to_num(rho)
    offs = offsets()
    GR = np.zeros((len(offs),) + rho.shape)
    GG = np.zeros((len(offs),) + rho.shape)
    for p in s["pairs_cm"]:
        g = R_[p][1]
        m = R_[p][1] != 0
        for i, a in enumerate(offs):
            da = mf._shift(dirs, *a)
            smp = []
            for sg in (1, -1):
                img, b, Rk = raw[sg * p]
                row, col = mf.pixel_of((da - rho_c[..., None] * b) @ Rk, W)
                smp.append(mf.bicubic(img, row, col))
            ga = mf._shift(g, *a)
            GR[i] += np.where(mf._shift(m, *a), ga * (smp[0] - smp[1]), 0.0)
            GG[i] += ga * ga
    return GR, GG


def screen_reference(room, j, s):
    t0 = time.perf_counter()
    sig = st.DRY_NOISE["1024"]
    hi = mk._room_imgs(room, sig, 1)
    lo = mk._room_imgs(room, sig * np.sqrt(8), 2)
    _, c, R, I, _ = hi[j]
    c = np.asarray(c, float)
    nz = mf.noise_model(np.asarray(I, float), np.asarray(lo[j][3], float), s)
    o = mf.detect(hi, j, nz, s)
    rng = mk._truth_range({j: room.truth(j)}, j, c)
    ed = np.minimum(me.edge_distance(rng, rmax=12), 13)
    det0 = o["detected_before_zone"] & (o["rho"] > 0) & np.isfinite(rng)
    rt_map = 1.0 / rng
    R_, B = rungs(hi, j, s)
    var = nz["var"]
    offs = offsets()
    # per-offset stacks of g*D and g*g summed over the rungs, at each pixel x: values at x + a
    gD = sum(R_[p][1] * R_[p][0] for p in R_)
    gg = sum(R_[p][1] * R_[p][1] for p in R_)
    GD = np.stack([mf._shift(gD, *a) for a in offs])          # (25, H, W)
    GG = np.stack([mf._shift(gg, *a) for a in offs])
    S, G = GD.sum(0), GG.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        lin = -S / G
        dr = np.array([a[0] for a in offs])[:, None, None]
        dc = np.array([a[1] for a in offs])[:, None, None]
        cr, ccol = (GG * dr).sum(0) / G, (GG * dc).sum(0) / G
    cent = np.hypot(cr, ccol)
    nrung = sum(1 for p in R_)
    GRr, GGr = gn_residuals(hi, j, s, o["rho"], R_)            # at MF1's own rho: the one-depth model removed
    Sr, Gr = GRr.sum(0), GGr.sum(0)
    split_stat = np.zeros(S.shape)
    for name, A in splits().items():
        SA, GA = GRr[A].sum(0), GGr[A].sum(0)
        SB, GB = GRr[~A].sum(0), GGr[~A].sum(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            drop = np.where(GA > 0, SA ** 2 / GA, 0.0) + np.where(GB > 0, SB ** 2 / GB, 0.0) - Sr ** 2 / Gr
        split_stat = np.fmax(split_stat, drop / (2 * var))
    bil = {}
    for tau in TAUS:
        Wt = np.stack([np.exp(-(mf._shift(B, *a) - B) ** 2 / (2 * tau * tau)) for a in offs])
        with np.errstate(invalid="ignore", divide="ignore"):
            bil[tau] = -(Wt * GD).sum(0) / (Wt * GG).sum(0)
    zone6 = mf._maxf(o["jump"].astype(np.float64), 6) > 0
    # own support: the share of the gradient energy around a feature (9 x 9, on a sharper blur) that lies in its own
    # 3 x 3; a window whose texture comes from beyond an edge has little of its own
    Bs = mt._gauss(np.asarray(I, np.float64), SHARP_PX)
    gsr, gsc = mf._grad5(Bs)
    Es = gsr ** 2 + gsc ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        support = mf._box(Es, OWN_HALF) / mf._box(Es, AROUND_HALF)
    # narrower footprints: MF1 rerun with a smaller blur and window (its noise model recomputed for the blur)
    narrow = {}
    for nb, nh in ((1.0, 2), (1.5, 1), (1.0, 1)):
        s2 = dict(s, blur_px=nb, win_half=nh)
        nz2 = mf.noise_model(np.asarray(I, float), np.asarray(lo[j][3], float), s2)
        o2 = mf.detect(hi, j, nz2, s2)
        narrow[(nb, nh)] = o2
    # the features and their judgements
    r_, c_ = np.nonzero(det0)
    H, W = rng.shape
    rt = rt_map[r_, c_]
    cls = ed[r_, c_]
    right_px = lambda est, ref: np.abs(est / ref - 1.0) <= 0.10
    nb3 = np.stack([rng[np.clip(r_ + dr_, 0, H - 1), (c_ + dc_) % W] for dr_ in (-1, 0, 1) for dc_ in (-1, 0, 1)], -1)

    def right(est, ref):
        """S2's surface metric (mt.surface_right, K10) where METRIC is "s2": within 10 % of the true range at any
        pixel of the 3 x 3 (the feature's own); else within 10 % of its own pixel's (ref)."""
        if METRIC[0] == "pixel" or ref is not rt:
            return right_px(est, ref)
        with np.errstate(invalid="ignore", divide="ignore"):
            rel = np.abs((1.0 / est)[:, None] / nb3 - 1.0)
        return np.nanmin(np.where(np.isfinite(rel), rel, np.inf), axis=1) <= 0.10
    cand = {"linear": (np.ones(len(r_), bool), right(lin[r_, c_], rt)),
            "MF1": (np.ones(len(r_), bool), right(o["rho"][r_, c_], rt)),
            "zone 12 px (MF1b)": (~o["zone"][r_, c_], right(o["rho"][r_, c_], rt)),
            "zone 6 px": (~zone6[r_, c_], right(o["rho"][r_, c_], rt)),
            "oracle > 4 px": (cls > 4, right(o["rho"][r_, c_], rt))}
    for d in CENTROID_D:
        cand[f"centroid <= {d:g} px"] = (cent[r_, c_] <= d, right(o["rho"][r_, c_], rt))
    ra = np.clip(np.rint(r_ + cr[r_, c_]).astype(int), 0, H - 1)
    ca = np.rint(c_ + ccol[r_, c_]).astype(int) % W
    rta = rt_map[ra, ca]
    if METRIC[0] == "pixel":
        ok_a = right_px(o["rho"][r_, c_], np.where(np.isfinite(rta), rta, 1.0))
    else:
        nba = np.stack([rng[np.clip(ra + dr_, 0, H - 1), (ca + dc_) % W] for dr_ in (-1, 0, 1) for dc_ in (-1, 0, 1)], -1)
        with np.errstate(invalid="ignore", divide="ignore"):
            rel = np.abs((1.0 / o["rho"][r_, c_])[:, None] / nba - 1.0)
        ok_a = np.nanmin(np.where(np.isfinite(rel), rel, np.inf), axis=1) <= 0.10
    cand["attribute (MF1's rho at the centroid)"] = (np.isfinite(rta), ok_a)
    for t in SPLIT_T:
        cand[f"split <= {t:g}"] = (split_stat[r_, c_] <= t, right(o["rho"][r_, c_], rt))
    for tau in TAUS:
        cand[f"bilateral tau {tau:g} (linear)"] = (np.isfinite(bil[tau][r_, c_]), right(bil[tau][r_, c_], rt))
    for rr_ in SUPPORT_R:
        cand[f"own support >= {rr_:g}"] = (support[r_, c_] >= rr_, right(o["rho"][r_, c_], rt))
    for (nb, nh), o2 in narrow.items():
        e2 = o2["rho"][r_, c_]
        cand[f"MF1 at blur {nb:g} px, {2 * nh + 1}x{2 * nh + 1}"] = (
            o2["detected_before_zone"][r_, c_] & np.isfinite(e2), right(e2, rt))
    localmin = -mf._maxf(np.where(np.isfinite(rng), -rng, -np.inf), SIDE_HALF)
    far = (rng > 1.05 * localmin)[r_, c_]
    groups = {"0-4 px, far side": (cls <= 4) & far, "0-4 px, near side": (cls <= 4) & ~far, "> 4 px": cls > 4}
    res = {}
    for k, (keep, ok) in cand.items():
        row = {"kept": int(keep.sum()), "right": int((keep & ok).sum()),
               "share_right": float((keep & ok).sum() / max(keep.sum(), 1))}
        for nm, a, b in CLASSES:
            m = keep & (cls >= a) & (cls <= b)
            row[nm] = (int(m.sum()), float(ok[m].mean()) if m.sum() >= 20 else None)
        for gn, gm in groups.items():
            m = keep & gm
            row[gn] = {"kept_share": float(m.sum() / max(gm.sum(), 1)),
                       "right": float(ok[m].mean()) if m.sum() >= 20 else None}
        res[k] = row
    # where the signal lies, by class and side: the centroid's offset, the split statistic, the own support
    diag = {}
    for nm, a, b in CLASSES:
        for sn, sv in (("near side", False), ("far side", True)):
            m = (cls >= a) & (cls <= b) & (far == sv)
            if m.sum() >= 20:
                diag[f"{nm}, {sn}"] = {"n": int(m.sum()), "centroid_median_px": float(np.median(cent[r_, c_][m])),
                                       "split_median": float(np.median(split_stat[r_, c_][m])),
                                       "support_median": float(np.median(support[r_, c_][m])),
                                       "MF1_right": float(np.mean(right(o["rho"][r_, c_], rt)[m]))}
    return {"reference": j, "detected": int(len(r_)), "candidates": res, "signal_by_side": diag,
            "seconds": round(time.perf_counter() - t0, 1)}


def show(r):
    say(f"== reference {r['reference']}: {r['detected']:,} features MF1 detects before its zone ({r['seconds']:.0f} s)")
    say("   candidate: kept / right / share right | by class (0-1, 2, 3-4, 5-12, > 12 px): kept, share within 10 %")
    f = lambda x: "-" if x is None else f"{x:.2f}"
    for k, v in r["candidates"].items():
        say(f"   {k:>38}: {v['kept']:,} / {v['right']:,} / {v['share_right']:.4f} | " + " ; ".join(
            f"{v[nm][0]:,}, {f(v[nm][1])}" for nm, _, _ in CLASSES))
    say("   candidate: share kept, share within 10 %, for 0-4 px far side | 0-4 px near side | > 4 px")
    for k, v in r["candidates"].items():
        say(f"   {k:>38}: " + " | ".join(f"{v[g]['kept_share']:.2f}, {f(v[g]['right'])}"
                                         for g in ("0-4 px, far side", "0-4 px, near side", "> 4 px")))
    say("   where the window's signal lies (median centroid offset px; median split statistic; MF1 within 10 %):")
    for k, v in r["signal_by_side"].items():
        say(f"      {k:>18}: n {v['n']:,}; centroid {v['centroid_median_px']:.2f}; split {v['split_median']:.1f}; "
            f"own support {v['support_median']:.3f}; right {v['MF1_right']:.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", nargs="*", type=int, default=[50, 100])
    ap.add_argument("--room", choices=("panels", "walls"), default="walls")
    ap.add_argument("--amp", type=float, default=0.1)
    ap.add_argument("--metric", choices=("s2", "pixel"), default="s2")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t0 = time.perf_counter()
    METRIC[0] = a.metric
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "deep", "motion"], capture_output=True, text=True,
                                cwd=ROOT).stdout.strip())
    cls = me.FlatWallRoom if a.room == "walls" else me.FlatPanelRoom
    room = cls("line", cache="runs/stage15-dry/room", noise=False, amp=a.amp)
    rec = {"script": "docs/runs/dm-issue-43/window_screen.py", "machine": "Chat sandbox", "room": a.room,
           "metric": a.metric,
           "amp": a.amp, "detector": mf.SETTINGS_B, "classes": CLASSES, "references": {}}
    for j in a.refs:
        r = screen_reference(room, j, mf.SETTINGS_B)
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
