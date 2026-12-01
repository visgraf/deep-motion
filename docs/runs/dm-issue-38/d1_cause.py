"""#38, Code: why D1 fails on the Classroom (diagnostic, not a check; reads the truth; no setting changed).

At one reference per path, MF1 is run exactly as stage15 runs it (deep/mflow.py's detect, SETTINGS, the measured noise),
and its error is split three ways:

1. against the pixel centre's rho (D1's truth) and against the estimator's own target, the g^2-weighted window mean of
   the true rho (U2's target, over the same 5 x 5 window and the same rungs);
2. signed (bias) and as z = (rho^ - rho) / sigma^ (calibration), by latitude band, SNR, depth edge and in-window rho
   variation;
3. the 1024 looks against the 128 looks (independent noise, the same scene and poses): if the two estimates agree with
   each other within their noise but not with the truth, the error is in the signal or the target, not the noise;
4. D1's depth-edge class tests +/-2 px (the window), but the estimator's footprint is wider (the 1.5 px blur, the
   5-point derivative, the window, the samples at +/-2 cm): the interior is split by the distance to the nearest depth
   edge (the same ratio test at +/-4 and +/-7 px), and the part with no edge within 7 px by rho^ / sigma^ and by the
   fine texture's share (the unblurred image's high-pass energy over the blurred gradient's, in the window);
5. the ceiling lamps: the reference's luminance plateaus on them (2.56 and 2.68 of the run's p99 scale at reference 100;
   the turn's one brighter pixel is not a lamp); the features within 7 px of a pixel at luminance >= 2, against the rest.

    .venv/bin/python docs/runs/dm-issue-38/d1_cause.py --out docs/runs/dm-issue-38/d1_cause.txt
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from deep import e2e, mflow as mf  # noqa: E402


PATHS = {"straight": ("runs/r3-straight", "runs/r3-straight-1024"), "turn": ("runs/r3-turn", "runs/r3-turn-1024")}


def target_rho(o_rung, rho_true, masks, s):
    """The g^2-weighted mean of the true rho over the estimator's window and rungs (U2's target)."""
    h = s["win_half"]
    rt = np.nan_to_num(rho_true)
    w_ok = np.isfinite(rho_true).astype(float)
    num = np.zeros_like(rt)
    den = np.zeros_like(rt)
    for p, g in o_rung.items():
        m = masks[p]
        g2 = g * g * w_ok
        num += np.where(m, mf._box(g2 * rt, h), 0.0)
        den += np.where(m, mf._box(g2, h), 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den


def rungs_g(looks, j, s):
    """The g_p of detect (the blurred reference's 5-point gradient along u_p), recomputed."""
    _, c_r, R_r, I_r, _ = looks[j]
    W = np.asarray(I_r).shape[1]
    vloc, _ = mf.local_dirs(W)
    gr, gc = mf._grad5(mf.mt._gauss(np.asarray(I_r, np.float64), s["blur_px"]))
    out = {}
    for p in s["pairs_cm"]:
        Jp = mf.jacobian(R_r, vloc, np.asarray(looks[j + p][1], float) - np.asarray(c_r, float))
        Jm = mf.jacobian(R_r, vloc, np.asarray(looks[j - p][1], float) - np.asarray(c_r, float))
        out[p] = gr * (Jp[0] - Jm[0]) + gc * (Jp[1] - Jm[1])
    return out


def window_spread(rho_true, h):
    mx = np.full(rho_true.shape, -np.inf)
    mn = np.full(rho_true.shape, np.inf)
    for dr in range(-h, h + 1):
        for dc in range(-h, h + 1):
            sh = mf._shift(rho_true, dr, dc)
            mx, mn = np.fmax(mx, sh), np.fmin(mn, sh)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (mx - mn) / rho_true


def edge_within(rng, r):
    mx, mn = np.zeros(rng.shape), np.full(rng.shape, np.inf)
    for dr in range(-r, r + 1):
        for dc in range(-r, r + 1):
            sh = mf._shift(rng, dr, dc)
            mx, mn = np.fmax(mx, sh), np.fmin(mn, sh)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (mx / mn) > mf.mt.EDGE_RATIO


def fine_texture(I, s):
    """The window's high-pass energy (I - blur(I)) over its blurred gradient energy: fine texture, aliasing's risk."""
    I = np.asarray(I, np.float64)
    b = mf.mt._gauss(I, s["blur_px"])
    gr, gc = mf._grad5(b)
    h = s["win_half"]
    with np.errstate(invalid="ignore", divide="ignore"):
        return mf._box(np.nan_to_num(I - b) ** 2, h) / mf._box(np.nan_to_num(gr * gr + gc * gc), h)


def stats(e, z):
    if len(e) == 0:
        return {"n": 0}
    return {"n": int(len(e)), "median_signed": float(np.median(e)), "median_abs": float(np.median(np.abs(e))),
            "within_10pc": float((np.abs(e) <= 0.10).mean()), "calibrated": float((np.abs(z) <= 1.96).mean()),
            "z_median": float(np.median(z)), "z_robust_sd": float(1.4826 * np.median(np.abs(z - np.median(z))))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", type=int, default=100)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    s = mf.SETTINGS
    rec, lines = {"settings": s, "reference": a.ref, "paths": {}}, []
    say = lambda m: (print(m, flush=True), lines.append(m))
    for name, (r128, r1024) in PATHS.items():
        l128, truth, _, _ = e2e.render_path(r128, refs=[a.ref])
        l1024, _, _, _ = e2e.render_path(r1024, refs=[a.ref])
        j = a.ref
        c = np.asarray(l1024[j][1], float)
        nz = mf.noise_model(np.asarray(l1024[j][3], float), np.asarray(l128[j][3], float), s)
        o = mf.detect(l1024, j, nz, s)
        g = nz["gain_lo_over_hi"]
        nz128 = dict(nz, var=nz["var"] * s["spp_ratio"] * g * g)       # the 128 looks' noise, the same shape
        o128 = mf.detect(l128, j, nz128, s)
        rng, edge = mf._truth_arrays(truth, j, c)
        rho_c = 1.0 / rng
        rung2 = o["rung2"]
        masks = {s["pairs_cm"][0]: np.ones_like(rung2, bool), s["pairs_cm"][1]: rung2}
        rho_t = target_rho(rungs_g(l1024, j, s), rho_c, masks, s)
        spread = window_spread(rho_c, s["win_half"])
        det = o["detected"] & np.isfinite(rng)
        lat = o["lat"]
        R = {}
        with np.errstate(invalid="ignore", divide="ignore"):
            e_c, e_t = o["rho"] / rho_c - 1, o["rho"] / rho_t - 1
            z_c, z_t = (o["rho"] - rho_c) / o["sigma"], (o["rho"] - rho_t) / o["sigma"]
            # the two renders against each other: noise parts only (the model term is common to both)
            both = det & o128["detected"]
            z_12 = (o["rho"] - o128["rho"]) / np.hypot(o["sigma_noise"], o128["sigma_noise"])
            z_128c = (o128["rho"] - rho_c) / o128["sigma"]
        classes = {
            "all detected": det,
            "interior": det & ~edge,
            "interior, |lat| < 15 deg (walls, at eye level)": det & ~edge & (np.abs(lat) < 15),
            "interior, lat <= -15 deg (below: floor, desks)": det & ~edge & (lat <= -15),
            "interior, lat >= 15 deg (above: ceiling)": det & ~edge & (lat >= 15),
            "interior, window rho spread < 2 %": det & ~edge & (spread < 0.02),
            "interior, window rho spread 2-5 %": det & ~edge & (spread >= 0.02) & (spread < 0.05),
            "interior, window rho spread >= 5 %": det & ~edge & (spread >= 0.05),
            "interior, sigma_noise / rho^ < 1 % (signal-limited)": det & ~edge & (o["sigma_noise"] < 0.01 * o["rho"]),
            "at a depth edge": det & edge,
        }
        say(f"== {name}, reference {j}: {int(det.sum())} detected (stage15's count at this reference)")
        for cname, m in classes.items():
            r = {"vs centre": stats(e_c[m], z_c[m]), "vs target": stats(e_t[m & np.isfinite(rho_t)],
                                                                       z_t[m & np.isfinite(rho_t)])}
            R[cname] = r
            vc, vt = r["vs centre"], r["vs target"]
            if vc["n"] == 0:
                say(f"  {cname}: none")
                continue
            say(f"  {cname}: n {vc['n']}")
            for lab, v in (("centre", vc), ("target", vt)):
                say(f"    vs {lab:6s}: signed median {v['median_signed']:+.4f}, |e| median {v['median_abs']:.4f}, "
                    f"within 10 % {v['within_10pc']:.3f}, calibrated {v['calibrated']:.3f}, z median "
                    f"{v['z_median']:+.2f}, z robust sd {v['z_robust_sd']:.2f}")
        mb = both & ~edge
        a12 = {"n both detected, interior": int(mb.sum()),
               "1024 vs 128 within 1.96 (noise parts)": float((np.abs(z_12[mb]) <= 1.96).mean()),
               "z_12 robust sd": float(1.4826 * np.median(np.abs(z_12[mb] - np.median(z_12[mb])))),
               "median |rho1024/rho128 - 1|": float(np.median(np.abs(o["rho"][mb] / o128["rho"][mb] - 1))),
               "1024 vs centre calibrated (same pixels)": float((np.abs(z_c[mb]) <= 1.96).mean()),
               "128 vs centre calibrated (same pixels)": float((np.abs(z_128c[mb]) <= 1.96).mean()),
               "corr of the two errors vs centre": float(np.corrcoef(e_c[mb], o128["rho"][mb] / rho_c[mb] - 1)[0, 1])}
        R["1024 vs 128"] = a12
        say(f"  1024 vs 128 (interior, detected in both): {json.dumps(a12)}")
        # 4. the interior by the distance to the nearest depth edge; the misses' composition
        e4, e7 = edge_within(rng, 4), edge_within(rng, 7)
        miss = det & ~(np.abs(z_c) <= 1.96)
        far = det & ~e7
        rings = {"depth edge within 2 px (D1's edge class)": det & edge, "depth edge within 3-4 px": det & ~edge & e4,
                 "depth edge within 5-7 px": det & ~e4 & e7, "no depth edge within 7 px": far}
        ftx = fine_texture(l1024[j][3], s)
        zd = o["rho"] / o["sigma"]
        qf = np.nanquantile(ftx[far], [0.25, 0.5, 0.75]) if far.any() else [np.nan] * 3
        sub = {"no edge within 7 px, rho^/sigma^ 3-5": far & (zd < 5), "no edge within 7 px, rho^/sigma^ 5-10": far & (zd >= 5) & (zd < 10),
               "no edge within 7 px, rho^/sigma^ 10-30": far & (zd >= 10) & (zd < 30), "no edge within 7 px, rho^/sigma^ >= 30": far & (zd >= 30),
               "no edge within 7 px, fine texture Q1": far & (ftx < qf[0]),
               "no edge within 7 px, fine texture Q2": far & (ftx >= qf[0]) & (ftx < qf[1]),
               "no edge within 7 px, fine texture Q3": far & (ftx >= qf[1]) & (ftx < qf[2]),
               "no edge within 7 px, fine texture Q4": far & (ftx >= qf[2]),
               "no edge within 7 px, the model term dominates sigma^": far & (o["sigma_noise"] < s["model_rel"] * o["rho"]),
               "no edge within 7 px, the noise dominates sigma^": far & (o["sigma_noise"] >= s["model_rel"] * o["rho"])}
        R4 = {"misses (|z| > 1.96)": int(miss.sum()), "fine texture quartiles": [float(x) for x in qf]}
        say(f"  by the distance to the nearest depth edge ({int(miss.sum())} misses in all):")
        for cname, m in {**rings, **sub}.items():
            v = stats(e_c[m], z_c[m])
            v["share of the detected"] = float(m.sum() / det.sum())
            v["share of the misses"] = float((m & miss).sum() / max(miss.sum(), 1))
            if v["n"]:
                v["|z| > 3"] = float((np.abs(z_c[m]) > 3).mean())
                v["|z| > 5"] = float((np.abs(z_c[m]) > 5).mean())
            R4[cname] = v
            if v["n"] == 0:
                say(f"    {cname}: none")
                continue
            say(f"    {cname}: n {v['n']} ({v['share of the detected']:.3f} of the detected, {v['share of the misses']:.3f} "
                f"of the misses): calibrated {v['calibrated']:.3f}, signed median {v['median_signed']:+.4f}, |e| median "
                f"{v['median_abs']:.4f}, z median {v['z_median']:+.2f}, z robust sd {v['z_robust_sd']:.2f}, |z| > 3 "
                f"{v['|z| > 3']:.3f}, |z| > 5 {v['|z| > 5']:.3f}")
        R["by the distance to the nearest depth edge"] = R4
        # 5. the lamps: within 7 px of a pixel at the reference's clip value
        Iref = np.asarray(l1024[j][3], float)
        clip = np.nan_to_num(Iref) >= 2.0
        near = np.zeros_like(clip)
        for dr in range(-7, 8):
            for dc in range(-7, 8):
                near |= mf._shift(clip, dr, dc)
        sl = det & ~edge & (o["sigma_noise"] < 0.01 * o["rho"])
        R5 = {"lamp threshold (luminance, p99 scale)": 2.0, "lamp pixels": int(clip.sum()),
              "lamp plateau (the most common value >= 2)": float(np.bincount(np.round(Iref[clip] * 1000).astype(int)).argmax() / 1000)
              if clip.any() else None,
              "signal-limited interior features (sigma_noise / rho^ < 1 %)": int(sl.sum()),
              "of which within 7 px of a lamp pixel": int((sl & near).sum())}
        for cname, m in (("within 7 px of a lamp pixel", det & near), ("not", det & ~near)):
            v = stats(e_c[m], z_c[m])
            v["share of the detected"] = float(m.sum() / det.sum())
            v["share of the misses"] = float((m & miss).sum() / max(miss.sum(), 1))
            R5[cname] = v
        R["the lamps"] = R5
        say(f"  the lamps ({R5['lamp pixels']} pixels at luminance >= 2, plateau {R5['lamp plateau (the most common value >= 2)']}): "
            f"signal-limited interior features {R5['signal-limited interior features (sigma_noise / rho^ < 1 %)']}, of which "
            f"within 7 px of a lamp pixel {R5['of which within 7 px of a lamp pixel']}")
        for cname in ("within 7 px of a lamp pixel", "not"):
            v = R5[cname]
            say(f"    {cname}: n {v['n']} ({v['share of the detected']:.4f} of the detected, {v['share of the misses']:.4f} "
                f"of the misses): calibrated {v['calibrated']:.3f}, signed median {v['median_signed']:+.4f}, "
                f"z median {v['z_median']:+.2f}")
        rec["paths"][name] = R
    if a.out:
        Path(a.out).write_text("\n".join(lines) + "\n")
        Path(a.out).with_suffix(".json").write_text(json.dumps(rec, indent=1, default=float))


if __name__ == "__main__":
    main()
