"""Stage 16 (#41): MF2, the tracker (P-D14, P-D15). This file starts with the size check that decides T1b's gated model.

P-D15 (Luiz, 2026-12-01, in Chat): T1b gates S2's confirmed model (cells confirmed by references 0.5 m apart, stage 9's
fusion and metric) and reports the track-confirmed model (each feature confirmed by its own track over >= 32 cm). The
confirmed model needs two references to place points in the same 2 cm cell, which MF1b's sparse seeds, chosen at
each reference independently, may rarely do. So before any MF2 data, Code counts the cells MF1b's seeds confirm on R3
and the fresh path:
- the seeds at their own depth (rho^; their 3.6-5.8 % error scatters them across cells: a floor), and
- the seeds' pixels at the true depth (the sampling's ceiling: MF2's refined points lie between the two).
The rule, declared on #41: if the ceiling count reaches SIZE_MIN cells at span 0.5 m on each path (twice S2's
GATE_MIN_CELLS, a margin for the seeds the tracker loses), T1b gates the confirmed model; otherwise it gates the
track-confirmed model, as a declared departure from S2. The truth only places points here, to measure the sampling;
it decides nothing about MF2's results, which do not exist yet.
"""
from __future__ import annotations

import time

import numpy as np

from . import confirm as cf
from . import e2e
from . import match as mt
from . import mflow as mf
from . import standard as sd
from . import straight as st

SIZE_MIN = 2 * sd.GATE_MIN_CELLS
SECTORS_B = ["15-60", "60-120", "120-165"]          # the sectors of MF1b's ray set (psi 15-165 deg)


def per_ref_entry(c, R, idx):
    """The per-reference record stage 9's metric reads (e2e.cells_right): pose and the truth's index."""
    H, W = idx.shape
    return {"c": np.asarray(c, float), "R": np.asarray(R, float),
            "win": {e2e.HALF: (0.0, np.asarray(c, float), np.asarray(R, float), np.zeros((H, W), np.float32), idx)}}


def seed_rows(hi, lo, truth, refs, s=mf.SETTINGS_B, log=print):
    """MF1b's kept seeds at each reference: rows at their own depth and at the true depth, and per_ref."""
    est, tru, per_ref = {}, {}, {}
    for j in refs:
        _, c, R, I, _ = hi[j]
        c, R = np.asarray(c, float), np.asarray(R, float)
        nz = mf.noise_model(np.asarray(I, float), np.asarray(lo[j][3], float), s)
        o = mf.detect(hi, j, nz, s)
        P, idx = truth[j]
        vloc, _ = mf.local_dirs(idx.shape[1])
        det = o["detected"] & (o["rho"] > 0)
        rows, cols = np.nonzero(det)
        d = vloc[rows, cols] @ R.T
        psi = o["psi"][rows, cols]
        est[j] = {"X": c + d / o["rho"][rows, cols][:, None], "psi": psi}
        k = idx[rows, cols]
        hit = k >= 0
        tru[j] = {"X": P[k[hit]], "psi": psi[hit]}
        per_ref[j] = per_ref_entry(c, R, idx)
        log(f"[stage16-precheck] reference {j}: {len(rows)} seeds")
    return est, tru, per_ref


def size_check(paths, log=print):
    """For each path: the cells MF1b's seeds confirm at S2's spans, at their own depth and at the true depth."""
    out = {}
    for name, (hi, lo, truth, refs, fan) in paths.items():
        t0 = time.perf_counter()
        est, tru, per_ref = seed_rows(hi, lo, truth, refs, log=log)
        pos = cf.positions(hi, refs)
        surf = st.surface_band(per_ref, truth, hi, None)
        res = {}
        for label, row in (("seeds at their depth", est), ("seeds at the true depth", tru)):
            r, _ = cf.models(row, per_ref, truth, fan, surf, None, hi, pos, SECTORS_B)
            res[label] = {"points": r["all"]["points"], "cells": r["all"]["cells"], "right": r["all"]["right"],
                          "spans": {sp: {"cells": e["model"]["cells"], "right": e["model"]["right"]}
                                    for sp, e in r["spans"].items()}}
        ceiling = res["seeds at the true depth"]["spans"]["0.5"]["cells"]
        out[name] = {"references": list(refs), "rows": res, "ceiling_cells_0.5": ceiling,
                     "meets_size_min": bool(ceiling >= SIZE_MIN), "seconds": round(time.perf_counter() - t0, 1)}
        log(f"[stage16-precheck] {name}: ceiling {ceiling} cells at 0.5 m (needs {SIZE_MIN})")
    decision = "confirmed model (S2)" if all(v["meets_size_min"] for v in out.values()) else \
        "track-confirmed model (>= 32 cm; a declared departure)"
    return {"paths": out, "size_min": SIZE_MIN, "decision": decision}


# ===================================================================================================== the tracker
TRACK = {
    "rungs_cm": [4, 8, 16, 32, 64],     # the looks ahead of the reference (causal), at 1 cm per look
    "search_k": 2.5,                    # the search interval: rho^ +/- 2.5 sigma^ (sigma^ with its model term)
    "grid_px": 0.25,                    # the grid's step at the window's centre, at most
    "grid_n": 41,                       # grid points (a 10 px interval at 0.25 px; wider intervals step coarser, counted)
    "gn_steps": 2,                      # Gauss-Newton steps from the grid's minimum (or, in T0, from the truth)
    "q_max": 1.5,                       # consistency: rms residual / rms of a difference of two 1024 renders' noise
    "win_half": 2,                      # 5 x 5 window (MF1's)
    "blur_px": 1.5,                     # MF1's
    "model_rel": 0.015,                 # the model term on sigma^ after each rung: MF1's 1.5 % until T0 on R3 sets
                                        # it (P-D16: stage16 --model-from T0's record)
    "lat_max_deg": 70.0,                # the window's centre must stay inside S2's latitude in each look
    "track_confirm_m": 0.32,            # the track-confirmed model: a track whose last accepted rung is >= 32 cm
    "chunk": 2000,                      # seeds per vectorised chunk
    "plane": True,                      # the window's inverse depth linear across it (rho + gu dc + gv dr), estimated
                                        # by the same Gauss-Newton steps (P-D16); False: one depth for the window
    "plane_prior_rel": 0.03,            # the gradient's prior: 0 +/- 3 % of rho per pixel (a plane at ~74 deg incidence)
    "scale_blur": True,                 # the rung's blur matched to the template's in the reference's pixels: 1.5 px
                                        # times the window's scale in the rung, its noise scaled to match (#41, after
                                        # T0 on R3 found the error growing with the change of scale; P-D17, proposed)
    "render_filter_px": 0.3,            # the renders' own pixel filter (std, px), left out of the matched blur
    "seed_var": "total",                # the seed's variance in the GLS: MF1b's whole sigma^ (its noise and model term, as
                                        # D1b validated), or "noise": its noise part alone (#41's first version)
    "scale_from": "depth",              # the window's scale from its centre's depth alone (the plane's noisy gradients
                                        # would correlate the rungs beyond the GLS's model), or "plane"
}
# Under test (P-D18, item 1: on hold while V1 and V3 fail with it), outside TRACK, read with these defaults:
#   "photometric": the match's brightness model per window and rung: "none" (default), "offset", or "gain_offset":
#                  rung = (1 + a) template + b, a and b fitted with rho by the same Gauss-Newton steps;
#   "photo_gain_prior": a's prior, 0 +/- 20 %;  "photo_offset_prior": b's, 0 +/- the template's own std;
#   "eiv": take the expected noise in g out of A^T A for rho's weights (False by default: off, as in 82ef388);
#   "highpass_px": match band-passed images, each minus its own low part (a Gaussian of this std, in the reference's
#                  pixels, matched to the window's scale in the rung like the blur), so that a smooth view-dependent
#                  shading (gloss) drops out with no parameter per window; None (default): off;
#   "offset_test_k": a rung is refused where an offset, fitted beside rho as a test only, exceeds k times its sigma
#                  (stop "brightness change"); None (default): off.
#   "sigma_model": P-D19 (proposed, #41): sigma^'s model inside the tracker, as deep/msigma.py refits it from the
#                  record: None (default: TRACK's model_rel, unchanged), or (candidate, params), a candidate of
#                  msigma.CANDIDATES ("M1+Q": each rung's variance times max(1, q^2) plus (m_px / J)^2 in the GLS, then
#                  + (a rho)^2; "M2+Q": + c sigma_gls rho + (a rho)^2; ...). It weighs the GLS (M1, Q) and sets sigma^
#                  after each rung, hence the next rung's search interval.
PHOTO_DEFAULTS = {"photometric": "none", "photo_gain_prior": 0.2, "photo_offset_prior": 1.0, "eiv": False,
                  "highpass_px": None, "offset_test_k": None, "sigma_model": None}
SCALE_LEVELS = 1.5 * 2.0 ** (np.arange(-6, 7) / 6.0)   # the blur stack's levels (px): 0.75-3.0, six per octave
STOP = {0: "ran out of path", 1: "minimum at the interval's end", 2: "consistency q", 3: "latitude",
        4: "not finite", 5: "every rung accepted", 6: "mirror: no look behind", 7: "brightness change"}


def _blur(img, s):
    return mt._gauss(np.asarray(img, np.float64), s["blur_px"]).astype(np.float64)


def _offsets(h):
    return [(dr, dc) for dr in range(-h, h + 1) for dc in range(-h, h + 1)]


def _window(arr, rows, cols, h):
    """arr's values over each seed's (2h+1)^2 window: (n, (2h+1)^2[, ...]); rows clamp, columns wrap."""
    H, W = arr.shape[:2]
    out = [arr[np.clip(rows + dr, 0, H - 1), (cols + dc) % W] for dr, dc in _offsets(h)]
    return np.stack(out, 1)


def _corr_matrix(corr, h):
    """The window's noise correlation (W2, W2) from the measured correlation shape (|lag| <= corr_half)."""
    k = corr.shape[0] // 2
    offs = _offsets(h)
    M = np.zeros((len(offs), len(offs)))
    for i, a in enumerate(offs):
        for jj, b in enumerate(offs):
            dr, dc = b[0] - a[0], b[1] - a[1]
            M[i, jj] = corr[dr + k, dc + k] if abs(dr) <= k and abs(dc) <= k else 0.0
    return M


def _sample(img, D, rho, b, Rk):
    """img sampled where the points at inverse range rho along the world rays D project from (c_r + b, Rk).
    D (n, m, 3); rho broadcastable to D[..., 0]. Returns (values, row, col)."""
    W = img.shape[1]
    v = (D - np.asarray(rho)[..., None] * b) @ Rk
    row, col = mf.pixel_of(v, W)
    return mf.bicubic(img, row, col), row, col


def _stack(imgs, kk, I_k):
    """Look kk blurred at each of SCALE_LEVELS (float32), cached in imgs."""
    key = ("stack", kk)
    if key not in imgs:
        I = np.asarray(I_k, np.float64)
        imgs[key] = [mt._gauss(I, sg).astype(np.float32) for sg in SCALE_LEVELS]
    return imgs[key]


def _levels(B, levels=SCALE_LEVELS):
    """The stack's bracketing level and the weight of the upper one, linear in sigma^2, for blurs B (px)."""
    L2 = np.asarray(levels, float) ** 2
    B2 = np.clip(np.asarray(B, float) ** 2, L2[0], L2[-1])
    lo = np.clip(np.searchsorted(L2, B2) - 1, 0, len(L2) - 2)
    return lo, (B2 - L2[lo]) / (L2[lo + 1] - L2[lo])


def _lp_stack(imgs, kk, I_k, levels):
    """Look kk blurred at each of `levels` (float32), cached in imgs: the band-pass's low part."""
    key = ("lpstack", kk)
    if key not in imgs:
        I = np.asarray(I_k, np.float64)
        imgs[key] = [mt._gauss(I, sg).astype(np.float32) for sg in levels]
    return imgs[key]


def _hp_noise(s, Be):
    """The band-pass's effect on the noise of a look blurred to an effective std Be (px) for white noise: the variance
    factor and the map from the blurred noise's correlation c to the band-passed one's, (c / Be^2 + k) / den."""
    hp = s.get("highpass_px")
    if not hp:
        return 1.0, (lambda c: c)
    a, b2 = 1.0 / Be ** 2, Be ** 2 + hp ** 2
    k = 1.0 / b2 - 4.0 / (Be ** 2 + b2)
    den = a + k
    return den / a, (lambda c: (c * a + k) / den)


def _sample_stack(stack, lev, D, rho, b, Rk):
    """As _sample, from the blur stack: each seed (D's first axis) between its two levels."""
    W = stack[0].shape[1]
    v = (D - np.asarray(rho)[..., None] * b) @ Rk
    row, col = mf.pixel_of(v, W)
    lo, t = lev
    out = np.empty(row.shape)
    for L in np.unique(lo):
        m = lo == L
        tt = t[m].reshape((-1,) + (1,) * (row.ndim - 1))
        out[m] = (1 - tt) * mf.bicubic(stack[L], row[m], col[m]) + tt * mf.bicubic(stack[L + 1], row[m], col[m])
    return out, row, col


def window_scale(row, col, offs, W):
    """The window's scale in a look (its pixels per reference pixel): sqrt |det| of the affine fit of the window's
    sample positions (n, 25) against its offsets (25, 2: dr, dc); and the fit's two singular values (anisotropy)."""
    ctr = row.shape[1] // 2
    dr = row - row[:, ctr:ctr + 1]
    dc = (col - col[:, ctr:ctr + 1] + W / 2) % W - W / 2
    Pm = np.stack([dr, dc], -1)                                       # (n, 25, 2)
    Pm = Pm - Pm.mean(1, keepdims=True)
    O = offs - offs.mean(0)
    A = np.einsum("nai,aj->nij", Pm, O) @ np.linalg.inv(O.T @ O)      # (n, 2, 2): positions = A @ offsets
    sv = np.linalg.svd(A, compute_uv=False)
    return np.sqrt(np.abs(np.linalg.det(A))), sv


def track_reference(looks, j, nz, seeds, s=TRACK, mode="real", truth_rho=None, mirror=False, derot=True,
                    fuse_seed=True, imgs=None, log=None, shared_template=True):
    """MF2 at reference j. seeds: dict rows, cols, rho0, sig0_noise (MF1b's noise part), sig0 (with its model term).
    mode "real" searches; "oracle" (T0) starts each rung's Gauss-Newton at truth_rho (the window centre's true inverse
    range). mirror: the rungs' geometry from the looks behind (look j - k's position), their images ahead. derot False:
    the rung's rotation is not undone (a control). fuse_seed False: GLS over the rungs only (a unit test).
    shared_template False: the rungs' covariance ignores the template's noise they share (V1's control).
    Returns per-seed arrays: rho, sigma, sigma_noise, rungs (accepted), last_m, stop, hist (rho^ after each rung)."""
    s = {**PHOTO_DEFAULTS, **s}
    sm_kind, sm_q, sm_par = None, False, ()
    if s.get("sigma_model") is not None:                    # P-D19, proposed: (candidate, params) of deep/msigma.py
        from . import msigma as ms
        cand, par = s["sigma_model"]
        sm_kind, sm_q = ms.CANDIDATES[cand]
        sm_par = tuple(par[k] for k in ms.PARAMS[sm_kind]) if isinstance(par, dict) else tuple(par)
    _, c_r, R_r, I_r, _ = looks[j]
    c_r, R_r = np.asarray(c_r, float), np.asarray(R_r, float)
    h = s["win_half"]
    imgs = {} if imgs is None else imgs
    if j not in imgs:
        imgs[j] = _blur(I_r, s)
    Bref = imgs[j]
    if s.get("highpass_px"):                              # the band-pass: the template minus its low part (#41)
        kh = ("bp", j)
        if kh not in imgs:
            imgs[kh] = Bref - mt._gauss(np.asarray(I_r, np.float64), np.sqrt(s["blur_px"] ** 2 + s["highpass_px"] ** 2))
        Bref = imgs[kh]
    H, W = Bref.shape
    vloc, _ = mf.local_dirs(W)
    dirs = vloc @ R_r.T
    Cw = _corr_matrix(nz["corr"], h)
    hp_var, hp_corr = _hp_noise(s, np.sqrt(s["blur_px"] ** 2 + s["render_filter_px"] ** 2))
    Cw = hp_corr(Cw)
    rows, cols = np.asarray(seeds["rows"]), np.asarray(seeds["cols"])
    n = len(rows)
    nr = len(s["rungs_cm"])
    out = {"rho": np.full(n, np.nan), "sigma": np.full(n, np.nan), "sigma_noise": np.full(n, np.nan),
           "rungs": np.zeros(n, int), "last_m": np.zeros(n), "stop": np.full(n, 5), "hist": np.full((n, nr), np.nan),
           "coarse_grid": np.zeros(n, bool), "scale": np.full((n, nr), np.nan),
           "q": np.full((n, nr), np.nan), "q_stop": np.full(n, np.nan), "grad": np.full((n, 2), np.nan),
           "gain": np.full((n, nr), np.nan), "offset": np.full((n, nr), np.nan), "J": np.full((n, nr), np.nan),
           "bz": np.full((n, nr), np.nan),
           # recorded only (P-D19, #41): what the GLS was given, so that sigma^'s model can be refitted from the
           # record (deep/msigma.py): the seed's value and variance, each accepted rung's own measurement, and the
           # accepted rungs' noise covariance (the template's share off the diagonal)
           "z0": np.full(n, np.nan), "v0": np.full(n, np.nan), "zk": np.full((n, nr), np.nan),
           "Ck": np.full((n, nr, nr), np.nan)}
    m_ph = {"none": 0, "offset": 1, "gain_offset": 2}[s["photometric"]]
    for c0 in range(0, n, s["chunk"]):
        sl = slice(c0, min(n, c0 + s["chunk"]))
        r_, c_ = rows[sl], cols[sl]
        m = len(r_)
        T = _window(Bref, r_, c_, h)                          # (m, 25) the template
        D = _window(dirs, r_, c_, h)                          # (m, 25, 3) the window's rays
        var = nz["var"][r_, c_] * hp_var                      # (m,) the blurred noise's variance (one 1024 image)
        rho = np.asarray(seeds["rho0"], float)[sl].copy()
        sig_tot = np.asarray(seeds["sig0"], float)[sl].copy()
        z, wts, vs = [np.asarray(seeds["rho0"], float)[sl]], [], []
        v0 = np.asarray(seeds["sig0" if s.get("seed_var") == "total" else "sig0_noise"], float)[sl] ** 2
        out["z0"][sl] = z[0]
        out["v0"][sl] = v0
        active = np.isfinite(rho) & np.isfinite(sig_tot)
        stop = np.full(m, 5)
        nacc = np.zeros(m, int)
        last_m = np.zeros(m)
        coarse = np.zeros(m, bool)
        sig_noise = np.sqrt(v0)
        offs = np.array(_offsets(h), float)                  # (25, 2): dr, dc
        gu = np.zeros(m)
        gv = np.zeros(m)
        for ir, kcm in enumerate(s["rungs_cm"]):
            kk = j + kcm
            if kk >= len(looks) or (mirror and j - kcm < 0):
                stop[active] = 6 if (mirror and j - kcm < 0 and kk < len(looks)) else 0
                active[:] = False
                break
            if not active.any():
                break
            _, c_k, R_k, I_k, _ = looks[kk]
            if kk not in imgs:
                imgs[kk] = _blur(I_k, s)
            Bk = imgs[kk]
            c_g = np.asarray(looks[j - kcm][1] if mirror else c_k, float)
            Rk = np.asarray(R_k if derot else R_r, float)
            b = c_g - c_r
            a_idx = np.flatnonzero(active)
            Da = D[a_idx]
            if s.get("scale_blur"):
                rp0 = rho[a_idx][:, None] + (0.0 if s.get("scale_from") == "depth" else
                                             gu[a_idx][:, None] * offs[None, :, 1] + gv[a_idx][:, None] * offs[None, :, 0])
                _, rw0, cl0 = _sample(Bk, Da, rp0, b, Rk)
                sc, _ = window_scale(rw0, cl0, offs, W)
                f2 = s["render_filter_px"] ** 2
                Bm = np.sqrt(np.maximum(sc ** 2 * (f2 + s["blur_px"] ** 2) - f2, 1e-6))
                lev = _levels(Bm)
                nk = (s["blur_px"] / np.clip(Bm, SCALE_LEVELS[0], SCALE_LEVELS[-1])) ** 2   # the rung's noise, relative
                if s.get("rung_noise") == "template":                  # V3's control: the rung's noise as the template's
                    nk = np.ones(len(a_idx))
                stk = _stack(imgs, kk, I_k)
                if s.get("highpass_px"):
                    lpl = s["highpass_px"] * 2.0 ** (np.arange(-6, 7) / 6.0)
                    lps = _lp_stack(imgs, kk, I_k, lpl)
                    levl = _levels(np.sqrt(Bm ** 2 + (s["highpass_px"] * sc) ** 2), lpl)

                    def smp(Dx, rx, stk=stk, lev=lev, lps=lps, levl=levl, b=b, Rk=Rk):
                        v1, rw, cl = _sample_stack(stk, lev, Dx, rx, b, Rk)
                        v2, _, _ = _sample_stack(lps, levl, Dx, rx, b, Rk)
                        return v1 - v2, rw, cl
                else:
                    smp = lambda Dx, rx: _sample_stack(stk, lev, Dx, rx, b, Rk)
                out["scale"][sl][a_idx, ir] = sc
            else:
                Bk_ = Bk
                if s.get("highpass_px"):
                    kh = ("bp", kk)
                    if kh not in imgs:
                        imgs[kh] = Bk - mt._gauss(np.asarray(I_k, np.float64),
                                                  np.sqrt(s["blur_px"] ** 2 + s["highpass_px"] ** 2))
                    Bk_ = imgs[kh]
                smp = lambda Dx, rx, Bk_=Bk_: _sample(Bk_, Dx, rx, b, Rk)
                nk = np.ones(len(a_idx))
                Bm = np.full(len(a_idx), float(s["blur_px"]))
            # the centre's displacement per unit rho (px), for the grid's step and the derivative's step
            ctr = len(_offsets(h)) // 2
            eps = 1e-4
            _, r1, q1 = _sample(Bk, Da[:, ctr:ctr + 1], (rho[a_idx] + eps)[:, None], b, Rk)
            _, r0, q0 = _sample(Bk, Da[:, ctr:ctr + 1], (rho[a_idx] - eps)[:, None], b, Rk)
            dq = (q1 - q0 + W / 2) % W - W / 2
            J = np.hypot(r1 - r0, dq)[:, 0] / (2 * eps)        # px per unit rho
            J = np.maximum(J, 1e-9)
            if mode == "oracle":
                rg = np.asarray(truth_rho, float)[sl][a_idx].copy()
                bnd = np.zeros(len(a_idx), bool)
            else:
                half = s["search_k"] * sig_tot[a_idx]
                tgrid = np.linspace(-1.0, 1.0, s["grid_n"])
                coarse[a_idx] |= (2 * half * J / (s["grid_n"] - 1)) > s["grid_px"] + 1e-9
                cand = rho[a_idx][:, None] + half[:, None] * tgrid[None, :]        # (ma, G)
                slope = (gu[a_idx][:, None] * offs[None, :, 1] + gv[a_idx][:, None] * offs[None, :, 0])  # (ma, 25)
                vals, _, _ = smp(Da[:, None, :, :], cand[:, :, None] + slope[:, None, :])
                if m_ph:
                    Tc = (T[a_idx] - T[a_idx].mean(1, keepdims=True))[:, None, :]
                    dv = vals - vals.mean(2, keepdims=True)
                    if s["photometric"] == "gain_offset":
                        lam_a = ((1 + nk) * var[a_idx] / s["photo_gain_prior"] ** 2)[:, None]
                        STT = np.sum(Tc * Tc, 2)
                        a_ = (np.sum(dv * Tc, 2) - STT) / (STT + lam_a)
                        cost = np.nansum((dv - (1 + a_[..., None]) * Tc) ** 2, axis=2) + lam_a * a_ ** 2
                    else:
                        cost = np.nansum((dv - Tc) ** 2, axis=2)
                else:
                    cost = np.nansum((vals - T[a_idx][:, None, :]) ** 2, axis=2)
                cost[~np.all(np.isfinite(vals), axis=2)] = np.inf
                im = np.argmin(cost, axis=1)
                bnd = (im == 0) | (im == s["grid_n"] - 1)
                rg = cand[np.arange(len(a_idx)), im]
            hstep = 0.1 / J                                      # a tenth of a pixel, in rho
            ga, gb = gu[a_idx].copy(), gv[a_idx].copy()
            Ta = T[a_idx]
            pa, pb = np.zeros(len(a_idx)), np.zeros(len(a_idx))          # gain and offset, fresh at each rung
            sdT = np.maximum(Ta.std(1), 1e-9)
            for _ in range(s["gn_steps"]):
                rp = rg[:, None] + ga[:, None] * offs[None, :, 1] + gb[:, None] * offs[None, :, 0]   # (ma, 25)
                v, _, _ = smp(Da, rp)
                vp, _, _ = smp(Da, rp + hstep[:, None])
                vm, _, _ = smp(Da, rp - hstep[:, None])
                g = (vp - vm) / (2 * hstep[:, None])
                r = v - (1 + pa[:, None]) * Ta - pb[:, None]
                if s.get("plane") or m_ph:
                    jcols, priors = [g], []
                    if s.get("plane"):
                        lam = (1 + nk) * var[a_idx] / (s["plane_prior_rel"] * np.maximum(np.abs(rg), 1e-6)) ** 2
                        jcols += [g * offs[None, :, 1], g * offs[None, :, 0]]
                        priors += [(lam, ga), (lam, gb)]
                    if s.get("photometric") == "gain_offset":
                        jcols.append(-Ta)
                        priors.append(((1 + nk) * var[a_idx] / s["photo_gain_prior"] ** 2, pa))
                    if m_ph:
                        jcols.append(-np.ones_like(Ta))
                        priors.append(((1 + nk) * var[a_idx] / (s["photo_offset_prior"] * sdT) ** 2, pb))
                    A = np.stack(jcols, -1)                                                    # (ma, 25, 1 + ...)
                    N = np.einsum("nai,naj->nij", A, A)
                    rhs = -np.einsum("nai,na->ni", A, r)
                    for ip, (lm, cur) in enumerate(priors, start=1):
                        N[:, ip, ip] += lm
                        rhs[:, ip] -= lm * cur
                    with np.errstate(invalid="ignore"):
                        try:
                            dlt = np.linalg.solve(N, rhs[..., None])[..., 0]
                        except np.linalg.LinAlgError:
                            dlt = np.full_like(rhs, np.nan)
                    rg = rg + dlt[:, 0]
                    k_ = 1
                    if s.get("plane"):
                        ga, gb = ga + dlt[:, 1], gb + dlt[:, 2]
                        k_ = 3
                    if s.get("photometric") == "gain_offset":
                        pa = pa + dlt[:, k_]
                        k_ += 1
                    if m_ph:
                        pb = pb + dlt[:, k_]
                else:
                    G = np.sum(g * g, 1)
                    with np.errstate(invalid="ignore", divide="ignore"):
                        rg = rg - np.sum(g * r, 1) / G
            rp = rg[:, None] + ga[:, None] * offs[None, :, 1] + gb[:, None] * offs[None, :, 0]
            v, rowc, colc = smp(Da, rp)
            r = v - (1 + pa[:, None]) * Ta - pb[:, None]
            with np.errstate(invalid="ignore", divide="ignore"):
                # q's expectation is kept: the brightness model's parameters are taken out of the residuals' count
                q = np.sqrt(np.sum(r * r, 1) / ((r.shape[1] - m_ph) * (1 + nk) * var[a_idx]))
                # errors in variables (P-D18): g comes from the rung's noisy samples, and its noise inflates A^T A.
                # Its expectation per pixel, for the rung's noise blurred to an effective std Be (rung px), is
                # nk var J^2 / (2 Be^2); it is taken out of A^T A for rho's weights only (the estimate solves
                # A^T r = 0 and does not depend on it). At most half of each diagonal term is taken out.
                if s["eiv"]:
                    Be2 = Bm ** 2 + s["render_filter_px"] ** 2
                    vg = nk * var[a_idx] * J ** 2 / (2 * Be2)
                else:
                    vg = np.zeros(len(a_idx))
                if s.get("plane") or m_ph:
                    # rho's weights on the data: the first row of (A^T A - noise + prior)^-1 A^T
                    Nw = N.copy()
                    fF = [float(r.shape[1])] + ([float(np.sum(offs[:, 1] ** 2)), float(np.sum(offs[:, 0] ** 2))]
                                                if s.get("plane") else [])
                    for ii, ff in enumerate(fF):
                        Nw[:, ii, ii] -= np.minimum(vg * ff, 0.5 * Nw[:, ii, ii])
                    try:
                        Ninv = np.linalg.inv(Nw)
                    except np.linalg.LinAlgError:
                        Ninv = np.full_like(Nw, np.nan)
                    w = np.einsum("nj,naj->na", Ninv[:, 0, :], A)
                else:
                    Gw = G - np.minimum(r.shape[1] * vg, 0.5 * G)
                    w = g / Gw[:, None]
            lat = 90.0 - (rowc[:, ctr] + 0.5) / H * 180.0
            fin = np.isfinite(rg) & np.isfinite(q) & np.all(np.isfinite(w), 1)
            # the brightness test (#41, under test): an offset fitted beside rho (and the plane) as a test only; the
            # rung is refused where it is significant. rho is estimated without it, so its precision is untouched,
            # and on smooth windows, where an offset and a shift are alike, the offset's own sigma is large.
            bz = np.zeros(len(a_idx))
            if s.get("offset_test_k"):
                Ab = np.concatenate([A if (s.get("plane") or m_ph) else g[..., None], -np.ones_like(g)[..., None]], -1)
                Nb = np.einsum("nai,naj->nij", Ab, Ab)
                if s.get("plane"):
                    lamb = (1 + nk) * var[a_idx] / (s["plane_prior_rel"] * np.maximum(np.abs(rg), 1e-6)) ** 2
                    Nb[:, 1, 1] += lamb
                    Nb[:, 2, 2] += lamb
                with np.errstate(invalid="ignore", divide="ignore"):
                    try:
                        Nbi = np.linalg.inv(Nb)
                    except np.linalg.LinAlgError:
                        Nbi = np.full_like(Nb, np.nan)
                    ub = np.einsum("nj,naj->na", Nbi[:, -1, :], Ab)            # the offset's weights on the residuals
                    bhat = -np.einsum("na,na->n", ub, r)
                    vb = (1 + nk) * var[a_idx] * np.einsum("na,ab,nb->n", ub, Cw, ub)
                    bz = np.abs(bhat) / np.sqrt(vb)
                out["bz"][sl][a_idx, ir] = bz
            bright = bz > s["offset_test_k"] if s.get("offset_test_k") else np.zeros(len(a_idx), bool)
            ok = fin & ~bnd & (q <= s["q_max"]) & (np.abs(lat) < s["lat_max_deg"]) & ~bright
            reason = np.where(~fin, 4, np.where(bnd, 1, np.where(q > s["q_max"], 2,
                              np.where(np.abs(lat) >= s["lat_max_deg"], 3, 7))))
            stop[a_idx[~ok]] = reason[~ok]
            active[a_idx[~ok]] = False
            acc = a_idx[ok]
            gu[acc], gv[acc] = ga[ok], gb[ok]
            out["q"][sl][acc, ir] = q[ok]                         # recorded only: each accepted rung's q
            out["q_stop"][sl][a_idx[~ok]] = q[~ok]               # and the q of the rung that stopped the track
            out["J"][sl][acc, ir] = J[ok]                        # recorded only: the centre's px per unit rho
            out["zk"][sl][acc, ir] = rg[ok]                      # recorded only: the rung's own measurement
            out["gain"][sl][acc, ir] = pa[ok]                    # recorded only: the brightness model's gain
            out["offset"][sl][acc, ir] = pb[ok] / sdT[ok]        # and offset, in units of the template's std
            if len(acc) == 0:
                continue
            # this rung's measurement: the look's noise and the template's, through the weights w
            wk = np.full((m, w.shape[1]), np.nan)
            wk[acc] = w[ok]
            zk = np.full(m, np.nan)
            zk[acc] = rg[ok]
            quad = np.einsum("na,ab,nb->n", wk[acc], Cw, wk[acc])
            vk = np.full(m, np.nan)
            vk[acc] = (1 + nk[ok]) * var[acc] * quad
            z.append(zk)
            wts.append(wk)
            vs.append(vk)
            nacc[acc] += 1
            last_m[acc] = kcm / 100.0
            # GLS over the seed (if fused) and this seed's accepted rungs; the rungs share the template's noise
            for i in acc:
                ks = [t for t in range(len(wts)) if np.isfinite(wts[t][i, 0])]
                zz = [zv[i] for zv in ([z[0]] if fuse_seed else [])] + [z[t + 1][i] for t in ks]
                M = len(zz)
                C = np.zeros((M, M))
                off = 1 if fuse_seed else 0
                if fuse_seed:
                    C[0, 0] = v0[i]
                for p, tp in enumerate(ks):
                    for q_, tq in enumerate(ks):
                        if p == q_:
                            C[p + off, p + off] = vs[tp][i]
                        else:
                            C[p + off, q_ + off] = (var[i] * wts[tp][i] @ Cw @ wts[tq][i]) if shared_template else 0.0
                out["Ck"][sl][i, :M - off, :M - off] = C[off:, off:]      # recorded only (P-D19)
                if sm_kind is not None:                                     # P-D19, proposed (off by default)
                    for p, tp in enumerate(ks):
                        if sm_q:
                            C[p + off, p + off] *= max(1.0, out["q"][sl][i, tp] ** 2)
                        if sm_kind == "px":
                            C[p + off, p + off] += (sm_par[0] / max(out["J"][sl][i, tp], 1e-9)) ** 2
                one = np.ones(M)
                try:
                    Ci1 = np.linalg.solve(C, one)
                except np.linalg.LinAlgError:
                    continue
                den = one @ Ci1
                rho[i] = (np.asarray(zz) @ Ci1) / den
                sig_noise[i] = np.sqrt(1.0 / den)
            if sm_kind is None:
                sig_tot[acc] = np.sqrt(sig_noise[acc] ** 2 + (s["model_rel"] * rho[acc]) ** 2)
            elif sm_kind == "rel":
                sig_tot[acc] = np.sqrt(sig_noise[acc] ** 2 + (sm_par[0] * rho[acc]) ** 2)
            elif sm_kind == "px":
                sig_tot[acc] = np.sqrt(sig_noise[acc] ** 2 + (sm_par[1] * rho[acc]) ** 2)
            else:
                sig_tot[acc] = np.sqrt(sig_noise[acc] ** 2 + sm_par[0] * sig_noise[acc] * np.abs(rho[acc])
                                       + (sm_par[1] * rho[acc]) ** 2)
            out["hist"][sl][acc, ir] = rho[acc]
        out["rho"][sl] = rho
        out["sigma_noise"][sl] = sig_noise
        out["sigma"][sl] = sig_tot
        out["rungs"][sl] = nacc
        out["last_m"][sl] = last_m
        out["stop"][sl] = stop
        out["coarse_grid"][sl] = coarse
        out["grad"][sl] = np.stack([gu, gv], 1) / np.maximum(np.abs(rho), 1e-12)[:, None]   # per px, relative to rho
    return out


# ===================================================================================================== evaluation
T_BAR, T_MIN = mf.D1_BAR, mf.D1_MIN                                              # T0a and T1a: D1's bars (#41)
# The sigma^-halved control: halving sigma^ must make the check fail, i.e. bring it below T0a's own bar (P-D19, Luiz,
# 2026-12-04, #41). It was D1's 80 % (mf.D1_CONTROL_HALVED) until P-D19: that bar assumes near-Gaussian errors, and on
# R3 T0's errors are heavy-tailed at every scale (sigma_model_r3_tail.txt, sigma_tail_r3.txt), so an honest sigma^
# (rms z 1.01) leaves ~81 % within 0.98 sigma^. The new bar still fails for a sigma^ inflated by less than ~1.5x on R3's
# measured distribution (an estimate; MF1's 1.5 % term made sigma^ about 2x the error).
T_CONTROL_HALVED = T_BAR
MOVED = 1.20                                                                     # T1b's control: points 20 % farther
MODEL_TERMS = (0.005, 0.0075, 0.010, 0.0125, 0.015, 0.0175, 0.020)            # P-D16's grid for the model term
MODEL_TARGET = 0.95                                                              # T0 on R3 must reach it
RUNG_BINS = {"seed only (0 rungs)": 0, "4 cm": 1, "8 cm": 2, "16 cm": 3, "32 cm": 4, "64 cm": 5}


def _truth_range(truth, j, c):
    P, idx = truth[j]
    rng = np.full(idx.shape, np.nan)
    ok = idx >= 0
    rng[ok] = np.linalg.norm(np.asarray(P)[idx[ok]] - c, axis=-1)
    return rng


def _sub(seeds, m):
    return {k: np.asarray(v)[m] for k, v in seeds.items()}


def _rows(c, R, rows, cols, rho, psi, W, keep):
    vloc, _ = mf.local_dirs(W)
    d = vloc[rows[keep], cols[keep]] @ R.T
    return {"X": c + d / rho[keep][:, None], "psi": psi[keep]}


def _calib(A, keep, s, terms=MODEL_TERMS):
    """Calibration of the features in `keep` (tracked, with a true point): overall, by sector, sigma halved, and the
    calibration the noise part would give with each model term in `terms` (reported, not a check)."""
    e = np.abs(A["rho"] - A["rt"])
    cal = e <= mf.SETTINGS["cov_z"] * A["sigma"]
    half = e <= mf.SETTINGS["cov_z"] * 0.5 * A["sigma"]
    n = int(keep.sum())
    out = {"tracked": n, "calibrated": float(cal[keep].mean()) if n else None,
           "sigma_halved": float(half[keep].mean()) if n else None, "sectors": {}, "by_model_term": {}}
    for k, (lo, hi) in sd.SECTORS.items():
        m = keep & (A["psi"] >= lo) & (A["psi"] < hi)
        out["sectors"][k] = {"tracked": int(m.sum()), "calibrated": float(cal[m].mean()) if m.any() else None}
    out["by_rungs"] = {}
    for k, nrg in RUNG_BINS.items():
        m = keep & (A["rungs"] == nrg)
        out["by_rungs"][k] = {"tracked": int(m.sum()), "calibrated": float(cal[m].mean()) if m.any() else None,
                              "by_model_term": {f"{t:g}": float((e <= 1.96 * np.sqrt(A["sigma_noise"] ** 2 + (t * A["rho"]) ** 2))[m].mean())
                                                if m.any() else None for t in terms}}
    for t in terms:
        sg = np.sqrt(A["sigma_noise"] ** 2 + (t * A["rho"]) ** 2)
        out["by_model_term"][f"{t:g}"] = {"calibrated": float((e <= 1.96 * sg)[keep].mean()) if n else None,
                                         "halved": float((e <= 0.98 * sg)[keep].mean()) if n else None}
    return out


def _report(A, keep):
    """Precision, track lengths and stops of the features in `keep`."""
    rel = np.abs(A["rho"] / A["rt"] - 1)
    rel0 = np.abs(A["rho0"] / A["rt"] - 1)
    out = {"features": int(keep.sum()), "by_rungs": {}, "stops": {}, "by_sector": {}, "by_range": {}}
    tr = keep & (A["rungs"] >= 1)
    out["tracked"] = int(tr.sum())
    out["median_rel_err_seed"] = float(np.median(rel0[tr])) if tr.any() else None
    out["median_rel_err_final"] = float(np.median(rel[tr])) if tr.any() else None
    out["median_signed_err_final"] = float(np.median((A["rho"] / A["rt"] - 1)[tr])) if tr.any() else None
    out["median_sigma_rel"] = float(np.median((A["sigma"] / A["rho"])[tr])) if tr.any() else None
    out["median_sigma_noise_rel"] = float(np.median((A["sigma_noise"] / A["rho"])[tr])) if tr.any() else None
    for k, nrg in RUNG_BINS.items():
        m = keep & (A["rungs"] == nrg)
        out["by_rungs"][k] = {"features": int(m.sum()),
                              "median_rel_err": float(np.median(rel[m])) if m.any() else None,
                              "median_sigma_rel": float(np.median((A["sigma"] / A["rho"])[m])) if m.any() else None}
    for code, why in STOP.items():
        out["stops"][why] = int((keep & (A["stop"] == code)).sum())
    for k, (lo, hi) in sd.SECTORS.items():
        m = tr & (A["psi"] >= lo) & (A["psi"] < hi)
        out["by_sector"][k] = {"tracked": int(m.sum()), "median_rel_err": float(np.median(rel[m])) if m.any() else None}
    for k, (lo, hi) in mf.RANGE_BINS.items():
        m = tr & (A["rng"] >= lo) & (A["rng"] < hi)
        out["by_range"][k] = {"tracked": int(m.sum()), "median_rel_err": float(np.median(rel[m])) if m.any() else None}
    reach = {f"{c} cm": float(np.mean(A["rungs"][keep] >= i + 1)) if keep.any() else None
             for i, c in enumerate(TRACK["rungs_cm"])}
    out["reach"] = reach
    return out


def _check_calib(name, tier, cal, ctl):
    secs = {k: v for k, v in cal["sectors"].items() if v["tracked"] >= T_MIN}
    ok = cal["tracked"] >= T_MIN and (cal["calibrated"] or 0) >= T_BAR and all(v["calibrated"] >= T_BAR for v in secs.values())
    cfail = {"sigma halved": cal["sigma_halved"] is not None and cal["sigma_halved"] < T_CONTROL_HALVED}
    for k, v in ctl.items():
        cfail[k] = not (v["tracked"] >= T_MIN and (v["calibrated"] or 0.0) >= T_BAR)
    return {"check": f"{tier} ({name}): >= {T_BAR:.0%} of the tracked features have the true rho within rho^ +/- 1.96 "
                     f"sigma^, overall and in each sector of psi with >= {T_MIN} of them",
            "ok": bool(ok), "value": {"overall": cal["calibrated"], "tracked": cal["tracked"],
                                      "sectors": {k: v["calibrated"] for k, v in secs.items()},
                                      "sectors_unverified": [k for k, v in cal["sectors"].items() if v["tracked"] < T_MIN]},
            "controls": {"sigma halved": f"overall < {T_CONTROL_HALVED:.0%}",
                         **{k: f"not >= {T_MIN} tracked features at >= {T_BAR:.0%}" for k in ctl}},
            "controls_fail": cfail, "controls_value": {"sigma halved": cal["sigma_halved"],
                                                       **{k: {"tracked": v["tracked"], "calibrated": v["calibrated"]}
                                                          for k, v in ctl.items()}}}


_CTX = {}                                   # the path a forked worker reads (set before the pool forks)


RANDOM_DRAWS = 20          # MF1c's random control (#43, P-D26): draws of the 6 px set, as many seeds as the rule keeps


def _maxf_jump(jump, h):
    return mf._maxf(np.asarray(jump, np.float64), h) > 0


def _one_reference(j, log=None):
    """One reference's seeds, tracks and rows: (tier arrays, rows, per_ref entry, cost)."""
    hi, lo, truth, s, turn, max_seeds, name, tiers = (_CTX[k] for k in ("hi", "lo", "truth", "s", "turn", "max_seeds",
                                                                         "name", "tiers"))
    det_s = _CTX.get("detector") or mf.SETTINGS_B
    mf1c = det_s.get("own_support") is not None            # MF1c (SETTINGS_C, #43): the 6 px set is tracked too
    keys = ("j", "psi", "rng", "rt", "rho0", "sig0", "rho", "sigma", "sigma_noise", "rungs", "last_m", "stop")
    tj = time.perf_counter()
    _, c, R, I, _ = hi[j]
    c, R = np.asarray(c, float), np.asarray(R, float)
    nz = mf.noise_model(np.asarray(I, float), np.asarray(lo[j][3], float), det_s)
    o = mf.detect(hi, j, nz, det_s)
    rng = _truth_range(truth, j, c)
    keep = (o["detected_zone_only"] if mf1c else o["detected"]) & (o["rho"] > 0)
    r_, c_ = np.nonzero(keep)
    if max_seeds and len(r_) > max_seeds:
        sel = np.sort(np.random.default_rng(j).choice(len(r_), max_seeds, replace=False))
        r_, c_ = r_[sel], c_[sel]
    seeds = {"rows": r_, "cols": c_, "rho0": o["rho"][r_, c_], "sig0": o["sigma"][r_, c_],
             "sig0_noise": o["sigma_noise"][r_, c_]}
    rt = 1.0 / rng[r_, c_]
    hit = np.isfinite(rt)
    psi = o["psi"][r_, c_]
    imgs = {}
    allm = np.ones(len(r_), bool)
    rule = o["detected"][r_, c_] if mf1c else allm          # the detector's seeds (MF1c: the 6 px set's that pass)
    runs = {"T1": (allm, dict(mode="real")), "T0": (hit & rule, dict(mode="oracle")),
            "T1 mirrored poses": (rule, dict(mode="real", mirror=True)),
            "T0 mirrored poses": (hit & rule, dict(mode="oracle", mirror=True))}
    if turn:
        runs["T1 no derotation"] = (rule, dict(mode="real", derot=False))
    if tiers == "T0":
        runs = {k: v for k, v in runs.items() if k.startswith("T0")}
    res, arrs = {}, {}
    for tier, (m, kw) in runs.items():
        sd_ = _sub(seeds, m)
        tr = track_reference(hi, j, nz, sd_, s=s, truth_rho=rt[m] if kw["mode"] == "oracle" else None, imgs=imgs, **kw)
        res[tier] = (m, tr)
        rec = rule[m]                                       # what the tier records: the detector's seeds (T1: of all)
        arrs[tier] = {"j": np.full(int(rec.sum()), j), "psi": psi[m][rec], "rng": rng[r_, c_][m][rec], "rt": rt[m][rec],
                      "rho0": sd_["rho0"][rec], "sig0": sd_["sig0"][rec], **{k: tr[k][rec] for k in keys[6:]}}
    W = I.shape[1]
    rows = {"seeds": _rows(c, R, r_, c_, seeds["rho0"], psi, W, rule)}
    cost = {"j": j, "seeds": int(len(r_)), "seconds": round(time.perf_counter() - tj, 1)}
    if tiers == "T0":
        t0r = res["T0"][1]
        return arrs, {}, per_ref_entry(c, R, truth[j][1]), cost, (
            f"[stage16] {name} reference {j}: {len(r_)} seeds, T0 tracked {int((t0r['rungs'] >= 1).sum())}, reached 32 cm "
            f"{int((t0r['rungs'] >= 4).sum())} ({cost['seconds']:.0f} s)")
    for tier in ("T1", "T1 mirrored poses"):
        m, tr = res[tier]
        rows[tier] = _rows(c, R, r_[m], c_[m], tr["rho"], psi[m], W, (tr["rungs"] >= 1) & (tr["rho"] > 0) & rule[m])
    rows["T1 moved 20 %"] = {"X": c + MOVED * (rows["T1"]["X"] - c), "psi": rows["T1"]["psi"]}
    m, tr = res["T1"]
    rows["track-confirmed"] = _rows(c, R, r_[m], c_[m], tr["rho"], psi[m], W,
                                    (tr["last_m"] >= s["track_confirm_m"] - 1e-9) & (tr["rho"] > 0) & rule[m])
    if mf1c:                                                # reported beside the rule, and the random control's rows
        ok_t = (tr["rungs"] >= 1) & (tr["rho"] > 0)
        z12 = (_maxf_jump(o["jump"], mf.SETTINGS_B["edge_zone_px"]))[r_, c_]
        rows["T1, zone 6 px (no support test)"] = _rows(c, R, r_, c_, tr["rho"], psi, W, ok_t)
        rows["T1, support tested inside the 12 px zone only"] = _rows(c, R, r_, c_, tr["rho"], psi, W,
                                                                      ok_t & (rule | ~z12))
        n_rule = int(rule.sum())
        for d in range(RANDOM_DRAWS):
            pick = np.zeros(len(r_), bool)
            pick[np.random.default_rng([43, d, j]).choice(len(r_), n_rule, replace=False)] = True
            rows[f"T1 random {d}"] = _rows(c, R, r_, c_, tr["rho"], psi, W, ok_t & pick)
    cost = {"j": j, "seeds": int(len(r_)), "seconds": round(time.perf_counter() - tj, 1)}
    t1 = res["T1"][1]
    msg = (f"[stage16] {name} reference {j}: {len(r_)} seeds, T1 tracked {int((t1['rungs'] >= 1).sum())}, "
           f"reached 32 cm {int((t1['rungs'] >= 4).sum())} ({cost['seconds']:.0f} s)")
    return arrs, rows, per_ref_entry(c, R, truth[j][1]), cost, msg


def evaluate_path(name, hi, lo, truth, refs, fan, s=TRACK, turn=False, n_rows=None, max_seeds=None, workers=1,
                  tiers="all", log=print, detector=None):
    """MF2 on one path: at each reference MF1b's seeds, T0 (the oracle) and T1 (the tracker) with their controls;
    then T0a, T1a and T1b (S2's error gate on the confirmed model), and what is reported beside them (#41).
    workers > 1: the references in forked processes (the same numbers; the order of the references is kept).
    tiers "T0": the oracle and its control only, no checks: the run on R3 that sets the model term (P-D16)."""
    t0 = time.perf_counter()
    keys = ("j", "psi", "rng", "rt", "rho0", "sig0", "rho", "sigma", "sigma_noise", "rungs", "last_m", "stop")
    tiers_ = ["T0", "T1", "T0 mirrored poses", "T1 mirrored poses"] + (["T1 no derotation"] if turn else [])
    if tiers == "T0":
        tiers_ = [t for t in tiers_ if t.startswith("T0")]
    acc = {t: {k: [] for k in keys} for t in tiers_}
    rows = {t: {} for t in ("seeds", "T1", "T1 mirrored poses", "T1 moved 20 %", "track-confirmed")}
    per_ref, cost = {}, []
    _CTX.clear()
    _CTX.update(hi=hi, lo=lo, truth=truth, s=s, turn=turn, max_seeds=max_seeds, name=name, tiers=tiers,
                detector=detector)
    mf1c = detector is not None and detector.get("own_support") is not None
    if workers and workers > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as ex:
            results = list(ex.map(_one_reference, refs))
    else:
        results = map(_one_reference, refs)
    for j, (arrs, rw, pr, cs, msg) in zip(refs, results):
        for tier, a in arrs.items():
            for k in keys:
                acc[tier][k].append(a[k])
        for k, v in rw.items():
            rows.setdefault(k, {})[j] = v
        per_ref[j] = pr
        cost.append(cs)
        log(msg)
    A = {t: {k: np.concatenate(v) if v else np.zeros(0) for k, v in a.items()} for t, a in acc.items()}
    out = {"references": list(refs), "max_seeds": max_seeds, "workers": workers, "tiers": tiers, "cost": cost,
           "report": {}, "calibration": {}, "checks": []}
    for tier in tiers_:
        a = A[tier]
        has = np.isfinite(a["rt"])
        out["report"][tier] = _report(a, has)
        out["calibration"][tier] = _calib(a, has & (a["rungs"] >= 1) & np.isfinite(a["rho"]), s)
    if tiers == "T0":                                   # P-D16: the run that sets the model term judges nothing
        out["seconds"] = round(time.perf_counter() - t0, 1)
        return out
    for tier in ("T0", "T1"):
        ctl = {k.split(" ", 1)[1]: out["calibration"][k] for k in tiers_ if k.startswith(tier + " ")}
        out["checks"].append(_check_calib(name, tier + "a", out["calibration"][tier], ctl))
    # T1b: S2's error gate on the confirmed model (stage 9's fusion and metric), and the models reported beside it
    pos = cf.positions(hi, refs)
    surf = st.surface_band(per_ref, truth, hi, None)
    models = {}
    extra = {"N": n_rows} if n_rows else {}
    rand = {k: rows.pop(k) for k in [k for k in rows if k.startswith("T1 random ")]}
    for label, row in {**rows, **extra}.items():
        r, _ = cf.models(row, per_ref, truth, fan, surf, None, hi, pos, SECTORS_B)
        models[label] = {"all": r["all"], "spans": {sp: {"model": e["model"], "gate": e["gate"]["result"],
                                                          "gate_parts": e["gate"]["parts"]}
                                                     for sp, e in r["spans"].items()}}
    out["models"] = models
    g = lambda k: models[k]["spans"]["0.5"]
    out["checks"].append({
        "check": f"T1b ({name}): S2's error gate on the tracker's confirmed model (references 0.5 m apart): >= "
                 f"{sd.GATE_RIGHT:.1%} of its cells right, overall and in each of {SECTORS_B} with >= {sd.GATE_MIN_CELLS}",
        "ok": g("T1")["gate"] == "pass",
        "value": {"cells": g("T1")["model"]["cells"], "right": g("T1")["model"]["right"], "gate": g("T1")["gate"],
                  "parts": g("T1")["gate_parts"]},
        "controls": {"mirrored poses": "the gate does not pass", "moved 20 %": "the gate does not pass"},
        "controls_fail": {"mirrored poses": g("T1 mirrored poses")["gate"] != "pass",
                          "moved 20 %": g("T1 moved 20 %")["gate"] != "pass"},
        "controls_value": {"mirrored poses": {"cells": g("T1 mirrored poses")["model"]["cells"],
                                              "right": g("T1 mirrored poses")["model"]["right"],
                                              "gate": g("T1 mirrored poses")["gate"]},
                           "moved 20 %": {"cells": g("T1 moved 20 %")["model"]["cells"],
                                          "right": g("T1 moved 20 %")["model"]["right"], "gate": g("T1 moved 20 %")["gate"]}}})
    if mf1c:
        _random_control(out, name, rows, rand, per_ref, truth, fan, hi, pos, g)
    out["seconds"] = round(time.perf_counter() - t0, 1)
    return out


def _random_control(out, name, rows, rand, per_ref, truth, fan, hi, pos, g):
    """MF1c's T1b controls (#43, P-D26): the 6 px set's T1 thinned at random to as many seeds as the rule keeps
    (RANDOM_DRAWS draws, per reference). Where the 6 px set alone fails the gate, no draw may pass it and every draw's
    share right must stay below the rule's; where it passes alone, the control does not apply (said in the record).
    The draws are fused with cf.model_gate (the vectorised fusion); a check that it equals cf.models on the rule's T1."""
    chk = out["checks"][-1]
    fast = cf.model_gate(rows["T1"], per_ref, truth, fan, hi, pos, SECTORS_B)
    slow = g("T1")
    same = (fast["cells"] == slow["model"]["cells"] and fast["gate"] == slow["gate"]
            and (fast["right"] is None or abs(fast["right"] - slow["model"]["right"]) < 1e-12))
    moved = cf.model_gate(rows["T1 moved 20 %"], per_ref, truth, fan, hi, pos, SECTORS_B)
    out["checks"].append({
        "check": f"MF1c's random control ({name}): its fusion (cf.model_gate) equals cf.models on the rule's T1 model",
        "ok": bool(same), "value": {"fast": fast, "models": {"cells": slow["model"]["cells"],
                                                             "right": slow["model"]["right"], "gate": slow["gate"]}},
        "controls": {"moved 20 %": "a different row gives a different model"},
        "controls_fail": {"moved 20 %": moved["cells"] != fast["cells"] or moved["right"] != fast["right"]},
        "controls_value": {"moved 20 %": moved}})
    draws = [cf.model_gate(rand[k], per_ref, truth, fan, hi, pos, SECTORS_B) for k in sorted(rand, key=lambda x:
                                                                                              int(x.split()[-1]))]
    six = g("T1, zone 6 px (no support test)")
    rule_right = slow["model"]["right"]
    applies = six["gate"] != "pass"
    rights = [d["right"] for d in draws if d["right"] is not None]
    val = {"draws": len(draws), "passing": int(sum(d["gate"] == "pass" for d in draws)),
           "right_mean": float(np.mean(rights)) if rights else None,
           "right_max": float(np.max(rights)) if rights else None,
           "each": draws, "six_px_alone": {"cells": six["model"]["cells"], "right": six["model"]["right"],
                                           "gate": six["gate"]}}
    if applies:
        chk["controls"]["random from the 6 px set"] = ("no draw passes the gate, and every draw's share right stays "
                                                       "below the rule's")
        chk["controls_fail"]["random from the 6 px set"] = bool(val["passing"] == 0 and rule_right is not None
                                                                 and val["right_max"] is not None
                                                                 and val["right_max"] < rule_right)
        chk["controls_value"]["random from the 6 px set"] = val
    else:
        chk["controls_not_applicable"] = {"random from the 6 px set": "the 6 px set passes the gate alone"}
        chk["controls_value"]["random from the 6 px set"] = val


# ===================================================================================================== unit tests
V1_TOL, V2_BAR = 0.10, 0.95
V4_SHEEN, V4_BAR = 0.15, 0.95                 # V4: the sheen's amplitude (the image: mean ~0.5, std ~0.17), the bar


SHEEN_LIGHT = np.array([2.45, 0.6, 0.6])      # V4's sheen: a bright point just off the room's +X wall
SHEEN_P = 4.0                                 # its lobe, ~32 deg wide at half height (a rough gloss under a large window)


def _sheen(room, k, amp):
    """A view-dependent sheen on the room's look k: amp max(0, r . l)^SHEEN_P, r the view ray reflected about the
    surface's normal, l toward SHEEN_LIGHT; at the pixels' centre rays. Also returns each pixel's plane (-1: none).
    As docs/runs/dm-issue-41/photometric_sandbox.py."""
    from motion import flow_fixtures as fx
    c, R = room.pose(k)
    vloc, _ = mf.local_dirs(room.W)
    d = (vloc @ R.T).reshape(-1, 3)
    rng, pid, _ = fx._hit(room.planes, c, d)
    ok = np.isfinite(rng) & (pid >= 0)
    nrm = np.array([p["n"] for p in room.planes])[np.maximum(pid, 0)]
    nrm = np.where((np.sum(nrm * d, 1) > 0)[:, None], -nrm, nrm)
    X = c + d * np.where(ok, rng, 0.0)[:, None]
    r = d - 2 * np.sum(d * nrm, 1)[:, None] * nrm
    l = SHEEN_LIGHT - X
    l /= np.linalg.norm(l, axis=1, keepdims=True)
    val = amp * np.clip(np.sum(r * l, 1), 0, None) ** SHEEN_P
    return np.where(ok, val, 0.0).reshape(room.W // 2, room.W), pid.reshape(room.W // 2, room.W)


def _room_imgs(room, sig, seed, sheen=0.0):
    """room's clean looks (plus a sheen of amplitude `sheen`) plus fresh noise of std sig, drawn once per look per seed
    (a dict-like of looks)."""
    class _L:
        def __init__(self):
            self.cache = {}

        def __len__(self):
            return len(room)

        def __getitem__(self, k):
            if k not in self.cache:
                img = room.clean(k)
                if sheen:
                    img = img + _sheen(room, k, sheen)[0]
                if sig:
                    img = img + np.random.default_rng(seed * 100003 + k).normal(scale=sig, size=img.shape)
                self.cache[k] = img
            c, R = room.pose(k)
            return (room.step * k, c, R, self.cache[k], None)
    return _L()


def selftest_mf2(cache=None, j=50, n_feat=400, draws=30, s=TRACK, log=print):
    """V1 and V2 (Chat sandbox), on the band-limited room of MF1's unit tests (planes' f_hi 3 /m, ss 4).
    V1: the GLS's sigma^ (noise part), with the template's noise shared by the rungs, against Monte Carlo: over `draws`
        independent noise draws, the spread of rho^ about each feature's mean, in units of its sigma^, has an rms
        within +/-10 % of 1. Rungs 4-8 cm, 1 cm apart, so the rungs are alike and the sharing matters; the seed is not
        fused. Control: the covariance without the sharing (must fall outside +/-10 %).
    V2: the measurement model without noise: the oracle on clean images; >= 95 % of the tracked features within
        +/- 1.96 x the model term (1.5 %) of the truth. Control: the mirrored poses (must fall below 95 %).
    V3 (with scale_blur): as V1 on rungs 16-64 cm, over the windows whose scale at 64 cm departs by more than 20 %,
        where the rung's noise differs most from the template's. Control: the rung's noise taken as the template's.
    V4 (with a brightness model): the room with a view-dependent sheen (_sheen, amplitude 0.15) added to every look;
        T0 on 2,000 of MF1b's seeds: >= 95 % of the tracked features within 1.96 x sqrt(sigma_noise^2 + (1 % rho)^2).
        Control: no brightness model (must fall below 95 %).
    Returns (name, ok, value, control, control fails, control value) per check, as the other selftests."""
    from . import straight as st
    out = []
    room = mf.RoomLooks("line", K=130, cache=cache, noise=False, f_hi=3.0, ss=4)     # K: the 64 cm rung exists
    sig = st.DRY_NOISE["1024"]
    c, R = room.pose(j)
    rng = _truth_range({j: room.truth(j)}, j, c)
    hi0, lo0 = _room_imgs(room, sig, 1), _room_imgs(room, sig * np.sqrt(8), 2)
    nz = mf.noise_model(np.asarray(hi0[j][3], float), np.asarray(lo0[j][3], float), mf.SETTINGS_B)
    o = mf.detect(hi0, j, nz, mf.SETTINGS_B)
    det = o["detected"] & (o["rho"] > 0) & np.isfinite(rng)
    r_, c_ = np.nonzero(det)
    sel = np.sort(np.random.default_rng(0).choice(len(r_), min(n_feat, len(r_)), replace=False))
    r_, c_ = r_[sel], c_[sel]
    rt = 1.0 / rng[r_, c_]
    seeds = {"rows": r_, "cols": c_, "rho0": rt, "sig0": 0.02 * rt, "sig0_noise": 0.02 * rt}
    # V1
    s1 = dict(s, rungs_cm=[4, 5, 6, 7, 8])
    est = {True: [], False: []}
    sgs = {True: [], False: []}
    full = np.ones(len(r_), bool)
    for d in range(draws):
        L = _room_imgs(room, sig, 10 + d)
        imgs = {}
        for shared in (True, False):
            tr = track_reference(L, j, nz, seeds, s=s1, mode="oracle", truth_rho=rt, fuse_seed=False, imgs=imgs,
                                 shared_template=shared)
            est[shared].append(tr["rho"])
            sgs[shared].append(tr["sigma_noise"])
            full &= tr["rungs"] == len(s1["rungs_cm"])
    zrms = {}
    for shared in (True, False):
        E, S = np.array(est[shared])[:, full], np.array(sgs[shared])[:, full]
        dev = (E - E.mean(0)) * np.sqrt(draws / (draws - 1))
        zrms[shared] = float(np.sqrt(np.mean((dev / S) ** 2)))
    ok = abs(zrms[True] - 1) <= V1_TOL
    out.append(("V1: the GLS's sigma^ with the template's noise shared, against Monte Carlo (rms of z within 1 +/- 10 %)",
                ok, {"rms_z": round(zrms[True], 3), "features": int(full.sum()), "draws": draws},
                "the covariance without the sharing", abs(zrms[False] - 1) > V1_TOL, round(zrms[False], 3)))
    log(f"[mtrack-selftest] V1: rms z {zrms[True]:.3f} (without the sharing {zrms[False]:.3f}) over {int(full.sum())} "
        f"features x {draws} draws")
    # V2
    clean = _room_imgs(room, 0.0, 0)
    res = {}
    for label, kw in (("oracle", {}), ("mirrored poses", {"mirror": True})):
        tr = track_reference(clean, j, nz, seeds, s=s, mode="oracle", truth_rho=rt, **kw)
        m = (tr["rungs"] >= 1) & np.isfinite(tr["rho"])
        e = np.abs(tr["rho"] / rt - 1)
        res[label] = {"tracked": int(m.sum()),
                      "within": float(np.mean(e[m] <= 1.96 * s["model_rel"])) if m.any() else 0.0,
                      "median": float(np.median(e[m])) if m.any() else None,
                      "p68": float(np.percentile(e[m], 68)) if m.any() else None,
                      "p95": float(np.percentile(e[m], 95)) if m.any() else None,
                      "reach": [float(np.mean(tr["rungs"] >= k)) for k in range(1, len(s["rungs_cm"]) + 1)]}
    ok = res["oracle"]["tracked"] >= 100 and res["oracle"]["within"] >= V2_BAR
    cm = res["mirrored poses"]
    out.append((f"V2: the oracle without noise: >= {V2_BAR:.0%} of tracked features within 1.96 x {s['model_rel']:.1%}",
                ok, res["oracle"], "the mirrored poses", not (cm["tracked"] >= 100 and cm["within"] >= V2_BAR),
                {"tracked": cm["tracked"], "within": cm["within"]}))
    log(f"[mtrack-selftest] V2: {res['oracle']}")
    # V3
    if s.get("scale_blur"):
        s3 = dict(s, rungs_cm=[16, 32, 64])
        zz = {}
        for rn in ("scaled", "template"):
            E, S, full, sc = [], [], np.ones(len(r_), bool), None
            for d in range(draws // 2 + 5):
                L = _room_imgs(room, sig, 10 + d)
                tr = track_reference(L, j, nz, seeds, s=dict(s3, rung_noise=rn), mode="oracle", truth_rho=rt,
                                     fuse_seed=False)
                E.append(tr["rho"]); S.append(tr["sigma_noise"])
                full &= tr["rungs"] == len(s3["rungs_cm"])
                sc = tr["scale"][:, -1]
            nd = len(E)
            far = full & (np.abs(np.log(np.where(np.isfinite(sc), sc, 1.0))) > 0.2)
            E, S = np.array(E)[:, far], np.array(S)[:, far]
            dev = (E - E.mean(0)) * np.sqrt(nd / (nd - 1))
            zz[rn] = (float(np.sqrt(np.mean((dev / S) ** 2))) if far.sum() else float("nan"), int(far.sum()), nd)
        ok = zz["scaled"][1] >= 50 and abs(zz["scaled"][0] - 1) <= V1_TOL
        out.append(("V3: with the rung's blur matched to the scale, sigma^ against Monte Carlo on the windows whose scale "
                    "at 64 cm departs by > 20 % (rungs 16-64 cm; rms of z within 1 +/- 10 %)", ok,
                    {"rms_z": round(zz["scaled"][0], 3), "windows": zz["scaled"][1], "draws": zz["scaled"][2]},
                    "the rung's noise taken as the template's", abs(zz["template"][0] - 1) > V1_TOL,
                    round(zz["template"][0], 3)))
        log(f"[mtrack-selftest] V3: rms z {zz['scaled'][0]:.3f} over {zz['scaled'][1]} windows (control "
            f"{zz['template'][0]:.3f})")
    # V4
    if s.get("photometric", "none") != "none":
        hs, ls = _room_imgs(room, sig, 1, sheen=V4_SHEEN), _room_imgs(room, sig * np.sqrt(8), 2, sheen=V4_SHEEN)
        nzs = mf.noise_model(np.asarray(hs[j][3], float), np.asarray(ls[j][3], float), mf.SETTINGS_B)
        os_ = mf.detect(hs, j, nzs, mf.SETTINGS_B)
        dets = os_["detected"] & (os_["rho"] > 0) & np.isfinite(rng)
        rs, cs = np.nonzero(dets)
        sel = np.sort(np.random.default_rng(0).choice(len(rs), min(2000, len(rs)), replace=False))
        rs, cs = rs[sel], cs[sel]
        rts = 1.0 / rng[rs, cs]
        sds = {"rows": rs, "cols": cs, "rho0": os_["rho"][rs, cs], "sig0": os_["sigma"][rs, cs],
               "sig0_noise": os_["sigma_noise"][rs, cs]}
        cal4 = {}
        for model in (s["photometric"], "none"):
            tr = track_reference(hs, j, nzs, sds, s=dict(s, photometric=model), mode="oracle", truth_rho=rts)
            m = (tr["rungs"] >= 1) & np.isfinite(tr["rho"])
            sg = np.sqrt(tr["sigma_noise"] ** 2 + (0.01 * tr["rho"]) ** 2)
            cal4[model] = (float(np.mean((np.abs(tr["rho"] - rts) <= 1.96 * sg)[m])) if m.any() else 0.0, int(m.sum()))
        a4, b4 = cal4[s["photometric"]], cal4["none"]
        out.append((f"V4: under a view-dependent sheen ({V4_SHEEN:g}), the brightness model keeps T0 calibrated: >= "
                    f"{V4_BAR:.0%} of tracked features within 1.96 x sqrt(sigma_noise^2 + (1 % rho)^2)",
                    a4[1] >= 500 and a4[0] >= V4_BAR, {"calibrated": round(a4[0], 3), "tracked": a4[1]},
                    "no brightness model", not (b4[1] >= 500 and b4[0] >= V4_BAR),
                    {"calibrated": round(b4[0], 3), "tracked": b4[1]}))
        log(f"[mtrack-selftest] V4: calibrated {a4[0]:.3f} over {a4[1]} (without the brightness model {b4[0]:.3f})")
    return out


def select_model_term(paths_out, names):
    """P-D16: the smallest term in MODEL_TERMS at which T0's tracked features on the named paths (pooled) reach
    MODEL_TARGET calibration. Returns the record; "selected" is None when no term in the grid reaches it."""
    pooled = {}
    n = sum(paths_out[p]["calibration"]["T0"]["tracked"] for p in names)
    for t in MODEL_TERMS:
        k = f"{t:g}"
        pooled[k] = (sum(paths_out[p]["calibration"]["T0"]["tracked"] *
                         (paths_out[p]["calibration"]["T0"]["by_model_term"][k]["calibrated"] or 0.0) for p in names) / n
                     if n else None)
    sel = next((t for t in MODEL_TERMS if pooled[f"{t:g}"] is not None and pooled[f"{t:g}"] >= MODEL_TARGET), None)
    return {"rule": f"the smallest of {[f'{t:.2%}' for t in MODEL_TERMS]} at which T0's tracked features on "
                    f"{names} (pooled) reach {MODEL_TARGET:.0%} calibration (P-D16)",
            "paths": list(names), "tracked": int(n), "calibrated_by_term": pooled, "selected": sel}
