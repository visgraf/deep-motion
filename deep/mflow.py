"""Stage 15 (#38): Moebius Flow. MF0, the motion field on the Riemann sphere (checks F1-F5); MF1, the detector and
initializer (P-D11, Luiz, 2026-11-30, in Chat: the flow detects and initializes, tracks do the estimating). numpy only.

MF0. Stereographic coordinate z = (x1 + i x2) / (1 + x3) of a unit direction with coordinates (x1, x2, x3) in a
right-handed frame (e1, e2, f), f the heading: the focus of expansion at 0, its opposite at infinity
(deep/moebius.py's `stereo` uses e1 = right, e2 = down; with e1 = left, e2 = up, as here, z = -z_moebius).

- Any rigid motion. A head with angular velocity a and velocity v (both in the frame) sees a static point at inverse
  range rho move by
      dz/dt = -1/2 [ rho P_v(z) - i P_a(z) ],   P_w(z) = w_c - 2 w3 z - conj(w_c) z^2,  w_c = w1 + i w2.
  Both terms are holomorphic quadratics, i.e. sl(2, C) generators: P_v the boost along v (hyperbolic, fixed points at
  the focus of expansion and its opposite), i P_a the rotation (elliptic). Each depth sees its own infinitesimal Moebius
  map; depth is one real coordinate on a known line of generators, at every instant, on any path (F1).
- A planar path, head locked to the tangent, frame (left, up, forward), per unit arc length:
      dz/ds = rho z - (kappa(s) / 2) (1 + z^2),   generator 1/2 [[rho, -kappa], [kappa, -rho]] in sl(2, R).
  The path enters only through its curvature (F2). det = (kappa^2 - rho^2) / 4: hyperbolic for r < R, elliptic for
  r > R; the fixed points are the eye-level circle through the eye and the turn centre (r = R sin psi) and the
  vertical turn axis (F3).
- Moebius fields are exactly the holomorphic ones, so d/dzbar removes every rotation and leaves the depth gradient:
  d(dz/dt)/dzbar = -1/2 (d rho/dzbar) P_v(z) (F4).
- On a line, a 3-D edge parallel to the path lies in an epipolar plane for the whole path; on an arc it does not
  (F5). In the plane of motion it stays blind on any planar path.

MF1. The detector and initializer (declared on #38 before data). For a reference look j of a panorama run:
- Derotate: looks j +/- p (p = 1, 2 cm) are resampled at the reference's pixel directions with their own rotation
  undone exactly (a Moebius map; on a planar path a column shift; on a line the identity). All images first blurred
  by a Gaussian of BLUR_PX (deep/match.py's _gauss).
- The change: D_p = I~(j+p) - I~(j-p), antisymmetric, so the reference's noise, the even-order terms (curvature of
  the image, second order in rho t) and the interpolation's smoothing cancel to first order.
- The model: D_p ~ -rho g_p, g_p = grad(Ibar) . (J(j+p) - J(j-p)), J the pixel displacement per unit inverse range
  (the hyperbolic generator about each baseline), Ibar the mean of the reference and its derotated neighbours
  (5-point derivative). Least squares over a (2 WIN_HALF + 1)^2 window: rho^ = -S / G.
- Two rungs: p = 1 always; p = 2 where rung 1's estimate predicts at most LIN_PX at 2 cm.
- The noise is measured (S2): the reference's second render gives the blurred noise's local variance and its spatial
  correlation; sigma^ = sqrt(Var S) / G with Var S = 2 sigma_b^2 sum_p sum_ab rho_c(b - a) g_p(a) g_p(b).
- Consistency: q = rms residual over the noise's rms, q <= Q_MAX.
- Detected: rho^ / sigma^ >= Z_DET (a significant parallax change), q <= Q_MAX, and capture: the 95 % interval
  predicts the position CAPTURE_M ahead within CAPTURE_PX; on S2's ray set (psi 1-179 deg, |lat| < 70 deg).
- D1 (gated): >= 90 % of the detected features have the true rho within rho^ +/- 1.96 sigma^, overall and in each
  sector of psi with >= 1,000 of them. Controls: sigma^ halved (overall < 80 %); the mirrored path's poses and, on the
  turn, no derotation (neither may give >= 1,000 features at >= 90 %).
- Reported: the yield and the seeds' accuracy by S2's classes, and the overlap with the frozen N (#26, 0.5 px).
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np

from . import match as mt
from . import primitives as pr
from . import standard as sd

# ------------------------------------------------------------------------------------------------- MF1's settings
SETTINGS = {
    "blur_px": 1.5,            # Gaussian pre-blur: at 1.0 px the 5-point derivative reads mid frequencies low and
                               # rho^ was 1 % high on the noise-free room (+0.05 % at 1.5 px; Chat sandbox, U2)
    "win_half": 2,             # 5 x 5 least-squares window (A1's)
    "pairs_cm": [1, 2],        # the looks at +/-1 and +/-2 cm (antisymmetric pairs)
    "lin_px": 1.5,             # rung 2 only where rung 1 predicts at most this displacement at 2 cm
    "iters": 2,                # Gauss-Newton: the neighbours re-sampled at each pixel's predicted position for the
                               # current rho^ (exact projection), the residual re-estimated (amended on #38 after the
                               # dry run: the linear estimate read rho 2-4.5 % low as the displacement grew)
    "model_rel": 0.015,        # sigma^'s model term, a share of rho^: the error the sensor's noise does not explain
                               # (the window's averaging of rho, the texture's deformation). Amended on #38 after the
                               # dry run: the noise-free seeds' median |error| was 0.9 % (band-limited room) and 1.15 %
                               # (the fixtures' room), i.e. sigma ~1.3-1.7 % (Chat sandbox); D1 tests it on the Classroom
    "z_det": 3.0,              # detection: rho^ / sigma^ >= 3
    "q_max": 1.5,              # consistency: residual rms / noise rms
    "capture_m": 0.04,         # capture: the next rung of a doubling tracker (4 cm)
    "capture_px": 1.0,
    "cov_z": 1.96,             # D1's 95 % interval
    "noise_box": 15,           # local noise variance: box mean over 15 x 15
    "corr_half": 8,            # noise correlation measured for |dr|, |dc| <= 8 (the window's offsets and the
                               # 5-point derivative's, for the gradient noise)
    "spp_ratio": 8.0,          # 1024 / 128 (the second render's noise ratio)
    "psi_deg": [1.0, 179.0], "lat_max_deg": 70.0,      # S2's default ray set
}
D1_BAR, D1_CONTROL_HALVED, D1_MIN = 0.90, 0.80, 1000

# MF1b (#39; P-D13, Luiz, 2026-11-30, in Chat): MF1 frozen as above, plus S2's ray set narrowed to psi 15-165 deg (the
# heading cones failed D1 on their own, #38) and an edge zone taken from the flow itself, against foreground fattening
# (the footprint of blur, derivative and window, ~+/-6 px, straddles occluding contours: #38's diagnosis). A jump is a
# pair of detected features within a (2 edge_jump_half + 1)^2 window whose bounds rho^ -/+ edge_bound_z sigma^ differ
# by more than edge_ratio (stage 9's 1.10); features within edge_zone_px of a jump (twice the footprint) are rejected.
# A smoothly slanted surface changes rho by a few % over 9 px and is not a jump; the 25-px zone is not the test.
SETTINGS_B = dict(SETTINGS, psi_deg=[15.0, 165.0], edge_zone=True, edge_jump_half=4, edge_ratio=1.10,
                  edge_bound_z=2.0, edge_zone_px=12)
# MF1c (#43; P-D25, P-D26, Luiz, 2026-12-05, in Chat; under validation): MF1b with its zone grown 6 px instead of 12, and
# each feature outside it tested for its own support: the share of the gradient energy in its 9 x 9 (the reference look
# blurred at 0.7 px, the 5-point gradient) that lies in its own 3 x 3 must be >= 0.04. A window whose texture comes
# from beyond a depth edge has little of its own (#43's sandbox, window_screen_walls.txt); the 6 px zone removes the
# edge band itself, where a nearer surface's texture lies inside the feature's own 3 x 3. A feature whose 9 x 9 holds a
# pixel with no image (no-hit rays) has no support. As tested on R3 (own_support_r3.txt, 6 px + S).
SETTINGS_C = dict(SETTINGS_B, edge_zone_px=6, own_support=0.04, support_blur_px=0.7, support_own_half=1,
                  support_around_half=4)


def own_support(I, s=SETTINGS_C):
    """Own support at every pixel of the look I (H, W): sum over the 3 x 3 of |grad B|^2 over the sum over the 9 x 9,
    B = I blurred at support_blur_px; nan where the 9 x 9 holds a pixel with no image."""
    B = mt._gauss(np.asarray(I, np.float64), s["support_blur_px"])
    gr, gc = _grad5(B)
    E = gr * gr + gc * gc
    with np.errstate(invalid="ignore", divide="ignore"):
        return _box(E, s["support_own_half"]) / _box(E, s["support_around_half"])
E1_FACTOR = 2.0


# ===================================================================================================== MF0
def to_z(p):
    """z of unit directions p (N, 3) given in a frame (e1, e2, f)."""
    return (p[..., 0] + 1j * p[..., 1]) / (1 + p[..., 2])


def P_w(w, z):
    wc = w[0] + 1j * w[1]
    return wc - 2 * w[2] * z - np.conj(wc) * z ** 2


def field(z, rho, a, v):
    """dz/dt for a head with angular velocity a and velocity v (frame coordinates), points at inverse range rho."""
    return -0.5 * (rho * P_w(v, z) - 1j * P_w(a, z))


def planar_field(z, rho, kappa):
    """dz/ds, frame (left, up, forward), head locked to the tangent of a planar path of curvature kappa (> 0: left)."""
    return rho * z - 0.5 * kappa * (1 + z * z)


def generator(rho, kappa):
    return 0.5 * np.array([[rho, -kappa], [kappa, -rho]])


def _hat(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])


def _lfu(W, c, Rh):
    """Unit directions and ranges of world points W in the head (c, Rh) as (left, up, forward)."""
    loc = (W - c) @ Rh                                   # head coordinates [right, up, back]
    fr = np.stack([-loc[:, 0], loc[:, 1], -loc[:, 2]], 1)
    rr = np.linalg.norm(fr, axis=1)
    return fr / rr[:, None], rr


def selftest_mf0(seed=7):
    """(name, ok, value, control, control fails, control value) for F1-F5."""
    rng = np.random.default_rng(seed)
    out = []
    h = 1e-6
    # F1: any rigid motion
    worst, ctl = 0.0, []
    for _ in range(50):
        a, v = rng.normal(size=3), rng.normal(size=3)
        X = rng.normal(size=(400, 3)) * 3
        r = np.linalg.norm(X, axis=1)
        X = X[(r > 0.3) & (r < 50)]
        r = np.linalg.norm(X, axis=1)
        rho = 1 / r
        Rm = np.eye(3) + h * _hat(a) + 0.5 * h * h * _hat(a) @ _hat(a)
        X1 = (X - h * v) @ Rm
        z0, z1 = to_z(X / r[:, None]), to_z(X1 / np.linalg.norm(X1, axis=1)[:, None])
        keep = np.abs(z0) < 20
        fd = ((z1 - z0) / h)[keep]
        m = field(z0, rho, a, v)[keep]
        worst = max(worst, float(np.max(np.abs(fd - m) / (1 + np.abs(m)))))
        mc = field(z0, np.median(rho), a, v)[keep]
        ctl.append(float(np.median(np.abs(fd - mc) / (1 + np.abs(mc)))))
    out.append(("F1 any rigid motion: dz/dt = -1/2 [rho P_v - i P_a] (finite differences, rel 1e-4)", worst <= 1e-4,
                worst, "one range for every point (median rel >= 1e-3)", min(ctl) >= 1e-3, min(ctl)))
    # F2: planar path, head on the tangent, against deep.primitives' arc poses; and F1's form agrees
    worst, ctl, gen = 0.0, [], 0.0
    for R in (0.5, 1.0, 1.6, 4.0):
        pc = pr.Piece("arc", 2.0, 1.0 / R)
        s0 = rng.uniform(0, 1)
        c0, R0, _, _ = pc.pose((0.0, 0.0), np.pi / 2, 1.6, s0)
        c1, R1, _, _ = pc.pose((0.0, 0.0), np.pi / 2, 1.6, s0 + h)
        W = c0 + rng.normal(size=(2000, 3)) * 2.5
        d0, r0 = _lfu(W, c0, R0)
        d1, _ = _lfu(W, c1, R1)
        ok = (r0 > 0.3) & (d0[:, 2] > -0.95)
        z0, z1, rho, k = to_z(d0[ok]), to_z(d1[ok]), 1 / r0[ok], 1.0 / R
        fd = (z1 - z0) / h
        m = planar_field(z0, rho, k)
        worst = max(worst, float(np.max(np.abs(fd - m) / (1 + np.abs(m)))))
        mc = planar_field(z0, rho, -k)
        ctl.append(float(np.median(np.abs(fd - mc) / (1 + np.abs(mc)))))
        gen = max(gen, float(np.max(np.abs(field(z0, rho, np.array([0, k, 0.0]), np.array([0, 0, 1.0])) - m))))
    out.append(("F2 planar path: dz/ds = rho z - (kappa/2)(1 + z^2) against the arc poses (rel 1e-4); F1's form "
                "agrees (1e-12)", worst <= 1e-4 and gen <= 1e-12, {"rel": worst, "f1_form": gen},
                "the turn's sign flipped (median rel >= 0.05)", min(ctl) >= 0.05, min(ctl)))
    # F3: the zero-flow set of an arc = the eye-level circle through eye and turn centre U the vertical turn axis
    R = 1.0
    pc = pr.Piece("arc", 2.0, 1.0 / R)
    c0, R0, _, _ = pc.pose((0.0, 0.0), np.pi / 2, 1.6, 0.3)
    c1, R1, _, _ = pc.pose((0.0, 0.0), np.pi / 2, 1.6, 0.3 + h)
    left, fwd = -R0[:, 0], -R0[:, 2]
    centre = c0 + R * left
    th = rng.uniform(0.05, np.pi - 0.05, 500)
    circ = c0 + (R / 2) * left - (R / 2) * np.cos(th)[:, None] * left + (R / 2) * np.sin(th)[:, None] * fwd
    axis = centre + np.outer(rng.uniform(-3, 3, 500), [0, 0, 1.0])
    axis = axis[np.abs(axis[:, 2] - 1.6) > 0.05]
    mirror = c0 - (R / 2) * left + (R / 2) * np.cos(th)[:, None] * left + (R / 2) * np.sin(th)[:, None] * fwd

    def speed(W):
        d0, _ = _lfu(W, c0, R0)
        d1, _ = _lfu(W, c1, R1)
        return np.linalg.norm(d1 - d0, axis=1) / h
    zc, za, zm = float(speed(circ).max()), float(speed(axis).max()), float(speed(mirror).min())
    out.append(("F3 an arc's zero flow: the eye-level circle through eye and turn centre and the turn axis "
                "(<= 1e-4 rad/m)", max(zc, za) <= 1e-4, {"circle": zc, "axis": za},
                "the mirrored circle (min >= 0.1 rad/m)", zm >= 0.1, zm))
    # F4: Cauchy-Riemann. d/dzbar of the flow = -1/2 (d rho/dzbar) P_v, whatever the rotation
    x = np.linspace(-0.9, 0.9, 361)
    Xg, Yg = np.meshgrid(x, x)
    Z = Xg + 1j * Yg
    dx = x[1] - x[0]
    p = np.stack([2 * Xg, 2 * Yg, 1 - np.abs(Z) ** 2], -1) / (1 + np.abs(Z) ** 2)[..., None]
    rho = (p @ np.array([0.3, -0.5, 0.8])) / 2.0 + 0.2 * np.exp(-np.abs(Z - 0.2 - 0.1j) ** 2 / 0.02)
    v = np.array([0.2, 0.1, 1.0])
    dzb = lambda F: 0.5 * (np.gradient(F, dx, axis=1) + 1j * np.gradient(F, dx, axis=0))
    dz = lambda F: 0.5 * (np.gradient(F, dx, axis=1) - 1j * np.gradient(F, dx, axis=0))
    pred = -0.5 * dzb(rho) * P_w(v, Z)
    inner = (slice(5, -5), slice(5, -5))
    errs, dzs = [], []
    for a in (np.zeros(3), rng.normal(size=3), 5 * rng.normal(size=3)):
        w = field(Z, rho, a, v)
        errs.append(float(np.max(np.abs(dzb(w) - pred)[inner]) / np.max(np.abs(pred)[inner])))
        dzs.append(dz(w)[inner])
    chg = float(np.median(np.abs(dzs[2] - dzs[0])) / np.median(np.abs(dzs[0])))
    out.append(("F4 d/dzbar of the flow = -1/2 (d rho/dzbar) P_v for three rotations (grid, rel 2e-3)",
                max(errs) <= 2e-3, max(errs), "d/dz is not rotation-free (median change >= 1)", chg >= 1, chg))
    # F5: an edge parallel to the start heading: |det[p, v, e]| (normalised) along a line and an arc
    e = np.array([0, 1.0, 0])
    P = np.array([[1.2, 1.5, 2.3], [-0.8, 2.0, 0.9], [1.0, 2.5, 1.6]])   # above, below, at eye height
    sens = {}
    for kind, piece in (("line", pr.Piece("line", 1.5)), ("arc", pr.Piece("arc", 1.5, 1.0))):
        ss = []
        for s in np.linspace(0, 1.5, 7):
            c, _, _, phi = piece.pose((0.0, 0.0), np.pi / 2, 1.6, s)
            vv = np.array([np.cos(phi), np.sin(phi), 0.0])
            q = P - c
            q /= np.linalg.norm(q, axis=1)[:, None]
            cr = np.cross(q, vv)
            ss.append(np.abs(cr @ e) / np.linalg.norm(cr, axis=1))
        sens[kind] = np.array(ss).max(0)
    out.append(("F5 an edge parallel to the path: blind along a 1.5 m line (<= 1e-12); on a 1.5 m arc of R = 1 m "
                "seen above and below eye level (>= 0.3), blind at eye level", sens["line"].max() <= 1e-12
                and sens["arc"][:2].min() >= 0.3 and sens["arc"][2] <= 1e-12,
                {"line": sens["line"].tolist(), "arc": sens["arc"].tolist()},
                "the arc read as the line (the arc's above/below >= 0.3 must fail on the line)",
                not (sens["line"][:2].min() >= 0.3), sens["line"][:2].tolist()))
    return out


# ===================================================================================================== MF1
def _shift(x, dr, dc):
    """x[r + dr, c + dc]: rows clamp, columns wrap."""
    H = x.shape[0]
    return np.roll(x[np.clip(np.arange(H) + dr, 0, H - 1)], -dc, axis=1)


def _box(x, h):
    return sum(_shift(x, dr, dc) for dr in range(-h, h + 1) for dc in range(-h, h + 1))


def _maxf(x, h):
    """Separable square maximum filter of half-width h (rows clamp, columns wrap); nan-free input."""
    r = x
    for dr in range(1, h + 1):
        r = np.maximum(r, np.maximum(_shift(x, dr, 0), _shift(x, -dr, 0)))
    c = r
    for dc in range(1, h + 1):
        c = np.maximum(c, np.maximum(_shift(r, 0, dc), _shift(r, 0, -dc)))
    return c


def edge_zone(rho, sigma, det0, s):
    """MF1b's edge zone (SETTINGS_B): (jump pixels, zone), from the detected features' estimates alone."""
    k = s["edge_bound_z"]
    L = np.where(det0, rho - k * sigma, -np.inf)
    U = np.where(det0, rho + k * sigma, np.inf)
    h = s["edge_jump_half"]
    maxL, minU = _maxf(L, h), -_maxf(-U, h)
    with np.errstate(invalid="ignore"):
        jump = np.isfinite(maxL) & np.isfinite(minU) & (minU > 0) & (maxL > s["edge_ratio"] * minU)
    zone = _maxf(jump.astype(np.float64), s["edge_zone_px"]) > 0
    return jump, zone


def _grad5(img):
    """5-point central derivatives (rows clamp, columns wrap): d/drow, d/dcol."""
    s = lambda dr, dc: _shift(img, dr, dc)
    gr = (-s(2, 0) + 8 * s(1, 0) - 8 * s(-1, 0) + s(-2, 0)) / 12.0
    gc = (-s(0, 2) + 8 * s(0, 1) - 8 * s(0, -1) + s(0, -2)) / 12.0
    return gr, gc


def local_dirs(W):
    H = W // 2
    rows, cols = np.mgrid[0:H, 0:W]
    lon = (cols + 0.5) / W * 2 * np.pi - np.pi
    lat = (0.5 - (rows + 0.5) / H) * np.pi
    v = np.stack([np.sin(lon) * np.cos(lat), np.sin(lat), -np.cos(lon) * np.cos(lat)], -1)
    return v, lat


def pixel_of(v, W):
    """fov-render's PanoramaModel.pixel_of (local directions -> row, col; centres at integers)."""
    H = W // 2
    n = np.linalg.norm(v, axis=-1)
    lon = np.arctan2(v[..., 0], -v[..., 2])
    lat = np.arcsin(np.clip(v[..., 1] / n, -1.0, 1.0))
    return (0.5 - lat / np.pi) * H - 0.5, (lon / (2 * np.pi) + 0.5) * W - 0.5


def bilinear(img, row, col):
    H, W = img.shape
    r0 = np.floor(row).astype(np.int64)
    c0 = np.floor(col).astype(np.int64)
    fr, fc = row - r0, col - c0
    ra, rb = np.clip(r0, 0, H - 1), np.clip(r0 + 1, 0, H - 1)
    ca, cb = c0 % W, (c0 + 1) % W
    return ((1 - fr) * ((1 - fc) * img[ra, ca] + fc * img[ra, cb]) + fr * ((1 - fc) * img[rb, ca] + fc * img[rb, cb]))


def _keys(t):
    """Keys' cubic convolution weights (a = -1/2) for offsets -1, 0, 1, 2 from the floor, t in [0, 1)."""
    t2, t3 = t * t, t * t * t
    return (-0.5 * t3 + t2 - 0.5 * t, 1.5 * t3 - 2.5 * t2 + 1.0, -1.5 * t3 + 2.0 * t2 + 0.5 * t, 0.5 * t3 - 0.5 * t2)


def bicubic(img, row, col):
    """Keys' bicubic interpolation (rows clamp, columns wrap). Third-order accurate: bilinear's error at +/-delta
    biased the change by delta (1 - delta) omega^2 / 2 (+2 % at a quarter pixel on the band-limited room; #38)."""
    H, W = img.shape
    r0 = np.floor(row).astype(np.int64)
    c0 = np.floor(col).astype(np.int64)
    wr, wc = _keys(row - r0), _keys(col - c0)
    out = np.zeros(np.shape(row))
    for i in range(4):
        ri = np.clip(r0 + i - 1, 0, H - 1)
        acc = np.zeros(np.shape(row))
        for k in range(4):
            acc += wc[k] * img[ri, (c0 + k - 1) % W]
        out += wr[i] * acc
    return out


def derotate(img, R_k, R_r, vloc):
    """Look k's image sampled at the reference's pixel directions, k's rotation undone (directions only)."""
    W = img.shape[1]
    vk = (vloc @ R_r.T) @ R_k
    row, col = pixel_of(vk, W)
    return bicubic(img, row, col)


def jacobian(R_r, vloc, b):
    """Pixel displacement (drow, dcol) per unit inverse range of the point seen at each reference pixel, for a
    baseline b (world) with the reference's orientation: the hyperbolic generator about b, first order in rho."""
    H, W = vloc.shape[:2]
    d = vloc @ R_r.T
    dd = -(b - (d @ b)[..., None] * d)
    dv = dd @ R_r
    x, y, z = vloc[..., 0], vloc[..., 1], vloc[..., 2]
    dlon = (-z * dv[..., 0] + x * dv[..., 2]) / (x * x + z * z)
    dlat = dv[..., 1] / np.sqrt(np.clip(1 - y * y, 1e-12, None))
    return -(H / np.pi) * dlat, W / (2 * np.pi) * dlon


def noise_model(I_hi, I_lo, s=SETTINGS):
    """From the reference's two renders (I_lo with spp_ratio times the noise variance): the blurred noise's local
    variance (H, W) for one I_hi image and its correlation shape over |dr|, |dc| <= corr_half (measured, S2)."""
    ok = np.isfinite(I_hi) & np.isfinite(I_lo)
    g = float((I_lo[ok] * I_hi[ok]).sum() / (I_hi[ok] ** 2).sum())
    D = mt._gauss(np.where(ok, I_lo / g - I_hi, np.nan), s["blur_px"])
    k = s["corr_half"]
    D0 = np.where(np.isfinite(D), D, 0.0)
    w = np.isfinite(D).astype(float)
    hb = s["noise_box"] // 2
    var = _box(D0 ** 2, hb) / np.maximum(_box(w, hb), 1) / (s["spp_ratio"] + 1)
    var[~np.isfinite(D)] = np.nan
    c00 = float((D0 * D0).sum() / w.sum())
    corr = np.zeros((2 * k + 1, 2 * k + 1))
    for dr in range(-k, k + 1):
        for dc in range(-k, k + 1):
            ww = w * _shift(w, dr, dc)
            corr[dr + k, dc + k] = float((D0 * _shift(D0, dr, dc) * ww).sum() / ww.sum()) / c00
    return {"var": var, "corr": corr, "gain_lo_over_hi": g, "sigma_b_median": float(np.sqrt(np.nanmedian(var)))}


def _quad(g, corr, h):
    """sum_a sum_b corr(b - a) g(x + a) g(x + b) over the window offsets a, b in [-h, h]^2."""
    k = corr.shape[0] // 2
    offs = [(dr, dc) for dr in range(-h, h + 1) for dc in range(-h, h + 1)]
    G = {o: _shift(g, *o) for o in offs}
    out = np.zeros_like(g)
    for a in offs:
        inner = np.zeros_like(g)
        for b in offs:
            dr, dc = b[0] - a[0], b[1] - a[1]
            if abs(dr) <= k and abs(dc) <= k and corr[dr + k, dc + k] != 0.0:
                inner += corr[dr + k, dc + k] * G[b]
        out += G[a] * inner
    return out


W5 = {-2: 1 / 12, -1: -8 / 12, 1: 8 / 12, 2: -1 / 12}          # _grad5's weights: d f(x) = sum_o W5[o] f(x + o)


def grad_noise_kernels(corr, h):
    """The gradient noise's covariance (per unit blurred-noise variance) between x and x + D, |D| <= 2h, from the
    measured correlation: K[name] (4h + 1, 4h + 1) for rr, rc + cr and cc (u^T K u = u_r^2 rr + u_r u_c (rc + cr) +
    u_c^2 cc)."""
    k = corr.shape[0] // 2
    L = 2 * h
    C = lambda dr, dc: corr[dr + k, dc + k] if abs(dr) <= k and abs(dc) <= k else 0.0
    K = {n: np.zeros((2 * L + 1, 2 * L + 1)) for n in ("rr", "rc", "cc")}
    for dr in range(-L, L + 1):
        for dc in range(-L, L + 1):
            rr = rc = cr = cc = 0.0
            for m, wm in W5.items():
                for n, wn in W5.items():
                    rr += wm * wn * C(dr + n - m, dc)
                    cc += wm * wn * C(dr, dc + n - m)
                    rc += wm * wn * C(dr - m, dc + n)      # d/drow at x, d/dcol at x + D
                    cr += wm * wn * C(dr + n, dc - m)      # d/dcol at x, d/drow at x + D
            K["rr"][dr + L, dc + L], K["rc"][dr + L, dc + L], K["cc"][dr + L, dc + L] = rr, rc + cr, cc
    return K


def detect(looks, j, noise=None, s=SETTINGS, mirror=False, derot=True, corr_override=None, want_sigma=True):
    """MF1 at reference j: per-pixel arrays (H, W) rho, sigma, q, z, capture, detected, psi (deg), lat. looks[k] =
    (s, c, R, img, ...) at 1 cm spacing. mirror: look j + p's geometry from look j - p's pose. derot=False: the
    neighbours are not derotated (a control). noise: noise_model(...) or None (no correction, no sigma).

    The gradient is the blurred reference's alone (the mean of the looks would smooth it along the motion: +4 % on
    the noise-free room, Chat sandbox); its noise is independent of the changes D_p (which hold only the neighbours),
    and the errors-in-variables term it adds to G is removed in expectation from the measured noise (corrected least
    squares). sigma^ adds the term rho^2 Var(sum g eps) of the gradient noise eps."""
    _, c_r, R_r, I_r, _ = looks[j]
    H, W = np.asarray(I_r).shape
    vloc, lat = local_dirs(W)
    h = s["win_half"]
    blur = lambda im: mt._gauss(np.asarray(im, np.float64), s["blur_px"])
    imgs, J = {}, {}
    for p in s["pairs_cm"]:
        for sg in (1, -1):
            k = j + sg * p
            _, c_k, R_k, I_k, _ = looks[k]
            b = blur(I_k).astype(np.float64)
            imgs[sg * p] = derotate(b, R_k, R_r, vloc) if derot else b
            c_g = looks[j - sg * p][1] if mirror else c_k
            J[sg * p] = jacobian(R_r, vloc, np.asarray(c_g, float) - np.asarray(c_r, float))
    gr, gc = _grad5(blur(I_r).astype(np.float64))
    corr = None
    if noise is not None:
        corr = noise["corr"] if corr_override is None else corr_override
        var = noise["var"]
        K = grad_noise_kernels(corr, h)
        L = 2 * h
        k0 = {n: K[n][L, L] for n in K}
    rung = {}
    for p in s["pairs_cm"]:
        u = (J[p][0] - J[-p][0], J[p][1] - J[-p][1])
        D = imgs[p] - imgs[-p]
        g = gr * u[0] + gc * u[1]
        veps = var * (u[0] ** 2 * k0["rr"] + u[0] * u[1] * k0["rc"] + u[1] ** 2 * k0["cc"]) if noise is not None else None
        rung[p] = (D, g, u, veps)
    p1 = s["pairs_cm"][0]
    D1, g1, _, ve1 = rung[p1]
    S, G, E = _box(g1 * D1, h), _box(g1 * g1, h), _box(D1 * D1, h)
    Ge = _box(ve1, h) if noise is not None else np.zeros((H, W))
    with np.errstate(invalid="ignore", divide="ignore"):
        rho1 = -S / (G - Ge)
    masks = {p1: np.ones((H, W), bool)}
    n = np.full((H, W), float((2 * h + 1) ** 2))
    for p in s["pairs_cm"][1:]:
        Dp, gp, _, vep = rung[p]
        disp = np.abs(rho1) * np.hypot(*J[p])
        m = np.isfinite(disp) & (disp <= s["lin_px"])
        masks[p] = m
        S = S + np.where(m, _box(gp * Dp, h), 0.0)
        G = G + np.where(m, _box(gp * gp, h), 0.0)
        E = E + np.where(m, _box(Dp * Dp, h), 0.0)
        if noise is not None:
            Ge = Ge + np.where(m, _box(vep, h), 0.0)
        n = n + np.where(m, float((2 * h + 1) ** 2), 0.0)
    Gc = G - Ge
    with np.errstate(invalid="ignore", divide="ignore"):
        Gc = np.where(Gc > 0.25 * G, Gc, np.nan)          # undetermined where noise is over 3/4 of G (expected)
        rho = -S / Gc
        drho = rho
        rss = np.maximum(E + 2 * rho * S + rho * rho * G, 0.0)
    if s.get("iters", 0):
        # Gauss-Newton (Lucas-Kanade with the flow's direction known): every pixel x0 + a of x0's window is sampled in
        # looks j +/- p at the exact projection of the point at x0's current inverse range along x0 + a's ray (the
        # rotation included, so no separate derotation); the change that remains is (rho - rho^) g.
        dirs = vloc @ R_r.T
        raw = {}
        for p in s["pairs_cm"]:
            for sg in (1, -1):
                k = j + sg * p
                _, c_k, R_k, I_k, _ = looks[k]
                c_g = looks[j - sg * p][1] if mirror else c_k
                raw[sg * p] = (blur(I_k).astype(np.float64), np.asarray(c_g, float) - np.asarray(c_r, float),
                               np.asarray(R_k if derot else R_r, float))
        offs = [(dr, dc) for dr in range(-h, h + 1) for dc in range(-h, h + 1)]
        rho_c = np.nan_to_num(rho)
        for _ in range(s["iters"]):
            Sw, Ew = np.zeros((H, W)), np.zeros((H, W))
            for p in s["pairs_cm"]:
                g, m = rung[p][1], masks[p]
                for a in offs:
                    da = _shift(dirs, *a)
                    smp = []
                    for sg in (1, -1):
                        img, b, Rk = raw[sg * p]
                        row, col = pixel_of((da - rho_c[..., None] * b) @ Rk, W)
                        smp.append(bicubic(img, row, col))
                    Dw = smp[0] - smp[1]
                    Sw += np.where(m, _shift(g, *a) * Dw, 0.0)
                    Ew += np.where(m, Dw * Dw, 0.0)
            with np.errstate(invalid="ignore", divide="ignore"):
                drho = -Sw / Gc
                rho = rho_c + drho
                rss = np.maximum(Ew + 2 * drho * Sw + drho * drho * G, 0.0)
            rho_c = np.nan_to_num(rho)
    fwd = -R_r[:, 2]
    d = vloc @ R_r.T
    psi = np.degrees(np.arccos(np.clip(d @ fwd, -1, 1)))
    Jh = jacobian(R_r, vloc, fwd * s["capture_m"])
    out = {"rho": rho, "psi": psi, "lat": np.degrees(lat), "rung2": masks.get(s["pairs_cm"][-1]),
           "cap_px_per_rho": np.hypot(*Jh), "last_step": drho}
    if noise is not None and want_sigma:
        V = np.zeros((H, W))
        for p in s["pairs_cm"]:
            g, u = rung[p][1], rung[p][2]
            if s.get("iters", 0):          # at the iteration's root the gradient noise multiplies rho - rho^ ~ 0
                ext = 0.0
            else:
                ext = (u[0] ** 2 * _quad(g, K["rr"], h) + u[0] * u[1] * _quad(g, K["rc"], h)
                       + u[1] ** 2 * _quad(g, K["cc"], h))
            V = V + np.where(masks[p], 2 * _quad(g, corr, h) + rho * rho * ext, 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            sigma_noise = np.sqrt(var * V) / Gc
            sigma = np.sqrt(sigma_noise ** 2 + (s.get("model_rel", 0.0) * rho) ** 2)
            qstat = np.sqrt(rss / (n * 2 * var + (0.0 if s.get("iters", 0) else rho * rho * Ge)))
            z = rho / sigma
        lo, hi = s["psi_deg"]
        ray = (psi >= lo) & (psi <= hi) & (np.abs(np.degrees(lat)) < s["lat_max_deg"])
        cap = s["cov_z"] * sigma * out["cap_px_per_rho"] <= s["capture_px"]
        fin = np.isfinite(rho) & np.isfinite(sigma) & np.isfinite(qstat)
        det = fin & ray & (z >= s["z_det"]) & (qstat <= s["q_max"]) & cap
        out.update({"sigma": sigma, "sigma_noise": sigma_noise, "q": qstat, "z": z, "capture": cap, "ray_set": ray,
                    "detected": det})
        if s.get("edge_zone"):
            jump, zone = edge_zone(rho, sigma, det, s)
            out.update({"detected_before_zone": det, "jump": jump, "zone": zone, "detected": det & ~zone})
            if s.get("own_support") is not None:          # MF1c (SETTINGS_C): the support test outside the zone
                sup = own_support(I_r, s)
                with np.errstate(invalid="ignore"):
                    ok = np.isfinite(sup) & (sup >= s["own_support"])
                out.update({"support": sup, "detected_zone_only": det & ~zone, "detected": det & ~zone & ok})
    return out


# ------------------------------------------------------------------------------------------------- evaluation
def _truth_arrays(truth, j, c):
    P, idx = truth[j]
    H, W = idx.shape
    rng = np.where(idx >= 0, np.linalg.norm(P[np.maximum(idx, 0)] - c, axis=-1), np.nan).reshape(H, W)
    mx, mn = np.zeros((H, W)), np.full((H, W), np.inf)
    for dr in range(-2, 3):
        for dc in range(-2, 3):
            sh = _shift(rng, dr, dc)
            mx, mn = np.fmax(mx, sh), np.fmin(mn, sh)
    with np.errstate(invalid="ignore", divide="ignore"):
        edge = (mx / mn) > mt.EDGE_RATIO
    return rng, edge


RANGE_BINS = {"< 1 m": (0.0, 1.0), "1-2 m": (1.0, 2.0), "2-3 m": (2.0, 3.0), ">= 3 m": (3.0, 99.0)}     # stage 9's
SNR_BINS = {"< 1": (0.0, 1.0), "1-3": (1.0, 3.0), "3-10": (3.0, 10.0), ">= 10": (10.0, np.inf)}           # stage 11b's


def _classes(psi, rng, edge, snr):
    cls = {"sector": {k: (psi >= lo) & (psi < hi) for k, (lo, hi) in sd.SECTORS.items()},
           "range": {k: (rng >= lo) & (rng < hi) for k, (lo, hi) in RANGE_BINS.items()},
           "edge": {"at a depth edge": edge, "interior": ~edge}}
    if snr is not None:
        cls["snr"] = {k: (snr >= lo) & (snr < hi) for k, (lo, hi) in SNR_BINS.items()}
    return cls


def _summ(m, det, calib, right, relerr):
    n_ray, n_det = int(m.sum()), int((m & det).sum())
    md = m & det
    return {"ray_set_pixels": n_ray, "detected": n_det, "detected_share": n_det / n_ray if n_ray else None,
            "calibrated": float(calib[md].mean()) if n_det else None,
            "seed_right_10pc": float(right[md].mean()) if n_det else None,
            "seed_median_rel_err": float(np.median(relerr[md])) if n_det else None}


def evaluate_path(name, looks_hi, looks_lo, truth, refs, n_rows=None, snr=None, turn=False, s=SETTINGS, log=print):
    """MF1 on one path: the detector at each reference with the measured noise, its controls, and the tallies."""
    t0 = time.perf_counter()
    acc = {k: [] for k in ("psi", "rng", "edge", "snr", "det", "calib", "calib_half", "right", "relerr", "det0")}
    ctl = {"mirrored poses": [0, 0], "no derotation": [0, 0]}
    nover = {"N accepted": 0, "N right": 0, "N accepted & detected": 0, "N right & detected": 0,
             "N accepted & not detected": 0, "N right & not detected": 0, "detected & N not accepted": 0,
             "seed right & N not accepted": 0}
    noise_rec = []
    for j in refs:
        c = np.asarray(looks_hi[j][1], float)
        nz = noise_model(np.asarray(looks_hi[j][3], float), np.asarray(looks_lo[j][3], float), s)
        noise_rec.append({"j": j, "sigma_b_median": nz["sigma_b_median"], "gain_lo_over_hi": nz["gain_lo_over_hi"],
                          "corr_1px": float(nz["corr"][s["corr_half"], s["corr_half"] + 1])})
        o = detect(looks_hi, j, nz, s)
        rng, edge = _truth_arrays(truth, j, c)
        hit = np.isfinite(rng)
        ray = o["ray_set"] & hit
        det = o["detected"] & hit
        rt = 1.0 / rng
        with np.errstate(invalid="ignore", divide="ignore"):
            err = np.abs(o["rho"] - rt)
            calib = err <= s["cov_z"] * o["sigma"]
            calib_h = err <= s["cov_z"] * 0.5 * o["sigma"]
            r_est = np.where(o["rho"] > 0, 1.0 / o["rho"], np.inf)
            relerr = np.abs(r_est / rng - 1)
        px = np.argwhere(det)
        P, idx = truth[j]
        right = np.zeros_like(det)
        if len(px):
            right[det] = mt.surface_right(r_est[det], mt.neighbourhood_ranges([(0.0, c, None, None, idx)], 0, P, px))
        det0 = o.get("detected_before_zone", o["detected"]) & hit
        for k, v in (("psi", o["psi"]), ("rng", rng), ("edge", edge), ("det", det), ("calib", calib),
                     ("calib_half", calib_h), ("right", right), ("relerr", relerr), ("det0", det0)):
            acc[k].append(v[ray])
        acc["snr"].append(snr[j][ray] if snr is not None else np.full(int(ray.sum()), np.nan))
        variants = [("mirrored poses", dict(mirror=True))] + ([("no derotation", dict(derot=False))] if turn else [])
        for cname, kw in variants:
            oc = detect(looks_hi, j, nz, s, **kw)
            dc = oc["detected"] & hit
            with np.errstate(invalid="ignore"):
                cc = np.abs(oc["rho"] - rt) <= s["cov_z"] * oc["sigma"]
            ctl[cname][0] += int(dc.sum())
            ctl[cname][1] += int((dc & cc).sum())
        if n_rows is not None and j in n_rows:
            no = n_rows[j]
            pxa = np.asarray(no["px_acc"]).astype(np.int64)
            if len(pxa):
                ra = np.linalg.norm(np.asarray(no["X"]) - c, axis=1)
                rr = mt.surface_right(ra, mt.neighbourhood_ranges([(0.0, c, None, None, idx)], 0, P, pxa))
                dd = det[pxa[:, 0], pxa[:, 1]]
                nover["N accepted"] += len(pxa)
                nover["N right"] += int(rr.sum())
                nover["N accepted & detected"] += int(dd.sum())
                nover["N right & detected"] += int((rr & dd).sum())
                nover["N accepted & not detected"] += int((~dd).sum())
                nover["N right & not detected"] += int((rr & ~dd).sum())
                accm = np.zeros_like(det)
                accm[pxa[:, 0], pxa[:, 1]] = True
                nover["detected & N not accepted"] += int((det & ~accm).sum())
                nover["seed right & N not accepted"] += int((det & ~accm & right).sum())
        log(f"[stage15] {name} reference {j}: {int(det.sum())} detected of {int(ray.sum())} "
            f"({time.perf_counter() - t0:.0f} s)")
    A = {k: np.concatenate(v) for k, v in acc.items()}
    det = A["det"]
    allm = np.ones(len(det), bool)
    res = {"references": list(refs), "noise": noise_rec, "overall": _summ(allm, det, A["calib"], A["right"], A["relerr"]),
           "by_class": {}}
    for cname, bins in _classes(A["psi"], A["rng"], A["edge"], A["snr"] if snr is not None else None).items():
        res["by_class"][cname] = {b: _summ(m, det, A["calib"], A["right"], A["relerr"]) for b, m in bins.items()}
    n_det = int(det.sum())
    res["calibrated_sigma_halved"] = float(A["calib_half"][det].mean()) if n_det else None
    res["controls"] = {k: {"detected": v[0], "calibrated": (v[1] / v[0]) if v[0] else None} for k, v in ctl.items()
                       if k == "mirrored poses" or turn}
    if n_rows is not None:
        f = lambda a, b: (nover[a] / nover[b]) if nover[b] else None
        nover.update({"N right share": f("N right", "N accepted"),
                      "N right share on detected": f("N right & detected", "N accepted & detected"),
                      "N right share off detected": f("N right & not detected", "N accepted & not detected"),
                      "seed right share where N does not accept": f("seed right & N not accepted",
                                                                    "detected & N not accepted")})
        res["n_overlap"] = nover
    # D1
    ov = res["overall"]
    secs = {k: v for k, v in res["by_class"]["sector"].items() if v["detected"] >= D1_MIN}
    ok = ov["detected"] >= D1_MIN and ov["calibrated"] >= D1_BAR and all(v["calibrated"] >= D1_BAR for v in secs.values())
    cfail = {"sigma halved": (res["calibrated_sigma_halved"] is not None) and res["calibrated_sigma_halved"] < D1_CONTROL_HALVED}
    for k, v in res["controls"].items():
        cfail[k] = not (v["detected"] >= D1_MIN and (v["calibrated"] or 0.0) >= D1_BAR)
    res["D1"] = {"check": f"D1 ({name}): >= {D1_BAR:.0%} of the detected features have the true rho within rho^ +/- "
                          f"1.96 sigma^, overall and in each sector of psi with >= {D1_MIN} of them",
                 "ok": bool(ok), "value": {"overall": ov["calibrated"], "detected": ov["detected"],
                                           "sectors": {k: v["calibrated"] for k, v in secs.items()},
                                           "sectors_unverified": [k for k, v in res["by_class"]["sector"].items()
                                                                  if v["detected"] < D1_MIN]},
                 "controls": {"sigma halved": f"overall < {D1_CONTROL_HALVED:.0%}",
                              "mirrored poses": f"not >= {D1_MIN} features at >= {D1_BAR:.0%}",
                              **({"no derotation": f"not >= {D1_MIN} features at >= {D1_BAR:.0%}"} if turn else {})},
                 "controls_fail": cfail, "controls_value": {"sigma halved": res["calibrated_sigma_halved"],
                                                            **res["controls"]}}
    if s.get("edge_zone"):
        res["E1"] = _e1(name, A, seed=len(refs))
    res["seconds"] = round(time.perf_counter() - t0, 1)
    return res


def _e1(name, A, seed=0):
    """E1 (#39): the features the edge zone removes miss D1's interval at >= E1_FACTOR times the rate of those it keeps.
    Control: the same number removed at random within each sector of psi (the ratio must stay under the factor)."""
    det0, det, cal = A["det0"], A["det"], A["calib"]
    removed = det0 & ~det
    miss = lambda m: float((~cal[m]).mean()) if m.any() else None
    m_rem, m_kept = miss(removed), miss(det)
    rng = np.random.default_rng(39 + seed)
    rand_rem = np.zeros_like(det0)
    sec = sd.sector_of(A["psi"])
    for k in sd.SECTORS:
        idx = np.flatnonzero(det0 & (sec == k))
        nrem = int((removed & (sec == k)).sum())
        if nrem and len(idx):
            rand_rem[rng.choice(idx, size=min(nrem, len(idx)), replace=False)] = True
    r_rem, r_kept = miss(rand_rem), miss(det0 & ~rand_rem)
    ratio = (m_rem / m_kept) if (m_rem is not None and m_kept) else None
    rratio = (r_rem / r_kept) if (r_rem is not None and r_kept) else None
    return {"check": f"E1 ({name}): the features the edge zone removes miss D1's interval at >= {E1_FACTOR:g} x the rate "
                     "of the features it keeps",
            "ok": bool(ratio is not None and ratio >= E1_FACTOR),
            "value": {"removed": int(removed.sum()), "kept": int(det.sum()), "before": int(det0.sum()),
                      "miss_rate_removed": m_rem, "miss_rate_kept": m_kept, "ratio": ratio},
            "control": f"as many removed at random within each sector (ratio < {E1_FACTOR:g})",
            "control_fails": bool(rratio is None or rratio < E1_FACTOR),
            "control_value": {"miss_rate_removed": r_rem, "miss_rate_kept": r_kept, "ratio": rratio}}


# ===================================================================================================== the dry run
class RoomLooks:
    """A synthetic room of M4's fixture planes (deep/straight.py's synthetic_room planes) ray-cast on demand along a
    straight line (heading +Y from (0, y0)) or an arc (deep/arcs.py's start and radius), looks every `step`, at two
    noise levels (DRY_NOISE's "1024" and "128", the same seeds as the synthetic rooms). For the dry run and MF1's
    unit tests only (Chat sandbox, not gated). looks[k] -> (s, c, R, img, None); renders are cached under `cache`."""

    def __init__(self, kind="line", K=111, step=0.01, y0=-0.55, radius=1.0, W=720, ss=2, seed=0, level="1024",
                 cache=None, noise=True, shared=None, f_hi=120.0):
        from motion import flow_fixtures as fx
        from . import straight as st
        tex = [fx._texture_noise(seed + 30 + i, f_hi=f_hi) for i in range(7)]
        X, Y, Z = np.eye(3)
        self.planes = shared.planes if shared is not None else [
            fx._plane([0, 0, -1.6], Z, X, tex[0], "floor"), fx._plane([0, 0, 1.4], -Z, X, tex[1], "ceiling"),
            fx._plane([-2.0, 0, 0], X, Y, tex[2], "left"), fx._plane([2.5, 0, 0], -X, Y, tex[3], "right"),
            fx._plane([0, 4.0, 0], -Y, X, tex[4], "front"), fx._plane([0, -3.5, 0], Y, X, tex[5], "back"),
            fx._plane([-0.6, 1.8, -0.2], -Y, X, tex[6], "board", bounds=(-0.4, 0.4, -0.35, 0.35))]
        self.kind, self.K, self.step, self.y0, self.radius, self.W, self.ss, self.seed = kind, K, step, y0, radius, W, ss, seed
        self.level, self.noise = level, noise
        self.sigma = st.DRY_NOISE[level]
        key = (f"fhi{f_hi:g}" if f_hi != 120.0 else "") + (f"_ss{ss}" if ss != 2 else "")
        self.cache = Path(cache) / key if cache else None
        self._clean = shared._clean if shared is not None else {}

    def pose(self, k):
        from . import arcfixtures as af
        from . import nfixtures as nf
        if self.kind == "line":
            return np.array([0.0, self.y0 + self.step * k, 0.0]), nf.R_EYE
        c, R = af.arc_pose(k * self.step / nf.STEP, radius=self.radius)
        return c + np.array([0.0, self.y0, 0.0]), R

    def clean(self, k):
        from . import nfixtures as nf
        if k not in self._clean:
            f = self.cache / f"{self.kind}_{k:04d}.npy" if self.cache else None
            if f is not None and f.exists():
                self._clean[k] = np.load(f)
            else:
                c, R = self.pose(k)
                self._clean[k] = nf.render(self.planes, c, W=self.W, ss=self.ss, noise=0.0, R=R)
                if f is not None:
                    f.parent.mkdir(parents=True, exist_ok=True)
                    np.save(f, self._clean[k])
        return self._clean[k]

    def __len__(self):
        return self.K

    def __getitem__(self, k):
        c, R = self.pose(k)
        img = self.clean(k)
        if self.noise:
            off = 1000 if self.level == "128" else 5000
            img = img + np.random.default_rng(self.seed + off + k).normal(scale=self.sigma, size=img.shape)
        return (self.step * k, c, R, img.astype(np.float32), None)

    def truth(self, j):
        from motion import flow_fixtures as fx
        c, R = self.pose(j)
        vloc, _ = local_dirs(self.W)
        d = (vloc @ R.T).reshape(-1, 3)
        rng, _, _ = fx._hit(self.planes, c, d)
        ok = np.isfinite(rng)
        P = np.where(ok[:, None], c + d * rng[:, None], np.nan)
        return P, np.where(ok, np.arange(len(ok)), -1).reshape(self.W // 2, self.W)


# ===================================================================================================== unit tests
def selftest_mf1(cache=None, j=50, draws=20, log=print):
    """U1-U4 (Chat sandbox). U2-U4 on the synthetic room with textures band-limited in the image (planes' f_hi 3 /m,
    rendered at ss 4): the estimator's own assumption, a smooth image, holds there. At f_hi 10 / ss 2 the far walls
    project near Nyquist (0.42 cycles/px at 4.8 m) and the box filter aliases them: interpolating there is wrong, which
    renders filtered by Cycles at 1024 spp do not suffer (#38). The dry run's room keeps the fixtures' textures."""
    from . import straight as st
    s = SETTINGS
    out = []
    room = RoomLooks("line", cache=cache, noise=False, f_hi=3.0, ss=4)
    W = room.W
    vloc, lat = local_dirs(W)
    # U1: the Jacobian against the exact projection of a point at small inverse range
    _, c_r, R_r, _, _ = room[j]
    b = np.array([0.013, 0.021, -0.004])
    Jr, Jc = jacobian(R_r, vloc, b)
    rho = 1e-4
    d = vloc @ R_r.T
    X = c_r + d / rho
    r1, c1 = pixel_of((X - (c_r + b)) @ R_r, W)
    r0, c0 = pixel_of(vloc, W)
    dc = ((c1 - c0 + W / 2) % W - W / 2) / rho
    dr = (r1 - r0) / rho
    band = np.abs(lat) < np.radians(70)
    mag = np.hypot(Jr, Jc)[band]
    e = float(np.max(np.hypot(dr - Jr, dc - Jc)[band] / (mag + 1e-3)))
    Jr2, Jc2 = jacobian(R_r, vloc, -b)
    ec = float(np.median(np.hypot(dr - Jr2, dc - Jc2)[band] / (mag + 1e-3)))
    out.append(("U1 the Jacobian equals the exact projection's displacement (rel 1e-3, |lat| < 70 deg)", e <= 1e-3, e,
                "the baseline reversed (median rel >= 1)", ec >= 1, ec))
    # U2: no noise, a straight path. rho^ estimates the g^2-weighted mean of rho over its window (its target); the
    # centre pixel's rho differs from it by the window's averaging. Pixels: interior, psi 30-150 deg, |lat| < 60 deg,
    # within rung 2's limit (<= 1.5 px at 2 cm), the upper half by gradient. First forms (Chat sandbox, #38): at blur
    # 1.0 px a +1 % bias (the 5-point derivative); restricted to <= 0.5 px at 2 cm (the linear regime of the first,
    # non-iterated estimator), 1.23 % median |error| against the centre; after the iterations, that far stratum reads
    # +1.5 % (a sampling inconsistency of a few thousandths of a pixel, visible where the parallax is that small),
    # reported below.
    P, idx = room.truth(j)
    rng, edge = _truth_arrays({j: (P, idx)}, j, c_r)
    o = detect(room, j, None, s)
    om = detect(room, j, None, s, mirror=True)
    disp2 = np.hypot(*jacobian(R_r, vloc, -R_r[:, 2] * 0.02)) / rng
    psi = o["psi"]
    gr, gc = _grad5(mt._gauss(np.asarray(room[j][3], float), s["blur_px"]).astype(np.float64))
    gmag = np.hypot(gr, gc)
    rt = 1.0 / rng
    num, den = np.zeros_like(rt), np.zeros_like(rt)
    for p in s["pairs_cm"]:
        Jp, Jm = (jacobian(R_r, vloc, room.pose(j + sg * p)[0] - c_r) for sg in (1, -1))
        g = gr * (Jp[0] - Jm[0]) + gc * (Jp[1] - Jm[1])
        num, den = num + _box(g * g * np.nan_to_num(rt), s["win_half"]), den + _box(g * g, s["win_half"])
    target = num / den
    base = (np.isfinite(rng) & ~edge & (psi >= 30) & (psi <= 150) & (np.abs(np.degrees(lat)) < 60)
            & (disp2 <= s["lin_px"]) & np.isfinite(o["rho"]))
    sel = base & (gmag >= np.nanquantile(gmag[base], 0.5))
    far = sel & (disp2 <= 0.5)
    bias = float(np.median(o["rho"][sel] / rt[sel] - 1))
    acc = float(np.median(np.abs(o["rho"][sel] / target[sel] - 1)))
    centre = float(np.median(np.abs(o["rho"][sel] / rt[sel] - 1)))
    relm = float(np.median(np.abs(om["rho"][sel] / rt[sel] - 1)))
    out.append(("U2 no noise, straight path (interior, psi 30-150 deg, <= 1.5 px at 2 cm, upper half by gradient): "
                "median bias against the centre's rho within +/-0.5 %, median |error| against the estimator's target "
                "(the g^2-weighted window mean of rho) <= 1 %", abs(bias) <= 0.005 and acc <= 0.01,
                {"bias_vs_centre": bias, "median_abs_vs_target": acc, "median_abs_vs_centre": centre, "n": int(sel.sum()),
                 "far_stratum_le_0.5px_bias": float(np.median(o["rho"][far] / rt[far] - 1)), "far_n": int(far.sum())},
                "the mirrored poses (median |error| >= 1)", relm >= 1, relm))
    # U3, U4: Monte Carlo, white noise on the 5 looks, `draws` times, at DRY_NOISE's two levels
    clean = {k: room.clean(k) for k in range(j - 2, j + 3)}

    class Noisy:
        def __init__(self, seed, sig):
            r = np.random.default_rng(seed)
            self.imgs = {k: clean[k] + r.normal(scale=sig, size=clean[k].shape) for k in clean}

        def __getitem__(self, k):
            c, R = room.pose(k)
            return (0.01 * k, c, R, self.imgs[k], None)
    res = {}
    for level, seed0 in (("1024", 1000), ("128", 3000), ("stress", 5000)):
        sig = st.DRY_NOISE["1024"] * 16 if level == "stress" else st.DRY_NOISE[level]
        hi = Noisy(seed0 - 100, sig)
        lo = clean[j] + np.random.default_rng(seed0 - 99).normal(scale=sig * math.sqrt(s["spp_ratio"]), size=clean[j].shape)
        nz = noise_model(hi[j][3], lo, s)
        oh = detect(hi, j, nz, s)
        flat = np.zeros_like(nz["corr"])
        flat[s["corr_half"], s["corr_half"]] = 1.0
        ow = detect(hi, j, nz, s, corr_override=flat)
        rc = np.stack([detect(Noisy(seed0 + i, sig), j, nz, s, want_sigma=False)["rho"] for i in range(draws)])
        s0 = dict(s, iters=0)
        ru = np.stack([detect(Noisy(seed0 + i, sig), j, None, s0)["rho"] for i in range(draws)])
        rt = 1.0 / rng
        m = sel & np.isfinite(oh["sigma_noise"]) & (rt / oh["sigma_noise"] >= s["z_det"]) & np.all(np.isfinite(rc), 0)
        res[level] = {"n": int(m.sum()), "sigma_b": nz["sigma_b_median"],
                      "ratio": float(np.median(np.std(rc, 0, ddof=1)[m] / oh["sigma_noise"][m])),
                      "ratio_corr_ignored": float(np.nanmedian(np.std(rc, 0, ddof=1)[m] / ow["sigma_noise"][m])),
                      # nan-aware: with the correlation ignored, Ge differs and leaves some pixels undetermined (the
                      # record at ffe6eda shows nan at the 128 and stress levels; its 1024 value, 3.14, stands)
                      "bias": float(np.median(np.mean(rc, 0)[m] / rt[m] - 1)),
                      "bias_uncorrected": float(np.median(np.nanmean(ru, 0)[m] / rt[m] - 1))}
        log(f"[stage15 U3/U4] {level}: {res[level]}")
    run_levels = ("1024", "128")                     # the levels a run sees; the stress level is reported (U4's control)
    out.append((f"U3 sigma^'s noise part against {draws} noise draws: median std / sigma^ within [0.9, 1.1] at the 1024 and 128 "
                "levels (U2's pixels where the truth is >= 3 sigma^, at each level; the 16 x stress level reported)",
                all(0.9 <= res[k]["ratio"] <= 1.1 for k in run_levels),
                {k: {"ratio": v["ratio"], "n": v["n"], "sigma_b": v["sigma_b"]} for k, v in res.items()},
                "the noise's correlation ignored (outside [0.9, 1.1])",
                all(not (0.9 <= res[k]["ratio_corr_ignored"] <= 1.1) for k in run_levels),
                {k: v["ratio_corr_ignored"] for k, v in res.items()}))
    out.append(("U4 the estimator's median bias within +/-1 % at the 1024, 128 and stress levels (U3's pixels)",
                all(abs(r["bias"]) <= 0.01 for r in res.values()), {k: v["bias"] for k, v in res.items()},
                "the first, linear pass without the errors-in-variables correction, at the stress level (beyond -1 %)",
                res["stress"]["bias_uncorrected"] < -0.01, {k: v["bias_uncorrected"] for k, v in res.items()}))
    return out


def selftest_mf1b():
    """U5 (#39): on synthetic estimate maps, the edge zone flags a 20 % step within its zone and not a smooth ramp of
    8 % over the jump window (a slanted floor at grazing incidence is about this, Chat's estimate); control: the same
    ramp with edge_ratio 1.0 is flagged."""
    s = SETTINGS_B
    H, W = 120, 240
    cols = np.arange(W)[None, :] * np.ones((H, 1))
    sig = np.full((H, W), 0.005)
    det = np.ones((H, W), bool)
    step = np.where(cols < W // 2, 0.5, 0.6)
    _, z_step = edge_zone(step, sig, det, s)
    reach = s["edge_jump_half"] + s["edge_zone_px"]      # a jump is found within +/-4 px of the step, then grown 12 px
    near = np.abs(cols - W // 2) <= s["edge_zone_px"]
    far = np.abs(cols - W // 2) > reach
    ends = (cols > reach) & (cols < W - 1 - reach)         # the columns wrap: the image's ends hold a second step
    step_ok = bool(z_step[near].all() and not z_step[far & ends].any())
    span = 2 * s["edge_jump_half"]
    ramp = 0.5 * (1.08 ** (1.0 / span)) ** cols
    _, z_ramp = edge_zone(ramp, sig, det, s)
    _, z_ctl = edge_zone(ramp, sig, det, dict(s, edge_ratio=1.0))
    inner = (cols > 30) & (cols < W - 30)
    return [("U5 the edge zone flags a 20 % step within 12 px and nothing beyond its reach (16 px), and no "
             "8 %-per-window ramp",
             step_ok and not z_ramp[inner].any(), {"step_zone_ok": step_ok, "ramp_flagged": float(z_ramp[inner].mean())},
             "the ramp with edge_ratio 1.0 (flagged)", bool(z_ctl[inner].mean() > 0.5), float(z_ctl[inner].mean()))]


def selftest(cache=None, log=print):
    return ([("MF0", r) for r in selftest_mf0()] + [("MF1", r) for r in selftest_mf1(cache=cache, log=log)]
            + [("MF1b", r) for r in selftest_mf1b()])


# ===================================================================================================== the figure
def figure_reference(looks_hi, looks_lo, truth, j, title, out_png, s=SETTINGS):
    """One reference: the derotated change over +/-1 cm (what MF1 reads), and the detected features on the reference,
    blue where the truth lies in rho^ +/- 1.96 sigma^ and orange where it does not (D1). Display only."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c = np.asarray(looks_hi[j][1], float)
    nz = noise_model(np.asarray(looks_hi[j][3], float), np.asarray(looks_lo[j][3], float), s)
    o = detect(looks_hi, j, nz, s)
    rng, _ = _truth_arrays(truth, j, c)
    W = rng.shape[1]
    vloc, _ = local_dirs(W)
    R_r = looks_hi[j][2]
    blur = lambda im: mt._gauss(np.asarray(im, np.float64), s["blur_px"]).astype(np.float64)
    ch = derotate(blur(looks_hi[j + 1][3]), looks_hi[j + 1][2], R_r, vloc) - \
        derotate(blur(looks_hi[j - 1][3]), looks_hi[j - 1][2], R_r, vloc)
    det = o["detected"] & np.isfinite(rng)
    with np.errstate(invalid="ignore"):
        ok = np.abs(o["rho"] - 1.0 / rng) <= s["cov_z"] * o["sigma"]
    H = rng.shape[0]
    band = slice(int(H * (90 - s["lat_max_deg"]) / 180), int(H * (90 + s["lat_max_deg"]) / 180))
    ext = (-180, 180, -s["lat_max_deg"], s["lat_max_deg"])
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "axes.titlelocation": "left"})
    fig, ax = plt.subplots(2, 1, figsize=(7.2, 4.4), constrained_layout=True)
    v = float(np.nanpercentile(np.abs(ch[band]), 99))
    im = ax[0].imshow(ch[band], extent=ext, aspect="auto", cmap="RdBu_r", vmin=-v, vmax=v, interpolation="nearest")
    ax[0].set_title(f"{title}: the change between the looks 1 cm behind and 1 cm ahead, derotated")
    cb = fig.colorbar(im, ax=ax[0], fraction=0.025, pad=0.01)
    cb.set_label("intensity change", fontsize=7)
    ax[1].imshow(blur(looks_hi[j][3])[band], extent=ext, aspect="auto", cmap="gray", interpolation="nearest")
    rows, cols = np.nonzero(det)
    lon = (cols + 0.5) / W * 360 - 180
    lat = 90 - (rows + 0.5) / H * 180
    good = ok[rows, cols]
    if "zone" in o:
        rz, cz = np.nonzero(o["detected_before_zone"] & o["zone"] & np.isfinite(rng))
        ax[1].scatter((cz + 0.5) / W * 360 - 180, 90 - (rz + 0.5) / H * 180, s=0.15, c="#a0aec0", linewidths=0,
                      label="removed by the edge zone")
    ax[1].scatter(lon[good], lat[good], s=0.15, c="#2b6cb0", linewidths=0, label="truth within ±1.96σ̂")
    ax[1].scatter(lon[~good], lat[~good], s=0.4, c="#dd6b20", linewidths=0, label="outside")
    n = int(det.sum())
    ax[1].set_title(f"{n:,} features detected, {good.mean() if n else float('nan'):.1%} with the truth within ±1.96σ̂")
    ax[1].legend(loc="lower left", fontsize=7, markerscale=12, frameon=False, labelcolor="white")
    for a in ax:
        a.set_xticks([-180, -90, 0, 90, 180])
        a.set_yticks([-60, 0, 60])
        a.set_ylabel("elevation (°)")
    ax[0].set_xticklabels([])
    ax[1].set_xticklabels(["behind", "left", "ahead", "right", "behind"])
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    return out_png
