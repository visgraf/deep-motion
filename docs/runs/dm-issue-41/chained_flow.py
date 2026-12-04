"""#41, the chained flow (the handoff of 2026-12-04, in parallel with P-D19): MF1 at many positions along the path, at
the reference point's predicted pixel, each converted to the reference's rho and fused. Do its errors average down
(about 5.5 % / sqrt(N) if they were independent: ~1 % at N ~ 30), or does a systematic part remain (MF1 read +1.5 %
on far surfaces, #38)? Chat sandbox, synthetic rooms (ray-cast), not gated; it reads the truth and judges nothing.

At reference j = 50 on the straight path, MF1b's seeds (4,000) are followed through positions p = j, j + 1, ...,
j + N - 1 (1 cm apart). At each p MF1b (deep/mflow.py's detect, SETTINGS_B, unchanged) runs on the whole look with its
own noise model (looks p +/- 1, +/- 2 cm), and the seed is read where MF1 says the reference point is:
    rho_r <- the inverse range along the reference ray of the point that MF1 at p sees in the direction of the
             current estimate's point (X = c_r + d_r / rho_r): Y = c_p + u / rho_p(x_p), u = (X - c_p) / |X - c_p|,
             rho_p bilinear at X's pixel x_p, then rho_r = 1 / ((Y - c_r) . d_r);
iterated three times from the current estimate (a fixed point: the point on the reference ray whose projection's MF1
depth agrees with it). A position counts only where MF1 detected all four pixels around x_p. Its noise variance is
MF1's noise part converted by d rho_r / d rho_p (finite differences).
The fusion is inverse-variance over the positions so far. Two predictions:
    "oracle":  the iterations start at the truth (the prediction is perfect; only MF1's own error remains),
    "chained": they start at the fused estimate of the positions before p (the seed's own MF1 at p = j first).
Also, every position on clean images (the noise-free MF1: its systematic part alone), and positions 5 cm apart
(j, j + 5, ...: disjoint looks, so independent noise) beside the 1 cm ones (whose looks overlap: correlated noise).
For comparison: T0 and T1 (deep/mtrack.py, TRACK) on the same seeds.

Rooms: MF1's band-limited room (f_hi 3 /m) and the detailed one (f_hi 30 /m), both ss 4; and the detailed room with
V4's view-dependent sheen (amplitude 0.15) on every look, where the tracker's matches are biased (#41, P-D18 item 1).

    .venv/bin/python docs/runs/dm-issue-41/chained_flow.py --rooms 3 30 --sheen 30 --out docs/runs/dm-issue-41/chained-flow/chained_flow.txt
"""
import argparse
import json
import multiprocessing as mp
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from deep import mflow as mf, mtrack as mk, straight as st  # noqa: E402

NS = (1, 2, 4, 8, 16, 30)
NS_DISJOINT = (1, 2, 3, 4, 5, 6)
ITERS = 3
RANGE_BINS = {"< 2 m": (0.0, 2.0), "2-3 m": (2.0, 3.0), ">= 3 m": (3.0, 99.0)}
SHEEN = 0.15
lines = []
CTX = {}


def say(m=""):
    print(m, flush=True)
    lines.append(m)


def mf1_maps(L, p, lo, s=mf.SETTINGS_B):
    nz = mf.noise_model(np.asarray(L[p][3], float), np.asarray(lo[p][3], float), s)
    o = mf.detect(L, p, nz, s)
    return {"rho": o["rho"], "sn": o["sigma_noise"], "det": o["detected"].astype(np.float64), "c": np.asarray(L[p][1], float),
            "R": np.asarray(L[p][2], float)}


def _maps_at(p):
    mn = mf1_maps(CTX["hi"], p, CTX["lo"])
    mc = mf1_maps(CTX["clean"], p, CTX["lo"])
    mc["sn"] = mn["sn"]                       # the noise part for the weights: the noisy one's
    return mn, mc


def read(mp_, c_r, d_r, rho_r):
    """The fixed point at position p from rho_r: (rho_r', variance of rho_r' from MF1's noise part, valid)."""
    np.seterr(invalid="ignore", divide="ignore")
    W = mp_["rho"].shape[1]
    rr = rho_r.copy()
    ok = np.isfinite(rr) & (rr > 0)
    for _ in range(ITERS):
        X = c_r + d_r / np.where(ok, rr, 1.0)[:, None]
        u = X - mp_["c"]
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        row, col = mf.pixel_of(u @ mp_["R"], W)
        rp = mf.bilinear(np.nan_to_num(mp_["rho"], nan=0.0), row, col)
        dt = mf.bilinear(np.where(np.isfinite(mp_["rho"]), mp_["det"], 0.0), row, col)
        ok = ok & (dt >= 1 - 1e-9) & (rp > 0)
        Y = mp_["c"] + u / np.where(ok, rp, 1.0)[:, None]
        new = 1.0 / np.einsum("ni,ni->n", Y - c_r, d_r)
        ok = ok & np.isfinite(new) & (new > 0)
        rr = np.where(ok, new, rr)
    # noise: MF1's noise part at x_p, through d rho_r / d rho_p (at the last direction u)
    sn = mf.bilinear(np.nan_to_num(mp_["sn"], nan=np.inf), row, col)
    eps = 1e-4 * rp
    f = lambda r: 1.0 / np.einsum("ni,ni->n", mp_["c"] + u / r[:, None] - c_r, d_r)
    dd = (f(rp + eps) - f(rp - eps)) / (2 * eps)
    var = (dd * sn) ** 2
    ok = ok & np.isfinite(var) & (var > 0)
    return np.where(ok, rr, np.nan), np.where(ok, var, np.nan), ok


def summary(e_rel, m):
    e = e_rel[m]
    if len(e) < 30:
        return {"n": int(len(e))}
    return {"n": int(len(e)), "median_abs": float(np.median(np.abs(e))), "p90_abs": float(np.percentile(np.abs(e), 90)),
            "p95_abs": float(np.percentile(np.abs(e), 95)), "median_signed": float(np.median(e)),
            "robust_sd": float(1.4826 * np.median(np.abs(e - np.median(e))))}


def run_room(f_hi, sheen, n_seeds, positions, j=50, cache="runs/stage15-dry/room", workers=2):
    room = mf.RoomLooks("line", K=130, cache=cache, noise=False, f_hi=f_hi, ss=4)
    sig = st.DRY_NOISE["1024"]
    hi, lo = mk._room_imgs(room, sig, 1, sheen=sheen), mk._room_imgs(room, sig * np.sqrt(8), 2, sheen=sheen)
    clean = mk._room_imgs(room, 0.0, 0, sheen=sheen)
    c_r, R_r = (np.asarray(x, float) for x in room.pose(j))
    P, idx = room.truth(j)
    rng = mk._truth_range({j: (P, idx)}, j, c_r)
    t0 = time.perf_counter()
    m0 = mf1_maps(hi, j, lo)
    nz = mf.noise_model(np.asarray(hi[j][3], float), np.asarray(lo[j][3], float), mf.SETTINGS_B)
    o = mf.detect(hi, j, nz, mf.SETTINGS_B)
    det = o["detected"] & (o["rho"] > 0) & np.isfinite(rng)
    r_, c_ = np.nonzero(det)
    if len(r_) > n_seeds:
        sel = np.sort(np.random.default_rng(0).choice(len(r_), n_seeds, replace=False))
        r_, c_ = r_[sel], c_[sel]
    rt = 1.0 / rng[r_, c_]
    rng_m = rng[r_, c_]
    vloc, _ = mf.local_dirs(room.W)
    d_r = vloc[r_, c_] @ R_r.T
    n = len(r_)
    seeds = {"rows": r_, "cols": c_, "rho0": o["rho"][r_, c_], "sig0": o["sigma"][r_, c_],
             "sig0_noise": o["sigma_noise"][r_, c_]}
    # the tracker on the same seeds
    trk = {}
    for label, mode in (("T0", "oracle"), ("T1", "real")):
        tr = mk.track_reference(hi, j, nz, seeds, s=dict(mk.TRACK), mode=mode, truth_rho=rt if mode == "oracle" else None)
        m = (tr["rungs"] >= 1) & np.isfinite(tr["rho"])
        trk[label] = (tr["rho"] / rt - 1, m)
    # MF1 at each position, noisy and clean (forked workers: the looks' noise is seeded per look, so each worker draws
    # the same images)
    maps = {}
    CTX.update(hi=hi, lo=lo, clean=clean)
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as ex:
        for p, (mn, mc) in zip(positions, ex.map(_maps_at, positions)):
            maps[("noisy", p)], maps[("clean", p)] = mn, mc
    secs = time.perf_counter() - t0
    out = {"seeds": n, "seconds_mf1": round(secs, 1), "positions": list(positions), "fused": {}, "per_position": {}}
    # per position (oracle prediction): MF1's own error at each p, noisy and clean
    per = {}
    for img in ("noisy", "clean"):
        E, V = np.full((len(positions), n), np.nan), np.full((len(positions), n), np.nan)
        for i, p in enumerate(positions):
            rr, vv, ok = read(maps[(img, p)], c_r, d_r, rt.copy())
            E[i], V[i] = rr, vv
        per[img] = (E, V)
        e = E / rt[None, :] - 1
        out["per_position"][img] = {int(p): summary(e[i], np.isfinite(e[i])) for i, p in enumerate(positions)}
    # chained: from the seed, each position read at the fused estimate so far
    E, V = np.full((len(positions), n), np.nan), np.full((len(positions), n), np.nan)
    cur = seeds["rho0"].copy()
    num, den = np.zeros(n), np.zeros(n)
    for i, p in enumerate(positions):
        rr, vv, ok = read(maps[("noisy", p)], c_r, d_r, cur)
        E[i], V[i] = rr, vv
        num += np.where(ok, rr / vv, 0.0)
        den += np.where(ok, 1.0 / vv, 0.0)
        cur = np.where(den > 0, num / np.maximum(den, 1e-300), cur)
    per["chained"] = (E, V)

    def fuse(E, V, sel):
        w = np.where(np.isfinite(E[sel]) & np.isfinite(V[sel]), 1.0 / V[sel], 0.0)
        cnt = (w > 0).sum(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.sum(np.nan_to_num(E[sel]) * w, 0) / w.sum(0)
        return r, cnt

    for label, (E, V) in (("oracle, noisy", per["noisy"]), ("oracle, clean", per["clean"]), ("chained, noisy", per["chained"])):
        out["fused"][label] = {}
        for N in NS:
            if N > len(positions):
                continue
            r, cnt = fuse(E, V, slice(0, N))
            e = r / rt - 1
            full = cnt >= max(1, int(0.8 * N))                      # MF1 detected it at >= 80 % of the positions
            row = {"all": summary(e, full), "positions_used_median": float(np.median(cnt[full])) if full.any() else None,
                   "by_range": {k: summary(e, full & (rng_m >= lo_) & (rng_m < hi_)) for k, (lo_, hi_) in RANGE_BINS.items()}}
            out["fused"][label][f"1 cm, N {N}"] = row
        dis = [i for i, p in enumerate(positions) if (p - positions[0]) % 5 == 0]
        for N in NS_DISJOINT:
            if N > len(dis):
                continue
            r, cnt = fuse(E, V, dis[:N])
            e = r / rt - 1
            full = cnt >= max(1, int(0.8 * N))
            out["fused"][label][f"5 cm, N {N}"] = {"all": summary(e, full),
                                                   "by_range": {k: summary(e, full & (rng_m >= lo_) & (rng_m < hi_))
                                                                for k, (lo_, hi_) in RANGE_BINS.items()}}
    out["tracker"] = {k: {"all": summary(e, m), "by_range": {b: summary(e, m & (rng_m >= lo_) & (rng_m < hi_))
                                                              for b, (lo_, hi_) in RANGE_BINS.items()}}
                      for k, (e, m) in trk.items()}
    out["seed"] = {"all": summary(seeds["rho0"] / rt - 1, np.ones(n, bool))}
    return out


def show(name, r):
    say(f"== room {name}: {r['seeds']} seeds at reference 50; MF1 at {len(r['positions'])} positions "
        f"({r['seconds_mf1']:.0f} s)")
    f = lambda x: "-" if x is None else f"{x:.4f}"
    s0 = r["seed"]["all"]
    say(f"  the seed (MF1b at p = 50): median |e| {f(s0.get('median_abs'))}, signed {f(s0.get('median_signed'))}")
    for k, v in r["tracker"].items():
        a = v["all"]
        say(f"  {k} (the tracker): n {a['n']}, median |e| {f(a.get('median_abs'))}, 95th {f(a.get('p95_abs'))}, signed "
            f"{f(a.get('median_signed'))}; by range " + "; ".join(f"{b} {f(x.get('median_signed'))}/{f(x.get('median_abs'))}"
                                                                  for b, x in v["by_range"].items()))
    for label, rows in r["fused"].items():
        say(f"  -- {label}: fused over N positions (features seen at >= 80 % of them): n, median |e|, 95th, signed "
            f"median, robust sd; by range signed / |e|")
        for k, v in rows.items():
            a = v["all"]
            say(f"     {k:>11}: {a['n']}, {f(a.get('median_abs'))}, {f(a.get('p95_abs'))}, {f(a.get('median_signed'))}, "
                f"{f(a.get('robust_sd'))}; " + "; ".join(f"{b} {f(x.get('median_signed'))}/{f(x.get('median_abs'))}"
                                                        for b, x in v["by_range"].items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rooms", nargs="*", type=float, default=[3.0, 30.0])
    ap.add_argument("--sheen", nargs="*", type=float, default=[30.0], help="rooms (f_hi) also run with V4's sheen")
    ap.add_argument("--positions", type=int, default=30)
    ap.add_argument("--seeds", type=int, default=4000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t0 = time.perf_counter()
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "deep", "motion"], capture_output=True, text=True,
                                cwd=ROOT).stdout.strip())
    positions = list(range(50, 50 + a.positions))
    rec = {"script": "docs/runs/dm-issue-41/chained_flow.py", "machine": "Chat sandbox", "settings_mf1": mf.SETTINGS_B,
           "rooms": {}}
    for f_hi, sh in [(f, 0.0) for f in a.rooms] + [(f, SHEEN) for f in a.sheen]:
        name = f"f_hi {f_hi:g}" + (f", sheen {sh:g}" if sh else "")
        r = run_room(f_hi, sh, a.seeds, positions, workers=a.workers)
        rec["rooms"][name] = r
        show(name, r)
    rec.update({"computed_by": {"deep-motion": {"commit": git, "deep_motion_clean": not dirty}},
                "seconds": round(time.perf_counter() - t0, 1)})
    say(f"== {rec['seconds']} s; deep-motion {git[:7]} (deep/, motion/ clean: {not dirty})")
    if a.out:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n".join(lines) + "\n")
        out.with_suffix(".json").write_text(json.dumps(rec, indent=1, default=float))


if __name__ == "__main__":
    main()
