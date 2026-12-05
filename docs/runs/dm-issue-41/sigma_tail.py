"""#41, P-D19 (Luiz, 2026-12-04, in Chat: "Yes, I agree"): where is the tail of T0's errors on R3, and can a flag the
tracker can compute remove it, so that M2+Q refitted on what is kept meets both of T0a's bars with margin? A diagnostic
on R3 (development): it reads the truth to measure, judges nothing on the fresh path and changes no setting.

Under R3's pooled M2+Q fit (sigma_model_r3.json), z = (rho^ - rho) / sigma^ has a core about 0.6 sigma^ wide and 1.7 %
of the features beyond 3 sigma^ (a Gaussian: 0.27 %), the same in every decile of precision (Code, 1d0eaf4). So a
sigma^ that is honest at 95 % leaves the sigma^-halved control at ~81 %.

1. T0 on R3, as stage16 runs it (it must reproduce stage16_T0.json on each path), with, per tracked feature:
   - the observables, which the tracker has without the truth:
       grad   |the window's final gradient| per px, relative to rho (the tracker's "grad");
       q_max  the largest q over the accepted rungs;
       last   the last accepted rung (4, 8, 16, 32, 64 cm);
       jump   the spread of ln rho^ over the tracked features within 4 px in the reference image (a depth edge seen in
              the tracker's own estimates);
   - the truth's classes, to explain and not to flag: a true depth edge within 2 px and within 4 px, the window's
     smallest visible share over the accepted rungs (Code's t0_tail.py), the surface (the floor, the beams, the rest),
     the path.
2. M2+Q fitted on all the tracked features (as sigma_model.py; it must give sigma_model_r3.json's c and a); the tail is
   |z| > 3. For every class and observable bin: its share of the features, of the tail, and its tail rate.
3. The flags, each removing the features above a threshold (or the short tracks), declared here before the run:
       grad > 0.05, 0.03, 0.02, 0.015, 0.01;  q_max > 1.3, 1.2, 1.1, 1.0;  last <= 4, 8, 16 cm;  jump > 0.20, 0.10, 0.05;
   and every pair of: grad > 0.03, grad > 0.02, q_max > 1.2, last <= 4 cm, last <= 8 cm, jump > 0.10.
   For each: M2+Q refitted by maximum likelihood on the features kept, its calibration at 1.96 sigma^ and halved,
   pooled, and with the kept features' pooled fit frozen on each path; the spreads over deciles and last rungs.
4. A flag WORKS if it removes at most 20 % of the tracked features (pooled) and, refitted on what it keeps:
       pooled:               calibrated >= 93 % and halved <= 77 % (a margin of 3 points under P-D16's 80 %);
       each path, frozen:    calibrated >= 93 % and halved <  80 %.
   Control (must fail), for each working flag: the same share removed at random (a fixed seed) does not work; a flag
   whose control does not fail is not eligible. The selected flag is the eligible one that removes the fewest
   features. If the tracked features meet the bars with no flag, none is selected (none is needed). If no flag is
   eligible, the tail is not separable by these observables: none is selected, and the halved bar comes back to Luiz
   (#41, P-D19).
5. Beside them, never selectable: the truth's removals (every feature within 2 or 4 px of a true depth edge, every
   window not always visible, the turn's floor, and their unions): what removing each known cause would do with
   perfect identification, an upper bound on what any flag could reach.

    .venv/bin/python docs/runs/dm-issue-41/sigma_tail.py --r3 --workers 12 --out docs/runs/dm-issue-41/sigma-model/sigma_tail_r3.txt
    .venv/bin/python docs/runs/dm-issue-41/sigma_tail.py --rooms 3 30 --chat --out /tmp/sigma_tail_rooms.txt   (plumbing)
"""
import argparse
import itertools
import json
import multiprocessing as mp
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "external" / "fov-render"))
from deep import mflow as mf, msigma as ms, mtrack as mk  # noqa: E402

RECORD = "docs/runs/dm-issue-41/stage16_T0.json"
SIGMA_RECORD = "docs/runs/dm-issue-41/sigma-model/sigma_model_r3.json"
R3 = {"straight": ("runs/r3-straight", "runs/r3-straight-1024"), "turn": ("runs/r3-turn", "runs/r3-turn-1024")}
FLOOR, BEAMS = 178, 110
CAND = "M2+Q"
JUMP_HALF = 4
TAIL_Z = 3.0
MAX_REMOVED = 0.20
POOLED_CAL, POOLED_HALF = 0.93, 0.77
PATH_CAL, PATH_HALF = 0.93, 0.80
SINGLES = ([("grad", ">", g) for g in (0.05, 0.03, 0.02, 0.015, 0.01)] +
           [("q_max", ">", q) for q in (1.3, 1.2, 1.1, 1.0)] +
           [("last_cm", "<=", c) for c in (4, 8, 16)] +
           [("jump", ">", x) for x in (0.20, 0.10, 0.05)])
PAIR_BASE = [("grad", ">", 0.03), ("grad", ">", 0.02), ("q_max", ">", 1.2), ("last_cm", "<=", 4), ("last_cm", "<=", 8),
             ("jump", ">", 0.10)]
CTX = {}
lines = []


def say(m=""):
    print(m, flush=True)
    lines.append(m)


def edge_within(rng, r):
    """A true depth edge within r px (t0_cause.py's)."""
    mx, mn = np.zeros(rng.shape), np.full(rng.shape, np.inf)
    for dr in range(-r, r + 1):
        for dc in range(-r, r + 1):
            sh = mf._shift(rng, dr, dc)
            mx, mn = np.fmax(mx, sh), np.fmin(mn, sh)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (mx / mn) > mf.mt.EDGE_RATIO


def depth_jump(rows, cols, rho, tracked, shape, h=JUMP_HALF):
    """The spread of ln rho^ over the tracked features within h px (max - min; 0 where alone)."""
    L = np.full(shape, np.nan)
    m = tracked & np.isfinite(rho) & (rho > 0)
    L[rows[m], cols[m]] = np.log(rho[m])
    hi = mf._maxf(np.where(np.isfinite(L), L, -np.inf), h)
    lo = -mf._maxf(np.where(np.isfinite(L), -L, -np.inf), h)
    j = hi - lo
    out = j[rows, cols]
    return np.where(np.isfinite(out), out, 0.0)


def observables(tr, rows, cols, shape):
    tracked = (tr["rungs"] >= 1) & np.isfinite(tr["rho"])
    q = np.where(np.isfinite(tr["q"]), tr["q"], -np.inf).max(1)
    last = np.array([0] + list(mk.TRACK["rungs_cm"]))[tr["rungs"]]
    return {"grad": np.hypot(tr["grad"][:, 0], tr["grad"][:, 1]), "q_max": np.where(np.isfinite(q), q, np.nan),
            "last_cm": last.astype(float), "jump": depth_jump(rows, cols, tr["rho"], tracked, shape)}


KEYS = ("rho", "sigma", "sigma_noise", "rungs", "stop", "q", "J", "z0", "v0", "zk", "Ck")


# ================================================================================================= R3 (Code)
def one_reference(j):
    from deep import oracle as orc, sensor as sn
    hi, lo, truth, s, L1 = (CTX[k] for k in ("hi", "lo", "truth", "s", "L1"))
    _, c, R, I, _ = hi[j]
    c = np.asarray(c, float)
    nz = mf.noise_model(np.asarray(I, float), np.asarray(lo[j][3], float), mf.SETTINGS_B)
    o = mf.detect(hi, j, nz, mf.SETTINGS_B)
    rng = mk._truth_range(truth, j, c)
    keep = o["detected"] & (o["rho"] > 0)
    r_, c_ = np.nonzero(keep)
    rt = 1.0 / rng[r_, c_]
    hit = np.isfinite(rt)
    r_, c_, rt = r_[hit], c_[hit], rt[hit]
    seeds = {"rows": r_, "cols": c_, "rho0": o["rho"][r_, c_], "sig0": o["sigma"][r_, c_],
             "sig0_noise": o["sigma_noise"][r_, c_]}
    tr = mk.track_reference(hi, j, nz, seeds, s=s, mode="oracle", truth_rho=rt)
    H, W = rng.shape
    rj = orc.record(L1[j][0])
    iid = np.asarray(rj.instance_id).reshape(H, W)[r_, c_]
    # the window's smallest visible share over the accepted rungs (Code's t0_tail.py)
    fan = sn.SlitFan(width=W)
    pos = rj.position_w.astype(np.float64).reshape(H, W, 3)
    win = np.stack([pos[np.clip(r_ + dr, 0, H - 1), (c_ + dc) % W] for dr, dc in mk._offsets(2)], 1)
    fin = np.all(np.isfinite(win), 2)
    minvis = np.ones(len(r_))
    for ir, kcm in enumerate(s["rungs_cm"]):
        act = tr["rungs"] > ir
        if not act.any() or j + kcm >= len(L1):
            continue
        reck = orc.record(L1[j + kcm][0])
        Pw = win[act].reshape(-1, 3)
        ok = np.all(np.isfinite(Pw), 1)
        v = np.zeros(len(Pw), bool)
        v[ok] = orc.visible(reck, np.asarray(L1[j + kcm][1], float), np.asarray(L1[j + kcm][2], float), Pw[ok], fan)
        v = v.reshape(-1, 25)
        frac = (v & fin[act]).sum(1) / np.maximum(fin[act].sum(1), 1)
        minvis[act] = np.minimum(minvis[act], frac)
    return {"j": np.full(len(r_), j), "rt": rt, "iid": iid, "psi": o["psi"][r_, c_], "rng": rng[r_, c_],
            "edge2": edge_within(rng, 2)[r_, c_], "edge4": edge_within(rng, 4)[r_, c_], "minvis": minvis,
            **observables(tr, r_, c_, (H, W)), **{k: tr[k] for k in KEYS}}


def load_r3(a):
    from deep import assess as asx, e2e, oracle as orc
    s = dict(mk.TRACK)
    rec0 = json.loads(Path(RECORD).read_text())
    assert json.loads(json.dumps(s)) == rec0["settings"], "TRACK differs from the T0 record's settings"
    checks, P = [], {}
    for name, (r128, r1024) in R3.items():
        _, L = orc.load(r128)
        refs = asx.references(len(L))
        l128, truth, _, _ = e2e.render_path(r128, refs=refs)
        l1024, _, _, _ = e2e.render_path(r1024, refs=refs)
        _, L1 = orc.load(r1024)
        CTX.update(hi=l1024, lo=l128, truth=truth, s=s, L1=L1)
        t0 = time.perf_counter()
        with ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context("fork")) as ex:
            parts = list(ex.map(one_reference, refs))
        Q = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        Q["path"] = np.full(len(Q["rt"]), name)
        tracked = (Q["rungs"] >= 1) & np.isfinite(Q["rho"])
        cal = np.abs(Q["rho"] - Q["rt"]) <= 1.96 * Q["sigma"]
        r0 = rec0["paths"][name]["calibration"]["T0"]
        repro = {"tracked": [int(tracked.sum()), r0["tracked"]],
                 "calibrated_1.5%": [float(cal[tracked].mean()), r0["calibrated"]]}
        ok = repro["tracked"][0] == repro["tracked"][1] and abs(repro["calibrated_1.5%"][0] - r0["calibrated"]) < 1e-12
        checks.append({"check": f"T0 on R3 {name} reproduces {RECORD}", "ok": ok, "value": repro})
        say(f"== R3 {name}: T0 and the observables {time.perf_counter() - t0:.0f} s; reproduces {RECORD}: {ok} {repro}")
        if not ok:
            raise SystemExit(f"T0 on R3 {name} does not reproduce {RECORD}: stop and report (#41)")
        P[name] = Q
    A = {k: np.concatenate([P[n][k] for n in P]) for k in P["straight"]}
    A["surface"] = np.where(A["iid"] == FLOOR, "the floor", np.where(A["iid"] == BEAMS, "the beams", "the rest"))
    return A, checks


# ================================================================================================= the rooms (plumbing)
def load_rooms(a):
    from deep import straight as st
    parts = []
    for f_hi in a.rooms:
        room = mf.RoomLooks("line", K=130, cache="runs/stage15-dry/room", noise=False, f_hi=f_hi, ss=4)
        sig = st.DRY_NOISE["1024"]
        hi, lo = mk._room_imgs(room, sig, 1), mk._room_imgs(room, sig * np.sqrt(8), 2)
        j = 50
        nz = mf.noise_model(np.asarray(hi[j][3], float), np.asarray(lo[j][3], float), mf.SETTINGS_B)
        o = mf.detect(hi, j, nz, mf.SETTINGS_B)
        c, _ = room.pose(j)
        rng = mk._truth_range({j: room.truth(j)}, j, c)
        det = o["detected"] & (o["rho"] > 0) & np.isfinite(rng)
        r_, c_ = np.nonzero(det)
        if len(r_) > a.seeds:
            sel = np.sort(np.random.default_rng(0).choice(len(r_), a.seeds, replace=False))
            r_, c_ = r_[sel], c_[sel]
        rt = 1.0 / rng[r_, c_]
        seeds = {"rows": r_, "cols": c_, "rho0": o["rho"][r_, c_], "sig0": o["sigma"][r_, c_],
                 "sig0_noise": o["sigma_noise"][r_, c_]}
        tr = mk.track_reference(hi, j, nz, seeds, s=dict(mk.TRACK), mode="oracle", truth_rho=rt)
        n = len(r_)
        parts.append({"j": np.full(n, j), "rt": rt, "iid": np.full(n, -1), "psi": o["psi"][r_, c_], "rng": rng[r_, c_],
                      "edge2": edge_within(rng, 2)[r_, c_], "edge4": edge_within(rng, 4)[r_, c_], "minvis": np.ones(n),
                      **observables(tr, r_, c_, rng.shape), **{k: tr[k] for k in KEYS},
                      "path": np.full(n, f"room f_hi {f_hi:g}")})
    A = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    A["surface"] = np.full(len(A["rt"]), "the room")
    return A, []


# ================================================================================================= the analysis
def flag_mask(A, flag):
    key, op, thr = flag
    x = A[key]
    return (x > thr) if op == ">" else (x <= thr)


def flag_name(flags):
    return " or ".join(f"{k} {op} {t:g}" for k, op, t in flags)


def assess(A, tracked, keep, cache_all):
    """M2+Q refitted on the kept features; pooled, and frozen on each path."""
    f = ms.fit(A, A["rt"], keep, CAND, gls_cache=cache_all)
    params = tuple(f["params"][k] for k in ms.PARAMS[ms.CANDIDATES[CAND][0]])
    rho, sig, _ = ms.apply(A, CAND, params, gls_cache=cache_all)
    z = np.abs(rho - A["rt"]) / sig
    out = {"params": f["params"], "kept": int(keep.sum()), "removed_share": float(1 - keep.sum() / tracked.sum()),
           "pooled": {"calibrated": float(np.mean(z[keep] <= ms.Z95)), "halved": float(np.mean(z[keep] <= ms.Z_HALF)),
                      "tail_3": float(np.mean(z[keep] > TAIL_Z))}, "paths": {}}
    for p in np.unique(A["path"]):
        m = keep & (A["path"] == p)
        out["paths"][str(p)] = {"kept": int(m.sum()), "calibrated": float(np.mean(z[m] <= ms.Z95)),
                                "halved": float(np.mean(z[m] <= ms.Z_HALF))}
    rho0, var0 = cache_all[("gls", True)]
    noise_rel = np.sqrt(var0) / np.abs(rho0)
    c = ms.calibration(rho - A["rt"], sig, keep, noise_rel, A["rungs"], ms.deciles(noise_rel, keep))
    out["spread_deciles"], out["spread_rungs"] = c["spread_deciles"], c["spread_rungs"]
    out["by_rung"] = {int(k): v for k, v in c["by_rung"].items()}
    po = out["pooled"]
    out["works"] = bool(out["removed_share"] <= MAX_REMOVED and po["calibrated"] >= POOLED_CAL
                        and po["halved"] <= POOLED_HALF
                        and all(v["calibrated"] >= PATH_CAL and v["halved"] < PATH_HALF for v in out["paths"].values()))
    return out


def fmt(r):
    p = r["pooled"]
    paths = "; ".join(f"{k} {v['calibrated']:.3f}/{v['halved']:.3f}" for k, v in r["paths"].items())
    return (f"removed {r['removed_share']:.1%}; c {r['params']['c']:.4f}, a {r['params']['a']:.4f}; pooled "
            f"{p['calibrated']:.3f}/{p['halved']:.3f} (|z|>3 {p['tail_3']:.2%}); {paths}; spread "
            f"{ms._f(r['spread_deciles'])}/{ms._f(r['spread_rungs'])}; {'WORKS' if r['works'] else 'no'}")


def analyse(A, rec):
    tracked = (A["rungs"] >= 1) & np.isfinite(A["rho"]) & np.isfinite(A["rt"])
    cache = {}
    base = assess(A, tracked, tracked, cache)
    rec["all_tracked"] = base
    say(f"-- M2+Q on all {int(tracked.sum()):,} tracked features: {fmt(base)}")
    params = tuple(base["params"][k] for k in ms.PARAMS[ms.CANDIDATES[CAND][0]])
    rho, sig, _ = ms.apply(A, CAND, params, gls_cache=cache)
    z = np.abs(rho - A["rt"]) / sig
    tail = tracked & (z > TAIL_Z)
    say(f"-- the tail (|z| > {TAIL_Z:g}): {int(tail.sum()):,} features, {tail.sum() / tracked.sum():.2%} of the tracked")
    # 2. where the tail is
    classes = {"path": {str(p): A["path"] == p for p in np.unique(A["path"])},
               "surface": {str(p): A["surface"] == p for p in np.unique(A["surface"])},
               "true depth edge": {"within 2 px": A["edge2"], "within 3-4 px": A["edge4"] & ~A["edge2"],
                                   "none within 4 px": ~A["edge4"]},
               "window visible (smallest share)": {"< 0.8": A["minvis"] < 0.8, "0.8-1": (A["minvis"] >= 0.8) &
                                                   (A["minvis"] < 1), "1 (always)": A["minvis"] >= 1},
               "last rung": {f"{c} cm": A["last_cm"] == c for c in mk.TRACK["rungs_cm"]},
               "grad": {f"{lo:g}-{hi:g}": (A["grad"] >= lo) & (A["grad"] < hi) for lo, hi in
                        ((0, 0.005), (0.005, 0.01), (0.01, 0.02), (0.02, 0.03), (0.03, 0.05), (0.05, np.inf))},
               "q_max": {f"{lo:g}-{hi:g}": (A["q_max"] >= lo) & (A["q_max"] < hi) for lo, hi in
                         ((0, 0.8), (0.8, 1.0), (1.0, 1.1), (1.1, 1.2), (1.2, 1.3), (1.3, 1.6))},
               "jump": {f"{lo:g}-{hi:g}": (A["jump"] >= lo) & (A["jump"] < hi) for lo, hi in
                        ((0, 0.02), (0.02, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, np.inf))}}
    rec["where"] = {}
    for cname, bins in classes.items():
        say(f"   {cname}: bin, share of tracked, share of the tail, tail rate (all: {tail.sum() / tracked.sum():.2%})")
        rec["where"][cname] = {}
        for b, m in bins.items():
            m = m & tracked
            if not m.any():
                continue
            r = {"share_tracked": float(m.sum() / tracked.sum()), "share_tail": float((m & tail).sum() / max(tail.sum(), 1)),
                 "tail_rate": float((m & tail).sum() / m.sum())}
            rec["where"][cname][b] = r
            say(f"      {b:>16}: {r['share_tracked']:.1%}, {r['share_tail']:.1%}, {r['tail_rate']:.2%}")
    # 3-4. the flags
    flags = [(f,) for f in SINGLES] + list(itertools.combinations(PAIR_BASE, 2))
    rec["flags"] = {}
    say(f"-- the flags (M2+Q refitted on what each keeps; works: removes <= {MAX_REMOVED:.0%}, pooled >= "
        f"{POOLED_CAL:.0%} / <= {POOLED_HALF:.0%}, each path >= {PATH_CAL:.0%} / < {PATH_HALF:.0%}):")
    for fl in flags:
        m = np.zeros(len(A["rt"]), bool)
        for f in fl:
            m |= flag_mask(A, f)
        keep = tracked & ~m
        if keep.sum() < 1000:
            continue
        r = assess(A, tracked, keep, cache)
        r["tail_removed_share"] = float((tail & m).sum() / max(tail.sum(), 1))
        rec["flags"][flag_name(fl)] = r
        say(f"   {flag_name(fl):>34}: tail removed {r['tail_removed_share']:.1%}; {fmt(r)}")
    # the truth's removals: what removing each known cause would do, with perfect identification (explanatory upper
    # bounds; never selectable, the tracker cannot compute them)
    truth_rm = {"true depth edge within 2 px": A["edge2"], "true depth edge within 4 px": A["edge4"],
                "window not always visible": A["minvis"] < 1,
                "edge within 4 px or not always visible": A["edge4"] | (A["minvis"] < 1)}
    if "turn" in set(A["path"].tolist()):
        tf = (A["path"] == "turn") & (A["surface"] == "the floor")
        truth_rm["the turn's floor (gloss)"] = tf
        truth_rm["edge within 4 px or not always visible or the turn's floor"] = A["edge4"] | (A["minvis"] < 1) | tf
    rec["truth_removals"] = {}
    say("-- the truth's removals (explanatory upper bounds, never selectable):")
    for k, m in truth_rm.items():
        keep = tracked & ~m
        if keep.sum() < 1000:
            continue
        r = assess(A, tracked, keep, cache)
        r["tail_removed_share"] = float((tail & m).sum() / max(tail.sum(), 1))
        rec["truth_removals"][k] = r
        say(f"   {k:>34}: tail removed {r['tail_removed_share']:.1%}; {fmt(r)}")
    # the control: the same share removed at random must not work, for every working flag
    working = {k: v for k, v in rec["flags"].items() if v["works"]}
    rec["controls"] = {}
    for k, v in working.items():
        rnd = np.random.default_rng(41).random(len(A["rt"])) < v["removed_share"] * tracked.sum() / len(A["rt"])
        keep = tracked & ~rnd
        r = assess(A, tracked, keep, cache)
        rec["controls"][k] = {"random_removed_share": r["removed_share"], "pooled": r["pooled"], "paths": r["paths"],
                              "works": r["works"], "control_fails": not r["works"]}
        say(f"   control for {k}: the same share at random: {fmt(r)} -> "
            f"{'fails, as it must' if not r['works'] else 'DOES NOT FAIL'}")
    eligible = {k: v for k, v in working.items() if rec["controls"][k]["control_fails"]}
    if base["works"]:
        sel, why = None, "the tracked features already meet the bars without a flag: none is needed"
    elif eligible:
        sel = min(eligible, key=lambda k: eligible[k]["removed_share"])
        why = (f"the working flag whose random control fails that removes the fewest features "
               f"({eligible[sel]['removed_share']:.1%}); M2+Q refitted on what it keeps: {eligible[sel]['params']}")
    else:
        sel, why = None, ("no flag works with a control that fails: the tail is not separable by these observables; "
                          "the halved bar comes back to Luiz (P-D19)")
    rec["selected"], rec["selection"] = sel, why
    say(f"== selected: {sel}: {why}")
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r3", action="store_true")
    ap.add_argument("--rooms", nargs="*", type=float, default=None)
    ap.add_argument("--seeds", type=int, default=4000)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--chat", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t0 = time.perf_counter()
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "deep", "motion"], capture_output=True, text=True,
                                cwd=ROOT).stdout.strip())
    A, checks = load_r3(a) if a.r3 else load_rooms(a)
    rec = {"script": "docs/runs/dm-issue-41/sigma_tail.py", "mode": "r3" if a.r3 else "rooms", "candidate": CAND,
           "checks": checks, "criteria": {"max_removed": MAX_REMOVED, "pooled": [POOLED_CAL, POOLED_HALF],
                                          "each_path": [PATH_CAL, PATH_HALF], "tail_z": TAIL_Z}}
    analyse(A, rec)
    if a.r3:
        f0 = json.loads(Path(SIGMA_RECORD).read_text())["fitted"][CAND]
        got = rec["all_tracked"]["params"]
        ok = all(abs(got[k] - f0[k]) <= 1e-12 for k in f0)
        rec["checks"].append({"check": f"M2+Q on all tracked features gives {SIGMA_RECORD}'s fit", "ok": ok,
                              "value": {"here": got, "record": f0}})
        say(f"== M2+Q's fit equals {SIGMA_RECORD}'s: {ok} ({got} / {f0})")
        Path("runs/s16-logs").mkdir(parents=True, exist_ok=True)
        np.savez_compressed("runs/s16-logs/sigma_tail_arrays.npz", **{k: v for k, v in A.items() if k not in ("zk", "Ck")})
    rec.update({"computed_by": {"deep-motion": {"commit": git, "deep_motion_clean": not dirty}},
                "machine": "Chat sandbox" if a.chat else "as run", "seconds": round(time.perf_counter() - t0, 1)})
    say(f"== {rec['seconds']} s; deep-motion {git[:7]} (deep/, motion/ clean: {not dirty})")
    if a.out:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n".join(lines) + "\n")
        out.with_suffix(".json").write_text(json.dumps(rec, indent=1, default=float))
    return 0 if all(c["ok"] for c in rec["checks"]) else 1


if __name__ == "__main__":
    sys.exit(main())
