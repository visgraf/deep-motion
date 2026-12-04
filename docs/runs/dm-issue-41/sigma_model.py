"""#41, P-D19: sigma^'s model term for MF2's tracker (a diagnostic: it reads the truth, fits on it, judges nothing and
changes no setting; TRACK is unchanged). The model is deep/msigma.py's; the candidates are #41's (2026-12-01, the
handoff of 2026-12-04):

    M0      sigma^2 = sigma_gls^2 + (t rho)^2                      TRACK's shape (t refitted; the reference)
    M1      each rung's variance + (m_px / J_k)^2 in the GLS, then + (a rho)^2
    M2      sigma^2 = sigma_gls^2 + c sigma_gls rho + (a rho)^2
    +Q      each rung's noise variance times max(1, q_k^2)

each with its parameters fitted by maximum likelihood on T0's errors, then reported as #41 asks: calibration at
1.96 sigma^ (about 95 %), sigma^ halved (near 67 %), and by decile of sigma_n / rho and by the track's last rung (flat).

Two places, one script:
  --rooms 3 30      Chat sandbox: the synthetic rooms (band-limited f_hi 3 /m, detailed f_hi 30 /m, ss 4), the straight
                    path at reference 50, MF1b's seeds (4,000), T0 on noisy images; also T0 on clean images (the model
                    error alone) and each room's fit applied to the other (frozen). Not gated.
  --r3              Code on the workstation: T0 on R3 (straight and turn) as stage16 runs it, the per-rung record added
                    (deep/mtrack.py at this commit records z0, v0, zk, Ck: recording only); it first checks that it
                    reproduces stage16_T0.json (tracked and calibrated at 1.5 % on each path), then fits on R3 pooled
                    (development) and reports per path and per surface (the floor, the beams, the rest).

Checks, each with a control that must fail (the fit's machinery; the candidates themselves are reported, not gated):
  W3  (sandbox) the tracker's own sigma_model option (deep/mtrack.py, off by default) set to TRACK's shape and term
      (M0, 1.5 %) gives TRACK's output exactly, on every key. Control: M0+Q must differ.
  W1  the refit (deep/msigma.py's gls, no model) reproduces the tracker's rho^ and sigma_noise on every tracked feature
      (max relative difference <= 1e-9). Control: the refit without the template's share between rungs (must differ by
      more than 1e-6 on some feature).
  W2  the fit recovers what it was given: errors simulated from M1+Q (m_px 0.10 px, a 0.5 %) and from M2+Q (c 0.010,
      a 0.4 %) on the record's own covariance; the fitted sigma^ within 10 % of the simulation's (rms of the log ratio
      over the features; the parameters are reported, since M2's c and a trade off along a ridge), and the simulated
      errors calibrated at 1.96 sigma^ within 95 +/- 1.5 % (halved: 67 +/- 3 %). Control: the same with the simulated
      parameters doubled; the fitted sigma^ must depart from the undoubled one by more than 10 %.

    .venv/bin/python docs/runs/dm-issue-41/sigma_model.py --rooms 3 30 --chat --out docs/runs/dm-issue-41/sigma-model/sigma_model_sandbox.txt
    .venv/bin/python docs/runs/dm-issue-41/sigma_model.py --r3 --workers 12 --out docs/runs/dm-issue-41/sigma-model/sigma_model_r3.txt
"""
import argparse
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
R3 = {"straight": ("runs/r3-straight", "runs/r3-straight-1024"), "turn": ("runs/r3-turn", "runs/r3-turn-1024")}
FLOOR, BEAMS = 178, 110                        # the floor (sol) and the beams' instance ids (Code's noise_part.py)
W1_TOL, W1_CTL = 1e-9, 1e-6
W2_TRUE = {"M1+Q": (0.10, 0.005), "M2+Q": (0.010, 0.004)}
W2_TOL, W2_CAL, W2_HALF = 0.10, 0.015, 0.03
CTX = {}
lines = []


def say(m=""):
    print(m, flush=True)
    lines.append(m)


# ================================================================================================= the checks W1, W2
def check_w1(tr, keep):
    rho, var = ms.gls(tr)
    rr = np.abs(rho - tr["rho"])[keep] / np.abs(tr["rho"][keep])
    rs = np.abs(np.sqrt(var) - tr["sigma_noise"])[keep] / tr["sigma_noise"][keep]
    v = float(max(rr.max(), rs.max()))
    rho_c, var_c = ms.gls(tr, offdiag=False)
    multi = keep & (tr["rungs"] >= 2)
    vc = float(max((np.abs(rho_c - tr["rho"]) / np.abs(tr["rho"]))[multi].max(),
                   (np.abs(np.sqrt(var_c) - tr["sigma_noise"]) / tr["sigma_noise"])[multi].max()))
    return {"check": f"W1: the refit reproduces the tracker's rho^ and sigma_noise (max rel diff <= {W1_TOL:g})",
            "ok": v <= W1_TOL, "value": v, "features": int(keep.sum()),
            "control": f"the refit without the template's share between rungs (must differ by > {W1_CTL:g})",
            "control_fails": vc > W1_CTL, "control_value": vc}


def check_w2(tr, keep, seed=7):
    """The fit recovers sigma^ per feature: rms of ln(sigma^_fit / sigma_true) over the features. The parameters
    themselves are reported: M2's c and a trade off along a ridge of the likelihood, so they are not judged one by one."""
    out = []
    for cand, p in W2_TRUE.items():
        names = ms.PARAMS[ms.CANDIDATES[cand][0]]
        res = {}
        for label, pp in (("as given", p), ("doubled", tuple(2 * x for x in p))):
            sim, truth = ms.simulate(tr, cand, pp, np.random.default_rng(seed))
            f = ms.fit(sim, truth, keep, cand)
            q = tuple(f["params"][k] for k in names)
            rho, sig, _ = ms.apply(sim, cand, q)
            _, sig_true, _ = ms.apply(sim, cand, p)                 # sigma under the undoubled parameters
            z = np.abs(rho - truth)[keep] / sig[keep]
            res[label] = {"fitted": f["params"], "calibrated": float(np.mean(z <= ms.Z95)),
                          "halved": float(np.mean(z <= ms.Z_HALF)),
                          "rms_ln_sigma_ratio": float(np.sqrt(np.mean(np.log(sig[keep] / sig_true[keep]) ** 2)))}
        g = res["as given"]
        ok = (g["rms_ln_sigma_ratio"] <= W2_TOL and abs(g["calibrated"] - 0.95) <= W2_CAL
              and abs(g["halved"] - 0.673) <= W2_HALF)
        out.append({"check": f"W2 ({cand}): from errors simulated with {dict(zip(names, p))}, the fit recovers sigma^ "
                             f"(rms ln ratio <= {W2_TOL:g}), calibrated 95 +/- {W2_CAL:.1%}, halved 67 +/- {W2_HALF:.0%}",
                    "ok": bool(ok), "value": g,
                    "control": f"the parameters doubled: the fitted sigma^ must depart from the undoubled one (rms ln "
                               f"ratio > {W2_TOL:g})",
                    "control_fails": bool(res["doubled"]["rms_ln_sigma_ratio"] > W2_TOL), "control_value": res["doubled"]})
    return out


def report_checks(checks):
    for c in checks:
        say(f"  {'PASS' if c['ok'] else 'FAIL'} {c['check']}: {json.dumps(c['value'], default=float)}")
        say(f"    control {c['control']}: {'fails' if c['control_fails'] else 'DOES NOT FAIL'} "
            f"({json.dumps(c['control_value'], default=float)})")


REFS = {"TRACK (1.5 %)": ("M0", (0.015,)), "2 % (the grid's top)": ("M0", (0.02,))}


def shape_of_model_error(e_clean, noise_rel, rt, keep, edges):
    """The noise-free error by decile of sigma_n / rho (the sandbox's direct view of the model error m), and the
    slope of log median |e| against log median sigma_n (Code's R3: 0.56)."""
    b = np.clip(np.searchsorted(edges, noise_rel, side="right") - 1, 0, len(edges) - 2)
    rows = []
    for i in range(len(edges) - 1):
        m = keep & (b == i) & np.isfinite(e_clean)
        if m.sum() < 30:
            continue
        rows.append({"decile": i + 1, "n": int(m.sum()), "median_noise_rel": float(np.median(noise_rel[m])),
                     "rms_model_rel": float(1.4826 * np.median(np.abs(e_clean[m] / rt[m])))})
    x = np.log([r["median_noise_rel"] for r in rows])
    y = np.log([r["rms_model_rel"] for r in rows])
    slope = float(np.polyfit(x, y, 1)[0]) if len(rows) >= 3 else None
    return {"by_decile": rows, "slope": slope}


# ================================================================================================= the sandbox rooms
def sandbox_room(f_hi, n_seeds, j=50, cache="runs/stage15-dry/room"):
    from deep import straight as st
    room = mf.RoomLooks("line", K=130, cache=cache, noise=False, f_hi=f_hi, ss=4)
    sig = st.DRY_NOISE["1024"]
    hi, lo = mk._room_imgs(room, sig, 1), mk._room_imgs(room, sig * np.sqrt(8), 2)
    clean = mk._room_imgs(room, 0.0, 0)
    nz = mf.noise_model(np.asarray(hi[j][3], float), np.asarray(lo[j][3], float), mf.SETTINGS_B)
    o = mf.detect(hi, j, nz, mf.SETTINGS_B)
    c, _ = room.pose(j)
    rng = mk._truth_range({j: room.truth(j)}, j, c)
    det = o["detected"] & (o["rho"] > 0) & np.isfinite(rng)
    r_, c_ = np.nonzero(det)
    if len(r_) > n_seeds:
        sel = np.sort(np.random.default_rng(0).choice(len(r_), n_seeds, replace=False))
        r_, c_ = r_[sel], c_[sel]
    rt = 1.0 / rng[r_, c_]
    seeds = {"rows": r_, "cols": c_, "rho0": o["rho"][r_, c_], "sig0": o["sigma"][r_, c_],
             "sig0_noise": o["sigma_noise"][r_, c_]}
    s = dict(mk.TRACK)
    t0 = time.perf_counter()
    tr = mk.track_reference(hi, j, nz, seeds, s=s, mode="oracle", truth_rho=rt)
    trc = mk.track_reference(clean, j, nz, seeds, s=s, mode="oracle", truth_rho=rt)
    return {"tr": tr, "clean": trc, "rt": rt, "seeds": len(r_), "detected": int(det.sum()),
            "seconds": round(time.perf_counter() - t0, 1), "ctx": (hi, nz, seeds, j)}


def in_tracker(d, cand, params):
    """The candidate inside the tracker (deep/mtrack.py's sigma_model, off by default): T0 and T1 on the room's noisy
    looks, against TRACK's T1. Reports reach, median error and calibration at 1.96 sigma^ and halved."""
    hi, nz, seeds, j = d["ctx"]
    rt = d["rt"]
    out = {}
    for label, sm, mode in (("T1, TRACK", None, "real"), (f"T0, {cand} inside", (cand, params), "oracle"),
                            (f"T1, {cand} inside", (cand, params), "real")):
        s = dict(mk.TRACK)
        if sm is not None:
            s["sigma_model"] = sm
        tr = mk.track_reference(hi, j, nz, seeds, s=s, mode=mode, truth_rho=rt if mode == "oracle" else None)
        m = (tr["rungs"] >= 1) & np.isfinite(tr["rho"])
        z = np.abs(tr["rho"] - rt)[m] / tr["sigma"][m]
        out[label] = {"tracked": int(m.sum()), "reach": [float(np.mean(tr["rungs"] >= k)) for k in range(1, 6)],
                      "median_abs_rel_err": float(np.median(np.abs(tr["rho"] / rt - 1)[m])),
                      "calibrated": float(np.mean(z <= ms.Z95)), "halved": float(np.mean(z <= ms.Z_HALF)),
                      "stops": {mk.STOP[k]: int(np.sum(tr["stop"] == k)) for k in np.unique(tr["stop"])}}
        say(f"     {label}: tracked {out[label]['tracked']}, reach " + " / ".join(f"{x:.2f}" for x in out[label]["reach"])
            + f", median |e| {out[label]['median_abs_rel_err']:.4f}, calibrated {out[label]['calibrated']:.3f}, halved "
            f"{out[label]['halved']:.3f}; stops {out[label]['stops']}")
    return out


def check_w3(d):
    """W3: the tracker's sigma_model set to TRACK's own shape and term (M0, model_rel) gives the default's output
    exactly. Control: M0+Q (the same term, the rungs' variances scaled by q^2) must differ."""
    hi, nz, seeds, j = d["ctx"]
    base = d["tr"]
    res = {}
    for label, sm in (("M0", ("M0", (mk.TRACK["model_rel"],))), ("M0+Q", ("M0+Q", (mk.TRACK["model_rel"],)))):
        tr = mk.track_reference(hi, j, nz, seeds, s=dict(mk.TRACK, sigma_model=sm), mode="oracle", truth_rho=d["rt"])
        res[label] = all(np.array_equal(tr[k], base[k], equal_nan=True) for k in base)
    return {"check": "W3: the tracker with sigma_model (M0, TRACK's model_rel) gives TRACK's output exactly (every key)",
            "ok": res["M0"], "value": res["M0"], "control": "M0+Q (the rungs' variances scaled by q^2) must differ",
            "control_fails": not res["M0+Q"], "control_value": res["M0+Q"]}


def run_sandbox(a):
    rec = {"script": "docs/runs/dm-issue-41/sigma_model.py", "mode": "sandbox", "machine": "Chat sandbox",
           "settings": dict(mk.TRACK), "rooms": {}, "checks": []}
    data, fits = {}, {}
    for f_hi in a.rooms:
        name = f"f_hi {f_hi:g}"
        d = sandbox_room(f_hi, a.seeds)
        data[name] = d
        tr, rt = d["tr"], d["rt"]
        keep = (tr["rungs"] >= 1) & np.isfinite(tr["rho"])
        say(f"== room {name} /m (ss 4), straight, reference 50: {d['seeds']} seeds of {d['detected']}, T0 tracked "
            f"{int(keep.sum())}; reach " + " / ".join(f"{np.mean(tr['rungs'] >= k):.2f}" for k in range(1, 6))
            + f"; T0 noisy and clean {d['seconds']} s")
        checks = [check_w1(tr, keep)] + check_w2(tr, keep) + [check_w3(d)]
        report_checks(checks)
        rec["checks"] += [dict(c, room=name) for c in checks]
        say(f"-- the candidates, fitted by maximum likelihood on T0's errors (room {name}):")
        res = ms.evaluate(tr, rt, keep, extra_rows=REFS, log=say)
        ms.table(res, log=say)
        fits[name] = {c: tuple(res["rows"][c]["params"][k] for k in ms.PARAMS[ms.CANDIDATES[c][0]]) for c in ms.CANDIDATES}
        say(f"-- inside the tracker, with this room's fit (the refit keeps each rung's measurement; inside, the next "
            f"rung's scale and J follow the reweighted rho^, and T1's search interval follows sigma^):")
        rec["rooms_in_tracker"] = rec.get("rooms_in_tracker", {})
        rec["rooms_in_tracker"][name] = {c: in_tracker(d, c, fits[name][c]) for c in ("M1+Q", "M2+Q")}
        rho0, var0 = ms.gls(tr)
        noise_rel = np.sqrt(var0) / np.abs(rho0)
        e_clean = d["clean"]["rho"] - rt
        same = keep & (d["clean"]["rungs"] == tr["rungs"])
        shp = shape_of_model_error(e_clean, noise_rel, rt, same, np.asarray(res["edges"]))
        say(f"-- the model error alone (T0 on clean images, the same rungs; {int(same.sum())} features): by decile of "
            f"sigma_n/rho, robust sd of e/rho: " + ", ".join(f"{r['median_noise_rel']:.4f}->{r['rms_model_rel']:.4f}"
                                                         for r in shp["by_decile"])
            + f"; slope of log m on log sigma_n {shp['slope']:.2f} (R3's common part: 0.56)")
        rec["rooms"][name] = {"seeds": d["seeds"], "tracked": int(keep.sum()), "fit": res, "model_error_clean": shp,
                              "reach": [float(np.mean(tr["rungs"] >= k)) for k in range(1, 6)]}
    names = list(data)
    if len(names) == 2:
        for src, dst in ((names[0], names[1]), (names[1], names[0])):
            tr, rt = data[dst]["tr"], data[dst]["rt"]
            keep = (tr["rungs"] >= 1) & np.isfinite(tr["rho"])
            say(f"-- the fit of room {src} applied, frozen, to room {dst}:")
            fr = {c: p for c, p in fits[src].items()}
            res = ms.evaluate(tr, rt, keep, frozen=fr, log=say)
            rec["rooms"][dst][f"frozen from {src}"] = res
    for d in data.values():
        d.pop("ctx", None)
    return rec


# ================================================================================================= R3 (Code)
def one_reference(j):
    from deep import oracle as orc
    hi, lo, truth, s, recs = (CTX[k] for k in ("hi", "lo", "truth", "s", "recs"))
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
    iid = np.asarray(orc.record(recs[j]).instance_id).reshape(H, W)[r_, c_]
    keys = ("rho", "sigma", "sigma_noise", "rungs", "stop", "q", "J", "z0", "v0", "zk", "Ck")
    return {"j": np.full(len(r_), j), "rt": rt, "iid": iid, "psi": o["psi"][r_, c_], **{k: tr[k] for k in keys}}


def run_r3(a):
    from deep import assess as asx, e2e, oracle as orc
    s = dict(mk.TRACK)
    rec0 = json.loads(Path(RECORD).read_text())
    assert json.loads(json.dumps(s)) == rec0["settings"], "TRACK differs from the T0 record's settings"
    rec = {"script": "docs/runs/dm-issue-41/sigma_model.py", "mode": "r3", "record": RECORD, "settings": s,
           "paths": {}, "checks": []}
    P = {}
    for name, (r128, r1024) in R3.items():
        _, L = orc.load(r128)
        refs = asx.references(len(L))
        l128, truth, _, _ = e2e.render_path(r128, refs=refs)
        l1024, _, _, _ = e2e.render_path(r1024, refs=refs)
        _, L1 = orc.load(r1024)
        CTX.update(hi=l1024, lo=l128, truth=truth, s=s, recs={j: L1[j][0] for j in refs})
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
        rec["checks"].append({"check": f"T0 on R3 {name} reproduces {RECORD}", "ok": ok, "value": repro})
        say(f"== R3 {name}: T0 {time.perf_counter() - t0:.0f} s; reproduces {RECORD}: {ok} {repro}")
        P[name] = Q
    A = {k: np.concatenate([P[n][k] for n in P]) for k in P["straight"]}
    keep = (A["rungs"] >= 1) & np.isfinite(A["rho"])
    checks = [check_w1(A, keep)] + check_w2(A, keep)
    report_checks(checks)
    rec["checks"] += checks
    say(f"-- the candidates, fitted by maximum likelihood on T0's errors, R3 pooled ({int(keep.sum()):,} tracked):")
    res = ms.evaluate(A, A["rt"], keep, extra_rows=REFS, log=say)
    ms.table(res, log=say)
    rec["pooled"] = res
    frozen = {c: tuple(res["rows"][c]["params"][k] for k in ms.PARAMS[ms.CANDIDATES[c][0]]) for c in ms.CANDIDATES}
    rec["fitted"] = {c: res["rows"][c]["params"] for c in ms.CANDIDATES}
    for label, m in (("straight", A["path"] == "straight"), ("turn", A["path"] == "turn"),
                     ("the floor", A["iid"] == FLOOR), ("the beams", A["iid"] == BEAMS),
                     ("the rest", (A["iid"] != FLOOR) & (A["iid"] != BEAMS))):
        say(f"-- R3's fit, frozen, on {label} ({int((keep & m).sum()):,} tracked):")
        rec[f"on {label}"] = ms.evaluate(A, A["rt"], keep & m, frozen=frozen, extra_rows=REFS, log=say)
    Path("runs/s16-logs").mkdir(parents=True, exist_ok=True)
    np.savez_compressed("runs/s16-logs/sigma_model_arrays.npz", **A)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rooms", nargs="*", type=float, default=None)
    ap.add_argument("--seeds", type=int, default=4000)
    ap.add_argument("--r3", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--chat", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t0 = time.perf_counter()
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "deep", "motion"], capture_output=True, text=True,
                                cwd=ROOT).stdout.strip())
    rec = run_r3(a) if a.r3 else run_sandbox(a)
    rec.update({"computed_by": {"deep-motion": {"commit": git, "deep_motion_clean": not dirty}},
                "machine": "Chat sandbox" if a.chat else "as run", "seconds": round(time.perf_counter() - t0, 1)})
    say(f"== {rec['seconds']} s; deep-motion {git[:7]} (deep/, motion/ clean: {not dirty})")
    if a.out:
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n".join(lines) + "\n")
        out.with_suffix(".json").write_text(json.dumps(rec, indent=1, default=float))
    ok = all(c.get("ok", True) and c.get("control_fails", True) for c in rec["checks"])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
