"""#47, step B as amended before its data (P-D34, Luiz, 2026-12-05, in Chat: "Let's give a shot at option 1."): does
MF, with the edge rule it needs, beat N's coverage map once its seeds are denser? A diagnostic on R3 (development).

Step A (P-D33) kept every track by its own sigma^ and failed: the tracks within 4 px of a depth edge are confidently
wrong (step_a_split_r3.txt). Stage 16's records show MF1c's edge rule keeps MF precise without S2's confirmation
(13.9 % coverage at 97.98 % right, straight), about half the coverage of N's map. Step B tests the other half of P-D33's
diagnosis: MF1's gate at z >= 3.

The seeds, per reference (MF1, mf.detect with SETTINGS_C, as P-D27 validated it):
    step B      z >= 1 with no q test (MF1's other conditions kept: finite, the ray set psi 15-165 deg, the tracker's
                capture), outside MF1c's 6 px zone and with own support >= 0.04. The zone and the support are
                MF1c's exactly: the jump map is computed from MF1's z >= 3 detections, as P-D27's rule.
    baseline    MF1c's own seeds (z >= 3, q <= 1.5, the zone and the support): a subset of step B's.
Each seed is tracked by MF2's T1 as merged: mk.track_reference with md.tracker_settings (mk.TRACK with P-D19's sigma^
model M2+Q, as stage 16 and MF3a tracked; the first R3 run lacked it, and the baseline check caught it, #47), and again
with mirrored poses (S1's control).

--capture kept (the default) is P-D34 as first declared. --capture dropped also takes the seeds that fail MF1's capture
test, and reports both curves: each seed's track is computed on its own, so the capture-kept curve is the same as the
default run's.
For each bound b on the final sigma^ / rho^ (0.5 % to 10 %, and none): keep the tracked seeds with sigma^ / rho^ <= b,
fuse their points in 2 cm cells (e2e.fuse_fast), every cell kept (no S2 confirmation); judge with stage 9's metric and
stage 8's coverage, as step A.

The bars and the criterion are P-D33's:
    straight   N's coverage map (stage 13a): 26.5 % coverage at 97.91 % right
    turn       N1024 (stage 14; the map was not run there): 26.6 % at 98.24 %, reported
Step B passes if, at some bound, step B's curve on the straight path has more than 26.5 % coverage at 97.91 % right or
better. The baseline's curve is reported, not judged. If step B does not pass, the line stops (P-D34).

Checks (each with a control that must fail):
    nested      MF1c's seeds are all among step B's; control: the reverse must not hold (step B adds seeds)
    baseline    (R3) the baseline with no bound reproduces stage16_all_C.json's MF1c rows, T1 and track-confirmed
                (cells, share right, coverage); control: step B's whole set with no bound differs
Controls (must fail):
    mirrored poses   the tracks with mirrored poses (S1): at no bound does their curve pass the bar
    moved 20 %       step B's points 20 % farther, at the 2 % bound and none: share right below the bar's
    random           as step A's: as many tracks at random (seed 47), evaluated where the selection keeps >= 1,000 cells
                     and at most half the tracked; their share right must stay below the sigma^ selection's
MF1's capture test is kept (MF2 is unchanged and starts from the seed's uncertainty); the seeds it removes are reported
by z band. Also reported, not judged: step B's seeds by band (MF1c's; z >= 3 with q > 1.5; 2 <= z < 3; 1 <= z < 2): tracked, and
at the 3 % bound kept, cells and share right of their own fusion.

S1/S2: profile "ablation", as step A's record, with the same departures; its controls include mirrored poses.

    .venv/bin/python docs/runs/dm-issue-47/step_b.py --r3 --workers 12 --out docs/runs/dm-issue-47/step_b_r3.txt
    .venv/bin/python docs/runs/dm-issue-47/step_b.py --dry --workers 2 --chat --out docs/runs/dm-issue-47/step_b_dry.txt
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
import step_a as sa  # noqa: E402  (the bars, the bounds' judging, the S1 values: step A's, unchanged)
from deep import assess as asx, e2e, mdemo as md, mflow as mf, mtrack as mk, standard as sd, straight as st  # noqa: E402

Z_B = 1.0                                                  # step B's seeds: z >= 1, no q test (P-D34)
S_TRACK = md.tracker_settings(ROOT)                        # MF2 as merged: mk.TRACK with P-D19's sigma^ model (M2+Q)
BOUNDS = (0.005, 0.0075, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.07, 0.10, None)
STAGE16 = "docs/runs/dm-issue-43/stage16_all_C.json"
BANDS = ("MF1c's seeds", "z >= 3, q > 1.5", "2 <= z < 3", "1 <= z < 2", "failing MF1's capture test (any z)")
CTX = {}
say = sa.say


def one_reference(j):
    hi, lo, truth, max_seeds = (CTX[k] for k in ("hi", "lo", "truth", "max_seeds"))
    t0 = time.perf_counter()
    _, c, R, I, _ = hi[j]
    c, R = np.asarray(c, float), np.asarray(R, float)
    s = mf.SETTINGS_C
    nz = mf.noise_model(np.asarray(I, float), np.asarray(lo[j][3], float), s)
    o = mf.detect(hi, j, nz, s)
    rho, z, q = o["rho"], o["z"], o["q"]
    with np.errstate(invalid="ignore"):
        fin = np.isfinite(rho) & np.isfinite(o["sigma"]) & np.isfinite(q)
        sup = np.isfinite(o["support"]) & (o["support"] >= s["own_support"])
        pre = fin & o["ray_set"] & (z >= Z_B) & ~o["zone"] & sup & (rho > 0)
        seed_b = pre & o["capture"]
        mf1c = o["detected"] & (rho > 0)
        zb = np.where(z >= 3.0, 0, np.where(z >= 2.0, 1, 2))
    nested = (int((mf1c & ~seed_b).sum()), int((seed_b & ~mf1c).sum()),
              [int((seed_b & (zb == i)).sum()) for i in range(3)], [int((pre & ~o["capture"] & (zb == i)).sum())
                                                                    for i in range(3)])
    r_, c_ = np.nonzero(pre if CTX["capture"] == "dropped" else seed_b)
    if max_seeds and len(r_) > max_seeds:
        sel = np.sort(np.random.default_rng(j).choice(len(r_), max_seeds, replace=False))
        r_, c_ = r_[sel], c_[sel]
    seeds = {"rows": r_, "cols": c_, "rho0": rho[r_, c_], "sig0": o["sigma"][r_, c_],
             "sig0_noise": o["sigma_noise"][r_, c_]}
    imgs = {}
    t1 = mk.track_reference(hi, j, nz, seeds, s=S_TRACK, mode="real", imgs=imgs)
    tm = mk.track_reference(hi, j, nz, seeds, s=S_TRACK, mode="real", mirror=True, imgs=imgs)
    vloc, _ = mf.local_dirs(np.asarray(I).shape[1])
    zz, m1, cap = z[r_, c_], mf1c[r_, c_], o["capture"][r_, c_]
    band = np.where(m1, 0, np.where(~cap, 4, np.where(zz >= 3.0, 1, np.where(zz >= 2.0, 2, 3))))
    rng = mk._truth_range(truth, j, c)
    msg = (f"   reference {j}: {len(r_):,} seeds (MF1c's {int(m1.sum()):,}), T1 tracked {int((t1['rungs'] >= 1).sum()):,}, "
           f"mirrored {int((tm['rungs'] >= 1).sum()):,} ({time.perf_counter() - t0:.0f} s)")
    return {"j": np.full(len(r_), j), "rt": 1.0 / rng[r_, c_], "O": np.broadcast_to(c, (len(r_), 3)).copy(),
            "D": vloc[r_, c_] @ R.T, "band": band, "mf1c": m1, "cap": cap,
            **{k: t1[k] for k in ("rho", "sigma", "rungs", "last_m")},
            **{f"{k}_m": tm[k] for k in ("rho", "sigma", "rungs")}}, nested, msg


def features(looks, lo, truth, refs, workers, max_seeds, capture):
    CTX.update(hi=looks, lo=lo, truth=truth, max_seeds=max_seeds, capture=capture)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as ex:
            parts = list(ex.map(one_reference, refs))
    else:
        parts = [one_reference(j) for j in refs]
    for _, _, msg in parts:
        say(msg)
    F = {k: np.concatenate([p[0][k] for p in parts]) for k in parts[0][0]}
    nested = (sum(p[1][0] for p in parts), sum(p[1][1] for p in parts),
              [sum(p[1][2][i] for p in parts) for i in range(3)], [sum(p[1][3][i] for p in parts) for i in range(3)])
    return F, nested


def points(F, suffix=""):
    """Tracked (>= 1 rung, rho^ > 0, a finite point), the points (as mk._rows: c + d / rho^) and sigma^ / rho^."""
    rho, sig = F["rho" + suffix], F["sigma" + suffix]
    ok = (F["rungs" + suffix] >= 1) & np.isfinite(rho) & (rho > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        X = F["O"] + F["D"] / np.where(ok, rho, 1.0)[:, None]
        ok &= np.all(np.isfinite(X), 1)
        srel = np.where(ok & np.isfinite(sig), sig / np.where(ok, rho, 1.0), np.inf)
    return ok, X, srel


def curve(label, keep0, X, srel, F, per_ref, truth, fan, rep, bar, g=None, log=True):
    out = []
    ti = np.flatnonzero(keep0)
    if log:
        say(f"   {label}: bound on sigma^/rho^: features kept; cells; right; coverage"
            + (" | random, as many: right; coverage" if g is not None else ""))
    for b in BOUNDS:
        keep = keep0 & (srel <= (np.inf if b is None else b))
        r = sa.unconfirmed(X[keep], F["j"][keep], per_ref, truth, fan, rep)
        r.update({"bound": b, "features": int(keep.sum())})
        if g is not None and b is not None and r["cells"] >= sa.MIN_CELLS and 0 < keep.sum() <= len(ti) // 2:
            pick = np.zeros(len(X), bool)
            pick[g.choice(ti, int(keep.sum()), replace=False)] = True
            rr = sa.unconfirmed(X[pick], F["j"][pick], per_ref, truth, fan, rep)
            r["random"] = rr
            r["control_fails"] = bool(rr["right"] is not None and r["right"] is not None and rr["right"] < r["right"])
        r["passes_bar"] = bool(r["right"] is not None and r["coverage"] > bar["coverage"] and r["right"] >= bar["right"])
        out.append(r)
        if log:
            rnd = r.get("random")
            say(f"      {'none' if b is None else format(100 * b, '.3g') + ' %':>8}: {r['features']:,}; {r['cells']:,}; "
                f"{'-' if r['right'] is None else format(100 * r['right'], '.2f')} %; {100 * r['coverage']:.1f} %"
                + (" | control not evaluated" if g is not None and rnd is None and b is not None else "")
                + ("" if rnd is None else f" | {100 * rnd['right']:.2f} %; {100 * rnd['coverage']:.1f} %"
                   f" ({'below, as it must' if r['control_fails'] else 'NOT BELOW'})")
                + ("  <- passes the bar" if r["passes_bar"] else ""))
    return out


def evaluate(name, F, nested, per_ref, truth, fan, looks, rec, s16=None, capture="kept"):
    bar = sa.BARS[name]
    out = {"bar": bar, "seeds": {}, "curves": {}}
    ok_n, ctl_n = nested[0] == 0, nested[1] > 0
    rec["checks"].append({"check": f"nested ({name}): MF1c's seeds are all among step B's", "ok": ok_n,
                          "value": list(nested), "control": "the reverse must not hold (step B adds seeds)",
                          "control_fails": ctl_n})
    say(f"   {'PASS' if ok_n else 'FAIL'} nested ({name}): MF1c's seeds outside step B's: {nested[0]:,}; control: step "
        f"B's outside MF1c's: {nested[1]:,} ({'step B adds seeds, as it must' if ctl_n else 'NONE ADDED'})")
    out["seeds_all"] = {"by z (>= 3, 2-3, 1-2)": nested[2], "removed by the capture test, by z": nested[3]}
    say(f"   {name}: step B's seeds before any subsampling, by z (>= 3; 2-3; 1-2): "
        + "; ".join(f"{v:,}" for v in nested[2]) + "; removed by MF1's capture test, by z: "
        + "; ".join(f"{v:,}" for v in nested[3]))
    tracked, X, srel = points(F)
    surf = st.surface_band(per_ref, truth, looks, None)
    rep = surf[1]
    base = tracked & F["mf1c"]
    for i, k in enumerate(BANDS):
        m = F["band"] == i
        out["seeds"][k] = {"seeds": int(m.sum()), "tracked": int((tracked & m).sum()),
                           "kept_at_3pc": int((tracked & m & (srel <= 0.03)).sum())}
    say(f"   {name}: seeds; tracked; kept at 3 %, by band: " + "; ".join(
        f"{k}: {v['seeds']:,}, {v['tracked']:,}, {v['kept_at_3pc']:,}" for k, v in out["seeds"].items()))
    if s16 is not None:                                    # the baseline check, against stage 16's MF1c rows
        mods = s16["paths"][name]["models"]
        conf = (F["last_m"] >= S_TRACK["track_confirm_m"] - 1e-9) & np.isfinite(F["rho"]) & (F["rho"] > 0) & F["mf1c"]
        res = {}
        for row, keep in (("T1", base), ("track-confirmed", conf & np.all(np.isfinite(X), 1))):
            r = sa.unconfirmed(X[keep], F["j"][keep], per_ref, truth, fan, rep)
            ref_ = mods[row]["all"]
            same = (r["cells"] == ref_["cells"] and abs(r["right"] - ref_["right"]) < 1e-12
                    and abs(r["coverage"] - ref_["coverage"]) < 1e-12)
            res[row] = {"value": [r["cells"], r["right"], r["coverage"]],
                        "stage16": [ref_["cells"], ref_["right"], ref_["coverage"]], "same": bool(same)}
        whole = sa.unconfirmed(X[tracked], F["j"][tracked], per_ref, truth, fan, rep)
        ok = all(v["same"] for v in res.values())
        cf_ = whole["cells"] != mods["T1"]["all"]["cells"]
        rec["checks"].append({"check": f"baseline ({name}): MF1c's seeds reproduce {STAGE16}'s T1 and track-confirmed rows",
                              "ok": bool(ok), "value": res, "control": "step B's whole set differs",
                              "control_fails": bool(cf_)})
        say(f"   {'PASS' if ok else 'FAIL'} baseline ({name}): " + "; ".join(
            f"{k} {v['value'][0]:,} cells, {100 * v['value'][1]:.4f} %, {100 * v['value'][2]:.2f} % "
            f"(stage 16: {v['stage16'][0]:,}, {100 * v['stage16'][1]:.4f} %, {100 * v['stage16'][2]:.2f} %)"
            for k, v in res.items()) + f"; control (step B's whole set, {whole['cells']:,} cells): "
            + ("differs, as it must" if cf_ else "SAME"))
    else:
        say(f"   (dry) the baseline check needs stage 16's R3 record; not judged here")
    say(f"   {name}: the bar is {bar['source']}: {100 * bar['coverage']:.1f} % coverage at {100 * bar['right']:.2f} % right")
    g = np.random.default_rng(47)
    if capture == "dropped":
        out["curves"]["step B, capture dropped"] = cb = curve(
            "step B, MF1's gate off (z >= 1, no q test, no capture test; MF1c's rule)", tracked, X, srel, F, per_ref,
            truth, fan, rep, bar, g=g)
        out["curves"]["step B, capture kept"] = ck = curve("step B, capture kept (P-D34 as first declared)",
                                                           tracked & F["cap"], X, srel, F, per_ref, truth, fan, rep, bar)
        decisive = cb + ck
    else:
        out["curves"]["step B"] = cb = curve("step B (z >= 1, no q test, MF1c's rule)", tracked, X, srel, F, per_ref,
                                             truth, fan, rep, bar, g=g)
        decisive = cb
    out["curves"]["baseline"] = curve("baseline (MF1c's seeds, z >= 3), reported", base, X, srel, F, per_ref, truth,
                                      fan, rep, bar)
    done = [r for r in cb if "control_fails" in r]
    for r in done:
        rec["checks"].append({"check": f"random control ({name}, bound {r['bound']})", "ok": True,
                              "control": "as many tracks at random: share right below the sigma^ selection's",
                              "control_fails": r["control_fails"]})
    rec["checks"].append({"check": f"random control evaluated at one bound at least ({name})", "ok": bool(done),
                          "value": [r["bound"] for r in done]})
    say(f"   {'PASS' if done else 'FAIL'} the random control was evaluated at {len(done)} bound(s) ({name})")
    for b in (0.02, None):                                 # moved 20 %
        keep = tracked & (srel <= (np.inf if b is None else b))
        Xm = F["O"][keep] + mk.MOVED * (X[keep] - F["O"][keep])
        mv = sa.unconfirmed(Xm, F["j"][keep], per_ref, truth, fan, rep)
        fails = None if mv["cells"] < sa.MIN_CELLS else bool(mv["right"] < bar["right"])
        out.setdefault("moved", []).append({"bound": b, **mv, "control_fails": fails})
        rec["checks"].append({"check": f"moved 20 % ({name}, bound {b})", "ok": True,
                              "control": "points 20 % farther: share right below the bar's", "control_fails": fails})
        say(f"      control moved 20 % ({'none' if b is None else format(100 * b, '.2g') + ' %'}): {mv['cells']:,} "
            f"cells, {'-' if mv['right'] is None else format(100 * mv['right'], '.2f')} % right: "
            + ("not evaluated (fewer than 1,000 cells)" if fails is None else
               "below the bar, as it must" if fails else "NOT BELOW THE BAR"))
    tm, Xm_, sm_ = points(F, "_m")                         # mirrored poses (S1)
    mc = curve("mirrored poses", tm, Xm_, sm_, F, per_ref, truth, fan, rep, bar, log=False)
    none_m = mc[-1]
    m_fails = not any(r["passes_bar"] for r in mc)
    out["mirrored"] = mc
    rec["checks"].append({"check": f"mirrored poses ({name})", "ok": True,
                          "control": "the mirrored tracks' curve passes the bar at no bound", "control_fails": m_fails})
    say(f"      control mirrored poses: tracked {int(tm.sum()):,}; with no bound {none_m['cells']:,} cells, "
        f"{'-' if none_m['right'] is None else format(100 * none_m['right'], '.2f')} % right, "
        f"{100 * none_m['coverage']:.1f} % coverage: "
        + ("its curve passes the bar at no bound, as it must" if m_fails else "ITS CURVE PASSES THE BAR SOMEWHERE"))
    out["by_band_at_3pc"] = {}
    for i, k in enumerate(BANDS):                          # reported, not judged
        keep = tracked & (F["band"] == i) & (srel <= 0.03)
        r = sa.unconfirmed(X[keep], F["j"][keep], per_ref, truth, fan, rep)
        out["by_band_at_3pc"][k] = r
    say("      by band, at the 3 % bound (each fused alone; reported): " + "; ".join(
        f"{k}: {v['cells']:,} cells, {'-' if v['right'] is None else format(100 * v['right'], '.2f')} %, "
        f"{100 * v['coverage']:.1f} %" for k, v in out["by_band_at_3pc"].items()))
    out["passes_bar"] = any(r["passes_bar"] for r in decisive)
    ok_right = [r for r in decisive if r["right"] is not None and r["right"] >= bar["right"]
                and r["cells"] >= sa.MIN_CELLS]
    out["best_coverage_at_bar_right"] = max((r["coverage"] for r in ok_right), default=None)
    say(f"   {name}: step B {'PASSES' if out['passes_bar'] else 'does not pass'} the bar; best coverage at >= "
        f"{100 * bar['right']:.2f} % right (>= 1,000 cells): "
        + ("none" if out["best_coverage_at_bar_right"] is None else f"{100 * out['best_coverage_at_bar_right']:.1f} %"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r3", action="store_true")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--capture", choices=("kept", "dropped"), default="kept",
                    help="kept: P-D34 as first declared; dropped: MF1's capture test off too (both curves reported)")
    ap.add_argument("--chat", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t0 = time.perf_counter()
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "deep", "motion"], capture_output=True, text=True,
                                cwd=ROOT).stdout.strip())
    rec = {"script": "docs/runs/dm-issue-47/step_b.py", "mode": "r3" if a.r3 else "dry", "z_b": Z_B,
           "capture": a.capture, "tracker": {k: v for k, v in S_TRACK.items() if k == "sigma_model"},
           "bounds": BOUNDS, "bars": sa.BARS, "paths": {}, "checks": []}
    if a.r3:
        from deep import oracle as orc
        s16 = json.loads((ROOT / STAGE16).read_text())
        todo = []
        for name, (r128, r1024) in sa.R3.items():
            _, L = orc.load(r128)
            refs = asx.references(len(L))
            l128, truth, fan, _ = e2e.render_path(r128, refs=refs)
            l1024, _, _, _ = e2e.render_path(r1024, refs=refs)
            todo.append((name, l1024, l128, truth, fan, refs, None))
    else:
        from deep import sensor as sn
        s16 = None
        hi = mf.RoomLooks("line", K=170, cache="runs/stage15-dry/room", level="1024")
        lo = mf.RoomLooks("line", K=170, cache="runs/stage15-dry/room", level="128", shared=hi)
        refs = [50, 100]
        todo = [("dry", hi, lo, {j: hi.truth(j) for j in refs}, sn.SlitFan(width=hi.W), refs, 4000)]
    for name, looks, lo, truth, fan, refs, ms_ in todo:
        t1 = time.perf_counter()
        say(f"== {name}: {len(refs)} references")
        F, nested = features(looks, lo, truth, refs, a.workers, ms_, a.capture)
        per_ref = {j: mk.per_ref_entry(np.asarray(looks[j][1], float), np.asarray(looks[j][2], float), truth[j][1])
                   for j in refs}
        say(f"   {len(F['j']):,} seeds tracked ({time.perf_counter() - t1:.0f} s)")
        rec["paths"][name] = evaluate(name, F, nested, per_ref, truth, fan, looks, rec, s16, a.capture)
        rec["paths"][name]["seconds"] = round(time.perf_counter() - t1, 1)
    controls = ["mirrored poses", "moved 20 %", "random selection, as many (seed 47)"]
    if a.r3:
        rec["standard"] = sd.stamp("ablation", sa.STD_VALUES, departures=sa.STD_DEPARTURES, controls=controls)
    else:
        rec["standard"] = sd.stamp("dry", {"scene": "synthetic room of M4's fixture planes, ray-cast", "gated": False},
                                   controls=controls)
    say(f"   S1 record: profile {rec['standard']['profile']}; check_record: {rec['standard']['check_record'] or 'conforms'}")
    rec.update({"computed_by": {"deep-motion": {"commit": git, "deep_motion_clean": not dirty}},
                "machine": "Chat sandbox" if a.chat else "as run", "seconds": round(time.perf_counter() - t0, 1)})
    say(f"== {rec['seconds']} s; deep-motion {git[:7]} (deep/, motion/ clean: {not dirty})")
    if a.out:
        p = Path(a.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(sa.lines) + "\n")
        p.with_suffix(".json").write_text(json.dumps(rec, indent=1, default=float))
    return 0 if all(c["ok"] and c.get("control_fails", True) is not False for c in rec["checks"]) else 1


if __name__ == "__main__":
    sys.exit(main())
