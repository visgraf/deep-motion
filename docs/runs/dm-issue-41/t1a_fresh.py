"""#41, run 2 (P-D19): why T1a fails on the fresh path, in the sector psi 15-60 (89.85 % against the 90 % bar), while
T0a passes there (91.5 %). Code's diagnostic after the verdict: it reads the fresh path's truth to explain, selects
nothing, judges nothing and changes no setting. Whatever it shows cannot be validated on the fresh path again.

It reruns T1 and T0 on the fresh path exactly as stage16 --tiers all did (the settings are stage16_all.json's,
P-D19's sigma^ model included; the same seeds, the same order T1 then T0 with the blurred images shared), keeping the
per-feature arrays, and first checks that it reproduces stage16_all.json's T0 and T1 calibration on the fresh path,
overall and by sector (tracked counts equal, calibrations equal to 1e-12). If not, it stops.

Then, by sector of psi (15-60 against 60-120 and 120-165):
  1. T0's misses (|rho^ - rho| > 1.96 sigma^): by range, by reference, by surface (instance), by the last rung, near a
     true depth edge (2 px), with the window not always visible over T0's accepted rungs, and the signed error.
  2. T1 against T0 on the same seeds (features with a true point, tracked by both): both calibrated, T1's misses that
     T0 does not have (split: T1 departs from T0 by more than 3 sigma^_T0, a capture of another minimum; or T1 stops
     at an earlier rung than T0; or neither), and the reverse; plus features only one of them tracks.
  3. The floor (instance 178; P-D18: its gloss is a known limitation) and the rest, by sector, T0 and T1; in sector
     15-60, the floor's T0 misses by range and by reference. Explanatory only: the truth's instance, never a selection.

The per-feature arrays go to runs/s16-logs/t1a_fresh_arrays.npz (not committed); --from-arrays reads them back and
redoes only the analysis (its reproduction check included).

    .venv/bin/python docs/runs/dm-issue-41/t1a_fresh.py --workers 12 --out docs/runs/dm-issue-41/t1a_fresh.txt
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
from deep import mflow as mf, mtrack as mk, standard as sd  # noqa: E402
from sigma_tail import edge_within  # noqa: E402  (t0_cause.py's)

RECORD = "docs/runs/dm-issue-41/stage16_all.json"
FRESH = ("runs/r4-fresh", "runs/r4-fresh-1024")
SECT = ("15-60", "60-120", "120-165")
Z = mf.SETTINGS["cov_z"]                                   # 1.96, as stage16's calibration
CTX = {}
lines = []


def say(m=""):
    print(m, flush=True)
    lines.append(m)


def one_reference(j):
    """As mtrack._one_reference (tiers all, max_seeds None): MF1b's seeds, then T1 on all seeds and T0 on those with a
    true point, the blurred images shared; plus what the diagnostic reads (rows, cols, instance, edge, visibility)."""
    from deep import oracle as orc, sensor as sn
    hi, lo, truth, s, L1 = (CTX[k] for k in ("hi", "lo", "truth", "s", "L1"))
    _, c, R, I, _ = hi[j]
    c = np.asarray(c, float)
    nz = mf.noise_model(np.asarray(I, float), np.asarray(lo[j][3], float), mf.SETTINGS_B)
    o = mf.detect(hi, j, nz, mf.SETTINGS_B)
    rng = mk._truth_range(truth, j, c)
    keep = o["detected"] & (o["rho"] > 0)
    r_, c_ = np.nonzero(keep)
    seeds = {"rows": r_, "cols": c_, "rho0": o["rho"][r_, c_], "sig0": o["sigma"][r_, c_],
             "sig0_noise": o["sigma_noise"][r_, c_]}
    rt = 1.0 / rng[r_, c_]
    hit = np.isfinite(rt)
    imgs = {}
    t1 = mk.track_reference(hi, j, nz, seeds, s=s, mode="real", imgs=imgs)
    t0 = mk.track_reference(hi, j, nz, mk._sub(seeds, hit), s=s, mode="oracle", truth_rho=rt[hit], imgs=imgs)
    n = len(r_)
    T0 = {}
    for k in ("rho", "sigma", "rungs", "stop", "last_m"):
        a = np.full(n, np.nan) if k in ("rho", "sigma", "last_m") else np.full(n, -1)
        a[hit] = t0[k]
        T0["t0_" + k] = a
    H, W = rng.shape
    rj = orc.record(L1[j][0])
    iid = np.asarray(rj.instance_id).reshape(H, W)[r_, c_]
    # the window's smallest visible share over T0's accepted rungs (sigma_tail.py's, from Code's t0_tail.py)
    fan = sn.SlitFan(width=W)
    pos = rj.position_w.astype(np.float64).reshape(H, W, 3)
    win = np.stack([pos[np.clip(r_ + dr, 0, H - 1), (c_ + dc) % W] for dr, dc in mk._offsets(2)], 1)
    fin = np.all(np.isfinite(win), 2)
    minvis = np.ones(n)
    for ir, kcm in enumerate(s["rungs_cm"]):
        act = T0["t0_rungs"] > ir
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
    return {"j": np.full(n, j), "row": r_, "col": c_, "psi": o["psi"][r_, c_], "rng": rng[r_, c_], "rt": rt,
            "rho0": seeds["rho0"], "iid": iid, "edge2": edge_within(rng, 2)[r_, c_], "minvis": minvis,
            "t1_rho": t1["rho"], "t1_sigma": t1["sigma"], "t1_rungs": t1["rungs"], "t1_stop": t1["stop"],
            "t1_last_m": t1["last_m"], **T0}


def sector_masks(A):
    return {k: (A["psi"] >= sd.SECTORS[k][0]) & (A["psi"] < sd.SECTORS[k][1]) for k in SECT}


def rate(miss, m):
    return f"{int(m.sum()):>7,} {miss[m].mean():6.1%}" if m.any() else f"{0:>7} {'-':>6}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", default=None)
    ap.add_argument("--from-arrays", default=None, help="the arrays a previous run saved (skips T1 and T0)")
    a = ap.parse_args()
    from deep import assess as asx, e2e, oracle as orc
    t0 = time.perf_counter()
    rec = json.loads((ROOT / RECORD).read_text())
    s = rec["settings"]
    s["sigma_model"] = tuple(s["sigma_model"])
    _, L = orc.load(FRESH[0])
    refs = asx.references(len(L))
    assert refs == rec["paths"]["fresh"]["references"], "the references differ from the record's"
    l128, truth, _, _ = e2e.render_path(FRESH[0], refs=refs)
    l1024, _, _, _ = e2e.render_path(FRESH[1], refs=refs)
    _, L1 = orc.load(FRESH[1])
    CTX.update(hi=l1024, lo=l128, truth=truth, s=s, L1=L1)
    if a.from_arrays:
        A = dict(np.load(a.from_arrays))
    else:
        with ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context("fork")) as ex:
            parts = list(ex.map(one_reference, refs))
        A = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        Path("runs/s16-logs").mkdir(parents=True, exist_ok=True)
        np.savez_compressed("runs/s16-logs/t1a_fresh_arrays.npz", **A)
    say(f"== the fresh path: {len(A['rt']):,} seeds at {len(refs)} references; T1 and T0 {time.perf_counter() - t0:.0f} s")
    has = np.isfinite(A["rt"])
    S = sector_masks(A)
    out = {"script": "docs/runs/dm-issue-41/t1a_fresh.py", "record": RECORD, "checks": [], "sectors": {}}
    # reproduction
    ok_all, repro = True, {}
    for tier, p in (("T0", "t0_"), ("T1", "t1_")):
        tr = has & (A[p + "rungs"] >= 1) & np.isfinite(A[p + "rho"])
        cal = np.abs(A[p + "rho"] - A["rt"]) <= Z * A[p + "sigma"]
        rc = rec["paths"]["fresh"]["calibration"][tier]
        got = {"overall": [int(tr.sum()), float(cal[tr].mean())]}
        want = {"overall": [rc["tracked"], rc["calibrated"]]}
        for k in SECT:
            m = tr & S[k]
            got[k], want[k] = [int(m.sum()), float(cal[m].mean())], [rc["sectors"][k]["tracked"], rc["sectors"][k]["calibrated"]]
        ok = all(got[k][0] == want[k][0] and abs(got[k][1] - want[k][1]) <= 1e-12 for k in got)
        repro[tier] = {"here": got, "record": want, "ok": ok}
        ok_all &= ok
        say(f"== {tier} reproduces {RECORD} (fresh, overall and by sector): {ok} {got}")
    out["checks"].append({"check": f"T0 and T1 on the fresh path reproduce {RECORD}", "ok": ok_all, "value": repro})
    if not ok_all:
        raise SystemExit("the rerun does not reproduce the record: stop and report (#41)")
    t0tr = has & (A["t0_rungs"] >= 1) & np.isfinite(A["t0_rho"])
    t1tr = has & (A["t1_rungs"] >= 1) & np.isfinite(A["t1_rho"])
    e0 = (A["t0_rho"] - A["rt"]) / A["rt"]
    e1 = (A["t1_rho"] - A["rt"]) / A["rt"]
    miss0 = ~(np.abs(A["t0_rho"] - A["rt"]) <= Z * A["t0_sigma"])
    miss1 = ~(np.abs(A["t1_rho"] - A["rt"]) <= Z * A["t1_sigma"])
    FLOOR, rng_bins = 178, mf.RANGE_BINS
    # surfaces: the instances that hold most of sector 15-60's T0 misses
    m15 = t0tr & S["15-60"]
    ids, cnt = np.unique(A["iid"][m15 & miss0], return_counts=True)
    top = [int(i) for i in ids[np.argsort(-cnt)][:6]]
    say("\n-- 1. T0's misses by sector (tracked, miss rate); the bar is a 10 % miss rate")
    hdr = f"{'':>26}" + "".join(f"{k:>16}" for k in SECT)
    say(hdr)

    def row(label, cond, miss=miss0, base=t0tr):
        cells = "".join(f"{rate(miss, base & S[k] & cond):>16}" for k in SECT)
        say(f"{label:>26}{cells}")
        out["sectors"].setdefault(label, {})
        for k in SECT:
            m = base & S[k] & cond
            out["sectors"][label][k] = {"n": int(m.sum()), "miss": float(miss[m].mean()) if m.any() else None}

    row("all", np.ones_like(t0tr))
    for k, (lo, hi_) in rng_bins.items():
        row(f"range {k}", (A["rng"] >= lo) & (A["rng"] < hi_))
    row("true depth edge <= 2 px", A["edge2"])
    row("window not always visible", A["minvis"] < 1)
    row("neither", ~A["edge2"] & (A["minvis"] >= 1))
    for r_, cm in enumerate(s["rungs_cm"], 1):
        row(f"T0 last rung {cm} cm", A["t0_rungs"] == r_)
    for i in top:
        row(f"instance {i}" + (" (floor)" if i == FLOOR else ""), A["iid"] == i)
    for j in refs:
        row(f"reference {j}", A["j"] == j)
    say("   signed error of T0's tracked features, median (and of its misses), by sector: " + "; ".join(
        f"{k} {np.median(e0[t0tr & S[k]]):+.4f} ({np.median(e0[t0tr & S[k] & miss0]):+.4f})" for k in SECT))
    say("   median sigma^/rho and median |e|/rho of T0, by sector: " + "; ".join(
        f"{k} {np.median((A['t0_sigma'] / A['t0_rho'])[t0tr & S[k]]):.4f} / {np.median(np.abs(e0[t0tr & S[k]])):.4f}"
        for k in SECT))
    # 2. T1 against T0 on the same seeds
    say("\n-- 2. T1 against T0 on the same seeds (features with a true point), by sector")
    both = t0tr & t1tr
    dep = np.abs(A["t1_rho"] - A["t0_rho"]) > 3 * A["t0_sigma"]
    shorter = A["t1_rungs"] < A["t0_rungs"]
    out["t1_vs_t0"] = {}
    for k in SECT:
        m = S[k]
        nb = int((both & m).sum())
        d = {"tracked by T0": int((t0tr & m).sum()), "tracked by T1": int((t1tr & m).sum()), "by both": nb,
             "T0 only": int((t0tr & ~t1tr & m).sum()), "T1 only": int((t1tr & ~t0tr & m).sum()),
             "both calibrated": int((both & m & ~miss0 & ~miss1).sum()), "both miss": int((both & m & miss0 & miss1).sum()),
             "T1 misses, T0 not": int((both & m & miss1 & ~miss0).sum()),
             "  of which T1 departs > 3 sigma_T0": int((both & m & miss1 & ~miss0 & dep).sum()),
             "  of which T1 stops earlier (not departing)": int((both & m & miss1 & ~miss0 & ~dep & shorter).sum()),
             "  of which neither": int((both & m & miss1 & ~miss0 & ~dep & ~shorter).sum()),
             "T0 misses, T1 not": int((both & m & miss0 & ~miss1).sum()),
             "T1 misses among T1 only": int((t1tr & ~t0tr & m & miss1).sum()),
             "T0 misses among T0 only": int((t0tr & ~t1tr & m & miss0).sum())}
        cal1 = 1 - miss1[t1tr & m].mean()
        cal0 = 1 - miss0[t0tr & m].mean()
        d["T1 calibrated"], d["T0 calibrated"] = float(cal1), float(cal0)
        d["T1 calibrated on both"], d["T0 calibrated on both"] = float(1 - miss1[both & m].mean()), float(1 - miss0[both & m].mean())
        d["T1 stops (T1 misses, T0 not)"] = {mk.STOP[int(c)]: int(((both & m & miss1 & ~miss0) & (A["t1_stop"] == c)).sum())
                                            for c in np.unique(A["t1_stop"][both & m & miss1 & ~miss0])}
        out["t1_vs_t0"][k] = d
        say(f"   {k}: " + "; ".join(f"{kk} {v:.4f}" if isinstance(v, float) else f"{kk} {v}" for kk, v in d.items()))
    # T1's sector 15-60 by reference, beside T0's
    say("\n-- T1's and T0's calibration in sector 15-60 by reference (tracked, calibrated)")
    out["sector_15_60_by_reference"] = {}
    for j in refs:
        m = S["15-60"] & (A["j"] == j)
        r1, r0 = t1tr & m, t0tr & m
        out["sector_15_60_by_reference"][j] = {"T1": [int(r1.sum()), float(1 - miss1[r1].mean()) if r1.any() else None],
                                              "T0": [int(r0.sum()), float(1 - miss0[r0].mean()) if r0.any() else None]}
        say(f"   reference {j}: T1 {int(r1.sum()):,} {1 - miss1[r1].mean() if r1.any() else float('nan'):.3f}; "
            f"T0 {int(r0.sum()):,} {1 - miss0[r0].mean() if r0.any() else float('nan'):.3f}")
    # 3. the floor (instance 178, P-D18's known limitation: its gloss), on and off it, explanatory only (the truth's
    # instance; never a selection, and the verdict on the fresh path stands as judged)
    say("\n-- 3. the floor (instance 178) and the rest, by sector: T0 and T1 tracked, calibrated (explanatory only)")
    fl = A["iid"] == FLOOR
    out["floor"] = {}
    for k in SECT:
        d = {}
        for lab, m in (("floor", fl), ("off the floor", ~fl)):
            r0, r1 = t0tr & S[k] & m, t1tr & S[k] & m
            d[lab] = {"T0": [int(r0.sum()), float(1 - miss0[r0].mean())], "T1": [int(r1.sum()), float(1 - miss1[r1].mean())],
                      "T0_miss_median_signed_err": float(np.median(e0[r0 & miss0])) if (r0 & miss0).any() else None}
        out["floor"][k] = d
        say(f"   {k}: " + "; ".join(f"{lab} T0 {v['T0'][0]:,} {v['T0'][1]:.3f}, T1 {v['T1'][0]:,} {v['T1'][1]:.3f} (T0 misses' "
                                   f"median signed error {v['T0_miss_median_signed_err']:+.4f})" for lab, v in d.items()))
    say("   sector 15-60 on the floor, T0's miss rate by range and by reference (tracked, miss rate):")
    m = t0tr & S["15-60"] & fl
    say("      " + "; ".join(f"{k} {rate(miss0, m & (A['rng'] >= lo) & (A['rng'] < hi_)).strip()}"
                             for k, (lo, hi_) in rng_bins.items()))
    say("      " + "; ".join(f"{j}: {rate(miss0, m & (A['j'] == j)).strip()}" for j in refs))
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "deep", "motion"], capture_output=True, text=True,
                                cwd=ROOT).stdout.strip())
    out.update({"computed_by": {"deep-motion": {"commit": git, "deep_motion_clean": not dirty}},
                "seconds": round(time.perf_counter() - t0, 1)})
    say(f"== {out['seconds']} s; deep-motion {git[:7]} (deep/, motion/ clean: {not dirty})")
    if a.out:
        p = Path(a.out)
        p.write_text("\n".join(lines) + "\n")
        p.with_suffix(".json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
