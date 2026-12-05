"""#41, P-D18 item 2: is sigma^'s noise part honest on the Classroom's renders? (Code; a diagnostic: no selection, nothing
judged, no setting changed.)

R3's straight path is rendered twice at 1024 spp from the same scene and poses: A, R3's own (seeds 27000 + k), and B
(seeds 47000 + k). T0 runs on each as stage16 runs it (deep/mtrack.py's track_reference, TRACK, mode "oracle"), with
the same MF1b seeds (detected on A, as in stage16_T0.json), the same 128-spp render for the noise model (each run's
noise model from its own 1024 render and that 128 one), the same references and the same truth. The model errors are
the same in both runs; the noise differs. On the features that accept the same rungs in both (rungs, and hist's
finite pattern):
    z = (rho_a - rho_b) / sqrt(sigma_a^2 + sigma_b^2), sigma the noise part (sigma_noise),
whose rms is 1, with 68 % within 1 and 95 % within 1.96, if the noise part is honest (a Gaussian).

The seed is the same in both runs. In the GLS it is independent of the rungs (C[0, k] = 0), with weight w0 = sigma^2 / v0
(v0 = MF1b's whole sigma^2, TRACK's seed_var "total"), so it adds w0^2 v0 = sigma^4 / v0 to each sigma^2 but cancels,
up to (w0_a - w0_b) rho0, in rho_a - rho_b. So z is also given with the seed's share taken out:
    z_rungs = (rho_a - rho_b - (w0_a - w0_b) rho0) / sqrt(sigma_a^2 - sigma_a^4 / v0 + sigma_b^2 - sigma_b^4 / v0),
which tests the noise part of the rungs alone; on short tracks, where the seed weighs most, z understates the noise.

Checks first (each fails as stated):
1. B is R3's path: every look's pose and geometry (distance, instance) equal A's.
2. B's noise is its own: at looks 50, 105, 160, rms(A - B) / rms(A - the 128 render) is near sqrt(2) / 3 = 0.47 for
   independent noise (A and B at 1024 spp, the 128 render with 8 x their variance); 0.35-0.6 passes. The control that
   must fail: the original scene rendered again with A's seeds (runs/r3-turn-repro against R3's turn, #41's render
   test) gives ~1e-4.
3. Run A reproduces stage16_T0.json's straight path (tracked, calibrated at 1.5 %).

    .venv/bin/python docs/runs/dm-issue-41/noise_part.py --out docs/runs/dm-issue-41/noise-part/noise_part.txt
"""
import argparse
import json
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "external" / "fov-render"))
from deep import assess as asx, e2e, mflow as mf, mtrack as mk, oracle as orc  # noqa: E402

R128, RA, RB = "runs/r3-straight", "runs/r3-straight-1024", "runs/r3-straight-1024b"
RECORD = "docs/runs/dm-issue-41/stage16_T0.json"
FLOOR, BEAMS = 178, 110
INDEP_LOOKS, INDEP_RANGE = (50, 105, 160), (0.35, 0.6)
CTX = {}


def one_reference(j):
    hi_a, hi_b, lo, truth, s, recs = (CTX[k] for k in ("hi_a", "hi_b", "lo", "truth", "s", "recs"))
    _, c, R, I_a, _ = hi_a[j]
    c = np.asarray(c, float)
    nz_a = mf.noise_model(np.asarray(I_a, float), np.asarray(lo[j][3], float), mf.SETTINGS_B)
    nz_b = mf.noise_model(np.asarray(hi_b[j][3], float), np.asarray(lo[j][3], float), mf.SETTINGS_B)
    o = mf.detect(hi_a, j, nz_a, mf.SETTINGS_B)
    rng = mk._truth_range(truth, j, c)
    keep = o["detected"] & (o["rho"] > 0)
    r_, c_ = np.nonzero(keep)
    rt = 1.0 / rng[r_, c_]
    hit = np.isfinite(rt)
    r_, c_, rt = r_[hit], c_[hit], rt[hit]
    seeds = {"rows": r_, "cols": c_, "rho0": o["rho"][r_, c_], "sig0": o["sigma"][r_, c_],
             "sig0_noise": o["sigma_noise"][r_, c_]}
    out = {"j": np.full(len(r_), j), "rt": rt, "rho0": seeds["rho0"], "sig0": seeds["sig0"]}
    for tag, hi, nz in (("a", hi_a, nz_a), ("b", hi_b, nz_b)):
        tr = mk.track_reference(hi, j, nz, seeds, s=s, mode="oracle", truth_rho=rt)
        for k in ("rho", "sigma", "sigma_noise", "rungs", "hist"):
            out[f"{k}_{tag}"] = tr[k]
    H, W = rng.shape
    out["iid"] = np.asarray(orc.record(recs[j]).instance_id).reshape(H, W)[r_, c_]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    s = dict(mk.TRACK)
    rec0 = json.loads(Path(RECORD).read_text())
    assert json.loads(json.dumps(s)) == rec0["settings"], "TRACK differs from the T0 record's settings"
    assert s["seed_var"] == "total", "the seed's share below assumes v0 = MF1b's whole sigma^2"
    lines, rec = [], {"renders": {"128": R128, "A": RA, "B": RB}, "record": RECORD, "settings": s}
    say = lambda m: (print(m, flush=True), lines.append(m))
    t0 = time.perf_counter()
    ok_all = True

    # 1. the same path
    _, LA = orc.load(RA)
    _, LB = orc.load(RB)
    bad = [] if len(LA) == len(LB) else [f"{len(LA)} looks against {len(LB)}"]
    for k, ((pa, ca, Ra, sa), (pb, cb, Rb, sb)) in enumerate(zip(LA, LB)):
        if not (np.array_equal(ca, cb) and np.array_equal(Ra, Rb) and sa == sb):
            bad.append(f"look {k}: pose")
            continue
        ra, rb = orc.record(pa), orc.record(pb)
        if not (np.array_equal(ra.distance_m, rb.distance_m, equal_nan=True) and np.array_equal(ra.instance_id, rb.instance_id)):
            bad.append(f"look {k}: geometry")
    rec["check_same_path"] = {"looks": len(LB), "differences": bad, "ok": not bad}
    ok_all &= not bad
    say(f"== 1. B ({RB}, {len(LB)} looks): the same poses and geometry as A at every look: {not bad} {bad[:5]}")

    # 2. independent noise
    _, L128 = orc.load(R128)
    rec["check_independent"] = {}
    for k in INDEP_LOOKS:
        va, vb, v1 = (orc.record(L[k][0]).value.astype(np.float64) for L in (LA, LB, L128))
        okp = np.isfinite(va).all(-1) & np.isfinite(vb).all(-1) & np.isfinite(v1).all(-1)
        ratio = float(np.sqrt(np.mean((va - vb)[okp] ** 2)) / np.sqrt(np.mean((va - v1)[okp] ** 2)))
        rec["check_independent"][k] = {"ratio": ratio, "ok": INDEP_RANGE[0] <= ratio <= INDEP_RANGE[1]}
        ok_all &= rec["check_independent"][k]["ok"]
        say(f"== 2. look {k}: rms(A - B) / rms(A - 128 spp) {ratio:.3f} (independent noise: ~0.47; passes in "
            f"{INDEP_RANGE[0]}-{INDEP_RANGE[1]}): {rec['check_independent'][k]['ok']}")
    rp = Path("docs/runs/dm-issue-41/render_test_check.json")
    if rp.exists():
        ctl = json.loads(rp.read_text())["reproducibility"]
        say(f"  the control (the same seeds, #41's render test): rms difference / noise {max(v['ratio'] for v in ctl.values()):.1e}")

    # 3. T0 on A and B
    _, L = orc.load(R128)
    refs = asx.references(len(L))
    l128, truth, _, _ = e2e.render_path(R128, refs=refs)
    la, _, _, _ = e2e.render_path(RA, refs=refs)
    lb, _, _, _ = e2e.render_path(RB, refs=refs)
    CTX.update(hi_a=la, hi_b=lb, lo=l128, truth=truth, s=s, recs={j: LA[j][0] for j in refs})
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context("fork")) as ex:
        parts = list(ex.map(one_reference, refs))
    P = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    tr_a = (P["rungs_a"] >= 1) & np.isfinite(P["rho_a"])
    cal_a = np.abs(P["rho_a"] - P["rt"]) <= 1.96 * P["sigma_a"]
    r0 = rec0["paths"]["straight"]["calibration"]["T0"]
    repro = {"tracked": [int(tr_a.sum()), r0["tracked"]], "calibrated_1.5%": [float(cal_a[tr_a].mean()), r0["calibrated"]]}
    ok3 = repro["tracked"][0] == repro["tracked"][1] and abs(repro["calibrated_1.5%"][0] - r0["calibrated"]) < 1e-12
    rec["check_reproduces"] = {"ok": ok3, **repro}
    ok_all &= ok3
    tr_b = (P["rungs_b"] >= 1) & np.isfinite(P["rho_b"])
    cal_b = np.abs(P["rho_b"] - P["rt"]) <= 1.96 * P["sigma_b"]
    say(f"== 3. run A reproduces {RECORD}'s straight path: {ok3} {repro}; run B: tracked {int(tr_b.sum()):,}, "
        f"calibrated at 1.5 % {cal_b[tr_b].mean():.4f} ({time.perf_counter() - t0:.0f} s)")

    # the matched features
    same = tr_a & tr_b & (P["rungs_a"] == P["rungs_b"]) & np.all(np.isfinite(P["hist_a"]) == np.isfinite(P["hist_b"]), 1)
    same &= np.isfinite(P["sigma_noise_a"]) & np.isfinite(P["sigma_noise_b"])
    sa, sb, v0 = P["sigma_noise_a"], P["sigma_noise_b"], P["sig0"] ** 2
    d = P["rho_a"] - P["rho_b"]
    z = d / np.sqrt(sa ** 2 + sb ** 2)
    wa, wb = sa ** 2 / v0, sb ** 2 / v0
    with np.errstate(invalid="ignore"):
        z_r = (d - (wa - wb) * P["rho0"]) / np.sqrt(sa ** 2 - sa ** 4 / v0 + sb ** 2 - sb ** 4 / v0)
    rec["matched"] = {"features": int(same.sum()), "tracked_a": int(tr_a.sum()), "tracked_b": int(tr_b.sum())}
    say(f"== the matched features (tracked in both, the same rungs accepted): {int(same.sum()):,} of {int(tr_a.sum()):,} "
        f"tracked in A ({same.sum() / tr_a.sum():.1%}); the seed's weight w0 = sigma^2 / v0: median "
        f"{np.median(wa[same]):.3f}, 90th {np.percentile(wa[same], 90):.3f}")

    def stats(m):
        if m.sum() < 50:
            return None
        out = {"features": int(m.sum())}
        for tag, zz in (("z", z), ("z_rungs", z_r)):
            x = zz[m & np.isfinite(zz)]
            out[tag] = {"rms": float(np.sqrt(np.mean(x ** 2))), "robust_sd": float(1.4826 * np.median(np.abs(x - np.median(x)))),
                        "within_1": float((np.abs(x) <= 1).mean()), "within_1.96": float((np.abs(x) <= 1.96).mean()),
                        "median": float(np.median(x))}
        # the error split: e = m + n, the common part m (model errors and the seed's share) and each run's own noise n
        ea, eb = (P["rho_a"] - P["rt"])[m] / P["rt"][m], (P["rho_b"] - P["rt"])[m] / P["rt"][m]
        mad = lambda x: float(1.4826 * np.median(np.abs(x - np.median(x))))
        n_sd = mad(ea - eb) / np.sqrt(2)
        # var(ea + eb) = 4 var(m) + 2 var(n), var(ea - eb) = 2 var(n); robust sds stand in for the sds
        out["error_split"] = {"total_sd": mad(ea), "noise_sd": n_sd, "common_sd": float(np.sqrt(max(0.0, mad(ea + eb) ** 2 / 4 - n_sd ** 2 / 2))),
                              "claimed_noise_median": float(np.median((sa / P["rho_a"])[m]))}
        return out

    def show(label, r):
        if r is None:
            return
        z1, z2, es = r["z"], r["z_rungs"], r["error_split"]
        say(f"  {label}: {r['features']:,}; z rms {z1['rms']:.2f}, robust sd {z1['robust_sd']:.2f}, within 1 / 1.96 "
            f"{z1['within_1']:.1%} / {z1['within_1.96']:.1%} | the rungs alone: rms {z2['rms']:.2f}, robust sd "
            f"{z2['robust_sd']:.2f}, {z2['within_1']:.1%} / {z2['within_1.96']:.1%} | error (robust sd, of rho): total "
            f"{es['total_sd']:.4f}, noise {es['noise_sd']:.4f}, common {es['common_sd']:.4f}; claimed noise (median) "
            f"{es['claimed_noise_median']:.4f}")

    say("== z = (rho_a - rho_b) / sqrt(sigma_a^2 + sigma_b^2), sigma the noise part; a Gaussian: rms 1, robust sd 1, "
        "68.3 % / 95.0 % | the same with the seed's share taken out | the error's robust sd split into its common part "
        "and each run's noise, against the noise part sigma claims")
    rec["overall"] = stats(same)
    show("all", rec["overall"])
    rec["by_decile"] = {}
    sn = (sa / P["rho_a"])
    qs = np.percentile(sn[same], np.arange(0, 101, 10))
    say("== by decile of sigma_noise / rho (run A's)")
    for i in range(10):
        m = same & (sn >= qs[i]) & (sn <= qs[i + 1] if i == 9 else sn < qs[i + 1])
        r = stats(m)
        rec["by_decile"][f"{qs[i]:.4f}-{qs[i + 1]:.4f}"] = r
        show(f"{qs[i]:.4f}-{qs[i + 1]:.4f}", r)
    rec["by_last_rung"] = {}
    say("== by last rung")
    for t, kcm in enumerate(s["rungs_cm"], start=1):
        r = stats(same & (P["rungs_a"] == t))
        rec["by_last_rung"][f"{kcm} cm"] = r
        show(f"{kcm} cm", r)
    rec["by_surface"] = {}
    say("== by surface")
    for lab, m in (("the floor (sol)", P["iid"] == FLOOR), ("the beams", P["iid"] == BEAMS),
                   ("the rest", (P["iid"] != FLOOR) & (P["iid"] != BEAMS))):
        r = stats(same & m)
        rec["by_surface"][lab] = r
        show(lab, r)
    rec["ok_checks"] = bool(ok_all)
    rec["seconds"] = round(time.perf_counter() - t0, 1)
    say(f"== the checks: {ok_all}")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text("\n".join(lines) + "\n")
        Path(a.out).with_suffix(".json").write_text(json.dumps(rec, indent=1, default=float))
        np.savez_compressed("runs/s16-logs/noise_part_arrays.npz", **P)
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
