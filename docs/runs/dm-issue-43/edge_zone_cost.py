"""#43, MF3a (P-D21): what MF1b's edge zone costs now, with MF2's tracker and the confirmation at 0.5 m. A diagnostic on
R3 (development): it reads the truth to measure, judges nothing, and changes no setting.

MF1b's edge zone (P-D13, mflow.SETTINGS_B) rejects every feature within 12 px of a jump in the flow's own estimates.
It was set before MF2 existed. Here the zone is varied:
    zone 12 px   MF1b as it is (the reference: on R3 it must reproduce run 2's T1, stage16_all.json);
    zone 6 px    the same jumps, grown 6 px;
    no zone      every feature MF1 detects.
At each reference: one detect (SETTINGS_B, which also gives the features before the zone and the jumps), and T1 (the
real tracker, MF2 as merged: TRACK and P-D19's sigma^ model, M2+Q from sigma_model_r3.json) on every detected
feature. Each track is independent of the others, so each variant is a subset of the same tracks (checked: X1 in the
sandbox; the reproduction of run 2 on R3).

Reported per path and variant (nothing gated):
- the seeds, T1's tracked features, reach and median error (seed -> final), T1's calibration (T1a's measure);
- the models at 0.5 m (cf.models, S2's gate, stage16's T1b): T1's, the track-confirmed one and the seeds' (cells,
  share right, gate), and T1 moved 20 % (a control: its gate must not pass), and the cells each variant adds to the
  12 px one, with their net share right ((right x cells)(V) - (right x cells)(12 px)) / (cells(V) - cells(12 px));
- per feature, by the distance to the nearest flow jump (<= 2, 3-6, 7-12, > 12 px: the last is what MF1b keeps) and
  by the distance to the nearest true depth edge (<= 2, 3-4, 5-12, > 12 px; the truth's range ratio > 1.10): the seeds,
  the share tracked, T1's median |error|, its share within 10 %, its calibration, and the seed's share within 10 %.

    .venv/bin/python docs/runs/dm-issue-43/edge_zone_cost.py --r3 --workers 12 --out docs/runs/dm-issue-43/edge_zone_cost_r3.txt
    .venv/bin/python docs/runs/dm-issue-43/edge_zone_cost.py --dry --chat --out docs/runs/dm-issue-43/edge_zone_cost_dry.txt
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
from deep import confirm as cf, mflow as mf, mtrack as mk, straight as st  # noqa: E402

RUN2 = "docs/runs/dm-issue-41/stage16_all.json"
SIGMA = "docs/runs/dm-issue-41/sigma-model/sigma_model_r3.json"
R3 = {"straight": ("runs/r3-straight", "runs/r3-straight-1024"), "turn": ("runs/r3-turn", "runs/r3-turn-1024")}
VARIANTS = {"zone 12 px (MF1b)": 12, "zone 6 px": 6, "no zone": 0}
RINGS = ("jump <= 2 px", "jump 3-6 px", "jump 7-12 px", "jump > 12 px (MF1b keeps)")
TEDGE = ("true edge <= 2 px", "true edge 3-4 px", "true edge 5-12 px", "true edge > 12 px")
KEYS = ("rho", "sigma", "sigma_noise", "rungs", "last_m", "stop")
CTX = {}
lines = []


def say(m=""):
    print(m, flush=True)
    lines.append(m)


def tracker_settings():
    rec = json.loads((ROOT / SIGMA).read_text())
    return dict(mk.TRACK, sigma_model=("M2+Q", rec["fitted"]["M2+Q"]))


def edge_within(rng, r):
    """A true depth edge within r px (the truth's range ratio > mt.EDGE_RATIO; t0_cause.py's)."""
    mx, mn = np.zeros(rng.shape), np.full(rng.shape, np.inf)
    for dr in range(-r, r + 1):
        for dc in range(-r, r + 1):
            sh = mf._shift(rng, dr, dc)
            mx, mn = np.fmax(mx, sh), np.fmin(mn, sh)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (mx / mn) > mf.mt.EDGE_RATIO


def one_reference(j):
    hi, lo, truth, s, max_seeds = (CTX[k] for k in ("hi", "lo", "truth", "s", "max_seeds"))
    tj = time.perf_counter()
    _, c, R, I, _ = hi[j]
    c, R = np.asarray(c, float), np.asarray(R, float)
    nz = mf.noise_model(np.asarray(I, float), np.asarray(lo[j][3], float), mf.SETTINGS_B)
    o = mf.detect(hi, j, nz, mf.SETTINGS_B)
    rng = mk._truth_range(truth, j, c)
    det0 = o["detected_before_zone"] & (o["rho"] > 0)
    jump = o["jump"].astype(np.float64)
    zone = {12: o["zone"], 6: mf._maxf(jump, 6) > 0, 2: mf._maxf(jump, 2) > 0, 0: np.zeros(jump.shape, bool)}
    same12 = bool(np.array_equal(det0 & ~zone[12], o["detected"] & (o["rho"] > 0)))
    r_, c_ = np.nonzero(det0)
    if max_seeds and len(r_) > max_seeds:
        sel = np.sort(np.random.default_rng(j).choice(len(r_), max_seeds, replace=False))
        r_, c_ = r_[sel], c_[sel]
    seeds = {"rows": r_, "cols": c_, "rho0": o["rho"][r_, c_], "sig0": o["sigma"][r_, c_],
             "sig0_noise": o["sigma_noise"][r_, c_]}
    rt = 1.0 / rng[r_, c_]
    psi = o["psi"][r_, c_]
    ring = np.full(len(r_), 3)
    ring[zone[12][r_, c_]] = 2
    ring[zone[6][r_, c_]] = 1
    ring[zone[2][r_, c_]] = 0
    te = np.full(len(r_), 3)
    te[edge_within(rng, 12)[r_, c_]] = 2
    te[edge_within(rng, 4)[r_, c_]] = 1
    te[edge_within(rng, 2)[r_, c_]] = 0
    tr = mk.track_reference(hi, j, nz, seeds, s=s, mode="real", imgs={})
    W = I.shape[1]
    rows = {}
    for label, zp in VARIANTS.items():
        m = ~zone[zp][r_, c_]
        t1 = mk._rows(c, R, r_, c_, tr["rho"], psi, W, m & (tr["rungs"] >= 1) & (tr["rho"] > 0))
        rows[label] = {"seeds": mk._rows(c, R, r_, c_, seeds["rho0"], psi, W, m), "T1": t1,
                       "track-confirmed": mk._rows(c, R, r_, c_, tr["rho"], psi, W,
                                                   m & (tr["last_m"] >= s["track_confirm_m"] - 1e-9) & (tr["rho"] > 0)),
                       "T1 moved 20 %": {"X": c + mk.MOVED * (t1["X"] - c), "psi": t1["psi"]}}
    arrs = {"j": np.full(len(r_), j), "psi": psi, "rt": rt, "rng": rng[r_, c_], "rho0": seeds["rho0"],
            "sig0": seeds["sig0"], "ring": ring, "tedge": te, **{k: tr[k] for k in KEYS}}
    cost = {"j": j, "seeds": int(len(r_)), "kept_12": int((ring == 3).sum()), "same_as_mf1b": same12,
            "seconds": round(time.perf_counter() - tj, 1)}
    return arrs, rows, mk.per_ref_entry(c, R, truth[j][1]), cost


def by_class(A, cls, names, has):
    out = {}
    tracked = (A["rungs"] >= 1) & np.isfinite(A["rho"]) & has
    rel = A["rho"] / A["rt"] - 1
    rel0 = A["rho0"] / A["rt"] - 1
    cal = np.abs(A["rho"] - A["rt"]) <= 1.96 * A["sigma"]
    for i, nm in enumerate(names):
        m = has & (cls == i)
        t = tracked & (cls == i)
        out[nm] = {"seeds": int(m.sum()), "tracked_share": float(t.sum() / max(m.sum(), 1)),
                   "seed_within_10pc": float(np.mean(np.abs(rel0[m]) <= 0.10)) if m.any() else None,
                   "t1_median_abs": float(np.median(np.abs(rel[t]))) if t.any() else None,
                   "t1_within_10pc": float(np.mean(np.abs(rel[t]) <= 0.10)) if t.any() else None,
                   "t1_calibrated": float(np.mean(cal[t])) if t.any() else None}
    return out


def evaluate(name, hi, lo, truth, refs, fan, s, max_seeds, workers, run2=None):
    t0 = time.perf_counter()
    CTX.update(hi=hi, lo=lo, truth=truth, s=s, max_seeds=max_seeds)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as ex:
            res = list(ex.map(one_reference, refs))
    else:
        res = [one_reference(j) for j in refs]
    A = {k: np.concatenate([r[0][k] for r in res]) for k in res[0][0]}
    per_ref = {j: r[2] for j, r in zip(refs, res)}
    cost = [r[3] for r in res]
    for cs in cost:
        say(f"   {name} reference {cs['j']}: {cs['seeds']} seeds before the zone, {cs['kept_12']} kept by MF1b "
            f"(same as detect's: {cs['same_as_mf1b']}), {cs['seconds']:.0f} s")
    has = np.isfinite(A["rt"])
    pos = cf.positions(hi, refs)
    surf = st.surface_band(per_ref, truth, hi, None)
    out = {"references": list(refs), "cost": cost, "variants": {}, "checks": []}
    for label, zp in VARIANTS.items():
        keepv = {12: A["ring"] == 3, 6: A["ring"] >= 2, 0: np.ones(len(A["ring"]), bool)}[zp]
        cal = mk._calib(A, has & keepv & (A["rungs"] >= 1) & np.isfinite(A["rho"]), s, terms=())
        rep = mk._report(A, has & keepv)
        models = {}
        for kind in ("T1", "track-confirmed", "seeds", "T1 moved 20 %"):
            row = {j: r[1][label][kind] for j, r in zip(refs, res)}
            m, _ = cf.models(row, per_ref, truth, fan, surf, None, hi, pos, mk.SECTORS_B)
            e = m["spans"]["0.5"]
            models[kind] = {"cells": e["model"]["cells"], "right": e["model"]["right"], "gate": e["gate"]["result"],
                            "gate_parts": e["gate"]["parts"], "all_cells": m["all"]["cells"], "all_right": m["all"]["right"]}
        out["variants"][label] = {"seeds": int(keepv.sum()), "calibration": {k: cal[k] for k in ("tracked", "calibrated",
                                                                                              "sigma_halved", "sectors")},
                                  "report": {k: rep.get(k) for k in ("tracked", "median_rel_err_seed",
                                                                      "median_rel_err_final", "by_rungs", "stops")},
                                  "models": models}
    base = out["variants"]["zone 12 px (MF1b)"]["models"]
    for label, v in out["variants"].items():
        for kind in ("T1", "track-confirmed", "seeds"):
            a, b = v["models"][kind], base[kind]
            d = a["cells"] - b["cells"]
            v["models"][kind]["added_cells"] = d
            v["models"][kind]["added_net_right"] = (float((a["right"] * a["cells"] - b["right"] * b["cells"]) / d)
                                                    if d > 0 and a["right"] is not None and b["right"] is not None else None)
    out["by_jump_ring"] = by_class(A, A["ring"], RINGS, has)
    out["by_true_edge"] = by_class(A, A["tedge"], TEDGE, has)
    out["same_as_mf1b_everywhere"] = all(cs["same_as_mf1b"] for cs in cost)
    if run2 is not None:
        r0 = run2["paths"][name]["calibration"]["T1"]
        c12 = out["variants"]["zone 12 px (MF1b)"]["calibration"]
        ok = c12["tracked"] == r0["tracked"] and abs(c12["calibrated"] - r0["calibrated"]) < 1e-12
        out["checks"].append({"check": f"T1 on MF1b's seeds ({name}) reproduces {RUN2}", "ok": bool(ok),
                              "value": {"tracked": [c12["tracked"], r0["tracked"]],
                                        "calibrated": [c12["calibrated"], r0["calibrated"]]}})
    out["seconds"] = round(time.perf_counter() - t0, 1)
    return out, A


def show(name, out):
    f = lambda x, d=4: "-" if x is None else f"{x:.{d}f}"
    say(f"== {name} ({out['seconds']:.0f} s): MF1b's subset equals detect's at every reference: "
        f"{out['same_as_mf1b_everywhere']}")
    for c in out["checks"]:
        say(f"   {'PASS' if c['ok'] else 'FAIL'} {c['check']}: {c['value']}")
    say("   variant: seeds | T1 tracked, calibrated (sectors 15-60/60-120/120-165) | median |e| seed -> final | "
        "at 0.5 m, cells / right / gate: T1 (added, net right) ; track-confirmed ; seeds ; T1 moved 20 % (control)")
    for label, v in out["variants"].items():
        cal, rep, m = v["calibration"], v["report"], v["models"]
        sec = "/".join(f(x["calibrated"], 3) for x in cal["sectors"].values())
        say(f"   {label:>18}: {v['seeds']:,} | {cal['tracked']:,}, {f(cal['calibrated'], 3)} ({sec}) | "
            f"{f(rep['median_rel_err_seed'])} -> {f(rep['median_rel_err_final'])} | "
            f"T1 {m['T1']['cells']:,}/{f(m['T1']['right'])}/{m['T1']['gate']} (+{m['T1']['added_cells']:,}, "
            f"{f(m['T1']['added_net_right'])}) ; tc {m['track-confirmed']['cells']:,}/{f(m['track-confirmed']['right'])}"
            f"/{m['track-confirmed']['gate']} ; seeds {m['seeds']['cells']:,}/{f(m['seeds']['right'])}/{m['seeds']['gate']}"
            f" ; moved {m['T1 moved 20 %']['cells']:,}/{f(m['T1 moved 20 %']['right'])}/{m['T1 moved 20 %']['gate']}")
    for key, title in (("by_jump_ring", "by the distance to the nearest flow jump"),
                       ("by_true_edge", "by the distance to the nearest true depth edge")):
        say(f"   per feature, {title}: seeds | tracked | seed within 10 % | T1 median |e|, within 10 %, calibrated")
        for nm, r in out[key].items():
            say(f"   {nm:>26}: {r['seeds']:,} | {f(r['tracked_share'], 3)} | {f(r['seed_within_10pc'], 3)} | "
                f"{f(r['t1_median_abs'])}, {f(r['t1_within_10pc'], 3)}, {f(r['t1_calibrated'], 3)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r3", action="store_true")
    ap.add_argument("--dry", action="store_true", help="the fixture room's line, references 50 and 100 (plumbing)")
    ap.add_argument("--max-seeds", type=int, default=None)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--chat", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t0 = time.perf_counter()
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "deep", "motion"], capture_output=True, text=True,
                                cwd=ROOT).stdout.strip())
    s = tracker_settings()
    rec = {"script": "docs/runs/dm-issue-43/edge_zone_cost.py", "mode": "r3" if a.r3 else "dry", "settings": s,
           "detector": mf.SETTINGS_B, "variants": VARIANTS, "paths": {}, "checks": []}
    if a.r3:
        from deep import assess as asx, e2e, oracle as orc
        run2 = json.loads((ROOT / RUN2).read_text())
        for name, (r128, r1024) in R3.items():
            _, L = orc.load(r128)
            refs = asx.references(len(L))
            l128, truth, fan, _ = e2e.render_path(r128, refs=refs)
            l1024, _, _, _ = e2e.render_path(r1024, refs=refs)
            out, A = evaluate(name, l1024, l128, truth, refs, fan, s, a.max_seeds, a.workers, run2=run2)
            rec["paths"][name] = out
            rec["checks"] += out["checks"]
            show(name, out)
            Path("runs/mf3a").mkdir(parents=True, exist_ok=True)
            np.savez_compressed(f"runs/mf3a/edge_zone_cost_{name}.npz", **A)
    else:
        from deep import sensor as sn
        hi = mf.RoomLooks("line", K=170, cache="runs/stage15-dry/room", level="1024")
        lo = mf.RoomLooks("line", K=170, cache="runs/stage15-dry/room", level="128", shared=hi)
        refs = [50, 100]
        truth = {j: hi.truth(j) for j in refs}
        out, A = evaluate("fixture line", hi, lo, truth, refs, sn.SlitFan(width=hi.W), s, a.max_seeds or 1500,
                          a.workers)
        # X1: each track is independent of the others: T1 on MF1b's own seeds equals the subset of T1 on all of them
        j = refs[0]
        nz = mf.noise_model(np.asarray(hi[j][3], float), np.asarray(lo[j][3], float), mf.SETTINGS_B)
        o = mf.detect(hi, j, nz, mf.SETTINGS_B)
        d0 = o["detected_before_zone"] & (o["rho"] > 0)
        r_, c_ = np.nonzero(d0)
        sel = np.sort(np.random.default_rng(j).choice(len(r_), min(1500, len(r_)), replace=False))
        r_, c_ = r_[sel], c_[sel]
        seeds = {"rows": r_, "cols": c_, "rho0": o["rho"][r_, c_], "sig0": o["sigma"][r_, c_],
                 "sig0_noise": o["sigma_noise"][r_, c_]}
        full = mk.track_reference(hi, j, nz, seeds, s=s, mode="real", imgs={})
        kept = ~o["zone"][r_, c_]
        sub = mk.track_reference(hi, j, nz, mk._sub(seeds, kept), s=s, mode="real", imgs={})
        same = all(np.array_equal(full[k][kept], sub[k], equal_nan=True) for k in KEYS + ("q", "J"))
        other = mk.track_reference(hi, j, nz, mk._sub(seeds, kept), s=dict(s, sigma_model=None), mode="real", imgs={})
        differs = not all(np.array_equal(other[k], sub[k], equal_nan=True) for k in ("rho", "sigma"))
        rec["checks"].append({"check": "X1: T1 on MF1b's seeds equals the same seeds' tracks from T1 on all seeds",
                              "ok": same, "value": {"seeds": int(len(r_)), "kept": int(kept.sum())},
                              "control": "with TRACK's sigma^ (no P-D19 model) the tracks must differ",
                              "control_fails": differs})
        say(f"   {'PASS' if same else 'FAIL'} X1: T1 on MF1b's {int(kept.sum())} seeds equals their tracks from T1 on all "
            f"{len(r_)} (reference {j}); control (TRACK's sigma^): {'differs, as it must' if differs else 'DOES NOT DIFFER'}")
        rec["paths"]["fixture line"] = out
        show("fixture line", out)
        Path("runs/mf3a").mkdir(parents=True, exist_ok=True)
        np.savez_compressed("runs/mf3a/edge_zone_cost_dry.npz", **A)
    rec.update({"computed_by": {"deep-motion": {"commit": git, "deep_motion_clean": not dirty}},
                "machine": "Chat sandbox" if a.chat else "as run", "seconds": round(time.perf_counter() - t0, 1)})
    say(f"== {rec['seconds']} s; deep-motion {git[:7]} (deep/, motion/ clean: {not dirty})")
    if a.out:
        p = Path(a.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(lines) + "\n")
        p.with_suffix(".json").write_text(json.dumps(rec, indent=1, default=float))
    return 0 if all(c["ok"] and c.get("control_fails", True) for c in rec["checks"]) else 1


if __name__ == "__main__":
    sys.exit(main())
