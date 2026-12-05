"""#47, step A (P-D33, Luiz, 2026-12-05, in Chat: "That's a good proposal! In the spirit of what I had in mind ; )"):
what MF's own tracks give when each is kept by its final sigma^ alone, with no edge zone and no cross-reference
confirmation, against N's coverage map. A diagnostic on R3 (development): it reads MF3a's per-feature arrays
(runs/mf3a/edge_zone_cost_{path}.npz: MF2's T1 on every feature MF1 detected, before any zone) and the truth, changes no
setting and tracks nothing.

The question: how much of the coverage did MF1b's zone and S2's two-reference confirmation cost? The incremental
proposal (dense, per-pixel depth filters along the path) keeps a pixel once its own variance is small enough; here that
rule is applied to the tracks MF already has.

Per path (R3's straight and turn, 12 references each), for each bound b on the final sigma^ / rho^ (0.5 % to 10 %, and
no bound): keep the tracked features (>= 1 rung) with sigma^ / rho^ <= b; fuse their points in 2 cm cells
(e2e.fuse_fast), every cell kept (no confirmation); judge each cell with stage 9's metric (e2e.cells_right) and the
surface's coverage as stage 8's (assess.covered on st.surface_band's cells, the same as cf.models'). The curve: cells,
share right, coverage.

The bars (the same 12 references, the same metric and coverage):
    straight   N's coverage map (P-D8, stage 13a): 26.5 % coverage at 97.91 % right
    turn       N (stage 14; the coverage map was not run on the turn): 26.6 % at 98.24 % right
Declared before the data: the curve passes the bar on a path if, at some bound b, coverage exceeds the bar's at a share
right at least the bar's. Reported, not judged.

Control (must fail): for each bound, as many tracked features chosen at random (seed 47): their share right must stay
below the sigma^ selection's. It is evaluated where the selection keeps at least 1,000 cells (S2's minimum for judging a
sector) and at most half the tracked features (above that a random draw is nearly the same set); elsewhere it is
reported as not evaluated, and it must be evaluated at one bound at least. (Set after the dry run, before any R3 data:
in the dry room the 0.75 % bound kept 7 features, all right, and a random 7 were all right too.)
Control (must fail): the points moved 20 % farther along their rays (mk.MOVED, as mf3c_r3.py's), at the 2 % bound and
with no bound: their share right must fall below the bar's.
Checks (each with a control that must fail):
    join    MF3a's arrays against the recomputed features (reference and true inverse range); control: shifted by one
    model   with no bound and S2's confirmation at 0.5 m, the model reproduces mf3c_r3.json's no-zone T1 (cells, share
            right); control: without the confirmation it differs
Also reported: the kept features by MF1b's zone ring (inside the 12 px zone or not).

S1/S2 (docs/standard.md): profile "ablation" (stage 16's values) with the confirmation as the change under study; the
departures are listed in STD below. Its minimum control, mirrored poses, is a tracking control and step A tracks
nothing: the tracks are MF3a's, which reproduced stage 16's T1 on MF1b's seeds (edge_zone_cost_r3.json), and stage
16's record carries it (stage16_all_C.json). check_record lists it as missing; step B, which tracks, runs it.

    .venv/bin/python docs/runs/dm-issue-47/step_a.py --r3 --workers 12 --out docs/runs/dm-issue-47/step_a_r3.txt
    .venv/bin/python docs/runs/dm-issue-47/step_a.py --dry --workers 2 --chat --out docs/runs/dm-issue-47/step_a_dry.txt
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
from deep import assess as asx, confirm as cf, e2e, mflow as mf, mtrack as mk, standard as sd, straight as st  # noqa: E402

R3 = {"straight": ("runs/r3-straight", "runs/r3-straight-1024"), "turn": ("runs/r3-turn", "runs/r3-turn-1024")}
BARS = {"straight": {"source": "N's coverage map (P-D8, stage13a.json)", "coverage": 0.265, "right": 0.9791},
        "turn": {"source": "N (stage14.json; the coverage map was not run on the turn)", "coverage": 0.2661,
                 "right": 0.9824},
        "dry": {"source": "none (the dry room)", "coverage": 1.0, "right": 1.0}}
MF3C = "docs/runs/dm-issue-43/mf3c_r3.json"
BOUNDS = (0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.05, 0.10, None)
MIN_CELLS = sd.GATE_MIN_CELLS                             # S2's minimum for judging a sector (1,000)
STD_VALUES = {"scene": "classroom", "spp": 1024, "noise_measured": True, "look_spacing_m": 0.01, "sensor": "panorama",
              "width": 720, "psi_deg": [15.0, 165.0], "lat_max_deg": 70.0,
              "frames": "the reference, MF1's four looks, and up to five rungs <= 64 cm ahead (MF3a's T1)",
              "frame_spacing_m": 0.1, "cell_m": 0.02, "metric": "stage 9", "confirm_span_m": "not applied",
              "confirm_rule": "none: every fused cell kept", "gate_right": "not applied: the curve is read against N's point",
              "gate_min_cells": 1000}
STD_DEPARTURES = {"frames": "MF2 tracks each seed through rungs 4-64 cm ahead, the spacing doubling (#41)",
                  "psi_deg": "P-D13: MF1b's ray set",
                  "confirm_rule": "the change under study (P-D33): each track kept by its own sigma^",
                  "confirm_span_m": "no confirmation (P-D33)",
                  "gate_right": "step A is read against N's coverage map, not gated (P-D33)"}
CTX = {}
lines = []


def say(m=""):
    print(m, flush=True)
    lines.append(m)


def one_reference(j):
    looks, lo, truth, max_seeds = (CTX[k] for k in ("hi", "lo", "truth", "max_seeds"))
    _, c, R, I, _ = looks[j]
    c = np.asarray(c, float)
    rng = mk._truth_range(truth, j, c)
    nz = mf.noise_model(np.asarray(I, float), np.asarray(lo[j][3], float), mf.SETTINGS_B)
    o = mf.detect(looks, j, nz, mf.SETTINGS_B)
    det0 = o["detected_before_zone"] & (o["rho"] > 0)
    r_, c_ = np.nonzero(det0)
    if max_seeds and len(r_) > max_seeds:
        sel = np.sort(np.random.default_rng(j).choice(len(r_), max_seeds, replace=False))
        r_, c_ = r_[sel], c_[sel]
    vloc, _ = mf.local_dirs(np.asarray(I).shape[1])
    d = vloc[r_, c_] @ np.asarray(R, float).T
    return {"j": np.full(len(r_), j), "rt": 1.0 / rng[r_, c_], "O": np.broadcast_to(c, d.shape).copy(), "D": d}


def features(looks, lo, truth, refs, workers, max_seeds):
    CTX.update(hi=looks, lo=lo, truth=truth, max_seeds=max_seeds)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as ex:
            parts = list(ex.map(one_reference, refs))
    else:
        parts = [one_reference(j) for j in refs]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def unconfirmed(X, ref, per_ref, truth, fan, rep):
    """Every fused cell of the points (no confirmation): cells, share right, coverage."""
    if not len(X):
        return {"cells": 0, "right": None, "coverage": 0.0}
    Xf, nref, dom, _ = e2e.fuse_fast(X, ref)
    right = e2e.cells_right(Xf, dom, per_ref, truth, fan)
    return {"cells": int(len(Xf)), "right": float(right.mean()), "coverage": float(asx.covered(rep, Xf[right]).mean())}


def confirmed(X, ref, per_ref, truth, fan, pos):
    Xf, nref, dom, cell_of = e2e.fuse_fast(X, ref)
    keep = cf.confirmed(nref, cf.spans(ref, cell_of, len(Xf), pos), 0.5)
    sel = np.flatnonzero(keep)
    right = e2e.cells_right(Xf[sel], dom[sel], per_ref, truth, fan) if len(sel) else np.zeros(0, bool)
    return {"cells": int(len(sel)), "right": float(right.mean()) if len(sel) else None}


def evaluate(name, A, F, per_ref, truth, fan, looks, refs, rec, mf3c=None):
    out = {"bar": BARS[name], "curve": [], "zone": {}}
    same = np.array_equal(A["j"], F["j"]) and np.array_equal(A["rt"], F["rt"], equal_nan=True)
    shifted = len(F["rt"]) > 1 and np.array_equal(A["rt"][1:], F["rt"][:-1], equal_nan=True)
    rec["checks"].append({"check": f"join ({name})", "ok": bool(same), "control": "shifted by one, they must not agree",
                          "control_fails": not shifted})
    say(f"   {'PASS' if same else 'FAIL'} join ({name}): {len(F['j']):,} features; control (shifted by one): "
        f"{'disagrees, as it must' if not shifted else 'AGREES'}")
    if not same:
        return out
    tracked = (A["rungs"] >= 1) & np.isfinite(A["rho"]) & (A["rho"] > 0)          # as mf3c_r3.py's
    X = F["O"] + F["D"] * (1.0 / np.where(tracked, A["rho"], 1.0))[:, None]
    tracked &= np.all(np.isfinite(X), 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        srel = np.where(tracked & np.isfinite(A["sigma"]), A["sigma"] / np.where(tracked, A["rho"], 1.0), np.inf)
    surf = st.surface_band(per_ref, truth, looks, None)
    rep = surf[1]
    pos = cf.positions(looks, refs)
    if mf3c is None:                                       # the dry room: the confirmation's code path, not judged
        mod = confirmed(X[tracked], A["j"][tracked], per_ref, truth, fan, pos)
        say(f"   (dry) no bound, confirmed at 0.5 m: {mod['cells']:,} cells, "
            f"{'-' if mod['right'] is None else format(100 * mod['right'], '.2f')} % right (not judged)")
    else:                                                  # the model check: no bound, S2's confirmation at 0.5 m
        mod = confirmed(X[tracked], A["j"][tracked], per_ref, truth, fan, pos)
        ref_ = mf3c["paths"][name]["sets"]["T1"]["no zone"]
        ok = mod["cells"] == ref_["cells"] and abs(mod["right"] - ref_["right"]) < 1e-12
        un = unconfirmed(X[tracked], A["j"][tracked], per_ref, truth, fan, rep)
        rec["checks"].append({"check": f"model ({name}): no bound, confirmed at 0.5 m, reproduces {MF3C}'s no-zone T1",
                              "ok": bool(ok), "value": [mod["cells"], mod["right"]],
                              "control": "without the confirmation it must differ",
                              "control_fails": un["cells"] != ref_["cells"]})
        say(f"   {'PASS' if ok else 'FAIL'} model ({name}): {mod['cells']:,} cells, {mod['right']:.6f}; control "
            f"(unconfirmed, {un['cells']:,} cells): {'differs, as it must' if un['cells'] != ref_['cells'] else 'SAME'}")
    bar = BARS[name]
    say(f"   {name}: the bar is {bar['source']}: {100 * bar['coverage']:.1f} % coverage at {100 * bar['right']:.2f} % "
        "right")
    say("      bound on sigma^/rho^: features kept; cells; right; coverage | random, as many: right; coverage")
    g = np.random.default_rng(47)
    ti = np.flatnonzero(tracked)
    for b in BOUNDS:
        keep = tracked & (srel <= (np.inf if b is None else b))
        r = unconfirmed(X[keep], A["j"][keep], per_ref, truth, fan, rep)
        r.update({"bound": b, "features": int(keep.sum())})
        if b is not None and r["cells"] >= MIN_CELLS and 0 < keep.sum() <= len(ti) // 2:
            pick = np.zeros(len(X), bool)
            pick[g.choice(ti, int(keep.sum()), replace=False)] = True
            rr = unconfirmed(X[pick], A["j"][pick], per_ref, truth, fan, rep)
            r["random"] = rr
            r["control_fails"] = bool(rr["right"] is not None and r["right"] is not None and rr["right"] < r["right"])
        r["passes_bar"] = bool(r["right"] is not None and r["coverage"] > bar["coverage"] and r["right"] >= bar["right"])
        out["curve"].append(r)
        rnd = r.get("random")
        say(f"      {'none' if b is None else format(100 * b, '.2g') + ' %':>8}: {r['features']:,}; {r['cells']:,}; "
            f"{'-' if r['right'] is None else format(100 * r['right'], '.2f')} %; {100 * r['coverage']:.1f} %"
            + (" | control not evaluated" if rnd is None and b is not None else "") + ("" if rnd is None else f" | {100 * rnd['right']:.2f} %; {100 * rnd['coverage']:.1f} %"
               f" ({'below, as it must' if r['control_fails'] else 'NOT BELOW'})")
            + ("  <- passes the bar" if r["passes_bar"] else ""))
    for k, z in (("outside MF1b's 12 px zone", A["ring"] == 3), ("inside it", A["ring"] < 3)):
        out["zone"][k] = {"tracked": int((tracked & z).sum()),
                          "kept_at_2pc": int((tracked & z & (srel <= 0.02)).sum())}
    say("      tracked features, and those with sigma^/rho^ <= 2 %, by MF1b's zone: " + "; ".join(
        f"{k}: {v['tracked']:,}, {v['kept_at_2pc']:,}" for k, v in out["zone"].items()))
    for b in (0.02, None):
        keep = tracked & (srel <= (np.inf if b is None else b))
        Xm = F["O"][keep] + mk.MOVED * (X[keep] - F["O"][keep])
        mv = unconfirmed(Xm, A["j"][keep], per_ref, truth, fan, rep)
        fails = None if mv["cells"] < MIN_CELLS else bool(mv["right"] < bar["right"])
        out.setdefault("moved", []).append({"bound": b, **mv, "control_fails": fails})
        rec["checks"].append({"check": f"moved 20 % ({name}, bound {b})", "ok": True,
                              "control": "points 20 % farther: share right below the bar's", "control_fails": fails})
        say(f"      control moved 20 % ({'none' if b is None else format(100 * b, '.2g') + ' %'}): {mv['cells']:,} "
            f"cells, {'-' if mv['right'] is None else format(100 * mv['right'], '.2f')} % right: "
            + ("not evaluated (fewer than 1,000 cells)" if fails is None else
               "below the bar, as it must" if fails else "NOT BELOW THE BAR"))
    out["passes_bar"] = any(r["passes_bar"] for r in out["curve"])
    ok_right = [r for r in out["curve"] if r["right"] is not None and r["right"] >= bar["right"]]
    out["best_coverage_at_bar_right"] = max((r["coverage"] for r in ok_right), default=None)
    say(f"   {name}: {'PASSES' if out['passes_bar'] else 'does not pass'} the bar; best coverage at >= "
        f"{100 * bar['right']:.2f} % right: "
        + ("none" if out["best_coverage_at_bar_right"] is None else f"{100 * out['best_coverage_at_bar_right']:.1f} %"))
    done = [r for r in out["curve"] if "control_fails" in r]
    for r in done:
        rec["checks"].append({"check": f"random control ({name}, bound {r['bound']})", "ok": True,
                              "control": "as many features at random: share right below the sigma^ selection's",
                              "control_fails": r["control_fails"]})
    rec["checks"].append({"check": f"random control evaluated at one bound at least ({name})", "ok": bool(done),
                          "value": [r["bound"] for r in done]})
    say(f"   {'PASS' if done else 'FAIL'} the random control was evaluated at {len(done)} bound(s) ({name}); elsewhere "
        f"not evaluated (fewer than {MIN_CELLS:,} cells, or more than half the tracked features kept)")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r3", action="store_true")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--arrays", default="runs/mf3a")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--chat", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t0 = time.perf_counter()
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "deep", "motion"], capture_output=True, text=True,
                                cwd=ROOT).stdout.strip())
    rec = {"script": "docs/runs/dm-issue-47/step_a.py", "mode": "r3" if a.r3 else "dry", "bounds": BOUNDS,
           "bars": BARS, "paths": {}, "checks": []}
    if a.r3:
        from deep import oracle as orc
        mf3c = json.loads((ROOT / MF3C).read_text())
        todo = []
        for name, (r128, r1024) in R3.items():
            _, L = orc.load(r128)
            refs = asx.references(len(L))
            l128, truth, fan, _ = e2e.render_path(r128, refs=refs)
            l1024, _, _, _ = e2e.render_path(r1024, refs=refs)
            todo.append((name, l1024, l128, truth, fan, refs, None))
    else:
        from deep import sensor as sn
        mf3c = None
        hi = mf.RoomLooks("line", K=170, cache="runs/stage15-dry/room", level="1024")
        lo = mf.RoomLooks("line", K=170, cache="runs/stage15-dry/room", level="128", shared=hi)
        refs = [50, 100]
        todo = [("dry", hi, lo, {j: hi.truth(j) for j in refs}, sn.SlitFan(width=hi.W), refs, 1500)]
    for name, looks, lo, truth, fan, refs, ms_ in todo:
        t1 = time.perf_counter()
        A = dict(np.load(Path(a.arrays) / f"edge_zone_cost_{name}.npz"))
        F = features(looks, lo, truth, refs, a.workers, ms_)
        per_ref = {j: mk.per_ref_entry(np.asarray(looks[j][1], float), np.asarray(looks[j][2], float), truth[j][1])
                   for j in refs}
        say(f"== {name}: {len(F['j']):,} features recomputed ({time.perf_counter() - t1:.0f} s)")
        rec["paths"][name] = evaluate(name, A, F, per_ref, truth, fan, looks, refs, rec, mf3c)
    if a.r3:
        rec["standard"] = sd.stamp("ablation", STD_VALUES, departures=STD_DEPARTURES,
                                   controls=["moved 20 %", "random selection, as many (seed 47)"])
    else:
        rec["standard"] = sd.stamp("dry", {"scene": "synthetic room of M4's fixture planes, ray-cast", "gated": False},
                                   controls=["moved 20 %", "random selection, as many (seed 47)"])
    say(f"   S1 record: profile {rec['standard']['profile']}; check_record: {rec['standard']['check_record'] or 'conforms'}")
    rec.update({"computed_by": {"deep-motion": {"commit": git, "deep_motion_clean": not dirty}},
                "machine": "Chat sandbox" if a.chat else "as run", "seconds": round(time.perf_counter() - t0, 1)})
    say(f"== {rec['seconds']} s; deep-motion {git[:7]} (deep/, motion/ clean: {not dirty})")
    if a.out:
        p = Path(a.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(lines) + "\n")
        p.with_suffix(".json").write_text(json.dumps(rec, indent=1, default=float))
    return 0 if all(c["ok"] and c.get("control_fails", True) is not False for c in rec["checks"]) else 1


if __name__ == "__main__":
    sys.exit(main())
