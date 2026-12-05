"""#43, P-D25 follow-up (Code, post hoc on own_support_r3, not declared, not gated, no candidate): own support is NaN
for some features on R3, and S refuses them (NaN >= 0.04 is False). This counts them, says why, and shows whether the
declared rows depend on it. It reuses own_support.py's functions unchanged and reads MF3a's arrays.

Why NaN: the reference look is NaN where the true range is not finite (rays that hit no geometry); the 0.7 px blur, the
5-point gradient and the 9 x 9 box carry a NaN pixel to every pixel within about 6 px of it.

Rows (each fused and judged exactly as own_support.py's models):
    zone 6 px + S             the declared row, recomputed (must equal own_support_r3.json)
    S, NaN kept               no zone, support >= 0.04 or NaN
    zone 6 px + S, NaN kept   the 6 px zone and (support >= 0.04 or NaN)
    zone 6 px, NaN refused    the 6 px zone, refusing only the NaN-support features (no support test)
Checks:
    pixels    every reference: the look's NaN pixels are exactly its non-finite true-range pixels. Control: the
              look's NaN mask shifted by one column must not equal the non-finite range mask.
    join      as own_support.py (reference and true inverse range); control shifted by one.
    repro     the recomputed "zone 6 px + S" rows equal own_support_r3.json (cells, share right, gate). Control: the
              "zone 6 px" rows must not equal them.

    .venv/bin/python docs/runs/dm-issue-43/own_support_nan.py --workers 12 --out docs/runs/dm-issue-43/own_support_nan_r3.txt
"""
import argparse
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("own_support", HERE / "own_support.py")
osup = importlib.util.module_from_spec(spec)
sys.modules["own_support"] = osup  # the worker processes pickle its functions by module name
spec.loader.exec_module(osup)
from deep import assess as asx, confirm as cf, e2e, mtrack as mk, oracle as orc  # noqa: E402

ROOT = osup.ROOT
say, lines = osup.say, osup.lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arrays", default="runs/mf3a")
    ap.add_argument("--record", default="docs/runs/dm-issue-43/own_support_r3.json")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t0 = time.perf_counter()
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    ref_rec = json.loads(Path(a.record).read_text())
    rec = {"script": "docs/runs/dm-issue-43/own_support_nan.py", "post_hoc": True, "paths": {}, "checks": []}
    for name, (r128, r1024) in osup.R3.items():
        t1 = time.perf_counter()
        _, L = orc.load(r128)
        refs = asx.references(len(L))
        lo, truth, fan, _ = e2e.render_path(r128, refs=refs)
        looks, _, _, _ = e2e.render_path(r1024, refs=refs)
        # the pixels: the look's NaN pixels against the non-finite true range, every reference
        n_nan, n_bad, same, shifted_same = 0, 0, True, True
        for j in refs:
            I = np.asarray(looks[j][3], float)
            bad = ~np.isfinite(mk._truth_range(truth, j, np.asarray(looks[j][1], float)))
            n_nan += int(np.isnan(I).sum())
            n_bad += int(bad.sum())
            same &= bool(np.array_equal(np.isnan(I), bad))
            shifted_same &= bool(np.array_equal(np.roll(np.isnan(I), 1, 1), bad))
        c = {"check": f"pixels ({name}): the look's NaN pixels are its non-finite true-range pixels, every reference",
             "ok": same, "value": {"nan_pixels": n_nan, "nonfinite_range_pixels": n_bad, "references": len(refs)},
             "control": "the NaN mask shifted by one column must not equal it", "control_fails": not shifted_same}
        rec["checks"].append(c)
        say(f"== {name}")
        say(f"   {'PASS' if c['ok'] else 'FAIL'} {c['check']}: {n_nan:,} NaN pixels, {n_bad:,} non-finite range pixels "
            f"in {len(refs)} references (of {len(refs) * np.asarray(looks[refs[0]][3]).size:,} pixels); "
            f"control (shifted by one column): {'disagrees, as it must' if not shifted_same else 'AGREES'}")
        A = dict(np.load(Path(a.arrays) / f"edge_zone_cost_{name}.npz"))
        F = osup.features(looks, lo, truth, refs, a.workers, None)
        ok = np.array_equal(A["j"], F["j"]) and np.array_equal(A["rt"], F["rt"], equal_nan=True)
        sh = np.array_equal(A["rt"][1:], F["rt"][:-1], equal_nan=True)
        c = {"check": f"join ({name})", "ok": bool(ok), "control": "shifted by one", "control_fails": not sh}
        rec["checks"].append(c)
        say(f"   {'PASS' if ok else 'FAIL'} join: {len(F['j']):,} features ({time.perf_counter() - t1:.0f} s); control "
            f"(shifted by one): {'disagrees, as it must' if not sh else 'AGREES'}")
        if not ok:
            continue
        pos = cf.positions(looks, refs)
        per_ref = {j: mk.per_ref_entry(np.asarray(looks[j][1], float), np.asarray(looks[j][2], float), truth[j][1])
                   for j in refs}
        tracked = (A["rungs"] >= 1) & np.isfinite(A["rho"]) & (A["rho"] > 0)
        X = F["O"] + F["D"] * (1.0 / np.where(tracked, A["rho"], 1.0))[:, None]
        tracked &= np.all(np.isfinite(X), 1)
        sup = F["support"]
        nan = ~np.isfinite(sup)
        S = sup >= osup.R_DECLARED
        z6 = A["ring"] >= 2
        conf_m = A["last_m"] >= mk.TRACK["track_confirm_m"] - 1e-9
        ok10 = np.abs(A["rho"] / A["rt"] - 1.0) <= 0.10
        out = {"features": {}, "sets": {}}
        m = tracked & nan
        out["features"]["all"] = {"tracked": int(tracked.sum()), "nan": int(m.sum()),
                                  "within_10pc_nan": float(ok10[m].mean()) if m.any() else None,
                                  "within_10pc_finite": float(ok10[tracked & ~nan].mean())}
        say(f"   tracked features with NaN support: {m.sum():,} of {tracked.sum():,} ({m.sum() / tracked.sum():.2%}); "
            f"within 10 %: {ok10[m].mean():.3f} (finite support: {ok10[tracked & ~nan].mean():.3f})")
        for nm, lo_, hi_ in osup.CLASSES:
            for sn, sv in (("near side", False), ("far side", True)):
                k = tracked & (F["edge"] >= lo_) & (F["edge"] <= hi_) & (F["far"] == sv)
                if k.sum() >= 20:
                    out["features"][f"{nm}, {sn}"] = {
                        "tracked": int(k.sum()), "nan": int((k & nan).sum()),
                        "within_10pc_nan": float(ok10[k & nan].mean()) if (k & nan).sum() >= 20 else None,
                        "support_median_finite": float(np.median(sup[k & ~nan]))}
        say("   by the sharp edge and side: tracked; NaN support; within 10 % among them; median support (finite)")
        for kk, v in out["features"].items():
            if kk == "all":
                continue
            w = "-" if v["within_10pc_nan"] is None else f"{v['within_10pc_nan']:.2f}"
            say(f"      {kk:>20}: {v['tracked']:,}; {v['nan']:,}; {w}; {v['support_median_finite']:.3f}")
        variants = {"zone 6 px + S": z6 & S, "S, NaN kept": S | nan, "zone 6 px + S, NaN kept": z6 & (S | nan),
                    "zone 6 px, NaN refused": z6 & ~nan, "zone 6 px": z6}
        say("   models: cells / share right / gate (sectors 15-60, 60-120, 120-165: right, cells)")
        for kind, km in (("T1", tracked), ("track-confirmed", tracked & conf_m)):
            for vname, vm in variants.items():
                f = km & vm
                right, psi = osup.model(X[f], A["j"][f], pos, per_ref, truth, fan, looks)
                res = osup.summary(right, psi)
                res["features"] = int(f.sum())
                out["sets"][f"{kind}, {vname}"] = res
                sec = res.get("sectors", {})
                say(f"      {kind + ', ' + vname:>40} ({res['features']:,} features): {res['cells']:,} / "
                    f"{'-' if res['right'] is None else format(res['right'], '.4f')} / {res['gate']}" + (
                        "" if not sec else " (" + "; ".join(
                            f"{s_}: {'-' if sec[s_][0] is None else format(sec[s_][0], '.4f')}, {sec[s_][1]}"
                            for s_ in mk.SECTORS_B if s_ in sec) + ")"))
            key = lambda r: (r["cells"], r["right"], r["gate"])
            mine, theirs = out["sets"][f"{kind}, zone 6 px + S"], ref_rec["paths"][name]["sets"][f"{kind}, zone 6 px + S"]
            ctl = out["sets"][f"{kind}, zone 6 px"]
            c = {"check": f"repro ({name}, {kind}): zone 6 px + S equals own_support_r3.json", "ok": key(mine) == key(theirs),
                 "control": "the zone 6 px row must not equal it", "control_fails": key(ctl) != key(theirs)}
            rec["checks"].append(c)
            say(f"   {'PASS' if c['ok'] else 'FAIL'} {c['check']}: {key(mine)} vs {key(theirs)}; control (zone 6 px "
                f"{key(ctl)}): {'differs, as it must' if c['control_fails'] else 'EQUAL'}")
        rec["paths"][name] = out
    rec.update({"computed_by": {"deep-motion": {"commit": git}}, "machine": "as run",
                "seconds": round(time.perf_counter() - t0, 1)})
    say(f"== {rec['seconds']} s; deep-motion {git[:7]}")
    if a.out:
        p = Path(a.out)
        p.write_text("\n".join(lines) + "\n")
        p.with_suffix(".json").write_text(json.dumps(rec, indent=1, default=float))
    return 0 if all(c["ok"] and c["control_fails"] for c in rec["checks"]) else 1


if __name__ == "__main__":
    sys.exit(main())
