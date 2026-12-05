"""#47, why step B's baseline check failed (Code's, post hoc, not declared). step_b.py at 0011181 tracked its seeds with
mk.TRACK as it stands, while stage 16 (stage16_all_C.json: `--sigma-from sigma_model_r3.json --sigma-candidate M2+Q`)
and MF3a (edge_zone_cost.py's tracker_settings) tracked with mk.TRACK plus P-D19's sigma^ model, M2+Q. The settings
differ in that key only. This tracks MF1c's seeds of one reference (step_b.py's seeds and code path) both ways and
compares each track with MF3a's, feature by feature (runs/mf3a/edge_zone_cost_{path}.npz: MF2's T1 on every feature MF1
detected, which MF1c's seeds are among).

Check: MF1c's seeds are all among MF3a's features of the reference, and their seeds (rho0, sigma0) are MF3a's.
Expected if the sigma^ model is the cause: with M2+Q every track (rho^, sigma^, rungs, last_m) equals MF3a's; with
mk.TRACK as it stands, many differ. Changes no setting; deep/ untouched.

    .venv/bin/python docs/runs/dm-issue-47/step_b_cause.py --path straight --ref 50 --out docs/runs/dm-issue-47/step_b_cause.txt
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "external" / "fov-render"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import step_a as sa  # noqa: E402
from deep import assess as asx, e2e, mflow as mf, mtrack as mk, oracle as orc  # noqa: E402

SIGMA = "docs/runs/dm-issue-41/sigma-model/sigma_model_r3.json"
KEYS = ("rho", "sigma", "rungs", "last_m")
lines = []


def say(m=""):
    print(m, flush=True)
    lines.append(m)


def compare(tr, A, idx):
    out = {}
    for k in KEYS:
        a, b = np.asarray(tr[k], float), A[k][idx].astype(float)
        out[k] = int(np.sum(~((a == b) | (np.isnan(a) & np.isnan(b)))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default="straight")
    ap.add_argument("--ref", type=int, default=50)
    ap.add_argument("--arrays", default="runs/mf3a")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t0 = time.perf_counter()
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    r128, r1024 = sa.R3[a.path]
    _, L = orc.load(r128)
    refs = asx.references(len(L))
    l128, truth, fan, _ = e2e.render_path(r128, refs=refs)
    hi, _, _, _ = e2e.render_path(r1024, refs=refs)
    j = a.ref
    A = dict(np.load(Path(a.arrays) / f"edge_zone_cost_{a.path}.npz"))
    # MF3a's features of reference j, in their order (step_a.py's: SETTINGS_B, detected before the zone, rho > 0)
    _, c, R, I, _ = hi[j]
    nzB = mf.noise_model(np.asarray(I, float), np.asarray(l128[j][3], float), mf.SETTINGS_B)
    oB = mf.detect(hi, j, nzB, mf.SETTINGS_B)
    det0 = oB["detected_before_zone"] & (oB["rho"] > 0)
    rows = np.flatnonzero(A["j"] == j)
    if len(rows) != int(det0.sum()):
        say(f"FAIL join: MF3a has {len(rows):,} features at reference {j}, the recomputed det0 {int(det0.sum()):,}")
        return 1
    pos = -np.ones(det0.shape, np.int64)
    pos[det0] = rows                                          # np.nonzero's row-major order, as MF3a's
    # step_b.py's seeds and code path: SETTINGS_C, MF1c's seeds (detected, rho > 0)
    s = mf.SETTINGS_C
    nz = mf.noise_model(np.asarray(I, float), np.asarray(l128[j][3], float), s)
    o = mf.detect(hi, j, nz, s)
    mf1c = o["detected"] & (o["rho"] > 0)
    r_, c_ = np.nonzero(mf1c)
    idx = pos[r_, c_]
    inside = bool(np.all(idx >= 0))
    seeds = {"rows": r_, "cols": c_, "rho0": o["rho"][r_, c_], "sig0": o["sigma"][r_, c_],
             "sig0_noise": o["sigma_noise"][r_, c_]}
    same_seed = inside and bool(np.array_equal(seeds["rho0"], A["rho0"][idx]) and np.array_equal(seeds["sig0"], A["sig0"][idx]))
    say(f"== {a.path}, reference {j}: MF3a's features {len(rows):,} (det0 {int(det0.sum()):,}); MF1c's seeds {len(r_):,}")
    say(f"   {'PASS' if inside else 'FAIL'} MF1c's seeds are all among MF3a's features; "
        f"{'PASS' if same_seed else 'FAIL'} their seeds (rho0, sigma0) are MF3a's")
    rec = {"script": "docs/runs/dm-issue-47/step_b_cause.py", "by": "Code, post hoc, not declared", "path": a.path,
           "ref": j, "seeds": int(len(r_)), "inside": inside, "same_seed": same_seed, "ways": {}}
    if not inside:
        return 1
    fitted = json.loads((ROOT / SIGMA).read_text())["fitted"]["M2+Q"]
    for name, st_ in (("mk.TRACK as it stands (step_b.py at 0011181)", dict(mk.TRACK)),
                      ("mk.TRACK + P-D19's M2+Q (stage 16's, MF3a's)", dict(mk.TRACK, sigma_model=("M2+Q", fitted)))):
        t1 = time.perf_counter()
        tr = mk.track_reference(hi, j, nz, seeds, s=st_, mode="real", imgs={})
        d = compare(tr, A, idx)
        ok = np.isfinite(tr["rho"]) & (tr["rho"] > 0) & (tr["rungs"] >= 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            srel = tr["sigma"][ok] / tr["rho"][ok]
        rec["ways"][name] = {"differ_from_mf3a": d, "tracked": int(ok.sum()),
                             "sigma_rel_min": float(srel.min()), "sigma_rel_median": float(np.median(srel)),
                             "seconds": round(time.perf_counter() - t1, 1)}
        say(f"   {name}: tracks differing from MF3a's, of {len(r_):,}: " + "; ".join(f"{k} {v:,}" for k, v in d.items())
            + f"; tracked {int(ok.sum()):,}; sigma^/rho^ min {100 * srel.min():.2f} %, median {100 * np.median(srel):.2f} %"
            + f" ({time.perf_counter() - t1:.0f} s)")
    rec.update({"computed_by": {"deep-motion": {"commit": git}}, "machine": "as run",
                "seconds": round(time.perf_counter() - t0, 1)})
    say(f"== {rec['seconds']} s; deep-motion {git[:7]}")
    if a.out:
        p = Path(a.out)
        p.write_text("\n".join(lines) + "\n")
        p.with_suffix(".json").write_text(json.dumps(rec, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
