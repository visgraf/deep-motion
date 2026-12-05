"""#41, P-D19: why the sigma^-halved control stays above 80 % on R3 (Code's addendum to sigma_model.py --r3; a reading
of its per-feature arrays: no fit, nothing judged, no setting changed).

For each candidate, with R3's pooled fit (sigma_model_r3.json, "fitted"), z = |rho^ - rho_true| / sigma^ on T0's tracked
features, pooled and per path. Reported:
  - calibrated (|z| <= 1.96), halved (|z| <= 0.98), rms z, and the robust sd of the signed z (1.4826 MAD), beside a
    Gaussian's (95.0 %, 67.3 %, 1, 1);
  - the tail: P(|z| > 3) and P(|z| > 5) (a Gaussian: 0.27 %, 0.00006 %);
  - the rescaling test: sigma^ times any one factor s moves both numbers together. At the s where halved is 80 %
    (P-D16's bar), calibration is P(|z| <= 2 q80), q80 the 80th percentile of |z|; at the s where calibration is 93 %,
    halved is P(|z| <= q93 / 2); the factors are s = q80 / 0.98 and q93 / 1.96 (below 1: sigma^ shrunk). If the
    first is below 93 % (equivalently the second at or above 80 %), no rescaling of that candidate's shape meets both
    of #41's declared conditions; only its tail would have to change. A Gaussian gives 99.0 % and 63.5 % (its row,
    from 10^6 draws, is the reference the test must pass on).

    .venv/bin/python docs/runs/dm-issue-41/sigma_model_tail.py --out docs/runs/dm-issue-41/sigma-model/sigma_model_r3_tail.txt
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from deep import msigma as ms  # noqa: E402

ARRAYS = "runs/s16-logs/sigma_model_arrays.npz"
RECORD = "docs/runs/dm-issue-41/sigma-model/sigma_model_r3.json"
ROWS = ("M0", "M1+Q", "M2", "M2+Q", "TRACK (1.5 %)")


def stats(z, zs):
    a = np.abs(z)
    q80, q93 = np.quantile(a, 0.80), np.quantile(a, 0.93)
    return {"n": int(len(z)), "calibrated": float(np.mean(a <= ms.Z95)), "halved": float(np.mean(a <= ms.Z_HALF)),
            "rms_z": float(np.sqrt(np.mean(z ** 2))),
            "robust_sd_z": float(1.4826 * np.median(np.abs(zs - np.median(zs)))),
            "p_gt_3": float(np.mean(a > 3)), "p_gt_5": float(np.mean(a > 5)),
            "calibrated_at_halved_80": float(np.mean(a <= 2 * q80)), "halved_at_calibrated_93": float(np.mean(a <= q93 / 2)),
            "s_halved_80": float(q80 / ms.Z_HALF), "s_calibrated_93": float(q93 / ms.Z95)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    A = dict(np.load(ROOT / ARRAYS))
    rec = json.loads((ROOT / RECORD).read_text())
    keep = (A["rungs"] >= 1) & np.isfinite(A["rho"])
    spec = {c: (c, tuple(rec["fitted"][c][k] for k in ms.PARAMS[ms.CANDIDATES[c][0]])) for c in ROWS if c in rec["fitted"]}
    spec["TRACK (1.5 %)"] = ("M0", (0.015,))
    lines, out = [], {"arrays": ARRAYS, "record": RECORD, "rows": {}}

    def say(m=""):
        print(m, flush=True)
        lines.append(m)

    g = np.random.default_rng(0).normal(size=1_000_000)
    say("z = (rho^ - rho_true) / sigma^ on T0's tracked features, R3's pooled fit frozen (sigma_model_r3.json)")
    say(f"{'':>14} {'subset':>8} {'n':>7}  cal    halved  rms z  rsd z  |z|>3   |z|>5   cal@halved80 (s)    "
        f"halved@cal93 (s)")
    rows = [("Gaussian", "-", stats(g, g))]
    for label, (cand, p) in spec.items():
        rho, sig, _ = ms.apply(A, cand, p)
        zs = (rho - A["rt"]) / sig
        for sub, m in (("pooled", keep), ("straight", keep & (A["path"] == "straight")),
                       ("turn", keep & (A["path"] == "turn"))):
            m = m & np.isfinite(zs)
            rows.append((label, sub, stats(zs[m], zs[m])))
    for label, sub, s in rows:
        say(f"{label:>14} {sub:>8} {s['n']:>7}  {s['calibrated']:.3f}  {s['halved']:.3f}   {s['rms_z']:.2f}   "
            f"{s['robust_sd_z']:.2f}   {s['p_gt_3']:.4f}  {s['p_gt_5']:.5f}  {s['calibrated_at_halved_80']:.3f} "
            f"({s['s_halved_80']:.3f})   {s['halved_at_calibrated_93']:.3f} ({s['s_calibrated_93']:.3f})")
        out["rows"].setdefault(label, {})[sub] = s
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    out["computed_by"] = {"deep-motion": git}
    say(f"== deep-motion {git[:7]}")
    if a.out:
        p = Path(a.out)
        p.write_text("\n".join(lines) + "\n")
        p.with_suffix(".json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
