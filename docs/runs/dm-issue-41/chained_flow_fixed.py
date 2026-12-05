"""#41, the chained flow on a fixed set of features (reads chained_flow.py's per-feature arrays, runs/s16-logs/
chained_flow_<room>.npz; Chat sandbox, not gated; reads the truth, judges nothing).

chained_flow.py compares the methods on the same features within each row, but its rows hold different features (more
positions, fewer features seen at 80 % of them). Here every row holds one set: the features MF1 detected (noisy
looks) at >= 80 % of all the positions of the spacing (24 of 30 at 1 cm; 5 of 6 at 5 cm), that every fusion
estimates and that T0 and T1 tracked. The error of the noisy fusion splits exactly into
    the systematic part:  the clean fusion's error (the same positions, the same weights),
    the noise part:       noisy fusion - clean fusion,
whose robust sd, for noise independent between positions, would fall as 1 / sqrt(N). At 1 cm the positions share
looks (each uses p +/- 1, p +/- 2 cm), so their noise is correlated; at 5 cm they share none.

    .venv/bin/python docs/runs/dm-issue-41/chained_flow_fixed.py --out docs/runs/dm-issue-41/chained-flow/chained_flow_fixed.txt
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOMS = {"f_hi 3": "fhi3", "f_hi 30": "fhi30", "f_hi 30, sheen 0.15": "fhi30_sheen0.15"}
RANGE_BINS = {"< 2 m": (0.0, 2.0), "2-3 m": (2.0, 3.0), ">= 3 m": (3.0, 99.0)}
lines = []


def say(m=""):
    print(m, flush=True)
    lines.append(m)


def rsd(x):
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def fuse(E, V, valid, sel):
    w = np.where(valid[sel], 1.0 / np.where(valid[sel], V[sel], 1.0), 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.sum(np.where(valid[sel], E[sel], 0.0) * w, 0) / w.sum(0)


def room(f):
    A = np.load(f)
    rt, rng = A["rt"], A["rng"]
    En, Vn, Ec, Ech, Vch = A["E_noisy"], A["V_noisy"], A["E_clean"], A["E_chained"], A["V_chained"]
    valid = np.isfinite(En) & np.isfinite(Vn) & np.isfinite(Ec)
    vch = np.isfinite(Ech) & np.isfinite(Vch)
    K = En.shape[0]
    out = {}
    for spacing, idx in (("1 cm", list(range(K))), ("5 cm", list(range(0, K, 5)))):
        Ns = [n for n in (1, 2, 4, 8, 16, 30) if n <= len(idx)] if spacing == "1 cm" else list(range(1, len(idx) + 1))
        F = (valid[idx].sum(0) >= int(np.ceil(0.8 * len(idx)))) & A["T0_tracked"] & A["T1_tracked"] & valid[idx[0]]
        rows = {}
        for N in Ns:
            sel = idx[:N]
            fn, fc = fuse(En, Vn, valid, sel), fuse(Ec, Vn, valid, sel)
            fch = fuse(Ech, Vch, vch, sel)
            F &= np.isfinite(fn) & np.isfinite(fc) & np.isfinite(fch)
            rows[N] = (fn, fc, fch)
        res = {"features": int(F.sum()), "rows": {}}
        for N, (fn, fc, fch) in rows.items():
            en, ec, ech = fn[F] / rt[F] - 1, fc[F] / rt[F] - 1, fch[F] / rt[F] - 1
            noise = (fn[F] - fc[F]) / rt[F]
            r = {"noisy_median_abs": float(np.median(np.abs(en))), "noisy_p95_abs": float(np.percentile(np.abs(en), 95)),
                 "chained_median_abs": float(np.median(np.abs(ech))),
                 "systematic_median_abs": float(np.median(np.abs(ec))), "systematic_rsd": rsd(ec),
                 "systematic_p95_abs": float(np.percentile(np.abs(ec), 95)),
                 "noise_rsd": rsd(noise), "by_range": {}}
            for b, (lo, hi) in RANGE_BINS.items():
                m = (rng[F] >= lo) & (rng[F] < hi)
                if m.sum() >= 30:
                    r["by_range"][b] = {"n": int(m.sum()), "systematic_signed": float(np.median(ec[m])),
                                        "noisy_signed": float(np.median(en[m]))}
            res["rows"][N] = r
        for k in ("T0", "T1"):
            e = A[f"{k}_rho"][F] / rt[F] - 1
            res[k] = {"median_abs": float(np.median(np.abs(e))), "p95_abs": float(np.percentile(np.abs(e), 95)),
                      "by_range": {b: float(np.median(e[(rng[F] >= lo) & (rng[F] < hi)]))
                                   for b, (lo, hi) in RANGE_BINS.items() if ((rng[F] >= lo) & (rng[F] < hi)).sum() >= 30}}
        res["seed_median_abs"] = float(np.median(np.abs(A["rho0"][F] / rt[F] - 1)))
        out[spacing] = res
    # the far surfaces (>= 3 m), which few fixed sets keep (their parallax is small): MF1's systematic bias at N = 1 on
    # all of them, and on those seen at >= 80 % of the first N positions (1 cm), at N = 1 and at N, with T0's
    far = (rng >= 3.0) & A["T0_tracked"] & valid[0]
    out["far"] = {"n": int(far.sum()), "systematic_signed_N1": float(np.median(Ec[0][far] / rt[far] - 1)),
                  "share_seen_80pc_of_all": float(np.mean(valid[:, far].sum(0) >= int(np.ceil(0.8 * K)))), "by_N": {}}
    for N in (8, 16):
        Fn = far & (valid[:N].sum(0) >= int(0.8 * N))
        c1 = fuse(Ec, Vn, valid, [0])[Fn] / rt[Fn] - 1
        cN = fuse(Ec, Vn, valid, list(range(N)))[Fn] / rt[Fn] - 1
        out["far"]["by_N"][N] = {"n": int(Fn.sum()), "systematic_signed_N1": float(np.median(c1)),
                                 "systematic_signed_N": float(np.median(cN)),
                                 "T0_signed": float(np.median(A["T0_rho"][Fn] / rt[Fn] - 1))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arrays", default="runs/s16-logs")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rec = {"script": "docs/runs/dm-issue-41/chained_flow_fixed.py", "machine": "Chat sandbox", "rooms": {}}
    p = lambda x: f"{100 * x:.2f}"
    for name, tag in ROOMS.items():
        f = Path(a.arrays) / f"chained_flow_{tag}.npz"
        if not f.exists():
            continue
        r = room(f)
        rec["rooms"][name] = r
        for spacing, v in r.items():
            if spacing == "far":
                say(f"== {name}, the far surfaces (>= 3 m, T0 tracked): {v['n']}; MF1's systematic bias at N = 1 "
                    f"{p(v['systematic_signed_N1'])} %; {p(v['share_seen_80pc_of_all'])} % of them seen at >= 80 % of all "
                    f"positions; " + "; ".join(f"seen at >= 80 % of the first {N} ({x['n']}): {p(x['systematic_signed_N1'])} "
                                                f"-> {p(x['systematic_signed_N'])} % (T0 {p(x['T0_signed'])} %)"
                                                for N, x in v["by_N"].items()))
                continue
            say(f"== {name}, positions {spacing} apart: {v['features']} features (the same in every row); seed "
                f"{p(v['seed_median_abs'])} %, T0 {p(v['T0']['median_abs'])} % (95th {p(v['T0']['p95_abs'])}), T1 "
                f"{p(v['T1']['median_abs'])} %")
            say("   N: noisy median |e| (95th) | chained | systematic: median |e|, robust sd (95th) | noise part: robust sd,"
                " and N=1's / sqrt(N)")
            n1 = v["rows"][1]["noise_rsd"]
            for N, x in v["rows"].items():
                say(f"  {N:>2}: {p(x['noisy_median_abs'])} ({p(x['noisy_p95_abs'])}) | {p(x['chained_median_abs'])} | "
                    f"{p(x['systematic_median_abs'])}, {p(x['systematic_rsd'])} ({p(x['systematic_p95_abs'])}) | "
                    f"{p(x['noise_rsd'])}, {p(n1 / np.sqrt(N))}")
            last = v["rows"][max(v["rows"])]
            say("   signed median error by range, N=1 -> the last N, systematic (noisy): " + "; ".join(
                f"{b} {p(v['rows'][1]['by_range'][b]['systematic_signed'])} -> {p(last['by_range'][b]['systematic_signed'])}"
                f" ({p(v['rows'][1]['by_range'][b]['noisy_signed'])} -> {p(last['by_range'][b]['noisy_signed'])})"
                for b in last["by_range"] if b in v["rows"][1]["by_range"]) + "; T0: " + "; ".join(
                f"{b} {p(x)}" for b, x in v["T0"]["by_range"].items()))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text("\n".join(lines) + "\n")
        Path(a.out).with_suffix(".json").write_text(json.dumps(rec, indent=1, default=float))


if __name__ == "__main__":
    main()
