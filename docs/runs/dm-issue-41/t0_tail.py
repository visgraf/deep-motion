"""#41, the tail (Chat's ask, Luiz 2026-12-01): which observables of the tracker point at T0's misses on R3 (Code; a
diagnostic, not a check: it reads the truth to label the misses and changes no setting).

Reads t0_cause.py's per-feature arrays from a tracker that records them (82ef388 or later): each accepted rung's q
(`q`), the window's final gradients (`grad`: g_u, g_v per pixel, relative to rho). For T0's tracked features:
1. calibration at 2 % (as t0_cause.py: a miss is a feature that needs a term above 2 %), binned by the largest q over
   the accepted rungs (q_max) and by the final gradient's magnitude |grad|;
2. for thresholds on each (a feature is removed above the threshold): the share of the misses removed against the share
   of the tracked features removed, and the calibration of the features kept. The reference: a random score removes
   the misses in proportion to the features (its row, from a fixed seed). For the features kept: the term their 95 %
   would need, and the sigma-halved control at 2 % (t0_cause_more.py's part 6: sigma^ = sqrt(sigma_noise^2 +
   (0.02 rho^)^2), |e| <= 0.98 sigma^), and at the term where the kept features are 95 % calibrated (a Gaussian
   error gives 67 % there; P-D16's control must give < 80 %), to see whether the control could fail on what is kept;
3. the misses' classes, as in #41's section 3: a true depth edge within 2 px, the window not fully visible at some
   accepted rung (M1.3's test, as t0_cause_more.py), the turn's floor (instance 178): where each class falls on q_max
   and |grad|, and the share of its misses each threshold removes.

    .venv/bin/python docs/runs/dm-issue-41/t0_tail.py --out docs/runs/dm-issue-41/t0_tail.txt
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from deep import mtrack as mk, oracle as orc, sensor as sn  # noqa: E402

ARRAYS = "runs/s16-logs/t0_cause_arrays.npz"
R1024 = {"straight": "runs/r3-straight-1024", "turn": "runs/r3-turn-1024"}
RUNGS = mk.TRACK["rungs_cm"]
MISS_TERM = 0.02
FLOOR = 178
Q_BINS = (0.0, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.5001)
G_BINS = (0.0, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1, np.inf)
Q_THRESH = (1.4, 1.3, 1.2, 1.1, 1.0, 0.9, 0.8)
G_THRESH = (0.05, 0.03, 0.02, 0.01, 0.005)
SHARES = (0.02, 0.05, 0.1, 0.2)                       # the random reference's shares of features removed


def visibility(P):
    """The window's smallest visible fraction over the accepted rungs (t0_cause_more.py's part 3)."""
    n = len(P["rho"])
    minvis = np.ones(n)
    fan = None
    for name, rdir in R1024.items():
        _, L = orc.load(rdir)
        m = P["path"] == name
        for j in np.unique(P["j"][m]):
            rj = orc.record(L[j][0])
            H, W = (int(x) for x in rj.raster_shape)
            fan = fan or sn.SlitFan(width=W)
            pos = rj.position_w.astype(np.float64).reshape(H, W, 3)
            k = np.flatnonzero(m & (P["j"] == j))
            r, c = P["rows"][k], P["cols"][k]
            win = np.stack([pos[np.clip(r + dr, 0, H - 1), (c + dc) % W] for dr, dc in mk._offsets(2)], 1)
            fin = np.all(np.isfinite(win), 2)
            for ir, kcm in enumerate(RUNGS):
                act = P["rungs"][k] > ir
                if not act.any():
                    continue
                reck = orc.record(L[j + kcm][0])
                Pw = win[act].reshape(-1, 3)
                ok = np.all(np.isfinite(Pw), 1)
                v = np.zeros(len(Pw), bool)
                v[ok] = orc.visible(reck, np.asarray(L[j + kcm][1], float), np.asarray(L[j + kcm][2], float), Pw[ok],
                                    fan)
                v = v.reshape(-1, 25)
                frac = (v & fin[act]).sum(1) / np.maximum(fin[act].sum(1), 1)
                minvis[k[act]] = np.minimum(minvis[k[act]], frac)
    return minvis


def main():
    global ARRAYS, R1024
    ap = argparse.ArgumentParser()
    ap.add_argument("--arrays", default=ARRAYS)
    ap.add_argument("--turn1024", default=R1024["turn"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    ARRAYS, R1024 = a.arrays, dict(R1024, turn=a.turn1024)
    P = dict(np.load(ARRAYS, allow_pickle=True))
    assert "q" in P and "grad" in P, f"{ARRAYS}: no q or grad (a tracker before 82ef388)"
    n = len(P["rho"])
    with np.errstate(invalid="ignore"):
        need = np.sqrt(np.maximum(0.0, (np.abs(P["rho"] - P["rt"]) / 1.96) ** 2 - P["sigma_noise"] ** 2)) / P["rho"]
    miss = ~(need <= MISS_TERM)
    absd = np.abs(P["rho"] - P["rt"])
    halved_ok = absd <= 0.98 * np.sqrt(P["sigma_noise"] ** 2 + (MISS_TERM * P["rho"]) ** 2)

    def halved_at_95(kept):
        t95 = float(np.nanpercentile(need[kept], 95))
        return float((absd[kept] <= 0.98 * np.sqrt(P["sigma_noise"][kept] ** 2 + (t95 * P["rho"][kept]) ** 2)).mean())
    with np.errstate(invalid="ignore"):
        qmax = np.nanmax(np.where(np.isfinite(P["q"]), P["q"], -np.inf), 1)
    qmax[~np.isfinite(qmax)] = np.nan
    gmag = np.hypot(P["grad"][:, 0], P["grad"][:, 1])
    lines, rec = [], {"arrays": ARRAYS, "renders_1024": R1024, "features": int(n), "misses": int(miss.sum()),
                      "miss_term": MISS_TERM}
    say = lambda m: (print(m, flush=True), lines.append(m))
    say(f"== {n:,} tracked features, {int(miss.sum()):,} misses at 2 % ({miss.mean():.1%}); q_max finite for "
        f"{np.isfinite(qmax).mean():.4f}, |grad| finite for {np.isfinite(gmag).mean():.4f}")
    say(f"  q_max: median {np.nanmedian(qmax):.3f}, 90th {np.nanpercentile(qmax, 90):.3f}; |grad|: median "
        f"{np.nanmedian(gmag):.4f}, 90th {np.nanpercentile(gmag, 90):.4f} (per px, relative to rho)")

    # 1. binned
    def binned(x, bins, label, key):
        rec[key] = {}
        say(f"== 1. calibration at 2 % by {label}: features (share), calibrated, share of the misses; straight | turn")
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (x >= lo) & (x < hi)
            r = {"features": int(m.sum()), "share": float(m.mean()),
                 "calibrated_2%": float((~miss[m]).mean()) if m.any() else None,
                 "share_of_misses": float((m & miss).sum() / miss.sum())}
            for name in R1024:
                mp = m & (P["path"] == name)
                r[name] = float((~miss[mp]).mean()) if mp.sum() >= 100 else None
            rec[key][f"{lo:g}-{hi:g}"] = r
            if r["features"]:
                say(f"  {lo:g}-{hi:g}: {r['features']:,} ({r['share']:.1%}); {r['calibrated_2%']:.3f}; "
                    f"{r['share_of_misses']:.1%}; " + " | ".join(f"{r[k]:.3f}" if r[k] is not None else "-" for k in R1024))

    binned(qmax, Q_BINS, "q_max (the largest q over the accepted rungs)", "by_q_max")
    binned(gmag, G_BINS, "|grad| (the window's final gradient, per px, relative to rho)", "by_grad")

    # 2. thresholds
    def cut(removed):
        kept = ~removed
        return {"features_removed": float(removed.mean()), "misses_removed": float((removed & miss).sum() / miss.sum()),
                "calibrated_kept": float((~miss[kept]).mean()), "halved_kept": float(halved_ok[kept].mean()),
                "term_for_95%_kept": float(np.nanpercentile(need[kept], 95)), "halved_at_that_term": halved_at_95(kept),
                "lift": float(((removed & miss).sum() / miss.sum()) / max(removed.mean(), 1e-12))}

    def show(label, r):
        say(f"  {label}: removes {r['features_removed']:.1%} of the features and {r['misses_removed']:.1%} of the "
            f"misses (x{r['lift']:.2f}); the rest {r['calibrated_kept']:.3f} calibrated, sigma halved "
            f"{r['halved_kept']:.3f}, 95 % at {r['term_for_95%_kept']:.4f}, where sigma halved gives {r['halved_at_that_term']:.3f}")

    rec["thresholds"] = {"q_max": {}, "grad": {}, "random": {}}
    say(f"== 2. thresholds: the features removed, the misses removed (their ratio), the calibration of the rest "
        f"(all: {(~miss).mean():.3f}, sigma halved {halved_ok.mean():.3f}, 95 % at {np.nanpercentile(need, 95):.4f}, where "
        f"sigma halved gives {halved_at_95(np.ones(n, bool)):.3f})")
    for t in Q_THRESH:
        r = cut(qmax > t)
        rec["thresholds"]["q_max"][f"> {t:g}"] = r
        show(f"q_max > {t:g}", r)
    for t in G_THRESH:
        r = cut(gmag > t)
        rec["thresholds"]["grad"][f"> {t:g}"] = r
        show(f"|grad| > {t:g}", r)
    for t, u in ((1.2, 0.03), (1.1, 0.02), (1.0, 0.02)):
        r = cut((qmax > t) | (gmag > u))
        rec["thresholds"].setdefault("either", {})[f"q_max > {t:g} or |grad| > {u:g}"] = r
        show(f"q_max > {t:g} or |grad| > {u:g}", r)
    rnd = np.random.default_rng(41).random(n)
    for sh in SHARES:
        r = cut(rnd < sh)
        rec["thresholds"]["random"][f"{sh:g}"] = r
        show(f"random, {sh:.0%} (the reference)", r)

    # 3. the misses' classes
    minvis = visibility(P)
    classes = {"true depth edge within 2 px": P["edge2"].astype(bool),
               "window not fully visible at some accepted rung": minvis < 1,
               "the turn's floor": (P["path"] == "turn") & (P["iid"] == FLOOR),
               "none of these": ~(P["edge2"].astype(bool) | (minvis < 1) | ((P["path"] == "turn") & (P["iid"] == FLOOR)))}
    rec["classes"] = {}
    say("== 3. the misses' classes: features, misses (share of all), median q_max and |grad| of its misses (of its "
        "calibrated features); the share of its misses removed by each threshold")
    for k, m in classes.items():
        mm, mc = m & miss, m & ~miss
        r = {"features": int(m.sum()), "misses": int(mm.sum()), "share_of_misses": float(mm.sum() / miss.sum()),
             "median_q_max_misses": float(np.nanmedian(qmax[mm])), "median_q_max_calibrated": float(np.nanmedian(qmax[mc])),
             "median_grad_misses": float(np.nanmedian(gmag[mm])), "median_grad_calibrated": float(np.nanmedian(gmag[mc])),
             "removed": {}}
        for t in Q_THRESH:
            r["removed"][f"q_max > {t:g}"] = {"misses": float((qmax[mm] > t).mean()), "calibrated": float((qmax[mc] > t).mean())}
        for t in G_THRESH:
            r["removed"][f"|grad| > {t:g}"] = {"misses": float((gmag[mm] > t).mean()), "calibrated": float((gmag[mc] > t).mean())}
        rec["classes"][k] = r
        say(f"  {k}: {r['features']:,}, {r['misses']:,} misses ({r['share_of_misses']:.1%}); q_max {r['median_q_max_misses']:.3f} "
            f"({r['median_q_max_calibrated']:.3f}); |grad| {r['median_grad_misses']:.4f} ({r['median_grad_calibrated']:.4f})")
        say("    removed, misses / calibrated: " + "; ".join(
            f"{lab} {v['misses']:.0%} / {v['calibrated']:.0%}" for lab, v in r["removed"].items()))
    if a.out:
        Path(a.out).write_text("\n".join(lines) + "\n")
        Path(a.out).with_suffix(".json").write_text(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
