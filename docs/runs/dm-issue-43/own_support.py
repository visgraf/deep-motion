"""#43, P-D25 (Luiz, 2026-12-05, in Chat: "Yes, definitely!"): own support on R3. A diagnostic on R3 (development): it
reads MF3a's per-feature arrays (runs/mf3a/edge_zone_cost_{path}.npz) and the truth, changes no setting and tracks
nothing.

The sandbox (window_screen_walls.txt, Chat sandbox, post hoc on MF1): every edge error sits on the far side of an edge,
where a pixel's window holds a nearer surface's texture. Changing the window's weights did not recover those pixels; a
per-feature test did: a feature's own support, the share of the gradient energy around it (9 x 9, the reference
blurred at 0.7 px) that lies in its own 3 x 3. A window whose texture comes from beyond an edge has little of its own.

The test, declared before R3's data:
    support(x) = sum_{3x3} |grad B|^2 / sum_{9x9} |grad B|^2,  B the reference look (1024) blurred at 0.7 px
    the candidate, S:  keep a feature if support >= 0.04 (the sandbox's value), in place of MF1b's 12 px zone
Point sets (MF3a's tracks, T1 and track-confirmed), each fused and judged as T1b (S2's cells at 0.5 m, e2e.cells_right,
S2's gate in MF1b's sectors):
    zone 12 px (MF1b)      today's model
    zone 6 px              MF3a's
    no zone
    S                      no zone, support >= 0.04                                        (the candidate)
    zone 6 px + S          the 6 px zone and the support test
    support >= r           no zone, r = 0.02, 0.06, 0.08 (a sweep, reported, not candidates)
    oracle > 4 px          no zone, features more than 4 px from a sharp true edge (a bound: a perfect edge test)
Also per feature: T1 within 10 % by the distance to the sharp true edge (adjacent-pixel range jump > 1.10) and side
("far": a surface 5 % nearer within 6 px), with the share S keeps, as in the sandbox.

Controls (must fail):
    random      for S and for zone 6 px + S (T1 and track-confirmed): as many of the set's features removed at random as
                the support test removes from it, 20 draws; every draw's share right must stay below the test's
    moved 20 %  S's points 20 % farther along their rays: the gate must not pass
Checks:
    OS1  synthetic: a textured half-plane beside a flat one; a pixel 1 px into the flat half has support < 0.04, and
         one 1 px into the textured half >= 0.04. Control: with both halves textured, the first pixel's support is
         >= 0.04 (the claim fails there).
    join MF3a's arrays against the recomputed features (reference and true inverse range, feature by feature); control:
         shifted by one, they must not agree.
    fuse the vectorised fusion used here equals e2e.fuse (points, reference counts, dominant reference) on each path's
         no-zone T1 set; control: one point moved by a cell must change the result.

What decides (Luiz, after the run): S is MF3b's candidate if, on both paths, S or zone 6 px + S passes S2's gate where
no zone and zone 6 px fail, with more cells than the 12 px zone, and beats every random draw.

    .venv/bin/python docs/runs/dm-issue-43/own_support.py --r3 --workers 12 --out docs/runs/dm-issue-43/own_support_r3.txt
    .venv/bin/python docs/runs/dm-issue-43/own_support.py --dry --workers 2 --chat --out docs/runs/dm-issue-43/own_support_dry.txt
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
from deep import assess as asx, confirm as cf, e2e, match as mt, medges as me, mflow as mf, mtrack as mk  # noqa: E402
from deep import standard as sd  # noqa: E402

R3 = {"straight": ("runs/r3-straight", "runs/r3-straight-1024"), "turn": ("runs/r3-turn", "runs/r3-turn-1024")}
SHARP_PX, OWN_HALF, AROUND_HALF = 0.7, 1, 4
R_DECLARED = 0.04
R_SWEEP = (0.02, 0.06, 0.08)
SIDE_HALF, SIDE_RATIO = 6, 1.05
SPAN = 0.5
DRAWS = 20
CLASSES = (("0-1 px", 0, 1), ("2 px", 2, 2), ("3-4 px", 3, 4), ("5-12 px", 5, 12), ("> 12 px", 13, 99))
CTX = {}
lines = []


def say(m=""):
    print(m, flush=True)
    lines.append(m)


# ================================================================================================= own support
def support_map(I):
    """Own support at every pixel of image I (H, W): the 3 x 3's share of the 9 x 9's gradient energy, at 0.7 px."""
    B = mt._gauss(np.asarray(I, np.float64), SHARP_PX)
    gr, gc = mf._grad5(B)
    E = gr * gr + gc * gc
    with np.errstate(invalid="ignore", divide="ignore"):
        return mf._box(E, OWN_HALF) / mf._box(E, AROUND_HALF)


def os1():
    g = np.random.default_rng(5)
    H, W = 64, 128
    tex = 0.5 + 0.18 * mt._gauss(g.standard_normal((H, W)), 1.0) / 0.25
    flat = np.full((H, W), 0.4) + 0.002 * g.standard_normal((H, W))
    col = np.arange(W)[None, :].repeat(H, 0)
    img = np.where(col < 64, tex, flat)
    s = support_map(img)
    a, b = float(np.median(s[16:48, 65])), float(np.median(s[16:48, 62]))
    s2 = support_map(np.where(col < 64, tex, 0.5 + 0.18 * mt._gauss(g.standard_normal((H, W)), 1.0) / 0.25))
    c = float(np.median(s2[16:48, 65]))
    return {"check": f"OS1: 1 px into a flat half beside a textured one, support < {R_DECLARED}; 1 px into the textured "
                     f"half, >= {R_DECLARED}", "ok": bool(a < R_DECLARED <= b),
            "value": {"flat side": a, "textured side": b},
            "control": "both halves textured: the first pixel's support is >= the threshold (the claim fails there)",
            "control_fails": bool(c >= R_DECLARED), "control_value": {"flat side, now textured": c}}


# ================================================================================================= fusion
def fast_fuse(X, ref):
    """e2e.fuse, vectorised: the same cells (2 cm, keyed by e2e._encode), per-axis medians, distinct references and the
    dominant reference (the most points; the smallest id on a tie, as np.unique + argmax gives)."""
    code = e2e._encode(e2e._keys(X))
    u, cell_of, cnt = np.unique(code, return_inverse=True, return_counts=True)
    n = len(u)
    starts = np.r_[0, np.cumsum(cnt)[:-1]]
    lo_i, hi_i = starts + (cnt - 1) // 2, starts + cnt // 2
    Xf = np.zeros((n, 3))
    for k in range(3):
        o = np.lexsort((X[:, k], cell_of))
        v = X[o, k]
        Xf[:, k] = 0.5 * (v[lo_i] + v[hi_i])
    pair = cell_of.astype(np.int64) * (int(ref.max()) + 1) + ref
    pu, pc = np.unique(pair, return_counts=True)
    pcell, pref = pu // (int(ref.max()) + 1), pu % (int(ref.max()) + 1)
    nref = np.bincount(pcell, minlength=n)
    o = np.lexsort((pref, -pc, pcell))
    first = np.r_[True, pcell[o][1:] != pcell[o][:-1]]
    dom = np.zeros(n, int)
    dom[pcell[o][first]] = pref[o][first]
    return Xf, nref, dom, cell_of


def fuse_check(name, X, ref):
    t0 = time.perf_counter()
    Xa, na, da = e2e.fuse(X, ref)
    t_slow = time.perf_counter() - t0
    # e2e.fuse orders cells by code too (a stable argsort), so the two agree cell by cell
    Xb, nb, db, _ = fast_fuse(X, ref)
    ok = Xa.shape == Xb.shape and np.allclose(Xa, Xb, rtol=0, atol=1e-12) and np.array_equal(na, nb) and \
        np.array_equal(da, db)
    Xm = X.copy()
    Xm[0] += e2e.CELL
    Xc, nc, dc, _ = fast_fuse(Xm, ref)
    same = Xc.shape == Xa.shape and np.allclose(Xc, Xa, rtol=0, atol=1e-12) and np.array_equal(nc, na)
    return {"check": f"fuse: the vectorised fusion equals e2e.fuse ({name}, no zone, T1)", "ok": bool(ok),
            "value": {"cells": int(len(Xa)), "points": int(len(X)), "e2e_fuse_s": round(t_slow, 1)},
            "control": "one point moved by a cell must change the result", "control_fails": not same}


# ================================================================================================= the data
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
    ed = me.edge_distance(rng, rmax=12)
    localmin = -mf._maxf(np.where(np.isfinite(rng), -rng, -np.inf), SIDE_HALF)
    far = rng > SIDE_RATIO * localmin
    sup = support_map(I)
    return {"j": np.full(len(r_), j), "rt": 1.0 / rng[r_, c_], "edge": np.minimum(ed[r_, c_], 13),
            "far": far[r_, c_], "support": sup[r_, c_], "O": np.broadcast_to(c, d.shape).copy(), "D": d}


def features(looks, lo, truth, refs, workers, max_seeds):
    CTX.update(hi=looks, lo=lo, truth=truth, max_seeds=max_seeds)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as ex:
            parts = list(ex.map(one_reference, refs))
    else:
        parts = [one_reference(j) for j in refs]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def model(X, ref, pos, per_ref, truth, fan, looks):
    """S2's model of the points X (stamped ref): its confirmed cells judged; (right, psi) of those cells."""
    Xf, nref, dom, cell_of = fast_fuse(X, ref)
    span = cf.spans(ref, cell_of, len(Xf), pos)
    conf = cf.confirmed(nref, span, SPAN)
    sel = np.flatnonzero(conf)
    if not len(sel):
        return np.zeros(0, bool), np.zeros(0)
    right = e2e.cells_right(Xf[sel], dom[sel], per_ref, truth, fan)
    psi = cf.cell_psi(Xf[sel], dom[sel], looks)
    return right, psi


def summary(right, psi):
    if not len(right):
        return {"cells": 0, "right": None, "gate": "not evaluated"}
    g = sd.gate(right, psi, mk.SECTORS_B)
    return {"cells": int(len(right)), "right": float(right.mean()), "gate": g["result"],
            "sectors": {k: (v.get("right"), v.get("cells"), v["result"]) if isinstance(v, dict) else v
                        for k, v in g["parts"].items()}}


def evaluate(name, A, F, per_ref, truth, fan, looks, refs, rec):
    out = {"sets": {}, "features": {}}
    same_j = np.array_equal(A["j"], F["j"])
    same = same_j and np.array_equal(A["rt"], F["rt"], equal_nan=True)
    shifted = len(F["rt"]) > 1 and np.array_equal(A["rt"][1:], F["rt"][:-1], equal_nan=True)
    join = {"check": f"join: MF3a's arrays and the recomputed features agree ({name}: reference and true inverse range, "
                     "feature by feature)", "ok": bool(same), "features": int(len(F["j"])),
            "control": "the arrays shifted by one feature must not agree", "control_fails": not shifted}
    rec["checks"].append(join)
    say(f"   {'PASS' if same else 'FAIL'} {join['check']}: {len(F['j']):,} features; control (shifted by one): "
        f"{'disagrees, as it must' if not shifted else 'AGREES'}")
    if not same:
        return out
    pos = cf.positions(looks, refs)
    tracked = (A["rungs"] >= 1) & np.isfinite(A["rho"]) & (A["rho"] > 0)
    rng_hat = 1.0 / np.where(tracked, A["rho"], 1.0)
    X = F["O"] + F["D"] * rng_hat[:, None]
    tracked &= np.all(np.isfinite(X), 1)
    sup = F["support"]
    S = sup >= R_DECLARED
    z12, z6 = A["ring"] == 3, A["ring"] >= 2
    conf_m = A["last_m"] >= mk.TRACK["track_confirm_m"] - 1e-9
    fc = fuse_check(name, X[tracked], A["j"][tracked])
    rec["checks"].append(fc)
    say(f"   {'PASS' if fc['ok'] else 'FAIL'} {fc['check']}: {fc['value']}; control ({fc['control']}): "
        f"{'fails, as it must' if fc['control_fails'] else 'DOES NOT FAIL'}")
    if not fc["ok"]:
        return out
    # per feature, as in the sandbox: T1 within 10 % by the sharp edge and side, and the share S keeps
    rel = A["rho"] / A["rt"] - 1.0
    ok10 = np.abs(rel) <= 0.10
    for nm, a, b in CLASSES:
        for sn, sv in (("near side", False), ("far side", True)):
            m = tracked & (F["edge"] >= a) & (F["edge"] <= b) & (F["far"] == sv)
            if m.sum() >= 20:
                out["features"][f"{nm}, {sn}"] = {
                    "tracked": int(m.sum()), "within_10pc": float(ok10[m].mean()),
                    "S_keeps": float(S[m].mean()),
                    "within_10pc_kept": float(ok10[m & S].mean()) if (m & S).sum() >= 20 else None,
                    "within_10pc_refused": float(ok10[m & ~S].mean()) if (m & ~S).sum() >= 20 else None,
                    "support_median": float(np.median(sup[m]))}
    say("   T1 by the sharp edge and side: tracked; within 10 %; S keeps; within 10 % among kept / refused; median "
        "support")
    for k, v in out["features"].items():
        f_ = lambda x: "-" if x is None else f"{x:.2f}"
        say(f"      {k:>20}: {v['tracked']:,}; {v['within_10pc']:.2f}; {v['S_keeps']:.2f}; "
            f"{f_(v['within_10pc_kept'])} / {f_(v['within_10pc_refused'])}; {v['support_median']:.3f}")
    # the models
    variants = {"zone 12 px (MF1b)": z12, "zone 6 px": z6, "no zone": np.ones(len(z12), bool),
                "S (no zone, support >= 0.04)": S, "zone 6 px + S": z6 & S}
    for r in R_SWEEP:
        variants[f"support >= {r:g}"] = sup >= r
    variants["oracle > 4 px"] = F["edge"] > 4
    say("   models: cells / share right / gate (sectors 15-60, 60-120, 120-165: right, cells)")
    for kind, km in (("T1", tracked), ("track-confirmed", tracked & conf_m)):
        for vname, vm in variants.items():
            t0 = time.perf_counter()
            f = km & vm
            right, psi = model(X[f], A["j"][f], pos, per_ref, truth, fan, looks)
            res = summary(right, psi)
            res["features"] = int(f.sum())
            if vname in ("S (no zone, support >= 0.04)", "zone 6 px + S") and res["right"] is not None:
                base = km & (np.ones(len(z12), bool) if vname.startswith("S ") else z6)
                removed = int(base.sum() - f.sum())
                g = np.random.default_rng(43)
                bi = np.flatnonzero(base)
                draws = []
                for _ in range(DRAWS):
                    keep = np.ones(len(bi), bool)
                    keep[g.choice(len(bi), removed, replace=False)] = False
                    fr = np.zeros(len(z12), bool)
                    fr[bi[keep]] = True
                    rr, _ = model(X[fr], A["j"][fr], pos, per_ref, truth, fan, looks)
                    draws.append(float(rr.mean()) if len(rr) else np.nan)
                res["control: random"] = {"removed": removed, "draws": DRAWS, "mean": float(np.nanmean(draws)),
                                          "max": float(np.nanmax(draws)),
                                          "fails": bool(np.nanmax(draws) < res["right"])}
                if vname.startswith("S "):
                    Xm = F["O"][f] + mk.MOVED * (X[f] - F["O"][f])
                    rm, pm = model(Xm, A["j"][f], pos, per_ref, truth, fan, looks)
                    mv = summary(rm, pm)
                    mv["fails"] = None if mv["gate"] == "not evaluated" else mv["gate"] != "pass"
                    res["control: moved 20 %"] = mv
            res["seconds"] = round(time.perf_counter() - t0, 1)
            out["sets"][f"{kind}, {vname}"] = res
            sec = res.get("sectors", {})
            say(f"      {kind + ', ' + vname:>45} ({res['features']:,} features): {res['cells']:,} / "
                f"{'-' if res['right'] is None else format(res['right'], '.4f')} / {res['gate']}"
                + ("" if not sec else " (" + "; ".join(
                    f"{s_}: {'-' if sec[s_][0] is None else format(sec[s_][0], '.4f')}, {sec[s_][1]}"
                    for s_ in mk.SECTORS_B if s_ in sec) + ")"))
            if "control: random" in res:
                cr = res["control: random"]
                say(f"         control, random ({cr['removed']:,} removed, {DRAWS} draws): mean {cr['mean']:.4f}, max "
                    f"{cr['max']:.4f}: {'below the test, as it must' if cr['fails'] else 'REACHES THE TEST'}")
            if "control: moved 20 %" in res:
                mv = res["control: moved 20 %"]
                say(f"         control, moved 20 %: {mv['cells']:,} / "
                    f"{'-' if mv['right'] is None else format(mv['right'], '.4f')} / {mv['gate']}: "
                    + ("not evaluated" if mv["fails"] is None else
                       ("fails, as it must" if mv["fails"] else "PASSES")))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r3", action="store_true")
    ap.add_argument("--dry", action="store_true", help="the fixture room's line, references 50 and 100 (plumbing)")
    ap.add_argument("--arrays", default="runs/mf3a")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--chat", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t0 = time.perf_counter()
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "deep", "motion"], capture_output=True, text=True,
                                cwd=ROOT).stdout.strip())
    rec = {"script": "docs/runs/dm-issue-43/own_support.py", "mode": "r3" if a.r3 else "dry",
           "constants": {"sharp_px": SHARP_PX, "own_half": OWN_HALF, "around_half": AROUND_HALF,
                         "r_declared": R_DECLARED, "r_sweep": R_SWEEP, "side_half": SIDE_HALF,
                         "side_ratio": SIDE_RATIO, "span": SPAN, "draws": DRAWS, "cell": e2e.CELL},
           "paths": {}, "checks": []}
    c1 = os1()
    rec["checks"].append(c1)
    say(f"   {'PASS' if c1['ok'] else 'FAIL'} {c1['check']}: {c1['value']}; control ({c1['control']}): "
        f"{'fails, as it must' if c1['control_fails'] else 'DOES NOT FAIL'} {c1['control_value']}")
    if a.r3:
        from deep import oracle as orc
        todo = []
        for name, (r128, r1024) in R3.items():
            _, L = orc.load(r128)
            refs = asx.references(len(L))
            l128, truth, fan, _ = e2e.render_path(r128, refs=refs)
            l1024, _, _, _ = e2e.render_path(r1024, refs=refs)
            todo.append((name, l1024, l128, truth, fan, refs, None))
    else:
        from deep import sensor as sn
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
        rec["paths"][name] = evaluate(name, A, F, per_ref, truth, fan, looks, refs, rec)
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
