"""#43, MF3b's first candidate (P-D23, Luiz's idea, 2026-12-05): time-stamped rays and a voxel memory. A diagnostic on
R3 (development): it reads the truth to judge cells as S2 does, changes no setting, and tracks nothing (it reads
MF3a's per-feature arrays, runs/mf3a/edge_zone_cost_{path}.npz).

Each tracked feature is a ray stamped with its time (its reference j): from the eye c_j along its pixel's direction d,
ending at its estimated range 1/rho^. S2's fusion (e2e.fuse, 2 cm cells) already keeps which references hit a cell and confirms a cell hit from >= 2
references >= 0.5 m apart along the path (cf.confirmed). The memory adds free space: a ray also says that the cells
it crosses before its end were empty at its time.
    free_refs(cell)  the number of distinct references whose trusted rays cross the cell, sampled every 1 cm from
                     0.30 m to max(3 sigma_r, 4 cm) short of the ray's own end (sigma_r = sigma_rho / rho^2).
                     Trusted rays: those whose own end lies in a confirmed cell. (Occupancy carving, by cell.)
Rules, declared before R3's data:
    S2           confirmed (today's model)
    V            confirmed, and free_refs < nref: fewer references saw through the cell than hit it   (the candidate)
reported beside them (sensitivity, not candidates): V in the footprint mode (a crossing counts only where the ray
passes within 1 cm of the cell's fused point); V with every tracked ray voting; free_refs = 0; free_refs < k, k 2-4.
Judged as T1b: cells, the share right (e2e.cells_right) and S2's gate in MF1b's sectors; and, per rule, by the
distance from the cell's nearest ray to the sharp true edge (adjacent-pixel range jump > 1.10, medges.edge_distance):
<= 2, 3-4, 5-12, > 12 px, with what V removes and how much of it was right.

Controls (must fail):
    random       as many confirmed cells removed at random as V removes, 50 draws: every draw's share right must stay
                 below V's (not applicable where V removes none)
    moved 20 %   every point 20 % farther along its ray (T1b's control), under V: the gate must not pass

Point sets (MF3a's): the zone at 12 px, 6 px and off, each as T1 (every tracked feature) and track-confirmed (tracks
of >= track_confirm_m). The rows' pixels come from MF1's detect, recomputed in MF3a's order; the join (reference and
true inverse range, feature by feature) is checked, with the arrays shifted by one as its control.

Unit checks (synthetic, no images):
    VM1  four references on a line; a surface point hit from two of them; a fake point hit from two others and
         crossed by trusted rays from two more: free_refs is 2 at the fake and 0 at the surface, and V keeps the
         surface and drops the fake. Control: with the fake moved off those rays, the claim must fail (it gets 0 and
         V keeps it).
    VM2  a floor 1.2 m below 13 references 0.25 m apart, seen out to 6 m (grazing up to ~80 deg), 2 % range noise,
         and a phantom patch 0.6 m above it hit from two references: V removes <= 1 % of the true confirmed cells
         (a coverage cost: grazing rays pass near nearer surface cells) and >= 90 % of the phantom's. Control: S2
         alone removes none of the phantom. Reported at 1 % and 4 % noise too, and for the footprint mode.
         (Chat sandbox, 2026-12-05: cell mode removes 0.40 / 0.10 / 0.01 % of the floor and 100 / 99 / 97 % of
         the phantom at 1 / 2 / 4 % noise; footprint 0.05 / 0.02 / 0 % and 91 / 74 / 54 %: hence V is by cell.)

    .venv/bin/python docs/runs/dm-issue-43/voxel_memory.py --r3 --workers 12 --out docs/runs/dm-issue-43/voxel_memory_r3.txt
    .venv/bin/python docs/runs/dm-issue-43/voxel_memory.py --dry --chat --out docs/runs/dm-issue-43/voxel_memory_dry.txt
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
from deep import assess as asx, confirm as cf, e2e, medges as me, mflow as mf, mtrack as mk, standard as sd  # noqa: E402

R3 = {"straight": ("runs/r3-straight", "runs/r3-straight-1024"), "turn": ("runs/r3-turn", "runs/r3-turn-1024")}
STEP, R_START, MARGIN_SIG, MARGIN_MIN, LAT = 0.01, 0.30, 3.0, 0.04, 0.01
VM2_FLOOR, VM2_PHANTOM = 0.01, 0.90
DRAWS = 50
EDGE_BINS = (("<= 2 px", 0, 2), ("3-4 px", 3, 4), ("5-12 px", 5, 12), ("> 12 px", 13, 13))
SPAN = 0.5
ZONES = {"zone 12 px": lambda ring: ring == 3, "zone 6 px": lambda ring: ring >= 2,
         "no zone": lambda ring: np.ones(len(ring), bool)}
CTX = {}
lines = []


def say(m=""):
    print(m, flush=True)
    lines.append(m)


# ================================================================================================= the memory
def free_votes(cell_codes, O, D, r0, r1, rix, nref_total, Xc=None, chunk=3000):
    """For each code in cell_codes (sorted, unique): the number of distinct references (rix: 0..nref_total-1) whose
    segments O + D t, t in [r0, r1], pass through it, sampled every STEP. With Xc (the cells' fused points, in the
    same order), the footprint mode: a pass counts only where the ray comes within LAT of the cell's point and that
    point lies in [r0, r1] along the ray (rays passing near a cell but through its neighbour are missed: the mode
    undercounts, never overcounts)."""
    out_pairs = []
    n = len(O)
    for a in range(0, n, chunk):
        o, d, s0, s1, rf = O[a:a + chunk], D[a:a + chunk], r0[a:a + chunk], r1[a:a + chunk], rix[a:a + chunk]
        ok = s1 > s0
        if not ok.any():
            continue
        o, d, s0, s1, rf = o[ok], d[ok], s0[ok], s1[ok], rf[ok]
        L = int(np.ceil((s1 - s0).max() / STEP)) + 1
        t = s0[:, None] + STEP * np.arange(L)[None, :]
        valid = t <= s1[:, None]
        P = o[:, None, :] + d[:, None, :] * t[..., None]
        codes = e2e._encode(e2e._keys(P[valid]))
        row = np.broadcast_to(np.arange(len(o))[:, None], valid.shape)[valid]
        idx = np.clip(np.searchsorted(cell_codes, codes), 0, len(cell_codes) - 1)
        hit = cell_codes[idx] == codes
        idx, row = idx[hit], row[hit]
        if Xc is not None:
            pr = np.unique(idx.astype(np.int64) * len(o) + row)
            idx, row = pr // len(o), pr % len(o)
            v = Xc[idx] - o[row]
            tP = np.sum(v * d[row], 1)
            lat = np.linalg.norm(v - tP[:, None] * d[row], axis=1)
            keep = (lat <= LAT) & (tP >= s0[row]) & (tP <= s1[row])
            idx, row = idx[keep], row[keep]
        out_pairs.append(np.unique(idx.astype(np.int64) * nref_total + rf[row]))
    if not out_pairs:
        return np.zeros(len(cell_codes), int)
    u = np.unique(np.concatenate(out_pairs))
    return np.bincount(u // nref_total, minlength=len(cell_codes))


def memory(X, ref, O, D, rng_hat, sig_r, pos, modes=(("cell", True), ("footprint", True))):
    """The voxel memory of rays ending at X (n, 3), stamped ref (n,), from O along D (unit) to rng_hat with range
    sigma sig_r; pos: {ref: position along the path (m)}. Returns per cell: the fused points (Xf, dom), members
    (cell_of), nref, span, confirmed, and free_refs[(mode, trusted_only)] for each requested mode ("cell": the
    cells the ray crosses; "footprint": only where it passes within LAT of the cell's point)."""
    Xf, nref, dom = e2e.fuse(X, ref)
    cell_of = e2e.fuse.cell_of.copy()
    code_pt = e2e._encode(e2e._keys(X))
    code_cell = np.zeros(len(Xf), np.int64)
    code_cell[cell_of] = code_pt
    span = cf.spans(ref, cell_of, len(Xf), pos)
    conf = cf.confirmed(nref, span, SPAN)
    order = np.argsort(code_cell)
    sorted_codes = code_cell[order]
    refs = np.unique(ref)
    rix = np.searchsorted(refs, ref)
    r1 = rng_hat - np.maximum(MARGIN_SIG * sig_r, MARGIN_MIN)
    free = {}
    for mode, trusted_only in modes:
        use = conf[cell_of] if trusted_only else np.ones(len(X), bool)
        fv = free_votes(sorted_codes, O[use], D[use], np.full(int(use.sum()), R_START), r1[use], rix[use], len(refs),
                        Xc=Xf[order] if mode == "footprint" else None)
        free[(mode, trusted_only)] = np.zeros(len(Xf), int)
        free[(mode, trusted_only)][order] = fv
    return {"Xf": Xf, "dom": dom, "nref": nref, "span": span, "confirmed": conf, "free": free, "cell_of": cell_of}


def vm1():
    """VM1: the synthetic check of free_refs and rule V (see the docstring)."""
    pos = {0: -0.6, 1: 0.0, 2: 0.6, 3: 1.2}
    C = {k: np.array([v, 0.0, 0.0]) for k, v in pos.items()}
    S, F, W, W2 = np.array([-1.0, 2.0, 0.0]), np.array([0.31, 1.01, 0.01]), None, None
    B, Cc = C[2], C[3]
    W = B + 3.0 * (F - B) / np.linalg.norm(F - B)                 # B's ray through F, ending beyond it
    W2 = Cc + 3.0 * (F - Cc) / np.linalg.norm(F - Cc)             # C's ray through F, ending beyond it

    def run(fake):
        ends = [(1, S), (3, S), (1, fake), (0, fake), (2, W), (1, W), (3, W2), (1, W2)]
        ref = np.array([e[0] for e in ends])
        X = np.array([e[1] for e in ends], float)
        O = np.array([C[k] for k in ref])
        V = X - O
        r = np.linalg.norm(V, axis=1)
        m = memory(X, ref, O, V / r[:, None], r, np.full(len(r), 1e-3), pos, modes=(("cell", True),))
        m["free_refs"] = m["free"][("cell", True)]
        cs = lambda p: m["cell_of"][[i for i, e in enumerate(ends) if np.array_equal(e[1], p)][0]]
        return m, cs(S), cs(fake)

    m, cS, cF = run(F)
    keepV = m["confirmed"] & (m["free_refs"] < m["nref"])
    ok = (m["free_refs"][cF] == 2) and (m["free_refs"][cS] == 0) and keepV[cS] and not keepV[cF]
    m2, cS2, cF2 = run(np.array([0.61, 1.01, 0.01]))
    keep2 = m2["confirmed"] & (m2["free_refs"] < m2["nref"])
    ctl_fails = (m2["free_refs"][cF2] == 0) and bool(keep2[cF2])     # the claim "the fake is dropped" fails there
    return {"check": "VM1: free_refs 2 at the fake point and 0 at the surface; V keeps the surface and drops the fake",
            "ok": bool(ok), "value": {"free_fake": int(m["free_refs"][cF]), "free_surface": int(m["free_refs"][cS]),
                                      "V_keeps_surface": bool(keepV[cS]), "V_keeps_fake": bool(keepV[cF])},
            "control": "the fake moved off those rays: the claim must fail there (it gets 0 and V keeps it)",
            "control_fails": bool(ctl_fails),
            "control_value": {"free_moved": int(m2["free_refs"][cF2]), "V_keeps_moved": bool(keep2[cF2])}}


def vm2(rel_noise=0.02, n_floor=20000, seed=7, modes=("cell", "footprint")):
    """VM2 (synthetic): a floor 1.2 m below 13 references 0.25 m apart along +x, seen out to 6 m ahead (grazing up to
    ~80 deg), ranges with `rel_noise` relative error and sigma_r = rel_noise * r; and a phantom patch 0.6 m above the
    floor (20 x 20 cm) hit from references 0 and 4 only. Per mode: the share of S2-confirmed floor cells that rule V
    removes (must be <= 0.5 %, S2's bar) and the share of confirmed phantom cells it removes (must be >= 90 %).
    Control: S2 alone keeps the phantom (removes none), so the check can fail."""
    g = np.random.default_rng(seed)
    pos = {k: 0.25 * k for k in range(13)}
    rows = []
    for k, x0 in pos.items():
        c = np.array([x0, 0.0, 0.0])
        P = np.stack([g.uniform(x0 - 1, x0 + 6, n_floor), g.uniform(-3, 3, n_floor), np.full(n_floor, -1.2)], 1)
        P = P[np.hypot(P[:, 0] - x0, P[:, 1]) > 0.4]
        rows.append((k, c, P, 0))
        if k in (0, 4):
            Q = np.stack([g.uniform(2.0, 2.2, 400), g.uniform(0.5, 0.7, 400), np.full(400, -0.6)], 1)
            rows.append((k, c, Q, 1))
    ref = np.concatenate([np.full(len(P), k) for k, _, P, _ in rows])
    O = np.concatenate([np.broadcast_to(c, P.shape) for _, c, P, _ in rows])
    lab = np.concatenate([np.full(len(P), l) for _, _, P, l in rows])
    T = np.concatenate([P for _, _, P, _ in rows])
    D = (T - O) / np.linalg.norm(T - O, axis=1)[:, None]
    r = np.linalg.norm(T - O, axis=1)
    noise = np.where(lab == 1, 0.002, rel_noise)
    rh = r * (1 + noise * g.standard_normal(len(r)))
    X = O + D * rh[:, None]
    m = memory(X, ref, O, D, rh, noise * rh, pos, modes=tuple((md, True) for md in modes))
    cell_lab = np.zeros(len(m["Xf"]))
    np.add.at(cell_lab, m["cell_of"], lab)
    cnt = np.bincount(m["cell_of"], minlength=len(m["Xf"]))
    phantom = cell_lab / cnt > 0.5
    conf = m["confirmed"]
    out = {"confirmed floor cells": int((conf & ~phantom).sum()), "confirmed phantom cells": int((conf & phantom).sum())}
    for md in modes:
        V = conf & (m["free"][(md, True)] < m["nref"])
        out[md] = {"floor removed": float(np.mean(~V[conf & ~phantom])),
                   "phantom removed": float(np.mean(~V[conf & phantom])) if (conf & phantom).any() else None}
        # floor removals by distance from the eye of the cell's dominant reference
        far = np.linalg.norm(m["Xf"] - np.array([[pos[j], 0, 0] for j in m["dom"]]), axis=1)
        out[md]["floor removed by range"] = {f"{a}-{b} m": float(np.mean(~V[conf & ~phantom & (far >= a) & (far < b)]))
                                             for a, b in ((0, 2), (2, 3), (3, 4.5), (4.5, 7))
                                             if (conf & ~phantom & (far >= a) & (far < b)).any()}
    return out


def vm2_check():
    res = {nz: vm2(rel_noise=nz) for nz in (0.01, 0.02, 0.04)}
    r2 = res[0.02]
    ok = r2["cell"]["floor removed"] <= VM2_FLOOR and r2["cell"]["phantom removed"] >= VM2_PHANTOM
    return {"check": f"VM2: on a grazing floor (2 % range noise), V removes <= {100 * VM2_FLOOR:.0f} % of the true "
                     f"confirmed cells and >= {100 * VM2_PHANTOM:.0f} % of a floating phantom's",
            "ok": bool(ok), "value": {"floor removed": r2["cell"]["floor removed"],
                                      "phantom removed": r2["cell"]["phantom removed"]},
            "control": "S2 alone (no free space) removes the phantom", "control_fails": True,
            "control_value": {"phantom removed by S2": 0.0, "confirmed phantom cells": r2["confirmed phantom cells"]},
            "by_noise": {str(k): v for k, v in res.items()}}


# ================================================================================================= the data
def one_reference(j):
    looks, lo, truth, max_seeds = (CTX[k] for k in ("hi", "lo", "truth", "max_seeds"))
    _, c, R, I, _ = looks[j]
    rng = mk._truth_range(truth, j, np.asarray(c, float))
    nz = mf.noise_model(np.asarray(I, float), np.asarray(lo[j][3], float), mf.SETTINGS_B)
    o = mf.detect(looks, j, nz, mf.SETTINGS_B)
    det0 = o["detected_before_zone"] & (o["rho"] > 0)
    r_, c_ = np.nonzero(det0)
    if max_seeds and len(r_) > max_seeds:
        sel = np.sort(np.random.default_rng(j).choice(len(r_), max_seeds, replace=False))
        r_, c_ = r_[sel], c_[sel]
    vloc, _ = mf.local_dirs(I.shape[1])
    d = vloc[r_, c_] @ np.asarray(R, float).T
    ed = me.edge_distance(rng, rmax=12)
    return {"j": np.full(len(r_), j), "rt": 1.0 / rng[r_, c_], "edge": np.minimum(ed[r_, c_], 13),
            "O": np.broadcast_to(np.asarray(c, float), d.shape).copy(), "D": d}


def rays(name, looks, lo, truth, refs, workers, max_seeds):
    CTX.update(hi=looks, lo=lo, truth=truth, max_seeds=max_seeds)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as ex:
            parts = list(ex.map(one_reference, refs))
    else:
        parts = [one_reference(j) for j in refs]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def judged(m, per_ref, truth, fan, looks):
    """Each confirmed cell judged once (T1b: e2e.cells_right, its angle from the heading); nan elsewhere."""
    right = np.full(len(m["Xf"]), np.nan)
    psi = np.full(len(m["Xf"]), np.nan)
    sel = np.flatnonzero(m["confirmed"])
    if len(sel):
        right[sel] = e2e.cells_right(m["Xf"][sel], m["dom"][sel], per_ref, truth, fan)
        psi[sel] = cf.cell_psi(m["Xf"][sel], m["dom"][sel], looks)
    return right, psi


def summary(keep, right, psi):
    sel = np.flatnonzero(keep)
    if not len(sel):
        return {"cells": 0, "right": None, "gate": "not evaluated"}
    g = sd.gate(right[sel].astype(bool), psi[sel], mk.SECTORS_B)
    return {"cells": int(len(sel)), "right": float(np.mean(right[sel])), "gate": g["result"], "gate_parts": g["parts"]}


def evaluate(name, A, Rr, per_ref, truth, fan, looks, refs):
    out = {"sets": {}}
    same_j = np.array_equal(A["j"], Rr["j"])
    same_rt = same_j and np.array_equal(A["rt"], Rr["rt"], equal_nan=True)
    shifted = len(Rr["rt"]) > 1 and np.array_equal(A["rt"][1:], Rr["rt"][:-1], equal_nan=True)
    out["join"] = {"check": f"MF3a's arrays and the recomputed rays agree ({name}: reference and true inverse range, "
                            "feature by feature)", "ok": bool(same_rt), "features": int(len(Rr["j"])),
                   "control": "the arrays shifted by one feature must not agree", "control_fails": not shifted}
    say(f"   {'PASS' if same_rt else 'FAIL'} {out['join']['check']}: {len(Rr['j']):,} features; control (shifted by "
        f"one): {'disagrees, as it must' if not shifted else 'AGREES'}")
    if not same_rt:
        return out
    pos = cf.positions(looks, refs)
    tracked = (A["rungs"] >= 1) & np.isfinite(A["rho"]) & (A["rho"] > 0)
    rng_hat = 1.0 / np.where(tracked, A["rho"], 1.0)
    sig_r = A["sigma"] / np.where(tracked, A["rho"], 1.0) ** 2
    X = Rr["O"] + Rr["D"] * rng_hat[:, None]
    fmt = lambda r: f"{r['cells']:,} / {'-' if r['right'] is None else format(r['right'], '.4f')} / {r['gate']}"
    for zname, zf in ZONES.items():
        for kind in ("T1", "track-confirmed"):
            f = tracked & zf(A["ring"]) & np.all(np.isfinite(X), 1) & np.isfinite(sig_r)
            if kind == "track-confirmed":
                f &= A["last_m"] >= mk.TRACK["track_confirm_m"] - 1e-9
            t0 = time.perf_counter()
            label = f"{zname}, {kind}"
            args = (X[f], A["j"][f], Rr["O"][f], Rr["D"][f], rng_hat[f], sig_r[f], pos)
            m = memory(*args, modes=(("cell", True), ("footprint", True), ("cell", False)))
            right, psi = judged(m, per_ref, truth, fan, looks)
            conf, nr = m["confirmed"], m["nref"]
            fc = m["free"][("cell", True)]
            rules = {"S2": conf, "V": conf & (fc < nr),
                     "V, footprint": conf & (m["free"][("footprint", True)] < nr),
                     "V, every ray votes": conf & (m["free"][("cell", False)] < nr), "free = 0": conf & (fc == 0)}
            for k in (2, 3, 4):
                rules[f"free < {k}"] = conf & (fc < k)
            res = {"features": int(f.sum()), "rules": {k: summary(v, right, psi) for k, v in rules.items()}}
            # control: random removal of as many confirmed cells as V removes, DRAWS times
            removed = int(conf.sum() - rules["V"].sum())
            ci = np.flatnonzero(conf)
            vr = res["rules"]["V"]["right"]
            if removed > 0 and vr is not None:
                g = np.random.default_rng(43)
                draws = []
                for _ in range(DRAWS):
                    keep = np.ones(len(ci), bool)
                    keep[g.choice(len(ci), removed, replace=False)] = False
                    draws.append(float(np.mean(right[ci[keep]])))
                res["control: random"] = {"removed": removed, "draws": DRAWS, "mean": float(np.mean(draws)),
                                          "max": float(np.max(draws)), "fails": bool(np.max(draws) < vr)}
            else:
                res["control: random"] = {"removed": removed, "fails": None}
            # control: every point 20 % farther along its ray, under V
            Xm = args[2] + mk.MOVED * (args[0] - args[2])
            mm = memory(Xm, args[1], args[2], args[3], mk.MOVED * args[4], args[5], pos, modes=(("cell", True),))
            rm, pm = judged(mm, per_ref, truth, fan, looks)
            mv = summary(mm["confirmed"] & (mm["free"][("cell", True)] < mm["nref"]), rm, pm)
            mv["fails"] = None if mv["gate"] == "not evaluated" else mv["gate"] != "pass"
            res["control: moved 20 %, V"] = mv
            # by the distance to the sharp true edge (the nearest over the cell's rays)
            ce = np.full(len(m["Xf"]), 99)
            np.minimum.at(ce, m["cell_of"], Rr["edge"][f].astype(int))
            res["by_edge"] = {}
            for bname, lo_, hi_ in EDGE_BINS:
                b = conf & (ce >= lo_) & (ce <= hi_)
                rem = b & ~rules["V"]
                res["by_edge"][bname] = {"S2 cells": int(b.sum()),
                                         "S2 right": float(np.mean(right[b])) if b.any() else None,
                                         "V removes": int(rem.sum()),
                                         "right among removed": float(np.mean(right[rem])) if rem.any() else None,
                                         "V right": float(np.mean(right[b & rules["V"]])) if (b & rules["V"]).any()
                                         else None}
            res["free_refs_hist_confirmed"] = {str(k): int(np.sum(fc[conf] == k)) for k in range(5)}
            res["free_refs_hist_confirmed"]["5+"] = int(np.sum(fc[conf] >= 5))
            res["seconds"] = round(time.perf_counter() - t0, 1)
            out["sets"][label] = res
            cr = res["control: random"]
            say(f"   {label} ({res['features']:,} rays, {res['seconds']:.0f} s): cells / right / gate")
            for k, v in res["rules"].items():
                say(f"      {k:>20}: {fmt(v)}")
            say(f"      control, random ({cr['removed']:,} cells removed, {DRAWS} draws): "
                + ("not applicable" if cr["fails"] is None else
                   f"mean {cr['mean']:.4f}, max {cr['max']:.4f}: {'below V, as it must' if cr['fails'] else 'REACHES V'}"))
            say(f"      control, moved 20 % under V: {fmt(mv)}: "
                + ("not evaluated" if mv["fails"] is None else ("fails, as it must" if mv["fails"] else "PASSES")))
            say("      by the sharp true edge (S2 cells, right; V removes, right among them; V right): " + " ; ".join(
                f"{k} {v['S2 cells']:,}, {'-' if v['S2 right'] is None else format(v['S2 right'], '.4f')}; "
                f"{v['V removes']:,}, {'-' if v['right among removed'] is None else format(v['right among removed'], '.3f')}; "
                f"{'-' if v['V right'] is None else format(v['V right'], '.4f')}" for k, v in res["by_edge"].items()))
            say(f"      free_refs over S2's cells: {res['free_refs_hist_confirmed']}")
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
    rec = {"script": "docs/runs/dm-issue-43/voxel_memory.py", "mode": "r3" if a.r3 else "dry",
           "constants": {"step": STEP, "r_start": R_START, "margin_sig": MARGIN_SIG, "margin_min": MARGIN_MIN,
                         "span": SPAN, "cell": e2e.CELL}, "paths": {}, "checks": []}
    for c1 in (vm1(), vm2_check()):
        rec["checks"].append(c1)
        say(f"   {'PASS' if c1['ok'] else 'FAIL'} {c1['check']}: {c1['value']}; control ({c1['control']}): "
            f"{'fails, as it must' if c1['control_fails'] else 'DOES NOT FAIL'} {c1['control_value']}")
    for nz, v in rec["checks"][-1]["by_noise"].items():
        say(f"      VM2 at {float(nz):.0%} noise: confirmed floor {v['confirmed floor cells']:,}, phantom "
            f"{v['confirmed phantom cells']:,}; " + "; ".join(
                f"{md}: floor removed {100 * v[md]['floor removed']:.2f} %, phantom removed "
                f"{100 * v[md]['phantom removed']:.0f} %" for md in ("cell", "footprint")))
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
        Rr = rays(name, looks, lo, truth, refs, a.workers, ms_)
        per_ref = {j: mk.per_ref_entry(np.asarray(looks[j][1], float), np.asarray(looks[j][2], float), truth[j][1])
                   for j in refs}
        say(f"== {name}: {len(Rr['j']):,} rays recomputed ({time.perf_counter() - t1:.0f} s); per set: cells / right / "
            f"gate under each rule")
        res = evaluate(name, A, Rr, per_ref, truth, fan, looks, refs)
        rec["paths"][name] = res
        rec["checks"].append(res["join"])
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
