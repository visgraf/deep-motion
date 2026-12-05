"""#43, MF3b's first candidate (P-D23, Luiz's idea, 2026-12-05): time-stamped rays and a voxel memory. A diagnostic on
R3 (development): it reads the truth to judge cells as S2 does, changes no setting, and tracks nothing (it reads
MF3a's per-feature arrays, runs/mf3a/edge_zone_cost_{path}.npz).

Each tracked feature is a ray stamped with its time (its reference j): from the eye c_j along its pixel's direction d,
ending at its estimated range 1/rho^. S2's fusion (e2e.fuse, 2 cm cells) already keeps which references hit a cell and
confirms a cell hit from >= 2 references >= 0.5 m apart along the path (cf.confirmed). The memory adds free space: a
ray also says that the cells it crosses before its end were empty at its time.
    free_refs(cell)  the number of distinct references whose trusted rays pass through the cell: sampled every 1 cm
                     from 0.30 m to max(3 sigma_r, 4 cm) short of the ray's own end (sigma_r = sigma_rho / rho^2).
                     Trusted rays: those whose own end lies in a confirmed cell.
Rules, declared before R3's data:
    S2           confirmed (today's model)
    V            confirmed, and free_refs < nref: fewer references saw through the cell than hit it   (the candidate)
reported beside them: free_refs = 0; free_refs < k for k = 1-4; and V with every tracked ray voting (not only
trusted ones). Judged as T1b: cells, the share right (e2e.cells_right) and S2's gate in MF1b's sectors.

Controls (must fail):
    random       as many confirmed cells removed at random as V removes: its share right must stay below V's (not
                 applicable where V removes none)
    moved 20 %   every point 20 % farther along its ray (T1b's control), under V: the gate must not pass

Point sets (MF3a's): the zone at 12 px, 6 px and off, each as T1 (every tracked feature) and track-confirmed (tracks
of >= track_confirm_m). The rows' pixels come from MF1's detect, recomputed in MF3a's order; the join is checked.

Unit check VM1 (synthetic, no images): four references on a line; a surface point hit from two of them; a fake point
hit from two others and crossed by trusted rays from two more. VM1 passes if free_refs is 2 at the fake point and 0 at
the surface, and V keeps the surface and drops the fake. Control: with the fake moved off those rays, the claim must
fail (it gets 0 and V keeps it).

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
from deep import assess as asx, confirm as cf, e2e, mflow as mf, mtrack as mk, standard as sd  # noqa: E402

R3 = {"straight": ("runs/r3-straight", "runs/r3-straight-1024"), "turn": ("runs/r3-turn", "runs/r3-turn-1024")}
STEP, R_START, MARGIN_SIG, MARGIN_MIN = 0.01, 0.30, 3.0, 0.04
SPAN = 0.5
ZONES = {"zone 12 px": lambda ring: ring == 3, "zone 6 px": lambda ring: ring >= 2,
         "no zone": lambda ring: np.ones(len(ring), bool)}
CTX = {}
lines = []


def say(m=""):
    print(m, flush=True)
    lines.append(m)


# ================================================================================================= the memory
def free_votes(cell_codes, O, D, r0, r1, rix, nref_total, chunk=3000):
    """For each code in cell_codes (sorted, unique): the number of distinct references (rix: 0..nref_total-1) whose
    segments O + D t, t in [r0, r1], pass through it, sampled every STEP."""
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
        rr = np.broadcast_to(rf[:, None], valid.shape)[valid]
        idx = np.clip(np.searchsorted(cell_codes, codes), 0, len(cell_codes) - 1)
        hit = cell_codes[idx] == codes
        out_pairs.append(np.unique(idx[hit].astype(np.int64) * nref_total + rr[hit]))
    if not out_pairs:
        return np.zeros(len(cell_codes), int)
    u = np.unique(np.concatenate(out_pairs))
    return np.bincount(u // nref_total, minlength=len(cell_codes))


def memory(X, ref, O, D, rng_hat, sig_r, pos, trusted_only=True):
    """The voxel memory of rays ending at X (n, 3), stamped ref (n,), from O along D (unit) to rng_hat with range
    sigma sig_r; pos: {ref: position along the path (m)}. Returns per cell: codes, members (cell_of), nref, span,
    confirmed, free_refs (from trusted rays, or every ray), and the fused points (Xf, dom) as e2e.fuse gives them."""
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
    use = conf[cell_of] if trusted_only else np.ones(len(X), bool)
    r1 = rng_hat - np.maximum(MARGIN_SIG * sig_r, MARGIN_MIN)
    fv_sorted = free_votes(sorted_codes, O[use], D[use], np.full(int(use.sum()), R_START), r1[use], rix[use], len(refs))
    free = np.zeros(len(Xf), int)
    free[order] = fv_sorted
    return {"Xf": Xf, "dom": dom, "nref": nref, "span": span, "confirmed": conf, "free_refs": free, "cell_of": cell_of}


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
        m = memory(X, ref, O, V / r[:, None], r, np.full(len(r), 1e-3), pos)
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


# ================================================================================================= the data
def one_reference(j):
    looks, lo, max_seeds = (CTX[k] for k in ("hi", "lo", "max_seeds"))
    _, c, R, I, _ = looks[j]
    nz = mf.noise_model(np.asarray(I, float), np.asarray(lo[j][3], float), mf.SETTINGS_B)
    o = mf.detect(looks, j, nz, mf.SETTINGS_B)
    det0 = o["detected_before_zone"] & (o["rho"] > 0)
    r_, c_ = np.nonzero(det0)
    if max_seeds and len(r_) > max_seeds:
        sel = np.sort(np.random.default_rng(j).choice(len(r_), max_seeds, replace=False))
        r_, c_ = r_[sel], c_[sel]
    vloc, _ = mf.local_dirs(I.shape[1])
    d = vloc[r_, c_] @ np.asarray(R, float).T
    return {"j": np.full(len(r_), j), "O": np.broadcast_to(np.asarray(c, float), d.shape).copy(), "D": d}


def rays(name, looks, lo, refs, workers, max_seeds):
    CTX.update(hi=looks, lo=lo, max_seeds=max_seeds)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as ex:
            parts = list(ex.map(one_reference, refs))
    else:
        parts = [one_reference(j) for j in refs]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def judge(m, keep, per_ref, truth, fan, looks):
    """T1b's judgement of the cells in `keep`: cells, share right, S2's gate (MF1b's sectors)."""
    sel = np.flatnonzero(keep)
    if not len(sel):
        return {"cells": 0, "right": None, "gate": "not evaluated"}
    right = e2e.cells_right(m["Xf"][sel], m["dom"][sel], per_ref, truth, fan)
    psi = cf.cell_psi(m["Xf"][sel], m["dom"][sel], looks)
    g = sd.gate(right, psi, mk.SECTORS_B)
    return {"cells": int(len(sel)), "right": float(right.mean()), "gate": g["result"], "gate_parts": g["parts"]}


def evaluate(name, A, Rr, per_ref, truth, fan, looks, refs):
    out = {"join": None, "sets": {}}
    ok = np.array_equal(A["j"], Rr["j"])
    out["join"] = {"check": f"MF3a's arrays and the recomputed rays agree ({name}: reference, feature by feature)",
                   "ok": bool(ok), "features": int(len(Rr["j"]))}
    say(f"   {'PASS' if ok else 'FAIL'} {out['join']['check']}: {len(Rr['j']):,} features")
    if not ok:
        return out
    pos = cf.positions(looks, refs)
    tracked = (A["rungs"] >= 1) & np.isfinite(A["rho"]) & (A["rho"] > 0)
    s = mk.TRACK
    rng_hat = 1.0 / np.where(tracked, A["rho"], 1.0)
    sig_r = A["sigma"] / np.where(tracked, A["rho"], 1.0) ** 2
    X = Rr["O"] + Rr["D"] * rng_hat[:, None]
    for zname, zf in ZONES.items():
        for kind in ("T1", "track-confirmed"):
            f = tracked & zf(A["ring"])
            if kind == "track-confirmed":
                f &= A["last_m"] >= s["track_confirm_m"] - 1e-9
            f &= np.all(np.isfinite(X), 1)
            t0 = time.perf_counter()
            label = f"{zname}, {kind}"
            m = memory(X[f], A["j"][f], Rr["O"][f], Rr["D"][f], rng_hat[f], sig_r[f], pos)
            m_all = memory(X[f], A["j"][f], Rr["O"][f], Rr["D"][f], rng_hat[f], sig_r[f], pos, trusted_only=False)
            conf, fr, nr = m["confirmed"], m["free_refs"], m["nref"]
            rules = {"S2": conf, "V": conf & (fr < nr), "free = 0": conf & (fr == 0)}
            for k in (2, 3, 4):
                rules[f"free < {k}"] = conf & (fr < k)
            rules["V, every ray votes"] = m_all["confirmed"] & (m_all["free_refs"] < m_all["nref"])
            res = {k: judge(m if not k.startswith("V, every") else m_all, v, per_ref, truth, fan, looks)
                   for k, v in rules.items()}
            # controls
            removed = int(conf.sum() - rules["V"].sum())
            rnd = conf.copy()
            ci = np.flatnonzero(conf)
            if removed > 0:
                rnd[np.random.default_rng(43).choice(ci, removed, replace=False)] = False
            res["control: random"] = judge(m, rnd, per_ref, truth, fan, looks)
            Xm = Rr["O"][f] + mk.MOVED * (X[f] - Rr["O"][f])
            mm = memory(Xm, A["j"][f], Rr["O"][f], Rr["D"][f], mk.MOVED * rng_hat[f], sig_r[f], pos)
            res["control: moved 20 %, V"] = judge(mm, mm["confirmed"] & (mm["free_refs"] < mm["nref"]), per_ref, truth,
                                                  fan, looks)
            vr, rr_ = res["V"]["right"], res["control: random"]["right"]
            res["controls_fail"] = {"random": (None if removed == 0 else
                                               bool(vr is not None and rr_ is not None and rr_ < vr)),
                                    "moved 20 %": res["control: moved 20 %, V"]["gate"] != "pass"}
            res["features"] = int(f.sum())
            res["free_refs_hist_confirmed"] = {str(k): int(np.sum(fr[conf] == k)) for k in range(5)}
            res["free_refs_hist_confirmed"]["5+"] = int(np.sum(fr[conf] >= 5))
            res["seconds"] = round(time.perf_counter() - t0, 1)
            out["sets"][label] = res
            fmt = lambda r: (f"{r['cells']:,}/{'-' if r['right'] is None else format(r['right'], '.4f')}/{r['gate']}")
            say(f"   {label:>32} ({res['features']:,} rays, {res['seconds']:.0f} s): " + " ; ".join(
                f"{k} {fmt(v)}" for k, v in res.items() if isinstance(v, dict) and "cells" in v)
                + f" ; controls fail: {res['controls_fail']}")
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
    c1 = vm1()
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
        Rr = rays(name, looks, lo, refs, a.workers, ms_)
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
    return 0 if all(c["ok"] and c.get("control_fails", True) for c in rec["checks"]) else 1


if __name__ == "__main__":
    sys.exit(main())
