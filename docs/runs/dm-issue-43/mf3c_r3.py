"""#43, P-D29 (Luiz, 2026-12-05, in Chat: "Great! Yes ; )"): MF3c's candidate on R3, own support inside MF1b's 12 px zone
with a 2 px zone around the flow's jumps. A diagnostic on R3 (development): it reads MF3a's per-feature arrays
(runs/mf3a/edge_zone_cost_{path}.npz) and the truth, changes no setting and tracks nothing.

Why (side_screen.txt, Chat sandbox, post hoc on MF1): pixel-scale support does not split the edge band by side, but own
support (MF1c's, 3 x 3 over 9 x 9 at 0.7 px, >= 0.04) applied only inside MF1b's 12 px zone, with a 2 px zone around
the jumps, keeps 850-1,900 right features within 4 px of an edge per reference with 17-30 wrong, in all three rooms,
where MF1c keeps 10-584.

At each reference: MF1's detect (SETTINGS_B) recomputed to recover MF3a's features in their order, the jumps' zones at
2, 3, 4, 6 and 12 px, own support S (mflow.own_support) and pixel support P (side_screen.pixel_support, blur 0), the sharp
true edge's distance and side (as own_support.py). Point sets (T1 and track-confirmed), each fused and judged as T1b
(S2's cells at 0.5 m, e2e.cells_right, S2's gate in MF1b's sectors):
    MF1b                       outside the 12 px zone
    MF1c                       outside the 6 px zone, and S (P-D27)
    zone 2 px                  outside the 2 px zone: the population the candidate filters
    C2 (the candidate)         outside the 12 px zone; or outside the 2 px zone and S
    C3, C4, C6                 the same with a 3, 4 or 6 px zone (C6 is P-D27's coverage variant); reported
    C2 + P                     C2 with P >= 0.2 too inside the 12 px zone; reported
Controls (must fail):
    random      the zone-2 set thinned at random to C2's count at each reference, 20 draws: no draw may pass the gate,
                and every draw's share right must stay below C2's. It applies where the zone-2 set alone fails the
                gate; where it passes alone, the record says so.
    moved 20 %  C2's points 20 % farther along their rays: the gate must not pass
Checks (each with a control that must fail; any failing check stops the run's reading):
    join        MF3a's arrays against the recomputed features (reference and true inverse range); control: shifted by one
    zones       the recomputed zones equal MF3a's rings (2, 6, 12 px); control: the rings shifted by one feature
    MF1c        MF1c's rows reproduce own_support_r3.json's "zone 6 px + S" (cells and share right, T1 and
                track-confirmed); control: C2's rows differ
Per feature: T1 within 10 % by the sharp edge and side, with the share C2 keeps and how right the kept ones are.

What decides (Luiz, after the run): C2 is MF3c's candidate if, on both paths, T1 and track-confirmed, it passes S2's
gate with more cells than MF1c, and the random control fails where it applies. It would then be validated on a new
fresh path (P-D21).

    .venv/bin/python docs/runs/dm-issue-43/mf3c_r3.py --r3 --workers 12 --out docs/runs/dm-issue-43/mf3c_r3.txt
    .venv/bin/python docs/runs/dm-issue-43/mf3c_r3.py --dry --workers 2 --chat --out docs/runs/dm-issue-43/mf3c_dry.txt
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
from deep import assess as asx, confirm as cf, e2e, medges as me, mflow as mf, mtrack as mk  # noqa: E402
from deep import standard as sd  # noqa: E402
import side_screen as ss  # noqa: E402

R3 = {"straight": ("runs/r3-straight", "runs/r3-straight-1024"), "turn": ("runs/r3-turn", "runs/r3-turn-1024")}
OWN = "docs/runs/dm-issue-43/own_support_r3.json"
ZONES = (2, 3, 4, 6, 12)
P_T = 0.2
SIDE_HALF, SIDE_RATIO = 6, 1.05
SPAN, DRAWS = 0.5, 20
CLASSES = (("0-1 px", 0, 1), ("2 px", 2, 2), ("3-4 px", 3, 4), ("5-12 px", 5, 12), ("> 12 px", 13, 99))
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
    jump = o["jump"].astype(np.float64)
    inz = {f"in{z}": (mf._maxf(jump, z) > 0)[r_, c_] for z in ZONES}
    ed = me.edge_distance(rng, rmax=12)
    localmin = -mf._maxf(np.where(np.isfinite(rng), -rng, -np.inf), SIDE_HALF)
    far = rng > SIDE_RATIO * localmin
    S = mf.own_support(I, mf.SETTINGS_C)[r_, c_]
    P = ss.pixel_support(I, 0.0)[r_, c_]
    return {"j": np.full(len(r_), j), "rt": 1.0 / rng[r_, c_], "edge": np.minimum(ed[r_, c_], 13), "far": far[r_, c_],
            "S": S, "P": P, "O": np.broadcast_to(c, d.shape).copy(), "D": d, **inz}


def features(looks, lo, truth, refs, workers, max_seeds):
    CTX.update(hi=looks, lo=lo, truth=truth, max_seeds=max_seeds)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as ex:
            parts = list(ex.map(one_reference, refs))
    else:
        parts = [one_reference(j) for j in refs]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def model(X, ref, pos, per_ref, truth, fan, looks):
    """S2's model at 0.5 m of the points X (stamped ref): cells, share right, gate (e2e.fuse_fast, as cf.model_gate)."""
    if not len(X):
        return {"cells": 0, "right": None, "gate": "not evaluated"}
    Xf, nref, dom, cell_of = e2e.fuse_fast(X, ref)
    conf = cf.confirmed(nref, cf.spans(ref, cell_of, len(Xf), pos), SPAN)
    sel = np.flatnonzero(conf)
    if not len(sel):
        return {"cells": 0, "right": None, "gate": "not evaluated"}
    right = e2e.cells_right(Xf[sel], dom[sel], per_ref, truth, fan)
    g = sd.gate(right, cf.cell_psi(Xf[sel], dom[sel], looks), mk.SECTORS_B)
    return {"cells": int(len(sel)), "right": float(right.mean()), "gate": g["result"],
            "sectors": {k: (v["right"], v["cells"], v["result"]) for k, v in g["parts"].items()}}


def evaluate(name, A, F, per_ref, truth, fan, looks, refs, rec, own=None):
    out = {"sets": {}, "features": {}}
    same = np.array_equal(A["j"], F["j"]) and np.array_equal(A["rt"], F["rt"], equal_nan=True)
    shifted = len(F["rt"]) > 1 and np.array_equal(A["rt"][1:], F["rt"][:-1], equal_nan=True)
    rec["checks"].append({"check": f"join ({name}): MF3a's arrays and the recomputed features agree (reference and true "
                                   "inverse range, feature by feature)", "ok": bool(same), "features": int(len(F["j"])),
                          "control": "shifted by one, they must not agree", "control_fails": not shifted})
    say(f"   {'PASS' if same else 'FAIL'} join ({name}): {len(F['j']):,} features; control (shifted by one): "
        f"{'disagrees, as it must' if not shifted else 'AGREES'}")
    if not same:
        return out
    ring = A["ring"]
    zr = {2: ring >= 1, 6: ring >= 2, 12: ring == 3}        # MF3a's rings: outside the 2, 6, 12 px zones
    zok = all(np.array_equal(~F[f"in{z}"], zr[z]) for z in zr)
    zctl = any(np.array_equal(~F[f"in{z}"][1:], zr[z][:-1]) for z in zr)
    rec["checks"].append({"check": f"zones ({name}): the recomputed 2, 6 and 12 px zones equal MF3a's rings",
                          "ok": bool(zok), "control": "the rings shifted by one feature must not agree",
                          "control_fails": not zctl})
    say(f"   {'PASS' if zok else 'FAIL'} zones ({name}): the recomputed zones equal MF3a's rings; control (shifted): "
        f"{'disagrees, as it must' if not zctl else 'AGREES'}")
    if not zok:
        return out
    pos = cf.positions(looks, refs)
    tracked = (A["rungs"] >= 1) & np.isfinite(A["rho"]) & (A["rho"] > 0)
    X = F["O"] + F["D"] * (1.0 / np.where(tracked, A["rho"], 1.0))[:, None]
    tracked &= np.all(np.isfinite(X), 1)
    conf_m = A["last_m"] >= mk.TRACK["track_confirm_m"] - 1e-9
    with np.errstate(invalid="ignore"):
        S = np.isfinite(F["S"]) & (F["S"] >= mf.SETTINGS_C["own_support"])
        P = np.isfinite(F["P"]) & (F["P"] >= P_T)
    out_ = {z: ~F[f"in{z}"] for z in ZONES}
    sets = {"MF1b": out_[12], "MF1c": out_[6] & S, "zone 2 px": out_[2], "no zone": np.ones(len(S), bool),
            "C2 (the candidate)": out_[12] | (out_[2] & S)}
    for z in (3, 4, 6):
        sets[f"C{z}"] = out_[12] | (out_[z] & S)
    sets["C2 + P"] = out_[12] | (out_[2] & S & P)
    # per feature: T1 by the sharp edge and side, and what C2 keeps
    ok10 = np.abs(A["rho"] / A["rt"] - 1.0) <= 0.10
    keepC = sets["C2 (the candidate)"]
    for nm, a, b in CLASSES:
        for sn, sv in (("near side", False), ("far side", True)):
            m = tracked & (F["edge"] >= a) & (F["edge"] <= b) & (F["far"] == sv)
            if m.sum() >= 20:
                out["features"][f"{nm}, {sn}"] = {
                    "tracked": int(m.sum()), "within_10pc": float(ok10[m].mean()), "C2_keeps": float(keepC[m].mean()),
                    "within_10pc_kept": float(ok10[m & keepC].mean()) if (m & keepC).sum() >= 20 else None,
                    "MF1c_keeps": float(sets["MF1c"][m].mean())}
    say("   T1 by the sharp edge and side: tracked; within 10 %; C2 keeps (MF1c keeps); within 10 % among C2's kept")
    f2 = lambda x: "-" if x is None else f"{x:.2f}"
    f_ = lambda x: "-" if x is None else f"{x:.4f}"
    for k, v in out["features"].items():
        say(f"      {k:>20}: {v['tracked']:,}; {v['within_10pc']:.2f}; {v['C2_keeps']:.2f} ({v['MF1c_keeps']:.2f}); "
            f"{f2(v['within_10pc_kept'])}")
    say("   models at 0.5 m: features; cells / share right / gate (sectors 15-60, 60-120, 120-165: right, cells)")
    for kind, km in (("T1", tracked), ("track-confirmed", tracked & conf_m)):
        res_k = {}
        for vname, vm in sets.items():
            f = km & vm
            r = model(X[f], A["j"][f], pos, per_ref, truth, fan, looks)
            r["features"] = int(f.sum())
            res_k[vname] = r
            sec = r.get("sectors", {})
            say(f"      {kind + ', ' + vname:>34} ({r['features']:,}): {r['cells']:,} / "
                f"{'-' if r['right'] is None else format(r['right'], '.4f')} / {r['gate']}"
                + ("" if not sec else " (" + "; ".join(
                    f"{s_}: {'-' if sec[s_][0] is None else format(sec[s_][0], '.4f')}, {sec[s_][1]}"
                    for s_ in mk.SECTORS_B if s_ in sec) + ")"))
        # the controls, on C2
        c2 = res_k["C2 (the candidate)"]
        base = km & sets["zone 2 px"]
        want = km & sets["C2 (the candidate)"]
        draws = []
        for d in range(DRAWS):
            pick = np.zeros(len(S), bool)
            for j in refs:
                idx = np.flatnonzero(base & (A["j"] == j))
                n = int((want & (A["j"] == j)).sum())
                if n:
                    pick[np.random.default_rng([43, d, j]).choice(idx, n, replace=False)] = True
            draws.append(model(X[pick], A["j"][pick], pos, per_ref, truth, fan, looks))
        rights = [x["right"] for x in draws if x["right"] is not None]
        z2 = res_k["zone 2 px"]
        ctl = {"draws": DRAWS, "passing": int(sum(x["gate"] == "pass" for x in draws)),
               "right_mean": float(np.mean(rights)) if rights else None,
               "right_max": float(np.max(rights)) if rights else None,
               "each": [{k: x[k] for k in ("cells", "right", "gate")} for x in draws],
               "applies": z2["gate"] != "pass"}
        ctl["fails"] = (None if not ctl["applies"] else
                        bool(ctl["passing"] == 0 and c2["right"] is not None and ctl["right_max"] is not None
                             and ctl["right_max"] < c2["right"]))
        Xm = F["O"][want] + mk.MOVED * (X[want] - F["O"][want])
        mv = model(Xm, A["j"][want], pos, per_ref, truth, fan, looks)
        mv["fails"] = None if mv["gate"] == "not evaluated" else mv["gate"] != "pass"
        res_k["control: random (from the zone-2 set)"] = ctl
        res_k["control: moved 20 %"] = mv
        say(f"      {kind}, control random ({DRAWS} draws of the zone-2 set at C2's count): "
            + ("not applicable (the zone-2 set passes alone)" if not ctl["applies"] else
               f"{ctl['passing']} pass; share mean {f_(ctl['right_mean'])}, best {f_(ctl['right_max'])}: "
               + ("fails, as it must" if ctl["fails"] else "DOES NOT FAIL")))
        say(f"      {kind}, control moved 20 %: {mv['cells']:,} / "
            f"{'-' if mv['right'] is None else format(mv['right'], '.4f')} / {mv['gate']}: "
            + ("not evaluated" if mv["fails"] is None else ("fails, as it must" if mv["fails"] else "PASSES")))
        out["sets"][kind] = res_k
    if own is not None:                                   # MF1c reproduces own_support_r3.json's 6 px + S rows
        ref_ = own["paths"][name]["sets"]
        pairs = [("T1", "T1, zone 6 px + S"), ("track-confirmed", "track-confirmed, zone 6 px + S")]
        ok = all(out["sets"][k]["MF1c"]["cells"] == ref_[o]["cells"] and
                 abs(out["sets"][k]["MF1c"]["right"] - ref_[o]["right"]) < 1e-12 for k, o in pairs)
        diff = any(out["sets"][k]["C2 (the candidate)"]["cells"] != ref_[o]["cells"] for k, o in pairs)
        rec["checks"].append({"check": f"MF1c ({name}): its rows reproduce {OWN}'s zone 6 px + S", "ok": bool(ok),
                              "value": {k: out["sets"][k]["MF1c"]["cells"] for k, _ in pairs},
                              "control": "C2's rows must differ", "control_fails": bool(diff)})
        say(f"   {'PASS' if ok else 'FAIL'} MF1c ({name}) reproduces {OWN}; control (C2 differs): "
            f"{'differs, as it must' if diff else 'DOES NOT DIFFER'}")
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
    rec = {"script": "docs/runs/dm-issue-43/mf3c_r3.py", "mode": "r3" if a.r3 else "dry",
           "constants": {"zones": ZONES, "p_t": P_T, "own_support": mf.SETTINGS_C["own_support"], "span": SPAN,
                         "draws": DRAWS}, "paths": {}, "checks": []}
    if a.r3:
        from deep import oracle as orc
        own = json.loads((ROOT / OWN).read_text())
        todo = []
        for name, (r128, r1024) in R3.items():
            _, L = orc.load(r128)
            refs = asx.references(len(L))
            l128, truth, fan, _ = e2e.render_path(r128, refs=refs)
            l1024, _, _, _ = e2e.render_path(r1024, refs=refs)
            todo.append((name, l1024, l128, truth, fan, refs, None))
    else:
        from deep import sensor as sn
        own = None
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
        rec["paths"][name] = evaluate(name, A, F, per_ref, truth, fan, looks, refs, rec, own)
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
