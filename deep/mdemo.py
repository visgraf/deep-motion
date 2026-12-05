"""MF4 (#46, P-D32): Moebius Flow end to end on the Classroom's L-tour, beside the perfect matcher.

Demo D5's tour (#35): R3's straight path's first 2 m, then the turn; 418 looks, references every 10 looks. At each
reference: MF1c's seeds (mflow.SETTINGS_C) on the 1024-spp look, with the 128-spp look for its noise model; MF2's tracks
(mtrack.TRACK and P-D19's sigma^ model); the points of the tracked features. The model is S2's: 2 cm cells confirmed by
>= 2 references >= 0.5 m apart along the tour (confirm.confirmed at confirm.SPANS_M's 0.5 m), judged with stage 9's
metric. It grows as the tour goes:
    a reference's points enter at look min(j + 64, K - 1), when its last rung (64 cm ahead, 1 cm per look) has been
    seen; a cell is shown once it is confirmed among the references entered so far.
Beside it, D2's perfect matcher, released as in D2 (look m + 50). The frames, the videos (the scene's RGB; the error)
and the PLY files are D5's. A layer on the current look, not judged: MF1's flow jumps (MF1b's
jump map, which its zone grows from), each pixel drawn at its 9 x 9 window's largest seed rho^. On R3, 76.4 / 56.5 % of
those pixels lie within 4 px of a true depth edge (straight / turn; #43's mf3d_r3.txt). T1's own jumps place them
slightly better (79.6 / 64.8 %), but would need every detected feature tracked, about twice the tracking.

This is a demo on development data (R3), not a validation: MF1c and MF2 were validated on turn90_right (P-D27, P-D20).

The dry tour (Chat sandbox, not gated): TourRoom, the synthetic room of M4's fixture planes ray-cast along an L, 1 m
straight then a 90 deg arc of radius 1 m turning left, looks every 1 cm, at the dry runs' two noise levels.
"""
from __future__ import annotations

import numpy as np

from . import mflow as mf

L1_M, ARC_R_M = 1.0, 1.0                       # the dry tour: the straight part, the arc's radius


class TourRoom(mf.RoomLooks):
    """RoomLooks along an L: the line from (0, y0) heading +Y for L1_M, then a quarter arc of ARC_R_M turning left
    (arcfixtures.arc_pose's, moved to the line's end). Looks every `step`; cache key ltour_*."""

    def __init__(self, level="1024", cache=None, step=0.01, y0=-0.55, W=720, ss=2, shared=None, **kw):
        K = int(round((L1_M + 0.5 * np.pi * ARC_R_M) / step)) + 1
        super().__init__(kind="ltour", K=K, step=step, y0=y0, radius=ARC_R_M, W=W, ss=ss, level=level, cache=cache,
                         shared=shared, **kw)

    def pose(self, k):
        from . import arcfixtures as af
        from . import nfixtures as nf
        s = self.step * k
        if s <= L1_M + 1e-12:
            return np.array([0.0, self.y0 + s, 0.0]), nf.R_EYE
        c, R = af.arc_pose((s - L1_M) / self.step, radius=self.radius, step=self.step)
        return c + np.array([0.0, self.y0 + L1_M, 0.0]), R

    def segment(self, k):
        return 0 if self.step * k <= L1_M + 1e-12 else 2         # demo.SEG_NAMES: "straight", "arc"


# ================================================================================================= the run
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

from PIL import Image, ImageDraw  # noqa: E402

from . import assess as asx  # noqa: E402
from . import confirm as cf  # noqa: E402
from . import demo as dm  # noqa: E402
from . import demo2 as d2  # noqa: E402
from . import demo3 as d3  # noqa: E402
from . import demo5 as d5  # noqa: E402
from . import e2e  # noqa: E402
from . import mtrack as mk  # noqa: E402
from . import standard as sd  # noqa: E402
from . import straight as st  # noqa: E402

W, H, FPS = dm.W, dm.H, dm.FPS
SPAN = 0.5                                     # S2's confirmation: >= 2 references >= 0.5 m apart
EDGE_MAX = 4000                                # display only: at most this many edge pixels drawn per reference
EDGE_COLOUR = (214, 39, 140)
EDGE_KEY = ("magenta: MF1's flow jumps, the depth edges it finds (on R3, 56-76 % of them within 4 px of a true edge; "
            "not judged)")
SIGMA_REC = "docs/runs/dm-issue-41/sigma-model/sigma_model_r3.json"


def tracker_settings(root):
    """MF2 as merged: TRACK with P-D19's sigma^ model (M2+Q as fitted on R3)."""
    rec = json.loads((Path(root) / SIGMA_REC).read_text())
    return dict(mk.TRACK, sigma_model=("M2+Q", rec["fitted"]["M2+Q"]))


def rung_looks(s=mk.TRACK, step=0.01):
    return int(round(max(s["rungs_cm"]) / (100.0 * step)))


def mf_reference(looks1024, looks128, j, s, detector=mf.SETTINGS_C, mirror=False):
    """MF1c's seeds at reference j and MF2's tracks: the tracked points X (and psi). Unless mirror: the edge layer, MF1's
    jump map (mflow.edge_zone's) drawn at each jump pixel's window's largest seed rho^ (P-D30: 76.4 / 56.5 % of these
    pixels within 4 px of a true edge on R3)."""
    _, c, R, I, _ = looks1024[j]
    c, R = np.asarray(c, float), np.asarray(R, float)
    nz = mf.noise_model(np.asarray(I, float), np.asarray(looks128[j][3], float), detector)
    o = mf.detect(looks1024, j, nz, detector)
    keep = o["detected"] & (o["rho"] > 0)
    r_, c_ = np.nonzero(keep)
    seeds = {"rows": r_, "cols": c_, "rho0": o["rho"][r_, c_], "sig0": o["sigma"][r_, c_],
             "sig0_noise": o["sigma_noise"][r_, c_]}
    tr = mk.track_reference(looks1024, j, nz, seeds, s=s, mode="real", mirror=mirror, imgs={})
    ok = (tr["rungs"] >= 1) & np.isfinite(tr["rho"]) & (tr["rho"] > 0)
    vloc, _ = mf.local_dirs(np.asarray(I).shape[1])
    d = vloc[r_[ok], c_[ok]] @ R.T
    out = {"X": c + d / tr["rho"][ok][:, None], "psi": o["psi"][r_[ok], c_[ok]], "seeds": int(len(r_)),
           "tracked": int(ok.sum())}
    if not mirror:
        det0 = o["detected_before_zone"] & (o["rho"] > 0)
        rho_map = np.where(det0, o["rho"], -np.inf)
        near = mf._maxf(rho_map, mf.SETTINGS_B["edge_jump_half"])
        er, ec = np.nonzero(o["jump"] & o["ray_set"] & np.isfinite(near) & (near > 0))
        if len(er) > EDGE_MAX:
            sel = np.sort(np.random.default_rng(j).choice(len(er), EDGE_MAX, replace=False))
            er, ec = er[sel], ec[sel]
        de = vloc[er, ec] @ R.T
        out["edges"] = c + de / near[er, ec][:, None]
    return out


def released_mf(m, refs, K, lag):
    """The references whose points have entered by look m: their last rung's look reached (or the tour's last look)."""
    return [j for j in refs if min(j + lag, K - 1) <= m]


def check_release_mf(log, K, lag):
    bad = [(t, j) for t, js in log for j in js if min(j + lag, K - 1) > t]
    return len(bad) == 0, len(bad)


def model_of(pts, released, pos, per_ref, truth, fan, judge_all=True):
    """S2's model of the released references' points: every fused cell (e2e.fuse_fast), whether it is confirmed (>= 2
    references >= SPAN apart), judged (stage 9's metric and its error); keep = confirmed."""
    if not released:
        z = np.zeros(0)
        return {"Xf": np.zeros((0, 3)), "nref": z.astype(int), "dom": z.astype(int), "right": z.astype(bool), "err": z,
                "keep": z.astype(bool)}
    X = np.concatenate([pts[j] for j in released])
    ref = np.concatenate([np.full(len(pts[j]), j) for j in released])
    fin = np.all(np.isfinite(X), 1) if len(X) else np.zeros(0, bool)
    X, ref = X[fin], ref[fin]
    if not len(X):
        return model_of(pts, [], pos, per_ref, truth, fan)
    Xf, nref, dom, cell_of = e2e.fuse_fast(X, ref)
    keep = cf.confirmed(nref, cf.spans(ref, cell_of, len(Xf), pos), SPAN)
    right = np.zeros(len(Xf), bool)
    err = np.full(len(Xf), np.inf)
    sel_ = np.ones(len(Xf), bool) if judge_all else keep
    if sel_.any():
        right[sel_] = e2e.cells_right(Xf[sel_], dom[sel_], per_ref, truth, fan)
        err[sel_] = d2.cells_error(Xf[sel_], dom[sel_], per_ref, truth, fan)
    return {"Xf": Xf, "nref": nref, "dom": dom, "right": right, "err": err, "keep": keep}


def frame(sc, looks, m, shown, cols, edges, hist, total_s, seg_s, fan, titles, kind):
    im = Image.new("RGB", (W, H), dm.PAPER)
    X, c = shown["real"]["Xf"], cols["real"]
    if len(edges):
        X = np.concatenate([X, edges])
        c = np.concatenate([c, np.tile(np.array(EDGE_COLOUR, np.uint8), (len(edges), 1))])
    im.paste(d2.pano(looks, m, X, c, fan, title="The current look (360° × 180°), with the model's cells"),
             d2.PANO_BOX[:2])
    im.paste(d2.prog(hist, total_s, seg_s=seg_s), d2.PROG_BOX[:2])
    for side, box in (("perfect", d2.LEFT_BOX), ("real", d2.RIGHT_BOX)):
        Xs, cs = shown[side]["Xf"], cols[side]
        k = d2.subset(len(Xs))
        im.paste(d2.cloud(sc, Xs[k], cs[k], -115.0, box[2:], titles[side], m=m), box[:2])
    d = ImageDraw.Draw(im)
    if len(edges):
        d.rectangle([(8, 446), (952, 474)], fill=dm.PAPER)
        dm._text(d, (16, 452), EDGE_KEY, 14, EDGE_COLOUR)
    d.line([(0, 480), (W, 480)], fill=dm.RULE, width=1)
    d.line([(960, 0), (960, H)], fill=dm.RULE, width=1)
    t = sc.T[m]
    key = ("colour: the scene's RGB at each cell" if kind == "match" else
           f"colour: relative error along the ray, light 0 → dark ≥ {100 * d2.ERR_MAX:g} %")
    dm._text(d, (976, 34), f"{dm.SEG_NAMES[t[4]]} · {t[3]:.2f} m · look {m + 1} of {len(sc.T)} · {key}", 14, dm.MUTED)
    return im


_CTX = {}


def _one(j):
    l1024, l128, s, cache = (_CTX[k] for k in ("l1024", "l128", "s", "cache"))
    cdir = Path(cache) if cache else None
    cp = lambda name: (cdir / name / f"r{j:04d}.npz") if cdir else None
    a = st._cache(cp("MF1c_T1"), lambda: mf_reference(l1024, l128, j, s))
    b = st._cache(cp("MF1c_T1_mirrored"), lambda: mf_reference(l1024, l128, j, s, mirror=True))
    return j, a, b


def mf_points(looks1024, looks128, refs, s, cache=None, workers=1, log=print):
    """Each reference's tracked points (MF1c + MF2), the mirrored control's, and the edge layer; cached per reference."""
    _CTX.update(l1024=looks1024, l128=looks128, s=s, cache=cache)
    t0 = time.perf_counter()
    if workers > 1:
        import multiprocessing as mp_
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp_.get_context("fork")) as ex:
            res = list(ex.map(_one, refs))
    else:
        res = [_one(j) for j in refs]
    pts, psi, mir, edges, counts = {}, {}, {}, {}, {}
    for j, a, b in res:
        pts[j], psi[j], mir[j], edges[j] = a["X"], a["psi"], b["X"], a["edges"]
        counts[j] = {"seeds": a["seeds"], "tracked": a["tracked"], "mirrored_tracked": b["tracked"],
                     "edge_pixels_drawn": int(len(a["edges"]))}
        log(f"[mf4] reference {j}: {a['seeds']} seeds, {a['tracked']} tracked ({time.perf_counter() - t0:.0f} s)")
    return pts, psi, mir, edges, counts


def run(T, looks128, looks1024, truth, vis_fn, fan, refs, rgb_of, out, ply_dir, checks_v2, s_track, cache=None,
        rec_d2=None, limit=None, best=False, videos=True, log=print, name="classroom_tour", workers=1):
    t0 = time.perf_counter()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    per_ref = {j: mk.per_ref_entry(np.asarray(looks128[j][1], float), np.asarray(looks128[j][2], float), truth[j][1])
               for j in refs}                                                         # stage 9's judge (T1b's)
    pc = (Path(cache) / "perfect.npz") if cache else None
    pp = st._cache(pc, lambda: {"pts": {int(j): v for j, v in d5.perfect_points(looks128, truth, vis_fn, fan,
                                                                                  refs).items()}, "refs": list(refs)})
    if list(pp["refs"]) != list(refs):
        raise SystemExit(f"[mf4] refused: {pc} holds another set of references")
    perfect = {int(j): v for j, v in pp["pts"].items()}
    log(f"[mf4] the perfect matcher ({time.perf_counter() - t0:.0f} s)")
    mfp, mpsi, mirrored, edges, counts = mf_points(looks1024, looks128, refs, s_track, cache, workers, log)
    pos = cf.positions(looks128, refs)
    lag = rung_looks(s_track, step=float(np.median(np.diff([t[3] for t in T]))))
    Kt = len(T)
    uc, rep, _ = asx.surface(per_ref, truth)
    allP = np.concatenate([perfect[j] for j in refs])
    sc = dm.Scene(allP[d2.subset(len(allP), 200000)], T, fan)
    total_s = sc.s[-1] + 0.02
    seg_s = next((t[3] for t in T if t[4] > 0), None)
    rgb = d5.RGB(rgb_of)
    K = Kt if not limit else min(limit, Kt)
    encs = {k: dm._Enc(Path(ply_dir) / f"{name}_mf4_{k}.mp4", best) for k in ("match", "error")} if videos else {}
    if videos:
        Path(ply_dir).mkdir(parents=True, exist_ok=True)
    log_rel, hist, cur, last = [], [], None, {}
    shown = {"perfect": d5.sel(d5.fuse_map(perfect, [], per_ref, truth, fan)),
             "real": d5.sel(model_of(mfp, [], pos, per_ref, truth, fan, judge_all=False))}
    cols = {k: {s_: np.zeros((0, 3), np.uint8) for s_ in d2.SIDES} for k in encs}
    hc = {s_: (0.0, None) for s_ in d2.SIDES}
    E = np.zeros((0, 3))
    titles = {}
    for m in range(K):
        rel_p, rel_r = d2.released_at(m, refs), released_mf(m, refs, Kt, lag)
        log_rel.append((m, list(rel_p), list(rel_r)))
        if (rel_p, rel_r) != cur:
            cur = (rel_p, rel_r)
            shown = {"perfect": d5.sel(d5.fuse_map(perfect, rel_p, per_ref, truth, fan)),
                     "real": d5.sel(model_of(mfp, rel_r, pos, per_ref, truth, fan, judge_all=False))}
            for s_ in d2.SIDES:
                r_ = shown[s_]["right"]
                hc[s_] = (float(asx.covered(rep, shown[s_]["Xf"][r_]).mean()) if len(r_) else 0.0,
                          float(r_.mean()) if len(r_) else None)
            cols = {k: {s_: d5.colours(shown[s_], k, sc, per_ref, rgb, fan) if len(shown[s_]["Xf"])
                        else np.zeros((0, 3), np.uint8) for s_ in d2.SIDES} for k in encs}
            E = np.concatenate([edges[j] for j in rel_r]) if rel_r else np.zeros((0, 3))
            log(f"[mf4] look {m + 1}: perfect {len(rel_p)} references, {len(shown['perfect']['Xf']):,} cells; model "
                f"{len(rel_r)} references, {len(shown['real']['Xf']):,} confirmed cells ({time.perf_counter() - t0:.0f} s)")
        hist.append((T[m][3], dict(hc)))
        for s_ in d2.SIDES:
            n = len(shown[s_]["Xf"])
            titles[s_] = (("Perfect matcher (oracle, 0.5 px): " if s_ == "perfect" else
                           "Möbius Flow (MF1c + MF2), S2's model at 0.5 m: ")
                          + f"{n:,} cells" + (f", {100 * hc[s_][1]:.1f} % right" if hc[s_][1] is not None else ""))
        for k in encs:
            im = frame(sc, looks128, m, shown, cols[k], E, hist, total_s, seg_s, fan, titles, k)
            encs[k].put(im, int(dm.HOLD_START * FPS) if m == 0 else 1)
            last[k] = im
    for k, im in last.items():
        im.save(out / f"last_mf4_{k}{'' if T[0][0] is not None else '_dry'}.png")
        encs[k].put(im, int(dm.HOLD_END * FPS))
        if not limit:
            n = int(dm.ORBIT_S * FPS)
            azs = tuple(-115.0 + 360.0 * i / n for i in range(n))
            for i in range(n):
                card = Image.new("RGB", (W, H), dm.PAPER)
                for s_, x0 in (("perfect", 0), ("real", 960)):
                    X, c = shown[s_]["Xf"], cols[k][s_]
                    kk = d2.subset(len(X))
                    card.paste(d2.cloud(sc, X[kk], c[kk], azs[i], (960, H), titles[s_], m=Kt - 1, azs=azs), (x0, 0))
                encs[k].put(card)
        encs[k].close()
    full = K == Kt
    checks = []
    if rec_d2 is not None:                                       # V0: the perfect side is D2's
        e = rec_d2["end"]["perfect"]
        pf = shown["perfect"]
        prev = d5.fuse_map(perfect, refs[:-1], per_ref, truth, fan)
        checks.append({"name": "V0: the perfect side's end map equals demo D2's (cells, cells right)",
                       "ok": bool(full and len(pf["Xf"]) == e["cells"]
                                  and abs(float(pf["right"].mean()) - e["cells_right"]) <= 1e-12),
                       "end": [len(pf["Xf"]), float(pf["right"].mean()) if len(pf["Xf"]) else None],
                       "demo2": [e["cells"], e["cells_right"]], "control": "the map without the last reference",
                       "control_fails": len(prev["Xf"]) != e["cells"], "control_value": len(prev["Xf"])})
    (ok2, n2), (ok2c, _) = checks_v2
    checks.append({"name": "V2: the tour is the planned L-curve sampled evenly", "ok": bool(ok2), **n2,
                   "control": "the turn's looks shifted 1 cm sideways", "control_fails": not ok2c})
    allm = model_of(mfp, refs, pos, per_ref, truth, fan, judge_all=True)     # every fused cell, judged
    v3, v3c = {}, {}
    for s_, b, c_ in (("perfect", d5.fuse_map(perfect, refs, per_ref, truth, fan),
                       d5.fuse_map(perfect, refs[:-1], per_ref, truth, fan)),
                      ("real", allm, model_of(mfp, refs[:-1], pos, per_ref, truth, fan, judge_all=False))):
        b, c_ = d5.sel(b), d5.sel(c_)
        X = shown[s_]["Xf"]
        v3[s_] = bool(full and len(X) == len(b["Xf"]) and (len(X) == 0 or float(np.max(np.abs(X - b["Xf"]))) <= 1e-12))
        v3c[s_] = bool(len(X) == len(c_["Xf"]) and (len(X) == 0 or float(np.max(np.abs(X - c_["Xf"]))) <= 1e-12))
    checks.append({"name": "V3: both end maps equal their batch fusion (the model: S2's confirmed cells)",
                   "ok": all(v3.values()), "control": "the batch without the last reference",
                   "control_fails": not any(v3c.values())})
    # M: the end model is S2's, as stage 16's T1b computes it (cf.models, e2e.fuse)
    surf = st.surface_band(per_ref, truth, looks128, None)
    rows = {j: {"X": mfp[j], "psi": mpsi[j]} for j in refs}
    rm_, _ = cf.models(rows, per_ref, truth, fan, surf, None, looks128, pos, mk.SECTORS_B)
    rc_, _ = cf.models({j: rows[j] for j in refs[:-1]}, per_ref, truth, fan, surf, None, looks128, pos, mk.SECTORS_B)
    e5, c5 = rm_["spans"]["0.5"]["model"], rc_["spans"]["0.5"]["model"]
    rmod = shown["real"]
    end_right = float(rmod["right"].mean()) if len(rmod["Xf"]) else None
    same = lambda e: e["cells"] == len(rmod["Xf"]) and (e["right"] is None and end_right is None or
                                                          (e["right"] is not None and end_right is not None
                                                           and abs(e["right"] - end_right) <= 1e-12))
    checks.append({"name": "M: the end model equals S2's model at 0.5 m as stage 16 computes it (cf.models: cells, "
                           "share right)", "ok": bool(full and same(e5)), "value": [e5["cells"], e5["right"]],
                   "control": "cf.models without the last reference", "control_fails": not same(c5),
                   "control_value": [c5["cells"], c5["right"]]})
    ok4, n4 = check_release_mf([(t, r) for t, _, r in log_rel], Kt, lag)
    ok4c, n4c = check_release_mf([(t, released_mf(t, refs, Kt, 0)) for t, _, _ in log_rel], Kt, lag)
    ok4p, n4p = d2.check_release([(t, p) for t, p, _ in log_rel])
    checks.append({"name": f"V4: nothing shown before its tracks complete (the model: min(m + {lag}, K - 1) <= t; the "
                           "perfect side: m + 50 <= t)", "ok": bool(ok4 and ok4p), "violations": [n4, n4p],
                   "control": "a schedule releasing the model's references at m", "control_fails": not ok4c,
                   "control_value": n4c})
    e10, e01 = rmod["err"] <= 0.10, rmod["err"] <= 0.01
    checks.append({"name": "C: the error video's colours (<= 10 %) equal stage 9's cells right on the model",
                   "ok": bool(np.array_equal(e10, rmod["right"])), "control": "1 % in place of 10 % (D5's 5 % cannot "
                   "fail where every cell is within 5 %, as in the dry room)",
                   "control_fails": not np.array_equal(e01, rmod["right"])})
    from . import ply
    Path(ply_dir).mkdir(parents=True, exist_ok=True)
    files = {}
    pm = d5.fuse_map(perfect, refs, per_ref, truth, fan)
    prev_r = model_of(mfp, refs[:-1], pos, per_ref, truth, fan, judge_all=True)
    prev_p = d5.fuse_map(perfect, refs[:-1], per_ref, truth, fan)
    for which, mp, keep, prev in (("perfect", pm, np.ones(len(pm["Xf"]), bool), prev_p),
                                  ("model", allm, allm["keep"], prev_r),
                                  ("all", allm, np.ones(len(allm["Xf"]), bool), prev_r)):
        X = mp["Xf"][keep]
        colr = d3.scene_rgb(X, mp["dom"][keep], per_ref, rgb, fan)
        ex = {"right": mp["right"][keep].astype(np.uint8),
              "err": np.where(np.isfinite(mp["err"][keep]), mp["err"][keep], -1).astype(np.float32),
              "nref": np.minimum(mp["nref"][keep], 255).astype(np.uint8)}
        if which != "perfect":
            ex["confirmed"] = mp["keep"][keep].astype(np.uint8)
        path = Path(ply_dir) / f"{name}_mf4_{which}.ply"
        size = ply.write_ply(path, X, colr, extras=ex, comments=(
            f"deep-motion MF4 (#46): Moebius Flow (MF1c + MF2) on the L-tour, {len(refs)} references; {which}",
            "world metres, +Z up; right = stage 9's metric" + ("; confirmed = S2's (>= 2 references >= 0.5 m apart)"
                                                               if which != "perfect" else "")))
        back = ply.read_ply(path)
        Xb = np.stack([back["x"], back["y"], back["z"]], 1)
        okp = (len(back) == len(X) and np.array_equal(Xb, X.astype(np.float32))
               and np.array_equal(back["right"].astype(bool), mp["right"][keep]))
        pk = prev["keep"] if which == "model" else np.ones(len(prev["Xf"]), bool)
        ctl = len(back) == int(pk.sum()) and np.array_equal(Xb, prev["Xf"][pk].astype(np.float32))
        checks.append({"name": f"P1 {which}: the file read back holds exactly its map", "ok": bool(okp),
                       "control": "the map without the last reference", "control_fails": not ctl})
        files[which] = {"path": str(path), "points": int(len(X)), "mb": round(size / 1e6, 2)}
    mm = d5.sel(model_of(mirrored, refs, pos, per_ref, truth, fan, judge_all=False))
    nm, rmm = len(mm["Xf"]), float(mm["right"].mean()) if len(mm["Xf"]) else None
    checks.append({"name": f"the standard control: MF2 with the mirrored path's poses must not give a usable model "
                           f"(>= {sd.GATE_MIN_CELLS:,} cells at >= {sd.GATE_RIGHT:.1%} right)", "ok": None,
                   "control": "MF1c + MF2 with the mirrored path's poses",
                   "control_fails": not (nm >= sd.GATE_MIN_CELLS and rmm is not None and rmm >= sd.GATE_RIGHT),
                   "control_value": [nm, rmm]})
    psi = cf.cell_psi(rmod["Xf"], rmod["dom"], looks128) if len(rmod["Xf"]) else np.zeros(0)
    end = {s_: {"cells": len(shown[s_]["Xf"]),
                "right": float(shown[s_]["right"].mean()) if len(shown[s_]["Xf"]) else None,
                "coverage": hist[-1][1][s_][0] if hist else None,
                "gross": int((~(shown[s_]["err"] <= 0.25)).sum())} for s_ in d2.SIDES}
    end["real"]["gate"] = sd.gate(rmod["right"], psi, mk.SECTORS_B) if len(psi) else None
    end["every fused cell"] = {"cells": len(allm["Xf"]), "right": float(allm["right"].mean()) if len(allm["Xf"]) else None,
                               "confirmed": int(allm["keep"].sum())}
    return {"command": "mf4", "demo": "MF4", "looks": K, "tour_looks": Kt, "references": refs,
            "release_looks": {"model": lag, "perfect": d5.LAG},
            "model": {"seeds": "MF1c (mflow.SETTINGS_C)", "tracker": "MF2 (TRACK, P-D19's sigma^ model)",
                      "confirm": f">= 2 references >= {SPAN} m apart (S2)", "judge": "stage 9's metric"},
            "settings": {"detector": mf.SETTINGS_C, "tracker": s_track}, "counts": counts, "end": end,
            "progress": [(s_, {k: list(v) for k, v in h_.items()}) for s_, h_ in hist],
            "files": files, "frames": {k: e.n for k, e in encs.items()}, "fps": FPS, "checks": checks,
            "seconds": round(time.perf_counter() - t0, 1)}


def dry_tour(cache="runs/stage15-dry/room"):
    """The dry run's tour (Chat sandbox): TourRoom at the dry runs' two noise levels; T, looks128, looks1024, truth at
    the references, the visibility test (the look's range map at the point's pixel), the fan, the references and
    rgb_of (the grey look)."""
    from motion import flow_fixtures as fx
    from . import sensor as sn
    hi = TourRoom(level="1024", cache=cache)
    lo = TourRoom(level="128", cache=cache, shared=hi)
    T = [(None,) + tuple(hi.pose(k)) + (hi.step * k, hi.segment(k)) for k in range(len(hi))]
    refs = d2.tour_references(len(T))
    truth = {j: hi.truth(j) for j in refs}
    fan = sn.SlitFan(width=hi.W)

    vloc, _ = mf.local_dirs(hi.W)
    last = {}

    def vis(k, Pq):
        """Seen in look k: the look's true range at the point's pixel (its range map ray-cast once per look) within 2 %
        of the point's own range (dry run only: a pixel's centre and the point differ by up to half a pixel)."""
        c, R = hi.pose(k)
        if last.get("k") != k:
            rng_map, _, _ = fx._hit(hi.planes, c, (vloc @ np.asarray(R, float).T).reshape(-1, 3))
            last.update(k=k, rng=rng_map.reshape(vloc.shape[:2]))
        v = (Pq - c) @ np.asarray(R, float)
        r = np.linalg.norm(v, axis=-1)
        rc, _ = fan.model().pixel_of(v)
        i = np.rint(rc[:, 0]).astype(np.int64)
        jj = np.rint(rc[:, 1]).astype(np.int64) % hi.W
        ok = (i >= 0) & (i < last["rng"].shape[0])
        out = np.zeros(len(Pq), bool)
        rr = last["rng"][i[ok], jj[ok]]
        out[ok] = np.isfinite(rr) & (np.abs(rr - r[ok]) <= 0.02 * r[ok])
        return out

    rgb_of = lambda j: np.repeat(np.nan_to_num(np.asarray(lo[j][3], float))[..., None], 3, axis=2)
    return T, lo, hi, truth, vis, fan, refs, rgb_of
