"""Stage 16 (#41): MF2, the tracker (P-D14, P-D15). This file starts with the size check that decides T1b's gated model.

P-D15 (Luiz, 2026-12-01, in Chat): T1b gates S2's confirmed model (cells confirmed by references 0.5 m apart, stage 9's
fusion and metric) and reports the track-confirmed model (each feature confirmed by its own track over >= 32 cm). The
confirmed model needs two references to place points in the same 2 cm cell, which MF1b's sparse seeds, chosen at
each reference independently, may rarely do. So before any MF2 data, Code counts the cells MF1b's seeds confirm on R3
and the fresh path:
- the seeds at their own depth (rho^; their 3.6-5.8 % error scatters them across cells: a floor), and
- the seeds' pixels at the true depth (the sampling's ceiling: MF2's refined points lie between the two).
The rule, declared on #41: if the ceiling count reaches SIZE_MIN cells at span 0.5 m on each path (twice S2's
GATE_MIN_CELLS, a margin for the seeds the tracker loses), T1b gates the confirmed model; otherwise it gates the
track-confirmed model, as a declared departure from S2. The truth only places points here, to measure the sampling;
it decides nothing about MF2's results, which do not exist yet.
"""
from __future__ import annotations

import time

import numpy as np

from . import confirm as cf
from . import e2e
from . import mflow as mf
from . import standard as sd
from . import straight as st

SIZE_MIN = 2 * sd.GATE_MIN_CELLS
SECTORS_B = ["15-60", "60-120", "120-165"]          # the sectors of MF1b's ray set (psi 15-165 deg)


def per_ref_entry(c, R, idx):
    """The per-reference record stage 9's metric reads (e2e.cells_right): pose and the truth's index."""
    H, W = idx.shape
    return {"c": np.asarray(c, float), "R": np.asarray(R, float),
            "win": {e2e.HALF: (0.0, np.asarray(c, float), np.asarray(R, float), np.zeros((H, W), np.float32), idx)}}


def seed_rows(hi, lo, truth, refs, s=mf.SETTINGS_B, log=print):
    """MF1b's kept seeds at each reference: rows at their own depth and at the true depth, and per_ref."""
    est, tru, per_ref = {}, {}, {}
    for j in refs:
        _, c, R, I, _ = hi[j]
        c, R = np.asarray(c, float), np.asarray(R, float)
        nz = mf.noise_model(np.asarray(I, float), np.asarray(lo[j][3], float), s)
        o = mf.detect(hi, j, nz, s)
        P, idx = truth[j]
        vloc, _ = mf.local_dirs(idx.shape[1])
        det = o["detected"] & (o["rho"] > 0)
        rows, cols = np.nonzero(det)
        d = vloc[rows, cols] @ R.T
        psi = o["psi"][rows, cols]
        est[j] = {"X": c + d / o["rho"][rows, cols][:, None], "psi": psi}
        k = idx[rows, cols]
        hit = k >= 0
        tru[j] = {"X": P[k[hit]], "psi": psi[hit]}
        per_ref[j] = per_ref_entry(c, R, idx)
        log(f"[stage16-precheck] reference {j}: {len(rows)} seeds")
    return est, tru, per_ref


def size_check(paths, log=print):
    """For each path: the cells MF1b's seeds confirm at S2's spans, at their own depth and at the true depth."""
    out = {}
    for name, (hi, lo, truth, refs, fan) in paths.items():
        t0 = time.perf_counter()
        est, tru, per_ref = seed_rows(hi, lo, truth, refs, log=log)
        pos = cf.positions(hi, refs)
        surf = st.surface_band(per_ref, truth, hi, None)
        res = {}
        for label, row in (("seeds at their depth", est), ("seeds at the true depth", tru)):
            r, _ = cf.models(row, per_ref, truth, fan, surf, None, hi, pos, SECTORS_B)
            res[label] = {"points": r["all"]["points"], "cells": r["all"]["cells"], "right": r["all"]["right"],
                          "spans": {sp: {"cells": e["model"]["cells"], "right": e["model"]["right"]}
                                    for sp, e in r["spans"].items()}}
        ceiling = res["seeds at the true depth"]["spans"]["0.5"]["cells"]
        out[name] = {"references": list(refs), "rows": res, "ceiling_cells_0.5": ceiling,
                     "meets_size_min": bool(ceiling >= SIZE_MIN), "seconds": round(time.perf_counter() - t0, 1)}
        log(f"[stage16-precheck] {name}: ceiling {ceiling} cells at 0.5 m (needs {SIZE_MIN})")
    decision = "confirmed model (S2)" if all(v["meets_size_min"] for v in out.values()) else \
        "track-confirmed model (>= 32 cm; a declared departure)"
    return {"paths": out, "size_min": SIZE_MIN, "decision": decision}
