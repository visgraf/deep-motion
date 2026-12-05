"""MF3 (#43, P-D21, P-D22): depth edges. Chat sandbox tools first.

EdgeRoom: the fixture room (deep/mflow.py RoomLooks, M4's planes) with four textured panels in front of the walls, their
silhouettes inside S2's ray set (psi 15-165 deg) along the line: the step-edge room #43 promised. The fixture room's
one panel (the board) sits in the heading's cone, so MF1 detected no feature within 2 px of its true edges (MF3a's
sandbox). Ray-cast with ss x ss sub-rays per pixel (box filter), so a silhouette's pixels are mixtures, as in a render.

The panels (world: +X right, +Y the line's heading, +Z up; the line runs x = 0, z = 0 from y = -0.55):
    left     x = -1.0, facing the path, y 0.3-1.3, z -0.8-0.5      against the left wall (x = -2.0)
    right    x = +1.2, facing the path, y -0.8-0.2, z -0.6-0.6     against the right wall (x = +2.5)
    front    y = +1.6, facing the start, x 0.6-1.6, z -1.0-0.0     against the front wall (y = +4.0)
    table    z = -0.6, facing up, x -1.6 to -0.4, y -1.5 to -0.5   against the floor (z = -1.6)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import mflow as mf

PANELS = (  # label, p0, n, t1, bounds (along t1, along t2 = n x t1)
    ("left panel", (-1.0, 0.8, -0.15), (1, 0, 0), (0, 1, 0), (-0.5, 0.5, -0.65, 0.65)),
    ("right panel", (1.2, -0.3, 0.0), (-1, 0, 0), (0, 1, 0), (-0.5, 0.5, -0.6, 0.6)),
    ("front panel", (1.1, 1.6, -0.5), (0, -1, 0), (1, 0, 0), (-0.5, 0.5, -0.5, 0.5)),
    ("table", (-1.0, -1.0, -0.6), (0, 0, 1), (1, 0, 0), (-0.6, 0.6, -0.5, 0.5)),
)


def panels(f_hi, seed=0):
    from motion import flow_fixtures as fx
    return [fx._plane(p0, n, t1, fx._texture_noise(seed + 40 + i, f_hi=f_hi), label, bounds=b)
            for i, (label, p0, n, t1, b) in enumerate(PANELS)]


class EdgeRoom(mf.RoomLooks):
    """The step-edge room: RoomLooks's planes plus PANELS, the same poses, noise and caching (key edges_fhi*_ss*)."""

    def __init__(self, kind="line", K=170, cache=None, level="1024", f_hi=30.0, ss=4, shared=None, **kw):
        super().__init__(kind=kind, K=K, cache=None, level=level, shared=shared, f_hi=f_hi, ss=ss, **kw)
        if shared is None:
            self.planes = list(self.planes) + panels(f_hi, self.seed)
        self.cache = Path(cache) / f"edges_fhi{f_hi:g}_ss{ss}" if cache else None


FLAT_ALBEDO = (0.80, 0.22, 0.78, 0.25)    # the panels' mean albedo in FlatPanelRoom (PANELS' order); the walls' is 0.5


def flat_panels(amp, f_hi, seed=0):
    """PANELS with a flat albedo (FLAT_ALBEDO) plus `amp` times the walls' texture deviation (amp 0: uniform)."""
    from motion import flow_fixtures as fx

    def flat(a0, tex):
        return lambda s, t: a0 + amp * (tex(s, t) - 0.5)
    return [fx._plane(p0, n, t1, flat(a0, fx._texture_noise(seed + 40 + i, f_hi=f_hi)), label, bounds=b)
            for i, ((label, p0, n, t1, b), a0) in enumerate(zip(PANELS, FLAT_ALBEDO))]


class FlatPanelRoom(mf.RoomLooks):
    """P-D24's sandbox (#43): EdgeRoom's panels made nearly flat (FLAT_ALBEDO, texture deviation x amp) against the
    textured walls, so that, as in the Classroom, MF1's features gather at the panels' outlines rather than spreading
    over textured noise. The same poses, noise and caching (key flat{amp}_fhi*_ss*)."""

    def __init__(self, kind="line", K=170, cache=None, level="1024", f_hi=30.0, ss=4, amp=0.1, shared=None, **kw):
        super().__init__(kind=kind, K=K, cache=None, level=level, shared=shared, f_hi=f_hi, ss=ss, **kw)
        if shared is None:
            self.planes = list(self.planes) + flat_panels(amp, f_hi, self.seed)
        self.amp = amp
        self.cache = Path(cache) / f"flat{amp:g}_fhi{f_hi:g}_ss{ss}" if cache else None


FLAT_WALLS = {"floor": 0.35, "ceiling": 0.70, "left": 0.60, "right": 0.40, "front": 0.55, "back": 0.45}


class FlatWallRoom(mf.RoomLooks):
    """P-D24's second sandbox (#43): EdgeRoom's textured panels (and the board) in front of near-flat walls (FLAT_WALLS'
    albedo plus the walls' texture deviation x amp), the inverse of FlatPanelRoom. FlatPanelRoom put the texture behind
    the outlines, and the panels' edge pixels read the walls' depth (too far: flat_sandbox.txt); R3 reads its edges too
    near. Here the texture is in front, as in the Classroom (furniture before plain walls). Cache key flatwalls{amp}_*."""

    def __init__(self, kind="line", K=170, cache=None, level="1024", f_hi=30.0, ss=4, amp=0.1, shared=None, **kw):
        super().__init__(kind=kind, K=K, cache=None, level=level, shared=shared, f_hi=f_hi, ss=ss, **kw)
        if shared is None:
            def flat(a0, tex):
                return lambda s, t: a0 + amp * (tex(s, t) - 0.5)
            walls = [dict(p, tex=flat(FLAT_WALLS[p["label"]], p["tex"])) if p["label"] in FLAT_WALLS else p
                     for p in self.planes]
            self.planes = walls + panels(f_hi, self.seed)
        self.amp = amp
        self.cache = Path(cache) / f"flatwalls{amp:g}_fhi{f_hi:g}_ss{ss}" if cache else None


NB8 = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))


def jump_pixels(rng, ratio=None):
    """The true depth edge: pixels whose range differs from an adjacent pixel's (8-neighbourhood) by more than the
    ratio (mt.EDGE_RATIO, 1.10), on either side of the jump. Unlike a ratio over a (2r+1)^2 window (t0_cause.py's
    edge_within, MF3a's tables), a smooth surface seen at a grazing angle does not trip it."""
    ratio = mf.mt.EDGE_RATIO if ratio is None else ratio
    out = np.zeros(rng.shape, bool)
    for dr, dc in NB8:
        sh = mf._shift(rng, dr, dc)
        with np.errstate(invalid="ignore", divide="ignore"):
            out |= (np.fmax(rng, sh) / np.fmin(rng, sh)) > ratio
    return out


def edge_distance(rng, rmax=12, ratio=None):
    """Each pixel's Chebyshev distance (px) to the nearest jump pixel (jump_pixels), 0 on one; rmax + 1 beyond rmax."""
    J = jump_pixels(rng, ratio)
    out = np.where(J, 0, rmax + 1)
    grown = J.astype(np.float64)
    for r in range(1, rmax + 1):
        grown = mf._maxf(grown, 1)
        out = np.where((out > rmax) & (grown > 0), r, out)
    return out
