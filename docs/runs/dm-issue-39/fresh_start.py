"""#39, Code: the fresh validation path's start (turn90_right in the Classroom), chosen before any of its data.

The constraints, declared on #39:
  (a) every look at least 0.25 m from any surface (the preflight's min_clearance_m), the head at 1.6 m;
  (b) every reference at least 1.0 m from every R3 reference (straight_long at 0.897,-1.541,90 and turn90 at
      0.897,0.459,90; references every 10 looks from look 50, assess.references);
  (c) in a part of the Classroom R3 does not walk.
Code's reading of (c), added before any data: the path is walked, so the body's column under every look is clear too,
(w) at least 0.25 m from any surface at 0.3, 0.8 and 1.2 m as well as at the head's 1.6 m. Without it, 5,006 of the
12,593 starts meet (a) and (b), most of them over the desks (the head at 1.6 m clears a desk top by about 0.8 m).
The method is #7's (docs/runs/dm-issue-7/code/classroom/clearance.py: the nearest point on any evaluated mesh, BVH,
world space), on one BVH of every rendered mesh, with one addition: a point inside closed furniture can be far from
every surface, so a head whose first hits straight up and straight down are both back-faces is "inside" and rejected.

    blender -b scenes/classroom/classroom_eye.blend --python-exit-code 1 -P docs/runs/dm-issue-39/fresh_start.py -- \
        grid runs/r4-start/field.npz                                         # Blender: the clearance at 1.6 m, 2 cm
    .venv/bin/python docs/runs/dm-issue-39/fresh_start.py search runs/r4-start/field.npz docs/runs/dm-issue-39/fresh_start.json
    blender -b scenes/classroom/classroom_eye.blend --python-exit-code 1 -P docs/runs/dm-issue-39/fresh_start.py -- \
        verify docs/runs/dm-issue-39/fresh_start.json                        # Blender: exact, at every look
    .venv/bin/python docs/runs/dm-issue-39/fresh_start.py plot runs/r4-start/field.npz docs/runs/dm-issue-39/fresh_start.json \
        docs/runs/dm-issue-39/fresh_start_plan.png

The search: every start on a 10 cm grid over the room, at the four headings 0/90/180/270 deg. Each look's clearance is
the grid's at the nearest node less half the node's diagonal (the distance is 1-Lipschitz, so this is a lower bound).
Among the starts that meet (a), (b) and (w) with no look inside, the one with the largest minimum clearance over the
column (every look, the four heights) is chosen (ties: the largest minimum distance to R3's references). The exact check
then measures it at every look and height. As it turned out, the column's minimum is the floor's 0.30 m (at 0.3 m) for
every walkable start near the top, so the choice fell to the tie-break: the farthest from R3's references.
"""
import json
import sys
from pathlib import Path

H_HEAD = 1.6
HEIGHTS = (0.3, 0.8, 1.2, 1.6)                     # the column (w); the last is the head
CLEAR_MIN, R3_SEP = 0.25, 1.0
GRID = 0.02
X0, X1, Y0, Y1 = -2.44, 3.76, -4.59, 3.14          # inside the walls (#7's AABBs: x -2.45 .. 3.78, y -4.6 .. 3.15)
R3 = {"straight_long": ((0.897, -1.541), 90.0), "turn90": ((0.897, 0.459), 90.0)}
PATH = "turn90_right"


# ----------------------------------------------------------------------------------------------------- Blender side
def _bvh():
    import bpy
    from mathutils.bvhtree import BVHTree
    dg = bpy.context.evaluated_depsgraph_get()
    verts, polys, owner, n = [], [], [], 0
    for inst in dg.object_instances:
        ob = inst.object
        if ob.type != "MESH" or ob.original.hide_render:
            continue
        me = ob.to_mesh()
        if me is None or not len(me.polygons):
            ob.to_mesh_clear()
            continue
        M = inst.matrix_world.copy()
        verts.extend(M @ v.co for v in me.vertices)
        for p in me.polygons:
            polys.append(tuple(n + i for i in p.vertices))
            owner.append(ob.name)
        n += len(me.vertices)
        ob.to_mesh_clear()
    return BVHTree.FromPolygons(verts, polys), owner


def _probe(tree, owner, p):
    """(nearest distance, nearest object, inside) at point p."""
    from mathutils import Vector
    q = Vector(p)
    loc, _nrm, idx, d = tree.find_nearest(q)
    back = 0
    for dz in (1.0, -1.0):
        v = Vector((0.0, 0.0, dz))
        hit = tree.ray_cast(q, v)
        if hit[0] is not None and hit[1].dot(v) > 0:
            back += 1
    return (d if d is not None else float("inf")), (owner[idx] if idx is not None else None), back == 2


def blender_grid(out):
    import numpy as np
    tree, owner = _bvh()
    xs = np.arange(X0, X1 + 1e-9, GRID)
    ys = np.arange(Y0, Y1 + 1e-9, GRID)
    D = np.zeros((len(HEIGHTS), len(ys), len(xs)), np.float32)
    IN = np.zeros((len(HEIGHTS), len(ys), len(xs)), bool)
    for m, z in enumerate(HEIGHTS):
        for i, y in enumerate(ys):
            for k, x in enumerate(xs):
                d, _, inside = _probe(tree, owner, (x, y, z))
                D[m, i, k], IN[m, i, k] = d, inside
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, xs=xs, ys=ys, heights=np.array(HEIGHTS), clearance=D, inside=IN, polygons=len(owner))
    for m, z in enumerate(HEIGHTS):
        print(f"[fresh_start] grid {len(xs)} x {len(ys)} at {z} m: clearance median {np.median(D[m]):.3f} m, "
              f"inside {int(IN[m].sum())} nodes", flush=True)
    print(f"[fresh_start] {len(owner)} polygons", flush=True)


def blender_verify(rec_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    rec = json.loads(Path(rec_path).read_text())
    tree, owner = _bvh()
    for cand in [rec["chosen"]] + rec.get("runners_up", []):
        ex = {}
        for z in HEIGHTS:
            best, n_in = None, 0
            for s, c in zip(cand["s"], cand["c"]):
                d, who, inside = _probe(tree, owner, (c[0], c[1], z))
                n_in += inside
                if best is None or d < best[0]:
                    best = (d, s, who)
            ex[str(z)] = {"min_clearance_m": best[0], "at_s_m": best[1], "nearest_object": best[2], "looks_inside": n_in}
            print(f"[fresh_start] exact: start {cand['start']} at {z} m: min clearance {best[0]:.3f} m at s = "
                  f"{best[1]:.2f} m ({best[2]}), looks inside {n_in}", flush=True)
        cand["exact"] = {"by_height": ex, "min_clearance_m": ex[str(H_HEAD)]["min_clearance_m"],
                         "column_min_clearance_m": min(v["min_clearance_m"] for v in ex.values()),
                         "ok": all(v["min_clearance_m"] >= CLEAR_MIN and v["looks_inside"] == 0 for v in ex.values())}
    Path(rec_path).write_text(json.dumps(rec, indent=1))


# -------------------------------------------------------------------------------------------------------- host side
def _canonical():
    """turn90_right's looks from (0, 0) heading 0 deg (+X): s, the head centres (x, y), the references' indices."""
    import numpy as np
    from deep import assess as asx, fusion
    ps = fusion.path_poses(kind=PATH, step=0.01, start={"p0": (0.0, 0.0), "heading_deg": 0.0, "h": H_HEAD})
    s = np.array([p[0] for p in ps])
    c = np.array([np.asarray(p[1])[:2] for p in ps])
    return s, c, asx.references(len(ps))


def _place(c, p0, hd):
    import numpy as np
    a = np.radians(hd)
    Rm = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return c @ Rm.T + np.asarray(p0)


def r3_refs():
    import numpy as np
    from deep import assess as asx, fusion
    out = []
    for kind, (p0, hd) in R3.items():
        ps = fusion.path_poses(kind=kind, step=0.01, start={"p0": p0, "heading_deg": hd, "h": H_HEAD})
        out += [np.asarray(ps[j][1])[:2] for j in asx.references(len(ps))]
    return np.array(out)


def host_search(field, out):
    import numpy as np
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    F = np.load(field)
    xs, ys, D, IN = F["xs"], F["ys"], F["clearance"], F["inside"]
    s, c0, refs = _canonical()
    R3r = r3_refs()
    slack = GRID * np.sqrt(2) / 2
    cands = []
    for hd in (0.0, 90.0, 180.0, 270.0):
        for x in np.arange(-2.4, 3.71, 0.1):
            for y in np.arange(-4.5, 3.11, 0.1):
                c = _place(c0, (x, y), hd)
                ix = np.rint((c[:, 0] - xs[0]) / GRID).astype(int)
                iy = np.rint((c[:, 1] - ys[0]) / GRID).astype(int)
                if ix.min() < 0 or iy.min() < 0 or ix.max() >= len(xs) or iy.max() >= len(ys):
                    continue
                clear = D[:, iy, ix] - slack                     # (heights, looks)
                inside = int(IN[:, iy, ix].sum())
                sep = float(np.min(np.linalg.norm(c[refs][:, None, :] - R3r[None], axis=-1)))
                cands.append({"start": [round(float(x), 2), round(float(y), 2), hd],
                              "min_clearance_grid_m": float(clear[-1].min()), "column_min_clearance_grid_m": float(clear.min()),
                              "looks_inside_grid": inside, "min_sep_to_r3_refs_m": sep})
    ab = [k for k in cands if k["min_clearance_grid_m"] >= CLEAR_MIN and k["min_sep_to_r3_refs_m"] >= R3_SEP]
    ok = [k for k in ab if k["column_min_clearance_grid_m"] >= CLEAR_MIN and k["looks_inside_grid"] == 0]
    ok.sort(key=lambda k: (-round(k["column_min_clearance_grid_m"], 3), -k["min_sep_to_r3_refs_m"]))

    def full(k):
        x, y, hd = k["start"]
        c = _place(c0, (x, y), hd)
        return {**k, "s": [float(v) for v in s], "c": [[float(a), float(b), H_HEAD] for a, b in c],
                "references": refs, "end": [float(c[-1, 0]), float(c[-1, 1])]}

    rec = {"path": PATH, "constraints": {"min_clearance_m": CLEAR_MIN, "min_sep_to_r3_refs_m": R3_SEP, "h": H_HEAD,
                                         "column_heights_m": HEIGHTS},
           "r3_starts": R3, "grid_m": GRID, "candidates_searched": len(cands), "candidates_meeting_a_b": len(ab),
           "candidates_ok": len(ok),
           "chosen": full(ok[0]) if ok else None, "runners_up": [full(k) for k in ok[1:4]],
           "ok_by_heading": {str(h): sum(1 for k in ok if k["start"][2] == h) for h in (0.0, 90.0, 180.0, 270.0)}}
    Path(out).write_text(json.dumps(rec, indent=1))
    print(f"[fresh_start] {len(cands)} starts searched, {len(ab)} meet (a) and (b), {len(ok)} also (w); by heading "
          f"{rec['ok_by_heading']}")
    for k in ok[:12]:
        print(f"  {k['start']}: column clearance >= {k['column_min_clearance_grid_m']:.3f} m (head "
              f"{k['min_clearance_grid_m']:.3f} m), sep to R3 refs {k['min_sep_to_r3_refs_m']:.2f} m")


def host_plot(field, rec_path, png):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from deep import assess as asx, fusion
    F = np.load(field)
    rec = json.loads(Path(rec_path).read_text())
    fig, ax = plt.subplots(figsize=(6.6, 7.6), constrained_layout=True)
    Dc = np.where(F["inside"], 0.0, F["clearance"]).min(axis=0)          # the column (w)
    Dh = np.where(F["inside"][-1], 0.0, F["clearance"][-1])               # the head (a)
    show = np.where(Dc >= CLEAR_MIN, Dh, np.nan)
    ext = (F["xs"][0], F["xs"][-1], F["ys"][0], F["ys"][-1])
    ax.imshow(np.where(Dc >= CLEAR_MIN, np.nan, 1.0), origin="lower", extent=ext, cmap="Greys", vmin=0, vmax=3.0)
    im = ax.imshow(np.clip(show, 0, 1.5), origin="lower", extent=ext, cmap="Greys_r", vmin=0, vmax=1.5)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.01)
    cb.set_label("clearance at the head, 1.6 m (m), where the column is clear; light grey: not walkable", fontsize=7.5)
    for kind, (p0, hd) in R3.items():
        ps = fusion.path_poses(kind=kind, step=0.01, start={"p0": p0, "heading_deg": hd, "h": H_HEAD})
        c = np.array([np.asarray(p[1])[:2] for p in ps])
        r = asx.references(len(ps))
        ax.plot(c[:, 0], c[:, 1], color="#257de0", lw=2)
        ax.plot(c[r, 0], c[r, 1], "o", color="#257de0", ms=3.5)
    ch = rec["chosen"]
    c = np.array(ch["c"])[:, :2]
    r = ch["references"]
    ax.plot(c[:, 0], c[:, 1], color="#f47230", lw=2)
    ax.plot(c[r, 0], c[r, 1], "o", color="#f47230", ms=3.5)
    ax.plot(c[0, 0], c[0, 1], "s", color="#f47230", ms=5)
    ex = ch.get("exact", {})
    ax.plot([], [], color="#257de0", lw=2, marker="o", ms=3.5, label="R3: straight_long and turn90")
    ax.plot([], [], color="#f47230", lw=2, marker="o", ms=3.5,
            label=f"fresh: {PATH} from {ch['start'][0]}, {ch['start'][1]}, heading {ch['start'][2]:.0f}° (square)\n"
                  f"head clearance {ex.get('min_clearance_m', float('nan')):.2f} m, column "
                  f"{ex.get('column_min_clearance_m', float('nan')):.2f} m; {ch['min_sep_to_r3_refs_m']:.2f} m from R3's references")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), fontsize=7.5, frameon=False, borderaxespad=0.3)
    ax.set_xlabel("x, m")
    ax.set_ylabel("y, m (the board at y = 3.26)")
    fig.savefig(png, dpi=150)


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    {"grid": lambda: blender_grid(argv[1]), "verify": lambda: blender_verify(argv[1]),
     "search": lambda: host_search(argv[1], argv[2]), "plot": lambda: host_plot(argv[1], argv[2], argv[3])}[argv[0]]()
