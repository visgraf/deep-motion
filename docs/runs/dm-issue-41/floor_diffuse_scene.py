"""#41, the render test (Luiz, 2026-12-01): a copy of the Classroom with the floor's material (woodFloor) made diffuse,
its glossy share (the Mix Shader's factor: (1 - fac) x Diffuse + fac x Glossy) set from 0.02 to 0; nothing else
changes. Code, run in Blender:
    blender -b scenes/classroom/classroom_eye.blend --python-exit-code 1 -P docs/runs/dm-issue-41/floor_diffuse_scene.py \
        -- --out scenes/classroom/classroom_eye_floor_diffuse.blend
The copy is saved next to the original (its textures' relative paths stay valid). The scene file itself is not touched.
The check: both files are reopened and fingerprinted (every material's node inputs and links, every object's
transform, materials, visibility, the world's nodes, the render settings); exactly one value may differ, woodFloor's
factor, 0.02 -> 0. It fails on any other difference, or on none."""
import hashlib
import json
import sys

import bpy

MATERIAL = "woodFloor"


def args():
    a = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    return a[a.index("--out") + 1]


def _val(v):
    try:
        return [round(float(x), 6) for x in v]
    except TypeError:
        try:
            return round(float(v), 6)
        except (TypeError, ValueError):
            return str(v)


def _nodes(tree, prefix):
    out = {}
    for nd in tree.nodes:
        for i, inp in enumerate(nd.inputs):
            if hasattr(inp, "default_value"):
                out[f"{prefix}|{nd.name}|in{i}:{inp.name}"] = _val(inp.default_value)
        if getattr(nd, "image", None) is not None:
            out[f"{prefix}|{nd.name}|image"] = nd.image.filepath
    out[f"{prefix}|links"] = sorted(f"{lk.from_node.name}.{lk.from_socket.identifier}->{lk.to_node.name}."
                                    f"{lk.to_socket.identifier}" for lk in tree.links)
    return out


def fingerprint():
    fp = {}
    for mat in bpy.data.materials:
        fp[f"mat|{mat.name}|use_nodes"] = mat.use_nodes
        if mat.use_nodes:
            fp.update(_nodes(mat.node_tree, f"mat|{mat.name}"))
    for ob in bpy.data.objects:
        fp[f"ob|{ob.name}|matrix"] = [round(x, 6) for row in ob.matrix_world for x in row]
        fp[f"ob|{ob.name}|materials"] = [s.material.name if s.material else None for s in ob.material_slots]
        fp[f"ob|{ob.name}|hide_render"] = ob.hide_render
        if ob.type == "MESH":
            fp[f"ob|{ob.name}|mesh"] = [ob.data.name, len(ob.data.vertices), len(ob.data.polygons)]
    for w in bpy.data.worlds:
        if w.use_nodes:
            fp.update(_nodes(w.node_tree, f"world|{w.name}"))
    sc = bpy.context.scene
    fp["scene|engine"] = sc.render.engine
    fp["scene|camera"] = sc.camera.name if sc.camera else None
    for k in ("samples", "max_bounces", "diffuse_bounces", "glossy_bounces", "transmission_bounces",
              "sample_clamp_direct", "sample_clamp_indirect", "blur_glossy", "film_exposure"):
        if hasattr(sc.cycles, k):
            fp[f"scene|cycles|{k}"] = _val(getattr(sc.cycles, k))
    return fp


def main():
    out = args()
    src = bpy.data.filepath
    mat = bpy.data.materials[MATERIAL]
    users = sorted(ob.name for ob in bpy.data.objects if any(s.material == mat for s in ob.material_slots))
    mixes = [nd for nd in mat.node_tree.nodes if nd.type == "MIX_SHADER"]
    assert len(mixes) == 1, f"{MATERIAL}: {len(mixes)} Mix Shaders, expected 1"
    mix = mixes[0]
    kinds = [[lk.from_node.type for lk in mix.inputs[i].links] for i in (1, 2)]
    assert kinds == [["BSDF_DIFFUSE"], ["BSDF_GLOSSY"]], f"{MATERIAL}: the mix's shaders are {kinds}"
    assert not mix.inputs[0].is_linked, f"{MATERIAL}: the mix's factor is driven by a link"
    before = float(mix.inputs[0].default_value)
    mix_name, fac_name = mix.name, mix.inputs[0].name     # the node itself is freed when the files are reopened
    mix.inputs[0].default_value = 0.0
    bpy.ops.wm.save_as_mainfile(filepath=out, copy=True, relative_remap=True)
    bpy.ops.wm.open_mainfile(filepath=src)
    fa = fingerprint()
    bpy.ops.wm.open_mainfile(filepath=out)
    fb = fingerprint()
    diff = sorted(k for k in set(fa) | set(fb) if fa.get(k) != fb.get(k))
    expected = [f"mat|{MATERIAL}|{mix_name}|in0:{fac_name}"]
    rec = {"source": src, "copy": out, "material": MATERIAL, "users": users, "mix_node": mix_name,
           "mix_shaders": kinds, "factor_before": round(before, 6), "factor_after": fb.get(expected[0]),
           "fingerprint_keys": len(fa), "fingerprint_sha1": {
               "source": hashlib.sha1(json.dumps(fa, sort_keys=True).encode()).hexdigest(),
               "copy": hashlib.sha1(json.dumps(fb, sort_keys=True).encode()).hexdigest()},
           "differences": {k: [fa.get(k), fb.get(k)] for k in diff}, "check_one_difference": diff == expected}
    print("SCENE " + json.dumps(rec))
    if diff != expected:
        sys.exit(1)


main()
