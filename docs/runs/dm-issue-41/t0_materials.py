"""#41: the materials of the surfaces with the most misses in T0 on R3 (Code; read-only, run in Blender):
    blender -b scenes/classroom/classroom_eye.blend --python-exit-code 1 -P docs/runs/dm-issue-41/t0_materials.py
Prints one JSON line per surface after 'MAT ': its material, the BSDFs and their roughness, the mix factor and the two
shaders it mixes ((1 - fac) x the first + fac x the second), the bump strength, the image textures."""
import json

import bpy

SURFACES = ("sol", "beams", "wall.008", "ceilingAirVent.003", "woodBase", "blackBoard", "pipe", "wall.005")

for name in SURFACES:
    ob = bpy.data.objects.get(name)
    if ob is None:
        print("MAT " + json.dumps({"object": name, "found": False}))
        continue
    if not ob.material_slots:
        print("MAT " + json.dumps({"object": name, "found": True, "material": None, "type": ob.type}))
    for slot in ob.material_slots:
        mat = slot.material
        out = {"object": name, "material": mat.name if mat else None, "bsdfs": [], "mix_fac": None, "bump": None,
               "textures": []}
        if mat is not None and mat.use_nodes:
            for nd in mat.node_tree.nodes:
                if nd.type.startswith("BSDF_"):
                    rough = nd.inputs.get("Roughness")
                    out["bsdfs"].append({"type": nd.type, "roughness": None if rough is None else
                                         ("linked" if rough.is_linked else round(float(rough.default_value), 3))})
                elif nd.type == "MIX_SHADER":
                    fac = nd.inputs[0]
                    out["mix_fac"] = "linked" if fac.is_linked else round(float(fac.default_value), 3)
                    # the mix is (1 - fac) x its first shader + fac x its second
                    out["mix_shaders"] = [[lk.from_node.type for lk in nd.inputs[i].links] for i in (1, 2)]
                elif nd.type == "BUMP":
                    out["bump"] = round(float(nd.inputs["Strength"].default_value), 3)
                elif nd.type == "TEX_IMAGE" and nd.image is not None:
                    out["textures"].append(nd.image.name)
        print("MAT " + json.dumps(out))
