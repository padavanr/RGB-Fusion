import sys
from pathlib import Path

import bpy

args = sys.argv[sys.argv.index("--") + 1 :]
here = Path(args[0]).resolve()
library = Path(__file__).resolve().parents[1] / "assets/mannequins"
library.mkdir(exist_ok=True)
for name in args[1:]:
    if name not in {"manny", "quinn", "mixamo", "ue4"}:
        raise ValueError(name)
    dest = library / (name + ".fbx")

    if dest.exists():
        raise FileExistsError(dest)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if name == "mixamo":
        bpy.ops.import_scene.gltf(filepath=str(here / "mixamo.glb"))
    else:
        f = (
            here / "CharacterTemplate/UE4_Mannequin.fbx"
            if name == "ue4"
            else here / name / "mannequin.fbx"
        )
        bpy.ops.wm.fbx_import(filepath=str(f))
    (arm,) = [o for o in bpy.context.scene.objects if o.type == "ARMATURE"]
    print(
        "PROFILE",
        name,
        arm.name,
        arm.scale,
        len(arm.data.bones),
        [x.name for x in arm.data.bones if not x.parent],
    )
    for o in bpy.context.scene.objects:
        o.animation_data_clear()
    for p in arm.pose.bones:
        p.matrix_basis.identity()
    bpy.context.view_layer.objects.active = arm
    arm.select_set(True)
    if name != "mixamo" and "root" not in arm.data.bones:
        bpy.ops.object.mode_set(mode="EDIT")
        bones = arm.data.edit_bones
        roots = [x for x in bones if not x.parent]
        r = bones.new("root")
        r.head = (0, 0, 0)
        r.tail = (0, 0.07 / arm.scale[0], 0)
        for other in roots:
            other.parent = r
        bpy.ops.object.mode_set(mode="OBJECT")
    arm.name = "Armature"
    for obj in bpy.context.scene.objects:
        if obj.type == "MESH" and name != "mixamo":
            obj.data.materials.clear()
            mat = bpy.data.materials.new(name + "_shell")
            mat.diffuse_color = {
                "manny": (0.46, 0.59, 0.69, 1),
                "quinn": (0.71, 0.57, 0.46, 1),
                "ue4": (0.68, 0.69, 0.74, 1),
            }[name]
            obj.data.materials.append(mat)
    bpy.context.view_layer.update()
    for o in bpy.context.scene.objects:
        o.select_set(
            o.type == "ARMATURE" or (o.type == "MESH" and len(o.vertex_groups) > 0)
        )
    bpy.ops.export_scene.fbx(
        filepath=str(dest),
        use_selection=True,
        object_types={"ARMATURE", "MESH"},
        add_leaf_bones=False,
        bake_anim=False,
        use_custom_props=True,
        path_mode="COPY",
        embed_textures=True,
    )
