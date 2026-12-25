"""Bake the authored Reallusion CC expression bone offsets into morph geometry.

CC4 FBXs can contain corrective expression shapes without the corresponding
facial-bone motion.  Use the adjacent exporter JSON only for recognizable,
unbaked Standard/Extended CC4 rigs.  Never estimate a jaw angle from skin,
animate the body skeleton, modify the FBX, or replace a missing sidecar.
"""
import json
import math
from pathlib import Path

from ..face_rig import auto_profile, cc_profile_kind
from .custom_face import rig_names

MAX_JSON = 8 * 1024 * 1024
MAX_FACE_VERTICES = 250_000
_CHANNELS = (
    "jawOpen", "jawForward", "jawLeft", "jawRight",
    *(f"eyeLook{direction}{side}" for side in ("Left", "Right")
      for direction in ("Up", "Down", "In", "Out")),
)
_PARTS = {"CC_Base_Body", "CC_Base_Teeth", "CC_Base_Tongue", "CC_Base_Eye"}
_JAW = "CC_Base_JawRoot"
_FACE = "CC_Base_FacialBone"
_EYES = {"Left": "CC_Base_L_Eye", "Right": "CC_Base_R_Eye"}


def _unique_pairs(pairs):
    values = {}
    for key, value in pairs:
        if key in values:
            raise ValueError("Duplicate CC sidecar key")
        values[key] = value
    return values


def _bad_constant(value):
    raise ValueError("Non-finite CC sidecar value")


def _leaf(name):
    """Accept a namespace, but not Blender-generated numeric duplicate suffixes."""
    return name.rsplit(":", 1)[-1]


def _index(values):
    result = {}
    for value in values:
        key = _leaf(value.name)
        if key in result:
            raise ValueError("Ambiguous CC names")
        result[key] = value
    return result


def _numbers(value, count):
    if (not isinstance(value, list) or len(value) != count
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in value)):
        raise ValueError("Invalid CC expression transform")
    return [float(v) for v in value]


def read_expressions(filename, profile_kind, mesh_names, bindings):
    """Return the twelve exact supported authored offsets; no Blender dependency."""
    filename = Path(filename)
    sidecar = filename.with_suffix(".json")
    # Do not scan folders or follow external paths mentioned in the metadata.
    if not sidecar.is_file():
        return None
    if sidecar.is_symlink() or sidecar.resolve().parent != filename.resolve().parent:
        raise ValueError("CC sidecar must accompany the FBX")
    with sidecar.open("rb") as stream:
        raw = stream.read(MAX_JSON + 1)
    if len(raw) > MAX_JSON:
        raise ValueError("CC sidecar too large")
    unit = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_unique_pairs,
                      parse_constant=_bad_constant)
    # The exporter's object name must agree with the actual FBX basename.
    outer = unit[filename.stem]
    entry = outer["Object"][filename.stem]
    mesh_table = entry["Meshes"]
    if (entry["Generation"] != "RL_CC3_Plus"
            or entry["ExpressionSet"] != {"extended": "3", "standard": "4"}[profile_kind]
            or not isinstance(mesh_table, dict)
            or set(mesh_table) != set(mesh_names)):
        raise ValueError("CC sidecar profile or mesh names do not match the FBX")
    expressions = entry["Expression"]
    if not isinstance(expressions, dict):
        raise ValueError("Invalid CC expression table")
    expected = {}
    for channel in _CHANNELS:
        matched = [r["target"] for r in bindings
                   if r["channel"] == channel and r["kind"] == "morph"]
        if len(matched) != 1 or matched[0] not in expressions:
            raise ValueError("CC sidecar lacks an exact supported expression")
        target = matched[0]
        if channel.startswith("jaw"):
            bone_name = _JAW
        else:
            side = "Left" if channel.endswith("Left") else "Right"
            bone_name = _EYES[side]
        record = expressions[target]["Bones"]
        if not isinstance(record, dict) or set(record) != {bone_name}:
            raise ValueError("CC expression has an unsupported bone")
        transform = record[bone_name]
        if not isinstance(transform, dict) or set(transform) != {"Translate", "Rotation"}:
            raise ValueError("Invalid CC expression transform fields")
        delta = _numbers(transform["Translate"], 3)
        quat = _numbers(transform["Rotation"], 4)  # CC/Fbx JSON is x,y,z,w.
        norm = math.sqrt(sum(x * x for x in quat))
        if not 0.999 <= norm <= 1.001:
            raise ValueError("Invalid CC expression quaternion")
        quat = [x / norm for x in quat]
        angle = math.degrees(2 * math.acos(min(1., abs(quat[3]))))
        if channel == "jawOpen":
            # Anatomical direction will be tested against the imported axes too.
            if not (10 <= angle <= 50 and math.sqrt(sum(v*v for v in delta)) < 0.1
                    and quat[2] * quat[3] > 0):
                raise ValueError("Unsupported CC jaw opening")
        elif channel.startswith("jaw"):
            axis = 1 if channel == "jawForward" else 2
            direction = -1 if channel == "jawRight" else 1
            if (angle > 1 or not 0.05 <= direction * delta[axis] <= 2.0
                    or any(abs(v) > 0.10 for j, v in enumerate(delta) if j != axis)):
                raise ValueError("Unsupported CC jaw translation")
        elif not (5 <= angle <= 60 and math.sqrt(sum(v*v for v in delta)) < 0.10):
            raise ValueError("Unsupported CC eye expression")
        expected[channel] = (target, bone_name, delta, quat)
    return expected


def _array(block):
    import numpy as np
    points = np.empty(len(block.data) * 3, np.float32)
    block.data.foreach_get("co", points)
    return points.reshape(-1, 3)


def _vertices(mesh):
    import numpy as np
    points = np.empty(len(mesh.vertices) * 3, np.float32)
    mesh.vertices.foreach_get("co", points)
    return points.reshape(-1, 3)


def _evaluated(obj, depsgraph):
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    try:
        if len(mesh.vertices) != len(obj.data.vertices):
            raise ValueError("CC modifier changes mesh topology")
        return _vertices(mesh)
    finally:
        evaluated.to_mesh_clear()


def _distance(obj, a, b):
    import numpy as np
    # Compare in imported world metres regardless of object/armature units.
    axes = np.array(obj.matrix_world.to_3x3(), np.float64)
    return np.linalg.norm((a.astype(np.float64) - b) @ axes.T, axis=1)


def _basis(obj):
    shapes = obj.data.shape_keys
    return _array(shapes.reference_key) if shapes else _vertices(obj.data)


def _key(obj, name):
    shapes = obj.data.shape_keys
    return shapes.key_blocks.get(name) if shapes else None


def _direction_checks(arm, bones, offsets):
    """Verify local CC axes against anatomy, not screen/world hardcoded XYZ."""
    from mathutils import Quaternion, Vector
    world = arm.matrix_world
    def at(name):
        return world @ bones[name].head_local
    lateral = (at(_EYES["Left"]) - at(_EYES["Right"])).normalized()
    vertical = at("CC_Base_Head") - at("CC_Base_Hip")
    vertical = (vertical - lateral * vertical.dot(lateral)).normalized()
    front = lateral.cross(vertical).normalized()
    if min(lateral.length, vertical.length, front.length) < .99:
        raise ValueError("Degenerate CC anatomy")
    if not .015 < (at(_EYES["Left"]) - at(_EYES["Right"])).length < .20:
        raise ValueError("Unexpected CC model units")
    for channel, (_, name, delta, quat) in offsets.items():
        bone = bones[name]
        axes = (world @ bone.matrix_local).to_3x3()
        parent_axes = (world @ bone.parent.matrix_local).to_3x3().normalized()
        scales = [(axes @ Vector(v)).length for v in ((1,0,0), (0,1,0), (0,0,1))]
        if min(scales) < 1e-8 or max(scales) / min(scales) > 1.001:
            raise ValueError("Non-uniform CC bone scale")
        q = Quaternion((quat[3], *quat[:3]))
        rotate = axes.normalized() @ q.to_matrix() @ axes.normalized().inverted()
        moved = rotate @ front - front
        dv = parent_axes @ Vector(delta)
        if channel == "jawOpen":
            if moved.dot(vertical) >= -.12 or abs(moved.dot(lateral)) > .05:
                raise ValueError("CC jaw rotation axes disagree with anatomy")
        elif channel == "jawForward":
            if dv.normalized().dot(front) < .95:
                raise ValueError("CC jaw translation axes disagree with anatomy")
        elif channel in ("jawLeft", "jawRight"):
            if dv.normalized().dot(lateral if channel == "jawLeft" else -lateral) < .95:
                raise ValueError("CC jaw translation axes disagree with anatomy")
        else:
            side = "Left" if channel.endswith("Left") else "Right"
            inward = -lateral if side == "Left" else lateral
            aim = {"Up": vertical, "Down": -vertical, "In": inward, "Out": -inward}[
                channel[7:-len(side)]]
            if moved.dot(aim) <= .05:
                raise ValueError("CC eye rotation axes disagree with anatomy")


def _prepare(arm, objects, filename):
    # This is intentionally strict. It must not guess on generic facial rigs.
    import bpy
    import numpy as np


    all_names = rig_names(objects)
    profile_kind = cc_profile_kind(all_names)
    if profile_kind not in ("standard", "extended"):
        return "not-cc", None, None
    meshes = _index(o for o in objects if o.type == "MESH")
    if not 0 < sum(len(obj.data.vertices) for obj in meshes.values()) <= MAX_FACE_VERTICES:
        raise ValueError("CC geometry exceeds bounded expression import budget")
    if not _PARTS <= meshes.keys():
        raise ValueError("CC core face meshes missing")
    bones = _index(arm.data.bones)
    if not {_JAW, _FACE, *_EYES.values(), "CC_Base_Head", "CC_Base_Hip",
            "CC_Base_UpperJaw", "CC_Base_Teeth01", "CC_Base_Teeth02",
            "CC_Base_Tongue01", "CC_Base_Tongue02", "CC_Base_Tongue03"} <= bones.keys():
        raise ValueError("CC core facial bones missing")
    relationships = {
        _JAW: _FACE, _EYES["Left"]: _FACE, _EYES["Right"]: _FACE,
        "CC_Base_UpperJaw": _FACE, "CC_Base_Teeth01": "CC_Base_UpperJaw",
        "CC_Base_Teeth02": _JAW, "CC_Base_Tongue01": _JAW,
        "CC_Base_Tongue02": "CC_Base_Tongue01", "CC_Base_Tongue03": "CC_Base_Tongue02",
    }
    if any(bones[a].parent != bones[b] for a, b in relationships.items()):
        raise ValueError("Unexpected CC facial bone hierarchy")
    profile = auto_profile(all_names)
    offsets = read_expressions(filename, profile_kind, meshes.keys(), profile["bindings"])
    if offsets is None:
        return "missing-sidecar", None, None
    _direction_checks(arm, bones, offsets)

    # A merged jaw or already baked rigid teeth/eyeball targets must not receive
    # the original bones again. Only the known raw corrective rig is eligible.
    for channel, (target, _, _, _) in offsets.items():
        rigid = meshes["CC_Base_Teeth" if channel.startswith("jaw") else "CC_Base_Eye"]
        key = _key(rigid, target)
        if key is not None and np.max(_distance(rigid, _array(key), _basis(rigid))) > 0.00002:
            raise ValueError("CC rigid face morph already authored or baked")
    for obj in meshes.values():
        enabled = [m for m in obj.modifiers if m.show_viewport]
        if len(enabled) != 1 or enabled[0].type != "ARMATURE" or enabled[0].object != arm:
            raise ValueError("CC face mesh requires one unchanged armature modifier")
        shape = obj.data.shape_keys
        if shape:
            if not shape.use_relative or shape.animation_data:
                raise ValueError("CC shape keys must be relative and undriven")
            for key in shape.key_blocks:
                if key != shape.reference_key and abs(key.value) > 1e-6:
                    raise ValueError("CC shape keys not neutral")
            for target, _, _, _ in offsets.values():
                key = shape.key_blocks.get(target)
                if key is not None and (key.relative_key != shape.reference_key or key.vertex_group or key.mute):
                    raise ValueError("Unsupported CC expression key setup")
    for pb in arm.pose.bones:
        if not np.allclose(np.array(pb.matrix_basis), np.eye(4), atol=1e-5, rtol=0):
            raise ValueError("CC rig must be in neutral pose")
    # The actual Blender evaluator will be used. Ensure its neutral local
    # coordinates agree with the relative shape basis exactly enough to bake.
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    bases = {o.name: _basis(o) for o in meshes.values()}
    neutral = {o.name: _evaluated(o, depsgraph) for o in meshes.values()}
    if any(np.max(_distance(o, neutral[o.name], bases[o.name])) > .00003
           for o in meshes.values()):
        raise ValueError("CC neutral skin differs from shape basis")
    return "ready", (meshes, bones, offsets, bases, neutral), depsgraph


def bake_cc_expressions(arm, objects, filename):
    """One import-time operation, prior to eye fallback. Returns a small status.

    All supported endpoint geometries are evaluated before modifying a single
    shape. At coefficient 1 each resulting key reproduces CC's authored
    corrective + bone pose within the numerical skinning tolerance. Fractional
    weights use standard linear FBX morph interpolation (not bone animation).
    """
    import bpy
    import numpy as np
    from mathutils import Quaternion, Vector

    try:
        status, data, depsgraph = _prepare(arm, objects, filename)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError, RecursionError, ArithmeticError):
        return {"status": "incompatible-sidecar", "targets": 0, "mesh_keys": 0}
    if status != "ready":
        return {"status": status, "targets": 0, "mesh_keys": 0}
    meshes, bones, offsets, bases, neutral = data
    changed = []
    # All temporary pose/key state must be restored even if evaluation fails.
    saved_modes = {name: arm.pose.bones[bones[name].name].rotation_mode
                   for name in {_JAW, *_EYES.values()}}
    try:
        for channel, (target, name, delta, quat) in offsets.items():
            current = [key for obj in meshes.values() if (key := _key(obj, target)) is not None]
            try:
                for key in current:
                    key.value = 1.0
                bpy.context.view_layer.update()
                pure = {o.name: _evaluated(o, depsgraph) for o in meshes.values()}
                pb = arm.pose.bones[bones[name].name]
                # FBX local rotation is relative to the resting bone. CC
                # Translate is in parent-local centimetres; Blender's pose
                # location is bone-local armature coordinates.
                parent_axes = (arm.matrix_world @ bones[name].parent.matrix_local).to_3x3().normalized()
                local_axes = (arm.matrix_world @ bones[name].matrix_local).to_3x3()
                pb.rotation_mode = "QUATERNION"
                pb.rotation_quaternion = Quaternion((quat[3], *quat[:3]))
                pb.location = local_axes.inverted() @ (parent_axes @ (Vector(delta) * .01))
                bpy.context.view_layer.update()
                for obj in meshes.values():
                    posed = _evaluated(obj, depsgraph)
                    effect = _distance(obj, posed, pure[obj.name])
                    if np.max(effect) <= .000005:
                        continue
                    corrected = bases[obj.name] + (posed - neutral[obj.name])
                    if not np.isfinite(corrected).all():
                        raise ValueError("Invalid evaluated CC vertices")
                    changed.append((obj, target, np.ascontiguousarray(corrected, dtype=np.float32)))
            finally:
                for key in current:
                    key.value = 0.0
                pb = arm.pose.bones[bones[name].name]
                pb.matrix_basis.identity()
                pb.rotation_mode = saved_modes[name]
                bpy.context.view_layer.update()
    except (RuntimeError, ValueError, TypeError, AttributeError, KeyError, IndexError, ArithmeticError):
        return {"status": "incompatible-sidecar", "targets": 0, "mesh_keys": 0}
    if not changed:
        return {"status": "incompatible-sidecar", "targets": 0, "mesh_keys": 0}
    if {target for _, target, _ in changed} != {row[0] for row in offsets.values()}:
        return {"status": "incompatible-sidecar", "targets": 0, "mesh_keys": 0}

    # Commit only the in-memory relative keys, never the artist's source file.
    # Roll back exactly if Blender rejects any requested change.
    undo = []
    try:
        for obj, target, vertices in changed:
            if obj.data.shape_keys is None:
                obj.shape_key_add(name="Basis", from_mix=False)
                undo.append((obj, None, None))
            key = _key(obj, target)
            if key is None:
                key = obj.shape_key_add(name=target, from_mix=False)
                undo.append((obj, key, None))
            else:
                undo.append((obj, key, _array(key)))
            if key.name != target:
                raise ValueError("CC target name collision")
            key.data.foreach_set("co", vertices.ravel())
            key.value = 0.0
            obj.data.update()
        bpy.context.view_layer.update()
    except (RuntimeError, ValueError, TypeError, AttributeError) as error:
        for obj, key, original in reversed(undo):
            if key is None:
                obj.shape_key_clear()
            elif original is None:
                obj.shape_key_remove(key)
            else:
                key.data.foreach_set("co", original.ravel())
            obj.data.update()
        bpy.context.view_layer.update()
        raise RuntimeError("Could not bake CC face expressions") from error
    return {"status": "applied", "targets": len(offsets), "mesh_keys": len(changed)}