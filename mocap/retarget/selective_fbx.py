"""Private Blender 4.5 adapter; retain native rest data and body-only animation.

Blender's All Bones switch controls key retention, not which bones are sampled.
Use scoped, shape-checked adapters for animation sampling and static bone defaults.
The installed Blender exporter remains unmodified and owns FBX transforms/writing.
Runtime-derived functions retain Blender's GPL license, not the app MIT grant.
"""
import contextlib, inspect, hashlib
from io_scene_fbx import export_fbx_bin


def body_dependencies(kind, arm):
    # PMX deformation helpers transfer the same body motion into weighted skin.
    # They are anatomical helpers, not skirt/hair/ornament animation. Omitting
    # them breaks skin when FBX drops Blender constraints.
    if kind != 'pmx':
        return set()
    stems = ('足D', 'ひざD', '足首D', '足首補助', 'ひざ補助',
             '肩補助', '手首補助', 'ひじ補助', '腕補助', '胸補助')
    return {stem+side for stem in stems for side in ('.L', '.R')
            if stem+side in arm.data.bones}


@contextlib.contextmanager
def body_only_sampler(arm, names, *, refine=None, props=()):
    original = export_fbx_bin.fbx_animations_do
    original_objects = export_fbx_bin.fbx_data_object_elements
    original_bind = export_fbx_bin.fbx_data_bindpose_element

    def bind_pose(root, me_obj, me, scene_data, arm_obj=None, *args, **kwargs):
        # Blender 4.5 writes a mesh-only BindPose for shape keys, then a
        # complete one for the skin. Maya 2022 tries to bind that mesh twice.
        # Keep the native skin pose and all poses of unskinned shapes.
        if arm_obj is None and me in scene_data.data_deformers_shape:
            for skins in scene_data.data_deformers_skin.values():
                if me in skins and skins[me][1] == me_obj:
                    return
        return original_bind(root, me_obj, me, scene_data, arm_obj, *args, **kwargs)

    source = inspect.getsource(original)
    marker = '    for ob_obj in objects:\n        if ob_obj.parented_to_armature:'
    assert source.count(marker) == 1, 'Unsupported Blender FBX sampler; review adapter'
    modified = source.replace(marker,
        '    for ob_obj in objects:\n'
        '        if not _body_export_allowed(ob_obj):\n'
        '            continue\n'
        '        if ob_obj.parented_to_armature:')
    # Match the previous per-action exporter: take time starts at zero, so
    # Blender's ordinary +1 import offset places the first sample on frame 1.
    modified = modified.replace('    bake_step = scene_data.settings.bake_anim_step',
        '    start_zero = True\n    bake_step = scene_data.settings.bake_anim_step', 1)
    sampled = set()
    def allowed(ob):
        if props and ob.is_object and ob.bdata in props:
            return True
        keep = ob.is_bone and ob.bdata.id_data == arm.data and ob.bdata.name in names
        if keep: sampled.add(ob.bdata.name)
        return keep
    scope = dict(original.__globals__, _body_export_allowed=allowed)
    if refine is not None:
        # Sample only once. The exporter has already populated the regular
        # location, XYZ degree rotation and scale arrays. Additional rotation
        # keys have independent times, leaving facial curves untouched.
        marker = '    # Set shape key curves.'
        assert modified.count(marker) == 1, 'Unsupported Blender FBX curve layout'
        modified = modified.replace(marker,
            '    _refine_grip(animdata_ob, per_ob_values, real_currframes)\n'+marker)
        def append_rotations(channels, samples, times):
            import numpy as np
            # Bone names are strings. None denotes the primary rigid prop,
            # integer indices identify independently animated accessories.
            nodes = {(ob.bdata.name if ob.is_bone else props.index(ob.bdata) or None): (node, values.T)
                     for (ob, node), values in zip(channels.items(), samples)}
            for name, (frames, angles, *location) in refine({k: v for k, (_, v) in nodes.items()}).items():
                node, original = nodes[name]
                extra = np.rint(np.interp(frames, np.arange(len(times)), times)).astype(np.int64)
                stamps = np.concatenate((times, extra))
                order = stamps.argsort()
                degrees = np.concatenate((original[:, 3:6], angles))
                node[1].set_keyframes(stamps[order], degrees[order].T)
                if location:
                    # An item joint must also cancel its moving parent's arc.
                    points = np.concatenate((original[:, :3], location[0]))
                    node[0].set_keyframes(stamps[order], points[order].T)
        scope['_refine_grip'] = append_rotations
    exec(compile(modified, '<private-body-only-fbx-sampler>', 'exec'), scope)
    # FBX Model defaults are also the skeleton's rest pose when there is no
    # skinned mesh/BindPose. Blender's exporter otherwise writes the currently
    # evaluated pose here, so skeleton-only exports import frame 1 as their rest.
    # Use Bone.matrix_local for static bone defaults only. Animation sampling and
    # the exporter's native skin bind matrices continue to use their own paths.
    object_source = inspect.getsource(original_objects)
    object_marker = 'loc, rot, scale, matrix, matrix_rot = ob_obj.fbx_object_tx(scene_data)'
    assert object_source.count(object_marker) == 1, 'Unsupported Blender FBX object writer; review adapter'
    object_modified = object_source.replace(object_marker,
        'loc, rot, scale, matrix, matrix_rot = ob_obj.fbx_object_tx(scene_data, rest=ob_obj.is_bone)')
    object_scope = dict(original_objects.__globals__)
    exec(compile(object_modified, '<private-rest-bone-fbx-writer>', 'exec'), object_scope)
    export_fbx_bin.fbx_animations_do = scope['fbx_animations_do']
    export_fbx_bin.fbx_data_object_elements = object_scope['fbx_data_object_elements']
    export_fbx_bin.fbx_data_bindpose_element = bind_pose
    receipt = dict(upstream_sampler_sha256=hashlib.sha256(source.encode()).hexdigest(),
                   upstream_object_writer_sha256=hashlib.sha256(object_source.encode()).hexdigest(), sampled=sampled)
    try:
        yield receipt
    finally:
        export_fbx_bin.fbx_animations_do = original
        export_fbx_bin.fbx_data_object_elements = original_objects
        export_fbx_bin.fbx_data_bindpose_element = original_bind
