"""FBX expression binding for relative shape keys and local facial bones."""
from collections import defaultdict
import numpy as np
from ..face_rig import validate_profile


def rig_names(objects):
    return sorted({key.name for obj in objects if getattr(obj, 'type', 'MESH') == 'MESH'
                   if (shapes := obj.data.shape_keys) is not None and shapes.use_relative
                   for key in shapes.key_blocks[1:]})


def signals(profile, channels, weights):
    output = defaultdict(lambda: np.zeros(len(weights), dtype=float))
    for b in profile['bindings']:
        key = (b['target'], b.get('transform', 'morph'), b.get('axis'))
        output[key] += weights[:, channels.index(b['channel'])] * b['amount']
    if not output:
        raise ValueError('No face channels mapped. Select a morph or a face bone.')
    return output


def bake_custom(arm, objects, path, start, end, profile, protected, report):
    from mathutils import Euler, Quaternion
    from .blender_face import bake_face, read_face_track
    from .blender_bake import curves
    channels, values = read_face_track(path, end - start + 1)
    profile = validate_profile(profile, rig_names(objects), set(arm.pose.bones.keys()) - protected)
    combined = signals(profile, channels, values)
    morphs, targets = {}, set()
    for (name, kind, axis), array in combined.items():
        if kind == 'morph':
            morphs[name] = np.clip(array, 0, 1)
        else:
            targets.add(name)
    if targets:
        animation = arm.animation_data
        bag = curves(animation.action)
        used = {c.data_path for c in bag} | {c.data_path for c in animation.drivers}
        unit = np.abs(arm.matrix_world.to_scale())
        if not np.all(np.isfinite(unit)) or min(unit) < 1e-8:
            raise ValueError('Invalid armature scale for facial bones.')
        def key(data_path, samples):
            for i, vector in enumerate(np.array(samples, dtype='f').T):
                curve = bag.new(data_path, index=i)
                points = curve.keyframe_points
                points.add(len(vector))
                points.foreach_set('co', np.column_stack((np.arange(start, end+1), vector)).astype('f').ravel())
                for p in points:
                    p.interpolation = 'LINEAR'
                curve.update()
        for name in sorted(targets):
            bone = arm.pose.bones[name]
            attrs = ('location', 'rotation_axis_angle', 'rotation_euler', 'rotation_quaternion')
            if any(bone.path_from_id(attr) in used for attr in attrs) or any(
                    not c.mute and c.influence > 0 for c in bone.constraints):
                raise ValueError('Choose an undriven facial bone without existing motion: ' + name)
            def xyz(kind):
                return np.stack([combined[name, kind, a] for a in 'XYZ'], axis=-1)
            if any((name, 'location', a) in combined for a in 'XYZ'):
                key(bone.path_from_id('location'), np.array(bone.location) + xyz('location') / unit)
            if any((name, 'rotation', a) in combined for a in 'XYZ'):
                neutral = bone.matrix_basis.to_quaternion().normalized()
                bone.rotation_mode = 'QUATERNION'
                seq = []
                for frame in np.deg2rad(xyz('rotation')):
                    q = neutral @ Euler(tuple(frame), 'XYZ').to_quaternion()
                    if seq and q.dot(Quaternion(seq[-1])) < 0:
                        q.negate()
                    seq.append(tuple(q))
                key(bone.path_from_id('rotation_quaternion'), seq)
        report(f'Face: animated {len(targets)} local bones')
    checks = bake_face(objects, path, start, end, report, mapped=morphs, allow_empty=bool(targets))
    return targets, checks

