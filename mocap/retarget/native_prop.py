"""Authored grip frames on a prop already skinned in an FBX character."""
import numpy as np
from .full_body_ik import _basis


def has_skin(arm, root, objects):
    branch = {root, *(b.name for b in arm.data.bones[root].children_recursive)}
    for obj in objects:
        if obj.type!='MESH' or not any(m.type=='ARMATURE' and m.object==arm for m in obj.modifiers):
            continue
        indices = {g.index for g in obj.vertex_groups if g.name in branch}
        if indices and any(g.group in indices and g.weight>0 for v in obj.data.vertices for g in v.groups):
            return True
    return False


def config(arm, mapping, index, convert):
    def rest(name):
        world = convert @ np.asarray(arm.matrix_world @ arm.data.bones[name].matrix_local)
        world[:3,:3] = _basis(world[:3,:3])
        return world
    name = mapping['PropRoot']
    root = rest(name)
    return dict(index=index[name], name=name, sockets={
        side+'Hand':np.linalg.solve(root,rest(mapping['PropGrip'+side])).tolist()
        for side in ('Left','Right') if 'PropGrip'+side in mapping})


def new_item(anchors):
    sockets = anchors['native_prop']['sockets']
    lead = 'right' if 'RightHand' in sockets else 'left'
    return dict(kind='staff', motion='follow', diameter_mm=32., length_cm=60., spacing_cm=16.,
                angles=[0.]*3, offset_cm=[0.]*3, keys=[[0,lead]], joint_sockets=sockets)


def validate_sockets(prop):
    sockets = prop['joint_sockets']
    if (not isinstance(sockets,dict) or not sockets or set(sockets)-{'LeftHand','RightHand'}
            or prop['kind']!='staff' or prop['motion']!='follow'
            or {'custom','track','bow','reload','model_angles','placement','drop_frame'}.intersection(prop)):
        raise ValueError('Invalid native prop settings.')
    for value in sockets.values():
        m = np.asarray(value,dtype=float)
        if (m.shape!=(4,4) or not np.isfinite(m).all() or np.max(np.abs(m[:3,3]))>10.
                or not np.allclose(m[3],[0,0,0,1]) or not np.allclose(m[:3,:3].T@m[:3,:3],np.eye(3))
                or not np.isclose(np.linalg.det(m[:3,:3]),1.)):
            raise ValueError('A grip bone needs an invertible, rigid local pose.')
    for _,mode in prop['keys']:
        hands = ('LeftHand','RightHand') if mode.startswith('both') else (
            'RightHand' if mode=='right' else 'LeftHand',)
        if any(hand not in sockets for hand in hands):
            raise ValueError('No grip bone mapped for the selected hand.')


def binding(anchors, prop):
    native = anchors.get('native_prop')
    if (not isinstance(native,dict) or type(native.get('index')) is not int
            or not 0<=native['index']<len(anchors['names'])
            or anchors['names'][native['index']]!=native.get('name') or native.get('sockets')!=prop['joint_sockets']):
        raise ValueError('This take has no matching prop bone. Map the prop and retarget again.')
    return native


def preview(posed, frame, anchors, prop):
    from .prop_motion import transform
    index = binding(anchors,prop)['index']
    bind = anchors['bind'][index]
    desired = transform(posed,frame,anchors,prop)
    desired[:3,:3] = desired[:3,:3] @ (_basis(bind[:3,:3]).T @ bind[:3,:3])
    posed[index] = desired @ np.linalg.inv(bind)


def bake(arm, anchors, motion):
    import bpy
    from mathutils import Matrix
    from .mapping import A
    from .blender_bake import key_values
    native = anchors['native_prop']
    bone = arm.pose.bones[native['name']]
    if bone.constraints or bone.bone.use_connect:
        raise ValueError('The prop root must be an unconnected bone without constraints.')
    scene = bpy.context.scene
    bind = anchors['bind'][native['index'],:3,:3]
    scale = _basis(bind).T @ bind
    bone.rotation_mode = 'QUATERNION'
    location,rotation = [],[]
    for i,world in enumerate(motion):
        scene.frame_set(i+1)
        desired = world.copy()
        desired[:3,:3] = desired[:3,:3] @ scale
        desired[:3,:] = A @ desired[:3,:]
        bone.matrix = arm.matrix_world.inverted() @ Matrix(desired.tolist())
        location.append(tuple(bone.location))
        q = bone.rotation_quaternion.normalized()
        if rotation and np.dot(rotation[-1],q)<0:
            q.negate()
        rotation.append(tuple(q))
    for channel,values in [('location',location),('rotation_quaternion',rotation)]:
        path = bone.path_from_id(channel)
        arm.keyframe_insert(data_path=path,frame=1.)
        key_values(arm,path,np.asarray(values))
    scene.frame_set(1)
    return bone.name
