"""Complete eyelid-only Reallusion look channels on the separate eyeball mesh."""
from ..face_rig import auto_profile, cc_profile_kind
from .custom_face import rig_names


def add_missing_look(arm, objects):
    from mathutils import Quaternion
    names = rig_names(objects)
    if not cc_profile_kind(names):
        return 0
    def leaf(name):
        return name.rsplit(':',1)[-1].split('.',1)[0].casefold()
    meshes = [o for o in objects if leaf(o.name)=='cc_base_eye' and
              any(m.type=='ARMATURE' and m.object==arm for m in o.modifiers)]
    by_name = {}
    for bone in arm.data.bones:
        key = leaf(bone.name)
        by_name[key] = None if key in by_name else bone
    left,right,head,hips = (by_name.get('cc_base_'+n) for n in ('l_eye','r_eye','head','hip'))
    if len(meshes)!=1 or not all((left,right,head,hips)):
        return 0
    obj, = meshes
    shape = obj.data.shape_keys
    if shape is not None and not shape.use_relative:
        return 0
    world = arm.matrix_world
    centers = {'Left':world @ left.head_local,'Right':world @ right.head_local}
    lateral = (centers['Left']-centers['Right']).normalized()
    vertical = world @ head.head_local - world @ hips.head_local
    vertical = (vertical-lateral*vertical.dot(lateral)).normalized()
    forward = lateral.cross(vertical).normalized()
    if min(lateral.length,vertical.length,forward.length)<.9:
        return 0
    groups = {side:obj.vertex_groups.get(bone.name) for side,bone in [('Left',left),('Right',right)]}
    if not all(groups.values()):
        return 0
    # Require rigid, nonoverlapping eyeballs. Do not guess on merged face meshes.
    sides = {group.index:side for side,group in groups.items()}
    verts = {'Left':[], 'Right':[]}
    for v in obj.data.vertices:
        assigned = [(sides[g.group],g.weight) for g in v.groups if g.weight>.001 and g.group in sides]
        if len(assigned)!=1 or assigned[0][1]<.98:
            return 0
        verts[assigned[0][0]].append(v.index)
    if not all(verts.values()):
        return 0
    outer = obj.matrix_world
    inv = outer.inverted_safe()
    from math import radians
    count = 0
    originals = rig_names([obj])
    if any(row['channel'].startswith('eyeLook') and row['target'] in originals
           for row in auto_profile(names)['bindings']):
        # Do not add a competing look rig to a partly or fully authored eye.
        return 0
    for row in auto_profile(names)['bindings']:
        channel,target = row['channel'],row['target']
        if not channel.startswith('eyeLook'):
            continue
        side = 'Left' if channel.endswith('Left') else 'Right'
        direction = channel[7:-len(side)]
        inward = -lateral if side=='Left' else lateral
        vector = {'In':inward,'Out':-inward,'Up':vertical,'Down':-vertical}.get(direction)
        if vector is None:
            continue
        if obj.data.shape_keys is None:
            obj.shape_key_add(name='Basis',from_mix=False)
        basis = obj.data.shape_keys.reference_key
        key = obj.shape_key_add(name=target,from_mix=False)
        turn = Quaternion(forward.cross(vector),radians(15.))
        for i in verts[side]:
            point = outer @ basis.data[i].co
            key.data[i].co = inv @ (centers[side]+turn @ (point-centers[side]))
        count += 1
    return count
