"""Prop meshes, skinning and baked tracks in the export scene."""
import numpy as np

from .mapping import A
from .prop_mesh import COLORS, FINISH, display_geometry


BOW_JOINTS = ('RGB_Bow_Upper','RGB_Bow_Lower','RGB_Bow_Nock')


def _channels(motion, transform):
    # The character gets placement on its static parent. The unparented prop
    # needs that same placement baked into every animated object key.
    from .full_body_ik import _quat
    paths = np.asarray(motion,dtype=float)
    if transform is not None:
        paths = np.asarray(transform,dtype=float) @ paths
    if paths.ndim!=3 or paths.shape[1:]!=(4,4) or not np.isfinite(paths).all():
        raise ValueError('Invalid prop animation.')
    matrix = A @ paths[:,:3,:3] @ A.T
    scale = np.linalg.norm(matrix,axis=1)
    if (np.any(scale<1.e-9) or not np.allclose(scale,scale[0],rtol=1.e-5,atol=1.e-6)
            or not np.allclose(paths[:,3],[0.,0.,0.,1.])):
        raise ValueError('Invalid prop scale.')
    orientation = matrix/scale[:,None,:]
    if (np.any(np.linalg.det(orientation)<0.) or
            not np.allclose(orientation.swapaxes(1,2) @ orientation,np.eye(3),atol=1.e-5)):
        raise ValueError('Expected rigid prop animation.')
    q = np.array([_quat(m) for m in orientation])
    flips = np.sum(q[1:]*q[:-1],axis=1)<0.
    q[1:] *= np.cumprod(np.where(flips,-1.,1.))[:,None]
    return paths[:,:3,3] @ A.T, q, scale[0]


def _palette(faces, colors):
    """Keep simple face colours exact, bound the number of FBX material slots."""
    paint = colors[faces].mean(1)
    palette,slots = np.unique(paint,axis=0,return_inverse=True)
    if len(palette)>32:
        # A compact RGB cube for readers that cannot show vertex colours.
        buckets = np.rint(paint*2.).astype(int) @ [9,3,1]
        _,slots = np.unique(buckets,return_inverse=True)
        sums = np.column_stack([np.bincount(slots,weights=channel) for channel in paint.T])
        palette = sums / np.bincount(slots)[:,None]
    return palette,slots.reshape(-1).astype(np.int32)


def _custom_materials(mesh, faces, colors):
    import bpy
    linear = np.where(colors>.04045,((colors+.055)/1.055)**2.4,colors/12.92)
    attr = mesh.color_attributes.new(name='RGB_Prop_Color',type='FLOAT_COLOR',domain='CORNER')
    rgba = np.ones((len(faces)*3,4),np.float32)
    rgba[:,:3] = linear[faces.ravel()]
    attr.data.foreach_set('color',rgba.ravel())
    palette,slots = _palette(faces,linear)
    for i,rgb in enumerate(palette):
        mat = bpy.data.materials.new('RGB_Prop_Paint_%02d'%i)
        mat.diffuse_color = (*rgb,1.)
        mat.use_nodes = True
        nodes = mat.node_tree.nodes
        shader = next(n for n in nodes if n.type=='BSDF_PRINCIPLED').inputs
        shader['Base Color'].default_value = mat.diffuse_color
        vertex = nodes.new('ShaderNodeVertexColor')
        vertex.layer_name = attr.name
        mat.node_tree.links.new(vertex.outputs['Color'],shader['Base Color'])
        mesh.materials.append(mat)
    mesh.polygons.foreach_set('material_index',slots)


def _materials(mesh, faces, colors):
    import bpy
    # FBX material slots survive in readers that ignore vertex colours.
    slots = np.full(len(faces),-1,np.int32)
    for (name,(_,metal,rough,glow)),rgb in zip(FINISH.items(),COLORS):
        used = np.all(colors[faces[:,0]]==rgb,axis=1)
        if not used.any():
            continue
        slots[used] = len(mesh.materials)
        mat = bpy.data.materials.new('RGB_Prop_'+name)
        linear = np.where(rgb>.04045,((rgb+.055)/1.055)**2.4,rgb/12.92)
        mat.diffuse_color = (*linear,1.)
        mat.metallic,mat.roughness = metal,rough
        mat.use_nodes = True
        shader = next(n for n in mat.node_tree.nodes if n.type=='BSDF_PRINCIPLED').inputs
        shader['Base Color'].default_value = mat.diffuse_color
        shader['Metallic'].default_value = metal
        shader['Roughness'].default_value = rough
        if glow:
            shader['Emission Color'].default_value = mat.diffuse_color
            shader['Emission Strength'].default_value = glow
        mesh.materials.append(mat)
    if np.any(slots<0):
        raise ValueError('Unknown prop material.')
    mesh.polygons.foreach_set('material_index',slots)


def _grip_lines(prop, leads):
    """Finite contact cylinders in item space. The pistol has only one."""
    from .prop_motion import HANDS, socket_frame
    result = {}
    for j, hand in enumerate(HANDS):
        lines = np.empty((len(leads),7))
        for lead in np.unique(leads):
            if prop.get('surface_fit') and 'custom' in prop:
                seat = int(lead) if prop['kind']=='pistol' else j
                frame = socket_frame(prop,seat,int(lead))
                lines[leads==lead] = np.r_[frame[:3,3],frame[:3,1],.12]
            elif prop['kind']=='rifle' and j!=lead:
                # The support hand wraps the straight section of the fore-end.
                frame = socket_frame(prop,j,int(lead))
                # prop_mesh._rifle extends from spacing - 73 to +95 mm.
                lines[leads==lead] = np.r_[frame[:3,3]+.011*frame[:3,1],frame[:3,1],.168]
            else:
                # The support palm of a pistol cups the lead hand. Its socket
                # is offset, but both sets of fingers see the same geometry.
                # prop_mesh._handhold has its unflared section at -81..+73 mm.
                lines[leads==lead] = [0.,-.004,0.,0.,1.,0.,.154]
        result[hand] = lines
    return result


def contacts(anchors, profile):
    """Use the prop's own grip schedule and radius, never a tracked Rod."""
    from . import grip_surface, prop_motion
    prop = profile['prop']
    motion = prop_motion.baked(anchors,profile)
    fps = profile.get('contacts',{}).get('fps',30.)
    timing = prop_motion.timing(anchors,prop,fps)
    cache = dict(grip={},clearance={},bend=anchors.get('_contacts',{}).get('bend',{}))
    if 'pickup' in prop.get('reload',{}):
        event = prop['reload']
        # Match the full hold between the approach and the first opening
        # of the loading hand. Never bridge the change of reference frame.
        start = max(event['pickup'],event['drop']+1)
        stop = max(event['seat'],event['release']-max(1,round(.065*fps)))
        held = np.zeros(len(motion),bool)
        held[start:stop+1] = True
        hand = event['hand']
        timing = timing.copy()
        timing[held,hand] = 1.
        cache['magazine_hold'] = {prop_motion.HANDS[hand]:held}
    fitted = prop.get('surface_fit') and 'custom' in prop
    if prop['kind'] in ('rifle','pistol') or fitted:
        cache['prop_lines'] = _grip_lines(prop,timing[:,2])
    for role,track in zip(prop_motion.HANDS,timing[:,:2].T):
        if track.any():
            cache['grip'][role] = None,None,track
            cache['clearance'][role] = track>=.999,{}
    anchors = dict(anchors,_contacts=cache)
    length = np.full(len(motion),prop['spacing_cm']*.01+.18)
    shaft = np.column_stack((motion[:,:3,3],motion[:,:3,1],length))
    radius = prop['diameter_mm']*.0005
    if fitted:
        # A transfer may put either hand on a different physical handle.
        # The cupping palm of a pistol shares the lead's single handle.
        leads = timing[:,2].astype(int)
        radius = np.empty((len(leads),2))
        for lead in np.unique(leads):
            for j in (0,1):
                seat = int(lead) if prop['kind']=='pistol' else j
                radius[leads==lead,j] = prop_motion.contact_diameter(prop,seat,int(lead))*.0005
        cache['fitted'] = prop,leads
    cache['surface'] = grip_surface.prepare(anchors['folder'],anchors,shaft,cache['clearance'],
                                            radius=radius)
    if 'prop_lines' in cache and cache['surface'] is None:
        # A body-only take can still maintain fully seated wrist constraints.
        cache['surface'] = shaft,radius,{}
    return anchors


def _joint_tracks(motion, parent, rest, units):
    """Convert Y-up world metres to the new joint's native rest axes."""
    desired = np.array(motion,dtype=float,copy=True)
    desired[:,:3,:] = A @ desired[:,:3,:]
    desired[:,:3,:3] *= units
    local = rest @ np.linalg.solve(parent,desired)
    location,rotation,scale = _channels(local,None)
    if not np.allclose(scale,1.,rtol=1.e-4,atol=1.e-5):
        raise ValueError('The prop joint requires a uniformly scaled character root.')
    return location @ A,np.column_stack((rotation[:,0],rotation[:,1:] @ A))


def tracks(anchors, profile):
    """Keep the main item first. All motions are absolute Y-up metres."""
    from .prop_motion import baked
    result = {'RGB_Prop':baked(anchors,profile)}
    if 'reload' in profile['prop']:
        from . import magazine
        old,new = magazine.baked(anchors,profile)
        result['RGB_Magazine'] = old
        if new is not None:
            result['RGB_Magazine_New'] = new
    if 'bow' in profile['prop']:
        parts = anchors.get('_bow_output')
        if np.shape(parts)!=(anchors['frames'],3,4,4):
            raise ValueError('Missing bow deformation tracks.')
        result.update(zip(BOW_JOINTS,parts.swapaxes(0,1)))
    for motion in result.values():
        if np.shape(motion)!=(anchors['frames'],4,4) or not np.isfinite(motion).all():
            raise ValueError('Prop duration or transform differs from character animation.')
    return result


def add_joints(arm, anchors, motions):
    """Add sibling joints in the temporary FBX scene. Sample the root only once."""
    import bpy
    from mathutils import Matrix
    from .blender_bake import key_values
    scene = bpy.context.scene
    if scene.frame_start!=1 or scene.frame_end!=anchors['frames']:
        raise ValueError('Prop duration differs from character animation.')
    root = anchors['names'][anchors['roles']['Root']]
    world = np.asarray(arm.matrix_world,dtype=float)
    units = float(np.linalg.norm(world[:3,0]))
    rest = np.eye(4)
    rest[:3,:3] = A*units
    bind = np.linalg.solve(world,rest)
    names = []
    arm.select_set(True)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode='EDIT')
    try:
        for label in motions:
            name = label
            suffix = 1
            while name in arm.data.edit_bones:
                suffix += 1
                name = f'{label}_{suffix}'
            bone = arm.data.edit_bones.new(name)
            bone.parent = arm.data.edit_bones[root]
            bone.use_connect = False
            bone.tail = (0.,.08/units,0.)
            bone.matrix = Matrix(bind.tolist())
            names.append(bone.name)
    finally:
        bpy.ops.object.mode_set(mode='OBJECT')
    parent = np.empty((anchors['frames'],4,4),dtype=float)
    for i in range(len(parent)):
        scene.frame_set(i+1)
        parent[i] = arm.matrix_world @ arm.pose.bones[root].matrix
    for name,motion in zip(names,motions.values()):
        bone = arm.pose.bones[name]
        bone.rotation_mode = 'QUATERNION'
        local_rest = np.linalg.solve(np.asarray(bone.bone.matrix_local),np.asarray(bone.parent.bone.matrix_local))
        location,rotation = _joint_tracks(motion,parent,local_rest,units)
        for channel,values in [('location',location),('rotation_quaternion',rotation)]:
            path = bone.path_from_id(channel)
            arm.keyframe_insert(data_path=path,frame=1.)
            key_values(arm,path,values)
    scene.frame_set(1)
    return tuple(names)


def _joint_between(motion, values, frames):
    """Keep the world arc when interpolating a moving root and its prop child."""
    from .grip_subframes import _matrix, _nlerp, _mix
    from .full_body_ik import _quat
    from .animation_layers import _rotation
    i = frames.astype(int)
    t = frames-i
    item = motion[:,:3,:3]
    root = item @ _matrix(_rotation(values[:,3:6])).swapaxes(1,2)
    def blend(matrices):
        q = np.array([_quat(x) for x in matrices])
        return _matrix(_nlerp(q[i],q[i+1],t))
    inverse = blend(root).swapaxes(1,2)
    # Both origins travel linearly. Their difference cancels the common
    # translation, also for characters whose original unit is a centimetre.
    offset = root @ values[:,:3,None]
    return (inverse @ _mix(offset[i],offset[i+1],t))[:,:,0], inverse @ blend(item)


def _joint_frames(motion, values, units):
    """Bound local XYZ interpolation errors in Maya even after the last grip."""
    from .grip_subframes import _matrix
    from .animation_layers import _rotation
    if len(values)<2:
        return np.empty(0)
    frames = np.arange(len(values)-1)+.5
    position,rotation = _joint_between(motion,values,frames)
    mid = (values[:-1,:6]+values[1:,:6])*.5
    distance = units*np.linalg.norm(mid[:,:3]-position,axis=1)
    turn = np.linalg.norm(_matrix(_rotation(mid[:,3:6]))-rotation,axis=(1,2))
    # A fast, purely single-axis turn can still differ at quarter frames
    # because normalised quaternion interpolation is not constant-speed.
    arc = np.linalg.norm(np.deg2rad(np.diff(values[:,3:6],axis=0)),axis=1)
    error = np.maximum(distance/.00005,np.maximum(turn,arc**3*.006)/.000025)
    steps = np.where(error<=1.,1,np.where(error<=4.,2,np.where(error<=16.,4,8)))
    i,k = np.where(np.arange(1,8)[None,:]<steps[:,None])
    return i+(k+1)/steps[i]


def _seat_keys(curves,result,main,part,replacement):
    """Keep the offset on the rotating body instead of interpolating a chord.

    Both joints are siblings, as are the two object tracks in a mesh-only
    export. Measure the socket in that common FBX space, in native units.
    Only the original's seated prefix or the spare's seated suffix may lock.
    """
    from .animation_layers import _rotation
    from .grip_subframes import _euler, _matrix, _mix
    body,mag = curves[main],curves[part]
    inv = _matrix(_rotation(body[:,3:6])).swapaxes(1,2)
    offsets = (inv @ (mag[:,:3]-body[:,:3])[:,:,None])[:,:,0]
    turns = inv @ _matrix(_rotation(mag[:,3:6]))
    anchor = -1 if replacement else 0
    seat,relative = offsets[anchor],turns[anchor]
    if np.linalg.norm(seat)<1.e-7:
        return
    distance = np.linalg.norm(offsets-seat,axis=1)
    fixed = ((distance < max(1.e-6,5.e-5*np.linalg.norm(seat))) &
             (np.linalg.norm(turns-relative,axis=(1,2))<5.e-5))
    if replacement:
        fixed = np.logical_and.accumulate(fixed[::-1])[::-1]
    else:
        fixed = np.logical_and.accumulate(fixed)
    attached = fixed[:-1]&fixed[1:]
    if not attached.any():
        return
    # Include the exact key times added by the grip and root corrections.
    # Faster turns need a finer arc even if neither Euler track needs one.
    angle = np.linalg.norm(np.diff(body[:,3:6],axis=0),axis=1)
    steps = np.where(angle<.05,1,np.where(angle<4.,4,np.where(angle<12.,8,16)))
    i,k = np.where((np.arange(1,16)<steps[:,None]) & attached[:,None])
    times = [i+(k+1)/steps[i]]
    for key in (main,part):
        if key in result:
            samples = result[key][0]
            times.append(samples[attached[samples.astype(int)]])
    frames = np.unique(np.concatenate(times))
    if not len(frames):
        return
    # Sample the actual exported body curves, including any fractional keys.
    clock = np.arange(len(body))
    pose = body[:,:6]
    if main in result:
        extra,angles,*location = result[main]
        ix = extra.astype(int)
        p = location[0] if location else _mix(body[ix,:3],body[ix+1,:3],extra-ix)
        clock = np.r_[clock,extra]
        order = np.argsort(clock)
        pose = np.vstack((pose,np.column_stack((p,angles))))[order]
        clock = clock[order]
    base = np.column_stack([np.interp(frames,clock,x) for x in pose.T])
    rotation = _matrix(_rotation(base[:,3:6]))
    p = base[:,:3]+rotation @ seat
    i = frames.astype(int)
    reference = _mix(mag[i,3:6],mag[i+1,3:6],frames-i)
    angles = _euler(rotation @ relative,reference)
    if part in result:
        extra,turn,*location = result[part]
        j = extra.astype(int)
        keep = ~attached[j]
        old = location[0] if location else _mix(mag[j,:3],mag[j+1,:3],extra-j)
        frames = np.r_[frames,extra[keep]]
        order = np.argsort(frames)
        frames = frames[order]
        angles = np.vstack((angles,turn[keep]))[order]
        p = np.vstack((p,old[keep]))[order]
    result[part] = frames,angles,p


def joint_sampler(name, motion, refine, units, parts=()):
    """Adapt the prop sampler's object channel to a native FBX joint."""
    from .grip_subframes import _euler, _mix
    def sample(curves):
        values = curves[name]
        result = refine({**curves,None:values}) if refine else {}
        for joint,track in ((name,motion),*parts):
            values = curves[joint]
            frames = _joint_frames(track,values,units)
            if joint==name and None in result:
                frames = np.union1d(frames,result.pop(None)[0])
            if len(frames):
                p,r = _joint_between(track,values,frames)
                i = frames.astype(int)
                reference = _mix(values[i,3:6],values[i+1,3:6],frames-i)
                result[joint] = frames,_euler(r,reference),p
            if joint.startswith('RGB_Magazine'):
                _seat_keys(curves,result,name,joint,joint.startswith('RGB_Magazine_New'))
        return result
    return sample


def object_sampler(refine, count):
    """Independent object curves use linear positions and short quaternion arcs."""
    from .grip_subframes import _object_keys
    def sample(curves):
        result = refine(curves) if refine else {}
        for index in range(1,count):
            values = curves[index]
            turn = np.linalg.norm(np.diff(values[:,3:6],axis=0),axis=1)
            steps = np.where(turn<.5,1,np.where(turn<2.,2,np.where(turn<5.,4,8)))
            i,k = np.where(np.arange(1,8)[None,:]<steps[:,None])
            if len(i):
                result[index] = _object_keys(values,i+(k+1)/steps[i])
            _seat_keys(curves,result,None,index,index==2)
        return result
    return sample


def _bow_shapes(vertices, weights, motions):
    """Represent linear skinning in bow space without adding skeleton joints.

    Factor the 36 affine coefficients rather than a frames x vertices array.
    Split signed modes for FBX readers that clamp blend weights to 0..1.
    """
    main = motions['RGB_Prop']
    relative = np.linalg.inv(main)[:,None] @ np.stack([motions[k] for k in BOW_JOINTS],axis=1)
    flat = (relative-np.eye(4))[:,:,:3].reshape(len(main),36)
    curves,amplitudes,modes = np.linalg.svd(flat,full_matrices=False)
    xyz = np.column_stack((vertices,np.ones(len(vertices))))
    for channel,amplitude,mode in zip(curves.T,amplitudes,modes):
        if amplitude<1.e-8:
            break
        delta = np.einsum('vij,vj->vi',(weights[:,1:] @ mode.reshape(3,12)).reshape(-1,3,4),xyz)
        for sign in (-1.,1.):
            curve = np.maximum(0.,sign*channel)
            peak = curve.max()
            if peak*amplitude>1.e-8:
                yield vertices+delta*(sign*peak*amplitude),curve/peak


def _animate_bow(obj, vertices, weights, motions):
    import bpy
    from .blender_bake import key_values
    obj.shape_key_add(name='Basis',from_mix=False)
    shapes = obj.data.shape_keys
    animation = shapes.animation_data_create()
    action = bpy.data.actions.new(obj.name+' Draw')
    animation.action = action
    animation.action_slot = action.slots.new('KEY',shapes.name)
    strip = action.layers.new('Bow').strips.new(type='KEYFRAME')
    channels = strip.channelbags.new(animation.action_slot)
    for i,(shape,curve) in enumerate(_bow_shapes(vertices,weights,motions)):
        block = obj.shape_key_add(name='BowDraw_%02d'%i,from_mix=False)
        block.data.foreach_set('co',np.asarray(shape @ A.T,dtype='f').ravel())
        path = block.path_from_id('value')
        channels.fcurves.new(path)
        key_values(shapes,path,curve[:,None])


def _bind_bow(obj, arm, joints, weights):
    """Preserve the same fractional skin influences as the viewport."""
    for joint,values in zip(joints,weights.T):
        group = obj.vertex_groups.new(name=joint)
        full = np.flatnonzero(values==1.)
        if len(full):
            group.add(full.tolist(),1.,'REPLACE')
        for i in np.flatnonzero((values>0.) & (values<1.)):
            group.add([int(i)],float(values[i]),'REPLACE')
    obj.parent = arm
    obj.matrix_parent_inverse = arm.matrix_world.inverted()
    obj.modifiers.new('Armature','ARMATURE').object = arm


def add_meshes(arm, item, transform, motions, joints):
    """Generate the body once without any duplicate magazine inside it."""
    if 'bow' in item:
        from .bow import skin
        v,f,c,weights = skin(item)
        obj = _mesh('RGB_Prop_bow',(v,f,c),True,motions['RGB_Prop'],transform,None,skinned=bool(joints))
        if joints:
            _bind_bow(obj,arm,joints,weights)
        else:
            _animate_bow(obj,v,weights,motions)
        return (obj,)
    if 'reload' in item:
        from . import magazine
        mag = magazine.geometry(item)
        meshes = (magazine.body(item),mag)
        if 'pickup' in item['reload']:
            meshes += (mag,)
    else:
        meshes = (display_geometry(item),)
    result = []
    for i,(label,motion) in enumerate(motions.items()):
        name = label+'_Mesh' if i else 'RGB_Prop_'+item['kind']
        binding = (arm,joints[i]) if joints else None
        result.append(_mesh(name, meshes[i], 'custom' in item, motion, transform, binding))
    return tuple(result)


def _mesh(name, geometry_data, custom, motion, transform, joint, *, skinned=False):
    import bpy
    from .blender_bake import key_values
    scene = bpy.context.scene
    vertices,faces,colors = geometry_data
    if scene.frame_start!=1 or len(motion)!=scene.frame_end:
        raise ValueError('Prop duration differs from character animation.')
    location,rotation,scale = _channels(motion,transform)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata((vertices @ A.T).tolist(),[],faces.tolist())
    if custom:
        _custom_materials(mesh,faces,colors)
    else:
        _materials(mesh,faces,colors)
    mesh.update()
    prop = bpy.data.objects.new(name,mesh)
    scene.collection.objects.link(prop)
    if skinned:
        return prop
    if joint is not None:
        # A single skin influence follows the joint, including releases.
        # Do not also key the mesh or parent it directly to the moving bone.
        arm,bone = joint
        prop.parent = arm
        prop.matrix_parent_inverse = arm.matrix_world.inverted()
        group = prop.vertex_groups.new(name=bone)
        group.add(list(range(len(vertices))),1.,'REPLACE')
        prop.modifiers.new('Armature','ARMATURE').object = arm
        return prop
    prop.rotation_mode = 'QUATERNION'
    prop.scale = scale
    for channel,values in [('location',location),('rotation_quaternion',rotation)]:
        prop.keyframe_insert(data_path=channel,frame=1.)
        key_values(prop,channel,values)
    scene.frame_set(scene.frame_current)
    return prop
