"""Grip corrections between original FBX keys for a Rod or animated prop.

The FBX sampler supplies local transforms after all layer edits. Interpolate
the actual hierarchy, including helpers between keyed bones, in take space.
Only hands with two valid shaft endpoints and no manual override are eligible.
"""
import numpy as np

from .animation_layers import _rotation
from .full_body_ik import _basis, _limb, _quat, _swing, _weighted_turn
from .grip_alignment import _directed, _dot, _unit


def _mix(a, b, t):
    return a+(b-a)*t.reshape((-1,)+(1,)*(a.ndim-1))


def _nlerp(a, b, t):
    return _unit(_mix(a, np.where((_dot(a,b)<0.)[:,None], -b, b), t))


def _matrix(q):
    w,x,y,z = q.T
    return np.array([[1.-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1.-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1.-2*(x*x+y*y)]]).transpose(2,0,1)


def _line(a, b, t):
    """Treat the undirected cylinder consistently when the tracked ends swap."""
    p, q = a[:,3:6], b[:,3:6]
    q = np.where((_dot(p,q)<0.)[:,None], -q, q)
    arc = np.arccos(np.clip(_dot(p,q), 0., 1.))
    out = _mix(a,b,t)
    out[:,3:6] = _unit((p*((1.-t)*np.sinc((1.-t)*arc/np.pi))[:,None]
                        + q*(t*np.sinc(t*arc/np.pi))[:,None]))
    return out


def _palm(left, right, x, y, line, t):
    """Interpolate slide and palm roll around the moving shaft, not a chord."""
    def relative(pose, shaft):
        rot = _basis(pose[:,:3,:3])
        delta = pose[:,:3,3]-shaft[:,:3]
        axis = shaft[:,3:6]
        along = _dot(axis,delta)
        local = np.stack((axis, delta-along[:,None]*axis),axis=1) @ rot
        return np.array([_quat(m) for m in rot]), along, local
    a, s, u = relative(left,x)
    b, e, v = relative(right,y)
    rot = _matrix(_nlerp(a,b,t))
    axis = line[:,3:6]
    local = _mix(u,v,t)
    directions = (rot @ _unit(local[:,0])[:,:,None])[:,:,0]
    rot = np.array([_swing(p,q) for p,q in zip(directions,axis)]) @ rot
    point = line[:,:3] + _mix(s,e,t)[:,None]*axis + (rot @ local[:,1,:,None])[:,:,0]
    return point, rot


def _item_pose(a, b, t):
    first,second = (np.array([_quat(x) for x in m[:,:3,:3]]) for m in (a,b))
    return _mix(a[:,:3,3],b[:,:3,3],t), _matrix(_nlerp(first,second,t))


def _rigid_grip(left, right, a, b, t, line, handle=None):
    """Interpolate a wrist in the moving prop frame, preserving its roll."""
    def relative(pose, item):
        inverse = item[:,:3,:3].swapaxes(1,2)
        p = inverse @ (pose[:,:3,3:4]-item[:,:3,3:4])
        r = inverse @ _basis(pose[:,:3,:3])
        return p,np.array([_quat(x) for x in r])
    p,q = relative(left,a)
    u,v = relative(right,b)
    origin,rotation = _item_pose(a,b,t)
    if handle is None:
        line[:,3:6] = rotation[:,:,1]
    else:
        # A fore-end follows the arc of the rotating item. Interpolating its
        # world-space endpoints independently would shorten the lever arm.
        line[:,:3] = origin+(rotation @ handle[:,:3,None])[:,:,0]
        line[:,3:6] = (rotation @ handle[:,3:6,None])[:,:,0]
        line[:,6] = handle[:,6]
    return origin+(rotation @ _mix(p,u,t))[:,:,0],rotation @ _matrix(_nlerp(q,v,t))


def _object_keys(values, frames):
    # FBX stores XYZ Euler angles in object space. Its rotation includes
    # scene placement and the Blender-to-FBX conversion, both constant.
    i = frames.astype(int)
    t = frames-i
    original = values[:,3:6]
    q = _rotation(original)
    orientations = _matrix(_nlerp(q[i],q[i+1],t))
    return frames,_euler(orientations,_mix(original[i],original[i+1],t))


def _intervals(weight, valid, overrides):
    permitted = valid.copy()
    for a,b,_ in overrides:
        permitted[a:b] = False
    return np.flatnonzero(permitted[:-1] & permitted[1:] & (np.maximum(weight[:-1], weight[1:])>0.))


def _kinematics(data, pre, ordered, parents):
    """Interpolate FBX transforms like Blender's quaternion/linear import."""
    q = {k: _rotation(data[k][:,3:6]) for k in ordered}

    def pose(i, t, order=ordered, corrections=None, finger_time=None):
        local = {}
        world = {}
        for k in order:
            rows = _mix(data[k][i],data[k][i+1],t)
            m = np.broadcast_to(np.eye(4),(len(i),4,4)).copy()
            if corrections and k in corrections:
                r = corrections[k]
            else:
                f = finger_time.get(k,t) if finger_time else t
                r = _matrix(_nlerp(q[k][i],q[k][i+1],f))
            local[k] = r
            m[:,:3,:3] = r*rows[:,None,6:9]
            m[:,:3,3] = rows[:,:3]
            w = pre[k] @ m
            parent = parents[k]
            world[k] = w if parent < 0 else world[parent] @ w
        return world, local
    return pose


def _reach(world, local, chain, target, rotation, pole, clavicle=None):
    """Move the wrist with the two rigid arm segments, retaining the bend."""
    a,b,c = (world[k][:,:3,3] for k in chain)
    shoulder = np.tile(np.eye(3),(len(a),1,1))
    if clavicle is not None:
        # An almost straight elbow has a singular derivative. Preserve its
        # interpolated angle by taking up small reach changes at the clavicle.
        joint = world[clavicle][:,:3,3]
        length = np.linalg.norm(a-b,axis=1)+np.linalg.norm(b-c,axis=1)
        ratio = np.linalg.norm(a-c,axis=1)/np.maximum(length,1.e-9)
        for i in np.flatnonzero((ratio>.9)&(np.linalg.norm(a-joint,axis=1)>.01)):
            turn,_ = _limb(joint[i],a[i],c[i],target[i],pole[i])
            angle = np.arccos(np.clip(.5*(np.trace(turn)-1.),-1.,1.))
            u = min(1., (ratio[i]-.9)/.075)
            shoulder[i] = _weighted_turn(np.eye(3),turn,min(u*u*(3.-2.*u),.052/max(angle,1.e-9)))
        target = target - ((shoulder-np.eye(3)) @ (a-joint)[:,:,None])[:,:,0]
    def bend(start, elbow, end, goal, fallback):
        if abs(np.linalg.norm(end-start)-np.linalg.norm(goal-start)) < 1.e-10:
            turn = _swing(end-start, goal-start)
            return turn, turn
        return _limb(start,elbow,end,goal,fallback)
    first,second = np.array([bend(*row) for row in zip(a,b,c,target,pole)]).swapaxes(0,1)
    turns = (shoulder.swapaxes(1,2) @ first, first.swapaxes(1,2) @ second,
             second.swapaxes(1,2) @ rotation @ _basis(world[chain[-1]][:,:3,:3]).swapaxes(1,2))
    if clavicle is not None and np.max(abs(shoulder-np.eye(3)))>1.e-7:
        turns = (shoulder,*turns)
        chain = [clavicle,*chain]
    basis = [_basis(world[k][:,:3,:3]) for k in chain]
    return {k: local[k] @ rot.swapaxes(1,2) @ change @ rot for k,rot,change in zip(chain,basis,turns)}


def _euler(rotations, reference):
    # Blender's compatible Euler avoids adding a whole turn at the XYZ branch.
    from mathutils import Euler, Matrix
    return np.degrees([Matrix(m).to_euler('XYZ',Euler(r)) for m,r in
                       zip(rotations,np.radians(reference))])


def _extended(world, chain):
    a,b,c = (world[k][:,:3,3] for k in chain)
    return np.linalg.norm(a-c,axis=1) > .997*(np.linalg.norm(b-a,axis=1)+np.linalg.norm(b-c,axis=1))


def _steps(error, sensitive, straight):
    # Midpoint sag scales quadratically with interval length, except where
    # a chain reaches extension and the elbow's arc changes much faster.
    n = np.where(error<.00015,1,np.where(error<.0006,2,np.where(error<.0024,4,8)))
    n[sensitive] = np.maximum(8,n[sensitive])
    n[(straight & (error>.001)) | (error>.006)] = 16
    return n


def _improves_mesh(anchors, hand, frame, t, points, faces, change):
    """A cylinder can suggest a detour, but an imported mesh must confirm it."""
    from .prop_mesh import geometry
    from .prop_motion import HANDS, socket_frame
    from .prop_surface import _surface
    cache = anchors['_contacts']
    prop,leads = cache['fitted']
    lead = int(leads[frame])
    seat = lead if prop['kind']=='pistol' else HANDS.index(hand)
    fields = cache.setdefault('prop_fields',{})
    key = seat,lead
    if key not in fields:
        local = socket_frame(prop,seat,lead)
        vertices,triangles,_ = geometry(prop)
        fields[key] = local,_surface(vertices,triangles,local)
    local,gap = fields[key]
    if gap is None:
        return False
    poses = anchors['_prop_output']
    origin,rotation = _item_pose(poses[frame:frame+1],poses[frame+1:frame+2],t)
    centers = origin+(rotation @ local[:3,3])
    axes = rotation @ local[:3,:3]
    before,after = [],[]
    for p,c,r,d in zip(points,centers,axes,change):
        x = (p-c) @ r
        if faces is not None and len(faces):
            x = np.concatenate((x,x[faces].mean(1)))
        before.append(gap(x).min())
        after.append(gap(x+d @ r).min())
    # Distances in mm. Ignore tiny changes at the voxel boundary and avoid
    # displacing the hand into a neighbouring part of a complex model.
    return (min(before)<-.4 and min(after)>min(before)+.2 and
            np.all(np.asarray(after)>=np.minimum(before,0.)-.1))


def _passage(anchors, hand, world, i, t, lines, radii):
    """Round a partial release only when the fingers would cross the grip.

    Choose one small detour for the whole interval. Its peak is the shortest
    translation placing the skin outside a supporting plane at each sample.
    """
    from .grip_subsurface import _gap
    cache = anchors['_contacts']
    palette,skin = cache['surface'][2][hand]
    faces = cache.get('finger_faces',{}).get(hand)
    inverse = np.linalg.inv(anchors['bind'])
    result = np.zeros((len(i),3))
    for frame in np.unique(i):
        rows = np.flatnonzero(i==frame)
        points = []
        for n in rows:
            moved = [world[j][n] @ inverse[j] if j<len(inverse) else np.eye(4) for j in palette]
            points.append(skin @ np.array(moved)[:,:3].transpose(0,2,1).reshape(-1,3))
        if all(_gap(p,faces,lines[n],radii[n])>=0. for p,n in zip(points,rows)):
            continue
        axis = lines[rows[len(rows)//2],3:6]
        x = _unit(np.cross(axis,np.eye(3)[np.argmin(abs(axis))]))
        a = np.arange(32)*np.pi/16.
        directions = np.cos(a)[:,None]*x+np.sin(a)[:,None]*np.cross(axis,x)
        envelope = 4.*t[rows]*(1.-t[rows])
        required = np.zeros(len(a))
        for p,n,w in zip(points,rows,envelope):
            axis = lines[n,3:6]
            normals = _unit(directions-(directions @ axis)[:,None]*axis)
            gap = ((p-lines[n,:3]) @ normals.T).min(0)
            required = np.maximum(required,(radii[n]+.00035-gap)/w)
        best = required.argmin()
        if required[best]<.045:
            change = envelope[:,None]*required[best]*directions[best]
            if 'fitted' not in cache or _improves_mesh(anchors,hand,frame,t[rows],points,faces,change):
                result[rows] = change
    return result


def _batch(anchors, curves, hand, ids, pre, shaft, radius, sensitive, chain, fingers, path, order):
    start = ids[0]
    data = {k: curves[anchors['names'][k]][start:ids[-1]+2] for k in order}
    pose = _kinematics(data,pre,order,anchors['parents'])
    zero = np.zeros(len(ids))
    left = pose(ids-start,zero,path)[0]
    right = pose(ids-start,zero+1.,path)[0]
    wrist = chain[-1]
    prop = anchors.get('_prop_output')
    handle = anchors['_contacts'].get('prop_lines',{}).get(hand)
    held = anchors['_contacts'].get('magazine_hold',{}).get(hand)
    carrying = held is not None and held[start]
    if carrying:
        # The replacement magazine is an independent rigid body until
        # insertion. The wrist follows its arc rather than the rifle.
        prop = anchors['_magazine_output']
        handle = None

    def goals(slots,t):
        i = ids[slots]
        x,y = shaft[i],shaft[i+1]
        line = _line(x,y,t)
        if prop is None:
            p,r = _palm(left[wrist][slots],right[wrist][slots],x,y,line,t)
        else:
            p,r = _rigid_grip(left[wrist][slots],right[wrist][slots],prop[i],prop[i+1],t,line,
                              None if handle is None else handle[i])
        return p,r,line

    p,r,_ = goals(np.arange(len(ids)),zero+.5)
    middle = pose(ids-start,zero+.5,path)[0][wrist]
    error = (np.linalg.norm(middle[:,:3,3]-p,axis=1) +
             .11*np.linalg.norm(_basis(middle[:,:3,:3])-r,axis=(1,2)))
    if prop is not None:
        # A rotating mesh requires a tighter tolerance than the Rod proxy:
        # account for both palm drift and Euler interpolation of the prop.
        angles = curves[None][:,3:6]
        change = np.radians(angles[ids+1]-angles[ids])
        error = 3.*error+.045*_dot(change,change)
    steps = _steps(error,sensitive,_extended(left,chain)|_extended(right,chain))
    if carrying:
        steps = np.maximum(steps,8)
    if prop is not None:
        steps[sensitive] = 16
    slots,k = np.where(np.arange(1,16)[None,:]<steps[:,None])
    if not len(k):
        return
    i,t = ids[slots],(k+1)/steps[slots]
    p,r,lines = goals(slots,t)
    if prop is not None and sensitive.any():
        # A partial hand follows the source pose. Keep its original timing
        # and orientation, and emit no extra keys for a clear approach.
        partial = sensitive[slots]
        m = i[partial]
        free = pose(m-start,t[partial])[0]
        d = _passage(anchors,hand,free,m,t[partial],lines[partial],radius[m])
        p[partial] = free[wrist][:,:3,3]+d
        r[partial] = _basis(free[wrist][:,:3,:3])
        keep = ~partial
        keep[partial] = np.any(d!=0.,axis=1)
        if not keep.any():
            return
        i,t,p,r,lines,slots = (v[keep] for v in (i,t,p,r,lines,slots))
    world,local = pose(i-start,t,path)
    # Use the same evidence as the contact editor when an arm straightens.
    ref = anchors['_contacts'].get('bend',{}).get(hand)
    pole = np.tile([0.,-1.,-1.], (len(i),1))
    if ref is not None and ref[0] in world:
        bend = _mix(ref[1][i],ref[1][i+1],t)
        guide = (_basis(world[ref[0]][:,:3,:3]) @ bend[:,:,None])[:,:,0]
        reliable = np.linalg.norm(guide,axis=1)>.5
        pole[reliable] = guide[reliable]
    clavicle = anchors['roles'][hand[:-4]+'Shoulder']
    arm = _reach(world,local,chain,p,r,pole,clavicle if clavicle in path else None)
    for bone,rotations in arm.items():
        if bone==clavicle:
            mask = np.max(abs(rotations-local[bone]),axis=(1,2))>1.e-7
            keep = np.isin(i,i[mask])
            if keep.any():
                yield bone,(i+t)[keep],rotations[keep]
        else:
            yield bone,i+t,rotations

    use = sensitive[slots]
    # A custom grip already has phalanges fitted to its actual triangles.
    # Never re-time them against a round approximation of that surface.
    if fingers and use.any() and 'fitted' not in anchors['_contacts']:
        from .grip_subsurface import fit
        radii = _mix(radius[i],radius[i+1],t)
        keys = fit(anchors,hand,pose,fingers,{j:x[use] for j,x in arm.items()},
                   i[use]-start,t[use],lines[use],radii[use])
        for j,(mask,rotations) in keys.items():
            yield j,(i+t)[use][mask],rotations


def _solve(anchors, config, pre, curves):
    cache = anchors['_contacts']
    shaft, radius, hands = cache['surface']
    shaft = np.array(shaft,dtype=float)
    shaft[:,3:6] = _directed(_unit(shaft[:,3:6]))
    roles, parents = anchors['roles'], anchors['parents']
    valid = shaft[:,6]>0.
    result = {}
    for side,hand in enumerate(('LeftHand','RightHand')):
        skin = hands.get(hand)
        handle = cache.get('prop_lines',{}).get(hand)
        if skin is None and (handle is None or hand not in cache['grip']):
            continue
        chain = [roles[hand[:-4]+key] for key in ('Arm','ForeArm','Hand')]
        radii = np.broadcast_to(radius,(len(shaft),2))[:,side]
        weights = cache['grip'][hand][2]
        seated = cache['clearance'][hand][0]
        ids = _intervals(weights,valid,config['edits'].get(hand,()))
        held = cache.get('magazine_hold',{}).get(hand)
        # Never try to bridge a teleport when detections begin or end.
        if '_prop_output' in anchors:
            linked = seated[ids] & seated[ids+1]
            if skin is not None:
                linked |= (~seated[ids] & ~seated[ids+1] & (weights[ids]>0.) & (weights[ids+1]>0.))
            if handle is not None:
                # Changing from the rear grip to the fore-end is a transfer,
                # never a single continuously seated grip.
                linked &= np.all(handle[ids]==handle[ids+1],axis=1)
            if held is not None:
                linked &= held[ids]==held[ids+1]
        else:
            linked = seated[ids] | seated[ids+1]
        linked &= np.linalg.norm(shaft[ids,:3]-shaft[ids+1,:3],axis=1)<.25
        ids = ids[linked]
        if not len(ids):
            continue
        path = []
        j = chain[-1]
        while j >= 0:
            path.insert(0,j)
            j = parents[j]
        if not set(chain) <= set(path):
            continue
        fingers = [j for role,j in roles.items() if role.startswith(hand) and role!=hand]
        needed = set(path)
        for j in [*fingers,*(skin[0] if skin is not None else ())]:
            while 0 <= j < len(parents) and j not in needed:
                needed.add(j)
                j = parents[j]
        order = [k for k in anchors['order'] if k in needed]
        output = {}
        # Bound temporary curves and FK arrays even for sparse holds on long takes.
        boundaries = np.diff(ids//128)!=0
        if held is not None:
            boundaries |= np.diff(held[ids])
        for group in np.split(ids,np.flatnonzero(boundaries)+1):
            varying = abs(radii[group]-radii[group+1])>1.e-6
            sensitive = varying | (np.minimum(weights[group],weights[group+1])<.999)
            for k,frames,rotations in _batch(anchors,curves,hand,group,pre,shaft,radii,sensitive,
                                             chain,fingers,path,order):
                name = anchors['names'][k]
                i = frames.astype(int)
                ref = _mix(curves[name][i,3:6],curves[name][i+1,3:6],frames-i)
                output.setdefault(name,[]).append((frames,_euler(rotations,ref)))
        for name,keys in output.items():
            result[name] = tuple(np.concatenate(parts) for parts in zip(*keys))
    if '_prop_output' in anchors and result:
        frames = np.unique(np.concatenate([f for f,_ in result.values()]))
        result[None] = _object_keys(curves[None],frames)
    return result


def rest_transforms(arm, anchors):
    """Include the unkeyed parents between bones in the FBX sampler."""
    bind = anchors['bind']
    pre = []
    for i,name in enumerate(anchors['names']):
        bone = arm.data.bones[name]
        parent = anchors['parents'][i]
        rest = bind[i] if parent<0 else np.linalg.solve(bind[parent],bind[i])
        if bone.parent:
            rest = rest @ np.linalg.solve(np.asarray(bone.matrix_local),np.asarray(bone.parent.matrix_local))
        else:
            rest = rest @ np.linalg.inv(np.asarray(bone.matrix_local))
        pre.append(rest)
    return pre


def prepare(arm, anchors, profile):
    """Return a scoped callback only for corrected, measured hand contacts."""
    if profile.get('prop'):
        from .prop_export import contacts
        anchors = contacts(anchors,profile)
    if anchors.get('_contacts',{}).get('surface') is None or anchors['frames'] < 2:
        return None
    pre = rest_transforms(arm, anchors)
    config = profile.get('contacts',{'edits':{}})
    return lambda curves: _solve(anchors, config, pre, curves)
