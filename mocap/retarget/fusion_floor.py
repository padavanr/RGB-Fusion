"""Floor support for skinned hands on level-ground Fusion takes."""
import numpy as np

from .fusion_clearance import (_align, _coordinates, _dot, _guard, _keys, _norm,
                               _overlap, _set_curves, _swivel, _unit)


def _blur(values, sigma):
    radius = max(1, int(np.ceil(3 * sigma)))
    w = np.exp(-.5 * (np.arange(-radius, radius+1) / max(.45, sigma))**2)
    return np.convolve(np.pad(values, radius, mode='edge'), w / w.sum(), mode='valid')


def _envelope(depth, fps):
    """Round off peaks without averaging the mesh back through the floor."""
    needed = np.maximum(0., depth + .0015)
    lift = needed
    for _ in range(5):
        lift = np.maximum(needed, _blur(lift, .032*fps))
    return lift


def support_curls(angles, points, fps, grasp):
    """Infer an open hand only with sustained bilateral support and no fist evidence."""
    if (grasp.get('manual') or len(grasp.get('hands', ())) != 2 or
            any(h.get('evidence') for h in grasp['hands']) or not 1 <= fps <= 240):
        return angles
    if points.shape != (len(angles), 22, 3) or len(angles) < 3:
        return angles
    # Require grounded feet somewhere in this take and both shoulders above
    # their wrists. Do not straighten hands merely because the subject kneels.
    y = points[:, :, 1]
    if abs(np.percentile(y[:, 10:12].min(1), 5)) > .055:
        return angles
    wrists = y[:, 20:22]
    stance = ((wrists.max(1) < .105) & ((y[:, 16:18]-wrists).min(1) > .16))
    for a, b in np.flatnonzero(np.diff(np.r_[False, stance, False])).reshape(-1, 2):
        if b-a < max(4, round(.24*fps)) or wrists[a:b].max(1).min() > .015:
            stance[a:b] = False
    if not stance.any():
        return angles
    # A shorter rig can lose wrist contact for a few frames even when the
    # fingertips are down. Extend only around confirmed two-hand support.
    near = (wrists.max(1) < .24) & ((y[:, 16:18]-wrists).min(1) > .16)
    for a, b in np.flatnonzero(np.diff(np.r_[False, near, False])).reshape(-1, 2):
        hit = np.flatnonzero(stance[a:b])+a
        if len(hit):
            span = round(1.0*fps)
            stance[max(a,hit[0]-span):min(b,hit[-1]+span+1)] = True
    weight = _blur(stance.astype(float), .075*fps)
    target = np.full((5, 3), 2.)
    target[0] = [9., 7., 6.]
    grasp['floor_support_frames'] = int(stance.sum())
    return angles + weight[:, None, None, None]*(target-angles)


def _palm_rotation(normals, depth, fps):
    # Only open hands in sustained, deep support need wrist extension.
    good = (depth > .035) & (normals[:, 2] < -.1)
    for a, b in np.flatnonzero(np.diff(np.r_[False, good, False])).reshape(-1, 2):
        if b-a < max(3, round(.18*fps)) or depth[a:b].max() < .095:
            good[a:b] = False
    weight = _blur(good.astype(float), .075*fps)
    angle = np.arccos((-normals[:, 2]).clip(-1., 1.))
    return _swivel(np.cross(normals, [0., 0., -1.]), weight*np.minimum(angle, 1.2))


def _arm_ik(points, lift, palm_axis, fps, lateral):
    shoulder, elbow, wrist = points.transpose(1, 0, 2)
    u, v = elbow-shoulder, wrist-elbow
    old = u+v
    target = old.copy()
    target[:, 2] += lift
    target += lateral
    axis = _unit(target)
    length = _norm(target)
    a, b = _norm(u), _norm(v)
    pole = u - _unit(old)*_dot(u, _unit(old))[:, None]
    valid = ((_norm(pole) > .01) & (length > abs(a-b)+.045)
             & (length < a+b) & (_dot(_unit(old), axis) > .65))
    if not valid[(lift > 1e-5) | (_norm(lateral) > 1e-5)].all():
        return None
    along = (a*a-b*b+length*length) / np.maximum(2*length, 1e-8)
    radial = (_align(old, target) @ _unit(pole)[..., None])[..., 0]
    # Keep a loaded wrist within a comfortable range by allowing the elbow
    # to move towards the back of the hand. Both endpoints stay fixed.
    radius = np.sqrt(np.maximum(0., a*a-along*along))
    across = np.cross(axis, radial)
    u0 = _dot(-palm_axis, radial)
    v0 = _dot(-palm_axis, across)
    if np.any(u0*u0+v0*v0 > .01):
        pitch = np.arctan2(v0, u0)
        cos = (np.cos(np.deg2rad(77.))*b - (length-along)*_dot(axis, palm_axis))
        cos /= np.maximum(1e-6, radius*np.sqrt(u0*u0+v0*v0))
        swivel = np.maximum(0., abs(pitch)-np.arccos(cos.clip(-1.,1.)))
        angle = np.sign(pitch)*np.minimum(.95, swivel)*(_norm(palm_axis) > .5)
        angle = _blur(angle, .047*fps) * np.clip(lift/.035, 0., 1.)
        radial = np.cos(angle)[:,None]*radial + np.sin(angle)[:,None]*across
    upper = along[:, None]*axis + np.sqrt(np.maximum(0., a*a-along*along))[:, None]*radial
    lower = target - upper
    return np.stack((_align(u, upper), _align(v, lower)), axis=1)


def _feet(meshes, parents, names):
    # Find vertices supported by ankle/toe bones, including unmapped descendants.
    owners = set(names[7:9]+names[10:12])
    for name in parents:
        ancestor = name
        while ancestor and ancestor not in names:
            ancestor = parents[ancestor]
        if ancestor in owners:
            owners.add(name)
    indices = []
    offset = 0
    for mesh in meshes:
        groups = {g.index for g in mesh.vertex_groups if g.name in owners}
        indices.extend(offset + v.index for v in mesh.data.vertices
                       if sum(g.weight for g in v.groups if g.group in groups) > .7)
        offset += len(mesh.data.vertices)
    return np.asarray(indices, dtype=int)


def apply(scene, arm, meshes, regions, body, chains, channels, names, mapping, fps, low):
    import bpy
    if not regions or not (low < -.001).any():
        return {}
    feet = _feet(meshes, {b.name: b.parent.name if b.parent else None for b in arm.pose.bones}, names)
    if len(feet) < 10:
        return {}
    dg = bpy.context.evaluated_depsgraph_get()
    buffers = [np.empty(3*len(mesh.data.vertices), dtype='f') for mesh in meshes]
    n = scene.frame_end
    def coords(t):
        scene.frame_set(int(t)+1)
        return _coordinates(meshes, buffers, dg)

    def guard(xyz):
        return np.r_[_guard(xyz, regions, body), _overlap(xyz, regions[2], regions[3])]

    result = {}
    for side, label in enumerate(('Left', 'Right')):
        if low[side].min() >= -.001:
            continue
        indices = regions[2+side][0]
        if len(indices) < 12:
            continue
        chain = chains[side]
        bases = [arm.pose.bones.get(mapping.get(label+'Hand'+digit+'1', ''))
                 for digit in ('Index', 'Middle', 'Ring', 'Pinky')]
        forward = np.zeros((n, 3))
        normals = np.zeros((n, 3))
        points = np.empty((n, 3, 3))
        rotations = np.empty((n, 3, 3, 3))
        sole = np.empty(n)
        depth = np.empty(n)
        outward = np.zeros((n, 3))
        width = np.zeros(n)
        for t in range(n):
            xyz = coords(t)
            if xyz is None:
                return result
            sole[t] = xyz[feet, 2].min()
            depth[t] = -xyz[indices, 2].min()
            points[t] = [arm.matrix_world @ b.head for b in chain]
            other = arm.matrix_world @ chains[1-side][0].head
            outward[t] = _unit((points[t,0]-other)*[1., 1., 0.])
            leg = np.array([arm.matrix_world @ arm.pose.bones[names[j+side]].head for j in (4,7,10)])
            width[t] = ((leg-points[t, 2]) @ outward[t]).max()
            rotations[t] = [(arm.matrix_world @ b.matrix).to_3x3().normalized() for b in chain]
            if all(bases):
                roots = np.array([arm.matrix_world @ b.head for b in bases])
                forward[t] = _unit(roots[1:3].mean(0)-points[t, 2])
                normals[t] = (1-2*side) * _unit(np.cross(
                    roots[1:3].mean(0)-points[t, 2], roots[0]-roots[-1]))
        lengths = _norm(np.diff(points, axis=1))
        if (abs(np.percentile(sole, 5)) > .025 or np.ptp(lengths, axis=0).max() > .001
                or lengths.min() < .15 or lengths.max() > .55 or depth.max() < .001):
            continue
        palm = _palm_rotation(normals, depth, fps)
        target = depth.copy()
        turning = _norm((palm - np.eye(3)).reshape(n, -1)) > 1e-5
        pitch = np.zeros(n)
        roll = np.zeros(n)
        for t in np.flatnonzero(turning):
            xyz = coords(t)
            wrist = points[t, 2]
            # Estimate the slope of the underside from proximal and distal
            # contact patches, accounting for the thickness of the glove.
            hand = (xyz[indices]-wrist) @ palm[t].T
            direction = _unit((palm[t] @ forward[t]) * [1., 1., 0.])
            along = hand @ direction
            length = along.max()
            near = along < .42 * length
            far = along > .78 * length
            if length > .065 and near.any() and far.any():
                pitch[t] = np.arctan2(hand[far,2].min()-hand[near,2].min(), .73*length)
                transverse = hand @ np.cross([0.,0.,1.], direction)
                left, right = transverse < -.02, transverse > .02
                if left.any() and right.any():
                    roll[t] = np.arctan2(hand[left,2].min()-hand[right,2].min(), .09)
        direction = _unit((palm @ forward[...,None])[...,0] * [1.,1.,0.])
        correction = _blur(np.clip(pitch, -.14, .26), .06*fps)
        palm = _swivel(np.cross(direction, [0.,0.,-1.]), correction) @ palm
        twist = _blur(np.clip(roll, -.13, .13), .06*fps)
        palm = _swivel(direction, twist) @ palm
        turning |= (abs(correction) + abs(twist)) > 1e-5
        for t in np.flatnonzero(turning):
            xyz = coords(t)
            wrist = points[t, 2]
            target[t] = -((xyz[indices]-wrist) @ palm[t, 2]).min()-wrist[2]
        lift = _envelope(target, fps)
        active = (lift > 1e-5) | turning
        if not active.any() or lift.max() > .65*lengths.sum(1).min():
            continue
        palm_axis = (palm @ forward[...,None])[...,0]
        # On deep, prolonged support keep the loaded wrist outside the knee.
        line = points[:,2] - points[:,0]
        line[:,2] += lift
        lateral_gap = _dot(outward, line)
        room = np.maximum(0., np.sqrt(np.maximum(0.,
            (.992*lengths.sum(1))**2 - _dot(line,line) + lateral_gap**2)) - lateral_gap)
        extra = np.clip(width + .178, 0., .42*lengths.sum(1))
        near = (points[:,2,2] < .24) & turning.any()
        weight = np.minimum(1., 1.65*_blur((turning | near).astype(float), .17*fps))
        # When approaching the floor with an almost straight arm the wrist
        # can swing outward on the original reach sphere. A small vertical
        # arc provides cuff clearance without stretching or snapping the elbow.
        approach = np.clip((points[:,2,2] - .07)/.105, 0., 1.)
        cap = room + .092*approach
        space = np.minimum(cap, extra*weight)
        for _ in range(3):
            space = np.minimum(cap, _blur(space, .043*fps))
        extended = (space > room) & (line[:,2] < -.25)
        if extended.any():
            xy = (line + outward*space[:,None])[:, :2]
            reach = np.sqrt(np.maximum(0., (.988*lengths.sum(1))**2 - _dot(xy,xy)))
            arc = np.where(extended, -line[:,2]-reach, 0.)
            target = np.where(extended, np.maximum(target, lift + arc), target)
            lift = _envelope(target, fps)
        for iteration in range(2):
            lateral = outward * space[:,None]
            active = (lift > 1e-5) | turning | (space > 1e-5)
            ik = _arm_ik(points, lift, palm_axis, fps, lateral)
            if ik is None:
                space[:] = 0.
                active = (lift > 1e-5) | turning
                ik = _arm_ik(points, lift, palm_axis, fps, np.zeros_like(lateral))
            if ik is None or iteration:
                break
            # A long sleeve can extend below the hand support patch.
            for t in np.flatnonzero(active & (points[:,2,2]+lift < .12)):
                xyz = coords(t)
                cuff = xyz[regions[side][0]] - points[t,2]
                need = -(cuff @ ik[t,1,2]).min()-points[t,2,2]
                target[t] = max(target[t], min(need,lift[t]+.025))
            if (target <= lift - .0009).all():
                break
            lift = _envelope(target, fps)
        if ik is None or not np.isfinite(ik).all() or lift.max() > .65*lengths.sum(1).min():
            continue
        delta = np.concatenate((ik, palm[:, None]), axis=1)
        keys = _keys(channels[side], rotations, delta, active)
        saved = []
        for f, _ in keys:
            v = np.empty(n*2)
            f.keyframe_points.foreach_get('co', v)
            saved.append((f, v))
        ids = np.flatnonzero(active)
        before = np.asarray([guard(coords(t)) for t in ids])
        keep = False
        try:
            _set_curves(keys)
            after = []
            remaining = []
            for t in ids:
                xyz = coords(t)
                after.append(guard(xyz))
                remaining.append(-xyz[indices, 2].min())
            after = np.array(after)
            if ((after > 0) & (before == 0)).any() or max(remaining) > .001:
                continue
            result[label] = dict(frames=int((depth > .001).sum()), depth_mm=float(depth.max()*1000),
                                 lift_mm=float(lift.max()*1000), remaining_mm=max(0., float(max(remaining)*1000)))
            keep = True
        finally:
            if not keep:
                _set_curves(saved)
    return result
