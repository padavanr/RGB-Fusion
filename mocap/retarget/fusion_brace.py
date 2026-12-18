"""Two-hand floor support for short-reach characters during a leg kick-back."""
import numpy as np

from .fusion_clearance import (_align, _cc_legs, _channels, _coordinates, _dot, _guard, _keys,
                               _norm, _overlap, _parts, _regions, _set_curves, _solve, _swivel, _unit)
from .fusion_floor import _blur, _feet

_UP = np.array([0., 0., 1.])


def _windows(y, fps):
    wrists = y[:, 20:22]
    above = (y[:, 16:18]-wrists).min(1) > .16
    near = (wrists.max(1) < .24) & above
    for a, b in np.flatnonzero(np.diff(np.r_[False, near, False])).reshape(-1, 2):
        if b-a < max(7, round(.65*fps)):
            continue
        low = wrists[a:b].max(1)
        for start, stop in np.flatnonzero(np.diff(np.r_[False, low < .105, False])).reshape(-1, 2):
            if stop-start >= max(4, round(.24*fps)) and low[start:stop].min() <= .015:
                yield int(a), int(b)
                break


def _fit(local, span):
    # Find a plane supported by the heel of the palm and the finger pads.
    slopes = np.linspace(-.30, .30, 41)
    directions = _unit(np.array([(x, y, 1.) for x in slopes for y in slopes]))
    # Chunk large meshes to keep this independent of total vertex count.
    def bottom(points):
        return np.maximum.reduce([(points[j:j+512] @ directions.T).max(0)
                                  for j in range(0, len(points), 512)])

    low = bottom(local)
    error = np.zeros_like(low)
    for mask in [(local[:, 0] < .43*span) & (np.abs(local[:, 1]) < .29*span)] + [
            (local[:, 0] > 1.45*span) & (np.abs(local[:, 1]-y*span) < .125*span)
            for y in [-.35, -.115, .115, .35]]:
        if mask.any():
            error += (5. if local[mask, 0].mean() < .5*span else 1.)*(low - bottom(local[mask]))**2
    i = np.argmin(error)
    return _align(directions[i:i+1], _UP[None])[0], low[i]+.0017


def _clear_head(leg, change, mask, head, weight, fps):
    """Swivel a folded CC knee away from the head without moving the ankle."""
    from .fusion_knee import _envelope

    segments = (change @ np.diff(leg, axis=1)[..., None])[..., 0]
    knee = leg[:, 0] + segments[:, 0]
    axis = _unit(segments.sum(1))
    tangent = np.cross(axis, segments[:, 0])
    slope = _dot(tangent, _unit(knee - head))
    depth = np.maximum(0., .16 - _norm(knee - head))
    request = np.minimum(np.deg2rad(9.), depth / np.maximum(.15, abs(slope))) * np.sign(slope)
    request[~mask] = 0.
    if not request.any():
        return change, mask
    turn = _envelope(request, fps) * weight
    if np.max(abs(np.diff(turn)), initial=0.) * fps > np.deg2rad(76.):
        return change, mask
    return _swivel(axis, turn)[:, None] @ change, mask | (abs(turn) > 1e-5)


def apply(arm, rig, data, fps):
    """Only invoked after sustained open-hand support was confirmed on a fresh bake."""
    import bpy
    scene = bpy.context.scene
    current = scene.frame_current
    try:
        return _brace(arm, rig, data, fps)
    finally:
        scene.frame_set(current)


def _brace(arm, rig, data, fps):
    import bpy
    from .blender_bake import curves
    from mathutils import Matrix, Quaternion

    scene = bpy.context.scene
    names = data['names'].tolist()
    cc = _cc_legs(names)
    mapping = rig.get('semantic', {}).get('easy_fingers') or {}
    root = rig.get('trajectory_root', names[0])
    bones = arm.pose.bones
    chain = [[bones[names[j]] for j in indices] for indices in
             [[3, 12], [3, 16, 18, 20], [3, 17, 19, 21], [1, 4, 7], [2, 5, 8]]]
    n = scene.frame_end
    channels = _channels(arm, chain, n)
    loc = bones[root].path_from_id('location')
    location = sorted([f for f in curves(arm.animation_data.action) if f.data_path == loc],
                      key=lambda f: f.array_index)
    if not channels or len(location) != 3 or any(len(f.keyframe_points) != n for f in location):
        return {}
    fingers = [[mapping.get(label+'Hand'+d+'1') for d in ('Index', 'Middle', 'Ring', 'Pinky')]
               for label in ('Left', 'Right')]
    if not all(name and name in bones for group in fingers for name in group):
        return {}
    meshes = [o for o in scene.objects if o.type == 'MESH' and any(
        m.type == 'ARMATURE' and m.object == arm and m.show_viewport for m in o.modifiers)]
    parents = {b.name: b.parent.name if b.parent else None for b in bones}
    body = _regions(meshes, _parts(parents, names))
    fore = _regions(meshes, _parts(parents, names, True), True)
    feet = _feet(meshes, parents, names)
    lower = {}
    for name in parents:
        ancestor = name
        while ancestor and ancestor not in names:
            ancestor = parents[ancestor]
        j = names.index(ancestor) if ancestor else -1
        lower[name] = {1:0, 4:0, 7:0, 10:0, 2:1, 5:1, 8:1, 11:1, 20:2, 21:3}.get(j, 4)
    legs = _regions(meshes, lower)
    if not len(feet) or not (body and fore and legs):
        return {}
    dg = bpy.context.evaluated_depsgraph_get()
    buffers = [np.empty(3*len(mesh.data.vertices), dtype='f') for mesh in meshes]
    points = np.zeros((n, 22, 3))
    rotations = np.zeros((n, 22, 3, 3))
    basis = np.zeros((n, 2, 3, 3))
    gap = np.zeros((n, 2))
    clearance = np.zeros(n)
    result = []
    previous_stop = 0
    for a, b in _windows(data['points'][:, :, 1], fps):
        # Ease into and out of a fixed support, keeping adjacent events separate.
        ramp = max(3, round(.19*fps))
        lead = round(.13*fps)
        start, stop = max(previous_stop, a-lead+1), min(n, b+lead-1)
        t = np.arange(n)
        w = np.minimum(t-a+lead, b-1-t+lead).astype(float)/ramp
        w = np.clip(w, 0., 1.)
        w[:start] = 0.
        w *= w*(3.-2*w)
        active = w > 0
        plants = {}
        for t in range(start, stop):
            scene.frame_set(t+1)
            xyz = _coordinates(meshes, buffers, dg)
            if xyz is None:
                return result
            clearance[t] = xyz[feet, 2].min()
            if cc and clearance[t] < .005:
                contact = feet[xyz[feet, 2] < .005]
                if len(contact) > 256:
                    contact = contact[np.linspace(0, len(contact)-1, 256, dtype=int)]
                plants[t] = contact, xyz[contact]
            for j, name in enumerate(names):
                points[t, j] = arm.matrix_world @ bones[name].head
                rotations[t, j] = (arm.matrix_world @ bones[name].matrix).to_3x3().normalized()
            for i, group in enumerate(fingers):
                bases = np.array([tuple(arm.matrix_world @ bones[name].head) for name in group])
                fwd = _unit(bases[1:3].mean(0)-points[t, 20+i])
                down = (1-2*i)*_unit(np.cross(fwd, bases[0]-bases[-1]))
                basis[t, i] = np.column_stack((fwd, np.cross(down, fwd), down))
                gap[t, i] = xyz[fore[2+i][0], 2].min()
        if np.sum((gap[a:b].min(1) > .035) & (clearance[a:b] > .04)) < max(2, round(.08*fps)):
            continue
        # A cartwheel, hand walk or turn is not stationary bilateral support.
        line = points[start:stop, 16]-points[start:stop, 17]
        line[:, 2] = 0.
        if (np.max(_norm(np.ptp(points[a:b, 20:22, :2], axis=0))) > .42
                or np.min(_unit(line) @ _unit(np.median(line, axis=0))) < .80
                or np.min(np.linalg.det(basis[active])) < .99):
            continue
        mid = (a+b)//2
        scene.frame_set(mid+1)
        xyz = _coordinates(meshes, buffers, dg)
        shoulder = points[:, 16:18]
        front = _unit(np.cross(np.median(shoulder[a:b, 0]-shoulder[a:b, 1], axis=0), _UP))
        left = np.cross(_UP, front)
        center = np.median(shoulder[a:b].mean(1), axis=0)
        width = .5*np.median(_norm(shoulder[a:b, 0]-shoulder[a:b, 1])) + .126
        targets, palms, spans = [], [], []
        for i, group in enumerate(fingers):
            wrist = points[mid, 20+i]
            span = np.mean([_norm(np.array(arm.matrix_world @ bones[name].head)-wrist) for name in group])
            local = (xyz[fore[2+i][0]]-wrist) @ basis[mid, i]
            tilt, height = _fit(local, span)
            outward = (1-2*i)*left
            aim = _unit(front+.12*outward)
            target = center+.022*front+width*outward
            target[2] = height
            targets.append(target)
            spans.append(span)
            palms.append(np.column_stack((aim, np.cross(-_UP, aim), -_UP)) @ tilt @ basis[:, i].transpose(0, 2, 1))

        target = np.array(targets)
        t = np.arange(n)
        if not (.025 < min(spans) and max(spans) < .19):
            continue
        reach = _norm(points[:, 18:20]-shoulder)+_norm(points[:, 20:22]-points[:, 18:20])
        pivot = points[:, 3:4]
        # In flight retain a portion of the foot arc. While grounded the
        # knees absorb the drop and both ankle targets stay in world space.
        free = .65*np.maximum(0., clearance-.012)
        allowed = np.minimum(free+.115, .24)

        def tilted(q):
            return pivot+(shoulder-pivot) @ _swivel(left, q).transpose(0, 2, 1)

        def needed(q):
            dist = tilted(q)-target
            return np.maximum(0., np.max(dist[:, :, 2]-np.sqrt(np.maximum(
                0., (.983*reach)**2 - _dot(dist[:, :, :2], dist[:, :, :2]))), axis=1))

        # Only tilt the spine for residual reach after flexion and translation.
        lo = np.zeros(n)
        hi = np.full(n, .62)
        for _ in range(10):
            trial = (lo+hi)*.5
            ok = needed(trial) <= allowed
            lo, hi = np.where(ok, lo, trial), np.where(ok, trial, hi)
        q = hi*active*(needed(np.zeros(n)) > allowed)
        for _ in range(4):
            q = np.maximum(q, _blur(q, .045*fps))
        drop = np.minimum(allowed, needed(q))*active
        for _ in range(4):
            drop = np.minimum(allowed, np.maximum(drop, _blur(drop, .05*fps)))*active
        flex = np.maximum(drop-free, 0.)
        shift = -(w*drop)[:, None]*_UP
        Q = _swivel(left, q*w)
        keys = _keys(channels[0], rotations[:, [3, 12]], Q[:, None], active)
        base = np.asarray(arm.matrix_world @ arm.data.bones[root].matrix_local)[:3, :3]
        delta = shift @ np.linalg.inv(base).T
        for i, f in enumerate(location):
            values = np.array([k.co[1] for k in f.keyframe_points])+delta[:, i]
            keys.append((f, np.column_stack((t+1, values)).ravel()))
        for i in range(2):
            indices = [1+i, 4+i, 7+i]
            leg = points[:, indices]
            change, mask = _solve(leg, (w*flex)[:, None]*_UP)
            if cc and mask.any():
                # The neck is counter-rotated. Head and knee share the root shift.
                head = points[:, 15] + ((Q - np.eye(3)) @ (points[:, 12] - pivot[:, 0])[..., None])[..., 0]
                change, mask = _clear_head(leg, change, mask, head, w, fps)
            if mask.any():
                keys.extend(_keys(channels[3+i], rotations[:, indices], change, mask))

        for i, palm in enumerate(palms):
            old_s, old_e, old_w = points[:, [16+i, 18+i, 20+i]].transpose(1, 0, 2)
            s = tilted(q*w)[:, i]+shift
            u, v = old_e-old_s, old_w-old_e
            length_u, length_v = _norm(u), _norm(v)
            goal = old_w+w[:, None]*(target[i]-old_w)
            hand = np.broadcast_to(np.eye(3), palm.shape).copy()
            hand[active] = [np.asarray(Quaternion().slerp(Matrix(M.tolist()).to_quaternion(), float(x)).to_matrix())
                            for M, x in zip(palm[active], w[active])]
            # During approach and release the fingers are still uncurling.
            for j in np.flatnonzero(active & ((w < 1.) | (np.minimum(t-a, b-1-t) < .25*fps))):
                scene.frame_set(int(j+1))
                skin = _coordinates(meshes, buffers, dg)[fore[2+i][0]]-old_w[j]
                if w[j] >= .99:
                    patch = skin @ basis[j, i]
                    tilt, h = _fit(patch, spans[i])
                    aim = _unit(front+.12*(1-2*i)*left)
                    hand[j] = np.column_stack((aim, np.cross(-_UP, aim), -_UP)) @ tilt @ basis[j, i].T
                    goal[j, 2] = h
                # A rotating finger follows an arc between FBX keys. Give it
                # extra clearance only on approach and release.
                margin = .0038*min(1., 5*w[j], 16*(1.-w[j]))
                goal[j, 2] += max(0., .0017+margin-(skin @ hand[j, 2]).min()-goal[j, 2])
            axis = _unit(goal-s)
            length = np.minimum(.995*reach[:, i], _norm(goal-s))
            pole = (1-2*i)*left-.55*front
            old = _unit(old_w-old_s)
            radial = _unit(u-_dot(u, old)[:, None]*old)
            blend = np.minimum(w*1.8, 1.)[:, None]
            bend = radial*(1.-blend)+_unit(pole)*blend
            perp = _unit(bend-_dot(bend, axis)[:, None]*axis)
            along = (length**2+length_u**2-length_v**2)/np.maximum(2*length, 1e-8)
            e = s+along[:, None]*axis+np.sqrt(np.maximum(0., length_u**2-along**2))[:, None]*perp
            wrist = s+length[:, None]*axis
            d = np.stack((Q, _align(u, e-s), _align(v, wrist-e), hand), axis=1)
            # Skip the shared spine channels, already keyed above.
            keys.extend(_keys(channels[i+1], rotations[:, [3, 16+i, 18+i, 20+i]], d, active)[4:])
        saved = [(f, np.array([tuple(k.co) for k in f.keyframe_points]).ravel()) for f, _ in keys]
        accepted = False
        try:
            if not all(np.isfinite(values).all() for _, values in keys):
                continue
            _set_curves(keys)
            after = []
            for t in range(start, stop):
                scene.frame_set(t+1)
                xyz = _coordinates(meshes, buffers, dg)
                if (xyz is None or not np.isfinite(xyz).all() or xyz[:, 2].min() < -.001
                        or _guard(xyz, fore, body).any() or _overlap(xyz, fore[2], fore[3])
                        or any(_overlap(xyz, leg, part) for leg in legs[:2] for part in fore+[body[0]])):
                    break
                if clearance[t] <= .012 and any(
                        _norm(np.asarray(arm.matrix_world @ bones[names[j]].head)-points[t, j]) > .001
                        for j in (7, 8, 10, 11)):
                    break
                if t in plants:
                    contact, original = plants[t]
                    if _norm(xyz[contact] - original).max() > .001:
                        break
                if w[t] == 1.:
                    after.append([xyz[hand[0], 2].min() for hand in fore[2:]])
            else:
                if after and np.max(after) < .015:
                    accepted = True
                    previous_stop = stop
                    result.append(dict(first=a+1, last=b, locked=len(after),
                                       drop_mm=float(1000*np.max(w*drop)),
                                       gap_mm=float(1000*np.max(after))))
        finally:
            if not accepted:
                _set_curves(saved)
    return result
