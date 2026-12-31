"""Conservative floor clearance for knees on baked Fusion mannequins."""
import numpy as np

from .fusion_clearance import (_channels, _coordinates, _keys, _norm, _set_curves,
                               _swivel, _unit)


def _request(vertices, points, extended=False, *, cc=False):
    """Minimum swivel to clear the knee, about hip–ankle with a strict angle budget."""
    hip, knee, foot = points
    near = vertices[_norm(vertices - knee) < .17]
    if not len(near) or near[:, 2].min() >= -.001:
        return 0.
    axis = _unit(foot - hip)
    rel = near - hip
    radial = rel[:, 2] - axis[2]*(rel @ axis)
    tangent = np.cross(axis, rel)[:, 2]
    limit = (38. if cc else 24.5) if extended else 12.
    grid = np.deg2rad(np.arange(.25, limit + .1, .25)) * (1 if np.median(tangent) >= 0 else -1)
    z = near[:, 2]
    possible = (z + (np.cos(grid[:, None]) - 1)*radial + np.sin(grid[:, None])*tangent).min(axis=1)
    # Leave room for the subsequent two-hand support solve on CC rigs.
    clearance = (.002 if cc else .0002) if extended else .001
    reached = np.flatnonzero(possible > clearance)
    if len(reached):
        return grid[reached[0]]
    if extended:
        return 0.
    # Only accept a partial correction if a meaningful improvement is possible.
    return grid[possible.argmax()] if possible.max() > z.min() + .002 else 0.


def _envelope(theta, fps, extended=False, *, cc=False):
    """Bound ease-in/out speed even when a collision starts abruptly."""
    seconds = (.76 if cc else .49) if extended else .24
    radius = max(3, int(np.ceil(fps * seconds)))
    result = np.zeros_like(theta)
    for i in np.flatnonzero(theta):
        s = slice(max(0, i-radius), min(len(theta), i+radius+1))
        d = np.abs(np.arange(s.start, s.stop) - i) / radius
        value = theta[i]*(1.-d*d*(3.-2.*d))
        result[s] = np.where(np.abs(value) > np.abs(result[s]), value, result[s])
    unsafe = np.abs(np.diff(result))*fps > np.deg2rad(76.)
    if unsafe.any():
        if extended:
            # The caller retries the original smaller-angle solve for all
            # requests if an experimental larger-angle pass is unsafe.
            return np.zeros_like(result)
        # A conflicting bend can invalidate its whole ease, but not another
        # contact separated by an exact return to the original pose. Test
        # both boundary steps too; dropping a whole island at zero cannot
        # introduce a new jerk in a surviving island.
        islands = np.flatnonzero(np.diff(np.r_[False, result != 0., False])).reshape(-1, 2)
        for start, end in islands:
            if unsafe[max(0, start-1):end].any():
                result[start:end] = 0.
    return result


def _regions(arm, meshes, names, side):
    # The UE5 surface uses helper bones instead of the animated calf.
    leg, foot = [], []
    for mesh in meshes:
        groups = {}
        for group in mesh.vertex_groups:
            bone = arm.pose.bones.get(group.name)
            while bone and bone.name not in names:
                bone = bone.parent
            groups[group.index] = bone.name if bone else None
        for vertex in mesh.data.vertices:
            role = groups.get(max(vertex.groups, key=lambda g: g.weight).group) if vertex.groups else None
            leg.append(role in (names[1+side], names[4+side]))
            foot.append(role in (names[7+side], names[10+side]))
    return np.flatnonzero(leg), np.flatnonzero(foot)


def apply(scene, arm, meshes, names, fps, low, *, cc=False):
    """Only try frames where the actual evaluated mesh crossed the floor."""
    import bpy
    report = {}
    n = scene.frame_end
    buffers = [np.empty(3*len(m.data.vertices), dtype='f') for m in meshes]
    dg = bpy.context.evaluated_depsgraph_get()
    for side, label in enumerate(('left', 'right')):
        frames = np.flatnonzero(low[side] < .11)
        if not len(frames):
            continue
        chain = [arm.pose.bones.get(names[j+side]) for j in (1, 4, 7)]
        if (any(not b or b.constraints or b.rotation_mode != 'QUATERNION'
                or not b.bone.use_inherit_rotation for b in chain)
                or any(chain[j].parent != chain[j-1] for j in (1, 2))):
            continue
        channels = _channels(arm, [chain], n)
        if not channels:
            continue
        leg, foot = _regions(arm, meshes, names, side)
        if not len(leg) or not len(foot):
            continue
        points = np.zeros((n, 3, 3))
        rotations = np.zeros((n, 3, 3, 3))
        theta = np.zeros(n)

        def sample(t):
            scene.frame_set(int(t)+1)
            p = np.array([arm.matrix_world @ b.head for b in chain])
            r = np.array([(arm.matrix_world @ b.matrix).to_3x3().normalized() for b in chain])
            v = _coordinates(meshes, buffers, dg)
            return p, r, v[leg], v[foot]

        extra = np.zeros(n)
        for t in frames:
            p, _, vertices, _ = sample(t)
            theta[t] = _request(vertices, p)
            if abs(theta[t]) >= np.deg2rad(12.):
                angle = _request(vertices, p, extended=True, cc=cc)
                if abs(angle) > np.deg2rad(12.):
                    extra[t] = angle
        # Try a longer ease only if the small swivel cannot clear the floor.
        # Roll back to the original 12 degree pass on any safety violation.
        for extended in ((True, False) if extra.any() else (False,)):
            requested = np.where(extra, extra, theta) if extended else theta
            desired = _envelope(requested, fps, extended, cc=cc)
            active = np.abs(desired) > 1e-5
            if not active.any():
                continue
            originals = {}
            for t in np.flatnonzero(active):
                p, r, c, b = sample(t)
                points[t], rotations[t] = p, r
                support = b[:, 2] < b[:, 2].min() + .02
                originals[t] = (float(c[:, 2].min()), support, b[support])
            axis = points[:, 2] - points[:, 0]
            delta = _swivel(axis, desired)
            shift = points[:, 1] - points[:, 0]
            moved = _norm((delta @ shift[:, :, None])[:, :, 0] - shift)
            if (moved.max() > (.12 if cc and extended else .08) or not np.isfinite(moved).all()
                    or not np.allclose(rotations[active].swapaxes(-1, -2) @ rotations[active],
                                       np.eye(3), atol=2e-4)):
                continue
            keys = _keys(channels[0], rotations, np.stack((delta, delta), axis=1), active)
            backup = [(curve, np.array([tuple(k.co) for k in curve.keyframe_points]).ravel())
                      for curve, _ in keys]
            accepted = False
            try:
                _set_curves(keys)
                before, after, drift = np.inf, np.inf, 0.
                for t, (height, support, sole) in originals.items():
                    p, r, c, b = sample(t)
                    gap = float(c[:, 2].min())
                    offsets = _norm(b[support] - sole)
                    if cc:
                        # The sides of a CC heel are partly skinned to the calf.
                        # Bound this flex separately from the contact patch.
                        if offsets.max() > .004 or abs(b[:, 2].min() - sole[:, 2].min()) > .001:
                            break
                        offsets = offsets[sole[:, 2] < sole[:, 2].min() + .005]
                    drift = max(drift, float(offsets.max()))
                    if (gap < min(0., height) - .0001 or drift > .001
                            or _norm(p[2] - points[t, 2]) > .0001
                            or not np.allclose(r[2], rotations[t, 2], atol=2e-4)):
                        break
                    before, after = min(before, height), min(after, gap)
                else:
                    if after - before > .001 and (not extended or after > 0.):
                        report[label] = dict(frames=int(active.sum()), before_mm=before*1000,
                                             after_mm=after*1000, sole_shift_mm=drift*1000,
                                             maximum_deg=round(float(np.rad2deg(abs(desired).max())), 4),
                                             knee_shift_mm=float(moved.max()*1000))
                        accepted = True
            finally:
                if not accepted:
                    _set_curves(backup)
            if accepted:
                break
    return report
