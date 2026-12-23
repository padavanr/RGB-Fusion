"""Skinned hand clearance against the head, neck and chest after a Fusion bake (Blender only)."""
import numpy as np


def _norm(v):
    return np.linalg.norm(v, axis=-1)


def _unit(v):
    return v / np.maximum(_norm(v)[..., None], 1e-10)


def _dot(a, b):
    return np.sum(a * b, axis=-1)


def _align(a, b):
    a, b = _unit(a), _unit(b)
    i, j, k = np.cross(a, b).T
    skew = np.zeros((len(a), 3, 3))
    skew[:, 0, 1], skew[:, 1, 0] = -k, k
    skew[:, 1, 2], skew[:, 2, 1] = -i, i
    skew[:, 2, 0], skew[:, 0, 2] = -j, j
    return np.eye(3) + skew + (skew @ skew) / np.maximum(1e-8, 1 + _dot(a, b))[:, None, None]


def _solve(points, move):
    """Two rigid segments, preserving the original bend plane by parallel transport."""
    s, e, w = points.transpose(1, 0, 2)
    u, v = _norm(e - s), _norm(w - e)
    a = w - s
    pole = e - s - _unit(a) * _dot(_unit(a), e - s)[:, None]
    # Avoid an arbitrary bend plane for folded or fully extended arms.
    fade = np.clip(np.minimum((_norm(a) - .07) / .04, (_norm(pole) - .012) / .04), 0., 1.)
    b = a + move * fade[:, None]
    dist = np.clip(_norm(b), np.abs(u - v) + 1e-7, u + v - 1e-7)
    direction = _unit(b)
    along = (dist**2 + u**2 - v**2) / np.maximum(2 * dist, 1e-8)
    height = np.sqrt(np.maximum(0., u**2 - along**2))
    side = (_align(a, b) @ _unit(pole)[:, :, None])[:, :, 0]
    new_e = s + direction * along[:, None] + side * height[:, None]
    new_w = s + direction * dist[:, None]
    active = (fade > 0) & (_norm(move) > 1e-6)
    result = np.stack((_align(e - s, new_e - s), _align(w - e, new_w - new_e)), axis=1)
    result[~active] = np.eye(3)
    return result, active


def _smooth(depth, normal, fps, limit=.05):
    """Fit smooth translations satisfying unilateral plane constraints, in metres.

    The Gaussian kernel makes the correction taper both before and after a
    collision. Banded dual coordinate updates keep memory linear in clip length.
    """
    ids = np.flatnonzero(depth > 0)
    out = np.zeros_like(normal)
    if not len(ids):
        return out
    sigma = max(1., .07 * fps * (limit / .05))
    radius = int(np.ceil(5 * sigma))
    kernel = np.exp(-.5 * (np.arange(-radius, radius + 1) / sigma)**2)
    # Opposite normals a few frames apart indicate an ambiguous side of the
    # head. Fitting both would make the wrist jump through the head.
    conflict = np.zeros(len(ids), dtype=bool)
    for j, t in enumerate(ids):
        hi = np.searchsorted(ids, t + sigma, side='right')
        opposite = (normal[ids[j + 1:hi]] @ normal[t]) < -.5
        if opposite.any():
            conflict[j] = True
            conflict[j + 1:hi] |= opposite
    ids = ids[~conflict]
    if not len(ids):
        return out
    neighbors = []
    for t in ids:
        sl = slice(*np.searchsorted(ids, (t - radius, t + radius + 1)))
        neighbors.append((sl, kernel[ids[sl] - t + radius] * (normal[ids[sl]] @ normal[t])))
    alpha = np.zeros(len(ids))
    residual = np.minimum(limit, depth[ids] + .0015)
    for _ in range(48):
        change = 0.
        for j, (sl, column) in enumerate(neighbors):
            step = max(-alpha[j], residual[j])
            if step:
                alpha[j] += step
                residual[sl] -= step * column
                change = max(change, abs(step))
        if change < 1e-6:
            break
    for t, weight in zip(ids, alpha):
        if weight:
            lo, hi = max(0, t - radius), min(len(out), t + radius + 1)
            out[lo:hi] += kernel[lo - t + radius:hi - t + radius, None] * weight * normal[t]
    out /= np.maximum(1., _norm(out) / limit)[:, None]
    # Smooth only exceptional runs. The averaging window grows with the
    # offset limit to cap the mean correction speed at 0.5 m/s.
    if (_norm(np.diff(out, axis=0)) * fps > .5).any():
        half = int(np.ceil(2 * limit * fps))
        window = np.full(2 * half + 1, 1. / (2 * half + 1))
        moving = _norm(out) > 0
        for lo, hi in np.flatnonzero(np.diff(np.r_[False, moving, False])).reshape(-1, 2):
            seq = out[lo:hi]
            if (_norm(np.diff(seq, axis=0)) * fps > .5).any():
                for axis in seq.T:
                    axis[:] = np.convolve(np.pad(axis, half, mode='edge'), window, mode='valid')
    return out


def _moves(points, depth, normal, fps):
    """Raise the 5 cm limit locally for sustained contacts on a bent arm."""
    base = _smooth(depth, normal, fps)
    if not (depth > .0485).any():
        return base
    arms = np.diff(points, axis=1)
    lengths = _norm(arms)
    limit = min(.075, .13 * float(np.median(lengths.sum(1))))
    if limit <= .05:
        return base
    span = points[:, 2] - points[:, 0]
    target = _norm(span + normal * np.minimum(depth + .0015, limit)[:, None])
    safe = (target > np.abs(lengths[:, 0] - lengths[:, 1]) + .085) & (target < lengths.sum(1) - .035)
    near = safe & (depth > .035)
    reliable = near & (np.r_[False, near[:-1]] | np.r_[near[1:], False])
    deep = reliable & (depth > .0485)
    if not deep.any():
        return base
    needed = min(limit, float(depth[deep].max()) + .004)
    solve = _smooth(np.where(reliable, depth, np.minimum(depth, .0485)), normal, fps, needed)
    delta, _ = _solve(points, solve)
    proposed = (delta @ arms[..., None])[..., 0]
    # Check the achieved movement of both elbow and wrist, not only the IK goal.
    offsets = (proposed - arms).cumsum(axis=1)
    moving = (_norm(base) > 0) | (_norm(solve) > 0)
    for lo, hi in np.flatnonzero(np.diff(np.r_[False, moving, False])).reshape(-1, 2):
        section = slice(lo, hi)
        if not deep[section].any():
            continue
        if (_norm(offsets[section, 1] - solve[section])[deep[section]] > .0005).any():
            continue
        if (_dot(_unit(arms[section]), _unit(proposed[section])) < .94).any():
            continue
        window = offsets[max(0, lo - 2):hi + 2]
        if (_norm(np.diff(window, axis=0)) * fps > .5).any():
            continue
        if (_norm(np.diff(window, n=2, axis=0)) * fps**2 > 12.).any():
            continue
        base[section] = solve[section]
    return base


def _directions(count=256):
    z = (np.arange(count) + .5) * 2 / count - 1
    radius = np.sqrt(1 - z*z)
    phi = np.arange(count) * 2.39996323
    return np.array([radius * np.cos(phi), radius * np.sin(phi), z], dtype=np.float32).T.copy()


def _plane(head, hand, directions):
    # Find separating planes on the actual skin. Blend directions with nearly
    # identical costs to keep the correction stable at polygon edges.
    center = hand.mean(0) - head.mean(0)
    axes = directions[directions @ center > 0]
    if not len(axes):
        return 0., np.zeros(3)
    sep = (hand[::4] @ axes.T).min(0) - (head[::3] @ axes.T).max(0)
    best = axes[sep.argmax()]
    weight = np.exp((sep - sep.max()) / .003) * (axes @ best > .85)
    axis = _unit(weight @ axes)
    depth = (head @ axis).max() - (hand @ axis).min()
    return float(depth), axis


def _parts(parents, names, forearms=False):
    """Classify skin influences by nearest mapped ancestor, including helper bones."""
    from .mapping import PARENTS
    if len(names) != len(PARENTS) or len(set(names)) != len(names):
        return None
    if not all(name in parents for name in names):
        return None
    region = {name: 4 for name in names}
    mapped = ((18, 0), (19, 1)) if forearms else ((6, 1), (9, 1), (12, 0), (15, 0))
    for i, group in mapped + ((20, 2), (21, 3)):
        region[names[i]] = group
    for bone in parents:
        ancestor = parents[bone]
        seen = {bone}
        while ancestor is not None and ancestor not in region:
            if ancestor in seen or ancestor not in parents:
                return None
            seen.add(ancestor)
            ancestor = parents[ancestor]
        if bone in region:
            i = names.index(bone)
            if ancestor != (names[PARENTS[i]] if i else None):
                return None
    parts = dict(region)
    for bone in parents:
        ancestor = bone
        while ancestor is not None and ancestor not in parts:
            ancestor = parents[ancestor]
        parts[bone] = parts.get(ancestor, 4)
    return parts


def _regions(meshes, parts, forearms=False):
    """Join independently skinned meshes without joining or editing Blender objects."""
    triangles = [[] for _ in range(4)]
    base = 0
    for mesh in meshes:
        mesh.data.calc_loop_triangles()
        faces = np.array([tri.vertices[:] for tri in mesh.data.loop_triangles], dtype=int)
        count = len(mesh.data.vertices)
        if len(faces):
            weights = np.zeros((count, 5))
            groups = [parts.get(g.name, 4) for g in mesh.vertex_groups]
            for i, vertex in enumerate(mesh.data.vertices):
                for g in vertex.groups:
                    weights[i, groups[g.group]] += g.weight
            weights = weights[faces].sum(1)
            owner = weights.argmax(1)
            for i in range(4):
                triangles[i].append(base + faces[(owner == i) & (weights.max(1) > 0)])
        base += count
    regions = []
    for group in triangles:
        if not group:
            return None
        idx, inverse = np.unique(np.concatenate(group), return_inverse=True)
        regions.append((idx, inverse.reshape(-1, 3).tolist()))
    # Forearms share the wrist seam with the hand on the same side.
    # Only the opposite side participates in that collision test.
    for i, obstacle in enumerate(regions[:2]):
        hands = [regions[3-i]] if forearms else regions[2:]
        if any(np.intersect1d(obstacle[0], hand[0]).size for hand in hands):
            return None
    return regions


def _combine(depth, normal):
    """Minimum displacement satisfying two contact planes at the collar."""
    a, b = depth
    u, v = normal
    dot = float(u @ v)
    if a <= 0 or a <= dot * b:
        return b, v
    if b <= 0 or b <= dot * a:
        return a, u
    if dot < -.5:
        return 0., np.zeros(3)
    move = (u * (a - dot*b) + v * (b - dot*a)) / max(1e-8, 1. - dot*dot)
    return float(_norm(move)), _unit(move)


def _measure(scene, arm, meshes, regions, chains, low=None, knees=None):
    import bpy
    from mathutils.bvhtree import BVHTree

    n = scene.frame_end
    points = np.empty((2, n, 3, 3))
    rotations = np.empty((2, n, 3, 3, 3))
    depth = np.zeros((2, n))
    normal = np.zeros((2, n, 3))
    contacts = np.zeros((2, n, 2), dtype=bool)
    directions = _directions()
    buffers = [np.empty(3 * len(mesh.data.vertices), dtype='f') for mesh in meshes]
    dg = bpy.context.evaluated_depsgraph_get()
    for t in range(n):
        scene.frame_set(t + 1)
        xyz = _coordinates(meshes, buffers, dg)
        if xyz is None:
            return None
        if knees is not None and xyz[:, 2].min() < -.001:
            knee_bones, knee_heights = knees
            for side, bone in enumerate(knee_bones):
                knee_heights[side, t] = (arm.matrix_world @ bone.head).z
        parts = [xyz[idx] for idx, _ in regions]
        trees = {}
        for side, chain in enumerate(chains):
            points[side, t] = [arm.matrix_world @ b.head for b in chain]
            rotations[side, t] = [(arm.matrix_world @ b.matrix).to_3x3().normalized() for b in chain]
            hand = parts[side + 2]
            if len(hand) < 12:
                continue
            lo, hi = hand.min(0), hand.max(0)
            if low is not None:
                low[side, t] = lo[2]
            d = np.zeros(2)
            axes = np.zeros((2, 3))
            for i, body in enumerate(parts[:2]):
                if len(body) < 12 or np.any(body.max(0) < lo) or np.any(body.min(0) > hi):
                    continue
                for j in (i, side + 2):
                    if j not in trees:
                        trees[j] = BVHTree.FromPolygons(parts[j].tolist(), regions[j][1], all_triangles=True)
                if trees[i].overlap(trees[side + 2]):
                    contacts[side, t, i] = True
                    d[i], axes[i] = _plane(body, hand, directions)
            depth[side, t], normal[side, t] = _combine(d, axes)
    return points, rotations, depth, normal, contacts


def _channels(arm, chains, n):
    from .blender_bake import curves

    if not arm.animation_data or not arm.animation_data.action:
        return None
    all_curves = curves(arm.animation_data.action)
    result = []
    for chain in chains:
        group = []
        for bone in chain:
            path = bone.path_from_id('rotation_quaternion')
            obj = sorted([c for c in all_curves if c.data_path == path], key=lambda c: c.array_index)
            if len(obj) != 4 or any(len(c.keyframe_points) != n for c in obj):
                return None
            group.append(obj)
        result.append(group)
    return result


def _keys(channels, rotations, delta, active):
    from mathutils import Quaternion, Matrix

    result = []
    parent = np.tile(np.eye(3), (active.sum(), 1, 1))
    for j, obj in enumerate(channels):
        q = np.array([[k.co[1] for k in f.keyframe_points] for f in obj]).T
        basis = np.array([Quaternion(tuple(o)).to_matrix() for o in q[active]])
        # Counter-rotate the wrist unless an explicit palm rotation was
        # requested for a load-bearing hand. Finger channels stay intact.
        now = delta[active, j] if j < delta.shape[1] else np.tile(np.eye(3), (active.sum(), 1, 1))
        rw = rotations[active, j]
        new = basis @ rw.transpose(0, 2, 1) @ parent.transpose(0, 2, 1) @ now @ rw
        values = np.array([tuple(Matrix(x.tolist()).to_quaternion().normalized()) for x in new])
        values[_dot(values, q[active]) < 0] *= -1
        q[active] = values
        for i, f in enumerate(obj):
            result.append((f, np.column_stack((np.arange(len(q)) + 1, q[:, i])).ravel()))
        parent = now
    return result


def _swivel(axis, radians):
    """Swing the elbow around the shoulder–wrist line with both endpoints fixed."""
    axis = _unit(axis)
    axis = np.broadcast_to(axis, np.broadcast_shapes(axis.shape, np.shape(radians) + (3,)))
    skew = np.zeros(axis.shape[:-1] + (3, 3))
    x, y, z = np.moveaxis(axis, -1, 0)
    skew[..., 0, 1], skew[..., 1, 0] = -z, z
    skew[..., 0, 2], skew[..., 2, 0] = y, -y
    skew[..., 1, 2], skew[..., 2, 1] = -x, x
    a = np.asarray(radians)[..., None, None]
    return np.eye(3) + skew * np.sin(a) + (skew @ skew) * (1. - np.cos(a))


def _angle_path(hits, angles, fps):
    """Least angular adjustment with bounded velocity and an acceleration penalty."""
    n, m = hits.shape
    center = m // 2
    contact = hits[:, center] > 0
    if not contact.any() or n < 3:
        return np.zeros(n)
    occupied = hits > 0
    near = occupied.copy()
    near[:, 1:] |= occupied[:, :-1]
    near[:, :-1] |= occupied[:, 1:]
    cost = occupied * (1. + np.minimum(np.sqrt(hits / 600.), 1.2)) + near*.20
    cost[~contact] *= 5.
    cost[~contact, center] = 0.
    cost += .25 * (angles[None, :] / angles[-1])**2
    # A two-degree grid must still permit motion at high sampling rates.
    speed = (angles[None, :] - angles[:, None]) * min(fps, 60.)
    accel = (speed[None, :, :] - speed[:, :, None]) * min(fps, 60.)
    smooth = .06 * (speed / 120.)**2 + .04 * (accel / 1200.)**2
    smooth += (np.abs(speed) > 168.) * 1e4
    path = np.empty((n, m, m), dtype=np.uint8)
    last = np.broadcast_to(cost[0], (m, m))
    for t in range(1, n):
        trial = last[:, :, None] + smooth
        path[t] = np.argmin(trial, axis=0)
        last = np.min(trial, axis=0) + cost[t]
    chosen = np.zeros(n, dtype=int)
    chosen[-2:] = np.unravel_index(last.argmin(), last.shape)
    for t in range(n - 1, 1, -1):
        chosen[t - 2] = path[t, chosen[t - 1], chosen[t]]
    half = int(np.ceil(.13 * fps))
    kernel = np.exp(-.5 * (np.arange(-half, half+1) / max(.8, .039 * fps))**2)
    return np.convolve(np.pad(angles[chosen], half, mode='edge'), kernel/kernel.sum(), mode='valid')


def _trajectory(hits, angles, fps):
    """Solve only contact runs, with a quiet margin for easing in and out."""
    ids = np.flatnonzero(hits[:, len(angles)//2])
    path = np.zeros(len(hits))
    if not len(ids):
        return path
    # A single triangle at a seam should not shift the chosen elbow motion
    # by a frame. Average nearby angular costs without turning clear poses
    # into occupied ones or changing either endpoint of the angle range.
    smoothed = hits.astype(float)
    smoothed[:, 1:-1] = hits[:, 1:-1]*.75 + .125*(hits[:, :-2] + hits[:, 2:])
    smoothed[hits == 0] = 0.
    margin = max(3, round(.7*fps))
    for group in np.split(ids, np.flatnonzero(np.diff(ids) > 2*margin) + 1):
        lo, hi = max(0, group[0] - margin), min(len(hits), group[-1] + margin + 1)
        path[lo:hi] = _angle_path(smoothed[lo:hi], angles, fps)
    return path


def _limited_swivel(points, theta, fps):
    s, e, w = points.transpose(1, 0, 2)
    span = w - s
    radius = _norm(np.cross(_unit(span), e - s))
    fade = np.clip(np.minimum((_norm(span) - .08)/.05, (radius - .025)/.04), 0., 1.)
    angle = theta * fade
    for _ in range(3):
        rotation = _swivel(span, np.deg2rad(angle))
        elbow = (rotation @ (e - s)[..., None])[..., 0] - (e - s)
        scale = max(1., _norm(elbow).max() / .13,
                    _norm(np.diff(elbow, axis=0)).max() * fps / .6,
                    _norm(np.diff(elbow, n=2, axis=0)).max() * fps**2 / 10.)
        if scale <= 1.:
            return angle, rotation
        angle /= 1.02 * scale
    return np.zeros_like(theta), np.tile(np.eye(3), (len(points), 1, 1))


def _tree(vertices, faces):
    from mathutils.bvhtree import BVHTree
    return BVHTree.FromPolygons(vertices.tolist(), faces, all_triangles=True)


def _overlap(xyz, left, right):
    a, b = xyz[left[0]], xyz[right[0]]
    if not len(a) or not len(b) or np.any(a.max(0) < b.min(0)) or np.any(a.min(0) > b.max(0)):
        return 0
    return len(_tree(a, left[1]).overlap(_tree(b, right[1])))


def _guard(xyz, regions, body):
    # Check the final skinned result too. Interpolated elbow weights do not
    # necessarily follow a single rigid bone, particularly with layered clothing.
    fore = regions[:2]
    values = [_overlap(xyz, fore[i], regions[3-i]) for i in range(2)]
    values.append(_overlap(xyz, fore[0], fore[1]))
    for surface in body[:2]:
        values.extend(_overlap(xyz, group, surface) for group in regions)
    return np.asarray(values)


def _coordinates(meshes, buffers, dg):
    arrays = []
    for mesh, co in zip(meshes, buffers):
        ob = mesh.evaluated_get(dg)
        if len(ob.data.vertices) * 3 != len(co):
            return None
        ob.data.vertices.foreach_get('co', co)
        mat = np.asarray(ob.matrix_world, dtype='f')
        arrays.append(co.reshape(-1, 3) @ mat[:3, :3].T + mat[:3, 3])
    return arrays[0] if len(arrays) == 1 else np.concatenate(arrays)


def _crossed(scene, arm, meshes, regions, chains, channels, fps, body, remaining=None):
    """Only evaluated forearm–opposite hand intersections can initiate a swivel."""
    import bpy
    n = scene.frame_end
    grid = np.arange(-42., 42.1, 2.)
    center = len(grid) // 2
    points = np.empty((2, n, 3, 3))
    rotations = np.empty((2, n, 3, 3, 3))
    buffers = [np.empty(3 * len(mesh.data.vertices), dtype='f') for mesh in meshes]
    dg = bpy.context.evaluated_depsgraph_get()
    hits = np.zeros((2, n, len(grid)), dtype=np.int32)
    for t in range(n):
        scene.frame_set(t + 1)
        for side, chain in enumerate(chains):
            points[side, t] = [arm.matrix_world @ b.head for b in chain]
            rotations[side, t] = [(arm.matrix_world @ b.matrix).to_3x3().normalized() for b in chain]
        if _norm(points[0, t, 2] - points[1, t, 2]) > .68:
            continue
        xyz = _coordinates(meshes, buffers, dg)
        if xyz is None:
            return {}
        for side in range(2):
            s, e, w = points[side, t]
            if _norm(w - s) < .1 or _norm(np.cross(_unit(w - s), e - s)) < .045:
                continue
            idx, faces = regions[side]
            other, tris = regions[3 - side]
            fore, other = xyz[idx], xyz[other]
            if min(len(fore), len(other)) < 12:
                continue
            if np.any(fore.max(0) < other.min(0)) or np.any(fore.min(0) > other.max(0)):
                continue
            hand = _tree(other, tris)
            def count(vertices):
                return len(_tree(vertices, faces).overlap(hand))
            hits[side, t, center] = count(fore)
            if not hits[side, t, center]:
                continue
            for j, matrix in enumerate(_swivel(w - s, np.deg2rad(grid))):
                if j != center:
                    hits[side, t, j] = count((fore - s) @ matrix.T + s)
    if remaining is not None:
        remaining[:] = hits[:, :, center]
    result = {}
    pending = []
    changed = np.zeros(n, dtype=bool)
    for side, label in enumerate(('left', 'right')):
        if not (hits[side, :, center] >= 3).any():
            continue
        theta = _trajectory(hits[side], grid, fps)
        theta, rot = _limited_swivel(points[side], theta, fps)
        active = abs(theta) > .0001
        if not active.any():
            continue
        changed |= active
        data = _keys(channels[side], rotations[side], np.stack([rot, rot], axis=1), active)
        pending.extend(data)
        result[label] = {'contacts': int((hits[side, :, center] > 0).sum()), 'swivel_deg': float(abs(theta).max())}
    if not pending:
        return {}
    frames = np.flatnonzero(changed)
    def inspect():
        counts = []
        for t in frames:
            scene.frame_set(int(t) + 1)
            xyz = _coordinates(meshes, buffers, dg)
            if xyz is None:
                return None
            counts.append(_guard(xyz, regions, body))
        return np.asarray(counts)
    before = inspect()
    if before is None:
        return {}
    old = []
    try:
        for curve, values in pending:
            saved = np.empty_like(values)
            curve.keyframe_points.foreach_get('co', saved)
            old.append((curve, saved))
            curve.keyframe_points.foreach_set('co', values)
            curve.update()
        after = inspect()
        if after is None or ((after > 0) & (before == 0)).any():
            return {}
        if (after[:, :2].sum(0) > before[:, :2].sum(0)).any():
            return {}
        if after[:, :2].sum() >= before[:, :2].sum():
            return {}
        if (after[:, :2] > 0).sum() > (before[:, :2] > 0).sum():
            return {}
        result['before_pairs'] = int(before[:, :2].sum())
        result['after_pairs'] = int(after[:, :2].sum())
        if remaining is not None:
            remaining[:, frames] = after[:, :2].T
        old.clear()
        return result
    finally:
        for curve, values in old:
            curve.keyframe_points.foreach_set('co', values)
            curve.update()


def _wrist_span(xyz, regions, joints):
    """Estimate combined cuff radii from local skin, avoiding fingertips and loose cloth."""
    span = 0.
    for side, (_, elbow, wrist) in enumerate(joints):
        length = _norm(wrist - elbow)
        axis = _unit(wrist - elbow)
        index = np.r_[regions[side][0], regions[side+2][0]]
        relative = xyz[index] - wrist
        along = relative @ axis
        radius = _norm(relative - along[:, None] * axis)
        cuff = radius[(abs(along) < .14*length) & (radius < .4*length)]
        if len(cuff) < 12:
            return 0.
        span += min(float(np.percentile(cuff, 85)), .25*length)
    return span


def _separation_limit(gap, contacts, span, fps):
    """Relax the gap locally only at confirmed intersections narrower than the cuffs."""
    limit = np.full(len(gap), .025)
    for frame in np.flatnonzero(contacts & (gap < span)):
        dt = np.abs(np.arange(len(gap))-frame) / fps
        ramp = np.clip(2. - dt/.08, 0., 1.)
        extra = min(.020, float(span-gap[frame]))
        limit = np.maximum(limit, .025 + extra*ramp)
    return limit


def _sleeve_offsets(xyz, regions, side, points, peak, fixed, gap, limit, fps, phase, neighbors):
    """Rank displaced forearms by the actual two-bone transform before skin replay."""
    fore, faces = regions[side]
    palm, fingers = regions[3-side]
    cloud, tree = xyz[fore], _tree(xyz[palm], fingers)
    s, e, w = points[peak]
    length = _norm(e-s) + _norm(w-e)
    # Search more densely when adjacent palm contact leaves only a narrow
    # arc. Keep half a millimetre in reserve at the hard 50 mm IK limit.
    directions = _directions(512 if phase else 100)
    results = []
    for amount in (.006, .012, .018, .024, .031, .038, .044, .047, .0495):
        if amount > min(.05, .13*length):
            break
        moves = amount*directions
        weights = _pulse(len(points), peak, np.array([amount,0.,0.]), fps, phase)[:,0]/amount
        gaps = _norm((points[:,2]-fixed)[None] + weights[None,:,None]*moves[:,None])
        mask = (np.abs(gaps-gap) < limit).all(1) & (_norm(w+moves-s) < length - .002)
        moves = moves[mask]
        if not len(moves):
            continue
        pose = np.tile(points[peak], (len(moves),1,1))
        rotations, active = _solve(pose, moves*weights[peak])
        elbows = s + rotations[:,0] @ (e-s)
        for k in np.flatnonzero(active):
            proxy = elbows[k] + (cloud-e) @ rotations[k,1].T
            cost = len(tree.overlap(_tree(proxy, faces)))
            results.append((cost, amount, moves[k], weights))
        if not phase and sum(r[0] == 0 for r in results) >= 12:
            break

    # A shift that clears the peak can push either hand through the other
    # sleeve just before/after a palm contact. Discard these directions early.
    options = []
    for _, _, offset, weights in sorted(results, key=lambda x:x[:2]):
        for j, sleeve, other_hand, other_arm, hand in neighbors:
            shoulder, elbow, _ = points[j]
            shift = offset * weights[j]
            rotation = _solve(points[j:j+1], shift[None])[0][0]
            moved = shoulder + rotation[0] @ (elbow-shoulder)
            proxy = moved + (sleeve-elbow) @ rotation[1].T
            if (other_hand.overlap(_tree(proxy, faces))
                    or other_arm.overlap(_tree(hand+shift, regions[side+2][1]))):
                break
        else:
            options.append(offset)
            if len(options) >= 22:
                break
    return options


def _pulse(n, frame, shift, fps, phase=0):
    """Ease in/out. Bias the peak away from a nearby palm contact when necessary."""
    if phase:
        duration = max(.13, 3.07*float(_norm(shift)), 2.5/fps)
        center = frame + phase*.30*duration*fps
        u = np.minimum(1., np.abs(np.arange(n) - center) / (duration*fps))
        return (1. - u**2*(3. - 2.*u))[:,None] * shift[None]
    duration = max(.13, .065 + 3.9 * float(_norm(shift)), 2.5 / fps)
    u = np.minimum(1., np.abs(np.arange(n) - frame) / (duration * fps))
    weight = 1. - u**3 * (10. - 15.*u + 6.*u*u)
    return weight[:, None] * shift[None, :]


def _options(xyz, hand, obstacle, point, fixed):
    """Rank short offsets on the actual cuff, including concavities between folds."""
    idx_h, f_h = hand
    idx_f, f_f = obstacle
    palm, fore = xyz[idx_h], xyz[idx_f]
    tree = _tree(palm, f_h)
    s, e, w = point
    arm = _norm(e-s) + _norm(w-e)
    gap = _norm(w - fixed)
    max_dist = min(.05, .09*arm)
    _, axis = _plane(fore, palm, _directions())
    directions = np.vstack([_directions(48), axis]).astype(float)
    results = []
    # The smaller radii are sampled more densely for incidental contacts.
    for amount in (.004, .008, .013, .018, .024, .031, .039, .046, .05):
        if amount > max_dist + 1e-6:
            break
        for direction in directions:
            offset = direction * amount
            reach = _norm(w + offset - s)
            gap_change = abs(_norm(w + offset - fixed) - gap)
            if gap_change > .04*arm or reach > arm - .002:
                continue
            cost = len(_tree(fore - offset, f_f).overlap(tree))
            results.append((cost, amount + .35*gap_change, offset))
        if sum(r[0] == 0 for r in results) >= 14:
            break
    return [r[2] for r in sorted(results, key=lambda x: x[:2])[:18]]


def _bounded_offset(change, wrist_limit=.05, elbow_limit=.13):
    """Check accumulated offsets, including overlaps between eased corrections."""
    return (_norm(change[:, 0]).max() <= elbow_limit + 1e-6
            and _norm(change[:, 1]).max() <= wrist_limit + 1e-6)


def _feasible(points, move, peak, start, fixed, gap, base, fps, limit=.025):
    """Measure the achieved IK trajectory, including the nearly straight arm case."""
    delta, mask = _solve(points, move)
    if not mask[_norm(move) > .000001].all():
        return None
    vec = np.diff(points, axis=1)
    changed = ((delta @ vec[..., None])[..., 0] - vec).cumsum(axis=1)
    error = _norm(changed[:, 1] - move)
    if error[peak] > max(.006, .4*_norm(move[peak])):
        return None
    target = points[:, 1:] + changed
    if (abs(_norm(target[:, 1] - fixed) - gap) > limit).any():
        return None
    total = target - start[:, 1:]
    if not _bounded_offset(total) or not _bounded_offset(target - base[:, 1:], .075):
        return None
    cumulative = target - base[:, 1:]
    if (_norm(np.diff(cumulative, axis=0)).max(0)*fps > [.6, .5]).any():
        return None
    if (_norm(np.diff(cumulative, n=2, axis=0)).max(0)*fps**2 > [10., 12.]).any():
        return None
    for offset in (changed, total):
        if _norm(np.diff(offset, axis=0)).max()*fps > .5:
            return None
        if _norm(np.diff(offset, n=2, axis=0)).max()*fps**2 > 12.:
            return None
    # Prefer fully reachable samples. An attenuated shift can still be useful
    # as a fallback when the elbow is close to extension.
    return delta, int(error.max() > .0005)


def _contact_score(rank, after, offset):
    """Prefer shorter corrections when similar poses differ by a few triangles."""
    crossings = after[:, :2]
    distance = float(_norm(offset))
    # Triangle counts vary near a seam. Charge 10% per centimetre only
    # after comparing reachability and the number of remaining contacts.
    cost = int(crossings.sum()) * (1. + 10.*distance)
    return rank, int((crossings > 0).sum()), cost, distance


def _better_contact(before, after, peak, obstacle):
    if after[peak, obstacle] >= before[peak, obstacle]:
        return False
    if ((after > 0) & (before == 0)).any():
        return False
    if after[:, -1].sum() > before[:, -1].sum():
        return False
    return (after[:, :2].sum() < before[:, :2].sum()
            and (after[:, :2] > 0).sum() <= (before[:, :2] > 0).sum())


def _set_curves(keys):
    for curve, values in keys:
        curve.keyframe_points.foreach_set('co', values)
        curve.update()


def _residual(scene, arm, meshes, regions, chains, channels, fps, body, remaining, base):
    """Resolve residual hand/cuff intersections near the wrist after elbow swivel.

    Contact between the two hands alone never initiates a displacement. Each
    candidate is replayed on the skin and discarded if it creates a contact.
    """
    import bpy
    indices = np.flatnonzero(remaining.max(0) >= 3)
    if not len(indices):
        return []
    buffers = [np.empty(3*len(mesh.data.vertices), dtype='f') for mesh in meshes]
    dg = bpy.context.evaluated_depsgraph_get()

    def coords(t):
        scene.frame_set(int(t)+1)
        return _coordinates(meshes, buffers, dg)

    def inspect(frames):
        out = []
        for t in frames:
            xyz = coords(t)
            if xyz is None:
                return None
            v = _guard(xyz, regions, body)
            out.append(np.r_[v, _overlap(xyz, regions[2], regions[3])])
        return np.asarray(out)

    report = []
    hits = remaining.copy()
    seen = remaining < 3
    history = {}
    n = scene.frame_end
    # Bound retries. A nearby correction can make a previously blocked
    # direction feasible, especially when two sleeves touch.
    # Only move the other sleeve once simpler corrections are exhausted.
    # Preserve the same anchors for both arms through both stages.
    opposite = False
    for iteration in range(4*len(indices)+1):
        candidate = np.where(seen, 0, hits)
        forearm, t = np.unravel_index(candidate.argmax(), candidate.shape)
        if not opposite and (candidate[forearm, t] == 0 or iteration >= 2*len(indices)):
            opposite = True
            seen = hits < 3
            continue
        if candidate[forearm, t] == 0:
            break
        seen[forearm, t] = True
        side = forearm if opposite else 1 - forearm
        margin = max(4, int(np.ceil(.30*fps)))
        frames = np.arange(max(0, t-margin), min(n, t+margin+1))
        peak = t - frames[0]
        points = np.empty((len(frames), 3, 3))
        fixed = np.empty((len(frames), 3))
        rotations = np.empty((n, 3, 3, 3))
        for j, frame in enumerate(frames):
            scene.frame_set(int(frame)+1)
            points[j] = [arm.matrix_world @ b.head for b in chains[side]]
            rotations[frame] = [(arm.matrix_world @ b.matrix).to_3x3().normalized() for b in chains[side]]
            fixed[j] = arm.matrix_world @ chains[1-side][-1].head
            history.setdefault((side, frame), points[j].copy())
            history.setdefault((1-side, frame), np.array([arm.matrix_world @ b.head for b in chains[1-side]]))
        start = np.array([history[(side, frame)] for frame in frames])
        other = np.array([history[(1-side, frame)][2] for frame in frames])
        gap = _norm(start[:, 2] - other)
        before = inspect(frames)
        if before is None or not before[peak, forearm]:
            continue
        xyz = coords(t)
        if xyz is None:
            continue
        phase, limit = 0, .025
        if opposite:
            joints = np.array([[arm.matrix_world @ b.head for b in chain] for chain in chains])
            span = _wrist_span(xyz, regions, joints)
            limit = _separation_limit(gap, remaining[forearm, frames] >= 3, span, fps)
            neighbors = []
            # Keep genuine palm contact. When both sides touch, use the
            # symmetric pulse and let the measured contact test decide.
            if peak and before[peak-1,-1]:
                phase += 1
            if peak+1 < len(frames) and before[peak+1,-1]:
                phase -= 1
            if phase:
                for j in (peak-1, peak+1, peak-2, peak+2):
                    if not 0 <= j < len(frames) or before[j,:2].any():
                        continue
                    xx = coords(frames[j])
                    if xx is None:
                        continue
                    other_hand, other_arm = regions[3-side], regions[1-side]
                    neighbors.append((j, xx[regions[side][0]], _tree(xx[other_hand[0]], other_hand[1]),
                                      _tree(xx[other_arm[0]], other_arm[1]), xx[regions[side+2][0]]))
            options = _sleeve_offsets(xyz, regions, side, points, peak, fixed, gap,
                                      limit, fps, phase, neighbors)
        else:
            options = _options(xyz, regions[side+2], regions[forearm], points[peak], fixed[peak])
        saved = []
        for channel in channels[side]:
            for curve in channel:
                values = np.empty(n*2)
                curve.keyframe_points.foreach_get('co', values)
                saved.append((curve, values))
        best = None
        for offset in options:
            move = _pulse(n, t, offset, fps, phase)
            active = _norm(move) > .000001
            possible = _feasible(points, move[frames], peak, start, fixed, gap, base[side, frames], fps, limit)
            if possible is None:
                continue
            local, rank = possible
            if best is not None and best[0][0] < rank:
                continue
            delta = np.empty((n, 2, 3, 3))
            delta[frames] = local
            keys = _keys(channels[side], rotations, delta, active)
            try:
                _set_curves(keys)
                selected = active[frames]
                measured = inspect(frames[selected])
                after = before.copy() if measured is not None else None
                if after is not None:
                    after[selected] = measured
            finally:
                _set_curves(saved)
            if after is None or not _better_contact(before, after, peak, forearm):
                continue
            if opposite and (after[:, 2:].sum(0) > before[:, 2:].sum(0)).any():
                continue
            score = _contact_score(rank, after, offset)
            if best is None or score < best[0]:
                best = (score, keys, after, offset)
            if score[1] == 0:
                break
        if best is not None:
            _, keys, after, offset = best
            _set_curves(keys)
            hits[:, frames] = after[:, :2].T
            seen[:, frames] = (hits if opposite else remaining)[:, frames] < 3
            entry = dict(frame=int(t)+1, hand=('left', 'right')[side],
                         request_mm=float(_norm(offset))*1000)
            if opposite:
                entry.update(sleeve=True, gap_limit_mm=float(limit.max()*1000))
            report.append(entry)
    return report


def _cc_legs(names):
    """Only enable CC-specific support on the mapped Reallusion leg chains."""
    from .easy import clean
    return len(names) == 22 and all(
        clean(names[j+i]) == 'ccbase' + side + part
        for i, side in enumerate('lr')
        for j, part in ((1, 'thigh'), (4, 'calf'), (7, 'foot'), (10, 'toebase')))


def apply(arm, rig, fps, body_names=None, *, cc=False):
    """Correct a fresh Easy bake using the same body roles used for retargeting."""
    if arm is None or rig.get('kind') != 'mixamo' or not (1 <= fps <= 240):
        return {}
    import bpy
    from .mapping import NAMES

    scene = bpy.context.scene
    if scene.frame_start != 1 or scene.frame_end < 3 or arm.name != rig.get('armature'):
        return {}
    meshes = []
    for obj in scene.objects:
        if obj.type != 'MESH':
            continue
        modifiers = [m for m in obj.modifiers if m.show_viewport]
        if not any(m.type == 'ARMATURE' and m.object == arm for m in modifiers):
            continue
        if len(modifiers) != 1 or not modifiers[0].use_vertex_groups:
            return {}
        meshes.append(obj)
    if not meshes:
        return {}
    bones = arm.pose.bones
    parents = {b.name: b.parent.name if b.parent else None for b in bones}
    if body_names is None:
        from .easy import suggest
        # Legacy callers only ever requested UE4. Easy/custom calls supply
        # exact role choices, including user-selected names, and never guess.
        if rig.get('preset_profile') != 'ue4':
            return {}
        guessed = suggest(parents, 'ue4')
        body_names = [guessed.get(role) for role in NAMES]
    names = list(body_names)
    parts = _parts(parents, names)
    if parts is None:
        return {}
    chains = []
    for side in range(2):
        chain = [bones[names[i+side]] for i in (16, 18, 20)]
        for j, bone in enumerate(chain):
            if bone.rotation_mode != 'QUATERNION' or bone.constraints or not bone.bone.use_inherit_rotation:
                return {}
            # Twist helpers can lie along the arm chain. The world-space
            # rotation delta must pass through them to the mapped child.
            if j:
                helper = bone.parent
                while helper != chain[j-1]:
                    if helper is None or helper.constraints or not helper.bone.use_inherit_rotation:
                        return {}
                    helper = helper.parent
        chains.append(chain)
    channels = _channels(arm, chains, scene.frame_end)
    regions = _regions(meshes, parts)
    if not regions or not channels:
        return {}
    frame = scene.frame_current
    try:
        low = np.full((2, scene.frame_end), np.inf)
        knees = None
        if rig.get('preset_profile') in ('ue4', 'ue5', 'mixamo') or cc:
            knee_bones = [bones.get(name) if name else None for name in names[4:6]]
            if all(knee_bones):
                knees = (knee_bones, np.full_like(low, np.inf))
        measured = _measure(scene, arm, meshes, regions, chains, low, knees)
        if measured is None:
            return {}
        points, rotations, depth, normal, contacts = measured
        if not np.allclose(rotations.swapaxes(-1, -2) @ rotations, np.eye(3), atol=2e-4):
            return {}
        if (np.linalg.det(rotations) < 0).any():
            return {}
        result, keys = {}, []
        for side, name in enumerate(('left', 'right')):
            if not (depth[side] > 0).any():
                continue
            lengths = _norm(np.diff(points[side], axis=1))
            if not ((lengths > .15) & (lengths < .55)).all() or np.ptp(lengths, axis=0).max() > .001:
                continue
            move = _moves(points[side], depth[side], normal[side], fps)
            delta, active = _solve(points[side], move)
            if not active.any() or not np.isfinite(delta).all():
                continue
            keys.extend(_keys(channels[side], rotations[side], delta, active))
            result[name] = dict(contacts=int(contacts[side].any(1).sum()),
                                head_neck=int(contacts[side, :, 0].sum()),
                                chest=int(contacts[side, :, 1].sum()),
                                max_request_mm=float(_norm(move).max()*1000))
        for curve, values in keys:
            curve.keyframe_points.foreach_set('co', values)
            curve.update()
        # Swivel only after the wrist IK, so shoulder and wrist positions are
        # fixed and touching palms cannot be pulled apart by this pass.
        lengths = _norm(np.diff(points, axis=2))
        if (((lengths > .15) & (lengths < .55)).all()
                and np.ptp(lengths, axis=1).max() < .001
                and (_norm(points[0, :, 2] - points[1, :, 2]) < .8).any()):
            forearms = _regions(meshes, _parts(parents, names, forearms=True), forearms=True)
            if forearms:
                remaining = np.zeros((2, scene.frame_end), dtype=np.int32)
                change = _crossed(scene, arm, meshes, forearms, chains, channels, fps, regions, remaining)
                if change:
                    result['forearm_clearance'] = change
                from .fusion_arm_pairs import apply as separate_arms
                paired = separate_arms(scene, arm, meshes, forearms, chains, channels, fps,
                                       regions, remaining, points)
                if paired:
                    result['paired_clearance'] = paired
                refined = _residual(scene, arm, meshes, forearms, chains, channels, fps, regions, remaining, points)
                if refined:
                    result['wrist_clearance'] = refined
        if (low < -.001).any():
            from .fusion_floor import apply as support
            forearms = _regions(meshes, _parts(parents, names, forearms=True), forearms=True)
            fixed = support(scene, arm, meshes, forearms, regions, chains, channels, names,
                            rig.get('semantic', {}).get('easy_fingers', {}), fps, low)
            if fixed:
                result['floor_support'] = fixed
        if knees is not None and (knees[1] < .11).any():
            from .fusion_knee import apply as clear_knees
            corrected = clear_knees(scene, arm, meshes, names, fps, knees[1], cc=cc)
            if corrected:
                result['knee_clearance'] = corrected
        return result
    finally:
        scene.frame_set(frame)
