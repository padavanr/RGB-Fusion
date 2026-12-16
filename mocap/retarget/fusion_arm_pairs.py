"""Paired wrist motion for brief crossings, checked on the skin every quarter frame."""
import numpy as np
from . import fusion_clearance as fc


def _weight(t, lo, hi, duration):
    """Hold while crossing, then leave with zero endpoint velocity."""
    d = np.maximum(np.maximum(lo-t, t-hi), 0.)
    u = np.minimum(1., d/duration)
    return 1. - u*u*(3. - 2.*u)


def _within_limits(delta, fps):
    """Check both the new offset and its sum with earlier IK corrections."""
    n = fc._norm(delta).max(1)
    v = fc._norm(np.diff(delta, axis=1)).max(1)*fps
    a = fc._norm(np.diff(delta, n=2, axis=1)).max(1)*fps**2
    return ((n <= [.13, .050001]) & (v <= [.6, .5]) & (a <= [10., 12.])).all(1)


def _trial(points, base, shifts, fps, limit):
    """Evaluate symmetric offsets for a batch of directions in world space."""
    m, n = shifts.shape[:2]
    ok = np.ones(m, dtype=bool)
    moves = []
    rotations = []
    for side, sign in ((0, 1.), (1, -1.)):
        p = points[side]
        delta, _ = fc._solve(np.tile(p,(m, 1, 1)), (sign*shifts).reshape(-1, 3))
        delta = delta.reshape(m, n, 2, 3, 3)
        vec = np.diff(p, axis=1)
        change = ((delta @ vec[None, ..., None])[..., 0]-vec).cumsum(axis=2)
        ok &= _within_limits(change, fps)
        ok &= _within_limits(change+p[None,:, 1:]-base[None, side,:, 1:], fps)
        ok &= (fc._norm(change[:,:, 1]-sign*shifts).max(1)<.002)
        moves.append(change[:,:, 1])
        rotations.append(delta)
    rel = points[0,:, 2]-points[1,:, 2]
    original = base[0,:, 2]-base[1,:, 2]
    spread = np.abs(fc._norm(rel+moves[0]-moves[1])-fc._norm(original))
    bound = np.maximum(np.abs(fc._norm(rel)-fc._norm(original)), limit)
    ok &= (spread <= bound+1e-6).all(1)
    spread = np.where(fc._norm(shifts)>1e-5, spread, 0.).max(1)
    return rotations, spread, ok


def _proxy_clear(probe, shift, triangles):
    _, joints, clouds, pair = probe
    source = np.stack((shift, -shift))
    rot = fc._solve(joints, source)[0]
    def posed(k):
        j = k%2
        if k >= 2:
            return clouds[k]+source[j]
        s, e, w = joints[j]
        return s+rot[j, 0]@(e-s)+(clouds[k]-e)@rot[j, 1].T
    from mathutils.bvhtree import BVHTree
    pts, trees = {}, {}
    for i, j in dict.fromkeys((pair, (2, 1), (3, 0), (2, 3), (0, 1))):
        for k in (i, j):
            if k not in pts:
                pts[k] = posed(k)
        a, b = pts[i], pts[j]
        if np.any(a.max(0)<b.min(0)) or np.any(a.min(0)>b.max(0)):
            continue
        for k in (i, j):
            if k not in trees:
                trees[k] = BVHTree.FromPolygons(pts[k].tolist(), triangles[k], all_triangles=True)
        if trees[i].overlap(trees[j]):
            return False
    return True


def _radii(contacts, rapid=False):
    """High mesh density alone must never rule out a small correction."""
    if not contacts[:, :2].any():
        small = (.002, .006, .010, .012)
        if rapid and contacts[:, 2].max() >= 120:
            return small + (.015, .020, .023, .027)
        return small
    severity = contacts.max()
    start = 3 if severity > 120 else (1 if severity > 30 else 0)
    return (.002, .006, .010, .015, .020, .023, .027, .032, .036, .039, .042, .0445, .047, .0495)[start:]


def _proxy_scales(contacts, duration):
    # A prolonged crossing of a palm with both the other hand and forearm
    # can have two distinct ways out. Avoid flipping sides on small changes
    # in the input: prefer a path still clear at 90% of the requested offset.
    mixed = contacts[:, :2].any() and contacts[:, 2].any()
    if duration >= .12 and mixed and not contacts[:, 3].any():
        return (.9, 1.)
    return (1.,)


def _candidates(points, base, frames, lo, hi, probes, triangles, fps, limit, radii, scale=1.):
    directions = fc._directions(256).astype(float)
    lengths = fc._norm(np.diff(points, axis=2)).sum(2).min()
    checked = 0
    for radius in radii:
        if radius > .145*lengths:
            break
        width = max(.16, 3.7*radius)*fps
        profile = _weight(frames, lo, hi, width)
        shifts = radius*profile[None,:, None]*directions[:, None]
        rotations, spread, ok = _trial(points, base, shifts, fps, limit)
        candidates = np.flatnonzero(ok)
        for k in candidates[np.argsort(spread[candidates])]:
            for probe in probes:
                t = probe[0]
                shift = directions[k]*radius*_weight(t, lo, hi, width)
                if not _proxy_clear(probe, shift, triangles):
                    break
                if scale < 1. and not _proxy_clear(probe, shift*scale, triangles):
                    break
            else:
                checked += 1
                yield [r[k] for r in rotations], profile>1e-5, radius, spread[k]
                if checked >= 64:
                    return


def _spread_limit(gap, contacts, rapid=False):
    """Extra separation is reserved for a confirmed, deep crossing of both arms."""
    crossing = contacts[:, :2].any() and contacts[:, 2:].any()
    if crossing and gap < .05 and contacts.max() >= 30:
        return .065
    if gap < .16 and (crossing or (rapid and contacts[:, 2].max() >= 120)):
        return .045
    return .025


def _spread_passes(gap, contacts, rapid, seconds):
    """Retry a brief hand-only crossing after exhausting the usual offsets."""
    limit = _spread_limit(gap, contacts, rapid)
    yield limit
    if limit == .045 and seconds <= .06 and not contacts[:, (0, 1, 3)].any():
        yield .050


def _save(channels, n):
    saved = []
    for arm in channels:
        for curves in arm:
            for c in curves:
                a = np.empty(2*n)
                c.keyframe_points.foreach_get('co', a)
                saved.append((c, a))
    return saved


def apply(scene, arm, meshes, regions, chains, channels, fps, body, remaining, base):
    """Try moving both arms only for short, measured mesh intersections.

    The caller already checked bone roles, curve layout and rotation matrices.
    Keep the compensating wrist orientation and the original finger channels.
    A failed trial restores the previous keys before the next candidate.
    """
    import bpy
    dg = bpy.context.evaluated_depsgraph_get()
    buffers = [np.empty(3*len(mesh.data.vertices), dtype='f') for mesh in meshes]
    n = scene.frame_end
    pairs = ((2, 1),(3, 0),(2, 3),(0, 1))
    def pose(t):
        scene.frame_set(int(t//4)+1, subframe=float(t%4)*.25)
        return fc._coordinates(meshes, buffers, dg)

    def hands(xyz):
        return np.array([fc._overlap(xyz, regions[i], regions[j]) for i, j in pairs])

    def joints():
        return np.array([[arm.matrix_world@x.head for x in chain] for chain in chains])

    times = np.arange(4*n-3)
    counts = np.zeros((len(times), 4), dtype=int)
    # Include adjacent frames to catch fast crossings between keys.
    near = fc._norm(base[0,:, 2]-base[1,:, 2])<.63
    near |= fc._norm(base[0,:, 1]-base[1,:, 1])<.4
    near[1:] |= near[:-1].copy()
    near[:-1] |= near[1:].copy()
    for t in times[near[times//4]]:
        xyz = pose(t)
        if xyz is None:
            return []
        counts[t] = hands(xyz)
    ids = np.flatnonzero(counts.sum(1)>0)
    if not len(ids):
        return []
    triangles = [r[1] for r in regions]
    report = []
    for group in np.split(ids, np.flatnonzero(np.diff(ids)>max(4, round(.09*4*fps)))+1):
        lo, hi = group[[0,-1]]/4.
        severity = counts[group].max()
        # Persistent grasps and isolated edge touches are not crossing gestures.
        if severity < 3 or hi-lo > fps*.6:
            continue
        margin = .21*fps+2
        frames = np.arange(max(0, int(lo-margin)), min(n, int(hi+margin)+2))
        if len(frames)<3:
            continue
        q = np.arange(4*frames[0], 4*frames[-1]+1)
        before = {}
        probes = []
        points = np.empty((2, len(frames), 3, 3))
        rotations = np.empty((2, n, 3, 3, 3))
        for j, k in enumerate(frames):
            scene.frame_set(int(k)+1)
            points[:, j] = joints()
            for side in range(2):
                rotations[side, k] = [(arm.matrix_world @ b.matrix).to_3x3().normalized() for b in chains[side]]
        # The rigid proxy removes impossible candidates cheaply. Only a replay
        # of the actual weighted skin can accept a new motion.
        hot = []
        for i in range(len(pairs)):
            idx = group[np.argmax(counts[group, i])]
            if counts[idx, i]:
                hot.append((int(idx), i))
        for t in group[np.argsort(-counts[group].sum(1))]:
            if len(hot)>=9:
                break
            if all(abs(t-j)>=2 for j, _ in hot):
                hot.append((int(t), int(counts[t].argmax())))
        hot.sort(key=lambda p:-counts[p])
        for t, i in hot:
            xyz = pose(t)
            if xyz is None:
                return report
            probes.append((t*.25, joints(),[xyz[r[0]] for r in regions], pairs[i]))
        tight = fc._norm(base[0, group//4, 2]-base[1, group//4, 2]).min()
        # A fast crossing can require more displacement than a brief graze.
        # Avoid pulling resting hands apart when the skin is densely tessellated.
        samples = np.arange(int(lo), min(n, int(np.ceil(hi))+1))
        rel = base[0, samples, 2] - base[1, samples, 2]
        rapid = len(samples) > 1 and fc._norm(np.diff(rel, axis=0)).max()*fps > .6
        seconds = (hi-lo+.25)/fps
        limits = _spread_passes(tight, counts[group], rapid, seconds)
        scales = _proxy_scales(counts[group], seconds)
        saved = _save(channels, n)
        sequence = np.r_[group[np.argsort(-counts[group].sum(1))], np.setdiff1d(q, group)]
        radii = _radii(counts[group], rapid)
        candidates = (trial for limit in limits for scale in scales for trial in _candidates(
            points, base[:, frames], frames, lo, hi, probes, triangles, fps, limit, radii, scale))
        for delta, active, radius, spread in candidates:
            keys = []
            active_n = np.zeros(n, dtype=bool)
            active_n[frames] = active
            for side in range(2):
                transform = np.empty((n, 2, 3, 3))
                transform[frames] = delta[side]
                keys.extend(fc._keys(channels[side], rotations[side], transform, active_n))
            if not before:
                for t in q:
                    xyz = pose(t)
                    if xyz is None:
                        return report
                    before[t] = (hands(xyz), fc._guard(xyz, regions, body)[3:])
            keep = False
            try:
                fc._set_curves(keys)
                for t in sequence:
                    xyz = pose(t)
                    if xyz is None:
                        break
                    if (hands(xyz) > (0 if group[0] <= t <= group[-1] else before[t][0])).any():
                        break
                    if (fc._guard(xyz, regions, body)[3:]>before[t][1]).any():
                        break
                else:
                    keep = True
                    remaining[:, group//4] = 0
                    report.append(dict(first=float(lo+1), last=float(hi+1), shift_mm=float(radius*1e3), gap_change_mm=float(spread*1e3)))
            finally:
                if not keep:
                    fc._set_curves(saved)
            if keep:
                break
    return report
