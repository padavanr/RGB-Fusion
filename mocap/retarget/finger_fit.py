"""Fit the actual finger pads to a cylindrical handle in the wrist frame."""
from itertools import product

import numpy as np


def samples(objects, axes, mapping, indices):
    """Keep skinned vertices belonging to a digit, including mixed joint weights."""
    fingers = {name: (role[:-1], int(role[-1])-1) for role, name in mapping.items()
               if name in indices and role.endswith(('1', '2', '3'))}
    result = {}
    for obj in objects:
        bones = {g.index: g.name for g in obj.vertex_groups if g.name in indices}
        groups = {i: fingers[b] for i, b in bones.items() if b in fingers}
        if not groups:
            continue
        mat = np.asarray(obj.matrix_world)
        used = {}
        for vert in obj.data.vertices:
            if not any(g.group in groups and g.weight > .15 for g in vert.groups):
                continue
            influences = [(g.group, g.weight) for g in vert.groups if g.group in bones and g.weight > 0.]
            main = max(influences, key=lambda item: item[1])[0]
            if main not in groups:
                continue
            role = groups[main][0]
            row = np.zeros(3)
            for j, weight in influences:
                if j in groups and groups[j][0] == role:
                    row[groups[j][1]] += weight
            points, weights, _ = result.setdefault(role, ([], [], []))
            if role not in used:
                used[role] = np.full(len(obj.data.vertices), -1, np.int32)
            used[role][vert.index] = len(points)
            points.append((mat[:3, :3] @ vert.co + mat[:3, 3]) @ axes)
            weights.append(row/sum(weight for _, weight in influences))
        if used and hasattr(obj.data, 'loop_triangles'):
            obj.data.calc_loop_triangles()
            triangles = np.empty((len(obj.data.loop_triangles), 3), np.int32)
            obj.data.loop_triangles.foreach_get("vertices", triangles.ravel())
            for role, labels in used.items():
                ids = labels[triangles]
                result[role][2].append(ids[(ids >= 0).all(1)])
    return result


def _triangle_distance(xy, faces):
    """Squared distance to filled triangles projected perpendicular to the rod."""
    x, y = xy.transpose(1, 0, 2)[:, :, faces]
    best = np.full(x.shape[:2], np.inf)
    positive = np.ones_like(best, dtype=bool)
    negative = positive.copy()
    for j in range(3):
        u, v = x[..., j-1], y[..., j-1]
        dx, dy = x[..., j]-u, y[..., j]-v
        det = u*dy-v*dx
        positive &= det > 0.
        negative &= det < 0.
        t = np.clip(-(u*dx+v*dy)/np.maximum(dx*dx+dy*dy, 1.e-24), 0., 1.)
        np.minimum(best, (u+t*dx)**2 + (v+t*dy)**2, out=best)
    best[positive | negative] = 0.
    return best


def _surface(sample, chain, segments, pole, rolls, grip, inward):
    """Factor linear blend skinning into one small product per candidate pose.

    A vertex follows every upstream link translation plus its own rotation,
    weighted by the skin. Other influences are stationary in the wrist frame.
    Only the two coordinates perpendicular to the cylinder affect clearance.
    """
    from .fusion_fingers import _basis
    _, center, axis, width, radius = grip
    rest = np.stack([point for _, _, point in chain])
    vertices, weights = (np.asarray(v) for v in sample[:2])
    weights = weights[:, :len(chain)]
    keep = (np.linalg.norm(vertices-rest[0], axis=1) < np.linalg.norm(segments, axis=1).sum()+width)
    vertices, weights = vertices[keep], weights[keep]
    distal = weights[:, -1] > .5
    if distal.sum() < 3 or not np.isfinite(weights).all():
        return None
    faces = np.concatenate(sample[2]) if sample[2] else np.empty((0, 3), int)
    faces = (np.cumsum(keep)-1)[faces[keep[faces].all(1)]]
    tips = distal[faces].all(1)
    source = _basis(segments, pole)
    if np.min(np.abs(np.linalg.det(source))) < .99:
        return None
    inverse = source.transpose(0, 2, 1)
    for j, (_, name, _) in enumerate(chain):
        if name in rolls:
            inverse[j] = inverse[j] @ rolls[name]
    plane = np.stack([inward, np.cross(axis, inward)])
    fixed = (rest[0]-center + (vertices-rest[0])*(1.-weights.sum(1, keepdims=True))) @ plane.T
    local = weights[..., None]*(vertices[:, None]-rest)
    downstream = np.cumsum(weights[:, ::-1], axis=1)[:, ::-1]
    local[:, :-1] += downstream[:, 1:, None]*np.diff(rest, axis=0)
    skin = local.reshape(len(vertices), -1).T

    def clearance(directions, shift=None):
        rotation = _basis(directions, pole) @ inverse
        coeff = (plane @ rotation).transpose(0, 2, 1, 3).reshape(-1, len(skin))
        xy = (coeff @ skin).reshape(len(rotation), 2, -1) + fixed.T
        size = radius
        if shift is not None:
            # The first projected axis is the inward palm normal. The rod
            # centre must move with its radius, keeping the near side fixed.
            xy[:, 0] -= np.asarray(shift)[...,None]
            size = radius + shift
        d2 = xy[:, 0]**2 + xy[:, 1]**2
        nearest, tip = d2.min(1), d2[:, distal].min(1)
        # Bound temporary projection arrays for high-resolution hands.
        block = max(1, 150_000//len(xy))
        for start in range(0, len(faces), block):
            batch = slice(start, start+block)
            dist = _triangle_distance(xy, faces[batch])
            nearest = np.minimum(nearest, dist.min(1))
            if tips[batch].any():
                tip = np.minimum(tip, dist[:, tips[batch]].min(1))
        return np.sqrt(nearest)-size, np.sqrt(tip)-size

    return clearance


def _calibrate(final, thumb, surface, directions, *, refine=False, margin=.00015):
    """Search the anatomical fold of each phalanx once per rig and diameter."""
    bend = final[:, 0].copy()
    steps = np.asarray(list(product((-1., 0., 1.), repeat=len(bend))))
    limits = np.radians([83., 105., 75.][:len(bend)])
    test = np.broadcast_to(final, (len(steps), *final.shape)).copy()
    for step in np.radians(3. if refine else 12.) * .5**np.arange(7):
        candidates = final[:, 0] + step*steps
        if thumb:
            candidates = np.clip(candidates, bend-np.radians(12.), bend+np.radians(12.))
        else:
            folds = np.diff(candidates, axis=1, prepend=0.)
            candidates = np.cumsum(np.clip(folds, 0., limits), axis=1)
        test[..., 0] = candidates
        gap, tip = surface(directions(test))
        # Half a millimetre of pad clearance absorbs local skinning error.
        cost = 150.*np.maximum(.3-1000.*gap, 0.)**2
        if not refine:
            cost += np.maximum(1000.*tip-.6, 0.)**2
        cost += (.1 if refine else .002)*(np.degrees(candidates-bend)**2).sum(1)
        index = cost.argmin()
        final[:, 0] = candidates[index]
    return min(margin, gap[index])


def _profile(knots, sections, radius, thumb, surface, directions):
    """Interpolate fitted angles, subdividing where the pad cuts the arc."""
    from .fusion_handle import interpolate

    def calibrate(r, q, refine=False):
        # Additional clearance for the interpolated section between sampled radii.
        return _calibrate(q, thumb, lambda v: surface(v, r-radius[0]), directions,
                          refine=refine, margin=.00025)

    margins = np.array([calibrate(r, q) for r,q in zip(knots,sections)])
    for _ in range(3):
        mids = .5*(knots[:-1]+knots[1:])
        guesses = .5*(sections[:-1]+sections[1:])
        gap = surface(directions(guesses), mids-radius[0])[0]
        # A nearby change in the best-fitting joint can make the linear
        # angle blend tighter than either measured endpoint.
        bad = gap < np.minimum(margins[:-1], margins[1:])
        if not bad.any():
            break
        mids, guesses = mids[bad], guesses[bad]
        new = [calibrate(r,q,True) for r,q in zip(mids,guesses)]
        knots = np.r_[knots, mids]
        order = np.argsort(knots)
        knots = knots[order]
        sections = np.concatenate((sections, guesses))[order]
        margins = np.r_[margins, new][order]
    return interpolate(knots, sections, radius), np.interp(radius, knots, margins)


def _lead(changes, desired, weights, fps):
    """Approach a tight grip before first touch and release it after last touch."""
    if not isinstance(fps, (float, int)) or not 1. <= fps <= 240.:
        fps = 30.
    fade = max(1, round(.08*fps))
    runs = np.flatnonzero(np.diff(np.r_[False, weights == 0., False])).reshape(-1, 2)
    for start, stop in runs:
        # Preserve a free middle pose even between two very short grips.
        n = min(fade, (stop-start-1)//2 if start and stop < len(weights) else stop-start)
        if not n:
            continue
        t = 1.-np.arange(1, n+1)/(n+1)
        alpha = (t*t*(3.-2.*t))[:, None, None]
        # Blend toward the corrected pose. Repeating an additive offset
        # could hyperextend a digit if the hand was already starting to open.
        if start and np.any(changes[start-1]):
            target = desired[start-1]+changes[start-1]
            changes[start:start+n] = alpha*(target-desired[start:start+n])
        if stop < len(weights) and np.any(changes[stop]):
            target = desired[stop]+changes[stop]
            changes[stop-n:stop] = alpha[::-1]*(target-desired[stop-n:stop])


def fit(goal, digit, chain, segments, axes, grip, target, sample, rolls, fps, knots=None):
    """Calibrate once for a held grip and project conflicting transitions only."""
    forward, radial, inward = axes
    weight, centers, axis, width, radius = grip
    reference = grip if knots is None else (weight, centers[0], axis, width, radius[0])
    surface = _surface(sample, chain, np.asarray(segments), radial if digit else inward, rolls, reference, inward)
    if surface is None:
        return False

    def angles(v):
        bend = np.unwrap(np.arctan2(v @ inward, v @ forward), axis=-1)
        fan = np.arcsin(np.clip(v @ radial, -1., 1.))
        return np.stack((bend, fan), axis=-1)

    def directions(q):
        bend, fan = q[..., :1], q[..., 1:]
        plane = forward*np.cos(bend) + inward*np.sin(bend)
        return plane*np.cos(fan) + radial*np.sin(fan)

    final = angles(target)
    initial = angles(goal[:, :len(chain)])
    if knots is None:
        margins = np.full(len(weight), _calibrate(final, digit == 0, surface, directions))
        final = np.broadcast_to(final, initial.shape)
    else:
        final, margins = _profile(knots, final, radius, digit == 0, surface, directions)
    change = np.zeros_like(initial)
    desired = (1.-weight[:, None, None])*(initial-final)
    transitions = np.flatnonzero((weight > 0.) & (weight < 1.))
    for start in range(0, len(transitions), 64):
        ids = transitions[start:start+64]
        shift = None if knots is None else radius[ids]-radius[0]
        ids = ids[surface(directions(final[ids]+desired[ids]), shift)[0] < margins[ids]]
        if not len(ids):
            continue
        shift = None if knots is None else radius[ids]-radius[0]
        # Keep as much of the captured motion as clears the measured surface.
        lo, hi = np.zeros(len(ids)), np.ones(len(ids))
        for _ in range(10):
            t = (lo+hi)*.5
            clear = surface(directions(final[ids]+t[:, None, None]*desired[ids]), shift)[0] >= margins[ids]
            lo, hi = np.where(clear, t, lo), np.where(clear, hi, t)
        change[ids] = (lo-1.)[:, None, None]*desired[ids]
    _lead(change, desired if knots is None else final+desired, weight, fps)
    active = (weight > 0.) | np.any(change, axis=(1, 2))
    goal[active, :len(chain)] = directions(final[active]+desired[active]+change[active])
    return True
