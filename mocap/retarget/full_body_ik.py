"""Stateless four-effector IK on an edited Easy pose. NumPy only, including in Blender."""
import math
from typing import NamedTuple

import numpy as np


_I = np.eye(3)
_CHAINS = {
    side+end: (side+start, side+middle, side+end)
    for end, start, middle in [('Foot', 'UpLeg', 'Leg'), ('Hand', 'Arm', 'ForeArm')]
    for side in ('Left', 'Right')
}


class Approach(NamedTuple):
    """World target with an unedited swing shared across the handoff."""
    basis: np.ndarray
    swing: np.ndarray


class GripOrientation(NamedTuple):
    """Keep the contact orientation while allowing elbow swivel for a bent wrist."""
    basis: np.ndarray
    forward: np.ndarray
    strength: float
    solver: int = 2


# Match the elbow swivel used to estimate a shared staff pose in staff_grip.
STAFF_SWIVEL = 1.25


def _norm(v):
    return math.sqrt(v @ v)


def _unit(v, fallback):
    n = _norm(v)
    return v/n if n > 1e-10 else fallback


def _limit(v, maximum):
    n = _norm(v)
    return v*(maximum/n) if n > maximum else v


def _basis(matrix):
    # Remove FBX unit scale and small skin-palette roundoff before computing angles.
    u, _, vt = np.linalg.svd(matrix)
    return u @ vt


def _quat(m):
    """Use the largest quaternion component, including for a 180 degree turn."""
    (a, b, c), (d, e, f), (g, h, i) = m
    diag = (1+a+e+i, 1+a-e-i, 1-a+e-i, 1-a-e+i)
    k = diag.index(max(diag))
    q = np.array(((diag[0], h-f, c-g, d-b),
                  (h-f, diag[1], b+d, c+g),
                  (c-g, b+d, diag[2], f+h),
                  (d-b, c+g, f+h, diag[3]))[k])
    return q/(_norm(q) if q[0] >= 0 else -_norm(q))


def _turn(axis_angle):
    angle = _norm(axis_angle)
    if angle < 1e-12:
        return _I
    x, y, z = axis_angle/angle
    cross = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    return _I + math.sin(angle)*cross + (1.-math.cos(angle))*(cross @ cross)


def _weighted_turn(current, orientation, weight):
    approach = isinstance(orientation, Approach)
    target = orientation.basis if approach else orientation
    q = _quat(_basis(target) @ current.T)
    # A hand edit can carry the relative turn past 180 degrees during a
    # short approach. Keep the same quaternion hemisphere as the original
    # swing. A correction under 90 degrees must always take the short arc.
    if approach and q[0] < math.sqrt(.5) and q @ _quat(orientation.swing) < 0.:
        q = -q
    sine = _norm(q[1:])
    angle = 2.*math.atan2(sine, q[0])*weight
    return _turn(q[1:]*(angle/max(sine, 1e-12)))


def _swing(a, b):
    """Shortest arc. Choose a deterministic perpendicular axis at reversal."""
    a, b = _unit(a, _I[1]), _unit(b, _I[1])
    v, dot = np.cross(a, b), a @ b
    sine = _norm(v)
    if sine < 1e-10:
        if dot >= 0.:
            return _I
        axis = np.cross(a, _I[np.argmin(np.abs(a))])
        return _turn(axis*(math.pi/_norm(axis)))
    return _turn(v*(math.atan2(sine, dot)/sine))


def bend_reference(positions, parent_rotation, fps):
    """Interpolate reliable bend directions on both sides in a moving parent frame.

    The result depends only on the source take, never on playback order. Keep
    no estimate across long gaps, straight holds, cuts or opposite pole votes.
    """
    a, b, c = np.moveaxis(positions, 1, 0)
    reach = c-a
    reach /= np.maximum(1.e-10, np.linalg.norm(reach,axis=1,keepdims=True))
    radial = b-a
    radial -= (radial*reach).sum(1,keepdims=True)*reach
    distance = np.linalg.norm(radial,axis=1)
    length = np.linalg.norm(b-a,axis=1)+np.linalg.norm(c-b,axis=1)
    fraction = distance/np.maximum(length,1.e-8)
    confidence = np.clip((fraction-.028)/.055,0.,1.)
    if not confidence.any() or not (fraction < .055).any():
        return None
    unit = radial/np.maximum(distance[:,None],1.e-9)
    axes = parent_rotation/np.maximum(np.linalg.norm(parent_rotation,axis=1,keepdims=True),1.e-10)
    local = np.einsum('tji,tj->ti',axes,unit)
    width = max(2,min(36,round(float(fps)*.16)))
    weights = np.exp(-2.*(np.arange(-width,width+1)/width)**2)
    # A sudden relocation of the shoulder or hip breaks temporal continuity.
    # Measure at the chain base so a fast kick or punch alone cannot split it.
    travel = np.linalg.norm(np.diff(a,axis=0),axis=1)
    cuts = np.flatnonzero(travel > .75*np.maximum(length[1:],length[:-1]))+1
    bounds = np.r_[0, cuts, len(a)]

    def window(values):
        result = np.empty_like(values)
        for start, stop in zip(bounds, bounds[1:]):
            part = values[start:stop]
            result[start:stop] = np.convolve(np.pad(part,(width,width)),weights,mode='valid')
        return result
    votes = np.column_stack([window(d*confidence) for d in local.T])
    norm = np.linalg.norm(votes,axis=1)
    reliable = (norm>.12) & (norm>.72*window(confidence))
    votes[~reliable] = 0.
    return votes/np.maximum(norm[:,None],1.e-10)


def prepare_poles(anchors, matrices, fps):
    """One bounded lookup per effector when loading a take."""
    refs = {}
    roles, bind = anchors['roles'], anchors['bind']
    if len(matrices) < 3:
        return refs
    for role, chain in _CHAINS.items():
        if not all(name in roles for name in chain):
            continue
        indices = [roles[name] for name in chain]
        parent = roles['Hips' if role.endswith('Foot') else role[:-4]+'Shoulder']
        positions = np.stack([matrices[:,i,:3] @ bind[i,:,3] for i in indices],axis=1)
        rotations = matrices[:,parent,:3,:3] @ bind[parent,:3,:3]
        reference = bend_reference(positions, rotations, fps)
        if reference is not None:
            refs[role] = parent, reference
    return refs


def _limb(a, b, c, goal, pole, hint=None, grip=None):
    """Two rigid segments in the pre-IK world frame. Carry the original bend plane."""
    if _norm(goal-c) < 1e-9:
        return _I, _I
    u, v = _norm(b-a), _norm(c-b)
    source = _unit(c-a, _unit(b-a, _I[1]))
    direction = _unit(goal-a, source)
    bend = b-a - source @ (b-a)*source
    if hint is not None and _norm(hint) > .5:
        projected = hint - (source @ hint)*source
        strength = min(1., max(0., (.055-_norm(bend)/(u+v))/.04))
        if strength and _norm(projected) > .35:
            pole = _unit(projected, pole)
            # Keep the original direction when the effector is already at its goal.
            weight = strength**2*(3.-2.*strength)*min(1., _norm(goal-c)/(.012*(u+v)))
            bend = (1.-weight)*bend + weight*.035*(u+v)*pole
    # Straight legs and T-pose arms have no reliable pole. Fade in the anatomical
    # direction only near extension, preserving a captured squat or bent elbow.
    fallback = pole - (source @ pole)*source
    if _norm(fallback) < 1e-8:
        fallback = np.cross(source, _I[np.argmin(np.abs(source))])
    fade = max(0., 1.-_norm(bend)/(.035*(u+v)))
    if fade:
        prior = fallback/_norm(fallback)
        bend += fade*prior*min(.035*(u+v), _norm(goal-c))
    side = _swing(source, direction) @ _unit(bend, fallback/_norm(fallback))
    reach = max(1e-9, min(u+v, max(abs(u-v), _norm(goal-a))))
    along = (u*u-v*v+reach*reach)/(2*reach)
    offset = math.sqrt(max(0., u*u-along*along))
    if grip is not None:
        # Swivel only around shoulder-to-wrist. This leaves both segment
        # lengths, the target wrist and its grip transform unchanged. Use
        # the signed gradient instead of a normalized pole: it vanishes
        # continuously at full extension and on ambiguous opposite poles.
        forward, strength = grip
        flex = ((reach-along)*direction-offset*side) @ forward / v
        slope = (offset/v) * (np.cross(side, forward) @ direction)
        amount = min(1., max(0., (.7-flex)/.8))
        side = _turn(direction * (-slope * strength * amount)) @ side
    upper = along*direction + offset*side
    r = _swing(b-a, upper)
    s = _swing(c-b, reach*direction-upper)
    return r, s


def _step(rows, errors, scale):
    """Small damped least-norm step for unilateral reach constraints.

    Contacts can move *inside* their reach spheres. Solving as equalities on
    two nearly parallel straight legs would make the pelvis slide sideways to
    keep both exactly straight when a small downward shift suffices.
    """
    j = np.asarray(rows)
    # Increase damping away from the feasible set. A distant target should
    # not drive a nearly singular joint to both angular stops as it moves.
    damping = (scale*.012)**2 + (.25*max(errors))**2
    gram = j @ j.T + damping*np.eye(len(rows))
    active = list(range(len(rows)))
    rhs = np.asarray(errors)
    while True:
        weights = np.linalg.solve(gram[np.ix_(active, active)], rhs[active])
        if weights.min() >= 0. or len(active) == 1:
            return (j[active].T @ weights).reshape(4, 3)
        active.pop(weights.argmin())


def _body(p, goals, lengths):
    """Solve excess reach, leaving reachable limbs free for exact two-link IK.

    The small Jacobian has one row per contact and four vectors of unknowns:
    root translation, a shared spine bend, and two independent clavicle turns.
    A contact inside its reach sphere costs nothing. Feet are projected last so
    an impossible reach cannot drag a planted foot with it.
    """
    legs = [r for r in goals if r.endswith('Foot')]
    hands = [r for r in goals if r.endswith('Hand')]
    scale = sum(_norm(p[s+'UpLeg']-p[s+'Leg'])+_norm(p[s+'Leg']-p[s+'Foot'])
                for s in ('Left', 'Right'))*.5
    # Rig-relative travel limits, angles in radians.
    limits = np.array([.38*scale, .5, .65, .65])
    x = np.zeros((4, 3))
    spine, chest = p['Spine'], p['Spine1']

    def frames():
        half = _turn(.5*x[1])
        torso = half @ half
        pivot = spine + half @ (chest-spine)
        starts = {r: (p[_CHAINS[r][0]]+x[0], _I) for r in legs}
        for r in hands:
            i = 2 if r == 'LeftHand' else 3
            shoulder = p[r[:-4]+'Shoulder']
            arm = p[_CHAINS[r][0]]
            rotation = torso @ _turn(x[i])
            base = pivot + torso @ (shoulder-chest) + x[0]
            starts[r] = (base + rotation @ (arm-shoulder), rotation, base)
        return half, starts, (spine+pivot)*.5+x[0]

    for _ in range(10):
        half, starts, center = frames()
        rows, errors = [], []
        for r, goal in goals.items():
            delta = goal-starts[r][0]
            distance = _norm(delta)
            lo, hi = lengths[r]
            error = max(lo-distance, distance-hi, 0.)
            if not error and distance < hi-1e-7:
                continue
            row = np.zeros_like(x)
            row[0] = _unit(delta, _I[1])
            if distance < lo:
                row[0] *= -1.
            if r in hands:
                arm, _, shoulder = starts[r]
                row[1] = np.cross(arm-center, row[0])
                row[2 if r == 'LeftHand' else 3] = np.cross(arm-shoulder, row[0])
            rows.append((row*limits[:, None]).ravel())
            errors.append(error)
        if not errors or max(errors) < 1e-8:
            break
        step = _step(rows, errors, scale)
        step *= min(1., .45/max(1e-9, np.linalg.norm(step, axis=1).max()))
        new = np.array([_limit(v+d*m, m) for v, d, m in zip(x, step, limits)])
        if np.max(np.abs(new-x)) < 1e-9:
            break
        x = new

    for _ in range(8):
        corrections = []
        for r in legs:
            delta = goals[r]-p[_CHAINS[r][0]]-x[0]
            lo, hi = lengths[r]
            error = _norm(delta)-min(hi, max(lo, _norm(delta)))
            if abs(error) > 1e-9:
                corrections.append(_unit(delta, _I[1])*error)
        if not corrections:
            break
        x[0] = _limit(x[0]+sum(corrections)/len(corrections), limits[0])
    half, starts, _ = frames()
    turns = {'Spine': half, 'Spine1': half}
    for r in hands:
        turns[r[:-4]+'Shoulder'] = _turn(x[2 if r == 'LeftHand' else 3])
    return x[0], turns, starts


def solve(matrices, anchors, targets, frame=None):
    """Return post-FK local WXYZ rotations and a Y-up Root shift in metres.

    Each target is (world position, optional world 3x3 basis, weight). Weights
    interpolate from this frame's edited pose, not from rest or a previous solve.
    """
    active = [r for r in _CHAINS if r in targets and targets[r][2] > 0.]
    if not active:
        return {}
    bind, roles = anchors['bind'], anchors['roles']
    pose = np.asarray(matrices[:len(bind)]) @ bind
    p = {r: pose[i, :3, 3] for r, i in roles.items()}
    basis = _basis(pose[:, :3, :3])
    goals, orientations, lengths, grips = {}, {}, {}, {}
    for r in active:
        target, orientation, weight = targets[r]
        weight = min(1., float(weight))
        a, b, c = (p[k] for k in _CHAINS[r])
        u, v = _norm(b-a), _norm(c-b)
        if min(u, v) < 1e-8:
            continue
        lengths[r] = abs(u-v), u+v
        goals[r] = c + weight*(np.asarray(target)-c)
        if isinstance(orientation, GripOrientation):
            gain = STAFF_SWIVEL if orientation.solver >= 3 else 1.
            grips[r] = orientation.forward, orientation.strength*weight*gain
            orientation = orientation.basis
        if orientation is not None:
            orientations[r] = _weighted_turn(basis[roles[r]], orientation, weight)
    if not goals:
        return {}
    shift, turns, starts = _body(p, goals, lengths)
    up = _unit(p['Neck']-p['Hips'], _I[1])
    across = _unit(p['LeftUpLeg']-p['RightUpLeg'], _I[0])
    forward = _unit(np.cross(across, up), _I[2])
    for r, goal in goals.items():
        upper, lower, end = _CHAINS[r]
        a, b, c = p[upper], p[lower], p[end]
        start, parent = starts[r][:2]
        if r.endswith('Foot'):
            pole = forward + _unit(p.get(r[:-4]+'ToeBase', c)-c, forward)
        else:
            pole = -up-forward + (.35 if r == 'LeftHand' else -.35)*across
        # Undo the ancestor motion to express every turn in the original posed
        # frame. Local post-multiplication carries children exactly once.
        ref = anchors.get('_contacts', {}).get('bend', {}).get(r)
        hint = None if ref is None or frame is None else basis[ref[0]] @ ref[1][frame]
        grip = None if r not in grips else (parent.T @ grips[r][0], grips[r][1])
        first, second = _limb(a, b, c, a+parent.T @ (goal-start), pole, hint, grip)
        turns[upper], turns[lower] = first, first.T @ second
        if r in orientations:
            turns[end] = second.T @ parent.T @ orientations[r]
    deltas = {}
    if _norm(shift) > 1e-9:
        deltas['Root'] = shift
    for role, turn in turns.items():
        if turn is not _I and np.max(np.abs(turn-_I)) > 1e-9:
            local = basis[roles[role]]
            deltas[role] = _quat(local.T @ turn @ local)
    return deltas
