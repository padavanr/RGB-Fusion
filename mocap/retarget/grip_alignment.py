"""Fit the palm-fixed finger cylinders to one finite rod in take coordinates."""
import numpy as np


_HANDS = ('LeftHand', 'RightHand')


def _dot(a, b):
    return np.sum(a*b, axis=-1)


def _unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1.e-12)


def _runs(active):
    return np.flatnonzero(np.diff(np.r_[False, active, False])).reshape(-1, 2)


def _turn(axis, angle):
    x, y, z = axis.T
    cross = np.zeros((len(axis), 3, 3))
    cross[:, 0, 1], cross[:, 1, 0] = -z, z
    cross[:, 0, 2], cross[:, 2, 0] = y, -y
    cross[:, 1, 2], cross[:, 2, 1] = -x, x
    return (np.eye(3) + np.sin(angle)[:, None, None]*cross
            + (1.-np.cos(angle))[:, None, None]*(cross @ cross))


def _apply(matrix, vec):
    return (matrix @ vec[..., None])[..., 0]


def _directed(axis):
    # A cylinder is unoriented. Unwrap storage sign changes before measuring
    # the longitudinal separation, including when the leading hand changes.
    flips = _dot(axis[1:], axis[:-1]) < 0.
    return axis*np.r_[1., np.cumprod(np.where(flips, -1., 1.))][:, None]


def _width(anchors, role, points, targets):
    index = anchors['roles'].get(role+'Index1')
    pinky = anchors['roles'].get(role+'Pinky1')
    if index is not None and pinky is not None:
        rest = anchors['bind']
        width = np.linalg.norm(rest[index, :3, 3]-rest[pinky, :3, 3])
        if width > 1.e-6:
            return width
    # Old palettes can contain the hand without individual digit channels.
    if role in targets:
        pos, _, w = targets[role]
        return .67*np.median(np.linalg.norm((points-pos)[w > 0.], axis=1))
    return 0.


def _centres(data, centre, axis, length, weights, widths):
    """Project onto the shaft, leaving space for the fingers at the ends."""
    along = _dot(data[:, :, :3]-centre[:, None], axis[:, None])
    margins = np.minimum(.55*widths, length[:, None]*.25)
    limit = length[:, None]*.5-margins
    along = np.clip(along, -limit, limit)
    gap = margins.sum(1)
    span = along[:, 1]-along[:, 0]
    paired = (weights.min(1) > 0.) & (length > 0.)
    # Resolve coincident grips in a consistent order within each two-hand hold.
    # A releasing hand may cross its partner freely before the next hold.
    for a, b in _runs(paired):
        ids = np.flatnonzero(abs(span[a:b]) < gap[a:b])+a
        if not len(ids):
            continue
        order = -1. if span[a:b] @ weights[a:b].min(1) < 0. else 1.
        left = np.clip(order*along[ids].mean(1)-gap[ids]*.5,
                       -limit[ids, 0], limit[ids, 1]-gap[ids])
        pair = order*np.column_stack((left, left+gap[ids]))
        # A weakly approaching hand cannot pull the planted one sideways.
        t = np.maximum(0., 2.*weights[ids, ::-1]-1.)
        along[ids] += t*t*(3.-2.*t)*(pair-along[ids])
    return centre[:, None] + along[:, :, None]*axis[:, None]


def _swing(palm, rod, lever):
    cross = np.cross(palm, rod)
    sine = np.linalg.norm(cross, axis=1)
    angle = np.arctan2(sine, _dot(palm, rod))
    ambiguous = (sine < 1.e-8) & (angle > 1.)
    if ambiguous.any():
        # Keep the palm on the same side of the rod at an exact half turn.
        radial = lever-_dot(lever, palm)[:, None]*palm
        bad = np.linalg.norm(radial, axis=1) < 1.e-8
        radial[bad] = np.cross(palm[bad], np.eye(3)[np.argmin(abs(palm[bad]), axis=1)])
        cross[ambiguous] = radial[ambiguous]
    return _unit(cross), angle


def _phase(axis, lever):
    """Signed roll after transporting the palm around the changing axis."""
    radial = _unit(lever - _dot(lever, axis)[:, None]*axis)
    swing = _turn(*_swing(axis[:-1], axis[1:], radial[:-1]))
    pred = _apply(swing, radial[:-1])
    angle = np.arctan2(_dot(np.cross(pred, radial[1:]), axis[1:]), _dot(pred, radial[1:]))
    return np.r_[0., np.cumsum(angle)]


def _steady_roll(palm, rod, lever, turn, frames, weight):
    # Near an opposing axis the shortest swing can add a full revolution
    # of unwanted twist. Interpolate only the *extra* roll there, preserving
    # the actor's original twist and both ends of each fully closed hold.
    closed = np.flatnonzero(weight >= 1.)
    for ids in np.split(closed, np.flatnonzero(np.diff(frames[closed]) != 1)+1):
        if len(ids) < 4:
            continue
        x, y = palm[ids], rod[ids]
        reliable = _dot(x, y) > 0.
        if reliable.all():
            continue
        phase = _phase(y, _apply(turn[ids], lever[ids])) - _phase(x, lever[ids])
        reliable[[0, -1]] = True
        i = np.flatnonzero(reliable)
        desired = np.interp(np.arange(len(ids)), i, np.unwrap(phase[i]))
        turn[ids] = _turn(y, desired-phase) @ turn[ids]


def _approach(mask, fps, shift, turns, valid, position, basis):
    """Prepare a blocking wrist turn before touch, and relax it after release.

    Ease from the live FK edits towards the unedited take plus the solved
    correction. Keep at least one free sample between separate grasps.
    """
    from .full_body_ik import Approach
    fade = max(1, round(.10*fps))
    result = {}
    for a, b in _runs(~mask):
        steps = min(fade, (b-a-1)//2 if a and b<len(mask) else b-a)
        for edge, sign in ((a-1, 1), (b, -1)):
            if not 0 <= edge < len(mask) or not mask[edge]:
                continue
            for k in range(1,steps+1):
                frame = edge+sign*k
                if not valid[frame]:
                    break
                t = 1.-k/(steps+1)
                orientation = Approach(turns[edge] @ basis[frame], turns[edge])
                result[frame] = (edge, position[frame]+shift[edge], orientation, t*t*(3.-2.*t))
    return result


def align(targets, samples, anchors, shaft, *, clearance=None, fps=30.):
    """Adjust newly built wrist targets. The caller still applies the contact weight once."""
    shaft = np.asarray(shaft, dtype=float)
    if shaft.shape != (len(samples), 7) or not np.isfinite(shaft).all() or np.any(shaft[:, 6] < 0.):
        raise ValueError('Invalid handle axis track.')
    length = shaft[:, 6]
    valid = length > 0.
    if np.any(np.linalg.norm(shaft[valid, 3:6], axis=1) < 1.e-8):
        raise ValueError('Invalid handle axis.')
    data = np.asarray(samples, dtype=float)
    axis = _directed(_unit(shaft[:, 3:6]))
    weights = np.zeros((len(shaft), 2))
    widths = np.zeros(2)
    for j, role in enumerate(_HANDS):
        if role in targets:
            weights[:, j] = targets[role][2]
            widths[j] = _width(anchors, role, data[:, j, :3], targets)
    centres = _centres(data, shaft[:, :3], axis, length, weights, widths)
    for j, role in enumerate(_HANDS):
        if role not in targets:
            continue
        pos, rotation, weight = targets[role]
        active = valid & (weight > 0.)
        if not active.any():
            continue
        palm = _unit(data[:, j, 3:6])
        direction = axis.copy()
        # Pick one sign per continuous grasp, not the nearest sign per frame.
        # The latter turns a crossing of 90 degrees into a 180 degree pop.
        agreement = _dot(palm, direction)*weight
        for a, b in _runs(active):
            if agreement[a:b].sum() < 0.:
                direction[a:b] *= -1.
        start = data[active, j, :3]
        initial = pos.copy()
        pos[active] += centres[active, j]-start
        if rotation is None:
            continue
        lever = centres[active, j]-pos[active]
        spin, angle = _swing(palm[active], direction[active], lever)
        w = weight[active]
        if clearance is not None:
            # Finger flexion has its own ease. Once the cylinder reaches
            # the finger envelope, rotating a fraction of the wrist through
            # a closed fist is no longer a feasible path.
            dist = np.linalg.norm(centres[active,j]-start, axis=1)
            seat = (dist <= max(.075,1.55*widths[j])) | (w >= .9)
            w[seat] = 1.
        turn = _turn(spin, angle)
        _steady_roll(palm[active], direction[active], lever, turn, np.flatnonzero(active), w)
        original_rotation = rotation.copy() if clearance is not None else rotation
        rotation[active] = turn @ rotation[active]
        # Wrist positions interpolate linearly, orientations on a sphere.
        # Compensate for the rotated palm offset *at the eased angle*. Otherwise
        # the hand cuts through the shaft on approach and release.
        partial = w < 1.
        turn[partial] = _turn(spin[partial], w[partial]*angle[partial])
        offset = _apply(turn, lever)
        pos[active] += (lever-offset)/w[:, None]
        if clearance is not None:
            seated = np.zeros(len(data), bool)
            seated[active] = seat
            turns = np.tile(np.eye(3), (len(data),1,1))
            turns[active] = turn
            clearance[role] = (seated, _approach(seated, fps, pos-initial, turns, valid,
                                                initial, original_rotation))
