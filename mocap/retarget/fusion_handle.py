"""Fit the mapped phalanges around a rod in the character's hand frame."""

import numpy as np


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-10)


def hand_diameter(handle, side, frames):
    """Resolve the same per-hand diameter for the finger fit and wrist export."""
    diameter = float(handle['diameter_mm'])
    if not 12. <= diameter <= 70.:
        raise ValueError('Invalid handle diameter.')
    if 'hand_diameters_mm' not in handle:
        return diameter
    sizes = np.asarray(handle['hand_diameters_mm'], dtype=float)
    if sizes.shape != (2, frames) or not np.all((sizes >= 12.) & (sizes <= 70.)):
        raise ValueError('Invalid hand diameter track.')
    row = sizes[side]
    return float(row[0]) if np.ptp(row) == 0. else row


def handle_frame(wrist, knuckles, sign, diameter_mm):
    """Rod centre and axis in metres, for rest points or batches of posed points.

    Knuckles run from Index1 to Pinky1. Left is +1, right is -1. Only use
    points fixed to the palm so that curling a finger cannot move the rod.
    """
    roots = np.asarray(knuckles, dtype=float)
    forward = _unit(roots[..., 1:3, :].mean(-2) - wrist)
    across = roots[..., 0, :] - roots[..., 3, :]
    width = np.linalg.norm(across, axis=-1, keepdims=True)
    inward = sign * _unit(np.cross(forward, across))
    origin = roots.mean(-2)
    # Allow for the palm's transverse arch and the pads over the knuckles.
    arch = np.max(((roots - origin[..., None, :]) * inward[..., None, :]).sum(-1),
                  axis=-1, keepdims=True)
    # At the base of each finger most vertex weights still belong to the
    # palm. Allow for these immobile pads, including long narrow hands.
    length = np.linalg.norm(roots[..., 1:3, :].mean(-2) - wrist, axis=-1, keepdims=True)
    radius = np.asarray(diameter_mm, dtype=float)[..., None] * .0005
    height = arch + np.maximum(.307 * width, .218 * length) + radius
    center = origin - .085 * width * forward + height * inward
    valid = (width > 1e-6) & (np.linalg.norm(inward, axis=-1, keepdims=True) > .99)
    return center, np.where(valid, _unit(across), 0.)


def grip_for_hand(handle_grip, wrist, chains, sign, frames):
    """Ignore stale tracks and hands without enough points to locate a handle."""
    if not isinstance(handle_grip, dict) or any(not c or c[0][0] != 0 for c in chains[1:]):
        return None
    try:
        diameter = hand_diameter(handle_grip, 0 if sign == 1 else 1, frames)
        weights = np.asarray(handle_grip['weights'], dtype=float)
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    if weights.shape != (2, frames):
        return None
    weight = weights[0 if sign == 1 else 1]
    if not np.all((weight >= 0.) & (weight <= 1.)) or not weight.any():
        return None
    if np.ndim(diameter) and np.ptp(diameter[weight > 0.]) < 1.e-8:
        diameter = float(diameter[weight.argmax()])
    roots = np.array([c[0][2] for c in chains[1:]])
    center, axis = handle_frame(wrist, roots, sign, diameter)
    if np.linalg.norm(axis) < .99 or not np.isfinite(center).all():
        return None
    return weight, center, axis, np.linalg.norm(roots[0] - roots[3]), diameter * .0005


def _wrapped(chain, digit, lengths, axes, grip):
    """Successive tangents in the plane normal to the rod, from each joint."""
    _, center, axis, width, radius = grip
    _, radial, inward = axes
    point = chain[0][2]
    # Keep the digits in separate lanes even when the line of knuckles is
    # oblique to the wrist. The thumb approaches from the other side.
    transverse = axis @ radial
    if transverse < .5:
        return None
    forward = _unit(axes[0] - (axes[0] @ axis) * axis)
    if digit:
        fan = np.radians(([0., 6., 2., -2., -5.][digit], 0., 0.))
        pads = width * [0., 1., .96, .93, .8][digit] * np.array([.22, .18, .15])
        limits = np.radians([83., 105., 75.])
        previous = 0.
    else:
        # A two-bone thumb starts at the outer knuckle and can point back
        # towards the wrist around a handle wider than this small palm.
        fan = np.radians([64., 17., -17.])[-len(chain):]
        pads = width * np.array([.24, .21, .17])[-len(chain):]
        limits = np.radians([125., 40., 55.])
        previous = limits[0]
    target = []
    for k, length in enumerate(lengths):
        delta = center - point
        x, z = delta @ forward, delta @ inward
        # A phalanx centreline is tangent to the handle plus the thickness
        # of its pad. Limit the last pad by the actual distal link length.
        pad = min(pads[k], .65 * length) if k == len(chain) - 1 else pads[k]
        tangent = np.arcsin(min(1., (radius + pad) / max(np.hypot(x, z), 1e-8)))
        angle = np.arctan2(z, x)
        if digit:
            if angle < 0.:
                angle += 2. * np.pi
            bend = np.clip(angle - tangent, previous, previous + limits[k])
            if k == len(chain) - 1 and bend > np.pi:
                # Long fingertips can reach the palm before they meet a
                # narrow handle. Limit the final fold by the remaining gap.
                room = np.clip((radius - z - max(pad, .28 * length)) / length, 0., 1.)
                bend = max(previous, min(bend, np.pi + np.arcsin(room)))
        else:
            bend = np.clip(angle + tangent, max(0., previous - limits[k]), previous)
        direction = forward * np.cos(bend) + inward * np.sin(bend)
        direction = _unit(direction + axis * ((np.tan(fan[k]) - direction @ radial) / transverse))
        target.append(direction)
        point = point + length * direction
        previous = bend
    return np.array(target)


def fit_handle(goal, digit, chain, segments, axes, grip, sample=None, rolls=None, fps=None):
    """Interpolate anatomical flexion, including distal turns beyond 180°."""
    if len(chain) < 2 or any(joint != k for k, (joint, _, _) in enumerate(chain)):
        return
    if any(v is None or not np.isfinite(v).all() for v in segments):
        return
    lengths = np.linalg.norm(segments, axis=-1)
    if np.min(lengths) < 1e-7:
        return
    weight, centers, axis, width, radius = grip
    knots = None
    if np.ndim(radius):
        # Fit a bounded set of representative cross sections once, even
        # for a long sliding motion. The palm normal is also the direction
        # of the change in cylinder centre as the radius increases.
        used = radius[weight > 0.]
        knots = np.linspace(used.min(), used.max(), 1+int(np.ceil(np.ptp(used)/.0025)))
        targets = []
        for r in knots:
            c = centers[0]+(r-radius[0])*axes[2]
            section = _wrapped(chain, digit, lengths, axes, (weight, c, axis, width, r))
            if section is None:
                return
            targets.append(section)
        target = np.stack(targets)
    else:
        target = _wrapped(chain, digit, lengths, axes, grip)
        if target is None:
            return
    if sample:
        from .finger_fit import fit
        if fit(goal, digit, chain, segments, axes, grip, target, sample, rolls or {}, fps, knots):
            return
    weight = grip[0]
    active = weight > 0.
    amount = weight[active, None]
    forward, radial, inward = axes

    def angles(directions):
        bend = np.unwrap(np.arctan2(directions @ inward, directions @ forward), axis=-1)
        fan = np.arcsin(np.clip(directions @ radial, -1., 1.))
        return bend, fan

    initial = angles(goal[active, :len(chain)])
    final = angles(target)
    if knots is not None:
        final = tuple(interpolate(knots, v, radius[active]) for v in final)
    bend, fan = [(a * (1. - amount) + b * amount)[..., None] for a, b in zip(initial, final)]
    plane = forward * np.cos(bend) + inward * np.sin(bend)
    goal[active, :len(chain)] = plane * np.cos(fan) + radial * np.sin(fan)


def interpolate(knots, values, radius):
    """Blend angles along the diameter profile without quantising frame values."""
    index = np.interp(radius, knots, np.arange(len(knots)))
    lo = index.astype(int)
    hi = np.minimum(lo+1, len(knots)-1)
    fraction = (index-lo).reshape((-1,)+(1,)*(values.ndim-1))
    return values[lo]+fraction*(values[hi]-values[lo])
