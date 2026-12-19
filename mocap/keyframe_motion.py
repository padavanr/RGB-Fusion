"""Local neural in-betweening for one editable layer of character poses."""

import base64
from math import comb

import numpy as np


# Two 16-unit tanh layers and a six-way velocity head, fp16, little endian.
# Reproduce with tools/train_keyframe_motion.py --write (synthetic data only).
_WEIGHTS = (
    'eTeSLng5VrDgsUa1FCzMtoWy0DjbL9wvQR41tgWvZrcJsTgeibXqrwA1VLTfsRmlCyIDOPywCarhsqEsCbIrMuutgrkj'
    'KFy0qjOVttoxW7GTOCyu9Do+MuO7TK77NAu16a8iuAWvlzeqMIUpXrRkKnQ3tSWvN7WyUjJHLh4qYjkQLi2vNRZUMJm5'
    'xaRkN/4vprWWsZmo4jc3rxQ5CDXmtj+xF7U3s4Uvu7FUMNu0fK4iNE+yizQJNjSwuzSPs1Y50TN4qYw1paoLNWEeAjf2'
    'ORgu5LihKR40CbUJqJguUKnQMbU4jDRJNZA3pDlSrAo0tjpKOTc5H7GoMB6lMrQCO2kkl6sMNO22Fy9tNLM0Y6z3IVqy'
    'ozTmNz2yUyaWja+xqLlKHQeodrFWM564Tbn+M2m1Rbmlteq4JjEeLbq4wyZ4qyyzm7cctQS03rSYO/C5ISExpQ6wAbWz'
    'taMxnj37tFIzRbLIMiW2wbERsX6yHrHcK9+0ryrKs2+ywyUPsYstjresNvGqQjfJsjYzhiiqMxoy1jexroy27jDLNAY1'
    'ujj1udcyx7KCLs2zSC0euOutFKkbqIK0Irk9NCU11zcRMUiphTPIsaAwvi2orYG0erHNKhg0g7DDsjQwYjRCK6s3yrf/'
    'LHwqkjMWNvq0C7daNki2zTLJtKY1GjSWLAixezXdMU23qS58tPY2QrdNJCorWjUAuaUwHjj7r6Cwq7QWt1g2UDS8Nbii'
    '3iyMODSwOrQ4Oey1BTrVsMuzFrJyJzmigzRbJRWtTDI4KeMxyjlJrzc9vTiqOZ4zX6iktKE5Qa8hPDWvDjqBszg54jFi'
    'NQonYjU5uIk6mD0ktK+7wbVqsPA1bKjiKkAkwDSQEj0u8iVvtBo2bzJqNnA0iSvos4EyoLFsNdq4eztjtAyxrjWjLHY0'
    '+TkMtKi7yjjmNhOzijEktAg40bOuOXE2sjN4NB04cDIWOGGsD7IANpg4ljEmOXo4V64wL42oSCWhNs+whTUAOc22BzmL'
    'NSuxiLaoMJYdoSlGsIS45yskMc6rcDOtLrwxTKlROXY4PDURs5o0jTU5uI41MjmOr14xNTlMJm+zCLimtt61+rsbsvE0'
    'Zq9UtzO2jK5BMKi4jTo9NFk3LaDst9S59bXqN+42by5TN0+4bS88NQkwFrhSNSq6Pi52NK43fbc1umU8BTZ1tBU5VjVQ'
    'O/03vbodO5av3rEzsC0xHz0prSmwcinPsPy6z7DkMa8sTzMHugg08rIUsp6u7y8qNH40ATdvL/m0+izVsuwzijZNuEoo'
    '8DEwtNm0U7QNuhQupzZaO3e1QrCIL1a6FDYJiYI0bDW2Mukyjqc='
)


def _decode(encoded):
    flat = np.frombuffer(base64.b64decode(encoded, validate=True), dtype='<f2').astype(float)
    return tuple(part.reshape(shape) for part, shape in zip(
        np.split(flat, (112, 128, 384, 400, 496)), ((16, 7), 16, (16, 16), 16, (6, 16), 6)))


def _basis(t):
    """Degree-eight Bernstein basis."""
    i = np.arange(9)
    return [comb(8, j) for j in range(9)] * t[:, None]**i * (1.-t[:, None])**(8-i)


def _controls(inputs, params):
    """Infer a monotone curve with fixed positions and velocities at the keys."""
    a, b, c, d, e, f = params
    hidden = np.tanh(inputs @ a.T + b)
    logits = np.tanh(hidden @ c.T + d) @ e.T + f
    spans = np.exp(logits - logits.max(axis=1, keepdims=True))
    start, end = ((inputs[:, 4:6] + 1.) / 8.).T
    spans *= ((1. - start - end) / spans.sum(1))[:, None]
    return np.column_stack((np.zeros(len(inputs)), start, start[:, None] + spans.cumsum(1),
                            np.ones(len(inputs))))


# Relative timing (lead to follow-through) and inertia, in training units.
_JOINTS = {
    'Root': (-.40, 1.), 'Hips': (-.7, .85), 'Spine': (-.55, .7), 'Spine1': (-.35, .6),
    'Spine2': (-.15, .55), 'Neck': (.25, -.25), 'Head': (.55, .2),
    'Shoulder': (-1., .25), 'Arm': (-.6, .1), 'ForeArm': (.25, -.2), 'Hand': (.88, -.55),
    'UpLeg': (-.6, .65), 'Leg': (.1, .2), 'Foot': (.55, -.3), 'ToeBase': (.85, -.75),
}


def _parent(role):
    from .retarget.mapping import NAMES, PARENTS
    if role == 'Root':
        return None
    if role in NAMES:
        p = PARENTS[NAMES.index(role)]
        return NAMES[p] if p >= 0 else None
    # Easy finger roles end in 1, 2 or 3.
    return role.split('Hand')[0] + 'Hand' if role.endswith('1') else role[:-1] + str(int(role[-1])-1)


def _features(layer, role, frames, positions, fps):
    from .retarget.animation_layers import value
    bone = role.removesuffix('IK')
    phase, mass = _JOINTS.get(bone.removeprefix('Left').removeprefix('Right'), (1., -.9))
    spans = np.diff(frames)
    delta = np.diff(positions, axis=0)
    speed = delta / spans[:, None]
    # The harmonic mean passes through successive keys in the same direction.
    # A turnaround, a hold or either end of the sequence has zero velocity.
    before, after = speed[:-1], speed[1:]
    velocity = np.zeros_like(positions)
    np.divide(2.*before*after, before+after, out=velocity[1:-1], where=before*after > 0.)
    slopes = np.zeros((*speed.shape, 2))
    for i, v in enumerate((velocity[:-1], velocity[1:])):
        np.divide(v, speed, out=slopes[:, :, i], where=speed != 0.)
    x = np.empty((*delta.shape, 7))
    x[:, :, :2] = phase, mass
    x[:, :, 2] = np.clip(np.log2(spans / (.5*fps)) / 2., -1., 1.)[:, None]
    x[:, :, 3] = np.minimum(2., abs(delta) / (30. if role == 'Root' or role.endswith('IK') else 60.)) - 1.
    x[:, :, 4:6] = slopes - 1.
    x[:, :, 6] = 0.
    parent = _parent(bone)
    if parent in layer['keys']:
        track = np.array([value(layer, parent, int(f)) for f in frames]) * layer['weight']
        x[:, :, 6] = np.tanh(np.diff(track, axis=0) / 45.) * np.sign(delta)
    return x.reshape(-1, 7)


def _rotation_offset(base, correction, actual_base):
    from scipy.spatial.transform import Rotation
    # A separate layer multiplies on the right. Restrict extreme multi-turn
    # inputs to a small local rotation, away from the XYZ singularity.
    correction *= np.minimum(1., 70. / np.maximum(1., abs(correction).sum(1)))[:, None]
    a = Rotation.from_quat(np.roll(actual_base,-1,axis=-1))
    b = Rotation.from_euler('xyz', base + correction, degrees=True)
    return (a.inv() * b).as_euler('xyz', degrees=True)


def generate(layer, fps):
    """Return a new additive layer to place immediately after the source.

    Only interpolate keyed channels. The model learns the timing of a reach,
    not foot constraints or unobserved poses. The input is never edited.
    """
    from .retarget.animation_layers import validate, _continuous_angles, _rotational, rotation_at
    validate({'version': 1, 'layers': [layer]}, frames=float('inf'))
    if not np.isfinite(fps) or fps <= 0.:
        raise ValueError('Expected positive frame rate.')
    keys = {}
    output = dict(name='Neural transition', weight=1., mute=False, keys=keys)
    if layer['mute'] or not layer['weight']:
        return output
    params = _decode(_WEIGHTS)
    for role, track in layer['keys'].items():
        if len(track) < 2:
            continue
        frames = np.asarray([k[0] for k in track], dtype=np.int64)
        rotational = _rotational(role)
        poses = (_continuous_angles(track)[0] if rotational else np.asarray(track)[:,1:])*layer['weight']
        features = _features(layer, role, frames, poses, fps)
        controls = _controls(features, params).reshape(-1, 3, 9)
        rows = []
        for i, gap in enumerate(np.diff(frames)):
            start = int(frames[i])
            rows.append([start, 0., 0., 0.])
            travel = poses[i+1] - poses[i]
            if gap < 2 or not travel.any():
                continue
            # Dense for normal transitions. Bound sampling for widely
            # separated keys without changing any authored frame number.
            samples = np.linspace(0, gap, min(gap, 512)+1).round().astype(int)[1:-1]
            t = samples / gap
            progress = _basis(t) @ controls[i].T
            base = (t*t*(3.-2.*t))[:, None]
            difference = travel * (progress - base)
            if rotational:
                model_base = poses[i] + travel*base
                actual_base = rotation_at(layer,role,start+samples,layer['weight'])
                difference = _rotation_offset(model_base, difference, actual_base)
            rows.extend([start + int(k), *xyz] for k, xyz in zip(samples, difference.tolist()))
        if len(rows) >= len(track):
            rows.append([int(frames[-1]), 0., 0., 0.])
            keys[role] = rows
    return output
