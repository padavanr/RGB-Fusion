"""Wrist targets and a palm-space handle for editing a retargeted Rod take.

The bake stores the centre, axis and blend weight of each palm at every
frame. These are in the same Y-up metres as the unedited skin palette.
This module also runs inside Blender, without Qt or SciPy.
"""
import json
from pathlib import Path

import numpy as np

from .file_paths import io_path
from .rod_bake import FILE, weights as contact_weights


_HANDS = ('LeftHand', 'RightHand')


def _read(folder, frames):
    root = Path(io_path(folder))
    path, meta = root/FILE, root/'fusion-grasp.json'
    if not path.is_file() or not meta.is_file():
        return None
    if not 1 <= frames <= 54000 or path.stat().st_size > 4 << 20 or meta.stat().st_size > 8 << 20:
        raise ValueError('Invalid handle preview size.')
    grasp = json.loads(meta.read_text(encoding='utf8'))
    if not isinstance(grasp, dict):
        raise ValueError('Invalid handle grip.')
    desc = grasp.get('handle_grip')
    if grasp.get('manual') or desc is None:
        return None
    diameter = desc.get('diameter_mm') if isinstance(desc, dict) else None
    if type(diameter) not in (int, float) or not 12 <= diameter <= 70:
        raise ValueError('Invalid handle diameter.')
    data = np.load(path, allow_pickle=False, mmap_mode='r')
    if not isinstance(data, np.ndarray):
        data.close()
        raise ValueError('Expected a handle preview array.')
    if (data.shape != (frames, 2, 7) or data.dtype != np.float32
            or not np.isfinite(data).all() or np.any(abs(data[..., :3]) > 1e4)
            or np.any((data[..., 6] < 0.) | (data[..., 6] > 1.))):
        raise ValueError('Invalid handle preview.')
    # A hand with missing finger bones may have contact timing but no baked
    # grip. Never infer an IK target for it from the other hand.
    active = data[..., 6] > 0.
    if not active.any():
        return None
    axis = np.linalg.norm(data[..., 3:6][active].astype(float), axis=1)
    if np.any((axis < 1.e-6) | (axis > 1e4)):
        raise ValueError('Invalid handle axis.')
    if 'weights' in desc:
        weights = np.asarray(desc['weights'], dtype=float)
        used = active.any(0)
        if (weights.shape != (2, frames) or not np.isfinite(weights).all()
                or not np.allclose(data[:, used, 6], weights[used].T, rtol=0., atol=1e-6)):
            raise ValueError('Handle timing differs from its bake.')
    return data, diameter * .001


def _weights(samples, fps):
    # rod_bake already eased the measured contacts. Preserve them exactly.
    # For older binary intervals, ease only inside the hold, allowing the
    # entire release or regrip gap to follow the user's edits.
    w = samples.astype(float)
    if np.any((w > 0.) & (w < 1.)):
        return w
    edges = np.flatnonzero(np.diff(np.r_[False, w > 0., False]))
    control = dict(start=0., frames=len(w), fps=fps, ranges=[edges.reshape(-1, 2).tolist(), []])
    return contact_weights(control, 0., fps, len(w))[0]


def build(folder, matrices, anchors, fps, shaft=None, *, clearance=None):
    """Return world-space position, orientation and weight tracks keyed by hand.

    With a finite shaft track (centre XYZ, direction XYZ, length in metres),
    align the baked finger cylinders to its common axis. Without that track
    retain the old wrist trajectory including sliding, roll and regrips.
    """
    count = anchors['frames']
    raw = _read(folder, count)
    if raw is None:
        return {}
    if len(matrices) != count or not np.isfinite(fps) or fps <= 0.:
        raise ValueError('Invalid grip animation timing.')
    data, _ = raw
    targets = {}
    for j, role in enumerate(_HANDS):
        i = anchors['roles'].get(role)
        if i is None or not data[:, j, 6].any():
            continue
        poses = matrices[:, i] @ np.asarray(anchors['bind'][i], dtype=float)
        if poses.shape != (count, 4, 4) or not np.isfinite(poses).all():
            raise ValueError('Invalid wrist motion.')
        # FBX armatures often carry a 0.01 scale. Strip scale and small
        # shear before passing rotations to the solver. A reflected basis
        # cannot represent a rotation, so use a position-only target there.
        basis = poses[:, :3, :3]
        rotation = None
        if np.all(np.linalg.det(basis) > 1.e-18):
            u, _, vt = np.linalg.svd(basis)
            rotation = u @ vt
        targets[role] = poses[:, :3, 3].copy(), rotation, _weights(data[:, j, 6], fps)
    if shaft is not None:
        from .grip_alignment import align
        align(targets, data, anchors, shaft, clearance=clearance, fps=fps)
    return targets


def preview(folder, matrices, anchors):
    """Recover the palm-fixed points once, without mapping the whole preview."""
    raw = _read(folder, anchors['frames'])
    if raw is None:
        return None
    data, diameter = raw
    grips = []
    for j, role in enumerate(_HANDS):
        i = anchors['roles'].get(role)
        weights = data[:, j, 6].copy()
        if i is None or not weights.any():
            continue
        frame = int(weights.argmax())
        # rod_bake.write_centers used the skin matrix itself, not M @ bind.
        palm = np.array([*data[frame, j, :3], 1.], dtype=float)
        axis = np.array([*data[frame, j, 3:6], 0.], dtype=float)
        try:
            local = np.linalg.solve(matrices[frame, i], np.column_stack((palm, axis)))
        except np.linalg.LinAlgError as e:
            raise ValueError('Invalid handle transform.') from e
        reference = data[:, j, :6].astype(float).reshape(-1, 2, 3)
        grips.append((i, local, weights, reference))
    if not grips:
        return None
    # Older takes did not store object endpoints. Approximate the length
    # only for those takes or when the user turns off the grip constraint.
    pair = (data[..., 6] > 0.).all(1)
    span = np.linalg.norm(data[pair, 0, :3]-data[pair, 1, :3], axis=1)
    length = max(.32, float(span.max(initial=0.))+.18)
    from .rod_bake import load_shaft
    shaft = load_shaft(folder, anchors['frames'])
    if shaft is not None:
        path = Path(io_path(Path(folder)/'fusion-grasp.json'))
        profile = json.loads(path.read_text(encoding='utf8'))['handle_grip'].get('diameters_mm')
        if profile is not None:
            if (not isinstance(profile,list) or len(profile)!=3
                    or any(type(d) not in (float,int) or not 12<=d<=70 for d in profile)):
                raise ValueError('Invalid handle profile.')
            return grips, diameter, length, shaft, tuple(profile)
    return (grips, diameter, length, shaft) if shaft is not None else (grips, diameter, length)


def segment(handle, pose, frame, locked=False):
    """Visible shaft centre, unit axis, diameter and length in metres."""
    if handle is None:
        return None
    grips, diameter, length = handle[:3]
    if locked and len(handle) > 3:
        line = handle[3][frame]
        if line[6] > 0.:
            return line[:3], line[3:6], diameter, float(line[6])
        return None
    # Match animation_layers.wrist_samples. When the handle constrains the
    # actor, even an unreachable hand must not drag the reference along.
    palms = [(float(w[frame]), reference[frame] if locked else (pose[i] @ local)[:3].T)
             for i, local, w, reference in grips if w[frame] > 0.]
    if not palms:
        return None
    palms.sort(key=lambda item: -item[0])
    weight, (centre, axis) = palms[0]
    axis = axis / max(np.linalg.norm(axis), 1.e-8)
    if len(palms) == 2:
        other, (second, _) = palms[1]
        across = second-centre
        span = np.linalg.norm(across)
        if span > .05:
            # Pivot around the still-closed hand as the other one releases.
            along = across/span
            if along @ axis < 0.:
                along = -along
            axis += other*(along-axis)
            axis /= max(np.linalg.norm(axis), 1.e-8)
            centre = centre + (other/(weight+other))*(across @ axis)*axis
            length = max(length, other*span+.18)
    return centre, axis, diameter, length
