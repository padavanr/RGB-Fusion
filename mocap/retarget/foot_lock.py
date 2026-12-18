"""Infer support targets once from the unedited Easy preview, in Y-up metres."""
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from .file_paths import io_path
from .mapping import NAMES


def _runs(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def _contacts(folder, count, fps):
    """Source contacts are optional evidence, never authority over a moving foot."""
    path = folder/'motion-source-contacts.npz'
    if path.is_file():
        try:
            with np.load(path, allow_pickle=False) as data:
                active = data['active']
                if (active.shape in ((count, 4), (count, 2)) and active.dtype == bool
                        and np.isclose(float(data['fps']), fps, rtol=1e-4)):
                    return active[:, :2]
        except (OSError, EOFError, KeyError, TypeError, ValueError, BadZipFile):
            pass
    return np.zeros((count, 2), bool)


def _geometry(folder):
    path = folder/'mixamo-contact-geometry.npz'
    if not path.is_file():
        return {}
    result = {}
    try:
        with np.load(path, allow_pickle=False) as data:
            for side in ('0', '1'):
                vertices, weights = data['foot_v'+side], data['foot_w'+side]
                if (vertices.shape != (len(vertices), 3) or weights.shape != (len(vertices), len(NAMES))
                        or not len(vertices) or not np.isfinite(vertices).all() or not np.isfinite(weights).all()
                        or weights.min() < 0 or not np.allclose(weights.sum(axis=1), 1., atol=.001)):
                    continue
                groups = data['heel'+side], data['toe'+side]
                if all(ids.ndim == 1 and ids.dtype.kind in 'iu' and len(ids)
                       and ids.min() >= 0 and ids.max() < len(vertices) for ids in groups):
                    result[int(side)] = np.column_stack((vertices, np.ones(len(vertices)))), weights, groups
    except (OSError, EOFError, IndexError, KeyError, TypeError, ValueError, BadZipFile):
        pass
    return result


def _soles(folder, matrices, anchors):
    """Skin heel and forefoot centroids using the actual registered sole vertices."""
    result = {}
    for side, (vertices, weights, groups) in _geometry(folder).items():
        points = []
        for ids in groups:
            # Sum in bind space first, independent of shoe mesh resolution.
            bind = weights[ids].T @ vertices[ids] / len(ids)
            xyz = np.zeros((len(matrices), 3))
            for role, local in zip(NAMES, bind):
                if local[3] > 1e-8:
                    xyz += matrices[:, anchors['roles'][role], :3] @ local
            points.append(xyz)
        result[side] = points
    return result


def floor_info(folder, matrices, anchors):
    """Precompute each sole's vertical skinning and its original below-floor allowance."""
    geometry = _geometry(Path(io_path(folder))) if folder is not None else {}
    result = {}
    for side, prefix in enumerate(('Left', 'Right')):
        if side in geometry:
            vertices, weights, _ = geometry[side]
            joints = np.flatnonzero(weights.max(axis=0) > 0.)
            palette = [anchors['roles'][NAMES[i]] for i in joints]
            skin = vertices[:, None, :]*weights[:, joints, None]
        else:
            palette = [anchors['roles'][prefix+name] for name in ('Foot', 'ToeBase')]
            points = anchors['bind'][palette, :, 3].copy()
            points[:, 1] = 0.
            skin = points[:, None, :]*np.eye(2)[..., None]
        skin = np.ascontiguousarray(skin.reshape(len(skin), -1))
        floor = np.empty(len(matrices))
        block = max(1, min(256, 1_000_000//len(skin)))
        for start in range(0, len(matrices), block):
            batch = matrices[start:start+block, palette, 1, :].reshape(-1, skin.shape[1])
            floor[start:start+len(batch)] = np.minimum(0., (batch @ skin.T).min(axis=1))
        result[prefix+'Foot'] = palette, skin, floor
    return result


def floor_lift(info, role, frame, posed):
    """Minimum upward displacement in metres for the edited FK pose."""
    palette, skin, floor = info[role]
    height = np.einsum('ij,j->i', skin, posed[palette, 1, :].reshape(-1)).min()
    lift = float(floor[frame]-height)
    return lift if lift > 1e-6 else 0.


def _stationary(points, heights, floor, scale, saved, fps):
    """Require a low, stationary material point over consecutive frame edges."""
    # Accommodate sole-height error on a saved support, but never trust a
    # stale contact flag over a clear jump or raised foot.
    near = abs(heights-floor) < np.where(saved[:, None], .05, .032)*scale
    if len(points) == 1:
        return near
    speed = np.linalg.norm(np.diff(points, axis=0), axis=-1)*fps/scale
    edges = near[:-1] & near[1:] & (speed < .27)
    # An isolated still frame at a turn is insufficient. Unlike a central
    # derivative, the two edges cannot cancel at a jump apex.
    minimum = min(len(points), max(3, round(.09*fps)))
    radius = max(1, round(.35*fps))
    held = np.zeros_like(near)
    for j in range(points.shape[1]):
        for start, stop in _runs(edges[:, j]):
            if stop+1-start < minimum or speed[start:stop, j].min() > .21:
                continue
            i = np.arange(start, stop+1)
            lo, hi = np.maximum(start, i-radius), np.minimum(stop, i+radius)
            drift = np.linalg.norm(points[hi, j]-points[lo, j], axis=-1)/scale
            # Low, deliberate sliding should not turn into a long planted step.
            held[i, j] = drift <= .014 + .026*(hi-lo)/fps
    return held


def _targets(pose, points, held, fps, scale):
    position = pose[:, :3, 3].copy()
    orientation = pose[:, :3, :3].copy()
    weight = np.zeros(len(pose))
    for start, end in _runs(held.any(axis=1)):
        if end-start < min(len(pose), max(3, round(.09*fps))):
            continue
        span = slice(start, end)
        p = position[span]
        rot = orientation[span]
        # Choose a real sample close to the middle of the pose distribution.
        # Averaging the matrices themselves would corrupt rig scale and roll.
        ref = np.linalg.norm(p-np.median(p, axis=0), axis=1).argmin()
        unit = rot/np.maximum(np.linalg.norm(rot, axis=1, keepdims=True), 1e-12)
        turned = np.sum(unit*unit[ref], axis=(1, 2)).min() < 1.+2.*np.cos(np.deg2rad(6.))
        pivoting = turned or np.ptp(p[:, 1]) > .012*scale
        if pivoting:
            # Leave the original turn or heel lift intact. Anchor the most
            # stable supported point instead of pinning the ankle in mid-roll.
            group = points[span]
            centers = np.median(group, axis=0)
            spread = np.linalg.norm(group-centers, axis=-1).mean(axis=0)
            pivot = np.argmin(spread + .04*(1.-held[span].mean(axis=0)))
            correction = centers[pivot]-group[:, pivot]
            # The lowest shoe vertex changes during a roll. Preserve baked
            # vertical clearance while locking the pivot on the ground plane.
            correction[:, 1] = 0.
        else:
            correction = np.median(p, axis=0)-p
            correction[:, 1] = p[ref, 1]-p[:, 1]
        # A long, slow glide with no stationary pivot must retain its path.
        if np.linalg.norm(correction, axis=1).max() <= .035*scale:
            p += correction
            if not pivoting:
                rot[:] = rot[ref]
        # Only fade inside the detected support. No pull on the swing frames.
        ramp = min(max(1., .11*fps), (end-start+1)//2)
        t = np.ones(end-start)
        if start:
            t = np.minimum(t, np.arange(1, end-start+1)/ramp)
        if end < len(pose):
            t = np.minimum(t, np.arange(end-start, 0, -1)/ramp)
        weight[span] = t*t*(3.-2.*t)
    return position, orientation, weight


def build(folder, matrices, anchors, fps):
    """Return Foot role -> (ankle position, scaled world axes, support weight)."""
    if not np.isfinite(fps) or fps <= 0 or not len(matrices):
        raise ValueError('Foot locking requires a nonempty animation with positive FPS.')
    folder = Path(io_path(folder)) if folder is not None else None
    soles = _soles(folder, matrices, anchors) if folder is not None else {}
    saved = _contacts(folder, len(matrices), fps) if folder is not None else np.zeros((len(matrices), 2), bool)
    entries = {}
    for side, prefix in enumerate(('Left', 'Right')):
        role = prefix+'Foot'
        foot, toe = (anchors['roles'][key] for key in (role, prefix+'ToeBase'))
        ankle_bind, toe_bind = anchors['bind'][foot], anchors['bind'][toe]
        pose = matrices[:, foot] @ ankle_bind
        ankle = pose[:, :3, 3]
        tip = matrices[:, toe, :3] @ toe_bind[:, 3]
        scale = np.clip(np.linalg.norm(ankle_bind[:3, 3]-toe_bind[:3, 3])/.14, .55, 1.8)
        if side in soles:
            heel, fore = soles[side]
        else:
            # Early saved clips and blank poses have no registered geometry.
            # Project bind ankle and toe down to the native rest floor, then
            # follow each projected point with its own skin transform.
            heel = ankle - matrices[:, foot, :3, 1]*ankle_bind[1, 3]
            fore = tip - matrices[:, toe, :3, 1]*toe_bind[1, 3]
        points = np.stack((heel, fore, ankle, tip), axis=1)
        heights = points[:, :, 1].copy()
        heights[:, 2] = heights[:, :2].min(axis=1)
        heights[:, 3] = heights[:, 1]
        entries[role] = pose, points, heights, scale
    # A raised foot cannot establish its own floor while the other supports.
    floor = np.percentile(np.concatenate([h[:, 2] for _, _, h, _ in entries.values()]), 2.)
    result = {}
    for side, (role, (pose, points, heights, scale)) in enumerate(entries.items()):
        held = _stationary(points, heights, floor, scale, saved[:, side], fps)
        result[role] = _targets(pose, points, held, fps, scale)
    return result
