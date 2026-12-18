"""Transfer one tracked handle from the video clock to a character take."""
import json
from pathlib import Path

import numpy as np

from .file_paths import io_path

FILE = 'handle-preview.npy'
SHAFT = 'handle-shaft.npy'


def load_shaft(folder, frames):
    """Character-space centre, unit direction and length. Zero length means no track."""
    path = Path(io_path(Path(folder)/SHAFT))
    if not path.is_file():
        return None
    if not 1 <= frames <= 54000 or path.stat().st_size > frames*28+4096:
        raise ValueError('Invalid shaft size.')
    track = np.load(path, allow_pickle=False, mmap_mode='r')
    if not isinstance(track, np.ndarray):
        track.close()
        raise ValueError('Invalid shaft array.')
    if (track.shape != (frames,7) or track.dtype != np.float32
            or not np.isfinite(track).all() or np.any(abs(track) > 1e4)
            or np.any(track[:,6] < 0.)
            or not np.allclose(np.linalg.norm(track[track[:,6]>0.,3:6], axis=1), 1., atol=1e-4)):
        raise ValueError('Invalid shaft animation.')
    return track


def weights(control, start, fps, count):
    """Intervals have an exclusive end. Soften changes inside each contact."""
    if not np.isfinite(fps) or fps <= 0. or not np.isfinite(control['fps']) or control['fps'] <= 0.:
        raise ValueError('Invalid handle timing.')
    data = np.zeros((2, count))
    clock = (start - control['start'] + np.arange(count) / fps) * control['fps']
    if len(control['ranges']) != 2 or not np.isfinite(clock).all():
        raise ValueError('Invalid handle timing.')
    fade = max(1., .085 * control['fps'])
    for row, intervals in zip(data, control['ranges']):
        # Rounding an edit to the source clock can make two holds touch.
        # Without a free frame there is no release to fade through.
        holds = []
        for a, b in sorted(intervals):
            if not 0 <= a < b <= control['frames']:
                raise ValueError('Invalid handle contact.')
            if holds and a <= holds[-1][1]:
                holds[-1] = (holds[-1][0], max(holds[-1][1], b))
            else:
                holds.append((a, b))
        for a, b in holds:
            inside = (clock >= a-1e-6) & (clock < b-1e-6)
            ramp = min(fade, (b-a)*.5)
            t = np.ones(inside.sum())
            if a:
                t = np.minimum(t, (clock[inside]-a+.5)/ramp)
            if b < control['frames']:
                t = np.minimum(t, (b-clock[inside]-.5)/ramp)
            t = np.clip(t, 0., 1.)
            row[inside] = np.maximum(row[inside], t*t*(3.-2.*t))
    return data


def prepare_handle(folder, take, receipt):
    control = take.get('rod')
    if not control or not (folder/'fusion-curls.npy').is_file():
        return
    path = folder / 'fusion-grasp.json'
    grasp = json.loads(path.read_text(encoding='utf8')) if path.is_file() else {}
    if grasp.get('manual'):
        return
    d = float(control['diameter_mm'])
    if not 12 <= d <= 70:
        raise ValueError('Invalid handle diameter.')
    w = weights(control, take['start'], receipt['fps'], receipt['frames'])
    if not w.any():
        return
    grasp['handle_grip'] = dict(diameter_mm=d, weights=w.tolist(), fps=receipt['fps'])
    if control.get('diameters_mm'):
        from ..handle_grip import initial_widths
        grasp['handle_grip'].update(diameters_mm=control['diameters_mm'],
                                    hand_diameters_mm=initial_widths(take, receipt))
    from ..storage import atomic_json
    atomic_json(path, grasp)
    receipt['rod'] = dict(id=control['id'], signature=control['signature'], diameter_mm=d,
                          contact_frames=(w > 0).sum(axis=1).tolist())
    if control.get('diameters_mm'):
        receipt['rod']['diameters_mm'] = control['diameters_mm']


def write_centers(folder, arm, palette, frames):
    """Evaluate palm-fixed contact points with the final wrist skin matrices."""
    path = Path(io_path(folder/'fusion-grasp.json'))
    if not path.is_file():
        return
    handle = json.loads(path.read_text(encoding='utf8')).get('handle_grip')
    if handle is None:
        return
    from .fusion_handle import handle_frame, hand_diameter
    from .mapping import A
    rig = json.loads(Path(io_path(folder/'mixamo-rig.json')).read_text(encoding='utf8'))
    mapping = rig['semantic']['easy_fingers']
    with np.load(io_path(folder/'mixamo-canonical.npz'), allow_pickle=False) as data:
        wrists = data['names'][20:22].tolist()
    result = np.zeros((len(frames), 2, 7), np.float32)
    for side, prefix in enumerate(('LeftHand', 'RightHand')):
        finger_names = [mapping.get(prefix + d + '1') for d in ('Index', 'Middle', 'Ring', 'Pinky')]
        wrist = wrists[side]
        if not all(name in palette for name in [wrist, *finger_names]):
            continue
        points = np.array([arm.matrix_world @ arm.data.bones[name].head_local
                           for name in [wrist, *finger_names]]) @ A
        size = hand_diameter(handle, side, len(frames))
        c, axis = handle_frame(points[0], points[1:], 1-2*side, size)
        if np.linalg.norm(axis) < .99:
            continue
        mats = frames[:, palette.index(wrist)]
        center = mats[:, :3, :3] @ c if c.ndim == 1 else (mats[:, :3, :3] @ c[...,None])[...,0]
        result[:, side, :3] = center + mats[:, :3, 3]
        result[:, side, 3:6] = mats[:, :3, :3] @ axis
        result[:, side, 6] = handle['weights'][side]
    if np.isfinite(result).all() and result[:, :, 6].any():
        np.save(io_path(folder / FILE), result)
