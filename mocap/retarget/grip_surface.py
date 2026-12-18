"""Prevent a partially released hand from cutting through the measured shaft.

The fully seated grasp is fitted per phalanx during baking. During a handoff
the other wrist can still sweep across the shaft. Check the actual skinned
surface after the first IK pass. All coordinates here are in Y-up metres.
"""
import json
from pathlib import Path

import numpy as np

from .file_paths import io_path


def prepare(folder, anchors, shaft, clearance, *, radius=None):
    """Factor the skin once, keeping only the palette used by each hand."""
    path = Path(io_path(folder/'preview.npz'))
    if shaft is None or not clearance or not path.is_file():
        return None
    if radius is None:
        from .fusion_handle import hand_diameter
        meta = Path(io_path(folder/'fusion-grasp.json'))
        handle = json.loads(meta.read_text(encoding='utf8'))['handle_grip']
        if 'hand_diameters_mm' in handle:
            sizes = [np.broadcast_to(hand_diameter(handle, side, len(shaft)), (len(shaft),)) for side in (0, 1)]
            radius = np.column_stack(sizes)*.0005
        else:
            radius = hand_diameter(handle, 0, len(shaft))*.0005
    with np.load(path,allow_pickle=False) as data:
        rows, packed, vertices = data['rows'], data['weights'], data['vertices']
        faces = data.get('faces') if anchors.get('_export_grip') else None
    if (rows.shape != (len(vertices),2) or vertices.shape[1:] != (3,)
            or packed.shape[1:] != (2,) or rows[:,1].sum() != len(packed)
            or not np.isfinite(packed).all() or not np.isfinite(vertices).all()):
        raise ValueError('Invalid handle contact geometry.')
    vertex = np.repeat(np.arange(len(rows)),rows[:,1].astype(int))
    bones = packed[:,0].astype(int)
    weights = packed[:,1]
    if np.any((bones<0) | (bones>len(anchors['bind']))):
        raise ValueError('Invalid handle contact bone.')
    peak = np.zeros(len(rows))
    np.maximum.at(peak,vertex,weights)
    surfaces = {}
    for role in clearance:
        fingers = [i for name,i in anchors['roles'].items() if name.startswith(role) and name!=role]
        keep = np.zeros(len(rows),bool)
        keep[vertex[(weights==peak[vertex]) & np.isin(bones,fingers)]] = True
        if not keep.any():
            continue
        selected = keep[vertex]
        if faces is not None:
            triangles = (keep.cumsum()-1)[faces[keep[faces].all(1)]]
            anchors['_contacts'].setdefault('finger_faces', {})[role] = triangles
        palette, columns = np.unique(bones[selected], return_inverse=True)
        points = np.column_stack((vertices[keep], np.ones(keep.sum())))
        w = np.zeros((len(points),len(palette)))
        np.add.at(w, ((keep.cumsum()-1)[vertex[selected]],columns), weights[selected])
        skin = points[:,None,:]*w[:,:,None]
        surfaces[role] = palette, np.ascontiguousarray(skin.reshape(len(points),-1))
    return shaft, radius, surfaces


def separation(points, line, radius):
    """Shortest separating plane along a sampled radial direction or an end cap."""
    axis = line[3:6].astype(float)
    axis /= max(np.linalg.norm(axis),1.e-10)
    r = points-line[:3]
    height = r @ axis
    half = .5*line[6]
    if height.min() >= half or height.max() <= -half:
        return None
    # A supporting plane bounds the whole triangle, including its interior.
    side = np.cross(axis, np.eye(3)[np.argmin(abs(axis))])
    side /= np.linalg.norm(side)
    up = np.cross(axis,side)
    xy = r @ np.stack((side,up), axis=1)
    directions = np.arange(24)*(2.*np.pi/24)
    unit = np.column_stack((np.cos(directions),np.sin(directions)))
    gap = (xy @ unit.T).min(0)
    index = gap.argmax()
    amount = radius - gap[index]
    if amount <= 0.:
        return None
    normal = unit[index,0]*side + unit[index,1]*up
    for distance, vector in [(half-height.min(),axis),(half+height.max(),-axis)]:
        if distance < amount:
            amount, normal = distance, vector
    return (amount+.00045)*normal


def release(frame, anchors, profile, posed, goals, extra):
    """A deliberate manual release or pin outranks automatic obstacle avoidance."""
    config = profile.get('contacts')
    if not config or not config['grip']:
        return False
    surface = anchors['_contacts'].get('surface')
    if surface is None:
        return False
    shaft, radius, hands = surface
    if shaft[frame,6]<=0.:
        return False
    final = None
    changed = False
    for role,(palette, skin) in hands.items():
        if role not in goals or goals[role][2]>=1.:
            continue
        if any(a<=frame<b for a,b,_ in config['edits'].get(role,())):
            continue
        if final is None:
            from .animation_layers import _pose
            final = _pose(posed, frame, anchors, extra)
        points = skin @ final[palette,:3].transpose(0,2,1).reshape(-1,3)
        size = radius if np.ndim(radius) == 0 else radius[frame, int(role == 'RightHand')]
        shift = separation(points, shaft[frame], size)
        if shift is not None:
            i = anchors['roles'][role]
            wrist = final[i] @ anchors['bind'][i]
            goals[role] = wrist[:3,3]+shift, wrist[:3,:3], 1.
            changed = True
    return changed
