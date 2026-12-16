"""Additional SMPL-H hand-to-head clearance using the captured hand pose.

This CPU pass only changes shoulder, elbow and wrist rotations. Counter-rotate
the wrist to preserve world-space hand orientation and leave all finger curls
alone. Distances are in metres, angles in radians.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from .fusion_collision import _fk, _length, _rotate, _unit

_MAX_SHIFT = .040


def _surface_groups(mesh):
    faces = mesh.faces.astype(np.intp)
    labels = mesh.lbs_weights.numpy()[faces].mean(1).argmax(-1)
    # Include the shoulders and upper chest as guards for the open neck rim.
    region = np.isin(labels, [6, 9, 12, 13, 14, 15, 16, 17])
    head = np.isin(labels[region], [12, 15])
    hands = [np.unique(faces[(labels == 20) | ((labels >= 22) & (labels < 37))]),
             np.unique(faces[(labels == 21) | (labels >= 37)])]
    return faces[region], head, hands


def _contact(vertices, groups, active):
    """Estimate a separating plane for the deepest patch of each hand."""
    faces, head, hands = groups
    a, b, c = vertices[faces].transpose(1, 0, 2).astype(float)
    centers = (a+b+c)/3
    normal = _unit(np.cross(b-a, c-a))
    tree = cKDTree(centers)
    lo, hi = centers[head].min(0)-.02, centers[head].max(0)+.02
    planes = np.zeros((2, 4))
    for side in np.flatnonzero(active):
        hand = vertices[hands[side]]
        points = hand[((hand >= lo) & (hand <= hi)).all(axis=1)]
        if not len(points):
            continue
        # Near a curved cheek or jaw, clearing one fingertip can expose a
        # different contact patch. Re-evaluate the translated hand a few times.
        shift = np.zeros(3)
        for _ in range(4):
            q = points + shift
            _, nearest = tree.query(q, k=3)
            n = _unit(normal[nearest].mean(1))
            gap = np.einsum("ij,ij->i", n, centers[nearest[:, 0]]-q)
            gap[~head[nearest[:, 0]]] = 0.
            depth = gap.max(initial=0.)
            if depth <= .0005:
                break
            weight = np.maximum(0., gap-max(.0004, depth-.004))
            shift += depth * _unit(weight @ n)
        planes[side, :3] = _unit(shift)
        planes[side, 3] = np.linalg.norm(shift)
    return planes


def _planes(pose, trans, joints, shape):
    # Evaluate the same body mesh used by the FlowHMR exporter. Use
    # a loose broad phase and bounded batches, without storing full clips.
    planes = np.zeros((len(pose), 2, 4))
    wrists = joints[:, 20:22]
    target = joints[:, [12, 15]]
    near = (_length(wrists[:, :, None]-target[:, None]) < .41).any((2, 3))
    frames = np.flatnonzero(near.any(1))
    if not len(frames):
        return planes
    from .models import BY_KEY
    from flowhmr.core.bodymodels.smpl_skeleton import SMPLMesh
    import torch

    model = SMPLMesh(model_path=str(BY_KEY['smplh'].path))
    groups = _surface_groups(model)
    with torch.inference_mode():
        shape = torch.as_tensor(shape, dtype=torch.float32).reshape(1, 16)
        for start in range(0, len(frames), 12):
            idx = frames[start:start+12]
            data = dict(rot6d=torch.as_tensor(pose[idx], dtype=torch.float32),
                        shapes=shape, trans=torch.as_tensor(trans[idx], dtype=torch.float32))
            vertices = model(data)['vertices'].numpy()
            for i, v in zip(idx, vertices):
                planes[i] = _contact(v, groups, near[i])
    return planes


def _solve(pose, joints, world, fps, planes):
    """Use two angular levers with a soft normal constraint along each path."""
    normals = planes[:, :, :3]
    # Avoid injecting large impulses for penetrations beyond the available reach.
    depth = np.minimum(planes[:, :, 3], _MAX_SHIFT)
    links = np.stack((joints[:, 18:20]-joints[:, 16:18],
                      joints[:, 20:22]-joints[:, 18:20]), axis=2)
    lengths = _length(links)
    # Limit upper arm swing and elbow displacement, allowing a slightly
    # larger forearm swing to compensate when the elbow is sharply bent.
    limits = np.minimum(np.array([.16, .20])[:, None],
                        np.array([.039, .060])[:, None] / np.maximum(lengths, 1e-10))
    angles = np.zeros_like(links)
    sigma = max(.70, fps*.043)
    current = links
    shift = np.zeros_like(normals)
    goal = np.where(depth > 0., depth+np.clip(.20*depth, .001, .004), 0.)
    for _ in range(8):
        distance = np.sum(shift*normals, axis=-1)
        gap = np.maximum(0., goal-distance)
        # Damped least squares. The 3x3 matrix is J J^T plus damping for
        # the two world-space joint swings, even at full extension.
        matrix = (np.sum(current*current, axis=(2, 3)) + .055**2)[..., None, None]*np.eye(3)
        matrix -= current.swapaxes(-1, -2) @ current
        tangent = shift-distance[..., None]*normals
        target = gap[..., None]*normals - .5*(depth > 0.)[..., None]*tangent
        force = np.linalg.solve(matrix, target[..., None])[..., 0]
        update = np.cross(current, force[:, :, None])
        # Filter the correction only. The measured punch timing stays intact.
        angles += gaussian_filter1d(update, sigma, axis=0, mode="nearest", truncate=3.)
        angles *= np.minimum(1., limits / np.maximum(_length(angles), 1e-10))
        current, swings = _rotate(links, angles)
        shift = (current-links).sum(axis=2)
        angles *= np.minimum(1., .0395/np.maximum(_length(shift[:, :, None]), 1e-10))
    angles = gaussian_filter1d(angles, max(.5, fps*.017), axis=0, mode="nearest", truncate=3.)
    current, swings = _rotate(links, angles)
    shift = (current-links).sum(axis=2)
    # Smoothing a swing across a change of pose can exceed the target.
    # For such outliers the sum of link arc lengths is a safe upper bound.
    exceeded = _length(shift)[..., 0] > _MAX_SHIFT - 1e-6
    if exceeded.any():
        arc = np.sum(_length(angles[exceeded])*lengths[exceeded], axis=1, keepdims=True)
        angles[exceeded] *= (_MAX_SHIFT - 1e-6) / arc
        current, swings = _rotate(links, angles)
        shift = (current-links).sum(axis=2)
    result = pose.copy()
    for side in range(2):
        active = np.max(np.abs(angles[:, side]), axis=(1, 2)) > 1e-8
        upper = swings[:, side, 0] @ world[:, 16+side]
        lower = swings[:, side, 1] @ world[:, 18+side]
        for joint, parent, child in ((16, world[:, 13+side], upper),
                                     (18, upper, lower), (20, lower, world[:, 20+side])):
            local = parent.swapaxes(-1, -2) @ child
            result[active, joint+side] = local[active, :, :2].reshape(-1, 6)
    return result, shift


def correct_hand_contacts(rot6d, trans, rest, fps, shapes):
    """Return adjusted local SMPL-H rotations and a kinematic shift report."""
    pose, trans, rest, shape = map(np.asarray, (rot6d, trans, rest, shapes))
    if (pose.ndim != 3 or pose.shape[1:] != (52, 6) or pose.dtype.kind != "f"
            or trans.shape != (len(pose), 3) or rest.shape != (52, 3)
            or shape.size != 16 or not np.isfinite(fps) or not 1 <= fps <= 120
            or not all(np.isfinite(a).all() for a in (pose, trans, rest, shape))):
        raise ValueError("Invalid hand contact input or frame rate.")
    if not len(pose):
        return pose.copy(), dict(affected_frames=0, max_wrist_shift_mm=0., max_shift_step_mm=0.)
    joints, world = _fk(pose, trans, rest)
    planes = _planes(pose, trans, joints, shape)
    if not np.any(planes[..., 3]):
        return pose.copy(), dict(affected_frames=0, max_wrist_shift_mm=0., max_shift_step_mm=0.)
    result, shift = _solve(pose, joints, world, fps, planes)
    return result, dict(affected_frames=int(np.count_nonzero(np.any(result != pose, axis=(1, 2)))),
                        max_wrist_shift_mm=float(_length(shift).max(initial=0.)*1000),
                        max_shift_step_mm=float(_length(np.diff(shift, axis=0)).max(initial=0.)*1000))

