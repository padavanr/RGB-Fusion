"""Experimental palm support for already baked Easy Mode FK.

Pure opt-in. Coordinates are Y-up metres, finger angles in degrees. Inputs and
already baked animation files are never mutated. Call only for known flat
ground, after support/root polishing and before baking the character. The
caller must skip edited hands, corrected takes and non-Easy skeletons.
"""

import numpy as np
from scipy.ndimage import binary_closing
from scipy.spatial.transform import Rotation

from .fusion_polish import norm, swing, unit


def _frame(forward, palm):
    unit_forward = unit(forward)
    side = unit(np.cross(unit_forward, palm))
    return np.stack((unit_forward, np.cross(side, unit_forward), side), axis=-1)


def _hand_basis(rest, digits, side):
    label = ("Left", "Right")[side]
    base = np.asarray(
        [
            digits[label + "Hand" + name + "1"]
            for name in ("Index", "Middle", "Ring", "Pinky")
        ],
        dtype=float,
    )
    if base.shape != (4, 3) or not np.isfinite(base).all():
        raise ValueError("Invalid finger joint centres.")
    forward = base[1:3].mean(axis=0) - rest[20 + side]
    inward = (1 - 2 * side) * np.cross(forward, base[0] - base[3])
    frame = _frame(forward, inward)
    if abs(np.linalg.det(frame) - 1.0) > 1e-5:
        raise ValueError("Degenerate hand rest pose.")
    return frame


def _segments(mask, fps):
    pad = max(1, round(0.05 * fps))
    linked = binary_closing(np.pad(mask, pad), np.ones(pad + 1, bool))[pad:-pad]
    edges = np.diff(np.r_[False, linked, False].astype(int))
    for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        if b - a >= max(3, round(0.12 * fps)):
            yield int(a), int(b)


def _apply_arm(data, side, goal, wrist_rotation, fade, front):
    """Two rigid segments preserving the bending plane through extension."""
    shoulder, elbow, hand = 16 + side, 18 + side, 20 + side
    x, w = data["points"], data["world"]
    upper = x[:, elbow] - x[:, shoulder]
    lower = x[:, hand] - x[:, elbow]
    length1, length2 = norm(upper), norm(lower)
    line = upper + lower
    axis = unit(line)
    delta = goal - x[:, shoulder]
    direction = unit(delta)
    distance = np.clip(
        norm(delta), np.abs(length1 - length2) + 1e-5, length1 + length2 - 1e-5
    )
    along = (distance**2 + length1**2 - length2**2) / (2 * distance)
    height = np.sqrt(np.maximum(0, length1**2 - along**2))
    original = unit(upper - axis * np.sum(upper * axis, axis=1, keepdims=True))
    transported = (swing(line, delta) @ original[..., None])[..., 0]
    lateral = unit(x[:, shoulder] - x[:, 17 - side])
    backward = unit(lateral - front * 0.78)
    backward = unit(
        backward - direction * np.sum(backward * direction, axis=1, keepdims=True)
    )
    pole = unit(
        (1.0 - fade[:, None] * 0.88) * transported + fade[:, None] * 0.88 * backward
    )
    first = direction * along[:, None] + pole * height[:, None]
    last = direction * distance[:, None] - first
    valid = (fade > 0.0) & (norm(direction) > 0.99) & (norm(pole) > 0.99)
    upper_rot = swing(upper, first) @ w[:, shoulder]
    lower_rot = swing(lower, last) @ w[:, elbow]
    for j, parent, rot in (
        (shoulder, 13 + side, upper_rot),
        (elbow, shoulder, lower_rot),
        (hand, elbow, wrist_rotation),
    ):
        w[valid, j] = rot[valid]
        data["local"][valid, j] = w[valid, parent].transpose(0, 2, 1) @ rot[valid]
        x[valid, j] = x[valid, parent] + w[valid, parent] @ (
            data["rest"][j] - data["rest"][parent]
        )
    return norm(x[:, hand] - goal)


def correct_palm_contacts(data, geometry, fps, finger_centres, curls, *, floor=0.0):
    """Return pose, digit angles and diagnostics for sustained bilateral support.

    finger_centres maps Easy Mode semantic names (LeftHandIndex1, etc.) to
    target joint centres in the same rest coordinates as data['rest'].
    This conservative detector uses bilateral wrist-floor penetration and
    ignores ordinary gestures, short excursions and single-handed support.
    Pass geometry from mixamo-contact-geometry.npz, finger_centres from
    the target rest armature, data from motion-mixamo-stance.npz and curls
    from fusion-curls.npy. Report segments are zero-based, end-exclusive.
    An empty list means no change. A successful solve may still miss
    fingertips or a short contact. Validate the skinned mesh before export.
    """
    fps = float(fps)
    x, w, rest = (np.asarray(data[k]) for k in ("points", "world", "rest"))
    n = len(x)
    if not (1.0 <= fps <= 240.0) or not np.isfinite(floor):
        raise ValueError("Invalid FPS or floor.")
    shapes = [
        (x, (n, 22, 3)),
        (w, (n, 22, 3, 3)),
        (rest, (22, 3)),
        (data["local"], (n, 22, 3, 3)),
        (curls, (n, 2, 5, 3)),
    ]
    if any(
        v.shape != s or v.dtype.kind != "f" or not np.isfinite(v).all()
        for v, s in shapes
    ):
        raise ValueError("Invalid pose or curls.")
    result = dict(data, points=x.copy(), world=w.copy(), local=data["local"].copy())
    fingers = curls.copy()
    report = {"segments": [], "max_reach_error_mm": 0.0}
    length = norm(rest[16] - rest[18]) + norm(rest[18] - rest[20])
    if not np.isfinite(length) or length <= 1.0e-5:
        raise ValueError("Invalid arm length.")
    # Catch asymmetric or incomplete skeletons before planning an anchor.
    other = norm(rest[17] - rest[19]) + norm(rest[19] - rest[21])
    if not 0.90 * length < other < 1.10 * length or n == 0:
        return result, fingers, report
    low = x[:, 20:22, 1].max(1) - floor < 0.05 * length
    below = x[:, 20:22, 1].min(1) - floor < -0.015 * length
    bent = (x[:, 16:18, 1].mean(1) - floor < 1.3 * length) & (
        x[:, 0, 1] - floor > 0.4 * length
    )
    # Accept only sustained severe penetration. Bridge small clearances caused
    # by footwear and limb proportions, never a genuine lift or turn.
    near = x[:, 20:22, 1].max(1) - floor < 0.175 * length
    segments = []
    for a, b in _segments(near & bent, fps):
        votes = np.flatnonzero((low & below)[a:b]) + a
        if len(votes) < max(4, round(0.25 * fps), 0.25 * (b - a)):
            continue
        if np.max(np.diff(votes)) > max(3.0, 0.50 * fps):
            continue
        begin = votes[0] if votes[0] - a < 0.2 * fps else a
        end = votes[-1] + 1 if b - votes[-1] - 1 < 0.2 * fps else b
        # Reject turning, crawling or non-stationary support. Reaching for
        # objects on the ground is insufficient evidence for a firm lock.
        sample = x[begin:end]
        if np.max(sample[:, 20:22, 1]) > floor + 0.175 * length:
            continue
        if np.min(sample[:, 16:18, 1]) < floor + 0.35 * length:
            continue
        if np.min(norm(sample[:, 16] - sample[:, 17])) < 0.25 * length:
            continue
        horizontal = sample[:, 20:22, ::2]
        if np.max(norm(horizontal - np.median(horizontal, axis=0))) > 0.35 * length:
            continue
        if segments and begin - segments[-1][1] < max(6.0, 0.6 * fps):
            return result, fingers, report
        segments.append((int(begin), int(end)))
    if not segments:
        return result, fingers, report
    up = np.array([0.0, 1.0, 0.0])
    forward = unit(np.cross(x[:, 16] - x[:, 17], up))
    if np.min(norm(forward[low])) < 0.99:
        return result, fingers, report
    for side, label in enumerate(("Left", "Right")):
        if any(
            label + "Hand" + name + "1" not in finger_centres
            for name in ("Index", "Middle", "Ring", "Pinky")
        ):
            return result, fingers, report
        if "palm_v" + str(side) not in geometry:
            return result, fingers, report
    targets = [x[:, k].copy() for k in (20, 21)]
    rotations = [w[:, k].copy() for k in (20, 21)]
    fade = np.zeros(n)
    indices = np.arange(n)
    for begin, end in segments:
        weight = np.clip(
            1.0
            - np.maximum(np.maximum(begin - indices, indices - end + 1), 0)
            / max(3.0, 0.30 * fps),
            0.0,
            1.0,
        )
        weight = weight * weight * (3.0 - 2.0 * weight)
        use = weight > fade
        fade[use] = weight[use]
        front = unit(np.median(forward[begin:end], axis=0))
        if norm(front) < 0.99 or np.min(forward[begin:end] @ front) < 0.90:
            report["segments"] = []
            return result, curls.copy(), report
        report["segments"].append([begin, end])
        for side in range(2):
            hand = 20 + side
            basis = _hand_basis(rest, finger_centres, side)
            outward = (1.0 - 2.0 * side) * np.cross(up, front)
            # Turn fingers slightly outward and open the four supporting digits.
            flat = (
                _frame(front + 0.20 * outward - 0.12 * up, -up - 0.1 * outward)
                @ basis.T
            )
            verts = np.asarray(geometry["palm_v" + str(side)]) - rest[hand]
            if (
                verts.ndim != 2
                or verts.shape[1] != 3
                or not len(verts)
                or not np.isfinite(verts).all()
            ):
                raise ValueError("Invalid target palm surface.")
            height = -np.min(verts @ flat[1]) + 0.021 * length
            thumb = finger_centres.get(("Left", "Right")[side] + "HandThumb1")
            if thumb is not None:
                thumb = np.asarray(thumb, dtype=float)
                if thumb.shape != (3,) or not np.isfinite(thumb).all():
                    raise ValueError("Invalid thumb rest pose.")
                height = max(height, -(thumb - rest[hand]) @ flat[1] + 0.046 * length)
            if not 0.0 < height < 0.20 * length:
                report["segments"] = []
                return result, curls.copy(), report
            anchor = np.median(x[begin:end, hand], axis=0)
            anchor[1] = floor + height
            goals = x[:, hand] + weight[:, None] * (anchor - x[:, hand])
            vertical = x[:, hand, 1] - anchor[1]
            blend = np.clip(vertical / (1.15 * length), 0.0, 1.0)
            turn = np.minimum(
                1.0 - (1.0 - weight) ** 2, 1.0 - blend * blend * (3.0 - 2.0 * blend)
            )
            # Approach full extension smoothly and keep some elbow bend.
            distance = norm((goals - x[:, 16 + side])[:, [0, 2]])
            reach = np.sqrt(np.maximum(0.0, (0.987 * length) ** 2 - distance**2))
            y = x[:, 16 + side, 1] - reach
            raised = anchor[1] + (1.0 - weight) * np.maximum(0.0, vertical)
            gap = np.abs(y - raised)
            limited = np.maximum(y, raised) + np.maximum(0.0, 0.04 - gap) ** 2 / 0.16
            goals[:, 1] = x[:, hand, 1] + np.sqrt(weight) * (limited - x[:, hand, 1])
            reserve = np.clip(weight * 2.0, 0.0, 1.0)
            reserve = reserve * reserve * (3.0 - 2.0 * reserve)
            clearance = anchor[1] + 0.58 * length * (1.0 - turn)
            goals[:, 1] += reserve * np.maximum(0.0, clearance - goals[:, 1])
            targets[side][use] = goals[use]
            relative = Rotation.from_matrix(
                flat @ w[:, hand].transpose(0, 2, 1)
            ).as_rotvec()
            turned = (
                Rotation.from_rotvec(relative * turn[:, None]).as_matrix() @ w[:, hand]
            )
            rotations[side][use] = turned[use]
            fingers[use, side] = curls[use, side] * (1.0 - turn[use, None, None])
            fingers[use, side, 0, 0] -= 13.0 * turn[use]
    for side in range(2):
        residual = _apply_arm(
            result, side, targets[side], rotations[side], fade, forward
        )
        report["max_reach_error_mm"] = max(
            report["max_reach_error_mm"], float(residual.max() * 1000.0)
        )
    # Abort the whole proposal if an unreachable target, elbow reversal
    # or overly fast transition would make the edit unsafe to apply.
    active = (fade[:-1] > 0.0) | (fade[1:] > 0.0)
    arms = result["world"][:, 16:]
    delta = (arms[1:] @ arms[:-1].transpose(0, 1, 3, 2))[active]
    angles = Rotation.from_matrix(delta.reshape(-1, 3, 3)).magnitude()
    speed = norm(np.diff(result["points"][:, 20:22], axis=0)[active]) * fps
    if (
        report["max_reach_error_mm"] > 2.0
        or np.max(angles) * fps > 12.0
        or np.max(speed) > 9.0 * length
    ):
        report["segments"] = []
        report["unsafe_transition"] = True
        result.update(points=x.copy(), world=w.copy(), local=data["local"].copy())
        fingers = curls.copy()
    return result, fingers, report
