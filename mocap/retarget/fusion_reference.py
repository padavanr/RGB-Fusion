"""Rotation-only arm calibration against Fusion's straight source skeleton."""
import numpy as np

from .solver import align


def _palm(knuckles):
    """Orthonormal wrist frame from index, middle, ring and little finger roots."""
    if knuckles.shape != (4, 3) or not np.isfinite(knuckles).all():
        return None
    front = knuckles[1:3].mean(0)
    span = knuckles[0] - knuckles[3]
    normal = np.cross(front, span)
    if (min(np.linalg.norm(front), np.linalg.norm(span)) < 1e-5 or
            np.linalg.norm(normal) < .2 * np.linalg.norm(front) * np.linalg.norm(span)):
        return None
    front /= np.linalg.norm(front)
    normal /= np.linalg.norm(normal)
    return np.column_stack((front, np.cross(normal, front), normal))


def arm_reference(source_rest, target_rest, smplh=None, knuckles=None):
    """Map both target chains into the source T reference, preserving bind lengths.

    An elbow-to-wrist vector leaves roll undetermined. Use the actual palm
    plane when available. Older imports retain their minimum-swing solution.
    """
    rotations = np.tile(np.eye(3), (22, 1, 1))
    for side in (0, 1):
        upper, elbow, wrist = 16 + side, 18 + side, 20 + side
        for joint, child in ((upper, elbow), (elbow, wrist)):
            original = target_rest[child] - target_rest[joint]
            reference = source_rest[child] - source_rest[joint]
            if not np.isfinite([original, reference]).all() or min(
                    np.linalg.norm(original), np.linalg.norm(reference)) < 1e-6:
                raise ValueError('Cannot calibrate an invalid arm segment. Check the character mapping.')
            rotations[joint] = align(original, reference)
        rotations[wrist] = rotations[elbow]
        if smplh is None or knuckles is None:
            continue
        # Native SMPL-H order is index, middle, little, ring, thumb.
        ids = np.array([22, 25, 31, 28]) + side * 15
        src = _palm(smplh[ids] - smplh[wrist])
        dst = _palm(knuckles[side])
        if src is None or dst is None:
            continue
        hand = src @ dst.T
        forearm = target_rest[wrist] - target_rest[elbow]
        direction = source_rest[wrist] - source_rest[elbow]
        rotations[elbow] = align(hand @ forearm, direction) @ hand
        rotations[wrist] = hand
    return rotations[16:22]
