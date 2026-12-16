"""Preserve local finger articulation when the hand tracker loses a hand."""
import numpy as np
from scipy.spatial.transform import Rotation

from .fusion_support import _runs


def _evidence(hand, boxes, observed, size):
    """COCO wrist + 20 finger landmarks. Scores alone can miss swaps between hands."""
    wrist, digits = hand[:, 0], hand[:, 1:]
    span = np.maximum(1., (boxes[:, 2:] - boxes[:, :2]).max(1))
    inside = ((hand[..., :2] >= 1.) & (hand[..., :2] < np.asarray(size)-1.)).all(2)
    distance = np.linalg.norm(digits[:, :, :2] - wrist[:, None, :2], axis=-1)
    # Very distant yet confident tips can pull the image crop to the other hand.
    far = (distance > .36 * span[:, None]) & (digits[:, :, 2] > .20)
    misplaced = (far.sum(1) >= 2) | (far & (distance > .55 * span[:, None])).any(1)
    good = inside[:, 1:] & (digits[:, :, 2] > .32)
    supported = observed & inside[:, 0] & (wrist[:, 2] > .30) & ~misplaced
    uncertain = ~supported | (good.sum(1) < 8)
    # A clearer and sufficiently large observation is required to establish a
    # new pose. For consistently distant hands, leave the original estimate.
    reliable = (supported & (good.sum(1) >= 15) & (wrist[:, 2] > .45)
                & (np.median(digits[:, :, 2], axis=1) > .48)
                & (np.percentile(distance, 80, axis=1) >= 10.))
    return uncertain, reliable


def _rotations(values):
    a, b = values.reshape(-1, 3, 2).transpose(2, 0, 1)
    a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-10)
    z = np.cross(a, b)
    z /= np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-10)
    return Rotation.from_matrix(np.stack([a, np.cross(z, a), z], axis=2))


def _bridge(out, start, end, stop, fingers):
    # Local finger coordinates follow the moving wrist. Use the short rotation
    # path for each joint, including across angle wrapping at +/- pi.
    out[start+1:end, fingers] = out[start, fingers]
    if end >= stop:
        return
    base = _rotations(out[start, fingers])
    target = _rotations(out[stop, fingers])
    step = (base.inv()*target).as_rotvec()
    t = np.linspace(0., 1., stop-end+2)[1:-1]
    ease = (t*t*(3.-2.*t))[:, None, None]
    delta = Rotation.from_rotvec((step*ease).reshape(-1, 3))
    matrices = base.as_matrix()[None] @ delta.as_matrix().reshape(len(t), 15, 3, 3)
    out[end:stop, fingers] = matrices[..., :2].reshape(len(t), 15, 6)


def hold_fingers(pose, hands, boxes, observed, size, fps):
    """Preserve each hand independently and record zero-based end-exclusive gaps."""
    n = len(pose)
    report = {"left": [], "right": []}
    if hands is None or n < 3 or hands.shape != (n, 2, 21, 3) or not np.isfinite(hands).all():
        return pose, report
    out = pose.copy()
    # Predictions for a few frames either side of a bad crop can already have
    # drifted. Anchor slightly before the gap and ease out on reacquisition.
    pad = max(1, round(.080*fps))
    recover = max(2, round(.10*fps))
    for side, name in enumerate(("left", "right")):
        bad, reliable = _evidence(hands[:, side], boxes, observed, size)
        if not bad.any() or not reliable.any():
            continue
        fingers = slice(22+15*side, 37+15*side)
        # Discard isolated apparent recoveries inside an otherwise lost span.
        for first, last in _runs(~bad):
            if (last-first < max(2, round(.065*fps)) or
                    reliable[first:last].sum() < 2):
                bad[first:last] = True
        reliable &= ~bad
        previous = -1
        gaps = _runs(bad)
        for index, (first, last) in enumerate(gaps):
            # Wait for a reliable hand before holding anything. Never create
            # a fist or use the other hand as the initial reference.
            begin = max(previous+1, first-2*pad)
            candidates = np.flatnonzero(reliable[begin:first]) + begin
            previous = last-1
            if len(candidates) < 2:
                continue
            brief = last-first == 1
            anchor = int(candidates[-1] if brief else candidates[np.argmin(abs(candidates-(first-pad)))])
            # Do not propagate a pose across a prolonged loss of the actor.
            if last-first > fps and not observed[first:last].all():
                continue
            # Exit on a confirmed pose. Avoid interpolating towards another
            # dropout or a noisy crop on the first frame after reappearance.
            limit = gaps[index+1, 0] if index+1 < len(gaps) else n
            targets = np.flatnonzero(reliable[last:limit]) + last
            if len(targets):
                restart = int(targets[0])
                desired = restart + (1 if brief else recover)
                stop = int(targets[np.argmin(abs(targets-desired))])
                # Allow up to 1/4 s for large changes (e.g. opening a fist).
                base = _rotations(out[anchor, fingers])
                target = _rotations(out[stop, fingers])
                angle = (base.inv()*target).magnitude().max()
                duration = min(.25, 1.5*angle/np.deg2rad(720.))
                desired = max(desired, restart+int(np.ceil(fps*duration))-1)
                stop = int(targets[np.argmin(abs(targets-desired))])
            else:
                restart = stop = int(limit)
            _bridge(out, anchor, restart, stop, fingers)
            report[name].append(dict(anchor=anchor, start=int(first), end=restart))
    return out, report

