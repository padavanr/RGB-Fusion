"""Offline tracking of a directed segment on a rigid prop in a prepared take."""

import math
from pathlib import Path

import cv2
import numpy as np


def _length(axis):
    return math.hypot(*(axis[1] - axis[0]))


def _turn(axis, angle, scale=1.):
    c, s = math.cos(angle), math.sin(angle)
    return axis.mean(axis=0) + (axis - axis.mean(axis=0)) @ np.array([[c, s], [-s, c]]) * scale


def _patch(image, axis, shape, margin=0):
    """Rectify around the directed axis, at the same resolution across frames."""
    resolution, width, height = shape
    dx, dy = (axis[1] - axis[0]) / resolution
    x, y = axis.mean(axis=0)
    w, h = width + margin * 2, height + margin * 2
    transform = np.array([[dx, -dy, x - dx * (w-1)/2 + dy * (h-1)/2],
                          [dy, dx, y - dy * (w-1)/2 - dx * (h-1)/2]])
    return cv2.warpAffine(image, transform, (w, h), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def _flow(prev, image, axis):
    """Local similarity hypothesis from reversible optical flow close to the shaft."""
    length = _length(axis)
    pad = max(18, int(.22 * length))
    x, y = np.maximum(0, axis.min(axis=0).astype(int) - pad)
    w, h = axis.max(axis=0).astype(int) + pad - [x, y]
    crop = prev[y:y+h, x:x+w]
    if not crop.size:
        return None
    mask = np.zeros_like(crop)
    a, b = np.rint(axis - [x, y]).astype(int)
    cv2.line(mask, a, b, 255, max(10, int(.13 * length)))
    corners = cv2.goodFeaturesToTrack(crop, 65, .015, max(2, length / 55), mask=mask)
    if corners is None:
        return None
    points = np.float32(corners[:, 0] + [x, y])
    opts = dict(winSize=(19, 19), maxLevel=3)
    p, ok, _ = cv2.calcOpticalFlowPyrLK(prev, image, points, None, **opts)
    back, good, _ = cv2.calcOpticalFlowPyrLK(image, prev, p, None, **opts)
    keep = (ok[:, 0] > 0) & (good[:, 0] > 0) & (np.linalg.norm(back - points, axis=1) < 1.6)
    if keep.sum() < 4:
        return None
    fit, inliers = cv2.estimateAffinePartial2D(points[keep], p[keep],
                                              ransacReprojThreshold=max(1.7, length * .009))
    if fit is None:
        return None
    support = points[keep][inliers[:, 0] > 0]
    if len(support) < 4 or np.ptp(support @ (axis[1] - axis[0])) < .34 * length**2:
        return None
    return axis @ fit[:, :2].T + fit[:, 2]


def _find(image, guess, shape, original, recent):
    """Search along and across the axis. The user's reference never drifts."""
    resolution = shape[0]
    margin = max(15, int(resolution * .13))
    best = None
    for angle in (0, -4, 4, -8, 8, -14, 14):
        trial = _turn(guess, math.radians(angle))
        window = _patch(image, trial, shape, margin)
        first = cv2.matchTemplate(window, original, cv2.TM_CCOEFF_NORMED)
        local = cv2.matchTemplate(window, recent, cv2.TM_CCOEFF_NORMED)
        score = .45 * first + .55 * local
        _, peak, _, (x, y) = cv2.minMaxLoc(score)
        cost = .005 * abs(angle) + .04 * math.hypot(x - margin, y - margin) / margin
        if best is None or peak - cost > best[0]:
            dx, dy = (trial[1] - trial[0]) / resolution
            shift = np.array([x - margin, y - margin]) @ np.array([[dx, dy], [-dy, dx]])
            best = peak - cost, trial + shift, first[y, x], local[y, x]
    return best


def _follow(reader, axis):
    prev = next(reader)
    length = _length(axis)
    resolution = min(112, max(24, round(length)))
    # Keep background out of long shafts. Small props need a few extra
    # pixels of surrounding texture for a unique match.
    if length < 110:
        shape = resolution, round(resolution * 1.12), max(14, round(resolution * .15))
    else:
        shape = resolution, round(resolution * 1.02), round(resolution * .09)
    original = _patch(prev, axis, shape)
    if original.std() < 4:
        # A uniformly painted object can fill the whole strip. Include its
        # silhouette before deciding the mark has no usable image texture.
        shape = resolution, round(resolution * 1.15), round(resolution * .25)
        original = _patch(prev, axis, shape)
    recent = original
    textured = original.std() >= 4
    speed = np.zeros((2, 2))
    lost = 0
    for image in reader:
        guess = axis + speed if not lost else axis
        flow = _flow(prev, image, axis) if not lost else None
        reliable = (flow is not None and .89 < _length(flow) / _length(axis) < 1.12
                    and .47 < _length(flow) / length < 1.8
                    and np.max(np.abs(flow - axis)) < max(45, length * .4))
        if reliable:
            guess = flow
        score, candidate, first, local = _find(image, guess, shape, original, recent)
        # A partial appearance change is credible only when independent
        # local flow agrees. Never update either template on a missed frame.
        match = first > .24 or (first > .10 and local > .85 and reliable)
        # The velocity estimate can keep growing without optical flow. Never
        # promote a collapsed or clipped segment into the next reference.
        visible = (.4 < _length(candidate) / length < 2. and
                   (candidate >= 0).all() and (candidate <= image.shape[::-1]).all())
        if textured and visible and match and score > (.75 if lost else .45):
            speed = .4 * speed + .6 * (candidate - axis)
            axis = candidate
            recent = _patch(image, axis, shape)
            lost = 0
            yield axis, min(.99, score)
        else:
            speed[:] = 0.
            lost += 1
            yield axis, 0.
        prev = image


def _read(cap, start, stop, step, size):
    """Forward decode in bounded chunks even for a backwards pass."""
    for i in range(start, stop, step * 24):
        n = min(24, abs(stop - i))
        if step < 0 or i == start:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i if step > 0 else i - n + 1))
        block = []
        for _ in range(n):
            ok, image = cap.read()
            if not ok:
                raise ValueError("Video ends before the last requested frame")
            if image.shape[1::-1] != size:
                image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
            block.append(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        yield from block[::step]


def _blend(a, b, t):
    """Interpolate the angle on the short arc, preserving endpoint order."""
    u, v = a[1] - a[0], b[1] - b[0]
    angle = math.atan2(u[0]*v[1] - u[1]*v[0], u @ v)
    return _turn(a, t * angle, 1 + t * (_length(b)/_length(a) - 1)) + t * (b-a).mean(axis=0)


def track(video, frames, marks, progress=None):
    """Return normalized x1,y1,x2,y2,confidence. Zero indicates an unobserved gap.

    Marks are [zero-based frame, x1, y1, x2, y2]. Cancellation exceptions from
    progress(done, total) propagate to the caller.
    """
    rows = np.asarray(marks, dtype=float)
    if (not isinstance(frames, (int, np.integer)) or frames < 1 or rows.ndim != 2 or
            rows.shape[1] != 5 or not len(rows) or not np.isfinite(rows).all() or
            (rows < 0).any() or (rows[:, 1:] > 1).any() or (rows[:, 0] >= frames).any() or
            (rows[:, 0] % 1).any() or len(np.unique(rows[:, 0])) != len(rows)):
        raise ValueError("Invalid prop tracking frames or marks")
    if not Path(video).is_file():
        raise FileNotFoundError(video)
    rows = rows[np.argsort(rows[:, 0])]
    cap = cv2.VideoCapture(str(video))
    try:
        width, height = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        if min(width, height) < 1:
            raise ValueError("Cannot open video for prop tracking")
        scale = min(1., 1280 / max(width, height))
        size = max(1, round(width * scale)), max(1, round(height * scale))
        known = {int(row[0]): row[1:].reshape(2, 2) * size for row in rows}
        if min(map(_length, known.values())) < 4:
            raise ValueError("Prop tracking marks are too close")
        keys = list(known)
        axes = np.empty((frames, 2, 2))
        scores = np.zeros(frames)
        done = 0
        # Interior frames get one independent estimate from each mark.
        total = int(frames + keys[-1] - keys[0] + 1 - len(keys))
        if progress:
            progress(done, total)
        for j, k in enumerate(keys):
            axes[k], scores[k] = known[k], 1.
            done += 1
            if progress:
                progress(done, total)
            left = keys[j-1] if j else -1
            right = keys[j+1] if j+1 < len(keys) else frames
            for step, stop in ((-1, left), (1, right)):
                if abs(stop-k) == 1:
                    continue
                reader = _read(cap, k, stop, step, size)
                for i, (axis, confidence) in zip(range(k+step, stop, step), _follow(reader, axes[k])):
                    if scores[i] and confidence:
                        w = (i-left) / (k-left)
                        t = w*confidence / (w*confidence + (1-w)*scores[i])
                        separation = np.linalg.norm(axes[i] - axis, axis=1).max()
                        relative = separation / max(_length(axes[i]), _length(axis))
                        axes[i] = _blend(axes[i], axis, t)
                        scores[i] += t * (confidence - scores[i])
                        # Two disjoint hypotheses suggest the track jumped
                        # onto a distractor. Keep the gap unobserved.
                        if relative * 4 * t * (1-t) > .6:
                            scores[i] = 0.
                    elif confidence:
                        axes[i], scores[i] = axis, confidence
                    done += 1
                    if progress:
                        progress(done, total)
    finally:
        cap.release()
    observed = np.flatnonzero(scores)
    axes[:observed[0]] = axes[observed[0]]
    axes[observed[-1]+1:] = axes[observed[-1]]
    for a, b in zip(observed, observed[1:]):
        for i in range(a+1, b):
            axes[i] = _blend(axes[a], axes[b], (i-a)/(b-a))
    points = np.clip(axes / size, 0., 1.).reshape(frames, 4)
    points[keys] = rows[:, 1:]
    return np.column_stack((points, scores)).tolist()
