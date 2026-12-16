"""Use sustained image evidence to finish an existing closed grasp on Easy hands."""
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, uniform_filter1d


# Thumb, index, middle, ring and little finger. Relative flexion in degrees.
_CLOSED = np.array([[42., 55., 40.], [75., 93., 54.], [78., 96., 57.],
                    [80., 97., 58.], [81., 96., 60.]])


def _strength(hand, other, boxes, angles, fps):
    """Measure distal fold-back and compactness independently of solved joint angles."""
    wrist = hand[:, 0, :2]
    fingers = hand[:, 5:].reshape(-1, 4, 4, 3)
    points = fingers[..., :2]
    distance = np.linalg.norm(points - wrist[:, None, None], axis=-1)
    base = np.maximum(1., distance[:, :, 0])
    palm = np.median(base, axis=1)
    span = np.maximum(1., (boxes[:, 2:] - boxes[:, :2]).max(1))
    separate = ((other[:, 0, 2] < .35) |
                (np.linalg.norm(other[:, 0, :2] - wrist, axis=1) > 1.65 * palm))
    # Occlusion can send just one digit to the other hand with high confidence.
    largest = np.linalg.norm(hand[:, 1:, :2] - wrist[:, None], axis=-1).max(1)
    reliable = ((hand[:, 0, 2] > .50) & (np.median(fingers[..., 2], axis=(1, 2)) > .50)
                & ((fingers[:, :, 3, 2] > .4).sum(1) >= 3)
                & (largest < .35 * span) & (palm >= 24.) & separate)
    length = np.linalg.norm(np.diff(points, axis=2), axis=-1).sum(2)
    ratio = np.median(distance[:, :, 3] / base, axis=1)
    fold = np.median((distance[:, :, 1] - distance[:, :, 3]) / base, axis=1)
    straight = np.median(np.linalg.norm(points[:, :, 3] - points[:, :, 0], axis=-1)
                         / np.maximum(length, 1.), axis=1)
    bend = np.median(angles[:, 1:].sum(-1), axis=1)
    evidence = reliable & (ratio < 1.10) & (fold > .07) & (straight < .93) & (bend > 95.)
    strong = evidence & (ratio < .92) & (fold > .10) & (straight < .90)
    opening = reliable & (ratio > 1.35) & (straight > .87)
    # A fast, blurred return through the edge of the frame can stretch the
    # detected fingertips while all four predicted fingers are still bent.
    # Require a settled view, sustained visibility or actual finger extension.
    ix = np.arange(len(hand))
    since_loss = ix - np.maximum.accumulate(np.where(~reliable, ix, -len(hand)))
    speed = np.linalg.norm(np.gradient(wrist, axis=0), axis=1) * fps
    opening &= (speed < 16.*palm) | (since_loss > .10*fps) | (bend < 115.)
    # A history of compact fingertips and consistently flexed joints must agree.
    # Repeated detections have to resolve both the entry and the exit of a gap.
    window = min(len(hand), 2 * round(.80 * fps) + 1)
    def density(mask):
        return uniform_filter1d(mask.astype(float), window, mode='constant')
    sustained = ((density(evidence) > .27) & (density(strong) > .09)
                 & (density(bend > 110.) > .50) & (density(opening) < .065))
    last = np.maximum.accumulate(np.where(evidence, ix, -len(hand)))
    ahead = np.minimum.accumulate(np.where(evidence, ix, len(hand) * 2)[::-1])[::-1]
    gap = (ahead - last) <= round(.55 * fps)
    active = sustained & gap & (bend > 75.)
    # At clip end a hand can leave the frame without a second observation.
    # Preserve a recently confirmed grasp while the captured pose stays bent.
    # A visible release or the loss of flexion immediately ends that hold.
    preceding = np.maximum.accumulate(np.where(active, ix, -len(hand)))
    released = np.maximum.accumulate(np.where(opening | (bend < 100.), ix, -1))
    recent = (preceding > released) & (ix-preceding <= round(.50*fps))
    active |= recent & (preceding >= len(hand)-1 - round(.50*fps))
    # Immediately credit a visible opening. An isolated bad image while tracking
    # is otherwise stable should not cause a momentary finger pop.
    release = opening & (np.r_[False, opening[:-1]] | np.r_[opening[1:], False])
    block = maximum_filter1d(release, 2 * round(.08 * fps) + 1)
    active &= ~block
    soft = gaussian_filter1d(active.astype(float), max(.5, fps * .055), mode='nearest', truncate=3.)
    soft[release | (bend < 45.)] = 0.
    return soft, int(evidence.sum()), int(strong.sum())


def refine_grasp(q, fps, *, hands, boxes, edits, profile=None):
    """Return a fresh curl track only when the automatic, per-hand check succeeds."""
    report = dict(affected_frames=0, hands=[])
    if (edits or {}).get('hands') is not None:
        report['manual'] = True
        return q, report
    if (hands is None or boxes is None or not np.isfinite(fps) or not 1 <= fps <= 120
            or len(q) < max(5, round(.35 * fps))):
        return q, report
    if any(v.shape != shape or not np.isfinite(v).all() for v, shape in
           ((q, (len(q), 2, 5, 3)), (hands, (len(q), 2, 21, 3)), (boxes, (len(q), 4)))):
        return q, report
    out = q.copy()
    # Palm dimensions and the number of thumb links are resolved at bake time.
    report["thumb_spread"] = []
    for side in range(2):
        alpha, seen, strong = _strength(hands[:, side], hands[:, 1-side], boxes, q[:, side], fps)
        # Leave larger pre-existing flexion and all wrist controls intact.
        out[:, side] += alpha[:, None, None] * np.maximum(0., _CLOSED - q[:, side])
        report["thumb_spread"].append((40. * (1.-(1.-alpha)**3)).tolist())
        report['hands'].append(dict(evidence=seen, strong=strong, frames=int((alpha > 0).sum())))
    report['affected_frames'] = int(np.any(out != q, axis=(1, 2, 3)).sum())
    return out, report
