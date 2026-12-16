"""High-confidence free flight for static-camera Fusion takes, in metres (Y up).

Use the lower edge of the tracked box to propose flight. Require independent
support, torso and ankle evidence before changing the centre-of-mass path.
Never infer airtime from missing feet or from a low contact score alone.
"""
import numpy as np
from scipy.ndimage import binary_closing, gaussian_filter1d, percentile_filter

from .fusion_collision import _fk
from .fusion_support import _runs


def _mass_weights():
    # Fractions at segment midpoints. A tuck moves the pelvis relative to the COM.
    mass = np.zeros(22)
    mass[[0, 12]] += .25
    mass[[12, 15]] += .04
    for side in range(2):
        for parent, joint, fraction in ((16, 18, .03), (18, 20, .02), (1, 4, .10),
                                        (4, 7, .05), (7, 10, .01)):
            mass[[parent + side, joint + side]] += .5 * fraction
    return mass


_MASS = _mass_weights()


def _windows(boxes, visible, fps, size):
    width, height = size
    left, top, right, bottom = boxes.T
    valid = (visible & (left > 1) & (top > 1) & (right < width - 1)
             & (bottom < height - 1) & (right > left) & (bottom - top > 32))
    smooth = gaussian_filter1d(bottom.astype(float), max(.5, .020 * fps),
                               mode="nearest", truncate=3.)
    span = 2 * round(.70 * fps) + 1
    floor = percentile_filter(smooth, 92, size=span, mode="nearest")
    extent = percentile_filter(bottom - top, 80, size=span, mode="nearest")
    clearance = (floor - smooth) / np.maximum(32., extent)
    signal = binary_closing(clearance > .05, structure=np.ones(round(.05 * fps) + 1, bool))
    last = -1
    for start, end in _runs(signal):
        if not .16 <= (end-start)/fps <= .90 or clearance[start:end].max() < .18:
            continue
        while start > 0 and clearance[start] > .025:
            start -= 1
        while end < len(visible)-1 and clearance[end] > .025:
            end += 1
        if start <= last or start < 1 or end >= len(visible)-1 or (end-start)/fps > .95:
            continue
        if not valid[start:end+1].all() or abs(bottom[start]-bottom[end]) > .14*extent[start]:
            continue
        # A discontinuous crop, a cut or a sudden tracking change can mimic takeoff.
        if np.max(np.abs(np.diff(boxes[start:end+1], axis=0))) > .32*extent[start]:
            continue
        last = end
        yield int(start), int(end), float(extent[start])


def _short_windows(boxes, body, contacts, visible, fps, size, occupied):
    """Brisk two-foot hops can disappear below the large-jump threshold."""
    width, height = size
    left, top, right, bottom = boxes.T
    valid = (visible & (left > 1) & (top > 1) & (right < width - 1)
             & (bottom < height - 1) & (right > left) & (bottom - top > 32))
    smooth = gaussian_filter1d(bottom.astype(float), max(.5, .018 * fps), mode='nearest')
    peaks = np.flatnonzero((smooth[1:-1] < smooth[:-2]) & (smooth[1:-1] <= smooth[2:])) + 1
    planted = contacts.max(1) > .55
    hold = max(2, round(.05 * fps))
    reach = round(.25 * fps)
    gap = max(2, round(.09 * fps))
    # A short, spurious one-foot label may occur around the apex. Require
    # stable contact on each side, then corroborate with the whole silhouette
    # and BOTH ankles. Never extrapolate through a missing foot or a cut.
    support = np.convolve(planted, np.ones(hold), mode='valid') >= hold
    blocked = np.zeros(len(visible), bool)
    for start, end, _ in occupied:
        blocked[start:end+1] = True
    for peak in peaks:
        if peak < reach or peak >= len(bottom)-reach or blocked[peak]:
            continue
        starts = np.flatnonzero(support[peak-reach:peak+reach+1]) + peak-reach
        pre = starts[starts+hold <= peak-gap+1]
        post = starts[starts >= peak+gap]
        if not len(pre) or not len(post):
            continue
        a, b = int(pre[-1]+hold-1), int(post[0])
        if not .20 <= (b-a)/fps <= .42:
            continue
        sl = slice(a, b+1)
        confidence = body[sl, 10:, 2]
        if (blocked[sl].any() or not valid[sl].all() or confidence.min() < .5
                or planted[a+1:b].mean() > .35
                or (contacts[a+1:b].reshape(-1, 2, 2).max(2) > .55).all(1).any()):
            continue
        extent = float(np.median(bottom[sl] - top[sl]))
        if (abs(bottom[a]-bottom[b]) > .09*extent
                or np.max(np.abs(np.diff(boxes[sl], axis=0))) > .12*extent):
            continue
        phase = np.linspace(0., 1., b-a+1)
        middle = (phase >= .25) & (phase <= .75)
        def lift(track):
            return (track[0] + phase*(track[-1]-track[0])-track) / extent
        edge = lift(smooth[sl])
        ankles = np.stack([lift(x) for x in body[sl, 10:, 1].T], axis=1)
        if (not .04 <= edge.max() <= .16 or edge[middle].min() < .015
                or ankles.max(0).min() < .045 or ankles[middle].min() < .025
                or np.max(abs(ankles[:, 0]-ankles[:, 1])) > .06):
            continue
        blocked[sl] = True
        yield a, b, extent


def _torso_error(points, body, camera, k, size):
    # In a static Flow scene the projected right and down axes are -X and -Y.
    # Absolute placement is unknown here. Use only residuals relative to the
    # contact boundaries with a single depth offset over the interval.
    observed = body[:, [0, 1, 6, 7]]
    xyz = points[:, [16, 17, 1, 2]]
    depth = xyz[:, :, 2] + np.median(camera[:, 2] - points[:, 0, 2])
    if depth.min() <= .25:
        return None
    uv = observed[:, :, :2]
    good = (observed[:, :, 2] > .4) & ((uv > 1) & (uv < np.asarray(size)-1)).all(2)
    usable = good.sum(1) >= 2
    if not (usable[0] and usable[-1]) or usable.mean() < .85:
        return None
    residual = -(uv - k[:2, 2]) * depth[..., None] / k.diagonal()[:2] - xyz[:, :, :2]
    confidence = good * observed[:, :, 2]
    center = np.median(residual, axis=1)
    for _ in range(4):
        radius = np.linalg.norm(residual - center[:, None], axis=2)
        weights = confidence * np.minimum(1., .09/np.maximum(radius, 1e-8))
        center = (residual * weights[..., None]).sum(1) / np.maximum(weights.sum(1)[:, None], 1e-8)
    return center, usable


def _support_level(pose, travel, rest, contacts, visible, fps):
    # Estimate the floor in this track's own coordinates. Short local floor
    # estimates drift during a flip, especially with a false mid-air contact.
    frames = np.flatnonzero(visible & (contacts.max(1) > .55))[:round(.6 * fps)]
    if len(frames) < max(3, round(.1 * fps)):
        return None
    points, _ = _fk(pose[frames], travel[frames], rest)
    soles = points[:, [7, 8, 10, 11], 1] - [.08, .08, .03, .03]
    return float(np.median(soles.min(1)))


def _edge_residual(points, bottom, phase, camera, fy, floor, arc, fps):
    # Once airborne, toes may no longer be the lowest part of the body.
    # Compare a coarse skin envelope with the observed lower silhouette.
    # The correction is a smooth bounded residual on the gravity arc, never
    # an independent path through the detector boxes.
    if floor is None:
        return 0.
    ids = [7, 8, 10, 11, 15, 18, 19, 20, 21]
    radii = [.08, .08, .03, .03, .14, .05, .05, .12, .12]
    edge = (points[:, ids, 1] - radii).min(1) - floor
    if np.max(np.abs(edge[[0, -1]])) > .15:
        return 0.
    baseline = bottom[0] + phase * (bottom[-1] - bottom[0])
    clearance = (baseline - bottom) * np.median(camera[:, 2]) / fy
    residual = np.clip(clearance - edge - arc, -.15, .15)
    # Minimize the silhouette residual and its second differences. Anchoring
    # both endpoints exactly avoids a lift at takeoff or after landing. The
    # fourth power keeps the acceleration penalty invariant to sample rate.
    count = len(phase) - 2
    curvature = np.diff(np.eye(count+2), n=2, axis=0)[:, 1:-1]
    normal = np.eye(count) + (.060 * fps)**4 * (curvature.T @ curvature)
    correction = np.linalg.solve(normal, residual[1:-1])
    return np.r_[0., .7*correction, 0.]


def _fit(points, body, camera, k, size, contacts, fps, extent, precision, bottom, floor, short=False):
    # body indexes shoulders through ankles, COCO 5..16. Veto false flight
    # where a visible hand/foot stays at the floor while the box moves.
    n = len(points)
    limb = body[:, [4, 5, 10, 11]]
    ankle = limb[:, 2:]
    if np.any(ankle[[0, -1], :, 2].max(1) <= .40):
        return None
    baseline = np.where(ankle[[0, -1], :, 2] > .4, ankle[[0, -1], :, 1], 0.).max(1)
    phase = np.linspace(0., 1., n)
    ground = baseline[0] + phase * (baseline[1] - baseline[0])
    middle = (phase >= .25) & (phase <= .75)
    interior = (phase >= .1) & (phase <= .9)
    low = (limb[..., 2] > .25) & (limb[..., 1] > ground[:, None] - .035 * extent)
    both = (ankle[:, :, 2] > .4).all(1)
    near_hand = (limb[:, :2, 2] > .25) & (limb[:, :2, 1] > ground[:, None] - .09 * extent)
    check = middle if short else interior
    if (low[check].any() or near_hand[interior].any() or both[middle].mean() < .75
            or (limb[middle, :2, 2] > .4).any(1).mean() < .6
            or (contacts.max(1) > .55).mean() > .65):
        return None
    fit = _torso_error(points, body, camera, k, size)
    if fit is None:
        return None
    error, usable = fit
    com = np.einsum("tij,i->tj", points, _MASS)
    # Interpolate centre of mass, preserving the original local articulation.
    delta = com[0] + phase[:, None] * (com[-1] - com[0]) - com
    gravity = 4.905 * ((n-1)/fps)**2 * phase * (1.-phase)
    measured = error[:, 1] - (error[0, 1] + phase * (error[-1, 1]-error[0, 1]))
    # The image must independently show an upward excursion of the centre
    # of mass. A tucked leg or swinging arm alone cannot establish flight.
    excursion = measured - delta[:, 1]
    scale = np.dot(excursion[usable], gravity[usable]) / np.dot(gravity[usable], gravity[usable])
    if short and not .75 <= scale <= 1.25:
        return None
    if not .5 <= scale <= 1.65:
        return None
    arc = delta[:, 1] + gravity
    if short:
        # Short hops only recover missing height. The projected torso must
        # confirm the gravity arc without a silhouette-based adjustment.
        if (arc.max() < .035 or arc.max() > .2 or arc.min() < -.025
                or np.max(np.abs(np.diff(arc)))*fps > 3.
                or np.linalg.norm((measured-arc)[usable]) > .4*np.linalg.norm(measured[usable])):
            return None
        delta[:, ::2] = 0.
        delta[:, 1] = np.maximum(0., arc)
        delta[[0, -1]] = 0.
        return delta
    candidate = arc + _edge_residual(points, bottom, phase, camera, k[1, 1], floor, arc, fps)
    before = np.linalg.norm(measured[usable])
    if before < .01 * np.sqrt(usable.sum()):
        return None
    # A bad outline must not cancel an otherwise well-supported jump.
    if (np.max(np.abs(np.diff(candidate))) * fps <= 8.
            and np.linalg.norm((measured-candidate)[usable]) < .78 * before):
        arc = candidate
    after = np.linalg.norm((measured-arc)[usable])
    # Require the proposed arc to agree better with the image, including in
    # inversion. Reject jumps already explained by the incoming motion.
    if (np.min(arc) < -.10 or np.max(arc) > 1.20
            or after >= .78 * before or np.max(np.abs(np.diff(arc)))*fps > 8.):
        return None
    # Do not let a near-correct vertical track discard supported lateral travel.
    # Small errors in the scale of a smooth arc can be left alone. Correct
    # a distorted arc even if its largest correction is only a few cm.
    profile = delta[:, 1] - gravity * np.dot(delta[:, 1], gravity)/np.dot(gravity, gravity)
    threshold = .025 if np.max(np.abs(profile)) > .015 else .055
    delta[:, 1] = arc if np.max(arc) >= threshold else 0.
    # Keep a measured floor calibration intact. Otherwise allow lateral travel
    # supported by the image. Carry one constant displacement after landing,
    # so the correction adds no slip to any later planted foot.
    if precision:
        delta[:, ::2] = 0.
    else:
        residual = error[:, 0] - error[0, 0]
        shift = float(residual[-1]) if abs(residual[-1]) >= .035 else 0.
        # Fit horizontal COM speed across reliable observations. A turn
        # can bias the endpoints, so require agreement before refinement.
        horizontal = com[:, 0] + residual
        centered = phase[usable] - phase[usable].mean()
        speed = np.dot(centered, horizontal[usable]) / np.dot(centered, centered)
        target = horizontal[-1] - horizontal[0]
        if shift and abs(speed-target) < .05:
            shift += speed - target
        delta[:, 0] += phase * shift
        if (abs(shift) > 2.5 * (n-1)/fps or
                np.max(np.abs(np.diff(delta[:, 0]))) * fps > 3.5 or
                np.linalg.norm((delta[:, 0]-residual)[usable]) >= .85 * np.linalg.norm(residual[usable])):
            delta[:, 0] = 0.
        if np.max(np.abs(delta[:, 2])) > .12 or not delta[:, 1].any():
            delta[:, 2] = 0.
    if not delta[:, 1].any() and np.max(np.abs(delta[:, 0])) < .055:
        return None
    delta[0] = 0.
    delta[-1, 1:] = 0.
    return delta


def correct_flight(pose, travel, rest, fps, *, fixed, body, boxes, visible,
                   contacts, camera, k, size, precision=False):
    """Return a new root track only for confirmed jumps, plus JSON-safe metadata."""
    report = dict(intervals=[], affected_frames=0)
    n = len(travel)
    if not fixed or body is None or contacts is None or fps < 15 or n < 6:
        return travel, report
    if any(v.shape != shape or not np.isfinite(v).all() for v, shape in (
            (body, (n, 12, 3)), (boxes, (n, 4)), (visible, (n,)), (contacts, (n, 4)),
            (camera, (n, 3)), (k, (3, 3)))) or min(k[0, 0], k[1, 1]) <= 0:
        return travel, report
    # Only small flight windows need forward kinematics, even on long takes.
    offset = np.zeros_like(travel, dtype=float)
    margin = max(2, round(.10*fps))
    windows = list(_windows(boxes, visible, fps, size))
    short = list(_short_windows(boxes, body, contacts, visible, fps, size, windows))
    if not windows and not short:
        return travel, report
    floor = _support_level(pose, travel, rest, contacts, visible, fps)
    for start, end, extent in sorted(windows + short):
        if (contacts[max(0, start-margin):start+1].max() < .55
                or contacts[end:end+margin+1].max() < .55):
            continue
        sl = slice(start, end+1)
        points, _ = _fk(pose[sl], travel[sl], rest)
        delta = _fit(points, body[sl], camera[sl], k, size, contacts[sl], fps, extent,
                     precision, boxes[sl, 3], floor, (start, end, extent) in short)
        if delta is None:
            continue
        offset[sl] = delta
        report["intervals"].append(dict(start=start, end=end, lift_m=float(delta[:, 1].max()),
                                        lateral_m=float(delta[-1, 0])))
        report["affected_frames"] += end - start - 1
    if not report["intervals"]:
        return travel, report
    shift = np.zeros(n)
    for interval in report["intervals"]:
        shift[interval["end"] + 1] = interval["lateral_m"]
    offset[:, 0] += np.cumsum(shift)
    return (travel + offset).astype(travel.dtype), report
