"""Fit a rigid rod to its image outline and the selected person's grip."""

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.spatial.transform import Rotation

from .object_tracking_worker import mask_at, read_masks, rod_outline
from .object_camera_motion import project_scene_points


def project(points, intrinsic):
    pixels = points @ intrinsic.T
    with np.errstate(divide='ignore', invalid='ignore'):
        return pixels[..., :2] / pixels[..., 2:]


def runs(flags):
    return np.flatnonzero(np.diff(np.r_[False, flags, False])).reshape(-1, 2)


def grip_observations(track, folder, hands, intrinsic, camera, image_size):
    """Use the raw rod's direction to label both ends of the SAM outline."""
    packed, height, width = read_masks(folder)
    count = len(track['valid'])
    if len(packed) != count:
        raise ValueError('The rod masks and motion have different frame counts.')
    raw_rotation = Rotation.from_quat(track['rotation'])
    raw_axis = raw_rotation.apply([0., 1., 0.])
    span = raw_axis * (track['size'][1]/2)
    ends = np.stack((track['position']-span, track['position']+span), axis=1)
    matrices = np.broadcast_to(camera, (count,4,4))
    raw_pixels = project(project_scene_points(ends, matrices), intrinsic)
    observed = np.full_like(raw_pixels, np.nan)
    for index in np.flatnonzero(track['valid']):
        outline = rod_outline(mask_at(packed, height, width, index))
        if outline is None:
            continue
        pixels = outline[0] * np.asarray(image_size) / [width, height]
        if (pixels[1]-pixels[0]) @ (raw_pixels[index,1]-raw_pixels[index,0]) < 0:
            pixels = pixels[::-1]
        observed[index] = pixels
    camera_hands = project_scene_points(hands, matrices)
    pixels = project(camera_hands, intrinsic)
    span_px = observed[:, 1]-observed[:, 0]
    rel = pixels-observed[:, :1]
    fraction = np.sum(rel*span_px[:, None], axis=2)/np.maximum(1., np.sum(span_px**2, axis=1)[:, None])
    gap = np.linalg.norm(rel-np.clip(fraction, 0., 1.)[..., None]*span_px[:, None], axis=2)
    known = np.isfinite(gap) & (camera_hands[...,2] > .1)
    return observed, camera_hands, fraction, gap, known


def _visible(observations):
    observed, hands, fraction, gap, known = observations
    span = np.linalg.norm(observed[:, 1]-observed[:, 0], axis=1)
    return (known & np.isfinite(span[:, None]) & (span[:, None] > 1e-6) &
            np.isfinite(hands).all(axis=2) & (hands[..., 2] > .1) &
            np.isfinite(fraction) & np.isfinite(gap))


def _depth_error(track, matrices, fraction, hands, pair_frames, pair_centers):
    """Compare depth at the projected contact, accounting for perspective and tilt ambiguity."""
    axis = Rotation.from_quat(track['rotation']).apply([0., 1., 0.])
    center = (matrices[:, 2, :3]*track['position']).sum(axis=1) + matrices[:, 2, 3]
    dz = (matrices[:, 2, :3]*axis).sum(axis=1)*track['size'][1]*.5
    near, far = (center-abs(dz))[:, None], (center+abs(dz))[:, None]
    u = np.clip(fraction, 0., 1.)
    # A 2D fraction interpolates inverse depths. Either end can be nearer
    # when only the silhouette is known. A hand beyond both is not gripping.
    error = np.full(fraction.shape, np.inf)
    for t in (u, 1.-u):
        z = near*far/np.maximum(.1, (1.-t)*far+t*near)
        error = np.minimum(error, np.abs(hands[..., 2]-z))
    tolerance = np.clip(.06*center + .05*track['size'][1], .12, .36)
    if len(pair_frames):
        # Two palms that jointly explain both endpoints give an independent
        # tilt estimate. Still reject a whole shaft far in front of the hands.
        pair_z = ((pair_centers-track['position'][pair_frames])*matrices[pair_frames, 2, :3]).sum(axis=1)
        error[pair_frames] = np.minimum(error[pair_frames], .65*abs(pair_z[:, None]))
    return np.where(near > .1, error/tolerance[:, None], np.inf)


def _finger_evidence(keypoints, contact, image_size):
    """Signed cost adjustment from visible ExMR fingers. A fist alone is not contact."""
    if keypoints is None or np.shape(keypoints) != (*contact.shape[:2], 21, 3):
        return 0.
    points = np.asarray(keypoints, dtype=float)
    good = (np.isfinite(points).all(axis=-1) & (points[..., 2] >= .35) &
            (points[..., :2] >= 1.).all(axis=-1) & (points[..., :2] < np.asarray(image_size)-1.).all(axis=-1))
    xy = np.where(good[..., None], points[..., :2], 0.)
    wrist = xy[:, :, :1]
    digits = xy[:, :, 5:].reshape(*contact.shape[:2], 4, 4, 2)
    bases = digits[..., 0, :]
    palm = bases-wrist
    scale = np.linalg.norm(palm, axis=-1)
    width = np.median(scale, axis=-1)
    palm_center = (np.median(bases, axis=2)+wrist[:, :, 0])*.5
    # Reject tiny crops, swaps and off-screen extrapolations. The thumb can
    # oppose a grip in either direction and is not a reliable opening cue.
    supported = (good[..., 0] & (points[..., 0, 2] > .45) & (width >= 10.) &
                 (np.linalg.norm(contact-palm_center, axis=-1) < np.maximum(1.1*width, .008*np.hypot(*image_size))))
    lengths = np.linalg.norm(np.diff(digits, axis=3), axis=-1)
    chord = digits[..., 3, :] - bases
    reach = np.sum(chord*palm, axis=-1)/np.maximum(scale**2, 1.)
    straight = np.linalg.norm(chord, axis=-1)/np.maximum(lengths.sum(axis=-1), 1.)
    reliable = (good[..., 5:].reshape(*contact.shape[:2], 4, 4).all(axis=-1) &
                (points[..., 5:, 2].reshape(*contact.shape[:2], 4, 4).mean(axis=-1) > .48) &
                (scale > .55*width[..., None]) & (scale < 1.65*width[..., None]) &
                (lengths.min(axis=-1) >= .8) & (lengths.max(axis=-1) <= .9*scale))
    opened = (reliable & (straight > .92) & (reach > .48)).sum(axis=-1)
    curled = (reliable & (straight < .72) & (reach < .24)).sum(axis=-1)
    evidence = np.where(opened >= 3, 3.4, np.where(curled >= 3, -.35, 0.))
    return np.where(supported, evidence, 0.)


def _settle_swaps(holds, u, speed, fps, minimum):
    """After hands trade places, a passing palm can still be sliding over the shaft.

    Only trim a reacquisition when the other hand has continuous support and
    the airborne hand actually changes sides. Ordinary sliding stays editable.
    """
    supported = np.zeros(u.shape, bool)
    for side, ranges in enumerate(holds):
        for a,b in ranges:
            supported[a:b, side] = True
    window = max(1, round(.10*fps))
    for side, ranges in enumerate(holds):
        order = u[:, side] - u[:, 1-side]
        for i in range(1, len(ranges)):
            _, end = ranges[i-1]
            start, stop = ranges[i]
            if start-end > .4*fps or not supported[end-1:start+1, 1-side].all():
                continue
            before = order[max(ranges[i-1][0], end-window):end]
            after = order[start:min(stop, start+window)]
            x, y = np.median(before), np.median(after)
            if not (x*y < 0 and min(abs(x), abs(y)) > .08):
                continue
            # Speed is measured in shaft lengths per second, independent of
            # image resolution, camera motion and the speed of a swing.
            limit = min(stop-minimum, start+round(.25*fps))
            if speed[start, side] < .65:
                continue
            while start < limit and supported[start+1, 1-side] and speed[start, side] > .35:
                start += 1
            ranges[i] = (start, stop)
    return holds


def _hold_states(costs, transition, fps):
    duration = 30./fps
    parents = np.zeros(costs.shape, dtype=np.intp)
    score = costs[0]*duration
    states = np.arange(costs.shape[1])
    for frame in range(1, len(costs)):
        options = score[:, None] + transition
        parents[frame] = options.argmin(axis=0)
        score = options[parents[frame], states] + costs[frame]*duration
    labels = np.zeros(len(costs), dtype=np.intp)
    labels[-1] = score.argmin()
    for frame in range(len(costs)-1, 0, -1):
        labels[frame-1] = parents[frame, labels[frame]]
    return labels


def suggest_single_grips(observations, fps, image_size):
    """Fusion 5.0 Rod tracking chooses at most one palm from the image outline."""
    _, _, fraction, gap, known = observations
    if not len(gap):
        return [[], []]
    limit = .023 * np.hypot(*image_size)
    eligible = known & (gap < limit) & (fraction > -.08) & (fraction < 1.08)
    travel = np.abs(np.diff(fraction, axis=0, prepend=fraction[:1]))*fps
    relative_motion = np.nan_to_num(travel, nan=0., posinf=0.) * .035
    costs = np.c_[np.zeros(len(gap)), np.where(eligible, gap/(limit*.46) - 1.85 + relative_motion, 1e5)]
    transition = np.array([[0., 1.6, 1.6], [1.6, 0., 3.3], [1.6, 3.3, 0.]])
    labels = _hold_states(costs, transition, fps)
    minimum = max(2, round(.10*fps))
    return [[(int(a), int(b)) for a, b in runs(labels == side) if b-a >= minimum] for side in (1, 2)]


def suggest_grips(observations, fps, image_size, *, track=None, intrinsic=None, camera=None, hand_keypoints=None):
    """Infer free, left, right and shared holds. Saved overrides are applied by the caller."""
    observed, hands, fraction, gap, _ = observations
    if not len(gap):
        return [[], []]
    visible = _visible(observations)
    span = np.linalg.norm(observed[:, 1]-observed[:, 0], axis=1)
    diagonal = np.hypot(*image_size)
    limit = np.maximum(2., np.minimum(.023*diagonal, .095*span+.003*diagonal))
    distance = gap/limit[:, None]
    if track is not None:
        visible &= np.asarray(track['valid'], bool)[:, None]
        matrices = np.broadcast_to(np.eye(4) if camera is None else camera, (len(gap), 4, 4))
    eligible = visible & (fraction >= -.06) & (fraction <= 1.06) & (span[:, None] >= 5.)
    frames, centers = [], None
    if track is not None and intrinsic is not None:
        frames, centers, _ = _pair_geometry(track, observations, eligible, intrinsic, matrices)
        pair = np.zeros(len(gap), bool)
        pair[frames] = True
    else:
        separation = np.linalg.norm(hands[:, 1]-hands[:, 0], axis=1)
        pair = (separation >= .06) & (abs(fraction[:, 1]-fraction[:, 0])*span >= np.maximum(5., .08*span))
    if track is not None:
        distance = np.maximum(distance, _depth_error(track, matrices, fraction, hands, frames, centers))
    # Allow sliding along the shaft. Penalize rapid passes relative to the
    # shaft, not the absolute speed of a swung object or moving camera.
    u = np.where(eligible, fraction, np.nan)
    travel = np.nan_to_num(abs(np.diff(u, axis=0, prepend=u[:1]))*fps, nan=0.)
    speed = median_filter(travel, size=(2*round(.03*fps)+1, 1), mode='nearest')
    penalty = np.clip((speed-1.6)*.6, 0., 2.4)
    if hand_keypoints is not None:
        contact = observed[:, :1] + np.clip(fraction, 0., 1.)[..., None]*(observed[:, 1:]-observed[:, :1])
        evidence = _finger_evidence(hand_keypoints, contact, image_size)
        if np.ndim(evidence):
            # Require a brief run of open fingers to override a stable grip.
            for side in range(2):
                for a,b in runs(evidence[:, side] > 0):
                    if b-a < max(2, round(.05*fps)):
                        evidence[a:b, side] = 0.
        penalty += evidence
    hand = np.where(eligible, np.minimum(2.4, 2.*distance-1.7+penalty), 2.4)
    # State bits 1 and 2 correspond to the left and right hand. A shared
    # hold needs independent support from two distinct points. Charge each
    # release/acquisition once, so crossing hands do not exchange identities.
    shared = hand.sum(axis=1) + np.where(eligible.all(axis=1) & ~pair, 2.8, 0.)
    costs = np.column_stack((np.zeros(len(hand)), hand, shared))
    states = np.arange(4)[:, None] & [1, 2]
    transition = 1.9*np.count_nonzero(states[:, None] != states[None], axis=-1)
    labels = _hold_states(costs, transition, fps)
    minimum = max(2, int(np.ceil(.09*fps)))
    result = [[], []]
    for side in (0, 1):
        for a, b in runs((labels & (1 << side)) != 0):
            support = np.flatnonzero(hand[a:b, side] < 0.)
            if len(support) >= minimum:
                result[side].append((int(a+support[0]), int(a+support[-1]+1)))
    return _settle_swaps(result, u, speed, fps, minimum)


def _pair_geometry(track, observations, active, intrinsic, matrices):
    """Use the same physical and image constraints for estimation and fitting."""
    observed, hands, fraction, gap, _ = observations
    frames = np.flatnonzero(active.all(axis=1))
    pixels, palms = observed[frames], hands[frames]
    length = float(track['size'][1])
    span = np.linalg.norm(pixels[:, 1] - pixels[:, 0], axis=1)
    order = fraction[frames, 1] - fraction[frames, 0]
    delta = palms[:, 1] - palms[:, 0]
    spacing = np.linalg.norm(delta, axis=1)
    # Nearly coincident palms, foreshortening and hands off the mask cannot
    # determine a stable directed axis. Keep the existing single-hand result.
    good = ((spacing >= .06) & (spacing <= length) &
            (abs(order)*span >= np.maximum(5., .08*span)) &
            (gap[frames].max(axis=1) <= np.maximum(3., .06*span)) &
            (fraction[frames].min(axis=1) >= 0.) & (fraction[frames].max(axis=1) <= 1.))
    if not good.any():
        return frames[:0], None, None
    frames, pixels, palms = frames[good], pixels[good], palms[good]
    axis = delta[good] * (np.sign(order[good])/spacing[good])[:, None]
    mid = palms.mean(axis=1)
    # The only free translation is along this line. Solve both endpoint
    # projections after multiplying through by depth. Never stretch the rod
    # or slide its ends past either hand.
    ends = mid[:, None] + axis[:, None]*np.array([-.5, .5])[None, :, None]*length
    p, d = ends @ intrinsic.T, axis[:, None] @ intrinsic.T
    residual = p[..., :2] - pixels*p[..., 2:]
    slope = d[..., :2] - pixels*d[..., 2:]
    denom = np.sum(slope**2, axis=(1, 2))
    slide = -np.sum(slope*residual, axis=(1, 2))/np.maximum(denom, 1e-8)
    margin = (length-spacing[good])*.5
    shift = np.clip(slide, -margin, margin)[:, None]*axis
    ends += shift[:, None]
    errors = np.linalg.norm(project(ends, intrinsic)-pixels, axis=2)
    # Reject solutions inconsistent with the observed outline, including
    # physically impossible depths. Keep the original tracking roll.
    base = Rotation.from_quat(track['rotation'])
    raw_axis = base[frames].apply([0., 1., 0.])
    world = np.einsum('fi,fij->fj', axis, matrices[frames, :3, :3])
    dot = np.sum(raw_axis*world, axis=1)
    reliable = ((denom > 1e-8) & (ends[..., 2].min(axis=1) > .1) & (dot > -.95) &
                (errors.max(axis=1) <= np.maximum(4., .12*span[good])))
    if not reliable.any():
        return frames[:0], None, None
    cross = np.cross(raw_axis, world)
    norm = np.linalg.norm(cross, axis=1)
    turn = cross * (np.arctan2(norm, dot)/np.maximum(norm, 1e-8))[:, None]
    center = np.einsum('fi,fij->fj', mid+shift-matrices[frames, :3, 3], matrices[frames, :3, :3])
    return frames[reliable], center[reliable], (Rotation.from_rotvec(turn[reliable])*base[frames[reliable]]).as_quat()


def _fit_pair(track, observations, active, intrinsic, matrices, fps, position, rotation):
    """Fit the directed shaft through both palms only on reliable overlaps."""
    frames, center, orientation = _pair_geometry(track, observations, active, intrinsic, matrices)
    if not len(frames):
        return
    hands = observations[1]
    base = Rotation.from_quat(track['rotation'])
    valid = np.zeros(len(active), bool)
    valid[frames] = True
    fitted_pos, fitted_rot = position.copy(), rotation.copy()
    fitted_pos[frames] = center
    fitted_rot[frames] = orientation
    for start, end in runs(valid):
        # Carry the entering or leaving grip through the ramp, independent
        # of which palm happened to have a lower pixel error in the overlap.
        width = min(max(1, round(.15*fps)), (end-start)//2)
        if width == 0 and (start or end < len(active)):
            continue
        for neighbor, step in ((start-1, 1), (end, -1)):
            if not 0 <= neighbor < len(active):
                continue
            i = neighbor + step*np.arange(1, width+1)
            if active[neighbor].sum() == 1:
                side = active[neighbor].argmax()
                j = np.r_[neighbor, i]
                hand = np.einsum('fi,fij->fj', hands[j, side]-matrices[j, :3, 3], matrices[j, :3, :3])
                motion = base[i]*base[neighbor].inv()
                pivot = hand[1:]
                prior = pivot + motion.apply(position[neighbor]-hand[0])
                orient = motion*Rotation.from_quat(rotation[neighbor])
                # The supporting hand may already be sliding during the pass.
                # Limit displacement from a single noisy fraction estimate.
                du = observations[2][i, side] - observations[2][neighbor, side]
                bound = 1.6*abs(i-neighbor)/fps
                slide = np.clip(du, -bound, bound)*track['size'][1]
                prior -= orient.apply([0., 1., 0.])*slide[:, None]
            else:
                prior = pivot = position[i]
                orient = Rotation.from_quat(rotation[i])
            t = np.arange(width)/width
            weight = (t*t*(3.-2.*t))[:, None]
            # Interpolate the local grip offset so a turning rod pivots about
            # the already attached palm instead of slipping through it.
            target = Rotation.from_quat(fitted_rot[i])
            before = orient.inv().apply(prior-pivot)
            after = target.inv().apply(fitted_pos[i]-pivot)
            blended = Rotation.from_rotvec(weight*(target*orient.inv()).as_rotvec())*orient
            fitted_pos[i] = pivot + blended.apply(before + weight*(after-before))
            fitted_rot[i] = blended.as_quat()
        position[start:end], rotation[start:end] = fitted_pos[start:end], fitted_rot[start:end]


def fit_grips(track, observations, ranges, intrinsic, camera, fps, *, shared=True):
    """Return a derived track. Frames outside the hand intervals retain the raw pose."""
    observed, hands, fraction, gap, known = observations
    active = np.zeros(known.shape, dtype=bool)
    for side, intervals in enumerate(ranges):
        for begin, end in intervals:
            active[max(0, begin):min(len(active), end), side] = True
    if shared:
        active &= _visible(observations) & np.asarray(track['valid'], bool)[:, None]
    else:
        active &= known
    if not active.any():
        return track
    priority = np.where(active, gap, np.inf)
    for side in (0, 1):
        priority[:,side] = median_filter(priority[:,side], size=3, mode='nearest')
    choice = np.where(active, priority, np.inf).argmin(axis=1)
    choice = np.where(active[np.arange(len(active)), choice], choice, active.argmax(axis=1))
    position, rotation = track['position'].copy(), track['rotation'].copy()
    base_rotation = Rotation.from_quat(track['rotation'])
    world_axis = base_rotation.apply([0., 1., 0.])
    matrices = np.broadcast_to(camera, (len(known),4,4))
    rotations = matrices[:,:3,:3]
    raw_axis = np.einsum('fij,fj->fi', rotations, world_axis)
    inv_k = np.linalg.inv(intrinsic)
    length = track['size'][1]
    candidates = np.linspace(-np.deg2rad(78), np.deg2rad(78), 65)
    for hand in (0, 1):
        for start, end in runs(active[:,hand] & (choice == hand)):
            section = slice(start, end)
            # The rod can slide in the grip. Filter short variations within each hold.
            u = np.clip(median_filter(fraction[section,hand], size=3, mode='nearest'), .02, .98)
            pixels = observed[section]
            rays = np.concatenate((pixels, np.ones((*pixels.shape[:2],1))), axis=2) @ inv_k.T
            contact_ray = rays[:,0] + u[:,None]*(rays[:,1]-rays[:,0])
            estimated_grip = contact_ray * hands[section,hand,2:3]
            grip = .8*estimated_grip + .2*hands[section,hand]
            tangent = rays[:,1]-rays[:,0]
            tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
            normal = contact_ray - np.sum(contact_ray*tangent, axis=1)[:,None]*tangent
            normal /= np.linalg.norm(normal, axis=1, keepdims=True)

            directions = np.cos(candidates)[None,:,None]*tangent[:,None] + np.sin(candidates)[None,:,None]*normal[:,None]
            along = np.stack((-u, 1-u), axis=1)*length
            endpoints = grip[:,None,None] + along[:,None,:,None]*directions[:,:,None]
            differences = project(endpoints, intrinsic) - pixels[:,None]
            error = np.sum(differences**2, axis=(2,3))
            # The uncorrected depth tilt breaks the two-way monocular ambiguity.
            error += 24.**2*(1.-np.sum(directions*raw_axis[section,None], axis=2))
            angle = candidates[error.argmin(axis=1)]
            angle = gaussian_filter1d(angle, max(.5,.040*fps), mode='nearest')
            direction = np.cos(angle[:,None])*tangent + np.sin(angle[:,None])*normal
            center = grip + ((.5-u)*length)[:,None]*direction

            # Ramp only from/to a free frame. Never modify the neighboring flight.
            fade = max(1, round(.15*fps))
            edge = np.ones(end-start)
            if start and not active[start-1].any():
                edge = np.minimum(edge, np.arange(end-start)/fade)
            if end < len(active) and not active[end].any():
                edge = np.minimum(edge, np.arange(end-start-1,-1,-1)/fade)
            weight = edge**2*(3.-2.*edge)
            center = np.einsum('fi,fij->fj', center-matrices[section,:3,3], rotations[section])
            target_axis = np.einsum('fi,fij->fj', direction, rotations[section])
            cross = np.cross(world_axis[section], target_axis)
            magnitude = np.linalg.norm(cross, axis=1)
            angle = np.arctan2(magnitude, np.sum(world_axis[section]*target_axis, axis=1))
            delta = cross * (weight*angle/np.maximum(magnitude, 1e-8))[:,None]
            fitted = np.flatnonzero(weight > 0)
            if not fitted.size:
                continue
            indices = start+fitted
            position[indices] += weight[fitted,None]*(center[fitted]-position[indices])
            rotation[indices] = (Rotation.from_rotvec(delta[fitted])*base_rotation[indices]).as_quat()
    if shared and active.all(axis=1).any():
        _fit_pair(track, observations, active, intrinsic, matrices, fps, position, rotation)
    return dict(track, position=position, rotation=rotation)
