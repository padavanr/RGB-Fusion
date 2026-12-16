"""Conservative post-pass for SMPL-H hand and forearm self-intersections.

Capsules approximate the skin. Solve for bounded shoulder and elbow swings,
never a change in bone length or in the orientation of a hand. All units are
metres, radians and seconds. No camera, tracking or floor data are modified.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation


_PARENTS = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19)
_MAX_TRAVEL = .065
_SKIN_ALLOWANCE = .004


def _dot(a, b):
    return np.sum(a * b, axis=-1, keepdims=True)


def _length(a):
    return np.linalg.norm(a, axis=-1, keepdims=True)


def _unit(a):
    return a / np.maximum(_length(a), 1e-10)


def _fk(pose, trans, rest):
    a, b = pose[:, :22].astype(float).reshape(-1, 22, 3, 2).transpose(3, 0, 1, 2)
    x = _unit(a)
    z = _unit(np.cross(x, b))
    if np.any(_length(z) < .99):
        raise ValueError("Degenerate RGB Fusion body rotations.")
    world = np.stack((x, np.cross(z, x), z), axis=-1)
    points = np.empty_like(x)
    points[:, 0] = trans + rest[0]
    for child, parent in enumerate(_PARENTS[1:], 1):
        points[:, child] = points[:, parent] + world[:, parent] @ (rest[child] - rest[parent])
        world[:, child] = world[:, parent] @ world[:, child]
    return points, world


def _closest(a, b, c, d):
    """Offset and parameter on segment AB at the closest points of AB and CD."""
    u, v, w = b-a, d-c, a-c
    uu, vv, uv = _dot(u, u), _dot(v, v), _dot(u, v)
    uw, vw = _dot(u, w), _dot(v, w)
    det = uu*vv - uv*uv
    s = np.where(det > 1e-12, (uv*vw - vv*uw) / np.maximum(det, 1e-12), 0.)
    # Clamp to the segment ends, then reproject for the other end constraint.
    t = np.clip((vw + uv*np.clip(s, 0, 1)) / np.maximum(vv, 1e-12), 0, 1)
    s = np.clip((uv*t - uw) / np.maximum(uu, 1e-12), 0, 1)
    return w + u*s - v*t, s


def _obstacles(j, world, scale):
    # Allow close hand-to-body gestures. The skin allowance is deducted
    # once per pair, so an incidental touch does not trigger a correction.
    chest = .68*j[:, 9] + .32*j[:, 12]
    crown = j[:, 15] + world[:, 15, :, 1]*(.082*scale)
    segments = [(j[:, 1], j[:, 2], .095), (j[:, 0], j[:, 6], .107),
                (j[:, 6], chest, .128), (chest, j[:, 12], .071),
                (j[:, 12], j[:, 15], .060), (j[:, 15], crown, .093)]
    for side in range(2):
        for start, end, radius in ((1, 4, .071), (4, 7, .047), (7, 10, .040)):
            segments.append((j[:, start+side], j[:, end+side], radius))
    start, end, radii = zip(*segments)
    return np.stack(start, axis=1), np.stack(end, axis=1), np.array(radii)*scale


def _contacts(shoulder, upper, lower, palm, obstacles, scale):
    """Batch over frames, arms, moving capsules and obstacle capsules."""
    elbow = shoulder + upper
    wrist = elbow + lower
    hand = wrist + palm
    start, end, radii = obstacles
    body_shape = (len(upper), 2, len(radii), 3)
    # Opposite upper arm, forearm and palm follow each IK iteration.
    c = np.concatenate((np.broadcast_to(start[:, None], body_shape),
                        np.stack((shoulder, elbow, wrist), axis=2)[:, ::-1]), axis=2)
    d = np.concatenate((np.broadcast_to(end[:, None], body_shape),
                        np.stack((elbow, wrist, hand), axis=2)[:, ::-1]), axis=2)
    a = np.stack((elbow, wrist), axis=2)[:, :, :, None]
    b = np.stack((wrist, hand), axis=2)[:, :, :, None]
    delta, fraction = _closest(a, b, c[:, :, None], d[:, :, None])
    obstacle_r = np.concatenate((radii, np.array([.043, .034, .038])*scale))
    moving_r = np.array([.034, .038])*scale
    threshold = moving_r[:, None] + obstacle_r - _SKIN_ALLOWANCE*scale
    depth = np.maximum(0., threshold[..., None] - _length(delta))
    # Every point on the palm translates with the wrist. Its world rotation
    # is constrained, so it has no additional angular lever.
    fraction[:, :, 1] = 1.
    return depth, delta, fraction


def _step(upper, lower, depth, delta, fraction, forward, scale):
    # Damped least-squares IK using the normal component of each contact's
    # differential. The lever of the forearm depends on the point of contact.
    # A consistent fallback avoids division by zero for crossing centre lines.
    n = np.where(_length(delta) > 1e-6, _unit(delta), forward[:, None, None, None])
    ju = np.cross(upper[:, :, None, None], n)
    jl = np.cross(lower[:, :, None, None], n)*fraction
    jac = np.concatenate((ju, jl), axis=-1).reshape(len(upper), 2, -1, 6)
    weight = np.minimum(depth / (.006*scale), 1.)
    # Both hands share the work on a mutual collision.
    response = depth.copy()
    response[:, :, :, -2:] *= .5
    weighted = (jac * weight.reshape(len(upper), 2, -1, 1)).swapaxes(-2, -1)
    normal = weighted @ jac + np.eye(6)*(.125*scale)**2
    rhs = weighted @ response.reshape(len(upper), 2, -1, 1)
    return np.linalg.solve(normal, rhs).reshape(len(upper), 2, 2, 3)


def _limit(angles, lengths, scale):
    # An upper bound on the path length of elbow and wrist is the sum of
    # the arc lengths of the two links. It is valid even at full extension.
    magnitude = _length(angles)
    angles = angles * np.minimum(1., .20 / np.maximum(magnitude, 1e-10))
    arc = np.sum(_length(angles)*lengths, axis=2, keepdims=True)
    return angles * np.minimum(1., _MAX_TRAVEL*min(1., scale)/np.maximum(arc, 1e-10))


def _rotate(links, angles):
    swing = Rotation.from_rotvec(angles.reshape(-1, 3)).as_matrix().reshape(*links.shape, 3)
    return (swing @ links[..., None])[..., 0], swing


def _geometry(j, world, rest):
    shoulder, elbow, wrist = j[:, 16:18], j[:, 18:20], j[:, 20:22]
    links = np.stack((elbow-shoulder, wrist-elbow), axis=2)
    lengths = _length(links)
    scale = np.clip(np.mean(np.sum(lengths, axis=2))/.51, .65, 1.4)
    if len(rest) >= 47:
        roots = np.array([[22, 25, 28, 31], [37, 40, 43, 46]])
        palm = rest[roots].mean(axis=1)-rest[[20, 21]]
    else:
        palm = np.zeros((2, 3))
    fallback = rest[[20, 21]]-rest[[18, 19]]
    palm = np.where(_length(palm) > .02, palm, fallback)
    palm = (world[:, 20:22] @ (_unit(palm)*(.101*scale))[..., None])[..., 0]
    return shoulder, links, lengths, palm, _obstacles(j, world, scale), scale


def _solve(pose, trans, rest, sigma):
    j, world = _fk(pose, trans, rest)
    shoulder, links, lengths, palm, obstacles, scale = _geometry(j, world, rest)
    def contacts(arms):
        return _contacts(shoulder, arms[:, :, 0], arms[:, :, 1], palm, obstacles, scale)

    current = links
    angles = np.zeros_like(links)
    depth, delta, fraction = contacts(links)
    before = depth.max(axis=(1, 2, 3, 4))
    if not before.any():
        return pose, before, before, np.zeros_like(before)
    for _ in range(4):
        step = _step(current[:, :, 0], current[:, :, 1], depth, delta, fraction,
                     world[:, 9, :, 2], scale)
        angles = _limit(angles + .78*step, lengths, scale)
        current, _ = _rotate(links, angles)
        depth, delta, fraction = contacts(current)

    # Smooth corrections only. Filtering the original motion here would
    # soften punch timing. The finite window prevents drift on clear spans.
    angles = gaussian_filter1d(angles, sigma, axis=0, mode="nearest", truncate=3.)
    current, swing = _rotate(links, angles)
    after = contacts(current)[0].max(axis=(1, 2, 3, 4))
    shift = _length(np.sum(current-links, axis=2)).max(axis=(1, 2))
    result = pose.copy()
    for side in range(2):
        active = np.max(np.abs(angles[:, side]), axis=(1, 2)) > 1e-8
        upper = swing[:, side, 0] @ world[:, 16+side]
        lower = swing[:, side, 1] @ world[:, 18+side]
        # Counter-rotate the wrist, preserving global hand and finger orientation.
        for joint, parent, child in ((16, world[:, 13+side], upper),
                                     (18, upper, lower), (20, lower, world[:, 20+side])):
            local = parent.swapaxes(-1, -2) @ child
            result[active, joint+side] = local[active, :, :2].reshape(-1, 6)
    return result, before, after, shift


def correct_arm_collisions(rot6d, trans, rest, fps):
    """Return corrected local rotations and clip-wide peak depth diagnostics.

    Inputs follow the SMPL-H layout used by RGB Fusion. The returned report
    measures capsule overlap, not exact mesh intersection or ground-truth error.
    """
    pose, trans, rest = np.asarray(rot6d), np.asarray(trans), np.asarray(rest, dtype=float)
    if (pose.ndim != 3 or pose.shape[1] < 22 or pose.shape[2] != 6
            or pose.dtype.kind != "f" or trans.shape != (len(pose), 3)
            or rest.ndim != 2 or rest.shape[0] < 22 or rest.shape[1] != 3
            or not np.isfinite(fps) or not 1 <= fps <= 120
            or not all(np.isfinite(a).all() for a in (pose, trans, rest))):
        raise ValueError("Invalid RGB Fusion collision geometry or frame rate.")
    n = len(pose)
    out = pose.copy()
    before, after, shift = np.zeros((3, n))
    sigma = max(.65, fps*.035)
    halo = round(3*sigma)
    for start in range(0, n, 384):
        stop = min(n, start+384)
        lo, hi = max(0, start-halo), min(n, stop+halo)
        core = slice(start-lo, stop-lo)
        block = _solve(pose[lo:hi], trans[lo:hi], rest, sigma)
        for dest, source in zip((out, before, after, shift), block):
            dest[start:stop] = source[core]
    report = dict(affected_frames=int(np.count_nonzero(np.any(out != pose, axis=(1, 2)))),
                  max_wrist_shift_mm=float(shift.max(initial=0.)*1000),
                  before_mm=float(before.max(initial=0.)*1000),
                  after_mm=float(after.max(initial=0.)*1000),
                  overlap_frames_before=int(np.count_nonzero(before > .001)),
                  overlap_frames_after=int(np.count_nonzero(after > .001)))
    return out, report
