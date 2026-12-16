"""RGB Fusion. Calibrate horizontal travel on a single, level floor.

Camera evidence uses OpenCV coordinates. Stored motion is Y-up. A ruler
constrains scale, not a full camera calibration or the actor's destination.
"""

import math

import numpy as np


def validate_depth(depth, *, fixed):
    if not isinstance(depth, dict) or depth.get("mode") not in ("auto", "precision"):
        raise ValueError("Choose Auto or Precision depth.")
    if depth["mode"] == "auto":
        return {"mode": "auto"}
    if not fixed:
        raise ValueError("Precision requires a static camera without zoom.")
    try:
        w, h = depth["width"], depth["height"]
        height, distance, time = map(
            float, (depth["height_m"], depth["distance_m"], depth["time"])
        )
        points = np.asarray(depth["points"], dtype=float)
    except (ValueError, TypeError, KeyError, OverflowError) as error:
        raise ValueError("Missing or invalid floor measurements.") from error
    if not (
        type(w) is int
        and type(h) is int
        and 0 < w <= 65536
        and 0 < h <= 65536
        and 0.5 <= height <= 2.5
        and 0.1 <= distance <= 100
        and math.isfinite(time)
        and time >= 0
    ):
        raise ValueError("Check the actor height, floor distance and frame size.")
    if (
        points.shape != (2, 2)
        or not np.isfinite(points).all()
        or np.any((points < 0) | (points > 1))
        or np.linalg.norm((points[0] - points[1]) * [w, h]) < 0.02 * math.hypot(w, h)
    ):
        raise ValueError("Choose two distinct floor points farther apart.")
    return {
        "mode": "precision",
        "width": w,
        "height": h,
        "height_m": height,
        "distance_m": distance,
        "time": time,
        "points": points.tolist(),
    }


def model_height(path, shape):
    # Height in the neutral pose stays constant through squats and jumps.
    with np.load(path, allow_pickle=False) as body:
        y = body["v_template"][:, 1] + body["shapedirs"][:, 1, :16] @ shape.reshape(16)
    height = float(np.ptp(y))
    if not 0.4 < height < 3:
        raise ValueError("Invalid neutral body height.")
    return height


def _fit_plane(samples, prior):
    """Fit y=a*x+b*z+c, robust to bad contacts. Constrain unsupported slopes."""
    x, y, z = samples.T
    normal = prior / np.linalg.norm(prior)
    if normal[1] < 0.5:
        raise ValueError("Camera tilt is too large for floor calibration.")
    prior_slopes = -normal[[0, 2]] / normal[1]
    design = np.column_stack((x, z))
    slopes = prior_slopes.copy()
    # With little depth variation pitch cannot be identified from the feet.
    # A gravity prior supplies the missing axis, not an assumed centre horizon.
    for _ in range(8):
        offset = np.median(y - design @ slopes)
        residual = y - design @ slopes - offset
        tol = max(0.035, 1.5 * np.median(np.abs(residual)))
        weights = np.minimum(1.0, tol / np.maximum(np.abs(residual), 1e-8))
        weights /= weights.sum()
        centered = design - weights @ design
        penalty = np.diag([0.09, 0.025])
        lhs = centered.T * weights
        slopes = np.linalg.solve(
            lhs @ centered + penalty, lhs @ y + penalty @ prior_slopes
        )
    normal = np.array([-slopes[0], 1.0, -slopes[1]])
    normal /= np.linalg.norm(normal)
    distances = samples @ normal
    height = float(np.median(distances))
    error = float(np.median(abs(distances - height)))
    if height < 0.05 or normal[1] < 0.5 or error > max(0.12, 0.32 * height):
        raise ValueError(
            "Unreliable floor. Choose a clip with visible feet on level ground or use Auto."
        )
    return normal, height, error


def _ruler(config, k, normal, camera_height):
    pixels = np.array(config["points"]) * [config["width"], config["height"]]
    rays = np.linalg.solve(k, np.c_[pixels, np.ones(2)].T).T
    denom = rays @ normal
    if denom.min() <= 0.012:
        raise ValueError(
            "Floor reference near or above the estimated horizon. Choose nearer points."
        )
    floor = rays * (camera_height / denom[:, None])
    return float(np.linalg.norm(floor[0] - floor[1]))


def _plane_samples(keypoints, contacts, camera, rest, pose, travel, valid, k, size):
    from .fusion_support import _legs

    joints, _ = _legs(pose, travel, rest)
    # Use the stance heel/toe ray, with depth relative to the moving pelvis.
    feet = joints[:, [7, 10, 8, 11]].reshape(-1, 2, 2, 3)
    tips = keypoints[:, :, 2:4].mean(2)
    image = np.stack((keypoints[:, :, 4], tips), axis=2)
    ground = feet[:, :, :, 1].copy()
    ground[:, :, 0] -= 0.055
    low = ground < np.percentile(ground, 10) + 0.075
    detected = (
        (image[..., 2] > 0.42)
        & (image[..., 0] > 0)
        & (image[..., 0] < size[0])
        & (image[..., 1] > 0)
        & (image[..., 1] < size[1] - 0.5)
    )
    support = contacts.reshape(-1, 2, 2) > 0.55
    ok = detected & valid[:, None, None] & low
    if np.count_nonzero((ok & support).any((1, 2))) >= 6:
        ok &= support
    indices, side, part = np.where(ok)
    if len(np.unique(indices)) < 4:
        raise ValueError(
            "Insufficient visible foot contacts for perspective estimation."
        )
    z = camera[indices, 2] + feet[indices, side, part, 2] - joints[indices, 0, 2]
    xy = image[indices, side, part, :2]
    rays = np.linalg.solve(k, np.c_[xy, np.ones(len(xy))].T).T
    return rays * z[:, None]


def _camera_gain(travel, camera, normal, valid, fps):
    """Use only the slow depth component shared by both estimates."""
    from scipy.ndimage import gaussian_filter1d

    forward = np.array([0.0, 0.0, 1.0]) - normal * normal[2]
    forward /= np.linalg.norm(forward)
    traces = np.column_stack((travel[:, 2], camera @ forward))
    data = gaussian_filter1d(traces, max(1.0, fps * 0.15), axis=0, mode="nearest")[
        valid
    ]
    if len(data) < max(6, round(fps * 0.4)) or np.ptp(data[:, 0]) < 0.45:
        return 1.0
    x, y = (data - np.median(data, axis=0)).T
    if x @ x < 1e-6 or y @ y < 1e-6:
        return 1.0
    agreement = float((x @ y) / np.sqrt((x @ x) * (y @ y)))
    confidence = np.clip((agreement - 0.82) / 0.16, 0, 1)
    return float(1 + confidence * 0.4 * np.clip((x @ y) / (x @ x) - 1, -0.35, 0.35))


def _lateral_correction(travel, camera, valid, fps):
    """Correct slow sideways drift when both tracks agree on movement direction.

    Flow's static scene X runs opposite to the OpenCV image-camera X.
    Filtering the residual leaves sub-stride movement on the support solution.
    """
    from scipy.ndimage import gaussian_filter1d

    x = travel[:, 0].astype(float)
    ref = -camera[:, 0].astype(float)
    good = np.flatnonzero(valid)
    if len(good) < max(6, 0.65 * len(x)) or np.ptp(x[good]) < 0.35:
        return np.zeros_like(x)
    a = x[good] - x[good].mean()
    b = ref[good] - ref[good].mean()
    corr = (a @ b) / max(1e-8, np.linalg.norm(a) * np.linalg.norm(b))
    strength = 0.85 * np.clip((corr - 0.88) / 0.10, 0.0, 1.0)
    offset = np.interp(np.arange(len(x)), good, b - a)
    delta = gaussian_filter1d(offset, max(1.0, 0.18 * fps), mode="nearest")
    limit = min(0.65, 0.55 * np.ptp(x[good]))
    return strength * np.clip(delta - delta[0], -limit, limit)


def _auto_steps(travel, camera, valid, fps, keypoints, contacts, k, size, stature):
    """Recover missed side steps between visible support positions on a fixed floor.

    Compare the predicted pelvis track in camera space with horizontal motion
    in the world solve. A kick can move a single foot a long way. Require both
    ankles to change position in the image and the pelvis to move with them.
    """
    from scipy.ndimage import binary_dilation, gaussian_filter1d

    from .fusion_support import _runs

    n = len(travel)
    delta = np.zeros(n, dtype=float)
    window = max(3, round(0.13 * fps))
    if n < 3 * window or keypoints is None or contacts is None:
        return delta
    ankles = keypoints[:, :, 1]
    seen = ((ankles[:, :, 2] > 0.45) & (ankles[:, :, 0] > 0)
            & (ankles[:, :, 0] < size[0]) & (ankles[:, :, 1] > 0)
            & (ankles[:, :, 1] < size[1] - 1)).all(1) & valid
    good = np.flatnonzero(seen)
    if len(good) < 3 * window:
        return delta

    # The world X axis points left in the image. Filter only the difference
    # between estimates so that the original stride and vertical motion survive.
    reference = -camera[:, 0].astype(float)
    residual = reference - travel[:, 0]
    residual = np.interp(np.arange(n), good, residual[good])
    speed = gaussian_filter1d(residual, max(1.0, 0.10 * fps), order=1, mode="nearest") * fps
    moving = binary_dilation(np.abs(speed) > 0.22 * stature, iterations=window)
    planted = contacts.reshape(n, 2, 2).max(2) > 0.55
    for start, stop in _runs(moving):
        if stop - start < 3 * window:
            continue
        span = slice(start, stop)
        if seen[span].mean() < 0.90 or any(b - a >= window for a, b in _runs(~seen[span])):
            continue
        before = slice(start, start + window)
        after = slice(stop - window, stop)
        if not (seen[before].all() and seen[after].all()):
            continue
        if not all(planted[s].any(1).mean() >= 0.5 for s in (before, after)):
            continue
        if planted[span].all(0).any():
            continue

        def change(values):
            return np.median(values[after], axis=0) - np.median(values[before], axis=0)

        stride = change(reference)
        missing = change(residual)
        direction = np.sign(stride)
        if abs(stride) < 0.55 * stature or not (
            max(0.24 * stature, 0.30 * abs(stride)) < direction * missing < 1.25 * abs(stride)
        ):
            continue
        # Reject changes driven by depth, a single leg, a cut or a jump.
        depth = np.median(camera[span, 2])
        foot_shift = -change(ankles[:, :, 0]) * depth / k[0, 0]
        if (min(direction * foot_shift) < 0.25 * abs(stride)
                or abs(np.mean(foot_shift) - stride) > 0.45 * abs(stride)
                or abs(change(camera[:, 2])) > 0.55 * abs(stride)
                or np.ptp(travel[span, 1]) > 0.20 * stature):
            continue
        progress = np.diff(reference[span][seen[span]]) * direction
        if (np.max(np.abs(progress)) > 0.15 * stature
                or np.sum(np.abs(progress)) > 1.65 * abs(stride)):
            continue

        # Put the missing distance into moving steps, keeping a stable anchor
        # before and after the crossing. Bound the added horizontal velocity.
        same_support = (planted[start:stop - 1] & planted[start + 1:stop]).any(1)
        # A one-frame handoff between feet is not a window for rapid travel.
        # Avoid concentrating the correction into individual support changes.
        for first, last in _runs(~same_support):
            if last - first < max(2, round(0.06 * fps)):
                same_support[first:last] = True
        weight = np.maximum(0.0, direction * speed[start:stop - 1])
        weight[same_support] *= 0.1
        weight = gaussian_filter1d(weight, max(0.5, 0.035 * fps), mode="constant")
        if weight.sum() <= 0 or weight.max() * abs(missing) * fps > 2.0 * stature * weight.sum():
            continue
        delta[start + 1:stop] = missing * weight / weight.sum()
    return np.cumsum(delta)


def _scale_travel(travel, scale, fps):
    from scipy.ndimage import gaussian_filter1d

    # Change low-frequency ground travel only. Keep the start, local sway and
    # vertical motion. Linear extension avoids flattening the first/last stride.
    out = travel.copy()
    if len(out) < 2 or np.allclose(scale, 1.0, atol=1e-7, rtol=0):
        return out
    path = travel[:, [0, 2]].astype(float)
    smooth = gaussian_filter1d(path, max(0.5, 0.10 * fps), axis=0, mode="reflect")
    ramp = np.linspace(0, 1, len(path))[:, None]
    smooth += (1 - ramp) * (path[0] - smooth[0]) + ramp * (path[-1] - smooth[-1])
    out[:, [0, 2]] += (smooth - path[0]) * (np.asarray(scale) - 1.0)
    return out


def calibrate_travel(
    config,
    *,
    fixed,
    travel,
    pose,
    rest,
    contacts,
    fps,
    camera,
    down,
    keypoints,
    k,
    size,
    valid,
    stature,
):
    config = validate_depth(config, fixed=fixed)
    precision = config["mode"] == "precision"
    report = {"mode": config["mode"], "model_height_m": float(stature)}
    if not fixed:
        report.update(method="moving_camera_support", scale_x=1.0, scale_z=1.0)
        return travel.copy(), report
    if precision and size != (config["width"], config["height"]):
        raise ValueError("Calibration image size differs from the take.")
    n = len(travel)
    if any(
        v.shape != s or not np.isfinite(v).all()
        for v, s in ((camera, (n, 3)), (down, (n, 3)), (valid, (n,)), (k, (3, 3)))
    ):
        raise ValueError("Invalid depth evidence.")
    valid = valid & (camera[:, 2] > 0.1)
    if not valid.any() or min(k[0, 0], k[1, 1]) <= 0:
        if precision:
            raise ValueError("No valid camera observations.")
        report.update(method="support_only", scale_x=1.0, scale_z=1.0)
        return travel.copy(), report
    normal = np.median(down[valid], axis=0)
    if np.linalg.norm(normal) < 0.5:
        raise ValueError("Invalid camera orientation.")
    normal /= np.linalg.norm(normal)
    factor = 1.0
    try:
        if keypoints is None or contacts is None:
            raise ValueError("Missing foot observations.")
        samples = _plane_samples(
            keypoints, contacts, camera, rest, pose, travel, valid, k, size
        )
        normal, h, error = _fit_plane(samples, normal)
        report.update(
            floor_samples=len(samples),
            floor_normal=normal.tolist(),
            camera_height_m=h,
            floor_mad_m=error,
            method="ground_and_motion",
        )
    except ValueError as exc:
        if precision:
            raise
        report.update(method="camera_and_motion", floor_warning=str(exc))
    if precision:
        reference = _ruler(config, k, normal, h)
        ruler_scale = config["distance_m"] / max(reference, 1e-8)
        height_scale = config["height_m"] / stature
        if not 0.45 < ruler_scale / height_scale < 2.2:
            raise ValueError(
                "Floor distance and height disagree. Check metres, camera and floor points."
            )
        # One segment is not a camera calibration. Weight the reference less
        # on noisy floors; keep both independent size constraints in the fit.
        weight = float(np.clip(0.8 - 1.6 * error / max(h, 0.05), 0.35, 0.8))
        factor = float(
            np.exp(weight * np.log(ruler_scale) + (1 - weight) * np.log(height_scale))
        )
        report.update(
            reference_estimate_m=reference,
            height_scale=height_scale,
            ruler_scale=ruler_scale,
            ruler_weight=weight,
        )
    gain = _camera_gain(travel, camera, normal, valid, fps)
    scale = [factor, factor * gain]
    result = _scale_travel(travel, scale, fps)
    if precision:
        lateral = _lateral_correction(travel, camera, valid, fps)
        result[:, 0] += factor * lateral
        report["lateral_correction_m"] = float(factor * lateral[-1])
    elif report["method"] == "ground_and_motion":
        lateral = _auto_steps(travel, camera, valid, fps, keypoints, contacts, k, size, stature)
        if np.any(lateral):
            result[:, 0] += lateral
            report["lateral_correction_m"] = float(lateral[-1])
            report["lateral_peak_m"] = float(np.max(np.abs(lateral)))
    report.update(
        scale_x=scale[0],
        scale_z=scale[1],
        camera_gain=gain,
        before_z_m=float(travel[-1, 2] - travel[0, 2]),
        after_z_m=float(result[-1, 2] - result[0, 2]),
    )
    if not np.isfinite(result).all():
        raise ValueError("Non-finite ground motion.")
    return result, report


def preserve_support(pose, previous, travel, rest, contacts, visible, fps):
    """Cancel calibration-induced motion relative to each planted pivot."""
    from scipy.ndimage import gaussian_filter1d

    from .fusion_support import _ik, _legs, _runs

    if contacts is None or not visible.any() or np.array_equal(previous, travel):
        return pose
    delta = (travel - previous).astype(float)
    joints, world = _legs(pose, travel, rest)
    output = pose.copy()
    confidence = contacts.reshape(-1, 2, 2).max(2)
    for side in range(2):
        active = (confidence[:, side] > 0.55) & visible
        correction = np.zeros_like(delta)
        for start, end in _runs(active):
            if end - start < max(2, round(fps * 0.09)):
                continue
            local = delta[start:end]
            shift = np.median(local, axis=0) - local
            # Bound how much a single leg can absorb before it changes the gait.
            magnitude = np.linalg.norm(shift, axis=1, keepdims=True)
            correction[start:end] = shift * np.minimum(
                1, 0.065 / np.maximum(magnitude, 1e-8)
            )
        correction = gaussian_filter1d(
            correction, max(0.4, fps * 0.026), axis=0, mode="nearest"
        )
        correction[~visible | (confidence.max(1) < 0.35)] = 0
        _ik(output, joints, world, side, correction)
    return output
