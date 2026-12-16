"""Post-process Fusion 4 Easy retargets in take space before Blender baking."""

import itertools
import json

import numpy as np
from scipy.ndimage import gaussian_filter1d as smooth
from scipy.spatial.transform import Rotation as R

from .file_paths import io_path


def curls(fr, fps, edits):
    both = []
    for hand, start in [(20, 22), (21, 37)]:
        m = (
            fr[
                :,
                [
                    parent
                    for j in range(start, start + 15, 3)
                    for parent in (hand, j, j + 1)
                ],
                :3,
                :3,
            ].transpose(0, 1, 3, 2)
            @ fr[:, start : start + 15, :3, :3]
        )
        rv = np.rad2deg(
            R.from_matrix(m.reshape(-1, 3, 3)).as_rotvec().reshape(-1, 5, 3, 3)
        )
        bend = rv[:, 1:, :, 2] * (-1 if hand == 20 else 1)
        val = np.clip(bend.sum(2) / 175, 0, 1)
        val = smooth(
            0.38 * val + 0.62 * np.median(val, axis=1, keepdims=True),
            fps * 0.05,
            axis=0,
        )
        if edits.get("hands"):
            guide = np.interp(np.arange(len(fr)), *zip(*edits["hands"][hand - 20]))
            gain = np.interp(np.arange(len(fr)), *edits["gain"])
            val = val * gain[:, None] + guide[:, None] * (1 - gain[:, None])
        val += np.array([-0.018, 0, 0.03, 0.065])
        q = np.zeros((len(fr), 5, 3))
        q[:, 1:] = np.array([5, 6, 3]) + val[:, :, None] * [47, 60, 37]
        q[:, 0] = np.array([16, 12, 6]) + val.mean(1)[:, None] * [26, 29, 25]
        both.append(q)
    return np.stack(both, axis=1)


def automatic(a, fps):
    x = a["points"]
    leg = norm(a["rest"][1] - a["rest"][4]) + norm(a["rest"][4] - a["rest"][7])
    holds = [[], []]
    for s in range(2):
        foot = x[:, [7 + s, 10 + s]]
        excess = (foot[:, :, 1] - np.percentile(foot[:, :, 1], 8, axis=0)).max(1) - 0.055 * leg
        speed = norm(np.diff(foot, axis=0)).max(1) * fps
        slow = speed < 0.32 * leg
        valid = excess < 0.
        mask = slow & valid[1:] & valid[:-1]
        edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
        minimum = max(2, round(.09 * fps))
        for i, t in edges.reshape(-1, 2):
            # A contact one frame short can survive sub-millimetre jitter
            # only if it has a distinctly lower, stationary core. A single
            # near-floor observation cannot start a hold.
            if t - i < minimum - 1:
                continue
            short = t - i == minimum - 1
            if short and (excess[i:t+1].max() > -.00065
                          or speed[i:t].max() >= .22 * leg):
                continue
            if norm(foot[i : t + 1] - foot[i]).max() >= 0.09 * leg:
                continue
            if short or t - i >= max(3, round(.16 * fps)):
                band = min(.00065 if short else .00075, .001 * leg)
                rate = (.22 if short else .18) * leg
                left, right = i, t
                if (i > 0 and 0 <= excess[i-1] < band and excess[i] < -2 * band
                        and speed[i-1] < rate and (i < 2 or not valid[i-2])):
                    left -= 1
                if (t + 1 < len(foot) and 0 <= excess[t+1] < band and excess[t] < -2 * band
                        and speed[t] < rate and (t+2 == len(foot) or not valid[t+2])):
                    right += 1
                if norm(foot[left : right + 1] - foot[left]).max() < 0.09 * leg:
                    i, t = left, right
            # Release before a confirmed push-off. Keep at least the minimum
            # support duration and never split an existing hold.
            if (minimum + 1 < t - i < max(3, round(.16 * fps)) and t < len(speed)
                    and speed[t-2] < .21 * leg
                    and speed[t-1] >= .30 * leg and speed[t] > .56 * leg
                    and excess[t-1] < excess[t] < excess[t+1]):
                t -= 1
            if t - i >= minimum:
                holds[s].append((int(i), int(t)))
    return holds


def norm(x):
    return np.linalg.norm(x, axis=-1)


def unit(x):
    return x / np.maximum(norm(x)[..., None], 1e-10)


def swing(a, b):
    axis = np.cross(a, b)
    return R.from_rotvec(
        unit(axis) * np.arctan2(norm(axis), (a * b).sum(1))[:, None]
    ).as_matrix()


def foot_context(a, landmarks, holds, fps, height, manual=False):
    """Infer signed roll from ankle, knee, two toes and heel in image space."""
    x = a["points"]
    leg = norm(a["rest"][1] - a["rest"][4]) + norm(a["rest"][4] - a["rest"][7])
    angles = np.zeros((len(x), 2))
    for side in range(2):
        kp = landmarks[:, side]
        knee, ankle, big, little, heel = kp.transpose(1, 0, 2)
        toes = (big + little) * 0.5
        valid = (
            (kp[:, :, 2].min(1) > 0.42)
            & (kp[:, :, 1].max(1) < height - 2)
            & (kp[:, :, 1].min(1) > 1)
        )
        separation = norm(landmarks[:, 0, 1, :2] - landmarks[:, 1, 1, :2])
        size = np.maximum(norm(knee[:, :2] - ankle[:, :2]), height * 0.055)
        valid &= separation > size * 0.21
        # Treat brief loss as support only with low height, small displacement
        # and a stationary foot immediately before and after the gap.
        foot = x[:, side + 7]
        low = foot[:, 1] < np.percentile(foot[:, 1], 8) + leg * 0.075
        pinned = np.zeros(len(x), bool)
        for i, t in holds[side]:
            pinned[i : t + 1] = True
        if not manual:
            for i, t in np.flatnonzero(np.diff(np.r_[False, ~valid, False])).reshape(
                -1, 2
            ):
                if not i or t >= len(x) or t - i > fps * 0.42:
                    continue
                if not pinned[i - 1] or not pinned[t] or not low[i:t].all():
                    continue
                if (
                    norm(foot[t] - foot[i - 1]) > 0.07 * leg
                    or norm(foot[i:t] - foot[i - 1]).max() > 0.14 * leg
                ):
                    continue
                if np.ptp(x[i - 1 : t + 1, 0, 1]) > 0.13 * leg:
                    continue
                pinned[i:t] = True
            holds[side] = [
                (int(i), int(t - 1))
                for i, t in np.flatnonzero(
                    np.diff(np.r_[False, pinned, False])
                ).reshape(-1, 2)
            ]
        if (pinned & valid).sum() < 4:
            continue
        rel = (toes[:, 1] - heel[:, 1]) / size
        baseline = np.clip(np.median(rel[pinned & valid]), -0.04, 0.09)
        signal = rel - baseline
        signed = np.sign(signal) * np.maximum(abs(signal) - 0.055, 0)
        # Positive rotation around the transverse axis lifts the heel.
        roll = np.where(valid, np.clip(signed * 1.65, -0.43, 0.55), 0.0)
        angles[:, side] = smooth(roll, max(0.6, 0.032 * fps)) * valid
    return angles


def solve(a, holds, fps, geometry=None, angles=None):
    w = a["world"]
    x = a["points"]
    n = len(x)
    h = norm(a["rest"][1] - a["rest"][4]) + norm(a["rest"][4] - a["rest"][7])
    ramp = max(1, round(0.12 * fps))
    original = w.copy()
    shift = np.zeros((n, 2, 3))
    weights = np.zeros((n, 2))
    for side, intervals in enumerate(holds):
        k = 7 + side
        for i, t in intervals:
            ids = np.arange(max(0, i - ramp + 1), min(n, t + ramp))
            fade = np.clip(1 - np.maximum(i - ids, ids - t) / ramp, 0, 1)
            ok = fade > weights[ids, side]
            ids = ids[ok]
            fade = fade[ok]
            anchor = np.median(x[i : t + 1, k], 0)
            delta = anchor - x[ids, k]
            # Hold the ankle and toe together. Ease on the swing frames only.
            for joint in (k, k + 3):
                ref = R.from_matrix(original[i : t + 1, joint]).mean()
                rot = R.from_matrix(original[ids, joint])
                w[ids, joint] = (
                    R.from_rotvec((ref * rot.inv()).as_rotvec() * fade[:, None]) * rot
                ).as_matrix()
            shift[ids, side] = (
                delta * np.minimum(1, 0.17 * h / np.maximum(norm(delta), 1e-9))[:, None]
            )
            weights[ids, side] = fade
    # Blend in world space across competing locks, including adjacent holds
    # without a swing frame. Limit the filter to the contact neighbourhood.
    feet = x[:, 7:9]
    goal = feet + shift * weights[:, :, None]
    sigma = max(0.75, 0.045 * fps)
    envelope = np.clip(3 * smooth(weights, 2 * sigma, axis=0), 0, 1)
    blurred = smooth(goal, sigma, axis=0, truncate=2.0)
    for side, intervals in enumerate(holds):
        for i, t in intervals:
            # Keep the support centre exact, allow one edge frame to ease.
            blurred[i : t + 1, side] = goal[i : t + 1, side]
        for (_, t), (i, _) in itertools.pairwise(intervals):
            if i - t > round(0.28 * fps) or t < 1 or i + 1 >= n:
                continue
            u = np.linspace(0, 1, i - t + 3)[:, None]
            blend = u * u * (3 - 2 * u)
            blurred[t - 1 : i + 2, side] = goal[t, side] + blend * (
                goal[i, side] - goal[t, side]
            )
            envelope[t - 1 : i + 2, side] = 1
    goal[:, :, [0, 2]] += ((blurred - goal) * envelope[:, :, None])[:, :, [0, 2]]
    if geometry is not None:
        from .solver import skin

        for side in range(2):
            ankle = 7 + side
            vertices = geometry[f"foot_v{side}"]
            influence = geometry[f"foot_w{side}"]
            # Preserve the measured take floor for translated recordings.
            old = skin(dict(a, world=original), vertices, influence)[:, :, 1].min(1)
            floor = np.percentile(old, 3)
            if abs(floor) < 0.04 * h:
                floor = 0.0
            ref = w[:, ankle]
            yaw = np.arctan2(ref[:, 0, 2] - ref[:, 2, 0], ref[:, 0, 0] + ref[:, 2, 2])
            flat = R.from_rotvec(yaw[:, None] * [0, 1, 0])
            strength = smooth(weights[:, side], sigma * 0.78, mode="nearest")
            strength = np.minimum(1, strength * 1.14)
            # Preserve the foot roll on lifts and high toe stands.
            for j in (ankle, ankle + 3):
                rot = R.from_matrix(w[:, j])
                diff = (flat * rot.inv()).as_rotvec()
                rv = diff * strength[:, None]
                rotation = R.from_rotvec(rv) * rot
                matrices = smooth(rotation.as_matrix(), sigma, axis=0, truncate=2)
                blend = envelope[:, side, None, None]
                w[:, j] = R.from_matrix(
                    rotation.as_matrix() * (1 - blend) + matrices * blend
                ).as_matrix()
                for i, t in holds[side]:
                    w[i : t + 1, j] = flat[i : t + 1].as_matrix()
                for (_, t), (i, _) in zip(holds[side], holds[side][1:]):
                    if i - t > round(0.28 * fps) or t < 1 or i + 1 >= n:
                        continue
                    u = np.linspace(0, 1, i - t + 3)[:, None]
                    angle = (flat[i] * flat[t].inv()).as_rotvec()
                    w[t - 1 : i + 2, j] = (
                        R.from_rotvec(u * u * (3 - 2 * u) * angle) * flat[t]
                    ).as_matrix()
            if angles is not None:
                # Rotate about the supported end of the shoe. Flex the toe
                # joint on heel rise to keep the forefoot in contact.
                forward = a["rest"][ankle + 3] - a["rest"][ankle]
                axis = unit(np.cross([0.0, 1.0, 0.0], forward))
                roll = angles[:, side] * strength
                before = w[:, ankle].copy()
                w[:, ankle] = before @ R.from_rotvec(roll[:, None] * axis).as_matrix()
                toe_roll = np.where(roll > 0, roll * 0.22, roll)
                w[:, ankle + 3] = (
                    w[:, ankle + 3]
                    @ R.from_rotvec(toe_roll[:, None] * axis).as_matrix()
                )
                pivots = np.array(
                    [
                        vertices[geometry[f"{part}{side}"]].mean(0)
                        for part in ("heel", "toe")
                    ]
                )
                pivot = pivots[(roll > 0).astype(int)] - a["rest"][ankle]
                compensation = ((before - w[:, ankle]) @ pivot[:, :, None])[:, :, 0]
                goal[:, side, :] += compensation * [1, 0, 1]
            sample = x.copy()
            sample[:, ankle] = goal[:, side]
            sample[:, ankle + 3] = goal[:, side] + w[:, ankle] @ (
                a["rest"][ankle + 3] - a["rest"][ankle]
            )
            y = skin(dict(a, points=sample), vertices, influence)[:, :, 1].min(1)
            clearance = np.maximum(old - floor, 0) * (1 - weights[:, side])
            goal[:, side, 1] += np.clip(floor + clearance - y, -0.16 * h, 0.16 * h)
    shift = goal - feet
    root = smooth(
        (shift * weights[:, :, None]).sum(1) / np.maximum(1, weights.sum(1))[:, None],
        sigma,
        axis=0,
    )

    # Lower pelvis only if required by reach.
    for side in range(2):
        line = x[:, 7 + side] - x[:, 1 + side]
        goal = line + (shift[:, side] - root)
        length = norm(x[:, 4 + side] - x[:, 1 + side]) + norm(
            x[:, 7 + side] - x[:, 4 + side]
        )
        # Exact vertical reach for the proposed horizontal displacement.
        reach = np.sqrt(
            np.maximum(0, (length - 2e-5) ** 2 - goal[:, 0] ** 2 - goal[:, 2] ** 2)
        )
        lower = np.clip(-goal[:, 1] - reach, 0, 0.06 * h)
        root[:, 1] -= lower
    root[:, 1] = np.minimum(root[:, 1], smooth(root[:, 1], 0.75))
    for side in range(2):
        hip, knee, ankle = 1 + side, 4 + side, 7 + side
        u = x[:, knee] - x[:, hip]
        v = x[:, ankle] - x[:, knee]
        line = u + v
        delta = shift[:, side] - root
        target = line + delta
        axis = unit(target)
        l1, l2 = norm(u), norm(v)
        length = np.clip(norm(target), abs(l1 - l2) + 1e-5, l1 + l2 - 1e-5)
        along = (l1 * l1 - l2 * l2 + length * length) / (2 * length)
        normal = unit(u - unit(line) * (u * unit(line)).sum(1)[:, None])
        normal = (swing(line, target) @ normal[:, :, None])[:, :, 0]
        newu = (
            axis * along[:, None]
            + normal * np.sqrt(np.maximum(l1 * l1 - along * along, 0))[:, None]
        )
        newv = axis * length[:, None] - newu
        for k, o, new in [(hip, u, newu), (knee, v, newv)]:
            w[:, k] = swing(o, new) @ w[:, k]
    a["root"] += root
    for j, parent in enumerate(
        [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
    ):
        if not j:
            x[:, 0] = a["root"]
        else:
            x[:, j] = x[:, parent] + w[:, parent] @ (a["rest"][j] - a["rest"][parent])
        a["local"][:, j] = (
            w[:, j] if not j else w[:, parent].transpose(0, 2, 1) @ w[:, j]
        )
    return a


def polish(project, folder, kind, receipt, result):
    from .source import stamp

    meta = project / "rgb_fusion.json"
    if kind != "mixamo" or not meta.is_file() or result not in ("initial", "corrected_initial"):
        return
    record = json.loads(meta.read_text(encoding="utf8"))
    if record.get("version") not in (5, 6, 7, 8):
        return
    if result == "corrected_initial" and record["version"] != 8:
        return
    rig = json.loads((folder / "mixamo-rig.json").read_text(encoding="utf8"))
    if "easy_fingers" not in rig["semantic"]:
        return
    edits = {}
    path = project / "fusion_polish.json"
    if path.is_file():
        receipt["source_stats"].update(stamp([path]))
        edits = json.loads(path.read_text(encoding="utf8"))
        if edits["timing"] != record["timing"]:
            raise ValueError("Fusion polish timing mismatch")
    # A corrected take already contains the user's contact and wrist choices.
    # Retarget its finger rotations, without solving the body a second time.
    if result == "initial":
        _support(project, folder, receipt, record, edits, rig.get("preset_profile"))
    fps = receipt["fps"]
    if record["version"] == 8:
        receipt["fusion_target"] = {"result": result}
        receipt["source_stats"].update(stamp([meta]))
        if result == "initial":
            # Hand clearance also applies to rigs with no articulated fingers.
            (folder / "fusion-target.json").write_text(
                json.dumps({"version": record["version"]}), encoding="utf-8"
            )
    entry = json.loads((folder / "sources.json").read_text(encoding="utf8"))[0]
    info = entry["info"]
    if len(info["names"]) == 52 and rig["semantic"]["easy_fingers"]:
        from pathlib import Path

        fr = np.load(
            io_path(Path(entry["folder"]) / info["frames_file"]), mmap_mode="r"
        )
        angles = curls(fr, fps, edits)
        if record["version"] == 8:
            from .fusion_grasp import refine_grasp

            source = project / "rgb_fusion.npz"
            receipt["source_stats"].update(stamp([source]))
            with np.load(io_path(source), allow_pickle=False) as observations:
                angles, grasp = refine_grasp(
                    angles, fps, hands=observations.get("hands"),
                    boxes=observations.get("boxes"), edits=edits,
                    profile=rig.get("preset_profile"),
                )
            stance = folder / "motion-mixamo-stance.npz"
            if result == "initial" and stance.is_file():
                from .fusion_floor import support_curls

                with np.load(io_path(stance)) as pose:
                    angles = support_curls(angles, pose["points"], fps, grasp)
            receipt["fusion_grasp"] = {k: v for k, v in grasp.items() if k != "thumb_spread"}
            Path(io_path(folder / "fusion-grasp.json")).write_text(
                json.dumps(grasp, allow_nan=False), encoding="utf-8"
            )
        np.save(io_path(folder / "fusion-curls.npy"), angles)


def _support(project, folder, receipt, record, edits, profile=None):
    from .source import stamp

    stance = io_path(folder / "motion-mixamo-stance.npz")
    with np.load(stance) as data:
        a = dict(data)
    fps = receipt["fps"]
    holds = edits.get("holds")
    if holds is None:
        holds = automatic(a, fps)
    if len(holds) != 2 or any(
        not 0 <= i <= t < len(a["points"]) for intervals in holds for i, t in intervals
    ):
        raise ValueError("Invalid Fusion foot contacts")
    angles = None
    evidence = project / "fusion_feet.npy"
    if evidence.is_file():
        receipt["source_stats"].update(stamp([evidence]))
        kp = np.load(io_path(evidence))
        if kp.shape == (len(a["points"]), 2, 5, 3) and np.isfinite(kp).all():
            angles = foot_context(
                a, kp, holds, fps, record["timing"]["height"], "holds" in edits
            )
    landing = {}
    automatic_landing = record["version"] == 8 and not edits and profile in ("ue4", "ue5", "mixamo", None)
    if any(holds) or automatic_landing:
        with np.load(io_path(folder / "mixamo-contact-geometry.npz")) as geometry:
            if any(holds):
                solve(a, holds, fps, geometry, angles)
            if automatic_landing:
                landing = _settle_landing(project, a, geometry, fps, profile)
    if any(holds) or landing:
        if not np.isfinite(a["points"]).all():
            raise ValueError("Invalid Fusion pose")
        np.savez(stance, **a)
    receipt["fusion_support"] = {"holds": holds, "manual": bool(edits)}
    if landing:
        receipt["fusion_support"]["landing"] = landing


def _landing_phases(x, rest, fps, contacts, intervals):
    """Yield only completed flights with bilateral support in a deep squat."""
    if (not intervals or not 15 <= fps <= 240 or contacts.shape != (len(x), 4)
            or not np.isfinite(contacts).all()):
        return
    leg = np.linalg.norm(rest[1] - rest[4]) + np.linalg.norm(rest[4] - rest[7])
    if not 0.45 <= leg <= 1.4:
        return
    # A toe or a heel suffices. Require a sustained bilateral confirmation
    # during compression, since a shoe partly leaves the image on some landings.
    planted = contacts.reshape(-1, 2, 2).max(2) >= 0.60
    ramp = max(2, round(0.10 * fps))
    for j, jump in enumerate(intervals):
        start, end = jump["start"], jump["end"]
        stop = intervals[j + 1]["start"] if j + 1 < len(intervals) else len(x)
        stop = min(stop, end + round(0.70 * fps))
        if not (0 <= start < end < stop <= len(x)) or stop - end < 3 * ramp:
            continue
        if not 0.25 * fps <= end - start <= 1.5 * fps:
            continue
        # The pelvis must compress into a deep squat and start recovering.
        height = x[end:stop, 0, 1] / leg
        bottom = int(np.argmin(height))
        if (bottom < 1 or bottom > 0.38 * fps or height[bottom] > 0.63
                or height[0] - height[bottom] < 0.20
                or height[-1] - height[bottom] < 0.18):
            continue
        hits = planted[end:stop]
        edges = np.flatnonzero(np.diff(np.r_[False, hits.all(1), False]))
        spans = [(i, t) for i, t in edges.reshape(-1, 2)
                 if t - i >= ramp and i <= bottom + ramp and t >= bottom]
        if not spans:
            continue
        _, release = spans[0]
        if not hits[max(0, bottom - 1):release].any(1).all():
            continue
        yield end, bottom, release, hits, ramp, leg


def _landing_offsets(a, geometry, fps, contacts, intervals):
    """Return vertical downshift. The supplied stance and source remain untouched."""
    from .solver import skin

    x = a["points"]
    correction = np.zeros(len(x), dtype=float)
    for end, bottom, release, _, ramp, leg in _landing_phases(
            x, a["rest"], fps, contacts, intervals):
        pts = x[end:end + release]
        if (pts[:, 4:6, 1].min() < 0.20 * leg
                or pts[:, 20:22, 1].min() < 0.33 * leg
                or pts[:, 15, 1].min() < 0.64 * leg):
            continue
        # Do not pull a step or another takeoff to the floor.
        stance = pts[:, 7, (0, 2)] - pts[:, 8, (0, 2)]
        if np.max(np.linalg.norm(stance - np.median(stance, axis=0), axis=1)) > 0.15 * leg:
            continue
        seg = dict(a, points=pts, world=a["world"][end:end + release])
        soles = np.column_stack([
            skin(seg, geometry[f"foot_v{s}"], geometry[f"foot_w{s}"])[:, :, 1].min(1)
            for s in (0, 1)])
        gap = soles.min(1)
        strike = int(np.argmin(gap[:ramp + 1]))
        if (gap[strike] > 0.045 * leg or strike >= bottom
                or soles[strike:].max() > 0.13 * leg
                or gap[strike:].max() > 0.085 * leg
                or np.median(gap[max(strike, bottom - 1):bottom + ramp]) < 0.023 * leg):
            continue
        # Use the lower *skinned* sole. Protect roll and asymmetric loading:
        # never flatten a shoe or twist a joint to force both feet onto the floor.
        frame = np.arange(release)
        u = np.clip(np.minimum(frame - strike, release - frame) / ramp, 0, 1)
        space = np.maximum(gap - 0.0015, 0.0)
        target = space * (u * u * (3 - 2 * u))
        down = np.minimum(space, smooth(target, max(0.6, fps * 0.024),
                                                   mode="constant"))
        down[:strike + 1] = 0.0
        if np.max(np.abs(np.diff(np.r_[0., down, 0.]))) * fps > 0.95 * leg:
            continue
        correction[end:end + release] = down
    return correction


def _lower_sole(a, side, frames, drop, fps, leg, geometry, raise_sole=False):
    """Choose the closest knee on the two-bone arc. The shoe retains its world orientation."""
    from .solver import skin

    x, w = a["points"], a["world"]
    hip, knee, ankle, toe = (i + side for i in (1, 4, 7, 10))
    p = x[frames]
    u = p[:, knee] - p[:, hip]
    v = p[:, ankle] - p[:, knee]
    l1, l2 = norm(u), norm(v)
    line = u + v
    reach = np.sqrt(np.maximum(0., (.998 * (l1 + l2)) ** 2 - (line[:, (0, 2)] ** 2).sum(1)))
    space = drop.copy() if raise_sole else np.minimum(drop, np.maximum(0., reach + line[:, 1]))
    # Bound speed even if the free leg is almost straight in a neighbouring frame.
    space[[0, -1]] = 0.
    speed = min(.72, .90*leg) / fps
    for series in (space, space[::-1]):
        for i in range(1, len(series)):
            series[i] = min(series[i], series[i-1] + speed)
    if space.max() < (.00001 if raise_sole else .002):
        return np.zeros_like(drop)
    if raise_sole:
        space *= -1.
    target = line.copy()
    target[:, 1] -= space
    axis = unit(target)
    length = norm(target)
    along = (l1*l1 - l2*l2 + length*length) / (2 * np.maximum(length, 1.e-6))
    radial = u - axis * (u * axis).sum(1)[:, None]
    newu = axis * along[:, None] + unit(radial) * np.sqrt(np.maximum(0., l1*l1-along*along))[:, None]
    newv = target - newu
    active = np.abs(space) > 0.
    ids = frames[active]
    drift = np.where(active[:,None], newu-u, 0.)
    if (length[active].min() < .16*leg or norm(radial[active]).min() < .02*leg
            or norm(drift).max() > .085*leg or norm(np.diff(drift, axis=0)).max()*fps > 1.0*leg):
        return np.zeros_like(drop)
    moved = p.copy()
    moved[:, knee] += drift
    moved[:, (ankle, toe), 1] -= space[:, None]
    rotations = w[frames].copy()
    for joint, old, new in ((hip, u, newu), (knee, v, newv)):
        rot = swing(old[active], new[active])
        rv = np.zeros_like(u)
        rv[active] = R.from_matrix(rot).as_rotvec()
        if (norm(rv).max() > np.deg2rad(10.)
                or norm(np.diff(rv, axis=0)).max()*fps > np.deg2rad(95.)):
            return np.zeros_like(drop)
        rotations[active, joint] = rot @ rotations[active, joint]
    # Check the measured surface, not just the ankle, before committing.
    check = skin(dict(a, points=moved, world=rotations), geometry[f"foot_v{side}"],
                 geometry[f"foot_w{side}"])[:, :, 1].min(1)
    if not np.isfinite(check).all() or check[active].min() < -.0002:
        return np.zeros_like(drop)
    for joint in (knee, ankle, toe):
        x[ids, joint] = moved[active, joint]
    for joint in (hip, knee):
        w[ids, joint] = rotations[active, joint]
    for joint, parent in ((hip, 0), (knee, hip), (ankle, knee)):
        a["local"][ids, joint] = w[ids, parent].transpose(0, 2, 1) @ w[ids, joint]
    return np.abs(space)


def _subframe_heights(a, geometry, frames, steps=4):
    """Match Blender's normalized linear quaternion interpolation in local space."""
    from .solver import skin
    x = a["points"][frames]
    rest = a["rest"]
    joints = (0, 1, 2, 4, 5, 7, 8, 10, 11)
    parent = (-1, 0, 0, 1, 2, 4, 5, 7, 8)
    q = R.from_matrix(a["local"][frames][:, joints].reshape(-1, 3, 3)).as_quat()
    q = q.reshape(len(frames), len(joints), 4)
    q1 = np.where((q[1:] * q[:-1]).sum(2, keepdims=True) < 0., -q[1:], q[1:])
    u = np.arange(1, steps, dtype=float)[None, :, None, None] / steps
    q_interp = (1.-u) * q[:-1, None] + u * q1[:, None]
    local = R.from_quat(q_interp.reshape(-1, 4)).as_matrix().reshape(-1, len(joints), 3, 3)
    p = np.zeros((len(local), 22, 3))
    w = np.zeros((len(local), 22, 3, 3))
    p[:, 0] = ((1.-u[:, :, 0]) * x[:-1, None, 0] + u[:, :, 0] * x[1:, None, 0]).reshape(-1, 3)
    w[:, 0] = local[:, 0]
    for k in range(1, len(joints)):
        j, par = joints[k], parent[k]
        p[:, j] = p[:, par] + w[:, par] @ (rest[j] - rest[par])
        w[:, j] = w[:, par] @ local[:, k]
    pose = dict(a, points=p, world=w)
    heights = np.column_stack([
        skin(pose, geometry[f"foot_v{s}"], geometry[f"foot_w{s}"])[:, :, 1].min(1)
        for s in (0, 1)])
    return heights.reshape(len(frames)-1, steps-1, 2)


def _subframe_guard(a, geometry, frames, fps, leg, steps=8):
    """Raise only adjacent support keys where interpolation dips below the floor."""
    parts = _subframe_heights(a, geometry, frames, steps)
    minimum = parts.min(1)
    needed = np.where((minimum < -.000002) & (minimum > -.0018), .00008 - minimum, 0.)
    lift = np.zeros((len(frames), 2))
    lift[:-1] = needed
    lift[1:] = np.maximum(lift[1:], needed)
    for side in range(2):
        if lift[:, side].any():
            lift[:, side] = _lower_sole(a, side, frames, lift[:, side], fps, leg, geometry,
                                        raise_sole=True)
    return lift


def _settle_soles(a, geometry, fps, contacts, intervals, down=None):
    """Close small residual sole gaps during a confirmed two-foot landing."""
    from .solver import skin

    x, rest = a["points"], a["rest"]
    change = np.zeros((len(x), 2))
    for end, bottom, release, hits, ramp, leg in _landing_phases(x, rest, fps, contacts, intervals):
        frames = np.arange(end, end+release+1)
        if frames[-1] >= len(x):
            continue
        p = x[frames]
        if (p[:, 4:6, 1].min() < .20*leg or p[:, 15, 1].min() < .50*leg
                or p[:, 20:22, 1].max(1).min() < .20*leg):
            continue
        # Reject striding, leg crossing and translation of both feet during a step.
        sep = p[:, 7, (0, 2)] - p[:, 8, (0, 2)]
        if (norm(sep - np.median(sep, axis=0)).max() > .20*leg
                or norm(sep).min() < .10*leg):
            continue
        pose = dict(a, points=p, world=a["world"][frames])
        sole = np.column_stack([
            skin(pose, geometry[f"foot_v{s}"], geometry[f"foot_w{s}"])[:, :, 1].min(1)
            for s in (0, 1)])
        if (sole[:ramp+1].min() > .045*leg or sole[1:release].max() > .095*leg
                or sole[1:release].min(1).max() > .055*leg):
            continue
        index = np.arange(len(frames))
        for side in range(2):
            # One quiet, low shoe can be hidden for a fraction of a second
            # while the other touches down. Never backfill an entire step.
            observed = np.flatnonzero(hits[:release, side])
            if not len(observed) or observed[0] > round(.18*fps):
                continue
            xz = p[:, 7+side, (0, 2)]
            support = xz[max(1, bottom-round(.05*fps)):release]
            if norm(support - np.median(support, axis=0)).max() > .15*leg:
                continue
            amount = np.maximum(sole[:, side] - .0015, 0.)
            u = np.clip(np.minimum(index, release-index) / max(2, round(.073*fps)), 0., 1.)
            target = amount * (u*u*(3.-2.*u))
            drop = np.minimum(amount, smooth(target, max(.6, fps*.022), mode="constant"))
            drop = np.minimum(drop, min(.042, .075*leg))
            if down is not None:
                budget = np.maximum(0., min(.085, .105 * leg) - down[frames])
                drop = np.minimum(drop, budget)
            change[frames, side] = _lower_sole(a, side, frames, drop, fps, leg, geometry)
        # The first and last samples stay fixed. Include the release key,
        # since the interpolated leg can undercut a flat planted shoe there.
        if change[frames].any() and frames[-1] + 1 < len(x):
            boundary = np.arange(frames[0], frames[-1] + 2)
            change[boundary] -= _subframe_guard(a, geometry, boundary, fps, leg)
    return change


def _settle_landing(project, a, geometry, fps, profile):
    """Only call on unedited Fusion 8 initial takes after stance and hold IK."""
    if profile not in ("ue4", "ue5", "mixamo", None):
        return {}
    if any((project / f"initial_{suffix}").exists()
           for suffix in ("contacts.npz", "correction.json")):
        return {}
    result = project / "flowhmr_results.pt"
    if not result.is_file():
        result = project / "hmr4d_results.pt"
    if not result.is_file():
        return {}
    import torch

    import pickle
    try:
        data = torch.load(io_path(result), map_location="cpu", weights_only=True)
    except (pickle.UnpicklingError, RuntimeError):
        # Do not retry legacy non-tensor source caches with unsafe unpickling.
        return {}
    intervals = data.get("fusion_flight", {}).get("intervals", [])
    if (not intervals or "foot_contacts" not in data
            or any(not isinstance(item, dict) or not isinstance(item.get("start"), int)
                   or not isinstance(item.get("end"), int) for item in intervals)):
        return {}
    if tuple(data["foot_contacts"].shape) != (1, len(a["points"]), 4):
        return {}
    contacts = data["foot_contacts"][0].numpy()
    # Keep the existing pelvis correction restricted to built-in profiles.
    # A custom rig may only use leg IK with verified per-foot skin weights.
    if profile is None:
        for side in range(2):
            weights = geometry.get(f"foot_w{side}")
            if (weights is None or weights.ndim != 2 or weights.shape[1] != 22
                    or not len(weights) or not np.isfinite(weights).all()
                    or not np.allclose(weights[:, [4+side, 7+side, 10+side]].sum(1), 1.)):
                return {}
        down = np.zeros(len(a["points"]))
    else:
        down = _landing_offsets(a, geometry, fps, contacts, intervals)
    if down.any():
        a["points"][:, :, 1] -= down[:, None]
        a["root"][:, 1] -= down
    feet = _settle_soles(a, geometry, fps, contacts, intervals, down)
    active = (down > 0.) | (feet != 0.).any(1)
    if not active.any():
        return {}
    bounds = np.flatnonzero(np.diff(np.r_[False, active, False]))
    return {"ranges": [[int(i), int(t - 1)] for i, t in bounds.reshape(-1, 2)],
            "maximum_m": float(down.max()), "sole_drop_m": feet.max(0).tolist()}


def verify_bake(folder, receipt):
    """Check a new Easy take before the worker publishes its completion record."""
    target = receipt.get("fusion_target")
    if target is None:
        return
    bake = json.loads((folder / "bake.json").read_text(encoding="utf-8"))
    keyed = set(bake["keyed_bones"])
    with np.load(io_path(folder / "mixamo-canonical.npz"), allow_pickle=False) as skeleton:
        expected = set(skeleton["names"].tolist())
    if (folder / "fusion-curls.npy").is_file():
        rig = json.loads((folder / "mixamo-rig.json").read_text(encoding="utf-8"))
        fingers = set(rig["semantic"]["easy_fingers"].values())
        expected.update(fingers)
        target["finger_bones"] = len(fingers)
    missing = expected - keyed
    if missing:
        raise ValueError("Missing animated bones / Пропущены кости анимации: " +
                         ", ".join(sorted(missing)))
    frames = np.load(io_path(folder / "preview-frames.npy"), mmap_mode="r", allow_pickle=False)
    if (frames.ndim != 4 or frames.shape[2:] != (4, 4) or frames.shape[1] < len(keyed) + 1
            or frames.shape[0] != receipt["frames"] or bake["frames"] != receipt["frames"]):
        raise ValueError("Incomplete animation / Анимация записана не полностью")
    for start in range(0, len(frames), 256):
        block = frames[start:start + 256]
        if not np.isfinite(block).all():
            raise ValueError("Invalid bone transform / Ошибка расчёта положения костей")
    target["checked_frames"] = len(frames)
    target["animated_bones"] = len(keyed)
