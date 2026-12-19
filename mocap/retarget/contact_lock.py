"""Contact targets in the take's Y-up world, before placement in the scene.

Persist only automatic switches and explicit overrides. Rebuild automatic
targets from each new character bake, never from an already corrected pose.
"""
from bisect import bisect_right

import numpy as np

from .file_paths import io_path
from .layer_weight import enabled, weighted_layers, weight_at

FEET = ('LeftFoot', 'RightFoot')
HANDS = ('LeftHand', 'RightHand')
ENDS = FEET + HANDS
IK = tuple(r+'IK' for r in ENDS)


def settings(fps, *, feet=True, grip=True):
    return dict(fps=float(fps), feet=feet, grip=grip, edits={})


def validate(config, frames):
    if (not isinstance(config, dict) or type(config.get('fps')) not in (int, float)
            or not 0 < config['fps'] <= 1000 or type(config.get('feet')) is not bool
            or type(config.get('grip')) is not bool or not isinstance(config.get('edits'), dict)):
        raise ValueError('Invalid contact settings.')
    keys = config.get('keys', {})
    if not isinstance(keys, dict):
        raise ValueError('Invalid contact keys.')
    for role, rows in keys.items():
        last = -1
        if role not in ENDS or not isinstance(rows, list):
            raise ValueError('Invalid contact key joint.')
        for row in rows:
            if (not isinstance(row, list) or len(row) != 2 or type(row[0]) is not int
                    or not last < row[0] < frames or row[1] not in ('pin', 'free', 'auto')):
                raise ValueError('Expected ordered contact keys in the take frame range.')
            last = row[0]
    for role, ranges in config['edits'].items():
        if role not in ENDS or not isinstance(ranges, list):
            raise ValueError('Invalid contact joint.')
        stop = 0
        for interval in ranges:
            if (not isinstance(interval, list) or len(interval) != 3
                    or any(type(f) is not int for f in interval[:2])
                    or not stop <= interval[0] < interval[1] <= frames):
                raise ValueError('Expected ordered, non-overlapping contact ranges.')
            _, stop, pose = interval
            if pose is not None:
                if (not isinstance(pose, list) or len(pose) != 12
                        or any(type(x) not in (float,int) or not -1e5 <= x <= 1e5 for x in pose)):
                    raise ValueError('Invalid contact pose.')
                basis = np.asarray(pose).reshape(3,4)[:, :3]
                if abs(np.linalg.det(basis)) < 1e-18:
                    raise ValueError('Singular contact orientation.')


def override(config, role, start, stop, mode, pose=None):
    """Replace only the selected half-open range, keeping both surrounding pieces."""
    if role not in ENDS or mode not in ('pin', 'free', 'auto') or not 0 <= start < stop:
        raise ValueError('Invalid contact interval.')
    edits = config['edits']
    result = []
    for a,b,target in edits.get(role, []):
        if a < start:
            result.append([a, min(start,b), target])
        if b > stop:
            result.append([max(stop,a), b, target])
    if mode != 'auto':
        value = np.asarray(pose, dtype=float)[:3, :4].reshape(12).tolist() if mode == 'pin' else None
        result.append([start, stop, value])
    edits[role] = sorted(result, key=lambda row: row[0])
    if not result:
        del edits[role]


def key(config, role, frame, frames, mode, pose=None):
    """Set a stepped contact key; materialize its range for existing solvers/readers."""
    if role not in ENDS or not 0 <= frame < frames or mode not in ('pin', 'free', 'auto'):
        raise ValueError('Invalid contact key.')
    channels = config.setdefault('keys', {})
    keys = dict(channels.get(role, ()))
    # Honor both the next explicit key and old interval boundaries.
    stop = min([frames, *(f for f in keys if f > frame),
                *(f for a,b,_ in config['edits'].get(role, ()) for f in (a,b) if f > frame)])
    override(config, role, frame, stop, mode, pose)
    keys[frame] = mode
    channels[role] = [[f, keys[f]] for f in sorted(keys)]


def released_since(config, role, frame):
    start = end = None
    for a, b, target in (config or {}).get('edits', {}).get(role, ()):
        if a > frame:
            break
        if target is not None:
            start = end = None
            continue
        if end != a:
            start = a
        end = b
        if a <= frame < b:
            return start
    return None


def release_end(config, role, frame):
    end = None
    for a,b,target in (config or {}).get('edits', {}).get(role, ()):
        if end is not None:
            if a != end or target is not None:
                break
            end = b
        elif a <= frame < b and target is None:
            end = b
        elif a > frame:
            break
    return end


def regripped_from(config, role, frame):
    returns = {f for f,mode in config.get('keys', {}).get(role, ()) if mode == 'auto' and f <= frame}
    for _,b,target in reversed(config.get('edits', {}).get(role, ())):
        if target is None and b in returns:
            return released_since(config,role,b-1)
    return None


def released(config, role, frame):
    return released_since(config, role, frame) is not None


def active(profile):
    if profile.get('prop'):
        return True
    from .pivot_layers import active_layer
    if any(active_layer(layer) for layer in weighted_layers(profile)):
        return True
    config = profile.get('contacts')
    return bool(config and (config['feet'] or config['grip'] or config['edits'])) or any(
        name in layer['keys'] for layer in weighted_layers(profile) if enabled(layer) for name in IK)


def frames_for(anchors):
    path = io_path(anchors['folder']/'preview-frames.npy')
    matrices = np.load(path, mmap_mode='r', allow_pickle=False)
    if matrices.shape != (anchors['frames'], len(anchors['names'])+1, 4, 4):
        raise ValueError('Contact reference and preview differ in size.')
    return matrices


def plan(anchors, config):
    """Reuse the immutable stance/grip analysis while dragging or scrubbing."""
    if not config:
        return {}
    fps = config['fps']
    cache = anchors.setdefault('_contacts', {})
    if cache.get('fps') != fps:
        cache.clear()
        cache['fps'] = fps
    # The editor replaces interval lists rather than editing them in place.
    stamp = (config['feet'], config['grip'], tuple(config['edits'].items()))
    if cache.get('stamp') == stamp:
        return cache['plan']
    tracks = {}
    for kind in ('feet','grip'):
        if not config[kind]:
            continue
        if kind not in cache:
            matrices = frames_for(anchors)
            if 'bend' not in cache:
                from .full_body_ik import prepare_poles
                cache['bend'] = prepare_poles(anchors, matrices, fps)
            if kind == 'feet':
                from .foot_lock import build, floor_info
                cache['floor'] = floor_info(anchors['folder'], matrices, anchors)
                cache[kind] = build(anchors['folder'], matrices, anchors, fps)
            else:
                from .grip_lock import build
                from .rod_bake import load_shaft
                shaft = load_shaft(anchors['folder'], anchors['frames'])
                cache['clearance'] = {}
                cache[kind] = build(anchors['folder'], matrices, anchors, fps, shaft=shaft,
                                    clearance=cache['clearance'])
                if shaft is not None:
                    from .grip_surface import prepare
                    from . import grip_opening
                    cache['surface'] = prepare(anchors['folder'], anchors, shaft, cache['clearance'])
                    cache['opening'] = grip_opening.prepare(anchors, matrices, cache, fps)
        tracks.update(cache[kind])
    for role, ranges in config['edits'].items():
        if role in tracks:
            p, r, w = tracks[role]
            positions, weights = p.copy(), w.copy()
            rotations = r.copy() if r is not None else None
        else:
            n = anchors['frames']
            positions, rotations, weights = np.zeros((n,3)), None, np.zeros(n)
        manual = np.zeros(anchors['frames'], bool)
        for start, stop, target in ranges:
            if target is None:
                weights[start:stop] = 0.
                continue
            if rotations is None:
                rotations = np.zeros((anchors['frames'],3,3))
            pose = np.asarray(target).reshape(3,4)
            positions[start:stop], rotations[start:stop] = pose[:,3], pose[:,:3]
            weights[start:stop] = 1.
            manual[start:stop] = True
        tracks[role] = positions, rotations, weights, manual
    cache.update(stamp=stamp, plan=tracks)
    return tracks


def automatic_foot(config, role, frame):
    return (role in FEET and config and config['feet']
            and not any(a <= frame < b for a,b,_ in config['edits'].get(role, ())))


def _walking(layer, frame=None):
    return (layer.get('gaits') and (enabled(layer) if frame is None else
                                   not layer['mute'] and weight_at(layer,frame)))


def _step_influence(config, role, frame):
    """Blend an explicit release into FK without applying the walk displacement twice."""
    if config:
        for a,b,pose in config['edits'].get(role, ()):
            if pose is None and a <= frame < b:
                edge = max(1., .16*config['fps'])
                t = min(1., (frame-a+1)/edge, (b-frame)/edge)
                return 1.-t*t*(3.-2.*t)
    return 1.


def _swing_edit(orientation, profile, role, frame, lift):
    """Keep local foot rotations editable in flight. Fade back to the sole on landing."""
    from .animation_layers import _deltas
    from .full_body_ik import _turn
    q = _deltas(profile, frame, {role}).get(role)
    if q is None:
        return orientation
    if q[0] < 0.:
        q = -q
    axis = q[1:]
    size = np.linalg.norm(axis)
    angle = 2.*np.arctan2(size, q[0])
    fade = min(1., lift/.035)
    return orientation @ _turn(axis*(angle*fade*fade*(3.-2.*fade)/max(size, 1.e-10)))


def gait_bands(plan, profile, frames):
    """Display actual stance intervals without mutating the cached base take."""
    moving = [l for l in weighted_layers(profile) if _walking(l)]
    if not moving:
        return plan
    result = dict(plan)
    for role in FEET:
        track = plan.get(role, (None, None, np.ones(frames)))
        weights = track[2].copy()
        for layer in moving:
            for f, _, y, _ in layer['keys'].get(role+'IK', ()):
                if y*weight_at(layer,f) > .01:
                    weights[f] = 0.
        if len(track) > 3:
            weights[track[3]] = 1.
        result[role] = (*track[:2], weights, *track[3:])
    return result


def protect_swing(frame, anchors, config, posed, goals, root_shift):
    """The upper body solve may lower the pelvis after FK floor protection.

    An unconstrained leg inherits only this translation. Check the resulting
    sole before adding a vertical correction, leaving lateral swing intact.
    """
    from .foot_lock import floor_lift
    if not config or not config['feet'] or root_shift[1] >= 0.:
        return False
    moved = posed.copy()
    moved[:-1, :3, 3] += root_shift
    changed = False
    for role in FEET:
        if role in goals or not automatic_foot(config, role, frame):
            continue
        lift = floor_lift(anchors['_contacts']['floor'], role, frame, moved)
        if lift:
            i = anchors['roles'][role]
            world = moved[i] @ anchors['bind'][i]
            world[1,3] += lift
            goals[role] = (world[:3,3], world[:3,:3], 1.)
            changed = True
    return changed


def grip_fingers(role, frame, anchors, config):
    """Keep author keys intact but let the fitted grasp own its fingers on contact."""
    if not config or not config['grip'] or not role.endswith(('1','2','3')):
        return False
    hand = next((name for name in HANDS if role.startswith(name)), None)
    if hand is None:
        return False
    plan(anchors, config)
    cache = anchors['_contacts']
    if hand not in cache.get('clearance', {}):
        return False
    if any(start <= frame < stop for start,stop,_ in config['edits'].get(hand,())):
        return False
    return bool(cache['grip'][hand][2][frame] > 0.)


def _step_pitch(frame, role, profile, support, forward, length):
    """Signed swing pitch, only inside an authored, single-foot transfer."""
    from .animation_layers import value
    channel = role+'IK'
    other = FEET[1-FEET.index(role)]+'IK'
    pitch = 0.
    stack = list(weighted_layers(profile))
    for source, layer in zip(stack, stack[1:]):
        lw, sw = weight_at(layer,frame),weight_at(source,frame)
        if _walking(layer,frame) and layer['keys'].get(channel):
            # The vertical velocity changes sign at toe-off / heel strike.
            # Keep the ankle level throughout support, even on a short step.
            before = np.asarray(value(layer, channel, frame-1))
            after = np.asarray(value(layer, channel, frame+1))
            change = after-before
            sign = np.clip((change @ forward)/2., -1., 1.)
            pitch += .48*sign*np.tanh(change[1]*profile['contacts']['fps']/170.)*lw
            continue
        if (not layer.get('dynamics') or layer['mute'] or not lw
                or source['mute'] or not sw or not source['keys'].get(channel)):
            continue
        correction = value(layer, channel, frame)
        if correction[1] <= 0.:
            continue
        # A staggered key on *any* joint splits the generated swing.
        start, stop = -1, len(support)
        for rows in source['keys'].values():
            j = bisect_right(rows, frame, key=lambda row: row[0])
            if j:
                start = max(start, rows[j-1][0])
            if j < len(rows):
                stop = min(stop, rows[j][0])
        if (not 0 <= start < frame < stop < len(support) or np.any(support[start:stop+1] < 1.)
                or any(a <= stop and b > start for a,b,_ in profile['contacts']['edits'].get(role, ()))):
            continue

        def travel(item, key):
            delta = np.subtract(value(item, key, stop), value(item, key, start))
            return delta * [.01, 0., .01] * weight_at(item,frame)

        stride = travel(source, channel)
        distance = np.linalg.norm(stride)
        lead = distance-1.5*np.linalg.norm(travel(source, other))
        if lead <= .18*length:
            continue
        phase = np.clip(((frame-start)/(stop-start)-.12)/.78, 0., 1.)
        if not layer.get('follows_previous'):
            # Editing an unrelated joint detaches the layer. Retain the roll
            # only if the generated path still matches and the foot is unkeyed.
            if layer['keys'].get(role) or layer['keys'].get(role[:-4]+'ToeBase'):
                continue
            offset = np.subtract(value(source, channel, frame), value(source, channel, start))
            actual = offset*sw + correction
            expected = stride*phase*phase*(3.-2.*phase)
            if np.linalg.norm(actual*[.01, 0., .01]-expected) > 1.e-5:
                continue
        net = sum(travel(item, channel) for item in stack if not item['mute'] and item['keys'].get(channel))
        gain = np.clip((net @ stride)/(distance*distance), 0., 1.)
        # Reduce pitch continuously near a shuffle, a shallow arc or a very
        # short transition. A tiny change in layer weight must not snap it.
        gain *= min(1., (lead/length-.18)/.62, correction[1]*.01/(.08*length),
                    (stop-start)/(.8*profile['contacts']['fps']))
        # Heel comes up first, then the toes. Reverse for a backward step
        # and attenuate for motion across the foot instead of along it.
        swing = (1.-2.*phase)*16.*phase**2*(1.-phase)**2
        pitch += .65*swing*(forward @ stride)/distance*gain*sw*lw
    return pitch


def _swing_basis(frame, role, anchors, profile, posed, target, shift):
    """Rotate about the ankle within the available sole clearance in metres."""
    basis = target[1][frame]
    foot = anchors['roles'][role]
    toe = anchors['roles'].get(role[:-4]+'ToeBase', foot)
    bind = anchors['bind']
    lever = bind[toe,:3,3]-bind[foot,:3,3]
    forward = basis @ np.linalg.solve(bind[foot,:3,:3], lever)
    forward[1] = 0.
    length = np.linalg.norm(forward)
    if length < 1.e-5:
        return basis
    forward /= length
    pitch = _step_pitch(frame, role, profile, target[2], forward, length)
    if abs(pitch) < 1.e-8:
        return basis

    # Evaluate the skinned heel and forefoot at the unrolled IK goal. For
    # blank takes only two proxy points exist, so allow for shoe overhang.
    palette, skin, floor = anchors['_contacts']['floor'][role]
    points = skin @ posed[palette,:3,:].transpose(0,2,1).reshape(-1,3)
    ankle = posed[foot] @ bind[foot]
    relative = (points-ankle[:3,3]) @ (basis @ np.linalg.inv(ankle[:3,:3])).T
    clearance = target[0][frame,1]+shift[1]+relative[:,1].min()-floor[frame]
    radius = max(1.85*length, np.linalg.norm(relative, axis=1).max())
    # Arc length bounds downward displacement. Leave a margin for skinning.
    limit = .8*min(shift[1], clearance)/radius
    if limit <= 0.:
        return basis
    angle = limit*np.tanh(pitch/limit)
    x, _, z = forward
    skew = np.array([[0., x, 0.], [-x, 0., -z], [0., z, 0.]])
    return (np.eye(3)+np.sin(angle)*skew+(1.-np.cos(angle))*(skew @ skew)) @ basis


def targets(frame, anchors, profile, posed):
    """IK keys are centimetres in take space. Locked grips outrank hand offsets."""
    from .animation_layers import value
    config = profile.get('contacts')
    tracks = plan(anchors, config)
    clearance = anchors['_contacts'].get('clearance', {}) if config and config['grip'] else {}
    result = {}
    weighted=list(weighted_layers(profile))
    influences=[weight_at(l,frame) if not l['mute'] else 0. for l in weighted]
    for role in ENDS:
        target = tracks.get(role)
        strength = float(target[2][frame]) if target else 0.
        influence = 1.
        manual = target and len(target)>3 and target[3][frame]
        if role in clearance and not manual:
            seated, lead = clearance[role]
            if strength and seated[frame]:
                strength = 1.
            elif frame in lead:
                edge, position, basis, amount = lead[frame]
                if not any(a <= frame < b or a <= edge < b for a,b,_ in config['edits'].get(role, ())):
                    result[role] = (position, basis, amount)
                    if strength:
                        # Do not chase an increasingly distant handle with
                        # the releasing wrist. Relax its last stable offset.
                        continue
        if strength > 0.:
            basis = target[1][frame] if target[1] is not None else None
            if basis is not None and not np.any(basis):
                basis = None
            result[role] = (target[0][frame], basis, strength)
            if manual or role in HANDS:
                continue
        elif role in FEET:
            # With automatic contacts off, mix the world target from the FK
            # foot. A near-zero layer weight must also mean near-zero IK.
            influence = _step_influence(config, role, frame)
            strength = influence * max((w for l,w in zip(weighted,influences) if l.get('gaits')), default=0.)
            if strength:
                if '_step_base' not in anchors:
                    anchors['_step_base'] = frames_for(anchors)[0, :-1] @ anchors['bind']
                base = anchors['_step_base'][anchors['roles'][role]]
                result[role] = (base[:3, 3], base[:3, :3], strength)
        shift = None
        for layer, current in zip(weighted,influences):
            channel = role+'IK'
            if current and layer['keys'].get(channel):
                change = np.asarray(value(layer, channel, frame))*current*.01
                if influence != 1. and layer.get('gaits'):
                    change *= influence
                shift = change if shift is None else shift+change
        if strength < 1. and automatic_foot(config, role, frame):
            # Editing the pelvis can push a swinging foot below the floor.
            # Correct only lost clearance, including during horizontal IK edits.
            from .foot_lock import floor_lift
            lift = floor_lift(anchors['_contacts']['floor'], role, frame, posed)
            if lift:
                if strength:
                    i = anchors['roles'][role]
                    height = posed[i,1] @ anchors['bind'][i,:,3]
                    lift -= strength*(result[role][0][1]-height)
                if shift is None:
                    shift = np.zeros(3)
                # Apply the user's vertical offset relative to the protected
                # foot. Crossing zero must not remove the entire floor lift.
                shift[1] += max(0., lift)
        if shift is not None and np.any(shift):
            if role in result:
                position, orientation, weight = result[role]
                if (target is not None and weight == 1. and shift[1] > 0. and orientation is not None
                        and automatic_foot(config, role, frame)
                        and any(l.get('dynamics') and w for l,w in zip(weighted,influences))):
                    orientation = _swing_basis(frame, role, anchors, profile, posed, target, shift)
                if (role in FEET and shift[1] > 0. and orientation is not None
                        and any(l.get('gaits') and w for l,w in zip(weighted,influences))):
                    orientation = _swing_edit(orientation, profile, role, frame, shift[1])
                # The solver applies weight to both position and rotation.
                # Add the entire IK offset without snapping through the fade.
                result[role] = (position+shift/weight, orientation, weight)
            else:
                i = anchors['roles'][role]
                world = posed[i] @ anchors['bind'][i]
                result[role] = (world[:3,3]+shift, world[:3,:3], 1.)
    return result
