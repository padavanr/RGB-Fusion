"""Layered Easy edits. Both preview and FBX start from the untouched animation.

Frames are zero-based. XYZ degrees rotate the current bone's local axes.
Root is a translation in centimetres, in the character's Y-up preview space.
"""
from bisect import bisect_right
import json
import math
from pathlib import Path

import numpy as np

from .easy import FINGERS, ROLES
from . import contact_lock, pivot_layers
from .layer_weight import validate_weight_keys, weighted_layers, weight_at
from .file_paths import io_path, save_blend
from .mapping import A, NAMES, body_trajectory_root


def validate(profile, frames, roles=None):
    """Validate once on load/save, outside the paint loop. Never repair edits silently."""
    def number(x):
        return type(x) in (int, float) and -1e6 <= x <= 1e6

    allowed = set(ROLES + ['Root'])
    if roles is not None:
        allowed.intersection_update(roles)
    allowed.update(r+'IK' for r in contact_lock.ENDS if r in allowed)
    if (not isinstance(profile, dict) or type(profile.get('version')) is not int or profile['version'] != 1
            or not isinstance(profile.get('layers'), list) or frames < 1):
        raise ValueError('Invalid animation layers or clip length.')
    if 'contacts' in profile:
        contact_lock.validate(profile['contacts'], frames)
    if 'prop' in profile:
        from .prop_motion import validate as validate_prop
        validate_prop(profile['prop'],frames)
    for index, layer in enumerate(profile['layers']):
        if (not isinstance(layer, dict) or not isinstance(layer.get('name'), str) or not layer['name'].strip()
                or not number(layer.get('weight')) or not 0 <= layer['weight'] <= 1
                or type(layer.get('mute')) is not bool or not isinstance(layer.get('keys'), dict)):
            raise ValueError('Invalid layer name, weight, mute or keys.')
        validate_weight_keys(layer,frames)
        if (type(layer.get('dynamics', False)) is not bool
                or type(layer.get('follows_previous', False)) is not bool
                or (layer.get('follows_previous') and (index == 0 or profile['layers'][index-1].get('follows_previous')))):
            raise ValueError('Invalid link to the previous animation layer.')
        gaits = layer.get('gaits', [])
        if (layer.get('locomotion', 'off') not in ('off', 'auto', 'walk', 'run')
                or not isinstance(gaits, list) or len(gaits) > frames
                or any(kind not in ('walk', 'run') for kind in gaits)):
            raise ValueError('Invalid keyframe locomotion settings.')
        pivot = layer.get('pivot')
        if 'pivot' in layer:
            pivot_layers.validate(pivot, roles)
            if set(layer['keys']).difference(pivot_layers.CHANNELS) or layer.get('follows_previous'):
                raise ValueError('IK pivot layers use only pivot position and rotation tracks.')
        for role, keys in layer['keys'].items():
            if role not in (pivot_layers.CHANNELS if pivot else allowed) or not isinstance(keys, list):
                raise ValueError('Invalid or unmapped animation channel: '+str(role))
            last = -1
            for key in keys:
                if (not isinstance(key, list) or len(key) != 4 or type(key[0]) is not int
                        or not last < key[0] < frames or not all(map(number, key[1:]))):
                    raise ValueError('Expected ordered [frame, x, y, z] keys inside the clip: '+role)
                last = key[0]
    return profile


def _smooth(t):
    return t*t*(3.-2.*t)


def value(layer, role, frame):
    """Unweighted editor value. Hold outside the keys, ease between them."""
    keys = layer['keys'].get(role)
    if not keys:
        return [0., 0., 0.]
    i = bisect_right(keys, frame, key=lambda row: row[0])
    if i == 0 or i == len(keys):
        return keys[0 if i == 0 else -1][1:]
    a, b = keys[i-1], keys[i]
    if frame == a[0]:
        return a[1:]
    t = _smooth((frame-a[0])/(b[0]-a[0]))
    if _rotational(role):
        angles, turns = _continuous_angles(keys)
        near = angles[i-1] + t*(angles[i]-angles[i-1])
        if turns[i-1]:
            return near.tolist()
        weight = (weight_at(layer,frame) if 'weight' in layer else 1.) or 1.
        xyz = _near_angles(_qmatrix(rotation_at(layer,role,frame,weight)),near*weight)/weight
        return np.where(abs(xyz)<1.e-12,0.,xyz).tolist()
    return [x+t*(y-x) for x, y in zip(a[1:], b[1:])]


def _sample(layer, role, frame):
    if np.isscalar(frame):
        return np.asarray(value(layer, role, frame), dtype=float)
    keys = np.asarray(layer['keys'][role], dtype=float)
    u = np.interp(frame, keys[:, 0], np.arange(len(keys)))
    i = u.astype(int)
    a, b = keys[i, 1:], keys[np.minimum(i+1, len(keys)-1), 1:]
    return a + _smooth(u-i)[:, None]*(b-a)


def _rotation(xyz):
    """Blender WXYZ quaternion for Rz @ Ry @ Rx. No SciPy in Blender."""
    angles = np.deg2rad(xyz).T*.5
    cx, cy, cz = np.cos(angles)
    sx, sy, sz = np.sin(angles)
    return np.stack((cx*cy*cz+sx*sy*sz, sx*cy*cz-cx*sy*sz,
                     cx*sy*cz+sx*cy*sz, cx*cy*sz-sx*sy*cz), axis=-1)


def _rotational(role):
    return role not in ('Root', pivot_layers.MOVE) and role not in contact_lock.IK


def _continuous_angles(keys):
    values = np.asarray(keys,dtype=float)[:,1:]
    changes = np.diff(values,axis=0)
    # Keep intentionally unwrapped spins, but don't turn a wrap near ±180
    # (including a pose sampled at 181 degrees) into a full revolution.
    a,b = values[:-1], values[1:]
    seam = (a*b < 0.) & (np.minimum(abs(a),abs(b)) >= 150.) & (np.maximum(abs(a),abs(b)) <= 225.)
    turns = (abs(changes)>180.+1.e-8) & (np.maximum(abs(a),abs(b))>180.+1.e-8) & ~seam
    wrap = (abs(changes)>180.+1.e-8) & ~turns
    travel = np.where(wrap, (changes+180.) % 360. - 180., changes)
    return np.concatenate((values[:1], values[:1]+np.cumsum(travel,axis=0))), np.any(turns,axis=1)


def _slerp(a, b, t):
    dot = np.sum(a*b,axis=-1,keepdims=True)
    b = np.where(dot<0.,-b,b)
    dot = np.clip(abs(dot),0.,1.)
    angle = np.arccos(dot)
    denominator = np.maximum(np.sin(angle),1.e-12)
    q = np.where(dot > .9995, a+(b-a)*t,
                 (np.sin((1.-t)*angle)*a + np.sin(t*angle)*b)/denominator)
    return q/np.linalg.norm(q,axis=-1,keepdims=True)


def rotation_at(layer, role, frame, weight=1.):
    """Shortest eased orientation arc; keep explicit multi-turn channels."""
    keys = layer['keys'].get(role)
    if not keys:
        return np.broadcast_to([1.,0.,0.,0.],np.shape(frame)+(4,)).copy()
    angles, turns = _continuous_angles(keys)
    u = np.interp(frame, [row[0] for row in keys], np.arange(len(keys)))
    i = np.asarray(u).astype(int)
    j = np.minimum(i+1,len(keys)-1)
    w = np.asarray(weight)[...,None]
    t = np.asarray(_smooth(u-i))[...,None]
    a,b = angles[i]*w,angles[j]*w
    explicit = np.r_[turns,False][i][...,None]
    qa,qb = _rotation(a),_rotation(b)
    single_axis = np.count_nonzero(abs(b-a)>1.e-10,axis=-1,keepdims=True) <= 1
    arc = np.where(explicit | single_axis, _rotation(a+t*(b-a)), _slerp(qa,qb,t))
    q = np.where(t==0.,qa,np.where(t==1.,qb,arc))
    return np.where(np.linalg.norm(q[...,1:],axis=-1,keepdims=True)<1.e-12,[1.,0.,0.,0.],q)


def _qmatrix(q):
    w,x,y,z = q
    return np.array([[1.-2.*(y*y+z*z), 2.*(x*y-w*z), 2.*(x*z+w*y)],
                     [2.*(x*y+w*z), 1.-2.*(x*x+z*z), 2.*(y*z-w*x)],
                     [2.*(x*z-w*y), 2.*(y*z+w*x), 1.-2.*(x*x+y*y)]])


def _near_angles(m, near):
    c = np.hypot(m[0,0],m[1,0])
    y = np.degrees(np.arctan2(-m[2,0],c))
    if c < 1.e-9:
        sign = np.sign(y)
        angle = np.degrees(np.arctan2(-m[1,2],m[1,1]))
        diff = (angle-near[0]+sign*near[2]+180.) % 360.-180.
        return near + [diff*.5,(y-near[1]+180.) % 360.-180.,-sign*diff*.5]
    x = np.degrees(np.arctan2(m[2,1],m[2,2]))
    z = np.degrees(np.arctan2(m[1,0],m[0,0]))
    options = np.array([[x,y,z],[x+180.,180.-y,z+180.]])
    delta = (options-near+180.) % 360.-180.
    return near + delta[np.argmin(np.sum(delta**2,axis=1))]


def _mul(a, b):
    w, x, y, z = a.T
    s, i, j, k = b.T
    return np.stack((w*s-x*i-y*j-z*k, w*i+x*s+y*k-z*j,
                     w*j-x*k+y*s+z*i, w*k+x*j-y*i+z*s), axis=-1)


def _deltas(profile, frame, roles=None):
    result = {}
    for layer in weighted_layers(profile):
        if layer['mute'] or layer.get('pivot'):
            continue
        influence=weight_at(layer,frame)
        if not np.any(influence):
            continue
        for role, keys in layer['keys'].items():
            if not keys or role in contact_lock.IK or (roles is not None and role not in roles):
                continue
            if role == 'Root':
                xyz = _sample(layer, role, frame)*np.asarray(influence)[...,None]
                if np.any(xyz):
                    result[role] = result.get(role, 0.)+xyz*.01
            else:
                q = rotation_at(layer,role,frame,influence)
                if np.any(q[...,1:]):
                    result[role] = _mul(result[role], q) if role in result else q
    return result


def _order(parents):
    remaining = set(range(len(parents)))
    order = []
    while remaining:
        ready = [i for i in remaining if parents[i] not in remaining]
        if not ready:
            raise ValueError('Cyclic animation hierarchy.')
        order.extend(ready)
        remaining.difference_update(ready)
    return order


def load_anchors(folder):
    """Palette order must match blender_io.preview, excluding its identity sentinel."""
    data = json.loads(Path(io_path(Path(folder)/'animation-anchors.json')).read_text(encoding='utf8'))
    try:
        names, roles, parents = data['names'], data['roles'], data['parents']
        rest = np.asarray(data['bind'], dtype=float)
        n = len(names)
        if (data['version'] != 1 or type(data['frames']) is not int or data['frames'] < 1
                or not names or names != sorted(set(names)) or not all(isinstance(s, str) for s in names)
                or len(parents) != n or any(type(i) is not int or not -1 <= i < n for i in parents)
                or not isinstance(roles, dict) or not set(NAMES+['Root']) <= roles.keys() <= set(ROLES+['Root'])
                or any(type(i) is not int or not 0 <= i < n for i in roles.values())
                or len({i for r, i in roles.items() if r != 'Root'}) != len(roles)-1
                or parents[roles['Root']] != -1 or rest.shape != (n, 4, 4)
                or not np.isfinite(rest).all() or not np.allclose(rest[:, 3], [0., 0., 0., 1.])
                or np.any(np.linalg.det(rest[:, :3, :3]) == 0.)):
            raise ValueError('Invalid animation anchors.')
    except (KeyError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError('Invalid animation anchors.') from exc
    data.update(bind=rest, rest=rest[:, :3, 3], order=_order(parents), folder=Path(folder))
    return data


def _motion(matrices, frame, anchors, deltas):
    """World-space changes, for one viewport frame or a batch of grip samples."""
    if not deltas:
        return {}
    # M is the skin matrix P @ inverse(B). The posed local frame P = M @ B
    # includes the native bone roll, rig scale, and any unkeyed intermediates.
    motion = {}
    if 'Root' in deltas:
        shift = np.broadcast_to(np.eye(4), np.shape(frame)+(4, 4)).copy()
        shift[..., :3, 3] = deltas['Root']
        motion[anchors['roles']['Root']] = shift
    for role, q in deltas.items():
        if role == 'Root':
            continue
        i = anchors['roles'][role]
        pose = (matrices[i] if np.isscalar(frame) else matrices[frame, i]) @ anchors['bind'][i]
        w, x, y, z = q.T
        local = np.broadcast_to(np.eye(4), pose.shape).copy()
        local[..., :3, :3] = np.moveaxis(np.array([
            [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
            [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
            [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]), (0, 1), (-2, -1))
        change = pose @ local @ np.linalg.inv(pose)
        motion[i] = motion[i] @ change if i in motion else change
    for i in anchors['order']:
        inherited = motion.get(anchors['parents'][i])
        if inherited is not None:
            motion[i] = inherited @ motion[i] if i in motion else inherited
    return motion


def _pose(matrices, frame, anchors, deltas):
    result = np.array(matrices, copy=True)
    for i, change in _motion(matrices, frame, anchors, deltas).items():
        result[i] = change @ matrices[i]
    return result


def _arm_channels(hand):
    side = hand[:-4]
    return {side+'Shoulder', side+'Arm', side+'ForeArm', hand, hand+'IK',
            *(r for r in FINGERS if r.startswith(side))}


def _held_profile(profile, hands):
    """Reference motion excludes edits of the hands being moved independently."""
    channels = set().union(*(_arm_channels(h) for h in hands))
    config = profile.get('contacts', {})
    edits = {r: rows for r, rows in config.get('edits', {}).items() if r not in hands}
    stack = []
    for layer in profile['layers']:
        if layer.get('pivot', {}).get('target') in hands:
            stack.append(dict(layer, mute=True))
        elif channels.intersection(layer['keys']):
            stack.append(dict(layer, keys={r: keys for r, keys in layer['keys'].items()
                                           if r not in channels}))
        else:
            stack.append(layer)
    return dict(profile, layers=stack, contacts=dict(config, edits=edits))


def _finger_release_delta(delta, age, duration):
    """Fade only the procedural curl, in its local joint space."""
    if age <= 0:
        return delta
    gain = 1. - _smooth(age/duration)
    q = np.asarray(delta) * (gain if delta[0] >= 0. else -gain)
    q[0] += 1. - gain
    return q / np.linalg.norm(q)


def _authored_fingers(profile, frame):
    # Set Key can record a neutral pose on every bone. A zero-only track
    # should not disable the transition; real edits, including a zero key
    # on an otherwise animated curve, take precedence for that finger.
    return {role for layer in weighted_layers(profile)
            if not layer['mute'] and weight_at(layer, frame) > 0.
            for role, keys in layer['keys'].items()
            if role in FINGERS and any(any(key[1:]) for key in keys)}


def _grip_approach(posed, closed, corrections, hand, frame, edge, end, anchors, profile):
    """Ease into reattachment without overwriting authored keys or moving the prop."""
    channels = _arm_channels(hand)
    fps = profile.get('contacts', {}).get('fps',30.)
    first = max(edge, end-max(3,round(.20*fps)))
    if frame <= first:
        return
    for layer in weighted_layers(profile):
        if layer['mute'] or not weight_at(layer,frame):
            continue
        tracks = pivot_layers.CHANNELS if layer.get('pivot', {}).get('target') == hand else channels
        for role in tracks:
            keys = layer['keys'].get(role, ())
            if any(any(k[1:]) for k in keys):
                first = max([first, *(k[0] for k in keys if first <= k[0] < end)])
    if frame <= first:
        return
    amount = _smooth((frame-first)/(end-first))
    _match_arm_pose(posed,closed,corrections,hand,frame,anchors,amount)


def _match_arm_pose(posed, closed, corrections, hand, frame, anchors, amount):
    from .full_body_ik import _basis, _quat, _weighted_turn
    channels = _arm_channels(hand)
    bind = anchors['bind']
    roles, parents = anchors['roles'], anchors['parents']
    open_pose = _pose(posed,frame,anchors,corrections)
    current, desired = open_pose[:len(bind)] @ bind, closed[:len(bind)] @ bind
    for role in channels.intersection(roles):
        i = roles[role]
        parent = parents[i]
        a,b = current[i,:3,:3], desired[i,:3,:3]
        if parent >= 0:
            a = np.linalg.solve(current[parent,:3,:3],a)
            b = np.linalg.solve(desired[parent,:3,:3],b)
        q = _quat(_weighted_turn(np.eye(3),_basis(a).T @ _basis(b),amount))
        corrections[role] = _mul(corrections[role],q) if role in corrections else q


def _two_hand_release(posed, source_pose, frame, anchors, profile, diagnostics):
    """Preserve the other hand and prop; carry the opened arm's last held local offset."""
    from .full_body_ik import solve
    from .prop_motion import timing, transform
    prop, config = profile['prop'], profile.get('contacts', {})
    if source_pose is None or frame > prop.get('drop_frame', frame):
        return None
    starts = {h: contact_lock.released_since(config,h,frame) for h in contact_lock.HANDS}
    starts = {h: edge for h,edge in starts.items() if edge is not None}
    weights = timing(anchors,prop,config.get('fps',30.))
    resumed = set()
    for j,h in enumerate(contact_lock.HANDS):
        if h in starts or weights[frame,j] <= .01:
            continue
        edge = contact_lock.regripped_from(config,h,frame)
        if edge is not None and np.all(weights[edge,:2] > .01):
            resumed.add(h)
    if not resumed and not any(np.all(weights[edge,:2] > .01) for edge in starts.values()):
        return None

    reference = _held_profile(profile,set(starts)|resumed)
    ref = _pose(source_pose, frame, anchors, _deltas(reference, frame))
    locked = _corrections(ref, frame, anchors, reference, diagnostics,
                          source_pose=source_pose, hold_grip=True)
    closed = _pose(ref,frame,anchors,locked)
    rigid = transform(closed,frame,anchors,prop)
    corrections = dict(locked)
    authored = _authored_fingers(profile, frame)
    fade_frames = max(4, round(.18 * config.get('fps', 30.)))
    samples = {frame: locked}
    for hand, edge in starts.items():
        if edge not in samples:
            raw = contact_lock.frames_for(anchors)[edge] if 'folder' in anchors else source_pose
            edge_pose = _pose(raw,edge,anchors,_deltas(reference,edge))
            samples[edge] = _corrections(edge_pose,edge,anchors,reference,
                                         source_pose=raw,hold_grip=True)
        for channel in _arm_channels(hand):
            corrections.pop(channel,None)
            if channel not in samples[edge]:
                continue
            delta = samples[edge][channel]
            if channel in FINGERS:
                if channel in authored or frame-edge >= fade_frames:
                    continue
                delta = _finger_release_delta(delta, frame-edge, fade_frames)
            corrections[channel] = delta

    # Explicit wrist IK offsets and IK pivots remain usable on the open arm.
    # Restrict their correction to that arm: do not let the shared torso solve
    # move the still-held wrist or the object's reference path.
    detached = _pose(posed, frame, anchors, corrections)
    goals = contact_lock.targets(frame,anchors,profile,detached)
    pivot_layers.body_goals(detached,frame,anchors,profile,goals,list(pivot_layers.samples(profile,frame)))
    for hand in starts:
        if hand not in goals:
            continue
        for r,q in solve(detached,anchors,{hand:goals[hand]},frame).items():
            if r in _arm_channels(hand):
                corrections[r] = _mul(corrections[r],q) if r in corrections else q
    for hand in resumed:
        _match_arm_pose(posed,closed,corrections,hand,frame,anchors,1.)
    for hand,edge in starts.items():
        end = contact_lock.release_end(config,hand,frame)
        if end is not None and end < anchors['frames'] and end <= prop.get('drop_frame',end):
            if weights[end,contact_lock.HANDS.index(hand)] > .01:
                _grip_approach(posed,closed,corrections,hand,frame,edge,end,anchors,profile)
    anchors['_prop_control'] = prop, frame, rigid
    return corrections


def _corrections(posed, frame, anchors, profile, diagnostics=None, *, source_pose=None, hold_grip=False):
    from .full_body_ik import solve
    if profile.get('prop') and not hold_grip:
        release = _two_hand_release(posed,source_pose,frame,anchors,profile,diagnostics)
        if release is not None:
            return release
    before = {}
    if profile.get('prop'):
        from .prop_motion import stance
        before = stance(posed,frame,anchors,profile['prop'])
        if before:
            posed = _pose(posed,frame,anchors,before)
    pivot_edits = list(pivot_layers.samples(profile,frame))
    floor_pose=posed
    hip_changes, preserve_feet = pivot_layers.hips_edit(posed, anchors, pivot_edits)
    if hip_changes:
        posed = _pose(posed,frame,anchors,hip_changes)
        for r,v in hip_changes.items():
            previous = before.get(r)
            before[r] = v if previous is None else (previous+v if r=='Root' else _mul(previous,v))
    goals = contact_lock.targets(frame, anchors, profile, posed)
    if pivot_edits:
        if preserve_feet:
            pivot_layers.support_feet(floor_pose,anchors,goals)
        pivot_layers.body_goals(posed, frame, anchors, profile, goals, pivot_edits)
    fingers = {}
    if profile.get('prop'):
        from .prop_motion import constrain
        fingers = constrain(posed, frame, anchors, profile, goals,
                            pivot_edits=[e for e in pivot_edits if e[0]['target']=='Prop'], source_pose=source_pose,
                            respect_manual=not hold_grip)
    extra = solve(posed, anchors, goals, frame) if goals else {}
    if goals and not profile.get('prop') and anchors.get('_contacts', {}).get('surface') is not None:
        from .grip_opening import changes
        from .grip_surface import release
        fingers = changes(frame, anchors, profile)
        if release(frame, anchors, profile, posed, goals, {**extra, **fingers}):
            extra = solve(posed, anchors, goals, frame)
    if 'Root' in extra and contact_lock.protect_swing(
            frame, anchors, profile.get('contacts'), posed, goals, extra['Root']):
        extra = solve(posed, anchors, goals, frame)
    extra.update(fingers)
    for role,change in before.items():
        if role not in extra:
            extra[role] = change
        elif role=='Root':
            extra[role] = change+extra[role]
        else:
            extra[role] = _mul(change,extra[role])
    prop = profile.get('prop')
    if prop and prop.get('manual_release') and frame > prop['drop_frame']:
        # The prop is already free. Fade only the residual local pose left
        # by its last grip, never a world-space target attached to the prop.
        from .prop_drop import release_blend
        for role, q in release_blend(anchors, profile, frame, goals).items():
            extra[role] = _mul(extra[role], q) if role in extra else q
    if diagnostics is not None:
        # Report remaining reach after the contact fade, not the deliberate
        # gap between a releasing wrist and the original grip.
        for role, (point, _, weight) in goals.items():
            i = anchors['roles'][role]
            start = posed[i, :3] @ anchors['bind'][i, :, 3]
            diagnostics[role] = start + weight*(point-start)
    return extra


def preview_frame(matrices, frame, anchors, profile, diagnostics=None):
    """Run FK layers first. IK uses the same local corrections as FBX and Rod."""
    if matrices.shape != (len(anchors['names'])+1, 4, 4) or not 0 <= frame < anchors['frames']:
        raise ValueError('Preview and animation anchors differ.')
    edits = _deltas(profile, frame)
    if profile.get('contacts', {}).get('grip'):
        edits = {r: v for r,v in edits.items()
                 if not contact_lock.grip_fingers(r, frame, anchors, profile['contacts'])}
    posed = _pose(matrices, frame, anchors, edits)
    if contact_lock.active(profile):
        extra = _corrections(posed, frame, anchors, profile, diagnostics, source_pose=matrices)
        if extra:
            posed = _pose(posed, frame, anchors, extra)
    if profile.get('prop',{}).get('joint_sockets'):
        from .native_prop import preview
        preview(posed,frame,anchors,profile['prop'])
    return posed


def _resolved(matrices, frames, anchors, profile):
    """Post-multiply IK rotations into the keyed local curves for this batch."""
    curves = _deltas(profile, frames)
    if not contact_lock.active(profile):
        return curves
    fk = list(curves.items())
    for j, frame in enumerate(frames):
        if profile.get('contacts', {}).get('grip'):
            for name, track in fk:
                if contact_lock.grip_fingers(name, frame, anchors, profile['contacts']):
                    track[j] = [1.,0.,0.,0.]
        current = {name: track[j] for name, track in fk}
        posed = _pose(matrices[frame], frame, anchors, current)
        corrections = _corrections(posed, frame, anchors, profile, source_pose=matrices[frame])
        if profile.get('prop') and '_prop_output' in anchors:
            from .prop_motion import transform
            if profile['prop'].get('joint_sockets'):
                from .native_prop import binding
                binding(anchors,profile['prop'])
            final = _pose(posed,frame,anchors,corrections)
            anchors['_prop_output'][frame] = transform(final,frame,anchors,profile['prop'])
            if 'bow' in profile['prop']:
                from .bow import palette
                if '_bow_output' not in anchors:
                    anchors['_bow_output'] = np.full((anchors['frames'],3,4,4),np.nan)
                anchors['_bow_output'][frame] = palette(
                    final,frame,anchors,profile['prop'],anchors['_prop_output'][frame])[1:]
            if 'pickup' in profile['prop'].get('reload',{}):
                from .magazine import current as current_magazine
                if '_magazine_output' not in anchors:
                    anchors['_magazine_output'] = np.full_like(anchors['_prop_output'],np.nan)
                anchors['_magazine_output'][frame] = current_magazine(
                    posed,frame,anchors,profile['prop'],anchors['_prop_output'][frame])
        for role, offset in corrections.items():
            if role not in curves:
                identity = [0.,0.,0.] if role == 'Root' else [1.,0.,0.,0.]
                curves[role] = np.tile(identity, (len(frames),1))
            base = curves[role][j]
            curves[role][j] = base+offset if role == 'Root' else _mul(base, offset)
    return curves


def wrist_samples(folder, frames, samples, anchors, profile):
    """Carry the baked handle centre and direction with the edited wrist, before placement."""
    if profile.get('contacts', {}).get('grip'):
        # The tracked object is the constraint, independent of modified or
        # unreachable wrists. Do not feed the IK solution back into the goal.
        return samples.copy()
    path = io_path(Path(folder)/'preview-frames.npy')
    matrices = np.load(path, mmap_mode='r', allow_pickle=False)
    if matrices.shape != (anchors['frames'], len(anchors['names'])+1, 4, 4):
        raise ValueError('Wrist motion and animation anchors differ.')
    wrists = [anchors['roles'][r] for r in ('LeftHand', 'RightHand')]
    ancestors = set()
    for i in wrists:
        while i >= 0:
            ancestors.add(i)
            i = anchors['parents'][i]
    roles = {r for r, i in anchors['roles'].items() if i in ancestors}
    result = samples.copy()
    active = np.flatnonzero(samples[:, :, 6].max(axis=1) > 0.)
    for start in range(0, len(active), 1024):
        ids = active[start:start+1024]
        deltas = (_resolved(matrices, frames[ids], anchors, profile) if contact_lock.active(profile)
                  else _deltas(profile, frames[ids], roles))
        motion = _motion(matrices, frames[ids], anchors, deltas)
        for side, wrist in enumerate(wrists):
            if wrist not in motion:
                continue
            change = motion[wrist]
            vec = samples[ids, side, :6].reshape(-1, 2, 3)
            result[ids, side, :6] = (vec @ change[:, :3, :3].transpose(0, 2, 1)).reshape(-1, 6)
            result[ids, side, :3] += change[:, :3, 3]
    return result


def _mapping(arm, names, rig):
    body = dict(zip(NAMES, names))
    if len(body) != len(NAMES) or len(set(body.values())) != len(NAMES):
        raise ValueError('Incomplete body mapping.')
    parents = {b.name: b.parent.name if b.parent else None for b in arm.data.bones}
    root = body_trajectory_root(parents, body.values())
    fingers = rig['semantic'].get('easy_fingers')
    if fingers is None:
        fingers = {}
        for role in FINGERS:
            matches = [name for name in parents if name.split(':')[-1] == role]
            if len(matches) == 1:
                fingers[role] = matches[0]
    return dict(body, **fingers, Root=root)


def existing_names(folder, keyed, n, native=None):
    """Read an old Easy take without reimporting its FBX or changing its preview."""
    folder = Path(folder)
    preview = np.load(io_path(folder/'preview-frames.npy'), mmap_mode='r', allow_pickle=False)
    if preview.shape != (n, len(set(keyed)|({native['PropRoot']} if native else set()))+1, 4, 4):
        raise ValueError('Saved animation and preview palette differ. Retarget the character again.')
    # Older saved takes retained the solved stance but not the canonical asset.
    path = Path(io_path(folder/'mixamo-canonical.npz'))
    if not path.is_file():
        path = Path(io_path(folder/'motion-mixamo-stance.npz'))
    with np.load(path, allow_pickle=False) as data:
        names = data['names'].tolist()[:len(NAMES)]
    if len(set(names)) != len(NAMES) or not set(names).issubset(keyed):
        raise ValueError('Saved body mapping differs from the keyed rig. Retarget the character again.')
    return names


def write_anchors(out, arm, keyed, names, rig, n):
    native = rig.get('semantic',{}).get('native_prop')
    palette = sorted(set(keyed)|({native['PropRoot']} if native else set()))
    index = {name: i for i, name in enumerate(palette)}
    roles = {role: index[name] for role, name in _mapping(arm, names, rig).items() if name in index}
    if not set(NAMES+['Root']) <= roles.keys():
        raise ValueError('Animation is missing body channels.')
    parents, bind = [], []
    convert = np.eye(4)
    convert[:3, :3] = A.T
    for name in palette:
        bone = arm.data.bones[name]
        parent = bone.parent
        while parent and parent.name not in index:
            parent = parent.parent
        parents.append(index[parent.name] if parent else -1)
        bind.append((convert @ np.asarray(arm.matrix_world @ bone.matrix_local)).tolist())
    data = dict(version=1, names=palette, roles=roles, parents=parents, bind=bind, frames=int(n))
    if native:
        from .native_prop import config
        data['native_prop'] = config(arm,native,index,convert)
    Path(io_path(Path(out)/'animation-anchors.json')).write_text(json.dumps(data, allow_nan=False), encoding='utf8')


def blank(out, n, fps):
    """Build a static, editable base in a new take folder, without a video."""
    import bpy
    if type(n) is not int or not 1 <= n <= 1048574 or not math.isfinite(fps) or not 1 <= fps <= 240:
        raise ValueError('Invalid clip length or frame rate.')
    out = Path(out)
    if Path(io_path(out/'animation.blend')).exists():
        raise ValueError('A blank clip requires a new take.')
    rig = json.loads(Path(io_path(out/'mixamo-rig.json')).read_text(encoding='utf8'))
    with np.load(io_path(out/'mixamo-canonical.npz')) as data:
        names = data['names'].tolist()[:22]
    bpy.ops.wm.open_mainfile(filepath=io_path(out/'mixamo-rest.blend'), load_ui=False)
    arm = bpy.data.objects[rig['armature']]
    arm.animation_data_clear()
    mapped = _mapping(arm, names, rig)
    for pb in arm.pose.bones:
        pb.matrix_basis.identity()
    for role, name in mapped.items():
        pb = arm.pose.bones[name]
        for c in pb.constraints:
            c.mute = True
        pb.rotation_mode = 'QUATERNION'
        pb.keyframe_insert('location' if role == 'Root' else 'rotation_quaternion', frame=1)
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = 1, n
    scene.render.fps, scene.render.fps_base = round(fps), round(fps)/fps
    scene.frame_set(1)
    keyed = sorted(set(mapped.values()))
    write_anchors(out, arm, keyed, names, rig, n)
    save_blend(out/'animation.blend')
    return arm, keyed


def apply(arm, anchors, profile):
    """Bake only edited channels in the export process. Never save the base scene."""
    import bpy
    from .blender_bake import curves, key_values
    scene = bpy.context.scene
    n = anchors['frames']
    if scene.frame_start != 1 or scene.frame_end != n:
        raise ValueError('Layer clip and scene length differ.')
    validate(profile, n, anchors['roles'])
    channels = {(c.data_path, c.array_index): c for c in curves(arm.animation_data.action)}
    matrices = contact_lock.frames_for(anchors) if contact_lock.active(profile) else None
    if profile.get('prop'):
        anchors['_prop_output'] = np.full((n,4,4),np.nan)
    for role, delta in _resolved(matrices, np.arange(n), anchors, profile).items():
        index = anchors['roles'][role]
        bone = arm.pose.bones[anchors['names'][index]]
        root = role == 'Root'
        path = bone.path_from_id('location' if root else 'rotation_quaternion')
        base = np.empty_like(delta)
        for i in range(base.shape[1]):
            points = channels[path, i].keyframe_points
            samples = np.empty((len(points), 2), np.float32)
            points.foreach_get('co', samples.ravel())
            if len(points) not in (1, n) or not np.array_equal(samples[:, 0], np.arange(1, len(points)+1)):
                raise ValueError('Expected static or baked animation: '+role)
            base[:, i] = samples[:, 1]
        if root:
            result = base + delta @ np.linalg.inv(anchors['bind'][index, :3, :3]).T
        else:
            result = _mul(base, delta)
            result /= np.linalg.norm(result, axis=1, keepdims=True)
            flip = np.sum(result[1:]*result[:-1], axis=1) < 0.
            result[1:] *= np.cumprod(np.where(flip, -1., 1.))[:, None]
        key_values(arm, path, result)
    scene.frame_set(scene.frame_current)
