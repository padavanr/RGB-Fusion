"""Rig-aware secondary motion for additive keyframe transitions.

Sample only the authored poses. Actual contact IK runs once downstream, in
the same place for interactive playback and for export.
"""
import numpy as np

from .retarget import animation_layers as layers, contact_lock
from .retarget.mapping import NAMES


_SIDES = ('Left', 'Right')
_UP = np.array([0., 1., 0.])
_GROUND = np.array([1., 0., 1.])


def _norm(v):
    return np.linalg.norm(v, axis=-1)


def _limit(v, maximum=1.):
    return v / np.maximum(1., _norm(v)/maximum)[..., None]


def _ease(x):
    x = np.clip(x, 0., 1.)
    return x*x*(3.-2.*x)


def _pulse(x):
    x = np.clip(x, 0., 1.)
    return 16.*(x*(1.-x))**2


def _mass(p):
    """Approximate body centre from weighted trunk, head and limb segments."""
    centre = .25*(p['Hips']+p['Spine2']) + .08*p['Head']
    for side in _SIDES:
        for a, b, mass in [('UpLeg', 'Leg', .10), ('Leg', 'Foot', .046), ('Foot', 'ToeBase', .014),
                           ('Arm', 'ForeArm', .028), ('ForeArm', 'Hand', .016)]:
            centre += .5*mass*(p[side+a]+p[side+b])
        centre += .006*p[side+'Hand']
    return centre


def _poses(layer, frames, anchors, matrices, tracks):
    """Batched FK at key boundaries. Subtract the underlying take's own motion."""
    ids = np.asarray([anchors['roles'][r] for r in NAMES])
    fk = layers._deltas(dict(layers=[layer]), frames, set(NAMES+['Root']))
    base = np.empty((len(frames), len(ids), 4, 4))
    pose = np.empty_like(base)
    for start in range(0, len(frames), 128):
        block = slice(start, start+128)
        skin = np.stack([matrices[int(f)] for f in frames[block]])
        turns = layers._motion(skin, np.arange(len(skin)), anchors, {r: v[block] for r,v in fk.items()})
        base[block] = skin[:, ids] @ anchors['bind'][ids]
        pose[block] = base[block]
        for j, i in enumerate(ids):
            if i in turns:
                pose[block, j] = turns[i] @ base[block, j]
    original = {r: base[:, j, :3, 3] for j,r in enumerate(NAMES)}
    points = {r: pose[:, j, :3, 3] for j,r in enumerate(NAMES)}
    basis = {r: pose[:, j, :3, :3] for j,r in enumerate(NAMES)}
    offsets = {}
    for r in contact_lock.ENDS:
        delta = np.zeros_like(points[r])
        if layer['keys'].get(r+'IK'):
            delta = layers._sample(layer, r+'IK', frames)*(.01*layer['weight'])
        toe = r[:-4]+'ToeBase' if r in contact_lock.FEET else None
        if toe:
            lever = points[toe]-points[r]
            rest = original[toe]-original[r]
        if r in tracks:
            track = tracks[r]
            weight = track[2][frames, None]
            if toe and track[1] is not None:
                # The FK toe would otherwise travel with the pelvis even if
                # the ankle is locked. Carry its offset with the support basis.
                target = track[1][frames]
                for vector, source in ((lever, basis[r]), (rest, base[:, NAMES.index(r), :3, :3])):
                    local = np.linalg.solve(source, vector[..., None])
                    fitted = (target @ local)[..., 0]
                    fitted *= (_norm(vector)/np.maximum(_norm(fitted), 1.e-10))[:, None]
                    vector += weight*(fitted-vector)
            for positions in (points, original):
                positions[r] += weight*(track[0][frames]-positions[r])
            if r in contact_lock.HANDS:
                delta[weight[:, 0] > 0.] = 0.
            elif len(track) > 3:
                delta[track[3][frames]] = 0.
        points[r] += delta
        if toe:
            points[toe] = points[r]+lever
            original[toe] = original[r]+rest
        offsets[r] = delta
    change = {r: np.diff(points[r]-original[r], axis=0) for r in NAMES}
    i = NAMES.index('Spine2')
    chest = basis['Spine2'] @ np.linalg.inv(base[:, i, :3, :3])
    turn = chest[1:] @ chest[:-1].transpose(0, 2, 1)
    angle = np.arccos(np.clip((np.trace(turn, axis1=1, axis2=2)-1.)*.5, -1., 1.))
    spin = .5*(turn-turn.transpose(0, 2, 1))[:, [2,0,1], [1,2,0]]
    mass = _mass(points)
    return points, basis, change, offsets, angle, spin, mass, np.diff(mass-_mass(original), axis=0)


def _measure(anchors, chain, sides=_SIDES):
    rest = anchors['bind'][:, :3, 3]
    lengths = [_norm(np.diff(rest[[anchors['roles'][s+r] for r in chain]], axis=0)).sum() for s in sides]
    return max(1.e-6, np.mean(lengths))


def _support(tracks, role, frames):
    if role not in tracks:
        return np.zeros(len(frames)-1)
    w = tracks[role][2]
    mid = (frames[:-1]+frames[1:])//2
    return np.minimum(w[mid], .5*(w[frames[:-1]]+w[frames[1:]]))


def _transfer(points, role, mass):
    """Bias the load toward the standing foot without reversing forward travel."""
    ankle, toe = points[role], points[role[:-4]+'ToeBase']
    sole = ankle+.45*(toe-ankle)
    relative = (sole-mass)*_GROUND
    toward = .5*(relative[:-1]+relative[1:])
    # Use the stance before the swing, independent of the direction of the
    # step. A sidestep needs lateral support as much as a forward stride.
    across = (points['LeftUpLeg'][:-1]-points['RightUpLeg'][:-1])*_GROUND
    across /= np.maximum(_norm(across)[:, None], 1.e-8)
    lateral = across*np.sum(across*toward, axis=1, keepdims=True)
    return lateral+.04*(toward-lateral)


def _cushion(anchors, points, side, seg, t, swing, root, lift):
    """Round off the transition to a straight knee before the final IK pass."""
    def at(role, phase):
        x = points[side+role]
        return x[seg]+np.diff(x, axis=0)[seg]*phase[:, None]

    leg = _measure(anchors, ['UpLeg', 'Leg', 'Foot'], (side,))
    thigh = at('UpLeg', _ease(t)) + root
    ankle = at('Foot', _ease(swing)) + lift
    delta = thigh-ankle
    # A small height change at the edge of the reach sphere can snap the
    # knee straight. Ease into extension, keeping authored endpoints exact.
    excess = delta[:, 1]-np.sqrt(np.maximum(0., leg*leg-_norm(delta*_GROUND)**2))
    soft = .027*leg*_pulse(t)
    lower = .5*(excess+np.hypot(excess, soft))
    return np.minimum(.085*leg, lower)*_ease(t/.18)*_ease((1.-t)/.16)


def _steps(frames, tracks, offsets, leg):
    # A true step requires a deliberate horizontal FootIK displacement.
    # Moving the pelvis, stamping S or replaying an existing walk is not one.
    steps = np.stack([np.diff(offsets[r], axis=0) for r in contact_lock.FEET], axis=1)*_GROUND
    distances = _norm(steps)
    moving = np.argmax(distances, axis=1)
    stride = steps[np.arange(len(moving)), moving]
    gate = _ease((_norm(stride)/leg-.025)/.16)
    gate *= _ease((distances.max(1)-1.5*distances.min(1))/(leg*.055))
    for j,r in enumerate(contact_lock.FEET):
        if r in tracks and len(tracks[r]) > 3:
            locked = tracks[r][3]
            count = np.r_[0, np.cumsum(locked)]
            gate[(moving == j) & (count[frames[1:]+1] != count[frames[:-1]])] = 0.
    return moving, stride, gate


def _merge(result, frames, grid, extra, paths, fps):
    """Hold all authored poses exactly, even with staggered channel keys."""
    for role in sorted(set(result['keys']) | extra.keys()):
        track = result['keys'].get(role)
        times = np.asarray([row[0] for row in track], int) if track else np.empty(0, int)
        dynamic = extra.get(role)
        if dynamic is not None and np.max(np.abs(dynamic)) > 1.e-7:
            times = np.union1d(times, grid)
        else:
            dynamic = None
        if not len(times):
            continue
        times = np.union1d(times, frames[(frames >= times[0]) & (frames <= times[-1])])
        values = np.zeros((len(times), 3))
        if track:
            values = layers._sample(result, role, times)
            # Soften only boundaries inserted inside an existing neural curve.
            inserted = frames[np.max(abs(layers._sample(result, role, frames)), axis=1) > 1.e-8]
            if len(inserted):
                ix = np.searchsorted(inserted, times)
                distance = np.minimum(abs(times-inserted[np.maximum(0, ix-1)]),
                                      abs(times-inserted[np.minimum(len(inserted)-1, ix)]))
                values *= _ease(distance/max(1., .09*fps))[:, None]
        if dynamic is not None:
            for j in range(3):
                values[:, j] += np.interp(times, grid, dynamic[:, j])
        if role in paths:
            samples, gate, path = paths[role]
            fraction = np.interp(times, grid, gate)
            for j in (0, 2):
                values[:, j] += fraction*(np.interp(times, samples, path[:, j])-values[:, j])
        values[np.isin(times, frames)] = 0.
        if np.max(abs(values)) > 1.e-8:
            result['keys'][role] = [[int(f), *xyz] for f, xyz in zip(times, values.tolist())]
        else:
            result['keys'].pop(role, None)


def enhance(layer, fps, result, anchors, matrices, contacts, predict=None):
    """Add anticipation, a support shift, step clearance and passive follow-through."""
    if layer['mute'] or not layer['weight'] or not result['keys']:
        return result
    frames = np.asarray(sorted({k[0] for keys in layer['keys'].values() for k in keys}), int)
    if len(frames) < 2:
        return result
    gaps = np.diff(frames)
    if gaps.max() < 2:
        result['keys'].clear()
        return result
    grid = np.unique(np.concatenate([np.linspace(a, b, min(32, b-a)+1).round().astype(int)
                                     for a,b in zip(frames, frames[1:])]))
    if not {'LeftToeBase', 'RightToeBase'} <= anchors['roles'].keys():
        roles = anchors['roles'].copy()
        for side in _SIDES:
            roles.setdefault(side+'ToeBase', roles[side+'Foot'])
        anchors = dict(anchors, roles=roles)
    tracks = contact_lock.plan(anchors, contacts) if contacts else {}
    states = _poses(layer, frames, anchors, matrices, tracks)
    points, basis, change, offsets, turn, spin, mass, travel = states
    # A held edit on a moving capture is still a hold, even when the underlying
    # actor turns. Finger edits must not drive the rest of the body.
    motion = np.zeros(len(gaps), bool)
    for r in NAMES + ['Root'] + list(contact_lock.IK):
        if layer['keys'].get(r):
            motion |= np.any(np.diff(layers._sample(layer, r, frames), axis=0) != 0., axis=1)
    for value in [travel, turn, spin, *change.values()]:
        value[~motion] = 0.
    leg = _measure(anchors, ['UpLeg', 'Leg', 'Foot'])
    arm = _measure(anchors, ['Arm', 'ForeArm', 'Hand'])
    moving, stride, gate = _steps(frames, tracks, offsets, leg)
    hands = np.maximum(*[_norm(change[r]) for r in contact_lock.HANDS])
    features = np.clip(np.column_stack((gaps/(1.5*fps), _norm(stride)/leg, _norm(travel*_GROUND)/leg,
                                        abs(travel[:, 1])/leg, hands/arm, turn/np.pi)), 0., 1.)
    prediction = (np.asarray(predict(features), dtype=float) if predict is not None else
                  np.tile([.65, .52, .78, .65], (len(gaps), 1)))
    if prediction.shape != (len(gaps), 4) or not np.isfinite(prediction).all():
        raise ValueError('Invalid transition dynamics prediction.')
    anticipation, height, transfer, inertia = np.clip(prediction, 0., 1.).T
    seg = np.minimum(np.searchsorted(frames, grid, side='right')-1, len(gaps)-1)
    t = (grid-frames[seg])/gaps[seg]
    early = _pulse(t/.43)
    settle = _pulse((t-.57)/.43)
    load = _ease(t/.33)*_ease((1.-t)/.38)
    swing = (t-.12)/.78
    extra, paths = {}, {}

    # Start transferring the weight before the foot leaves the floor.
    planted = np.minimum(*[_support(tracks, r, frames) for r in contact_lock.FEET])
    # Counter the mass moving relative to the hips while keeping intended
    # root travel. During a step the stationary foot takes over this role.
    shift = _limit(.5*(change['Hips']-travel)*_GROUND, .04*leg)
    shift *= (planted*transfer*(1.-gate))[:, None]
    for j,r in enumerate(contact_lock.FEET):
        other = contact_lock.FEET[1-j]
        active = (moving == j)*gate
        support = _support(tracks, other, frames)
        toward = _transfer(points, other, mass)
        shift += _limit(toward*transfer[:, None], .09*leg)*(active*support)[:, None]
        if active.any() and layer['keys'].get(r+'IK'):
            role = r+'IK'
            # Hold the ground-plane position while loading and landing.
            samples = np.union1d(grid, np.asarray([k[0] for k in result['keys'].get(role, [])], int))
            ix = np.minimum(np.searchsorted(frames, samples, side='right')-1, len(gaps)-1)
            progress = _ease(((samples-frames[ix])/gaps[ix]-.12)/.78)
            origin = layers._sample(layer, role, frames)[ix]*layer['weight']
            goal = origin + 100.*stride[ix]*progress[:, None]
            paths[role] = samples, active[seg], goal-layers._sample(layer, role, samples)*layer['weight']
            lift = 100.*leg*(.02+.12*height[seg])*_pulse(swing)*active[seg]
            extra[role] = lift[:, None]*_UP

    # Move against the initiating impulse and settle past it before the end pose.
    impulse = travel + .25*gate[:, None]*stride
    windup = _limit(.10*impulse, .04*leg)*anticipation[:, None]
    windup *= 1.-.55*gate[:, None]*_GROUND
    dip = .026*leg*gate*transfer
    root = shift[seg]*load[:, None] + windup[seg]*(.55*settle-early)[:, None]
    root[:, 1] -= dip[seg]*(early+.65*settle)
    for j, side in enumerate(_SIDES):
        lift = extra.get(side+'FootIK')
        if lift is not None:
            active = (moving[seg] == j)*gate[seg]
            root[:, 1] -= active*_cushion(anchors, points, side, seg, t, swing, root, .01*lift)
    extra['Root'] = root*100.

    def passive(role, axis, degrees, envelope):
        # A full-pose key also writes zeroes on untouched channels.
        if any(any(row[1:]) for row in layer['keys'].get(role, ())):
            return
        local = basis[role][:-1]
        local = local / np.maximum(np.linalg.norm(local, axis=1, keepdims=True), 1.e-12)
        response = np.einsum('ni,nij->nj', _limit(axis), local)
        strength = inertia + .10*gate*(1.-inertia) if role.endswith('Arm') else inertia
        extra[role] = response[seg]*(degrees*strength[seg]*envelope)[:, None]

    # Convert world-space inertia into the actual local axes, including native
    # FBX bone roll. Avoid disturbing an arm carrying a constrained handle.
    lag = _pulse(t/.69)-.55*settle
    effort = (travel+.5*stride*gate[:, None])/leg
    passive('Spine1', np.cross(_UP, 3.*effort)-.5*spin, 6., lag)
    passive('Neck', np.cross(_UP, -3.*effort)-spin, 6., _pulse(t/.8)-.5*settle)
    for j,side in enumerate(_SIDES):
        wrist, elbow = side+'Hand', side+'ForeArm'
        free = 1.-_support(tracks, wrist, frames)
        delay = change[wrist]/arm + effort
        walk = stride*(gate*np.where(moving == j, 1., -1.))[:, None]/leg
        for role, degrees, vector, envelope in [
                (side+'Arm', 12., effort+2.*walk, load),
                (elbow, 12., delay+walk, lag)]:
            link = points[wrist][:-1]-points[role][:-1]
            link /= np.maximum(_norm(link)[:, None], 1.e-8)
            passive(role, np.cross(link, -vector)*free[:, None], degrees, envelope)
    _merge(result, frames, grid, extra, paths, fps)
    return result
