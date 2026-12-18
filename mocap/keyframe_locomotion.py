"""Plan alternating steps for a standalone Y-up pose clip.

Generate ordinary, editable layer keys. Reconstruction takes never enter this
path. FootIK is measured in cm from the original support, not from moving hips.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from .keyframe_dynamics import _ease, _measure
from .retarget import animation_layers as layers, contact_lock

_UP = np.array([0., 1., 0.])
_GROUND = 1.-_UP
_SIDES = ('Left', 'Right')


def _unit(v, fallback):
    length = np.linalg.norm(v)
    return v / length if length > 1.e-7 else fallback


def _swing(v, target):
    """Shortest rotation from a bind limb to a batch of desired directions."""
    axis = np.cross(v, target)
    sine = np.linalg.norm(axis, axis=1)
    angle = np.arctan2(sine, target @ v)
    return Rotation.from_rotvec(axis*(angle/np.maximum(sine, 1.e-8))[:, None])


def _arms(points, axes, side, across, forward, phase, running):
    # Work in world axes first. Imported FBX bone roll varies across rigs.
    sign = 1. if side == 'Left' else -1.
    arm, elbow, hand = [side+s for s in ('Arm', 'ForeArm', 'Hand')]
    upper = _unit(points[elbow]-points[arm], sign*across)
    lower = _unit(points[hand]-points[elbow], sign*across)
    amplitude = .73 if running else .39
    angle = -sign*phase*amplitude - (.43 if running else .18)
    flex = (.58 if running else .26) - sign*phase*(.14 if running else .09)
    # Opposite arms drive the stride. Relax out of an A/T pose during travel.
    def direction(a):
        return (np.sin(a)[:, None]*forward - np.cos(a)[:, None]*_UP + sign*.16*across)

    first = _swing(upper, direction(angle))
    second = _swing(lower, first.inv().apply(direction(angle+2.*flex)))
    for role, turn in ((arm, first), (elbow, second)):
        basis = axes[role]
        local = basis.inv()*turn*basis
        yield role, local


def _path(grid, distance, direction, leg, across, run, left, count):
    """Place a support at every beat, with partial strides at start and stop."""
    u = grid*count
    sidestep = abs(direction @ across) > .58
    stride = distance/(count-1)
    # Constant speed through the middle, zero velocity at both authored poses.
    along = np.where(u < 1., .5*u**2,
                     np.where(u > count-1, count-1-.5*(count-u)**2, u-.5))
    root = (along*stride)[:, None]*direction
    if sidestep:
        # A lead-and-close pair advances both feet by the same amount.
        # Keep the hips midway between them even on a narrow stance.
        ramp = .38
        travel = np.where(u < ramp, .5*u**2/ramp, np.where(u > count-ramp,
                          count-ramp-.5*(count-u)**2/ramp, u-.5*ramp))
        root = (travel*(distance/(count-ramp)))[:,None]*direction
    fade = _ease(u/.92)*_ease((count-u)/.92)
    support = np.sin(np.pi*u)*(1. if left else -1.)
    sway = .017 if sidestep else (.022 if run else .057)
    root -= (support*fade*leg*sway)[:, None]*across
    feet = np.zeros((2, len(grid), 3))
    # Walking has double support. Running overlaps the swings, creating flight.
    edge = -.19 if run else .085
    for i in range(count):
        j = (i+int(not left)) % 2
        a = i + (max(.035, edge) if not i else edge)
        b = i+1 - (max(.035, edge) if i == count-1 else edge)
        phase = np.clip((u-a)/(b-a), 0., 1.)
        width = 2.*distance/count if sidestep else stride*(1 if i in (0, count-1) else 2)
        lift = min(leg*(.245 if run else .094), (.26 if run else .16)*width)
        # Delay the ankle behind the knee on the running recovery.
        progress = _ease(phase - (.115 if run else .04)*np.sin(np.pi*phase)**2)
        feet[j] += (progress*width)[:, None]*direction
        feet[j,:,1] += lift*np.sin(np.pi*phase)**2
    # Lower the pelvis under load. It rises between contacts during a run.
    pulse = np.cos(np.pi*u)**2
    root[:,1] = leg*fade*((-.095+.107*pulse) if run else (-.023-.041*pulse))
    return root, feet, fade, support


def _blocked(source, contacts, first, last):
    for role in contact_lock.FEET:
        if any(pin is not None and start <= last and first < end
               for start,end,pin in contacts.get('edits', {}).get(role, ())):
            return True
        side = role[:-4]
        for part in ('FootIK', 'Foot', 'ToeBase', 'UpLeg', 'Leg'):
            track = source['keys'].get(side+part)
            if not track:
                continue
            if (any(any(layers.value(source, side+part, f)) for f in (first, last))
                    or any(first < row[0] < last and any(row[1:]) for row in track)):
                return True
    return False


def _pack(times, data, sparse=False):
    # Drop only interior holds. This keeps planted contacts exact during export.
    data = np.round(data, 5)
    change = np.any(np.diff(data, axis=0) != 0., axis=1)
    keep = np.r_[True, change] | np.r_[change, True]
    if sparse:
        # A long clip's two IK curves and Root keep full temporal resolution.
        # Sample secondary motion at half rate, retaining all hold boundaries.
        keep[1:-1:2] &= ~(change[:-1:2] & change[1::2])
        keep |= np.all(data == 0., axis=1) & (np.r_[True,change] | np.r_[change,True])
    return [[int(f), *xyz] for f,xyz in zip(times[keep], data[keep].tolist())]


def apply(source, fps, result, anchors, matrices, profile, mode):
    """Amend a neural overlay in place and report the gait of each moving leg of the path."""
    root_keys = source['keys'].get('Root', ())
    if (mode == 'off' or len(root_keys) < 2 or source['mute'] or not source['weight']
            or not result['keys']):
        return []
    contacts = profile.get('contacts', {})
    leg = _measure(anchors, ['UpLeg', 'Leg', 'Foot'])
    if leg < .02:
        return []
    base = matrices[0][:-1] @ anchors['bind']
    points = {r: base[i,:3,3] for r,i in anchors['roles'].items()}
    axes = {}
    for r in ('Spine1','Spine2','Neck','LeftArm','LeftForeArm','RightArm','RightForeArm'):
        m = base[anchors['roles'][r],:3,:3]
        axes[r] = Rotation.from_matrix(m/np.maximum(1.e-10, np.linalg.norm(m, axis=0)))
    across = _unit((points['LeftUpLeg']-points['RightUpLeg'])*_GROUND, np.array([1.,0.,0.]))
    forward = np.cross(across, _UP)
    jobs = []
    left = True
    for a,b in zip(root_keys, root_keys[1:]):
        start, end = a[0], b[0]
        delta = np.subtract(b[1:],a[1:])*_GROUND*source['weight']*.01
        distance = np.linalg.norm(delta)
        seconds = (end-start)/fps
        if (end-start < 4 or distance < (.21 if mode == 'auto' else .075)*leg
                or _blocked(source, contacts, start, end)):
            continue
        speed = distance / seconds
        direction = delta / distance
        lateral = float(direction @ across)
        running = mode == 'run' or (mode == 'auto' and speed > 2.25*leg and distance > .85*leg)
        # Bound stride by leg reach and by the samples available for foot lift.
        reach = (1.22 if running else .74)*leg
        cadence = (3.15 if running else 1.88)*np.sqrt(.9/leg)
        count = max(2, 1+int(np.ceil(distance/reach)),
                    min(round(seconds*cadence), 1+int(distance/(.36*leg))))
        count = min(count, max(2, (end-start)//2))
        if abs(lateral) > .58:
            left = lateral > 0.
            pairs = max((count+1)//2, int(np.ceil(distance/(leg*(.85 if running else .68)))))
            count = 2*min(pairs, (end-start)//4)
        jobs.append((start,end,distance,direction,running,left,count))
        if count % 2:
            left = not left
    if not jobs:
        return []

    first, last = root_keys[0][0], root_keys[-1][0]
    times = np.arange(first,last+1)
    source_root = layers._sample(source,'Root',times)*source['weight']
    tracks = result['keys']
    paths = {}
    def curve(role):
        if role not in paths:
            paths[role] = (layers._sample(result, role, times) if tracks.get(role)
                           else np.zeros((len(times),3)))
        return paths[role]

    free = np.ones((len(times),2))
    if profile.get('prop'):
        from .retarget.prop_motion import timing
        free -= timing(anchors,profile['prop'],fps)[times,:2]
    for j, hand in enumerate(contact_lock.HANDS):
        for a,b,target in contacts.get('edits',{}).get(hand,()):
            if target is not None:
                free[(times >= a) & (times < b),j] = 0.
    allowed = {r for r in axes if not any(any(row[1:]) for row in source['keys'].get(r,()))}
    for side in _SIDES:
        if any(any(row[1:]) for name in ('Arm','ForeArm','Hand','HandIK')
               for row in source['keys'].get(side+name,())):
            allowed.difference_update((side+'Arm',side+'ForeArm'))

    planted = np.zeros((2,len(times),3))
    previous = first
    held = source_root[0]*_GROUND
    for start,end,distance,direction,run,left,count in jobs:
        span = slice(start-first,end-first+1)
        grid = np.linspace(0.,1.,end-start+1)
        root, feet, fade, rhythm = _path(grid,distance,direction,leg,across,run,left,count)
        origin = source_root[start-first]*_GROUND
        if start > previous:
            planted[:,previous-first:start-first] = np.linspace(held, origin, start-previous, endpoint=False)
        planted[:,span] = origin+100.*feet
        held = source_root[end-first]*_GROUND
        previous = end

        # Respect the reachable length of both legs before the full-body IK pass.
        for j,side in enumerate(_SIDES):
            ankle = points[side+'Foot']
            thigh = points[side+'UpLeg']
            length = _measure(anchors, ['UpLeg','Leg','Foot'], (side,))
            offset = thigh-ankle + root-feet[j]
            horizon = np.linalg.norm(offset*_GROUND, axis=1)
            limit = np.sqrt(np.maximum(0., (length*(1.-.006*fade))**2-horizon**2))
            excess = offset[:,1]-limit
            root[:,1] -= .5*(excess+np.hypot(excess, .01*leg*fade))*_ease(fade*5.)
        root[[0,-1],1] = 0.
        current = curve('Root')[span]
        current[:,[0,2]] = (origin+100.*root-source_root[span])[:,[0,2]]
        current[:,1] = 100.*root[:,1]

        # Swing both arms opposite to the advancing leg. Avoid a sudden
        # shoulder rotation on a short move with only a few frames.
        strength = min(1., distance/(.82*leg), (end-start)/(.65*fps))
        relax = _ease(grid/.26)*_ease((1.-grid)/.26)*strength
        phase = (1. if left else -1.) * -np.cos(np.pi*grid*count)
        for j,side in enumerate(_SIDES):
            for role, rotation in _arms(points,axes,side,across,forward,phase,run):
                if role in allowed:
                    scale = (relax*free[span,j])[:,None]
                    curve(role)[span] = Rotation.from_rotvec(rotation.as_rotvec()*scale).as_euler('xyz',degrees=True)
        for role,tilt,twist,roll in [('Spine1',.16 if run else .058,.085,.025),
                                     ('Spine2',.065 if run else .028,.078,.018),
                                     ('Neck',-.078 if run else -.04,-.11,-.03)]:
            if role in allowed:
                world = np.cross(_UP,direction)*tilt + phase[:,None]*_UP*twist + rhythm[:,None]*forward*roll
                turn = axes[role].inv().apply(world)*(fade*strength)[:,None]
                curve(role)[span] = Rotation.from_rotvec(turn).as_euler('xyz',degrees=True)
    planted[:,previous-first:] = held
    for j,r in enumerate(contact_lock.FEET):
        curve(r+'IK')[:] += planted[j]
    for role,data in paths.items():
        old = tracks.get(role,[])
        sparse = len(times) > 3600 and role in axes
        rows = [k for k in old if k[0]<first] + _pack(times,data,sparse) + [k for k in old if k[0]>last]
        if any(any(k[1:]) for k in rows):
            tracks[role] = rows
        else:
            tracks.pop(role,None)
    return ['run' if job[4] else 'walk' for job in jobs]
