"""Clear a passage between the thumb and fingers before a moving rod arrives.

Work on the existing baked finger curves. A release plays the same preparation
in reverse. The seated poses themselves belong to the fitted grasp.
"""
import numpy as np

from .full_body_ik import Approach, _basis, _quat, _swing, _turn, _weighted_turn
from .grip_alignment import _runs, _unit


_DIGITS = ('Thumb', 'Index', 'Middle', 'Ring', 'Pinky')


def _palm(anchors, role):
    roles, bind = anchors['roles'], anchors['bind']
    names = [role+digit+str(i) for digit in _DIGITS for i in (1, 2, 3)]
    if not all(name in roles for name in names):
        return None
    ids = np.asarray([roles[name] for name in names])
    parents = np.asarray(anchors['parents'])[ids]
    if np.any(parents < 0):
        return None
    wrist = roles[role]
    roots = bind[ids[3::3], :3, 3]
    forward = _unit(roots[1:3].mean(0)-bind[wrist,:3,3])
    across = roots[0]-roots[-1]
    normal = np.cross(forward, across)
    if np.linalg.norm(normal) < 1.e-5:
        return None
    normal = _unit(normal)*(1. if role == 'LeftHand' else -1.)
    # Keep both the palm normal and the thumb opening axis in the native
    # wrist frame. Bone roll and the hand's world orientation vary by rig.
    inverse = _basis(bind[wrist,:3,:3]).T
    local = _basis(bind[parents,:3,:3]).transpose(0,2,1) @ _basis(bind[ids,:3,:3])
    return (wrist, np.linalg.norm(across), inverse @ normal,
            inverse @ np.cross(forward, normal), names, ids, parents, local)


def _fingers(palm, pose, amount, thumb):
    wrist, _, _, axis, names, ids, parents, rest = palm
    current = _basis(pose[ids,:3,:3])
    undo = current.transpose(0,2,1) @ _basis(pose[parents,:3,:3]) @ rest
    # The rest thumb points across the opening on some rigs. Rotating it
    # straight to rest would sweep its tip through the cylinder.
    direction = _basis(pose[wrist,:3,:3]) @ axis
    result = {}
    for j, name in enumerate(names):
        if j < 3:
            angle = np.deg2rad((12., 20., 8.)[j])*thumb
            turn = _turn((current[j].T @ direction)*angle)
        else:
            turn = _weighted_turn(np.eye(3), undo[j], amount)
        result[name] = _quat(turn)
    return result


def _passage(palm, surface, poses, track, lead, edge, step, count):
    wrist, width, normal = palm[:3]
    shaft = surface[0]
    frame = edge+step
    first, second = shaft[[edge,frame]].astype(float)
    # At the beginning or end of a detection the rod may have disappeared
    # or jumped to a different position. Never chase it across the scene.
    if (min(first[6], second[6]) <= 0. or np.linalg.norm(first[:3]-second[:3]) > 2.*width
            or frame not in lead or lead[frame][0] != edge):
        return
    n, m = _unit(first[3:6]), _unit(second[3:6])
    if abs(n @ m) < .85:
        return
    m *= np.sign(n @ m)
    carry = _swing(n, m)
    position, rotation = track[0][edge], track[1][edge]
    opening = carry @ rotation
    # Start by moving away from the rod along the palm normal, preserving
    # the existing approach along the rod. Never slide the hand off an end.
    goal = second[:3] + carry @ (position-first[:3]) - .48*width*(opening @ normal)
    p = poses[:,wrist,:3,3]
    _, old, _, strength = lead[frame]
    along = (p[0]+strength*(old-p[0])-goal) @ m
    goal += m*np.clip(along, -.6*width, .6*width)
    if np.linalg.norm(goal-position) > 1.6*width:
        return
    offset = goal-p[0]
    swing = opening @ _basis(poses[0,wrist,:3,:3]).T
    # Carry the first sample's velocity into the free part of the curve,
    # easing back to the captured motion without a stop at the seam.
    velocity = goal-position-(p[1]-p[0])
    velocity *= min(1., 10.*width/(count*max(np.linalg.norm(velocity), 1.e-10)))
    for j, pose in enumerate(poses):
        t = 1.-j/count
        weight = t*t*(3.-2.*t)
        pos = p[j]+offset+.85*velocity*j*t*t
        turn = Approach(swing @ _basis(pose[wrist,:3,:3]), swing)
        fade = min(1., (count-j)/(count-1))
        fade = fade*fade*(3.-2.*fade)
        fingers = _fingers(palm, pose, (.39 if not j else .66)*fade, fade)
        yield edge+step*(j+1), (edge, pos, turn, weight), fingers


def prepare(anchors, matrices, cache, fps):
    """Cache only the free samples next to a continuous, fitted rod track."""
    surface = cache.get('surface')
    result = {}
    if surface is None:
        return result
    shaft, _, hands = surface
    for role in hands:
        palm = _palm(anchors, role)
        if palm is None:
            continue
        seated, lead = cache['clearance'][role]
        track = cache['grip'][role]
        for start, stop in _runs(~seated):
            room = (stop-start-1)//2 if start and stop < len(shaft) else stop-start
            count = min(round(.15*fps), room)
            if count < 3:
                continue
            for edge, step in ((start-1, 1), (stop, -1)):
                if not 0 <= edge < len(shaft):
                    continue
                ids = edge+step*np.arange(1,count+1)
                if not np.all(shaft[ids,6] > 0.):
                    continue
                poses = matrices[ids,:-1] @ anchors['bind']
                for f, target, fingers in _passage(palm, surface, poses, track, lead, edge, step, count):
                    lead[f] = target
                    result.setdefault(f, {})[role] = (edge, fingers)
    return result


def changes(frame, anchors, profile):
    config = profile.get('contacts')
    if not config or not config['grip']:
        return {}
    result = {}
    for role, (edge, fingers) in anchors['_contacts'].get('opening', {}).get(frame, {}).items():
        if not any(a <= frame < b or a <= edge < b for a,b,_ in config['edits'].get(role, ())):
            result.update(fingers)
    return result
