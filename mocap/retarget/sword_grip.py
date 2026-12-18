"""Aim a long, hand-driven blade before the common wrist and finger solve.

The leading socket's +Y points to the thumb, +Z to the knuckles. The two
grip slots stay in their original order throughout a change of hands.
"""
import math

import numpy as np

from .full_body_ik import _unit, _turn


def _smooth(t):
    t = min(1.,max(0.,float(t)))
    return t*t*(3.-2.*t)


def _reach(anchors, lead, point, shoulder, socket, axis):
    """Bias a stretched guard towards the reach, leaving folded arms free."""
    side = ('Left','Right')[lead]
    roles = anchors['roles']
    a,b,w = [anchors['bind'][roles[side+name],:3,3] for name in ('Arm','ForeArm','Hand')]
    hand = _unit(socket[:3,2],np.zeros(3))
    arm = np.linalg.norm(b-a)+np.linalg.norm(w-b)
    if arm<1.e-6:
        return axis
    reach = point-shoulder
    length = np.linalg.norm(reach)
    direction = _unit(reach,axis)
    # The palm centre is beyond the wrist. Use rig proportions rather than
    # the blade's length. A flexed or reversed wrist must not be forced out.
    straight = _smooth((length/arm-.95)/.18)
    aligned = _smooth((direction@hand-.52)/.36)
    # Rotate in the palm plane. Turning the whole forearm around the axis
    # to point at the shoulder would introduce unwanted roll.
    tilt = math.atan2(max(0.,direction@hand),direction@axis)
    angle = min(math.radians(42.),.55*tilt)*straight*aligned
    return _unit(axis*math.cos(angle)+hand*math.sin(angle),axis)


def _towards(axis, target, limit):
    cross = np.cross(axis,target)
    norm = np.linalg.norm(cross)
    if norm<1.e-8:
        return np.zeros(3)
    angle = min(limit,math.atan2(norm,axis@target))
    return cross*(angle/norm)


def wrist_offset(anchors, prop, lead):
    """Wrist-to-grip vector in the unedited socket's own coordinates."""
    from .prop_motion import HANDS, _basic_hands
    h = HANDS[lead]
    socket = _basic_hands(anchors,prop,lead)[h][0]
    wrist = anchors['bind'][anchors['roles'][h],:3,3]
    return socket[:3,:3].T @ (socket[:3,3]-wrist)


def _guard(shoulder, elbow, wrist, socket, axis):
    """A forward guard follows the forearm, easing back to a folded palm."""
    upper = np.linalg.norm(elbow-shoulder)
    lower = np.linalg.norm(wrist-elbow)
    if min(upper,lower)<1.e-6:
        return np.zeros(3)
    fore = (wrist-elbow)/lower
    reach = wrist-shoulder
    extension = np.linalg.norm(reach)/(upper+lower)
    hand = _unit(socket[:3,2],np.zeros(3))
    # A lowered forearm needs less tilt. Use its knuckle direction as it
    # approaches vertical, where a horizontal bearing is ill-conditioned.
    low = _smooth((-fore[1]-.28)/.56)
    straight = _smooth((extension-.81)/(.17-.055*low))
    target = _unit((1.-low)*(fore+.5*_unit(reach,fore))+1.5*low*hand,fore)

    # During recovery the elbow bends before the hand rolls back. Keep the
    # forward bias while the forearm lies in the thumb/knuckle plane and
    # points toward the thumb. A folded or turned-away fist opts out.
    facing = axis@fore
    plane = _smooth((.44-abs(socket[:3,0]@fore))/.36)
    guard = plane*_smooth((facing-.09)/.18)*_smooth((fore[1]+.5)/.5)
    guard *= _smooth((extension-.4)/.2)
    confidence = _smooth((hand@fore-.4)/.45)*_smooth((facing+.35)/.48)
    amount = straight+(1.-straight)*.88*guard
    swing = confidence*amount*(1.-.3*low)*_towards(axis,target,math.radians(56.))
    # A strong thrust can already have a bent wrist. Ease off the *extra*
    # tilt near 60 degrees of forearm-to-knuckle flexion, with room for
    # the subsequent IK pass. Never force a captured bend in reverse.
    bend = math.acos(min(1.,max(-1.,fore@(_turn(swing)@hand))))
    excess = bend-math.radians(60.)
    ease = .5*(excess+math.hypot(excess,math.radians(3.)))
    return swing*max(0.,1.-1.05*ease/max(np.linalg.norm(swing),1.e-7))


def aim(anchors, prop, sockets, arms, basis, center, weights, lead, *, elbow=None):
    """Use both hands when supported and rotate about the active grip."""
    first = int(prop['keys'][0][1].endswith('right'))
    half = .005*prop['spacing_cm']
    axis = basis[:,1]
    palm = sockets[lead][:3,3]
    support = float(min(weights))
    rotation = np.zeros(3)
    lever = None
    if support<1.:
        if prop.get('grip_solver',0)>=3 and elbow is not None:
            lever = sockets[lead][:3,:3] @ wrist_offset(anchors,prop,lead)
            rotation += (1.-support)*_guard(arms[lead],elbow,palm-lever,sockets[lead],axis)
        else:
            single = _reach(anchors,lead,palm,arms[lead],sockets[lead],axis)
            rotation += (1.-support)*_towards(axis,single,math.radians(42.))
    if support>0.:
        ray = sockets[first][:3,3]-sockets[1-first][:3,3]
        span = np.linalg.norm(ray)
        target = _unit(ray,axis)
        # Confidence falls continuously when the fists coincide or cross.
        # In particular, never infer an end swap from a near-zero baseline.
        reliable = _smooth((span-.015)/.045)*max(0.,axis@target)**2
        rotation += support*reliable*.9*_towards(axis,target,math.radians(45.))
    turn = _turn(rotation)
    result = turn @ basis
    pivot = half if first==lead else -half
    origin = center+pivot*(axis-result[:,1])
    if lever is not None:
        # Rotate the clenched hand and its handle around the captured wrist.
        # The shared midpoint takes over continuously at a two-hand contact.
        origin += turn@lever-lever
    middle = .5*(sockets[0][:3,3]+sockets[1][:3,3])
    return result,origin+support*(middle-origin)
