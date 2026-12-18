"""Support palm and finger targets for an animated magazine, in Y-up metres."""
import numpy as np

from . import prop_hands, prop_motion
from .full_body_ik import _basis, _turn, _weighted_turn


def _section(v, f, height):
    """Horizontal cut through the actual triangles, including sparse box meshes."""
    edges = v[f[:,[0,1,1,2,2,0]].reshape(-1,2)]
    a,b = edges.transpose(1,0,2)
    keep = (a[:,1]<height)!=(b[:,1]<height)
    if not keep.any():
        return (v.max(0)+v.min(0))*.5,np.ptp(v,axis=0)
    start = a[keep]
    d = b[keep]-start
    points = start+d*((height-start[:,1])/d[:,1])[:,None]
    return (points.max(0)+points.min(0))*.5,np.ptp(points,axis=0)


def _grip(anchors, prop, j):
    """Reach around the broad faces, thumb up, below the insertion opening."""
    from . import magazine
    from .prop_mesh import placement_key
    from .prop_surface import fit
    hand = prop_motion.HANDS[j]
    key = (j,prop.get('custom',{}).get('data'),prop['kind'],prop['length_cm'],prop['spacing_cm'],
           prop['diameter_mm'],placement_key(prop['placement']) if 'placement' in prop else None)
    cached = anchors.get('_magazine_grasp')
    if cached is not None and cached[0]==key:
        return cached[1]
    v,f,_ = magazine.geometry(prop)
    height = np.ptp(v[:,1])
    center,size = _section(v,f,v[:,1].min()+.39*height)
    low,_ = _section(v,f,v[:,1].min()+.20*height)
    high,_ = _section(v,f,v[:,1].min()+.62*height)
    axis = high-low
    tilt = np.clip(np.arctan2(axis[2],axis[1]),-.55,.55)
    local = np.eye(4)
    local[:3,:3] = _turn(np.array([tilt,0.,0.])) @ _turn(np.array([0.,-.25 if j==0 else .25,0.]))
    local[:3,3] = center
    diameter = float(np.clip((size[0]+size[2]*np.cos(tilt))*.53*1000.,24.,70.))
    pair = prop_hands.prepare(anchors,diameter,only=hand)[hand]
    # In the seated pose both the magazine and surrounding prop are present.
    # Fit once there, then carry the exact same local curls through the lift.
    pair = fit(anchors,hand,pair,prop,magazine.socket(prop) @ local,diameter)
    result = pair,local,diameter
    anchors['_magazine_grasp'] = key,result
    return result


def _target(bind, socket, world):
    rot = world[:3,:3] @ socket[:3,:3].T
    return world[:3,3]+rot @ (bind[:3,3]-socket[:3,3]),rot @ bind[:3,:3]


def _mix(a,b,t):
    p,r = a
    q,s = b
    return p+t*(q-p),_weighted_turn(_basis(r),s,t) @ r


def _blend_fingers(base, edits, t):
    for role,rot in edits.items():
        current = base.get(role,np.array([1.,0.,0.,0.]))
        q = current+t*((rot if current @ rot>=0. else -rot)-current)
        base[role] = q/np.linalg.norm(q)


def _free(posed, wrist, bind, goal):
    original = posed[wrist] @ bind
    free = original[:3,3],original[:3,:3]
    if goal is None:
        return free
    p,r,w = goal
    return _mix(free,(p,r if r is not None else free[1]),w)


def constrain(posed, frame, anchors, profile, goals, fingers, basis, center, lead):
    """Replace only the receiving hand, independent of playback order."""
    from . import magazine
    prop = profile['prop']
    event = prop['reload']
    j = event['hand']
    if j==lead:
        return
    hand = prop_motion.HANDS[j]
    fps = profile.get('contacts',{}).get('fps',30.)
    pickup,seat,release = event['pickup'],event['seat'],event['release']
    # A spare can be picked up before the first magazine is dropped. Use
    # the actual free-hand interval, not the other object's release time.
    start = pickup-max(3,round(.33*fps))
    end = release+max(3,round(.22*fps))
    if frame<=start or frame>=end:
        return
    if frame<pickup:
        if prop_motion.mode(prop,frame).startswith('both'):
            return
        start = max(start,max(f for f,_ in prop['keys'] if f<=pickup)-1)
        if frame<=start:
            return
    stop = next((f for f,mode in prop['keys'] if f>release and mode.startswith('both')),None)
    return_to_grip = stop is not None and stop<=end
    if return_to_grip:
        end = stop
    if frame>=end:
        return
    wrist = anchors['roles'][hand]
    bind = anchors['bind'][wrist]
    weapon = np.eye(4)
    weapon[:3,:3],weapon[:3,3] = basis,center
    fitted,local,diameter = _grip(anchors,prop,j)
    cached = anchors.get('_magazine_current')
    if cached and cached[0] is prop and cached[1]==frame:
        magazine_world = cached[2]
    else:
        magazine_world = magazine.new_transform(posed,frame,anchors,prop,weapon)
    socket = magazine_world @ local
    held = _target(bind,fitted[0],socket)
    point,rotation = held
    smooth = prop_motion._smooth
    side = 1.-2.*j
    weight = 1.
    turns = fitted[1]
    if frame<pickup:
        # Approach from the thumb side with the fingers already open.
        t = (frame-start)/max(1,pickup-start)
        weight = smooth(t)
        close = smooth((t-.58)/.42)
        lift = socket[:3,:3] @ np.array([side*.134,-.024,-.020])*(1.-close)
        free = _free(posed,wrist,bind,goals.get(hand))
        point,rotation = _mix(free,(point+lift,rotation),weight)
        turns,_ = prop_hands.release(anchors,hand,fitted,.76+.24*close,diameter)
    elif frame>seat:
        # A support wrist has only a few frames to cross to the fore-end.
        # Start unwrapping before the final finger leaves the magazine.
        depart = max(seat,release-max(1,round(.065*fps)))
        t = smooth((frame-depart)/max(1,end-depart))
        arc = np.sin(np.pi*t)
        turns,_ = prop_hands.release(anchors,hand,fitted,1.-.24*arc,diameter)
        if return_to_grip:
            front = prop_motion._hands(anchors,prop,lead)[hand]
            slot,d = prop_motion.grip_contact(prop,j,lead)
            dest = _target(bind,front[0],weapon @ slot)
            other,_ = prop_hands.release(anchors,hand,front,1.-.24*arc,d)
            turns = dict(turns)
            _blend_fingers(turns,other,t)
        else:
            dest = _free(posed,wrist,bind,goals.get(hand))
            weight = 1.-t
        point,rotation = _mix(held,dest,t)
        # Clear the lip along the fore-end before winding in the fingertips.
        point += basis @ np.array([side*.114,-.061,.088*t*t if return_to_grip else 0.])*arc
    goals[hand] = point,rotation,1.
    _blend_fingers(fingers,prop_motion._fingers(anchors,posed,turns,1.),weight)
