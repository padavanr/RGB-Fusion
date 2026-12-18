"""Filter the rigid control before solving wrists, fingers and the stock.

Use only source poses around the requested time. No dependence on playback
order or previous take. Transfer the correction, not the sampled pose, so
that the animator's own edits still move the control.
"""
import numpy as np

from .full_body_ik import _basis, _weighted_turn


def stabilise(anchors,profile,frame,fps,basis,center):
    from .contact_lock import frames_for
    from .prop_motion import constrain
    prop = profile['prop']
    cache = anchors.get('_prop_steady')
    if cache is None or cache[0] is not prop or cache[1]!=fps:
        cache = (prop,fps,{})
        anchors['_prop_steady'] = cache
    poses = cache[2]
    # Do not blur a keyed handoff or a deliberate manual reference.
    handheld = prop['motion']=='follow'
    wrist = 0.
    if (handheld and prop.get('grip_solver',0)>=3 and prop['kind']=='sword'
            and prop['length_cm']>50. and 'custom' in prop and 'track' not in prop):
        from .prop_motion import timing
        wrist = 1.-min(timing(anchors,prop,fps)[frame,:2])
    radius = max(2,min(6,round((.10+.04*wrist if handheld else .083)*fps)))
    lo,hi = 0,prop.get('drop_frame',anchors['frames']-1)
    for k,_ in prop['keys']:
        if k<=frame:
            lo = k
        else:
            hi = min(hi,k-1)
            break
    track = prop.get('track',{})
    auto = track.get('automatic',())
    for k,*_ in track.get('marks',()):
        if k not in auto:
            if k<=frame:
                lo = max(lo,k)
            if k>=frame:
                hi = min(hi,k)
    radius = min(radius,frame-lo,hi-frame)
    if radius<1:
        return basis,center
    # Keep one small neighbourhood while playing or scrubbing.
    if len(poses)>48:
        for i in list(poses):
            if abs(i-frame)>radius+2:
                del poses[i]
    frames = None
    neighbourhood = range(frame-radius,frame+radius+1)
    from .animation_layers import _deltas, _pose
    active = dict(layers=[layer for layer in profile['layers']
                          if layer['name'].startswith('Pulse Auto') and layer['keys'].get('Root')])
    for i in neighbourhood:
        # Compare the evaluated shift, not layer identity. Editing an existing
        # key, muting, undo and changing weight can all reuse the same lists.
        shifts = _deltas(active,i,{'Root'})
        key = tuple(shifts.get('Root',()))
        if i not in poses or poses[i][0]!=key:
            if frames is None:
                frames = frames_for(anchors)
            source = frames[i]
            if shifts:
                # The root has already been cleaned on a new capture.
                # Estimate the remaining jitter in this corrected space.
                source = _pose(source,i,anchors,shifts)
            poses[i] = key,constrain(source,i,anchors,profile,{},probe=True)
    rotations,points = (np.array(seq) for seq in zip(*(poses[i][1] for i in neighbourhood)))
    sigma = max(.91,(.05+.017*wrist if handheld else .042)*fps)
    weights = np.exp(-.5*(np.arange(-radius,radius+1)/sigma)**2)
    weights /= weights.sum()
    # Limit correction under fast action. The projection to SO(3) keeps
    # the whole assembly rigid. Both hands are solved from it afterwards.
    r,p = poses[frame][1]
    smooth = _basis(np.einsum('t,tij->ij',weights,rotations))
    if handheld and np.linalg.det(smooth)<0.:
        return basis,center
    distance = np.linalg.norm(smooth-r)
    limit = .20 if handheld else .13
    turn = _weighted_turn(r,smooth,min(.94,limit/max(distance,1.e-7)))
    if handheld:
        # Smooth the orientation around the active hand or midpoint. Do
        # not delay the path of a strike or smooth away a hand edit.
        from .prop_motion import timing, _slot, _rotation
        hands = timing(anchors,prop,fps)[frame]
        pivot = _slot(prop,int(hands[2]))*(1.-min(hands[:2]))
        direction = _rotation(prop['angles']).T
        axis = basis @ direction[:,1]
        if wrist:
            from .prop_motion import _grasp
            from .sword_grip import wrist_offset
            lead = int(hands[2])
            lever = basis @ direction @ _grasp(prop,lead) @ wrist_offset(anchors,prop,lead)
            center = center+wrist*(turn@lever-lever)
        return turn@basis,center+pivot*(axis-turn@axis)
    shift = weights@points-p
    shift *= min(.92,.018/max(np.linalg.norm(shift),1.e-7))
    return turn@basis,center+shift
