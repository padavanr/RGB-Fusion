"""Use both forearms for shaft roll and keep the grip through handoffs.

The armature and the FBX evaluate the same source-relative correction at
any playhead position. No previous-frame state or image tracker is used.
"""
import numpy as np

from .full_body_ik import STAFF_SWIVEL, _basis, _swing, _weighted_turn


def exchanges(keys, close, apart, excess, fps):
    """Refine short releases only after an established two-handed hold."""
    first = next((i for i,(_,state) in enumerate(keys) if state.startswith('both_')), None)
    if first is None:
        return keys
    result = keys[:first+1]
    both = result[-1][1]
    one = both[5:]
    # prop_motion.timing eases the outgoing hand for .24 s after its key.
    # Put the midpoint of that ramp near the separation, not after it.
    ramp = max(2, round(.24*fps))
    flags = close.astype(int)-apart.astype(int)
    bounds = np.r_[0,np.flatnonzero(np.diff(flags))+1,len(flags)]
    for a,b in zip(bounds,bounds[1:]):
        previous,state = result[-1]
        if a<=previous or not flags[a]:
            continue
        if state==both and apart[a]:
            # Brief misdetections must not break a hold. An unambiguous
            # sustained reach well past the grip can release it sooner.
            if b-a<max(4,round(.4*fps)) and (
                    b-a<max(4,round(.2*fps)) or np.median(excess[a:b])<.35):
                continue
            result.append([int(max(previous+1,a-ramp//2)),one])
        elif state==one and close[a] and b-a>=max(4,ramp):
            result.append([int(a),both])
    return result


def _unit(v):
    return v / np.maximum(1.e-10, np.linalg.norm(v, axis=-1, keepdims=True))


def _smooth(v, weights, fps):
    # Average directions, never the positions of the contact points.
    radius = min(len(v)-1, max(1, round(.09*fps)))
    k = np.exp(-.5*(np.arange(-radius, radius+1)/max(.7, .04*fps))**2)
    return np.column_stack([np.convolve(x*weights, k, 'full')[radius:radius+len(v)]
                            for x in v.T])


def _blend(a, b, t):
    t = np.clip(t, 0., 1.)
    return _weighted_turn(a, b, t*t*(3.-2.*t)) @ a


def _bridge(rotations, hand, valid, fps):
    """Transport a seated grip in the carrying wrist's local coordinates.

    A brief release should not rotate the staff back to a nominal palm
    axis only to undo the turn as the other hand comes back.
    """
    local = hand.transpose(0, 2, 1) @ rotations
    width = max(2, round(.4*fps))
    for a,b in np.flatnonzero(np.diff(np.r_[False,~valid,False])).reshape(-1,2):
        if a and b<len(valid) and b-a<2*width:
            for i in range(a,b):
                local[i] = _blend(local[a-1], local[b], (i-a+1)/(b-a+1))
        else:
            local[a:b] = np.eye(3)
            for j in range(min(b-a,width)):
                if a:
                    local[a+j] = _blend(local[a-1], np.eye(3), (j+1)/width)
                if b<len(valid):
                    local[b-1-j] = _blend(local[b], np.eye(3), (j+1)/width)
    return local


def _dot(a, b):
    return np.einsum('ij,ij->i',a,b)


def _apply(matrix, v):
    return np.einsum('ijk,ik->ij',matrix,v)


def _turns(v):
    """Batch of local rotation vectors, including exact identity at zero."""
    angle = np.linalg.norm(v,axis=1)[:,None,None]
    cross = np.cross(_unit(v)[:,None],np.eye(3)).transpose(0,2,1)
    return np.eye(3)+np.sin(angle)*cross+(1.-np.cos(angle))*(cross@cross)


def _alignment(arm, rotation, center):
    """Predict wrist bend at a rigid grip, using the two-link IK elbow plane."""
    shoulder, source, pole, u, v, forward, offset = arm
    palm = rotation @ forward
    delta = center + rotation @ offset - shoulder
    direction = _unit(delta)
    length = np.clip(np.linalg.norm(delta,axis=1),abs(u-v)+1.e-7,.995*(u+v))
    axial = np.clip((length**2+v**2-u**2)/(2.*length*v),-1.,1.)
    radial = np.sqrt(1.-axial**2)
    # Carry the captured bend by the shortest swing from source to target.
    # In a folded reversal rely on the other arm instead of choosing a pole.
    cosine = _dot(source,direction)
    side = pole-(source+direction)*(_dot(pole,direction)/np.maximum(.05,1.+cosine))[:,None]
    slope = radial*_dot(np.cross(side,palm),direction)
    flex = axial*_dot(palm,direction)-radial*_dot(palm,side)
    angle = -STAFF_SWIVEL*slope*np.clip((.7-flex)/.8,0.,1.)
    # Rodrigues' formula for the elbow swivel about the reach direction.
    score = axial*_dot(palm,direction)-radial*_dot(palm,side)*np.cos(angle)-slope*np.sin(angle)
    return np.where((cosine>-.95)&(_dot(pole,pole)>.5),score,1.)


def _relax(anchors, prop, hands, frames, rotations, center, valid, fps):
    """Find a small shared rigid correction, keeping both hand sockets seated.

    Moving a wrist independently would open the grasp. Instead adjust tilt,
    roll and position together, in staff coordinates, only for a paired hold.
    Estimate once on the immutable take so edits and seeks remain reversible.
    """
    from .prop_motion import HANDS, _grasp, _slot
    indices = np.flatnonzero(valid)
    roles, bind = anchors['roles'], anchors['bind']
    arms = []
    for j,h in enumerate(HANDS):
        bounds = [roles[h[:-4]+key] for key in ('Arm','ForeArm','Hand')]
        a,b,c = [(frames[indices,i] @ bind[i,:,3])[:,:3] for i in bounds]
        source = _unit(c-a)
        pole = b-a-source*_dot(b-a,source)[:,None]
        u,v = [np.maximum(1.e-6,np.linalg.norm(part,axis=1)) for part in (b-a,c-b)]
        pole[np.linalg.norm(pole,axis=1)<.035*(u+v)] = 0.
        socket = hands[h][0]
        grip = _grasp(prop,j)
        offset = grip @ socket[:3,:3].T @ (bind[roles[h],:3,3]-socket[:3,3])
        offset[1] += _slot(prop,j)
        arms.append((a,source,_unit(pole),u,v,grip[:,2],offset))

    base = rotations[indices]
    # The long axis is more visible than roll. Limit the tilt to 18 degrees
    # and translation to less than a tenth of the shorter arm's reach.
    reach = min(np.median(arm[3]+arm[4]) for arm in arms)
    limits = np.array([np.pi/10,np.pi/7,np.pi/10]+[.09*reach]*3)

    def score(x):
        r = base @ _turns(x[:,:3]*limits[:3])
        at = center[indices]+_apply(base,x[:,3:]*limits[3:])
        return np.column_stack([_alignment(arm,r,at) for arm in arms])

    # Two soft lower bounds on the palm/forearm cosine. Solve in contact
    # space: one 2x2 damped system per sample, with no pull from a relaxed
    # wrist. Re-linearize after limiting the move to the allowed volume.
    x = np.zeros((len(indices),6))
    for _ in range(3):
        current = score(x)
        jac = np.stack([(score(x+.01*e)-current)*100. for e in np.eye(6)],axis=2)
        need = .7-current+_apply(jac,x)
        gram = jac@jac.transpose(0,2,1)+.01*np.eye(2)
        weights = np.linalg.solve(gram,need[:,:,None])[:,:,0]
        for j in (0,1):
            only = weights[:,1-j]<0.
            weights[only,1-j] = 0.
            weights[only,j] = np.maximum(0.,need[only,j])/gram[only,j,j]
        x += .8*(_apply(jac.transpose(0,2,1),weights)-x)
        x[:,1] = np.clip(x[:,1],-1.,1.)
        for cols in ([0,2],[3,4,5]):
            x[:,cols] /= np.maximum(1.,np.linalg.norm(x[:,cols],axis=1))[:,None]

    # Smooth corrections, not the underlying swing. Carry translation in
    # the final local frame, fading it with the support hand on release.
    changes = np.zeros((len(valid),6))
    changes[indices] = x*limits
    smoothed = _smooth(changes,valid,1.5*fps)
    mass = _smooth(np.ones((len(valid),1)),valid,1.5*fps)
    changes = smoothed[indices]/mass[indices]
    turn = _turns(changes[:,:3])
    rotations[indices] = base @ turn
    local = _apply(turn.transpose(0,2,1),changes[:,3:])
    return np.column_stack([np.interp(np.arange(len(valid)),indices,v) for v in local.T])


def _plan(anchors, prop, fps, hands):
    from .contact_lock import frames_for
    from .prop_motion import HANDS, _grasp, _slot, timing
    rows = timing(anchors, prop, fps)
    weights = rows[:, :2].min(1)
    contact = weights == 1.
    # In a direct exchange the two ramps nearly meet without either
    # frame having two fully closed hands. Seat the shared orientation
    # on both sides of the exchange to avoid a sudden change of wrist.
    swaps = np.flatnonzero(np.diff(rows[:,2]))
    for i in swaps:
        if min(weights[i:i+2]) >= .5:
            contact[i:i+2] = True
    if not contact.any():
        return None
    frames = frames_for(anchors)
    roles, bind = anchors['roles'], anchors['bind']
    sockets = [frames[:,roles[h]] @ hands[h][0] for h in HANDS]
    points = [s[:, :3, 3] for s in sockets]
    first = int(prop['keys'][0][1].endswith('right'))
    span = points[first]-points[1-first]
    length = np.linalg.norm(span, axis=1)
    reliable = contact & (length > .08)
    if not reliable.any():
        return None
    confidence = weights**2 * np.clip((length-.055)/.12, 0., 1.)
    axis = _unit(_smooth(_unit(span), confidence, fps))
    center = (points[0]+points[1])*.5
    # The radial direction of the two forearms determines a shared roll.
    # A single wrist can point almost opposite the grip, where the shortest
    # swing used in isolation abruptly switches sides.
    reach = np.zeros_like(center)
    carriers = []
    for j,h in enumerate(HANDS):
        elbow, shoulder = (roles[h[:-4]+key] for key in ('ForeArm', 'Arm'))
        base = .75*(frames[:,elbow] @ bind[elbow,:,3])[:,:3]
        base += .25*(frames[:,shoulder] @ bind[shoulder,:,3])[:,:3]
        forward = _unit(center + _slot(prop,j)*axis - base)
        grip = _grasp(prop,j)
        reach += grip[2,2]*forward - grip[0,2]*np.cross(axis,forward)
        carriers.append(_basis(sockets[j][:,:3,:3]) @ grip.T)
    radial = _smooth(reach, confidence, fps)
    x = np.cross(axis,radial)
    reliable &= np.linalg.norm(x, axis=1) > .12
    if not reliable.any():
        return None
    x = _unit(x)
    rotations = np.stack((x,axis,np.cross(x,axis)), axis=2)
    offset = None
    if prop.get('grip_solver',0)>=3:
        offset = _relax(anchors,prop,hands,frames,rotations,center,reliable,fps)
    return span, carriers, [_bridge(rotations, hand, reliable, fps) for hand in carriers], offset


def aim(anchors, prop, frame, fps, hands, palms, bases, center, lead, weight):
    from .prop_motion import _slot
    key = (fps, prop.get('grip_solver'), prop['diameter_mm'], prop['spacing_cm'], prop.get('drop_frame'),
           tuple(map(tuple, prop['keys'])))
    cache = anchors.get('_staff_grip')
    if cache is None or cache[0] != key:
        cache = anchors['_staff_grip'] = key, _plan(anchors, prop, fps, hands)
    if cache[1] is None:
        return None
    span, carriers, local, offset = cache[1]
    basis = bases[lead] @ local[lead][frame]
    if weight:
        first = int(prop['keys'][0][1].endswith('right'))
        # An FK or IK edit to either palm must still steer the shaft.
        original = bases[lead] @ carriers[lead][frame].T @ span[frame]
        edited = palms[first]-palms[1-first]
        # A collapsed span is not a direction. Fade to the wrist-local
        # estimate instead of amplifying tiny changes near coincidence.
        length = min(np.linalg.norm(original),np.linalg.norm(edited))
        if length > .04:
            gain = weight*min(1., (length-.04)/.04)
            basis = _weighted_turn(np.eye(3),_swing(original,edited),gain) @ basis
    center = center + (bases[lead][:,1]-basis[:,1])*_slot(prop,lead)
    center = center + weight*(.5*(palms[0]+palms[1])-center)
    if offset is not None and weight:
        center += weight*(basis @ offset[frame])
    return basis, center
