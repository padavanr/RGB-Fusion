"""Pose-only short blade orientation. The hand never changes grip mid-swing."""
import numpy as np


def short_blade(prop):
    return bool(prop and prop.get('kind')=='sword' and 'custom' in prop
                and prop.get('motion')=='follow' and prop['length_cm']<=50.)


def _unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1.e-8)


def _reverse(palm,axis,neck,hips,wrist,elbow,solver=2):
    """Prefer a grip that clears the arm and torso. Keep thumb-up on a tie.

    Vote in a body-relative frame. One crossed wrist or one bad detection
    cannot flip a blade during playback, even when seeking in reverse.
    """
    axis = _unit(axis)
    torso = neck-hips
    t = np.sum((palm-hips)*torso,axis=1)/np.maximum(np.sum(torso*torso,axis=1),1.e-8)
    nearest = hips+np.clip(t,.25,1.15)[:,None]*torso
    radius = np.linalg.norm(torso,axis=1)
    good = ((radius>1.e-5) & (np.linalg.norm(palm-nearest,axis=1)>.18*radius)
            & (np.linalg.norm(wrist-elbow,axis=1)>.1*radius))
    if not good.any():
        return False
    away = np.sum(axis*_unit(palm-nearest),axis=1)
    arm = np.sum(axis*_unit(wrist-elbow),axis=1)
    if solver>=3:
        # A normal guard across the chest can point inward without crossing
        # the body. Prefer thumb-side unless the arm and torso together give
        # strong evidence of the opposite hold over most of the take.
        score = away+arm+2.*np.sign(arm)*np.maximum(0.,np.abs(arm)-.65)
        return bool(np.median(score[good])<-.55 and np.mean(score[good]<0.)>.60)
    # Penetrating the forearm takes precedence when flexion makes the
    # chest and elbow tests disagree. Ignore small differences in wrist roll.
    score = away+.35*arm+2.*np.sign(arm)*np.maximum(0.,np.abs(arm)-.65)
    return bool(np.median(score[good])<-.20 and np.mean(score[good]<0.)>.60)


def _sample(anchors,lead,socket):
    from .contact_lock import frames_for
    from .prop_motion import HANDS
    side, hand = ('Left','Right')[lead],HANDS[lead]
    frames = frames_for(anchors)
    roles = anchors['roles']
    def joint(name):
        i = roles[name]
        return (frames[:,i]@anchors['bind'][i])[:,:3,3]
    return (frames[:,roles[hand]]@socket,joint('Neck'),joint('Hips'),
            joint(hand),joint(side+'ForeArm'))


def _spans(prop,lead,count):
    """Keep the other hand and motion after release out of the reference."""
    end = min(count,prop.get('drop_frame',count-1)+1)
    keys = prop['keys']
    for k,(start,which) in enumerate(keys):
        stop = min(end,keys[k+1][0]) if k+1<len(keys) else end
        if start<stop and int(which.endswith('right'))==lead:
            yield slice(start,stop)


def _vote(samples,spans):
    held = np.zeros(len(samples[0]),bool)
    for span in spans:
        held[span] = True
    world,*joints = (x[held] for x in samples)
    return _reverse(world[:,:3,3],world[:,:3,1],*joints,3)


def reverse_grip(anchors,prop):
    from .prop_motion import HANDS, _basic_hands
    if not short_blade(prop) or not anchors.get('folder'):
        return False
    lead = int(prop['keys'][0][1].endswith('right'))
    socket = _basic_hands(anchors,prop,lead)[HANDS[lead]][0]
    samples = _sample(anchors,lead,socket)
    if prop.get('grip_solver',0)>=3:
        return _vote(samples,_spans(prop,lead,len(samples[0])))
    world,*joints = samples
    return _reverse(world[:,:3,3],world[:,:3,1],*joints)


def _rotations(matrices):
    u,_,vt = np.linalg.svd(matrices)
    u[...,2] *= np.linalg.det(u@vt)[...,None]
    return u@vt


def _steady(bases,fps):
    """Zero-phase average on SO(3), with rejection of isolated palm flips."""
    if len(bases)<3:
        return bases
    def cosine(a,b):
        return ((a*b).sum(axis=(1,2))-1.)*.5
    a,b,c = bases[:-2],bases[1:-1],bases[2:]
    spike = (cosine(a,c)>.92)&(cosine(a,b)<.70)&(cosine(c,b)<.70)
    clean = bases.copy()
    if spike.any():
        clean[np.flatnonzero(spike)+1] = _rotations(a[spike]+c[spike])
    total = clean.copy()
    radius = min(len(clean)-1,max(1,round(.11*fps)),12)
    for gap in range(1,radius+1):
        left,right = clean[:-gap],clean[gap:]
        # A speed-dependent kernel can amplify an already fast swing. Taper
        # only very large turns, where averaging risks cancelling the axes.
        close = np.clip((cosine(left,right)+.2)/.6,0.,1.)
        w = np.exp(-.5*(gap/(fps*.05))**2)*close[:,None,None]
        total[gap:] += w*left
        total[:-gap] += w*right
    return _rotations(total)


def _calibration(world,neck,hips,wrist,elbow,fps,reverse):
    """Return local palm corrections, independent of any manual blade flip."""
    raw = _rotations(world[:,:3,:3])
    axis = raw[:,:,1]
    forearm = _unit(wrist-elbow)
    lateral,thumb,knuckles = (raw.swapaxes(1,2)@forearm[...,None])[:,:,0].T
    # Ease excessive wrist bend around the handle without changing its
    # pointing direction. Do not chase an inverted or collapsed forearm.
    roll = .55*np.arctan2(lateral,np.maximum(knuckles,.35))
    x = raw[:,:,0]*np.cos(roll)[:,None]-raw[:,:,2]*np.sin(roll)[:,None]
    z = np.cross(x,axis)
    if not reverse:
        # A relaxed, lowered arm carries the blade obliquely toward the
        # ground. A high guard needs much less tilt. Keep the captured roll
        # and already extended wrists, and bound the extra deviation.
        down = np.maximum(0.,np.sum(forearm*_unit(hips-neck),axis=1))
        target = np.deg2rad(18.+22.*down**2)
        tilt = np.clip(target-np.arcsin(thumb.clip(-1.,1.)),0.,np.deg2rad(34.))
        tilt *= (.65+.35*down**2)*np.clip(knuckles/.6,0.,1.)
        axis = axis*np.cos(tilt)[:,None]+z*np.sin(tilt)[:,None]
        z = np.cross(x,axis)
    adjusted = _steady(np.stack((x,axis,z),axis=-1),fps)
    return raw.swapaxes(1,2)@adjusted


def aim(anchors,prop,frame,fps,source,basis,center,weights,lead):
    """Apply the source correction about the wrist, preserving edits and IK."""
    from .prop_motion import HANDS, _grasp, _slot
    from .full_body_ik import _weighted_turn
    if (prop.get('grip_solver',0)<3 or not prop.get('stabilize',True)
            or not anchors.get('folder')):
        return basis,center
    amount = float(weights[lead]*(1.-weights[1-lead]))
    if amount<=0.:
        return basis,center
    hand = HANDS[lead]
    socket = source[hand][0]
    cache = anchors.setdefault('_blade_grip',{})
    key = (fps,prop['diameter_mm'],prop.get('drop_frame'),tuple(map(tuple,prop['keys'])))
    if lead not in cache or cache[lead][0]!=key:
        samples = _sample(anchors,lead,socket)
        spans = list(_spans(prop,lead,len(samples[0])))
        reverse = _vote(samples,spans)
        rotations = np.tile(np.eye(3),(len(samples[0]),1,1))
        for span in spans:
            rotations[span] = _calibration(*(x[span] for x in samples),fps,reverse)
        cache[lead] = key,rotations
    delta = cache[lead][1][frame]
    if amount<1.:
        delta = _weighted_turn(np.eye(3),delta,amount)
    grasp = _grasp(prop,lead)
    palm = basis@grasp
    result = palm@delta@grasp.T
    wrist = anchors['bind'][anchors['roles'][hand],:3,3]
    lever = socket[:3,:3].T@(socket[:3,3]-wrist)
    shift = palm@(delta@lever-lever)
    return result,center+shift+_slot(prop,lead)*(basis[:,1]-result[:,1])
