"""Preserve planted feet between the ordinary FBX keys of generated steps."""
import numpy as np

from . import grip_subframes as sub
from .full_body_ik import _basis
from .layer_weight import enabled, weighted_layers, weight_at


def _intervals(profile, foot, n):
    from .animation_layers import _sample
    allowed = np.zeros(n-1, bool)
    for layer in weighted_layers(profile):
        if layer.get('gaits') and enabled(layer):
            keys = layer['keys'].get(foot+'IK')
            if keys:
                first,last = keys[0][0],keys[-1][0]
                frames=np.arange(first,last+1)
                y = _sample(layer,foot+'IK',frames)[:,1]
                influence=np.broadcast_to(weight_at(layer,frames),frames.shape)
                planted = y*influence <= .01
                active=influence>0.
                allowed[first:last] |= (planted[:-1] | planted[1:]) & (active[:-1] | active[1:])
    for a,b,_ in profile.get('contacts',{}).get('edits',{}).get(foot,()):
        allowed[max(0,a-1):b] = False
    return np.flatnonzero(allowed)


def _batch(anchors, curves, pre, path, chain, ids):
    # Interpolate the FK that a reader actually sees, including intervening
    # helper transforms. Key times are relative to the first exported frame.
    start = ids[0]
    names = anchors['names']
    rows = {k:curves[names[k]][start:ids[-1]+2] for k in path}
    pose = sub._kinematics(rows, pre, path, anchors['parents'])
    ankle = chain[-1]
    t = np.zeros(len(ids))
    first = pose(ids-start,t)[0]
    last = pose(ids-start,t+1.)[0]
    p,q = (v[ankle][:,:3,3] for v in (first,last))
    # A running ankle can still move a few mm in the first interval out of
    # stance. Keep that small displacement. Never flatten the airborne arc.
    length = sum(np.linalg.norm(first[a][:,:3,3]-first[b][:,:3,3],axis=1)
                 for a,b in zip(chain, chain[1:]))
    near = np.linalg.norm(q-p,axis=1) < .025*length
    if not near.any():
        return
    middle = pose(ids-start,t+.5)[0][ankle]
    r,s = (_basis(v[ankle][:,:3,:3]) for v in (first,last))
    error = np.linalg.norm(middle[:,:3,3]-.5*(p+q),axis=1)
    error += .16*np.linalg.norm(_basis(middle[:,:3,:3])-_basis(r+s),axis=(1,2))
    count = sub._steps(2.*error, np.zeros_like(near),
                       sub._extended(first,chain) | sub._extended(last,chain))
    count[~near] = 1
    slots,k = np.where(np.arange(1,16)[None,:] < count[:,None])
    if not len(slots):
        return
    i,t = ids[slots],(k+1)/count[slots]
    world,local = pose(i-start,t)
    goal = sub._mix(p[slots],q[slots],t)
    turn = _basis(sub._mix(r[slots],s[slots],t))
    # Only the thigh, shin and ankle get keys. No change to pelvis, spine,
    # prop or arm channels even when these use the same subframe times.
    pole = np.tile([0.,0.,1.], (len(i),1))
    changes = sub._reach(world,local,chain,goal,turn,pole)
    for bone,rotations in changes.items():
        key = names[bone]
        ref = sub._mix(curves[key][i,3:6],curves[key][i+1,3:6],t)
        yield key,i+t,sub._euler(rotations,ref)


def _solve(anchors, profile, pre, curves):
    roles = anchors['roles']
    result = {}
    for side in ('Left','Right'):
        ids = _intervals(profile, side+'Foot', anchors['frames'])
        if not len(ids):
            continue
        chain = [roles[side+r] for r in ('UpLeg','Leg','Foot')]
        path = []
        index = chain[-1]
        while index>=0:
            path.insert(0,index)
            index = anchors['parents'][index]
        if not set(chain)<=set(path) or not all(anchors['names'][k] in curves for k in path):
            continue
        # Bound temporary matrices for long animations and sparse holds.
        for batch in np.split(ids,np.flatnonzero(np.diff(ids//128))+1):
            for name,times,angles in _batch(anchors,curves,pre,path,chain,batch):
                result.setdefault(name,[]).append((times,angles))
    return {name:tuple(np.concatenate(parts) for parts in zip(*keys))
            for name,keys in result.items()}


def prepare(arm, anchors, profile, previous=None):
    """Chain the lower-body sampler after any existing prop or Rod sampler."""
    if not any(l.get('gaits') and enabled(l) for l in weighted_layers(profile)):
        return previous
    pre = sub.rest_transforms(arm,anchors)

    def refine(curves):
        result = previous(curves) if previous is not None else {}
        result.update(_solve(anchors,profile,pre,curves))
        return result
    return refine
