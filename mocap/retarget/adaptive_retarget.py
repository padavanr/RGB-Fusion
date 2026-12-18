"""Fit free elbow and wrist paths to the transferred shoulder span.

The standard transfer already preserves upper and lower arm directions.
Only a change in shoulder breadth or clavicle motion justifies disturbing
that solution. Work on the compact 22-joint take before Blender baking.
"""
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d
from scipy.spatial.transform import Rotation

from .file_paths import io_path
from .mapping import PARENTS


def _norm(x):
    return np.linalg.norm(x, axis=-1)


def _unit(x):
    return x / np.maximum(_norm(x)[...,None], 1.e-10)


def _targets(source, body, side):
    """Reconstruct in take space, anchored at the centre of both shoulders."""
    i = 16+side
    src, dst = source['points'], body['points']
    first = _norm(body['rest'][i+2]-body['rest'][i])
    second = _norm(body['rest'][i+4]-body['rest'][i+2])
    span = _norm(source['rest'][i+2]-source['rest'][i])+_norm(source['rest'][i+4]-source['rest'][i+2])
    if min(first, second, span) < 1.e-5:
        return None
    shoulder = (src[:,i]-src[:,16:18].mean(1))*((first+second)/span)
    elbow = shoulder+first*_unit(src[:,i+2]-src[:,i])
    wrist = elbow+second*_unit(src[:,i+4]-src[:,i+2])
    relative = np.stack((elbow,wrist),axis=1)
    if 'contact_world' in source:
        # pipeline.restore_take_space has already undone this placement on dst.
        relative = relative @ source['contact_world'][:3,:3]
    return dst[:,16:18].mean(1,keepdims=True)+relative


def _freedom(body, locked, side, fps):
    p = body['points']
    i = 16+side
    span = _norm(body['rest'][i+2]-body['rest'][i])+_norm(body['rest'][i+4]-body['rest'][i+2])
    held = locked[:,side].copy()
    # Also leave close hand pairs and touches of the face or trunk to the
    # mesh-aware clearance pass. Very near extension has an unstable pole.
    for j in (21-side, 15, 9, 6, 0):
        held |= _norm(p[:,i+4]-p[:,j]) < span*.30
    held |= _norm(p[:,i+4]-p[:,i]) > span*.996
    if not held.any():
        return np.ones(len(p))
    t = np.clip((distance_transform_edt(~held)/fps-.085)/.15,0.,1.)
    return t*t*(3.-2.*t)


def _swing(before, wanted, fps, amount):
    a,b = _unit(before),_unit(wanted)
    axis = np.cross(a,b)
    angle = np.arctan2(_norm(axis),np.sum(a*b,axis=1))
    # Filter the correction instead of the observed action. The animator's
    # original timing survives both impact and the following stop.
    vector = _unit(axis)*np.minimum(angle, np.deg2rad(2.))[:,None]
    vector = gaussian_filter1d(vector,max(.5,.04*fps),axis=0,mode='nearest')
    return Rotation.from_rotvec(vector*amount[:,None]).as_matrix()


def _errors(p, target, active):
    dist = _norm(p[active]-target[active])*1000.
    return np.array([np.sqrt(np.mean(dist**2,axis=0)), np.percentile(dist,95,axis=0)])


def _smooth_enough(old, new, fps):
    # Check the whole curve including the two edges of every protected range.
    # The small floor avoids rejecting floating-point noise in a held pose.
    for order, scale in ((1,1.),(2,.2),(3,.1)):
        before = _norm(np.diff(old,n=order,axis=0))*1000.
        after = _norm(np.diff(new,n=order,axis=0))*1000.
        # Never increase total acceleration or jerk energy of the chain.
        # Also bound individual joints so an elbow cannot hide a wrist spike.
        if order > 1 and np.mean(after**2) > np.mean(before**2)+1.e-10:
            return False
        for measure, factor in ((lambda x:np.sqrt(np.mean(x*x,axis=0)),1.01),
                                (lambda x:np.percentile(x,95,axis=0),1.025),
                                (lambda x:x.max(axis=0),1.025)):
            if np.any(measure(after) > measure(before)*factor+scale*.003*30./fps):
                return False
    return True


def _stats(errors):
    return dict(elbow_rms_mm=round(float(errors[0,0]),4), wrist_rms_mm=round(float(errors[0,1]),4),
                elbow_p95_mm=round(float(errors[1,0]),4), wrist_p95_mm=round(float(errors[1,1]),4))


def refine(source, body, locked, fps):
    """Return a copy only when a measured improvement passes all guards."""
    out = body
    n = len(body['points'])
    report = dict(applied=False, sides={})
    if n < 8:
        return out, report
    for side,name in enumerate(('Left','Right')):
        i = 16+side
        free = _freedom(body,locked,side,fps)
        active = free>0.
        info = report['sides'][name] = dict(free_frames=int(active.sum()), strength=0.)
        target = _targets(source,body,side)
        if target is None or active.sum() < max(6,round(.16*fps)):
            info['reason'] = 'protected'
            continue
        old = body['points'][:,[i+2,i+4]]
        shoulder = body['points'][:,i]
        u,v = old[:,0]-shoulder, old[:,1]-old[:,0]
        before = _errors(old,target,active)
        info.update(before=_stats(before),after=_stats(before))
        if before[0].mean() < 3.:
            info['reason'] = 'already_aligned'
            continue
        for strength in (.85,.55,.3):
            upper = _swing(u,target[:,0]-shoulder,fps,free*strength)
            elbow = shoulder+(upper@u[...,None])[...,0]
            lower = _swing(v,target[:,1]-elbow,fps,free*strength)
            wrist = elbow+(lower@v[...,None])[...,0]
            trial = np.stack((elbow,wrist),axis=1)
            shift = _norm(trial-old).max()
            if shift > .012:
                continue
            after = _errors(trial,target,active)
            if (np.any(after >= before) or np.any(before[0]-after[0] < .25)
                    or np.any(_norm(trial-target)>_norm(old-target)+.00075)
                    or not _smooth_enough(old,trial,fps)):
                continue
            if out is body:
                out = dict(body, **{k:body[k].copy() for k in ('points','world','local')})
            # Keep the world-space wrist rotation and all descendants fixed.
            # Only the two limb rotations and their three local keys change.
            for joint,swing in ((i,upper),(i+2,lower)):
                out['world'][active,joint] = swing[active] @ body['world'][active,joint]
            for joint in (i,i+2,i+4):
                parent = PARENTS[joint]
                out['local'][active,joint] = (out['world'][active,parent].swapaxes(-2,-1)
                                               @ out['world'][active,joint])
            out['points'][active,i+2] = elbow[active]
            out['points'][active,i+4] = wrist[active]
            report['applied'] = True
            info.update(after=_stats(after),strength=strength,max_shift_mm=round(float(shift*1000),4))
            break
        else:
            info['reason'] = 'no_safe_gain'
    return out,report


def adapt(folder, take, receipt):
    """Modify only a newly solved staging file, before polish creates foot locks."""
    folder = Path(folder)
    n, fps = receipt['frames'], receipt['fps']
    path = io_path(folder/'motion-mixamo-stance.npz')
    with np.load(path,allow_pickle=False) as data:
        body = dict(data)
    with np.load(io_path(folder/'motion-source.npz'),allow_pickle=False) as data:
        source = dict(data)
    with np.load(io_path(folder/'motion-source-contacts.npz'),allow_pickle=False) as data:
        locked = data['active'][:,2:].astype(bool)
    with np.load(io_path(folder/'motion-mixamo-contact-plan.npz'),allow_pickle=False) as data:
        locked |= data['active'][:,2:].astype(bool)
        if 'handoff_envelope' in data:
            locked |= data['handoff_envelope'] > 0.
    for key in ('weights','planned'):
        if key in body:
            locked |= body[key][:,2:] > 0.
    if take.get('rod'):
        from .rod_bake import weights
        locked |= weights(take['rod'],take['start'],fps,n).T > 0.
    edits = (take.get('layers') or {}).get('contacts',{}).get('edits',{})
    for i,hand in enumerate(('LeftHand','RightHand')):
        for start,stop,_ in edits.get(hand,()):
            locked[start:stop,i] = True
    result, info = refine(source,body,locked,fps)
    if info['applied']:
        np.savez(path,**result)
    return info
