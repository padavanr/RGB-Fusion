"""RGB Fusion 4. Metric, Y-up SMPL-H support and two-bone leg IK."""
import numpy as np
from scipy.ndimage import gaussian_filter1d, distance_transform_edt
from scipy.spatial.transform import Rotation


def _norm(x):
    return np.linalg.norm(x,axis=-1)


def _unit(x):
    return x/np.maximum(_norm(x)[...,None],1e-10)


def _runs(mask):
    return np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)


def _swing(a,b):
    axis=np.cross(a,b)
    angle=np.arctan2(_norm(axis),np.sum(a*b,axis=-1))
    return Rotation.from_rotvec(_unit(axis)*angle[:,None]).as_matrix()


def _legs(pose,trans,rest):
    a,b=pose[:,:12].astype(float).reshape(-1,12,3,2).transpose(3,0,1,2)
    a=_unit(a)
    z=_unit(np.cross(a,b))
    world=np.stack([a,np.cross(z,a),z],axis=-1)
    joints=np.zeros_like(world[:,:,:,0])
    joints[:,0]=trans+rest[0]
    for child,parent in enumerate((0,0,0,1,2,3,4,5,6,7,8),1):
        joints[:,child]=joints[:,parent]+world[:,parent]@(rest[child]-rest[parent])
        world[:,child]=world[:,parent]@world[:,child]
    return joints,world


def _ik(out,joints,world,side,offset):
    hip,knee,ankle=1+side,4+side,7+side
    upper=joints[:,knee]-joints[:,hip]
    lower=joints[:,ankle]-joints[:,knee]
    target=upper+lower+offset
    a,b=_norm(upper),_norm(lower)
    axis=_unit(target)
    # Limit the change in flexion near full extension to prevent knee pops.
    flex=np.arccos(np.clip(np.sum(_unit(upper)*_unit(lower),axis=1),-1,1))
    def reach(angle):
        return np.sqrt(np.maximum(a*a+b*b+2*a*b*np.cos(angle),1e-12))
    length=np.clip(_norm(target),reach(np.minimum(np.pi-.001,flex+.09)),
                   reach(np.maximum(.001,flex-.09)))
    along=(a*a-b*b+length*length)/(2*length)
    # Transport the original knee plane to the new hip-ankle axis.
    line=_unit(upper+lower)
    pole=upper-line*np.sum(upper*line,axis=1)[:,None]
    normal=_unit((_swing(line,axis)@pole[:,:,None]).squeeze(-1))
    height=np.sqrt(np.maximum(a*a-along*along,0))
    thigh=axis*along[:,None]+normal*height[:,None]
    shin=axis*length[:,None]-thigh
    thigh_rot=_swing(upper,thigh)@world[:,hip]
    shin_rot=_swing(lower,shin)@world[:,knee]
    valid=(_norm(offset)>1e-7)&(_norm(pole)>1e-5)
    # Keep the original global foot rotation, including toe roll and yaw.
    for joint,parent,child in ((hip,world[:,0],thigh_rot),(knee,thigh_rot,shin_rot),
                               (ankle,shin_rot,world[:,ankle])):
        local=parent.swapaxes(-1,-2)@child
        out[valid,joint]=local[valid,:,:2].reshape(-1,6)


def _flight_evidence(pelvis,ex_pelvis,feet,phase,peak):
    """Estimate lift above the takeoff-to-landing chord in metres."""
    # When a tracker misses a step, two short hops can look like one long
    # interval without contact. Require sustained lift in its middle. The
    # median tolerates one noisy motion estimate or the swing of one leg.
    middle=(phase>=.25)&(phase<=.75)
    def lift(y):
        return np.median((y-y[0]-phase*(y[-1]-y[0]))[middle])
    height=np.median([lift(pelvis),lift(ex_pelvis),lift(feet)])
    # Fade in over a fraction of the expected ballistic rise. The support
    # solver adds only missing motion and leaves the measured hops intact.
    confidence=np.clip((height/peak-.05)/.10,0.,1.)
    return confidence*confidence*(3-2*confidence)


def support(pose,trans,rest,fps,contacts,ex_trans,ex_orient,visible,camera_x=None):
    n=len(pose)
    if n<4:return pose,trans
    for value,shape in ((trans,(n,3)),(contacts,(n,4)),(ex_trans,(n,3)),
                        (ex_orient,(n,3)),(visible,(n,))):
        if value.shape!=shape or not np.isfinite(value).all():
            raise ValueError('Invalid RGB Fusion support track.')
    if camera_x is not None and (camera_x.shape!=(n,) or not np.isfinite(camera_x).all()):
        raise ValueError('Invalid RGB Fusion camera trajectory.')
    if not 1<=fps<=120:raise ValueError('Invalid RGB Fusion frame rate.')
    if visible.mean()<.5:return pose,trans
    def smooth(x,seconds):
        return gaussian_filter1d(x,max(.4,fps*seconds),axis=0,mode='nearest')
    def limit(v,maximum):
        return v*np.minimum(1,maximum/np.maximum(_norm(v),1e-10))[:,None]
    joints,world=_legs(pose,trans,rest)
    # Contact order in FlowHMR is left ankle, left toe, right ankle, right toe.
    c=np.clip(contacts.astype(float),0,1).reshape(n,2,2)
    feet=joints[:,[7,10,8,11]].reshape(n,2,2,3).copy()
    # Estimate a heel pivot behind the ankle in the current foot frame.
    feet[:,:,0,:]+=world[:,7:9]@np.array([0.,-.055,-.035])
    weights=c.copy()
    # Within double contact prefer the slower pivot during turns.
    speed=_norm(np.gradient(smooth(feet,.035),axis=0))*fps
    weights/=1+(speed/.4)**2
    weights/=np.maximum(weights.sum(2,keepdims=True),1e-7)
    support_mask=(c.max(2)>.55)&visible[:,None]
    for side in range(2):
        for a,b in _runs(support_mask[:,side]):
            if b-a<max(2,round(.065*fps)):support_mask[a:b,side]=False
    if not support_mask.any():return pose,trans
    # Compare horizontal velocities in a common heading, never absolute origins.
    def heading(r):
        return np.arctan2(r[:,0,2],r[:,2,2])
    diff=heading(world[:,0])-heading(Rotation.from_rotvec(ex_orient).as_matrix())
    center=np.angle(np.mean(np.exp(1j*diff[visible])))
    align=Rotation.from_euler('y',center).as_matrix()
    step=np.diff(trans.astype(float),axis=0)
    exstep=np.diff(ex_trans.astype(float),axis=0)@align.T
    dv=exstep-step
    dv[:,1]=0
    flow_dir=smooth(step[:,[0,2]],.10)
    ex_dir=smooth(exstep[:,[0,2]],.10)
    agreement=np.sum(_unit(flow_dir)*_unit(ex_dir),axis=1)
    trust=np.clip((agreement-.1)/.7,0,1)*np.clip(_norm(ex_dir)*fps/.35,0,1)
    trust*=np.clip((np.cos(diff[:-1]-center)-.5)*2,0,1)
    trust*=visible[1:]&visible[:-1]
    blend=smooth(.92*trust,.045)
    mixed=step+limit(dv,3/fps)*blend[:,None]
    # Remove common sliding velocity during support, preserving each pivot's roll.
    pivot=(np.diff(feet,axis=0)*weights[:-1,:,:,None]).sum(2)
    both=support_mask[:-1]&support_mask[1:]
    slip=(pivot*both[:,:,None]).sum(1)/np.maximum(1,both.sum(1))[:,None]
    locked=step-limit(slip,1.4/fps)
    lock=smooth(both.any(1).astype(float),.028)
    mixed+=(locked-mixed)*lock[:,None]
    delta=np.vstack([np.zeros(3),np.cumsum(mixed-step,axis=0)])
    delta[:,1]=0
    # For a fixed camera, recover lateral travel missed by the world solver.
    # Measure displacement across the flight only. Camera depth is noisier,
    # so retain the blended depth and never use this cue on a moving camera.
    if camera_x is not None:
        ramp=np.zeros(n)
        residual=-camera_x-trans[:,0]-delta[:,0]
        width=max(2,round(.16*fps))
        for a,b in _runs(c.max((1,2))<.4):
            if a<width or b+width>n or not .16<=(b-a)/fps<=.9:continue
            if not visible[a-width:b+width].all():continue
            before,after=residual[a-width:a],residual[b:b+width]
            correction=np.median(after)-np.median(before)
            travel=np.median(camera_x[a-width:a])-np.median(camera_x[b:b+width])
            estimate=travel-correction
            if travel*estimate<=0 or abs(travel)<.10:continue
            quality=np.clip(1-(np.std(before)+np.std(after))/.25,0,1)
            correction=quality*np.clip(correction,-abs(estimate)*.6,abs(estimate)*.6)
            u=np.linspace(0,1,b-a+2)
            ramp[a:b+1]+=correction*np.diff(u*u*(3-2*u))
        delta[:,0]+=np.cumsum(ramp)
    # Estimate a slowly varying support height from planted toes only.
    valid=(c[:,:,1]>.6)&support_mask
    y=feet[:,:,1,1]
    ids=np.flatnonzero(valid.any(1))
    if len(ids):
        level=(y*valid).sum(1)/np.maximum(1,valid.sum(1))
        floor=np.interp(np.arange(n),ids,level[ids])
        delta[:,1]=np.clip(np.median(level[ids])-smooth(floor,.12),-.09,.09)
    # In sustained flight blend pelvis height towards a gravity arc between
    # takeoff and landing. Never lock a foot while airborne.
    y0=trans[:,1]+delta[:,1]
    for a,b in _runs(c.max((1,2))<.4):
        if a==0 or b==n or not .16<=(b-a)/fps<=.9 or not visible[a:b].all():continue
        u=np.linspace(0,1,b-a+2)
        arc=y0[a-1]*(1-u)+y0[b]*u+4.905*((b-a+1)/fps)**2*u*(1-u)
        error=np.clip(arc-y0[a-1:b+1],-.14,.14)
        sl=slice(a-1,b+1)
        trust=_flight_evidence(y0[sl],ex_trans[sl,1],feet[sl,:,:,1].min((1,2)),
                               u,4.905*((b-a+1)/fps)**2/4)
        if trust<1:
            error=np.minimum(error,0.)+trust*np.maximum(error,0.)
        delta[a:b,1]+=.8*error[1:-1]*np.sin(np.pi*u[1:-1])
    out=pose.copy()
    for side in range(2):
        # Integrate pivot displacement instead of pinning the ankle on turns.
        shifts=np.zeros((n,3))
        for a,b in _runs(support_mask[:,side]):
            vel=pivot[a:b-1,side]+np.diff(delta[a:b],axis=0)
            path=np.vstack([np.zeros(3),np.cumsum(vel,axis=0)])
            shift=np.median(path,axis=0)-path
            shift[:,1]=np.clip(.25*shift[:,1],-.006,.006)
            shifts[a:b]=limit(shift,.055)
        # Ease out over the last few support frames; no IK in flight.
        fade=np.minimum(1,distance_transform_edt(np.r_[False,support_mask[:,side],False])[1:-1]/max(1,fps*.065))
        shifts=smooth(shifts,.035)*fade[:,None]
        _ik(out,joints,world,side,shifts)
    return out,(trans+delta).astype(trans.dtype)
