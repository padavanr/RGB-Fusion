"""Rigid motion for inert animation meshes against floor and body proxies."""
import numpy as np
from .full_body_ik import _quat, _turn


def release_velocity(samples, pivot, fps):
    """Estimate motion from consecutive, held prop transforms, not wrist positions."""
    if len(samples) < 2:
        return np.zeros(3), np.zeros(3)
    p = np.stack([m[:3,:3]@pivot + m[:3,3] for m in samples])
    v = np.median(np.diff(p,axis=0),axis=0)*fps
    turns = []
    for a,b in zip(samples,samples[1:]):
        q = _quat(b[:3,:3]@a[:3,:3].T)
        if q[0] < 0:
            q = -q
        r = np.linalg.norm(q[1:])
        turns.append(q[1:]*np.arctan2(r,q[0])*2*fps/max(r,1e-10))
    w = np.median(turns,axis=0)
    # A single bad reconstructed joint or cut should not launch the prop off-screen.
    v *= min(1.,8./max(1e-8,np.linalg.norm(v)))
    w *= min(1.,20./max(1e-8,np.linalg.norm(w)))
    return v,w


def ball_radius(local):
    """Recognize a round mesh from its surface, not from its profile name."""
    p=np.asarray(local,float)
    if len(p)<24:
        return None
    h=np.linalg.norm(p,axis=1)
    r=float(np.median(h))
    if r<.035 or r>.60 or np.max(np.abs(h-r))>.065*r:
        return None
    directions=support_proxy(p)
    unit=np.indices((3,3,3)).reshape(3,-1).T-1
    unit=unit[np.any(unit,axis=1)]
    unit=unit/np.linalg.norm(unit,axis=1)[:,None]
    return float(h.max()) if np.min(np.max(directions@unit.T,axis=0))>.90*r else None


def ball_release_velocity(samples,pivot,fps):
    """Use the last reliable acceleration into release instead of a broad median."""
    old,angular=release_velocity(samples,pivot,fps)
    if len(samples)<3:
        return old,angular
    positions=np.array([m[:3,:3]@pivot+m[:3,3] for m in samples[-4:]])
    diffs=np.diff(positions,axis=0)*fps
    v=diffs[-1]
    u=diffs[-2]
    strength=np.linalg.norm(v)
    # Reject a one-frame jump or reversal, but retain real acceleration.
    # A true abrupt stop is allowed; do not restore an outdated toss.
    if strength<.045:
        return v,angular
    ratio=strength/max(.1,np.linalg.norm(u))
    if ratio>2.65:
        v=old
    elif v@u>.30*strength*np.linalg.norm(u):
        a=v-u
        v=v+.5*a*min(1.,.55*strength/max(1e-8,np.linalg.norm(a)))
    v*=min(1.,13./max(np.linalg.norm(v),1e-8))
    return v,angular


def support_proxy(vertices):
    """Keep actual mesh extrema in many directions; no shared sphere collider."""
    grid = np.indices((5,5,5)).reshape(3,-1).T-2
    pts = []
    for direction in grid:
        if np.any(direction):
            pts.append(vertices[np.argmax(vertices@direction)])
    return np.unique(pts,axis=0)


def simulate(start, vertices, floor, velocity, angular, fps, frames, *, body=None, faces=None, grace=(), sphere=None):
    """Deterministic single-plane contact with shape inertia, friction and bounce."""
    vertices = np.asarray(vertices,float)
    pivot = .5*(vertices.min(axis=0)+vertices.max(axis=0))
    local = vertices-pivot
    proxy = support_proxy(local)
    if body is not None:
        from .prop_body import deepest_contact,mesh_samples
        track,radii,groups=body
        surface=None if sphere is not None else mesh_samples(local,faces)
        grace_mask=np.isin(groups,grace)
        never=np.zeros_like(grace_mask)
    rot = start[:3,:3].copy()
    center = rot@pivot+start[:3,3]
    v,w = np.array(velocity,float),np.array(angular,float)
    cov = proxy.T@proxy/len(proxy)
    inertia = (.4*sphere*sphere*np.eye(3) if sphere is not None else np.trace(cov)*np.eye(3)-cov)
    inverse = np.linalg.inv(inertia+np.eye(3)*max(1e-8,np.trace(cov)*.03))
    up = np.array([0.,1.,0.])
    nstep = max(3,int(np.ceil(180./fps)))
    dt = 1./(fps*nstep)
    radius = sphere if sphere is not None else max(.015,np.linalg.norm(proxy,axis=1).max())
    poses=[start]
    quiet=0.
    for f in range(1,min(frames,int(8*fps)+1)):
        if body is not None:
            current=track[min(f-1,len(track)-1)]
            travel=track[min(f,len(track)-1)]-current
        for step in range(nstep):
            v[1] -= 9.81*dt
            center += v*dt
            rot = _turn(w*dt)@rot
            if body is not None:
                elapsed=(f-1)/fps+(step+1)*dt
                endpoints=current+(step+1)/nstep*travel
                old_hand=grace_mask if elapsed<(.12 if sphere is not None else .085) else never
                tensor=rot@inverse@rot.T
                for _ in range(3):
                    if sphere is None:
                        hit=deepest_contact(surface@rot.T+center,endpoints,radii,center,radius,old_hand)
                    else:
                        from .prop_body import sphere_contact
                        hit=sphere_contact(center,sphere,endpoints,radii,old_hand)
                    if hit is None:
                        break
                    depth,normal,point,j,on_bone=hit
                    r=point-center
                    bone_v=(travel[j,0]*(1.-on_bone)+travel[j,1]*on_bone)*fps
                    speed=(v+np.cross(w,r)-bone_v)@normal
                    if speed<0.:
                        moment=np.cross(r,normal)
                        jn=-1.12*speed/(1.+moment@tensor@moment)
                        v+=jn*normal
                        w+=tensor@(moment*jn)
                    center+=normal*(depth+.0005)
                    quiet=0.
            world = proxy@rot.T
            low = -sphere if sphere is not None else world[:,1].min()
            if center[1]+low <= floor:
                center[1] = floor-low
                patch=world[world[:,1] <= low+.0015]
                r = -sphere*up if sphere is not None else patch.mean(axis=0)
                tensor = rot@inverse@rot.T
                def effective(axis):
                    cross=np.cross(r,axis)
                    return 1.+cross@tensor@cross
                def kick(impulse):
                    v[:] += impulse
                    w[:] += tensor@np.cross(r,impulse)
                normal=(v+np.cross(w,r))[1]
                if normal < 0.:
                    rebound=(.59 if sphere is not None else .27) if normal < -.42 else 0.
                    j=-(1.+rebound)*normal/effective(up)
                    kick(j*up)
                    slip=v+np.cross(w,r);slip[1]=0.
                    speed=np.linalg.norm(slip)
                    if speed>1e-8:
                        tangent=slip/speed
                        kick(-min(.62*j,speed/effective(tangent))*tangent)
                flat = (len(patch)>=3 and np.ptp(patch[:,0])>.24*radius
                        and np.ptp(patch[:,2])>.24*radius)
                drag = .095 if sphere is not None else (1. if flat else .14)
                v[[0,2]] *= np.exp(-drag*dt*4.)
                w *= np.exp(-drag*dt*4.)
                if np.linalg.norm(v)<.055 and np.linalg.norm(w)*radius<.055:
                    quiet+=dt
                else:
                    quiet=0.
            else:
                quiet=0.
        # Full mesh guard, independent of the smaller support proxy.
        center[1] = max(center[1], floor+(sphere if sphere is not None else -float(np.min(local@rot[1,:]))))
        pose=np.eye(4);pose[:3,:3]=rot;pose[:3,3]=center-rot@pivot
        poses.append(pose)
        # A later animated limb can still bump an apparently resting prop.
        if body is None and quiet>.20:
            break
    return poses
