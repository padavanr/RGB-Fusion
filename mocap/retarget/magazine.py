"""A detachable magazine and optional replacement for preview and the FBX bake.

The primary mesh stays in item space. Each detachable copy uses a local
frame at its centre, with +Y along the insertion direction. Units are metres.
"""
from functools import lru_cache

import numpy as np

from . import prop_mesh
from .full_body_ik import _unit, _turn, _weighted_turn


def _components(vertices,faces):
    # FBX splits a vertex at a normal, colour or material boundary. Weld
    # positions only for connectivity. Never change the render vertices.
    _,index = np.unique(np.round(vertices,6),axis=0,return_inverse=True)
    ids = index.ravel()[faces]
    label = np.arange(len(vertices))
    while True:
        was = label.copy()
        low = label[ids].min(1)
        np.minimum.at(label,ids,low[:,None])
        label = label[label]
        if np.array_equal(label,was):
            return label[ids[:,0]]


def _islands(vertices,faces):
    labels = _components(vertices,faces)
    ids,inv = np.unique(labels,return_inverse=True)
    inv = inv.ravel()
    lo = np.full((len(ids),3),np.inf)
    hi = -lo
    np.minimum.at(lo,inv,vertices[faces].min(1))
    np.maximum.at(hi,inv,vertices[faces].max(1))
    return inv,lo,hi


def _candidates(lo,hi,length):
    x,y,z = (.5*(lo+hi)).T
    width,height,depth = (hi-lo).T
    return ((abs(x)<.026)&(z>.062)&(z<.29*length)&(y<.012)&(lo[:,1]<-.052)
            &(hi[:,1]>-.035)&(height>.078)&(height<.33)&(width>.012)&(width<.079)
            &(depth>.041)&(depth<.19)&(depth>width*1.25)&(height>depth*.85))


def _split(vertices,faces,builtin):
    inv,lo,hi = _islands(vertices,faces)
    mid = .5*(lo+hi)
    x,y,z = mid.T
    width,height,depth = (hi-lo).T
    # A detachable island must protrude below the receiver, ahead of the
    # rear handle. Exclude short foregrips and the long receiver itself.
    length = np.ptp(vertices[:,2])
    if builtin:
        possible = (abs(z-.125)<.003)&(height>.14)&(lo[:,1]<-.05)
    else:
        possible = _candidates(lo,hi,length)
    if not possible.any():
        return None
    i = np.argmax(np.where(possible,height*depth*width,0.))
    # Keep the separate floor plate, side panels and ribs. Do not select
    # anything welded to the receiver, even on a single-mesh OBJ.
    pad = np.array([.009,.010,.011])
    lower = lo[i]-pad
    upper = hi[i]+pad
    if not builtin:
        # A thick or canted shoe can extend past both lower corners.
        # Only relax the bounds for fittings in the bottom part of the
        # island. Never expand them towards the receiver or rear grip.
        shoe = mid[:,1]<lo[i,1]+.42*height[i]
        extra = np.clip(.45*width[i]-.010,0.,.015)
        lower = lower-shoe[:,None]*extra*np.array([0.,1.,0.])
        upper = upper+shoe[:,None]*extra*np.array([0.,0.,1.])
    keep = ((lo>=lower)&(hi<=upper)).all(1)
    keep &= mid[:,1]<hi[i,1]-.010
    selected = keep[inv]
    if selected.all() or not selected.any():
        return None
    points = vertices[np.unique(faces[selected])]
    # Estimate inclination from opposite horizontal sections. Fitting the
    # dominant PCA axis alone biases wide, curved magazines towards a corner.
    low,high = points[:,1].min(),points[:,1].max()
    slope = 0.
    if not builtin:
        slab = .24*(high-low)
        a,b = points[points[:,1]<low+slab],points[points[:,1]>high-slab]
        ca,cb = (.5*(q.min(0)+q.max(0)) for q in (a,b))
        slope = np.clip((cb[2]-ca[2])/max(.01,cb[1]-ca[1]),-.65,.65)
    frame = np.eye(4)
    frame[:3,:3] = _turn(np.array([np.arctan(slope),0.,0.]))
    q = points @ frame[:3,:3]
    frame[:3,3] = frame[:3,:3] @ (.5*(q.min(0)+q.max(0)))
    return selected,frame


def _subset(mesh,mask,local=None):
    v,f,c = mesh
    faces = f[mask]
    ids,indices = np.unique(faces,return_inverse=True)
    points = v[ids]
    if local is not None:
        points = ((points-local[:3,3]) @ local[:3,:3]).astype(np.float32)
    return points,indices.reshape(-1,3).astype(np.uint32),c[ids]


@lru_cache(maxsize=6)
def _extract(kind,length,spacing,diameter,custom):
    if kind!='rifle':
        return None
    p = dict(kind=kind,length_cm=length,spacing_cm=spacing,diameter_mm=diameter)
    if custom:
        p['custom'] = dict(custom)
    mesh = prop_mesh.geometry(p)
    result = _split(mesh[0],mesh[1],not custom)
    if result is None:
        return None
    mask,local = result
    return _subset(mesh,~mask),_subset(mesh,mask,local),local


def _key(prop):
    custom = tuple(sorted(prop['custom'].items())) if 'custom' in prop else None
    return prop['kind'],prop['length_cm'],prop['spacing_cm'],prop['diameter_mm'],custom


def available(prop):
    return prop.get('kind')=='rifle' and _extract(*_key(prop)) is not None


@lru_cache(maxsize=6)
def _placed(key,placement):
    parts = _extract(*key)
    if parts is None:
        raise ValueError('No detachable magazine found.')
    if not placement:
        return parts
    from .prop_motion import _rotation
    (v,f,c),(mv,mf,mc),seat = parts
    scale,angles,offset = placement
    r = _rotation(angles)
    t = .01*np.asarray(offset)
    local = seat.copy()
    local[:3,:3] = r @ local[:3,:3]
    local[:3,3] = t+scale*(r @ local[:3,3])
    return ((scale*(v @ r.T)+t).astype(np.float32),f,c),((mv*scale).astype(np.float32),mf,mc),local


def _parts(prop):
    placement = prop_mesh.placement_key(prop['placement']) if 'placement' in prop else None
    return _placed(_key(prop),placement)


def body(prop):
    return _parts(prop)[0]


def geometry(prop):
    return _parts(prop)[1]


def socket(prop):
    return _parts(prop)[2].copy()


def _ease(t):
    x = float(np.clip(t,0.,1.))
    return x*x*(3.-2.*x)


def _pouch(posed,anchors,hand):
    """Rest the spare against the support side of the moving torso."""
    def joint(role):
        i = anchors['roles'][role]
        return (posed[i] @ anchors['bind'][i])[:3,3]
    hips = joint('Hips')
    neck = joint('Neck')
    side = joint('LeftArm')-joint('RightArm')
    height = np.linalg.norm(neck-hips)
    up = _unit(neck-hips,np.array([0.,1.,0.]))
    forward = _unit(np.cross(side,up),np.array([0.,0.,1.]))
    basis = np.column_stack((np.cross(up,forward),up,forward))
    sign = 1.-2.*hand
    m = np.eye(4)
    # Cant the spare forward so the palm can approach with a neutral wrist.
    m[:3,:3] = basis @ _turn(np.array([-.18,sign*.28,-sign*.12])) @ _turn(np.array([.65,0.,0.]))
    m[:3,3] = hips+basis @ np.array([sign*.30,.31,.235])*height
    return m


def new_transform(posed,frame,anchors,prop,weapon):
    """Continuous approach from the torso to a moving socket, then rigid lock."""
    event = prop['reload']
    if 'pickup' not in event:
        return None
    start,approach,end = (event[k] for k in ('pickup','insert','seat'))
    seat = weapon @ socket(prop)
    if frame>=end:
        return seat
    side = 1.-2.*event['hand']
    carry = _pouch(posed,anchors,event['hand'])
    if frame<=start:
        return carry
    travel = np.clip(np.ptp(geometry(prop)[0][:,1])*.81,.066,.19)
    if frame>=approach:
        seat[:3,3] -= seat[:3,1]*travel*(1.-_ease((frame-approach)/(end-approach)))
        return seat
    u = (frame-start)/(approach-start)
    t = _ease(u)
    dest = seat[:3,3]-seat[:3,1]*travel
    rot = _weighted_turn(carry[:3,:3],seat[:3,:3],t) @ carry[:3,:3]
    arc = np.sin(np.pi*u)**2
    m = np.eye(4)
    m[:3,:3] = rot @ _turn(np.array([.27,0.,-side*.22])*arc)
    m[:3,3] = (1.-t)*carry[:3,3]+t*dest+weapon[:3,:3] @ np.array([side*.055,.045,.036])*arc
    return m

def validate(prop,n):
    event = prop['reload']
    if isinstance(event,dict) and set(event)=={'drop'}:
        # The release frame is still seated. Leave at least one free
        # sample, and never detach a magazine from a weapon already lost.
        drop = event['drop']
        if (type(drop) is not int or not 0<=drop<n-1
                or prop.get('drop_frame',n)<=drop or not available(prop)):
            raise ValueError('Invalid magazine release.')
        return
    fields = ('drop','pickup','insert','seat','release')
    if (not isinstance(event,dict) or set(event)!=set(fields+('hand',))
            or any(type(v) is not int for v in event.values()) or event['hand'] not in (0,1)
            or not 0<=event['drop']<event['insert']<event['seat']<=event['release']<n
            or not 0<=event['pickup']<event['insert']
            or prop.get('drop_frame',n)<=event['release'] or not available(prop)):
        raise ValueError('Invalid magazine change.')
    hand = event['hand']
    for i,(start,which) in enumerate(prop['keys']):
        stop = prop['keys'][i+1][0] if i+1<len(prop['keys']) else n
        if start<=event['release'] and stop>event['pickup']:
            if which.startswith('both') or int(which.endswith('right'))==hand:
                raise ValueError('The loading hand is already holding the prop.')


def _flight(prop,anchors,pose,start,before,seconds,fps):
    """Sample gravity and a short damped impact, then freeze in world space."""
    from .full_body_ik import _swing
    v = geometry(prop)[0].astype(float)
    feet = []
    for side in ('Left','Right'):
        for role,h in (('ToeBase',.025),('Foot',.08)):
            i = anchors['roles'].get(side+role)
            if i is not None:
                feet.append((pose[i] @ anchors['bind'][i])[1,3]-h)
    p = start[:3,3]
    rot = start[:3,:3]
    floor = min(min(feet,default=0.),p[1]+np.min(v@rot[1]))
    velocity = (p-before[:3,3])/max(1./fps,seconds)
    velocity *= min(1.,1.5/max(1.e-7,np.linalg.norm(velocity)))
    # A small impulse clears the well. Do not propel the empty copy
    # towards the free hand as it reaches down near the end of the clip.
    velocity += rot @ np.array([0.,-.23,.245])
    result = [start]
    hit = None
    count = anchors['frames']-prop['reload']['drop']
    for i in range(1,min(count,round(6.*fps)+1)):
        t = i/fps
        m = np.eye(4)
        r = rot @ _turn(np.array([1.66,.56,-.44])*max(0.,t-.075))
        point = p+velocity*t
        point[1] -= .5*9.81*t*t
        if hit is None and point[1]+np.min(v@r[1])<=floor:
            hit = t
            impact = r
            normal = r[:,np.argmin(np.ptp(v,axis=0))]
            up = np.array([0.,np.copysign(1.,normal[1]),0.])
            rest = _swing(normal,up) @ r
        if hit is not None:
            age = t-hit
            r = _weighted_turn(impact,rest,_ease(age/.18)) @ impact
            point = p+velocity*(hit+.085*(1.-np.exp(-age/.06)))
            point[1] = floor-np.min(v@r[1])+.015*np.sin(np.pi*min(1.,age/.11))
        m[:3,:3],m[:3,3] = r,point
        result.append(m)
        if hit is not None and t-hit>=.32:
            break
    return np.array(result)


def _released(anchors,profile,weapon=None):
    """Reconstruct the same release on a seek, including edits at the drop."""
    from .animation_layers import preview_frame
    from .contact_lock import frames_for
    from .prop_motion import transform
    prop = profile['prop']
    drop = prop['reload']['drop']
    fps = profile.get('contacts',{}).get('fps',30.)
    prev = max(0,drop-max(1,round(.065*fps)))
    cache = anchors.get('_magazine_fall')
    if weapon is None and cache and cache[0] is profile and cache[1] is prop:
        return cache[2]
    frames = frames_for(anchors)
    temporary = dict(anchors)
    temporary.pop('_prop_output',None)
    pose = preview_frame(frames[drop],drop,temporary,profile)
    local = socket(prop)
    if weapon is None:
        first = transform(pose,drop,temporary,prop) @ local
        earlier = preview_frame(frames[prev],prev,temporary,profile)
        before = transform(earlier,prev,temporary,prop) @ local
    else:
        first,before = weapon[drop] @ local,weapon[prev] @ local
    flight = _flight(prop,anchors,pose,first,before,(drop-prev)/fps,fps)
    anchors['_magazine_fall'] = profile,prop,flight
    return flight


def preview(pose,frame,anchors,prop,weapon):
    """Return the old and optional spare transforms for an independent seek."""
    drop = prop['reload']['drop']
    if frame<=drop:
        old = weapon @ socket(prop)
    else:
        flight = _released(anchors,anchors['_magazine_profile'])
        old = flight[min(frame-drop,len(flight)-1)]
    return old,current(pose,frame,anchors,prop,weapon)


def current(pose,frame,anchors,prop,weapon):
    if 'pickup' not in prop['reload']:
        return None
    # The grip solver sees the animator's stance before the final arm IK.
    # Sample that same torso in preview and export, including on a seek.
    cached = anchors.get('_magazine_current')
    if cached and cached[0] is prop and cached[1]==frame:
        return cached[2]
    return new_transform(pose,frame,anchors,prop,weapon)


def baked(anchors,profile):
    from .prop_motion import baked as weapon_track
    prop = profile['prop']
    weapon = weapon_track(anchors,profile)
    old = weapon @ socket(prop)
    spare = None
    if 'pickup' in prop['reload']:
        spare = anchors.get('_magazine_output')
        if spare is None or spare.shape!=old.shape or not np.isfinite(spare).all():
            raise ValueError('Magazine motion has not been evaluated for the entire take.')
    drop = prop['reload']['drop']
    flight = _released(anchors,profile,weapon)
    old[drop:] = flight[np.minimum(np.arange(len(old)-drop),len(flight)-1)]
    return old,None if spare is None else spare.copy()
