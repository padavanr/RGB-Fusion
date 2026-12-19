"""Fit a rigid prop to the selected actor's 2D Fusion observations."""
import json
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np

from .retarget.file_paths import io_path


def _read(project, size, frames):
    """Keep track, pose and confidence in the same image and time domain."""
    project = Path(project)
    path = Path(io_path(project/'rgb_fusion.npz'))
    try:
        info = Path(io_path(project/'rgb_fusion.json'))
        timing = json.loads(info.read_text('utf8'))['timing']
        scale = np.asarray(size,dtype=float)/[timing['width'],timing['height']]
        fps = float(timing['fps'])
        if (timing['frames']!=frames or not 1.<=fps<=240. or scale.shape!=(2,)
                or not np.isfinite(scale).all() or scale.min()<=0.
                or abs(scale[0]/scale[1]-1.)>.01):
            return None,None,30.
        with ZipFile(path) as archive, np.load(path,allow_pickle=False) as data:
            def points(key, shape):
                if key not in data.files or archive.getinfo(key+'.npy').file_size>8*np.prod(shape)+4096:
                    return None
                v = data[key]
                if v.shape!=shape or v.dtype.kind!='f':
                    return None
                v = v.astype(float)
                v[~np.isfinite(v).all(-1)] = 0.
                v[...,:2] *= scale
                v[...,2] = np.clip(v[...,2],0.,1.)
                return v
            return points('body',(frames,12,3)),points('hands',(frames,2,21,3)),fps
    except (OSError, EOFError, ValueError, TypeError, KeyError, BadZipFile):
        return None,None,30.


def landmarks(project, size, frames):
    """Return optional COCO body and left/right hands in video pixels (x,y,score)."""
    return _read(project,size,frames)[:2]


def _norm(v):
    return np.linalg.norm(v,axis=-1)


def _quantile(values, weights, q=.5):
    order = np.argsort(values)
    cdf = np.cumsum(weights[order])
    return float(values[order[np.searchsorted(cdf,q*cdf[-1])]])


def _scale(body, hands, count):
    """Approximate pixels per metre from several independently projected limbs."""
    if body is not None:
        # A limb pointing towards the lens shortens. Use the upper middle of
        # the estimates, rejecting both end-on segments and isolated outliers.
        a = [0,1,2,3,0,1,6,7,8,9]
        b = [2,3,4,5,6,7,8,9,10,11]
        ratio = _norm(body[:,a,:2]-body[:,b,:2]) / np.repeat([.30,.26,.51,.43,.43],2)
        ratio[np.minimum(body[:,a,2],body[:,b,2])<.3] = 0.
        n = (ratio>0.).sum(1)
        estimate = np.sort(ratio)[:,::-1][np.arange(count),np.floor(.3*n).astype(int)]
        estimate[n<3] = 0.
    else:
        estimate = np.zeros(count)
    if hands is not None and not np.all(estimate):
        wrist,knuckle = hands[:,:,0],hands[:,:,9]
        width = _norm(wrist[...,:2]-knuckle[...,:2])
        width[np.minimum(wrist[...,2],knuckle[...,2])<.35] = 0.
        estimate = np.where(estimate>0.,estimate,width.max(1)/.095)
    good = estimate>0.
    if not good.any():
        return None
    median = np.median(estimate[good])
    return np.where(good,np.clip(estimate,.5*median,2.*median),median)


def _palms(body, hands, scale, size):
    """Prefer the knuckles. A visible wrist can stand in for occluded fingers."""
    wrist = body[:,4:6] if body is not None else hands[:,:,0]
    center, score = wrist[...,:2].copy(),wrist[...,2].copy()
    if body is not None:
        direction = center-body[:,2:4,:2]
        length = _norm(direction)
        center += direction*np.where(body[:,2:4,2]>.3,
                    np.minimum(.3,.065*scale[:,None]/np.maximum(length,1.)),0.)[...,None]
    opened = np.zeros(score.shape,bool)
    if hands is not None:
        from .rod_contact import _finger_evidence
        bases = hands[:,:,[5,9,13,17]]
        weights = np.where(bases[...,2]>=.24,bases[...,2],0.)
        valid = (weights>0.).sum(2)>=2
        mcp = (bases[...,:2]*weights[...,None]).sum(2)/np.maximum(weights.sum(2),1.e-6)[...,None]
        visible = wrist[...,2]>.25
        valid &= ~visible | (_norm(mcp-wrist[...,:2])<.18*scale[:,None])
        mcp += .15*(wrist[...,:2]-mcp)*visible[...,None]
        center = np.where(valid[...,None],mcp,center)
        score = np.where(valid,np.maximum(score,weights.mean(2)),score*.8)
        opened = _finger_evidence(hands,center,size)>0.
    return center,score,opened


def _keys(lead, held, released, scores, fps, default):
    """Require sustained evidence for a change. Missing points do not release."""
    name = 'right' if lead else 'left'
    flags = held.astype(int)-released.astype(int)
    known = flags!=0
    both = (flags @ scores)>0 if known.any() else default
    result = []
    start = 0
    # A short inconsistent detection must not become a one-frame handoff.
    for stop in np.r_[np.flatnonzero(flags[1:]!=flags[:-1])+1,len(flags)]:
        if flags[start] and stop-start>=max(4,round(.4*fps)):
            mode = ('both_' if flags[start]>0 else '')+name
            if not result or result[-1][1]!=mode:
                result.append([int(start) if result else 0,mode])
        start = stop
    return result or [[0,('both_' if both else '')+name]]


def _stock_contact(body,base,seen,scale,fps):
    """Blend shoulder contact from the visible rear end, without popping
    on isolated bad masks. Hold the state through occlusions.
    """
    shoulders = body[:,:2]
    distance = _norm(shoulders[:,:,:2]-base[:,None,:])/scale[:,None]
    distance[shoulders[:,:,2]<.3] = np.inf
    gap = distance.min(1)
    visible = np.flatnonzero(seen & np.isfinite(gap))
    if not len(visible):
        return None
    state = float(gap[visible[0]]<=.25)
    values = np.full(len(base),state)
    for i in visible:
        if gap[i]<.20:
            state = 1.
        if gap[i]>.32:
            state = 0.
        values[i] = state
    indices = np.searchsorted(visible,np.arange(len(base)),side='right')-1
    values = values[visible[indices.clip(0)]]
    radius = min(12,max(1,round(.075*fps)))
    # Remove momentary jumps, then ease onto and off the shoulder.
    kernel = np.ones(2*radius+1)/(2*radius+1)
    def avg(v):
        return np.convolve(np.pad(v,radius,mode='edge'),kernel,mode='valid')
    smooth = avg(avg((avg(values)>.5).astype(float)))
    return np.clip(smooth,0.,1.).round(4).tolist()


def _fall_start(frames, y, fps):
    """Estimate the last held frame from a short *observed* descent.

    Fit gravity to the centre, so a spinning prop does not look like a fall.
    A short linear path may instead be a release with initial velocity.
    """
    dy = np.diff(y)
    if (len(dy)<3 or y[-1]-y[0]<.16 or np.count_nonzero(dy>0.)<3
            or dy.max()>.58*(y[-1]-y[0]) or dy.min()<-.04):
        return None,False
    t = (frames-frames[0])/fps
    speed_samples = dy/np.diff(t)
    moving = np.flatnonzero(speed_samples>.30)
    if not len(moving):
        return None,False
    first = moving[0]
    if np.ptp(speed_samples[first:])<.20:
        return int(frames[first]),False
    design = np.column_stack((np.ones_like(t),t,.5*t*t))
    coefficients = np.linalg.lstsq(design,y,rcond=None)[0]
    _,speed,gravity = coefficients
    error = np.max(np.abs(y-design@coefficients))
    if 3.5<gravity<18. and error<.018:
        # Projected acceleration depends on the view and body scale.
        # Avoid extrapolating across an invisible part of the track.
        vertex = frames[0]-speed*fps/gravity
        if frames[0]-.12*fps<=vertex<=frames[-1]-.08*fps:
            return round(float(vertex)),True
    if error>.035:
        return None,False
    return int(frames[first]),False


def _release(prop,points,seen,palms,score,opened,scale,fps):
    """Require a previously seated grip, a visible independent fall and
    sustained separation from both palms. Losing a track is not a drop.
    """
    n = len(points)
    span = max(3,round(.13*fps))
    window = max(3,round(.20*fps))
    if n<2*span+1:
        return None
    axis = points[:,1]-points[:,0]
    seen = seen & np.isfinite(points).all((1,2)) & (_norm(axis)>=1.)
    kind = prop['kind']
    if kind=='sword':
        anchor = points[:,0]-.10*scale[:,None]*axis/np.maximum(_norm(axis),1.)[:,None]
    else:
        anchor = points[:,0]+(.30 if kind=='rifle' else .20)*axis
    radii = _norm(palms-anchor[:,None])/scale[:,None]
    if kind=='rifle':
        radii = np.minimum(radii,_norm(palms-(points[:,0]+.59*axis)[:,None])/scale[:,None])
    near = (radii<.20)&(score>.24)&~opened
    held = near.any(1)&seen
    free = ((radii>.24)|((radii>.14)&opened)).all(1)&(score>.24).all(1)&seen
    if not held.any() or not free.any():
        return None
    # Keep short gaps inside a track, but never fit the hand fallback or
    # connect a newly found remote object to a grip before an occlusion.
    ids = np.flatnonzero(seen)
    breaks = np.r_[True,np.diff(ids)>max(2,round(.075*fps))]
    first = np.maximum.accumulate(np.where(breaks,ids,0))
    begin = np.maximum(first,ids-window)
    cy = points[:,:,1].mean(1)
    descent = (cy[ids]-cy[begin])/scale[ids]
    count = np.r_[0,np.cumsum(free)]
    sustained = free & ((count[1:]-count[np.maximum(0,np.arange(n)+1-span)])>=max(3,span-1))
    for j in np.flatnonzero((descent>=.16) & seen[begin]):
        end = ids[j]
        # Confirm both wrists clear, with time for an exchange between hands.
        clear = np.flatnonzero(sustained[end:end+2*span+1])
        if not len(clear):
            continue
        last = end+clear[0]
        if np.any(held[last:last+2*span+1]) or not seen[end:last+1].all():
            continue
        frames = ids[np.searchsorted(ids,begin[j]):j+1]
        k,ballistic = _fall_start(frames,(cy[frames]-cy[end])/scale[end],fps)
        if k is None:
            continue
        k = max(int(first[j]),k)
        if not seen[k]:
            k = int(ids[np.searchsorted(ids,k)])
        start = max(first[j],k-round(.95*fps))
        prior = np.flatnonzero(held[start:min(end,k+span)])+start
        if len(prior)<span:
            continue
        grip = prior[-1]
        # An established grip can outlive poor wrist estimates only while
        # the object stays visible and exhibits an actual gravity arc.
        if k-grip>span and (not ballistic or np.median(score[grip:k].max(1))>.46):
            continue
        active = int(np.argmin(np.where(near[grip],radii[grip],np.inf)))
        fall = (anchor[last,1]-anchor[k,1])/scale[k]
        hand = (palms[last,active,1]-palms[k,active,1])/scale[k]
        if (fall>.13 and fall-hand>.16
                and anchor[last,1]-palms[last,active,1]>.18*scale[last]):
            return int(k)
        # On a tumbling item the hilt may briefly swing upwards while
        # the true centre descends. Require gravity and a separating grip.
        if (ballistic and (cy[last]-cy[k])/scale[k]-hand>.26
                and radii[last,active]-radii[k,active]>.18):
            return int(k)
    return None


def context(prop,project,*,observations=None):
    """Classify contacts from this take. Save plain data for offline export.

    An optional full-length second pass provides normalized endpoints and
    confidence for fall detection only. It can translate the last known
    axis when only its centre is tracked. Never persist these extra points.
    """
    track = prop.get('track')
    if not track or prop['motion']!='video' or project is None:
        return prop
    size = track['size']
    samples = np.asarray(track['samples'],float)
    body,hands,fps = _read(project,size,len(samples))
    scale = _scale(body,hands,len(samples))
    if scale is None:
        return prop
    endpoints = samples[:,:4].reshape(-1,2,2)*size
    seen = samples[:,4]>.18
    if prop['kind']=='rifle' and body is not None:
        weights = _stock_contact(body,endpoints[:,0],seen,scale,fps)
        if weights is not None:
            prop['stock_contact'] = weights
            prop.pop('shoulder',None)
    if prop.get('manual_release'):
        return prop  # An explicit timeline edit wins over auto-detection.
    palms,score,opened = _palms(body,hands,scale,size)
    if observations is not None:
        rows = np.asarray(observations,float)
        if rows.shape not in ((len(samples),5),(len(samples),14)):
            raise ValueError('Invalid prop release observations.')
        valid = np.isfinite(rows[:,:5]).all(1)
        endpoints = np.where(valid[:,None],rows[:,:4],0.).reshape(-1,2,2)
        center = endpoints.mean(1)
        seen = (valid & (rows[:,4]>.18) & (rows[:,4]<=1.)
                & ((center>=0.)&(center<=1.)).all(1))
        endpoints *= size
    release = _release(prop,endpoints,seen,palms,score,opened,scale,fps)
    if release is not None:
        prop['drop_frame'] = release
    else:
        prop.pop('drop_frame',None)
    return prop


def _blade_hand(relative,fps,fallback):
    """Prefer a sustained fast stroke over a raised but passive guard hand."""
    gap = max(1,round(.1*fps))
    if len(relative)<max(5,3*gap):
        return fallback
    speed = _norm(relative[gap:]-relative[:-gap])*(fps/gap)
    # A single mistracked wrist causes a couple of spikes. Require repeated
    # movement and an unambiguous margin over the other hand.
    activity = np.percentile(speed,80,axis=0)
    lead = int(np.argmax(activity))
    if activity[lead]>max(.8,1.25*activity[1-lead]):
        return lead
    return fallback


def capture_grip(anchors,prop,fps):
    """Choose one or both hands for a new physical mesh without a video axis."""
    from .retarget.contact_lock import frames_for
    from .retarget.prop_motion import _hands,HANDS
    matrices = frames_for(anchors)
    roles = anchors['roles']
    first = _hands(anchors,prop)
    palms = np.stack([(matrices[:,roles[h]]@first[h][0])[:,:3,3] for h in HANDS],axis=1)
    long_sword = (prop['kind']=='sword' and 'custom' in prop and prop['length_cm']>50.
                  and prop.get('grip_solver') in (2,3) and prop['motion']=='follow' and 'track' not in prop)
    if long_sword:
        thumbs = np.stack([matrices[:,roles[h],:3,:3]@first[h][0][:3,1] for h in HANDS],axis=1)
    neck = roles['Neck']
    chest = (matrices[:,neck]@anchors['bind'][neck])[:,:3,3]
    del matrices
    separation = _norm(palms[:,0]-palms[:,1])
    reach = _norm(palms-chest[:,None])
    speed = _norm(np.diff(palms,axis=0,prepend=palms[:1]))*fps
    activity = np.median(palms[:,:,1]-chest[:,None,1]+.12*np.minimum(speed,2.),axis=0)
    lead = int(activity[1]>=activity[0]-.04)
    if prop['kind']=='sword' and 'custom' in prop and prop['length_cm']<=50.:
        # A short grip does not acquire a second hand just because the
        # wrists cross. Explicit grip keys and a measured track take priority.
        lead = _blade_hand(palms-chest[:,None],fps,lead)
        return [[0,('left','right')[lead]]]
    gap = prop['spacing_cm']*.01
    close = separation<max(.19,gap+.15)
    if long_sword:
        # A nearby free hand is not necessarily on the hilt. Require both
        # socket axes to support the same signed grip. An occluded or
        # ambiguous hand does not itself constitute evidence of a release.
        axis = (palms[:,1]-palms[:,0])/np.maximum(.04,separation)[:,None]
        alignment = np.einsum('tij,tj->ti',thumbs,axis)/np.maximum(_norm(thumbs),1.e-6)
        right = close & (alignment>.15).all(1)
        left = close & (alignment<-.15).all(1)
        if abs(right.sum()-left.sum())>=max(4,round(.4*fps)):
            lead = int(right.sum()>left.sum())
        close = right if lead else left
    if prop['kind']=='rifle' and close.any():
        lead = int(np.median(reach[close,1]-reach[close,0])<=.02)
    apart = separation>max(.28,gap+.26)
    keys = _keys(lead,close,apart,np.ones(len(palms)),fps,prop['kind']=='rifle')
    if (prop['kind']=='staff' and prop.get('grip_solver') in (2,3) and 'custom' in prop
            and prop.get('motion')=='follow' and not prop.get('rigid_bow') and 'track' not in prop):
        from .retarget.staff_grip import exchanges
        keys = exchanges(keys,close,apart,separation-gap,fps)
    return keys


def fit(project, size, kind, samples):
    """Infer a portable prop preset from a directed, normalized image segment.

    The line spans the stock and muzzle, rear and front of the slide, or
    guard and tip. Use a standard grip diameter since a centreline alone
    does not measure thickness. Preserve the actor's original pose offsets.
    """
    defaults = {'rifle':(96.,26.), 'pistol':(22.,0.), 'sword':(120.,16.)}
    if kind not in defaults:
        raise ValueError('Unknown prop type.')
    track = np.asarray(samples,dtype=float)
    if (track.ndim!=2 or track.shape[1]!=5 or not len(track) or not np.isfinite(track).all()
            or np.shape(size)!=(2,) or not np.isfinite(size).all() or min(size)<1):
        raise ValueError('Invalid prop observations.')
    length,spacing = defaults[kind]
    prop = dict(kind=kind,diameter_mm=32.,length_cm=length,spacing_cm=spacing,
                motion='follow',stance=False,angles=[0.,0.,0.],offset_cm=[0.,0.,0.],
                keys=[[0,'both_right' if kind=='rifle' else 'right']])
    if kind=='rifle':
        prop['shoulder'] = True
    n = len(track)
    body,hands,fps = _read(project,size,n)
    scale = _scale(body,hands,n)
    if scale is None:
        return prop
    ends = track[:,:4].reshape(-1,2,2)*size
    line = ends[:,1]-ends[:,0]
    pixels = _norm(line)
    direction = line/np.maximum(pixels,1.)[:,None]
    span = pixels/scale
    confidence = np.where((pixels>=4.) & (track[:,4]>.1),np.minimum(1.,track[:,4]),0.)
    if np.count_nonzero(confidence)<min(n,3):
        return prop

    center,score,opened = _palms(body,hands,scale,size)
    delta = (center-ends[:,:1])/scale[:,None,None]
    along = np.sum(delta*direction[:,None,:],axis=2)
    across = np.sum(delta*direction[:,None,::-1]*[1.,-1.],axis=2)
    # The hands lie behind a sword guard. Some detectors instead supply
    # the whole silhouette, including the pommel.
    origin = {'rifle':.30,'pistol':.20,'sword':0.}[kind]
    x = along-origin*span[:,None]
    visible = (score>=.23) & (confidence[:,None]>0.)
    near = visible & (abs(across)<.24)
    if kind=='rifle':
        near &= (x>-.18) & (x<.56)
    elif kind=='pistol':
        near &= abs(x)<.20
    else:
        near &= (x>-.43) & (x<.32)
    near &= ~opened
    pair = near.all(1)
    gap = _norm(delta[:,1]-delta[:,0])
    pair &= gap < {'rifle':.55,'pistol':.19,'sword':.40}[kind]
    pair &= abs(across[:,1]-across[:,0])<.19
    # The leading palm is closest to the guard on a sword and furthest
    # from the muzzle on a firearm. Project before voting so mirrored and
    # rotated views work identically. A lone palm wins by proximity.
    target = -.10 if kind=='sword' else 0.
    cost = np.hypot(x-target,across)
    proximity = np.where(near,np.clip(1.-cost/.4,.05,1.),0.)
    order = (x[:,1]-x[:,0])*(1. if kind=='sword' else -1.)
    vote = np.where(pair,np.clip(order/.08,-1.,1.),proximity[:,1]-proximity[:,0])
    lead = int((vote @ confidence)>=0.)
    j = 1-lead
    clear = visible.all(1) & near[:,lead] & (opened[:,j] | (gap>
            {'rifle':.64,'pistol':.25,'sword':.48}[kind]) | (abs(across[:,j])>.30))
    prop['keys'] = _keys(lead,pair,clear,confidence,fps,kind=='rifle' and not visible[:,j].any())

    # Estimate length from broadside views and regularize towards a typical
    # size. Use the same image scale for the two contact centres.
    if kind!='pistol' and np.count_nonzero(pair)>=min(3,n):
        separation = _quantile(np.abs(order),pair*confidence,.7)
        lower,upper = (.22,.38) if kind=='rifle' else (.14,.32)
        spacing = round(float(np.clip(65.*separation+.35*spacing,100.*lower,100.*upper)),1)
    observed = _quantile(span,confidence,.70)
    if kind=='sword':
        has_handle = near[:,lead].any() and _quantile(x[:,lead],near[:,lead]*confidence)>.06
        if not has_handle:
            observed += spacing*.01+.206
    lo,hi = {'rifle':(.78,1.25),'pistol':(.16,.32),'sword':(.65,1.8)}[kind]
    if .55*lo <= observed <= 1.6*hi:
        length = round(float(np.clip(65.*observed+.35*length,100.*lo,100.*hi)),1)
    prop.update(length_cm=length,spacing_cm=spacing)
    return prop
