"""Propose visible, directed prop axes near the selected actor's palms.

This CPU-only proposal stage uses no class model. A candidate needs a long,
bounded stripe or a compact projection aligned with a closed hand, plus
agreement across observations. An empty list means manual marks are safer.
"""
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import cv2
import numpy as np


_SAMPLE_COUNT = 48


def _norm(v):
    return np.linalg.norm(v, axis=-1)


def _observations(project, frames):
    path = project / 'rgb_fusion.npz'
    if not path.is_file():
        return None
    shapes = dict(hands=(2, 21, 3), body=(12, 3), boxes=(4,), observed=())
    try:
        # Never deserialize pose objects or read a full motion archive.
        with ZipFile(path) as src:
            for name, dims in shapes.items():
                if name+'.npy' in src.namelist():
                    if src.getinfo(name+'.npy').file_size > 4096+frames*8*int(np.prod(dims)):
                        return None
        with np.load(path, allow_pickle=False) as data:
            arrays = {name:data[name] for name in shapes if name in data}
        if 'hands' not in arrays or any(a.shape!=(frames, *shapes[k]) or a.dtype.kind not in 'buif'
                                        for k,a in arrays.items()):
            return None
    except (OSError,ValueError,TypeError,BadZipFile,EOFError):
        return None
    return arrays


def _palms(obs, i, size):
    if 'observed' in obs and obs['observed'][i]!=1:
        return
    hands = obs['hands'][i].astype(float)
    reliable = (np.isfinite(hands).all(2) & (hands[:,:,2]>.26)
                & (hands[:,:,:2]>=0.).all(2) & (hands[:,:,:2]<size).all(2))
    good = reliable.sum(1)>=8
    if not good.any():
        return
    centers = np.array([np.median(h[mask,:2],axis=0) if ok else [0.,0.]
                        for h,mask,ok in zip(hands,reliable,good)])
    # Estimate palm width from several joints. Perspective and occlusion
    # can collapse a single wrist-to-knuckle distance.
    lengths = []
    for h,mask,ok in zip(hands,reliable,good):
        if ok and mask[0]:
            lengths.extend(_norm(h[1:,:2][mask[1:]]-h[0,:2]))
    if 'boxes' in obs:
        extent = np.max(obs['boxes'][i,2:]-obs['boxes'][i,:2])
    else:
        extent = max(size)
    if not np.isfinite(extent) or extent<32:
        return
    scale = np.clip(np.median(lengths) if lengths else extent*.055,extent*.035,extent*.088)
    if scale<6:
        return
    body = obs['body'][i] if 'body' in obs else None
    for j in np.flatnonzero(good):
        center = centers[j]
        other = centers[1-j] if good[1-j] else None
        arm = None
        if body is not None and np.isfinite(body[j+2]).all() and body[j+2,2]>.28:
            arm = center-body[j+2,:2]
        if arm is None or _norm(arm)<1.2*scale:
            arm = center-hands[j,0,:2] if reliable[j,0] else None
        if arm is not None:
            arm = arm/_norm(arm) if _norm(arm)>.46*scale else None
        yield center,other,arm,float(scale)


def _strips(gray, lines, hand):
    """Sample across line segments pointing away from the hands, in palm units."""
    center,other,arm,scale = hand
    # An upper hand, or muzzle end, must be on the far side of the wrist.
    segments = (lines-center)/scale
    length = _norm(segments[:,1]-segments[:,0])
    axis = (segments[:,1]-segments[:,0])/np.maximum(length[:,None],1.e-6)
    middle = segments.mean(1)
    axis[(middle*axis).sum(1)<0.] *= -1.
    along = (middle*axis).sum(1)
    across = axis[:,::-1]*[-1.,1.]
    offset = (middle*across).sum(1)
    near,far = along-.5*length,along+.5*length
    valid = (abs(offset)<1.12)&(near<4.)&(far>.93)&(near>-.9)&(length>.51)
    separation = (center-other)/scale if other is not None else np.zeros(2)
    behind = axis @ separation
    rear = offset+across @ separation
    alignment = axis @ arm if arm is not None else np.zeros(len(lines))
    # A two-hand long prop can be oblique to both forearms. Short props
    # require a visible extension in the direction of a forearm.
    pistol = ((_norm(separation)<1.45)&(alignment>.84)&(near<.88)&(far<3.65)&(length>.56))
    rifle = ((behind>1.55)&(behind<6.2)&(abs(rear)<1.8)&(alignment>-.25)&(far>1.75))
    sword = ((behind>-.32)&(abs(rear)<1.22)&(abs(offset)<.83)&(alignment>-.30)
             &(length>1.52)&(far>3.1))
    ids = np.flatnonzero(valid & (pistol|rifle|sword))
    if not len(ids):
        return
    # Bound work even on dense fences or foliage.
    ids = ids[np.argsort(-length[ids])[:32]]
    x = np.arange(-8,121)*.1
    y = np.arange(-18,19)*.05
    pixels = center + scale * (axis[ids,None,None,:]*x[None,None,:,None]
                               + across[ids,None,None,:]*(offset[ids,None,None]+y[None,:,None])[...,None])
    patches = cv2.remap(gray,pixels.astype(np.float32).reshape(-1,len(x),2),None,
                        cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    patches = patches.reshape(len(ids),len(y),len(x)).astype(np.float32)
    # A single boundary (wall, arm or horizon) is not sufficient. Seek
    # opposite luminance changes above and below the same local ridge.
    shifts = np.arange(-8,9)
    mid = patches[:,18+shifts]
    diff = []
    for width in (2,4,6,9):
        a,b = mid-patches[:,18+shifts-width],mid-patches[:,18+shifts+width]
        diff.append(np.maximum(np.minimum(a,b),np.minimum(-a,-b)))
    contrast = np.maximum.reduce(diff)
    strength = np.clip((contrast-9.)/37.,0.,1.)
    # Rank the support near the hand, before trying to extend to the tip.
    for index,k in enumerate(ids):
        lo = max(.5,near[k])
        hi = min(far[k],lo+3.0)
        region = (x>lo-.05)&(x<hi+.05)
        if region.sum()<3:
            continue
        scores = strength[index][:,region].mean(1)
        shift = np.argmax(scores-.018*abs(shifts))
        if scores[shift]<.38:
            continue
        band = strength[index,shift]
        filtered = np.convolve(band,[.15,.25,.25,.20,.15],mode='same')
        # Find a continuous band and terminate at the first persistent gap.
        on = filtered>.26
        start = np.flatnonzero(on & (x>=.35) & (x<1.6))
        if not len(start):
            continue
        gaps = np.flatnonzero(~on[start[0]:-1]&~on[start[0]+1:])
        if not len(gaps):
            continue
        end = start[0]+gaps[0]-1
        tip = x[end]
        if tip<1.:
            continue
        d = offset[k]+.05*shifts[shift]
        path = (x>=.5)&(x<=tip)
        support = float(band[path].mean())
        if support<.41:
            continue
        point = center+scale*across[k]*d
        close = scores[shift]
        reach = min(far[k],tip)/tip
        u = axis[k]
        seeds = []
        if sword[k] and tip>4.6 and length[k]>2. and abs(d)<.66 and near[k]<2.1:
            score = .34*support+.18*close+.23*min(1.,length[k]/5.)+.13*reach+.12*(1.-abs(d))
            seeds.append(('sword',score,.50))
        if rifle[k] and 2.45<tip<7.2 and abs(d)<.80 and near[k]<2.65:
            score = .31*support+.20*close+.20*min(1.,tip/4.)+.18*reach+.11*min(1.,length[k]/2.)
            seeds.append(('rifle',score,-behind[k]-2.65))
        if pistol[k] and 1.07<tip<2.8 and .10<abs(d)<1. and near[k]<.85:
            # Favour a well-defined end, not a row of repeated fence slats.
            more = band[(x>tip+.25)&(x<tip+1.6)].mean()
            score = .32*support+.22*close+.22*alignment[k]+.12*reach+.12*min(1.,length[k]/1.25)-.25*more
            seeds.append(('pistol',score,-.29))
        for kind,score,base in seeds:
            distance = max(tip,far[k]) if kind == 'sword' else tip
            ends = point + np.array([[base],[distance]])*scale*u
            if (ends>=0.).all() and (ends<=gray.shape[::-1]).all() and _norm(ends[1]-ends[0])>=12.:
                yield kind,float(score),ends,scale


def _detect(gray, detector, hands):
    if not hands:
        return {}
    # Use one bounded crop around the reliable hands. The video itself
    # remains at its original resolution for the final normalised marks.
    points = np.array([h[0] for h in hands])
    pad = max(h[-1] for h in hands)*10.
    x,y = np.maximum(0,(points.min(0)-pad).astype(int))
    u,v = (points.max(0)+pad).astype(int)
    roi = gray[y:v,x:u]
    if min(roi.shape)<8:
        return {}
    segments = detector.detect(roi)[0]
    best = {}
    if segments is not None:
        lines = segments.reshape(-1,2,2)+[x,y]
        for hand in hands:
            for kind,score,ends,scale in _strips(gray,lines,hand):
                if score>best.get(kind,(0.,))[0]:
                    best[kind]=(score,ends,scale)
    return best


def _select(found, size, frames, samples=_SAMPLE_COUNT):
    # Require nearby frames with consistent direction and apparent length.
    # This rejects a fist crossing an isolated line or a fence in the background.
    step = max(1., (frames-1)/(samples-1))
    winners = {}
    for kind,hits in found.items():
        strong = [hit for hit in hits if hit[1]>.69]
        if len(strong)<2:
            continue
        times,scores,axes,palms = map(np.array,zip(*strong))
        length = _norm(axes[:,1]-axes[:,0])
        direction = (axes[:,1]-axes[:,0])/length[:,None]
        delta = abs(times[:,None]-times)
        nearby = ((delta>0)&(delta<=2.5*step)&(direction @ direction.T>.90)
                  &(abs(np.log(length[:,None]/length))<.47)
                  &(_norm(axes[:,None,0]-axes[:,0])<palms*4.))
        accepted = np.flatnonzero(nearby.any(1))
        if len(accepted)<max(2,min(6,int(np.ceil(.12*frames)))):
            continue
        quality = scores + .035*nearby.sum(1)
        if kind == 'pistol':
            quality += .08*np.minimum(length/palms,2.)
        floor = scores[accepted].max()-.095
        choices = []
        for j in accepted[np.argsort(-quality[accepted])]:
            i,score,ends,_ = strong[j]
            if score<floor or any(abs(f-i)<2.*step for f,*_ in choices):
                continue
            choices.append((i,kind,round(score,4),(ends/size).ravel().tolist()))
            if len(choices)==8:
                break
        winners[kind] = scores[accepted].sum(),choices
    return max(winners.values(),default=(0.,[]),key=lambda x:x[0])[1]


def candidates(project, frames, progress=None, *, quick=False):
    """Return (zero-based frame, kind, confidence, normalized A/B) proposals.

    Ranked by temporal support and contrast, not frame number. The class
    is a visual hypothesis, not a match against a library of known objects.
    """
    path = Path(project)
    if type(frames) is not int or frames<2 or not (path/'input.mp4').is_file():
        return []
    cap = cv2.VideoCapture(str(path/'input.mp4'))
    try:
        size = np.array([int(cap.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT)])
        if not cap.isOpened() or min(size)<8 or round(cap.get(cv2.CAP_PROP_FRAME_COUNT))!=frames:
            return []
        obs = _observations(path,frames)
        if obs is None:
            return []
        count = min(24 if quick else _SAMPLE_COUNT,frames)
        indices = np.linspace(0,frames-1,count).round().astype(int)
        if quick:
            # A reliable open palm should not trigger the expensive detector.
            # Retain covered or ambiguous knuckles for geometric verification.
            from .rod_contact import _finger_evidence
            hands = obs['hands'][indices]
            centers = np.median(hands[:,:,[5,9,13,17],:2],axis=2)
            opened = _finger_evidence(hands,centers,size)>0.
            for frame,row in zip(indices,opened):
                obs['hands'][frame,row,:,2] = 0.
        detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_NONE)
        found = {}
        if progress:
            progress(0,len(indices))
        previous = -1
        scale = min(1.,960./max(size))
        for done,i in enumerate(indices,1):
            hands = list(_palms(obs,i,size))
            if hands:
                if i-previous>24:
                    if not cap.set(cv2.CAP_PROP_POS_FRAMES,int(i)):
                        return []
                else:
                    for _ in range(previous+1,i):
                        if not cap.grab():
                            return []
                ok,image = cap.read()
                previous=i
                if not ok or not np.array_equal(image.shape[1::-1],size):
                    return []
                gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
                if scale<1.:
                    gray = cv2.resize(gray,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
                    hands = [(a*scale,b*scale if b is not None else b,c,d*scale) for a,b,c,d in hands]
                for kind,(score,ends,palm) in _detect(gray,detector,hands).items():
                    found.setdefault(kind,[]).append((int(i),score,ends/scale,palm/scale))
            if progress:
                progress(done,len(indices))
        return _select(found,size,frames,count)
    finally:
        cap.release()
