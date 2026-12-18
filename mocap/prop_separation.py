"""Confirm a detached, descending blade independently of the object tracker."""
from pathlib import Path

import numpy as np

from .prop_autogrip import _norm, _palms, _scale, landmarks


def _blades(detector, before, image, scale):
    # A thin, moving stripe has contrast against BOTH sides. Static furniture,
    # motion blur at clothing edges and isolated highlights are poor evidence.
    segments = detector.detect(image)[0]
    if segments is None:
        return []
    lines = segments.reshape(-1,2,2)
    delta = lines[:,1]-lines[:,0]
    lengths = _norm(delta)
    keep = (lengths>.19*scale) & (np.abs(delta[:,0])>.59*lengths)
    lines = lines[keep]
    if not len(lines):
        return []
    normal = delta[keep,::-1]*[1.,-1.]/lengths[keep,None]
    points = np.linspace(lines[:,0],lines[:,1],23,axis=1)
    offsets = np.linspace(-.024,.024,13)*scale
    xy = points[:,:,None]+offsets[None,None,:,None]*normal[:,None,None]
    x,y = np.rint(xy).astype(int).clip(0,np.array(image.shape[::-1])-1).transpose(3,0,1,2)
    values = image[y,x].astype(float)
    middle = values[:,:,4:9]
    light = middle.max(2)-np.maximum(values[:,:,0],values[:,:,-1])
    dark = np.minimum(values[:,:,0],values[:,:,-1])-middle.min(2)
    contrast = np.maximum(light.mean(1),dark.mean(1))
    moving = (np.abs(middle-before[y[:,:,4:9],x[:,:,4:9]]).max(2)>18).mean(1)
    return lines[(moving>.48)&(contrast>22)]


def _path(start, end, lines, hand, other, confidence, direction, fps):
    """Trace the blade where it crosses the original grip's vertical line.

    A swinging blade can move down while still passing through the palm. Its
    supporting line must also travel away from the rising hand. Count only
    independent displacements so duplicated film frames add no evidence.
    """
    x,y = hand[start]
    paths = []
    for frame in range(start,end):
        step = []
        for a,b in lines[frame]:
            left,right = sorted((a[0],b[0]))
            if left-x>.28 or x-right>.28:
                continue
            axis = b-a
            slope = axis[1]/axis[0]
            angle = np.arctan(slope)
            height = a[1]+(x-a[0])*slope-y
            if frame==start:
                alignment = abs(direction @ axis)/np.linalg.norm(axis)
                # The blade's extension still intersects the grasping palm.
                if alignment>.87 and abs(height)*np.cos(angle)<.045:
                    step.append((frame,height,angle,left,right,0))
                continue
            px,py = hand[frame]
            clearance = (height+y+(px-x)*slope-py)*np.cos(angle)
            if clearance<.15:
                continue
            if confidence[frame]>.25:
                t = np.clip((other[frame]-a)@axis/(axis@axis),0.,1.)
                if np.linalg.norm(other[frame]-a-t*axis)<.17:
                    continue
            count = 0
            for prev,h,r,lo,hi,k in paths:
                dt = (frame-prev)/fps
                # Shortenings through occlusion are common. Reject a jump to
                # a separate blade even if the two infinite lines coincide.
                if (frame-prev<=max(2,round(.14*fps)) and .02<height-h<.06+4.*dt
                        and max(left-hi,lo-right)<.03+2.*dt
                        and abs(left+right-lo-hi)*.5<.12+3.*dt
                        and abs(angle-r)<.14+9.*dt):
                    count = max(count,k+1)
            if count>=3 and height>.23 and y-py>.17 and clearance>.30:
                return True
            if count:
                step.append((frame,height,angle,left,right,count))
        if not paths and not step:
            return False
        paths.extend(step)
    return False


def sword_release(project, prop, fps):
    """Return a zero-based last held frame, or None when evidence is weak."""
    if (project is None or prop.get('kind')!='sword' or prop.get('motion')!='video'
            or not prop.get('track') or not prop.get('keys') or not 8.<=fps<=240.):
        return None
    lead = int(prop['keys'][0][1].endswith('right'))
    if any(mode.endswith('right')!=lead for _,mode in prop['keys']):
        return None  # The grip changes hands.
    track = prop['track']
    size = track['size']
    rows = np.asarray(track['samples'],dtype=float)
    n = len(rows)
    step = max(4,round(.2*fps))
    lag = max(2,round(.12*fps))
    if n<step+lag+1:
        return None
    body,hands = landmarks(project,size,n)
    scale = _scale(body,hands,n)
    if scale is None:
        return None
    palms,score,_ = _palms(body,hands,scale,size)
    hand = palms[:,lead]
    a,b = (rows[:,:4].reshape(-1,2,2)*size).transpose(1,0,2)
    distance = _norm(hand-a)/scale
    held = (distance<.17)&(score[:,lead]>.32)&(rows[:,4]>.18)&(_norm(b-a)>.26*scale)
    # The reference segment may freeze or jump to the opponent. Its departure
    # only nominates a short search window. Confirmation uses the pixels.
    ids = np.arange(lag,n-step)
    count = np.r_[0,np.cumsum(held)]
    candidates = ids[((count[ids+1]-count[ids-lag])>=2)
                     & (hand[ids,1]-hand[ids+step,1]>.17*scale[ids])
                     & (distance[ids+step]>.21)]
    if not len(candidates):
        return None
    # Stop at an actor swap instead of linking a different person's weapon.
    bad = np.r_[False,_norm(np.diff(hand,axis=0))>.32*scale[:-1]]
    if body is not None:
        shoulders = body[:,:2,:2].mean(1)
        bad[1:] |= _norm(np.diff(shoulders,axis=0))>.26*scale[:-1]
    bad |= score[:,lead]<.3
    invalid = np.r_[0,np.cumsum(bad)]
    candidates = candidates[invalid[candidates+step+1]==invalid[candidates]]
    if not len(candidates):
        return None

    import cv2
    cap = cv2.VideoCapture(str(Path(project)/'input.mp4'))
    try:
        if (not cap.isOpened() or round(cap.get(cv2.CAP_PROP_FRAME_COUNT))!=n
                or abs(cap.get(cv2.CAP_PROP_FPS)-fps)>.05):
            return None
        detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_NONE)
        factor = min(1.,720./max(size))
        groups = np.split(candidates,np.flatnonzero(np.diff(candidates)>lag)+1)
        for group in groups[:4]:
            start = int(group[0])
            stop = min(n,start+round(.45*fps)+1)
            unit = float(scale[start])
            if unit*factor<100.:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES,start-lag)
            history,lines = {},{}
            for i in range(start-lag,stop):
                ok,image = cap.read()
                if not ok or tuple(image.shape[:2])!=tuple(size[::-1]):
                    return None
                gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
                if factor<1.:
                    gray = cv2.resize(gray,None,fx=factor,fy=factor,interpolation=cv2.INTER_AREA)
                history[i] = gray
                if i>=start:
                    segments = _blades(detector,history.pop(i-lag),gray,unit*factor)
                    lines[i] = np.asarray(segments)/(unit*factor)
            for i in group[::-1]:
                if i+step>=stop:
                    continue
                prev = i-lag+np.flatnonzero(held[i-lag:i+1])[-1]
                axis = b[prev]-a[prev]
                end = min(stop,i+round(.3*fps)+1)
                cut = np.flatnonzero(bad[i:end])
                if len(cut):
                    end = i+cut[0]
                if _path(i,end,lines,hand/unit,palms[:,1-lead]/unit,
                         score[:,1-lead],axis/np.linalg.norm(axis),fps):
                    return int(i)
    except cv2.error:
        return None
    finally:
        cap.release()
    return None
