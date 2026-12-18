"""Confirm a supported long prop after its lower end disappears from view."""

from pathlib import Path

import numpy as np


def _background(prev, image, center, scale):
    """Robust local camera translation, excluding the moving end of the prop."""
    import cv2

    xy = np.rint(center).astype(int)
    pad = round(scale)
    origin = np.maximum(0, xy-pad)
    x,y = origin
    w,h = xy+pad-origin
    a = prev[y:y+h, x:x+w]
    b = image[y:y+h, x:x+w]
    mask = np.full_like(a, 255)
    cv2.circle(mask, tuple(xy-origin), round(.32*scale), 0, -1)
    points = cv2.goodFeaturesToTrack(a, 80, .025, max(4., .06*scale), mask=mask)
    if points is None or len(points)<8:
        return None
    to,ok,_ = cv2.calcOpticalFlowPyrLK(a, b, points, None, winSize=(17,17), maxLevel=2)
    shift = (to-points)[ok[:,0]>0,0]
    if len(shift)<8:
        return None
    good = np.linalg.norm(shift-np.median(shift,axis=0), axis=1)<max(1.5,.015*scale)
    if good.sum()<max(6, .45*len(shift)):
        return None
    return np.median(shift[good], axis=0)


def _nearby(gray,point,size,scale):
    """Visual samples on either side of the shaft, below its exposed end."""
    import cv2

    patches = []
    for side in (-1,1):
        p = point+scale*np.array([side*.22,.29])
        if np.min(np.minimum(p,size-p))<.11*scale:
            patches.append(None)
            continue
        width = round(.42*scale)
        patch = cv2.getRectSubPix(gray,(width,width),tuple(p))
        # Fixed resolution bounds storage even for a slow-motion HD take.
        patches.append(cv2.resize(patch,(84,84),interpolation=cv2.INTER_AREA))
    return patches


def _supported(patches,pause,clear):
    """Check that the tip stays put relative to a nearby textured surface."""
    import cv2

    for side in (0,1):
        sample = patches[pause][side]
        if sample is None:
            continue
        ref = sample[20:-20,20:-20]
        if ref.std()<10.:
            continue
        for i,pair in enumerate(patches):
            patch = pair[side]
            if patch is None:
                # The support might leave the image during a fast camera pan.
                if i-pause-1>=.6*clear and all(p[side] is None for p in patches[i:]):
                    return True
                break
            match = cv2.matchTemplate(patch,ref,cv2.TM_CCOEFF_NORMED)
            _,score,_,(x,y) = cv2.minMaxLoc(match)
            # 200 pixels per metre. Do not rely on similar-looking patches
            # that have actually moved more than the ordinary rest tolerance.
            if score<.8 or np.hypot(x-20,y-20)>11:
                break
        else:
            return True
    return False


def _observe(cap, start, stop, center, scale, size, fps, nearby=None):
    """Follow only the exposed end. Retain the original patch to reject drift."""
    import cv2

    radius = round(.095*scale)
    side = 2*radius+1
    margin = max(6, round(scale*min(.30, 6./fps)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    points, camera = [], []
    for frame in range(start,stop):
        ok, image = cap.read()
        if not ok or tuple(image.shape[:2])!=tuple(size[::-1]):
            break
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if frame==start:
            if np.min(np.minimum(center,size-center))<=radius:
                break
            original = cv2.getRectSubPix(gray, (side,side), tuple(center))
            if original.std()<10.:
                break
            recent = original
            shift = np.zeros(2)
        else:
            origin = np.maximum(0,np.rint(center).astype(int)-radius-margin)
            x,y = origin
            extent = side+2*margin
            area = gray[y:y+extent,x:x+extent]
            if min(area.shape)<side:
                break
            ref = cv2.matchTemplate(area,original,cv2.TM_CCOEFF_NORMED)
            local = cv2.matchTemplate(area,recent,cv2.TM_CCOEFF_NORMED)
            _,_,_,(u,v) = cv2.minMaxLoc(.6*ref+.4*local)
            if ref[v,u]<.45 or local[v,u]<.55:
                break
            shift = _background(prev,gray,center,scale)
            if shift is None:
                break
            recent = area[v:v+side,u:u+side].copy()
            center = origin+[u+radius,v+radius]
        points.append(center)
        camera.append(shift)
        if nearby is not None:
            nearby.append(_nearby(gray,center,size,scale))
        prev = gray
    return np.asarray(points),np.asarray(camera)


def _last_hold(points, shifts, palms, scores, scale, axis, fps, nearby=None):
    """Require a hand-guided descent, a pause, and two visibly departing palms."""
    pause = max(2, round(.09*fps))
    clear = max(5, round(.27*fps))
    n = len(points)
    if n<pause+clear+4:
        return None
    scene = (points-np.cumsum(shifts,axis=0))/scale
    offset = palms[:n]-points[:,None,:]
    gap = np.linalg.norm(offset,axis=2)/scale
    # A hand below the visible end could still be holding the shaft.
    along = np.clip(offset @ axis/(axis @ axis), 0., .80)
    distance = np.linalg.norm(offset-along[...,None]*axis,axis=2)/scale
    visible = scores[:n]>.25
    held = ((gap<.15)&visible).any(1)
    separated = ((distance>.15)&visible).all(1)
    for k in np.flatnonzero(held[:-clear] & separated[1:n-clear+1]):
        if k<pause+3 or not held[k-pause:k].all() or held[k+1:].any():
            continue
        if not separated[k+1:k+clear+1].all() or (distance[k+1:]<.12).any():
            continue
        if np.max(distance[k+1:k+clear+1].min(1))<.30:
            continue
        descent = scene[:k-pause+1,1]
        if (descent[-1]-descent[0]<.22 or held[:k].mean()<.8
                or np.count_nonzero(np.diff(descent)>.01)<3):
            continue
        # A small amount of lateral parallax is normal when the foreground
        # support sits closer to a panning camera than the background.
        window = slice(k-pause, k+clear+1)
        dx,dy = np.ptp(scene[window],axis=0)
        pan = abs(shifts[k+1:k+clear+1,0].sum())/scale
        if dy<.055 and dx<.055+min(.075,.25*pan):
            return int(k)
        # A fast pan can separate foreground and background flow. Keep the
        # same proportional tolerance beyond the cap only when an independent
        # nearby surface confirms rest before and after the hand withdraws.
        travel = np.abs(shifts[k+1:k+clear+1,0]).sum()/scale
        if (nearby is not None and dy<.055 and dx<.055+.25*pan and pan>.9*travel
                and _supported(nearby[window],pause,clear)):
            return int(k)
    return None


def setdown(project, prop, fps, *, descent=None):
    """Last held frame (zero based), or None without positive visual evidence.

    Only bridge a terminal loss of a steep, downward-pointing rifle track.
    Never derive a release from missing detections or an interpolated segment.
    """
    if (project is None or prop.get('kind')!='rifle' or prop.get('motion')!='video'
            or not prop.get('track') or not 8.<=fps<=240.):
        return None
    track = prop['track']
    rows = np.asarray(track['samples'],dtype=float)
    seen = np.flatnonzero(rows[:,4]>.18)
    prior = max(3,round(.10*fps))
    if len(seen)<prior or len(rows)-seen[-1]<max(9,round(.38*fps)):
        return None
    start = int(seen[-1])
    ids = seen[-prior:]
    size = np.asarray(track['size'])
    a,b = (rows[ids,:4].reshape(-1,2,2)*size).transpose(1,0,2)
    axis = b-a
    length = np.linalg.norm(axis,axis=1)
    if (ids[-1]-ids[0]>prior or np.any(axis[:,1]<.8*length)
            or not np.isfinite(length).all() or length.min()<45.):
        return None

    from .prop_autogrip import landmarks, _scale, _palms
    body,hands = landmarks(project,size,len(rows))
    scale = _scale(body,hands,len(rows))
    if scale is None:
        return None
    unit = float(np.median(scale[ids]))
    if unit<80. or not .42*unit<length[-1]<1.4*unit:
        return None
    palms,scores,_ = _palms(body,hands,scale,size)
    anchors = a+.08*axis
    near = np.linalg.norm(palms[ids]-anchors[:,None],axis=2)<.18*unit
    if not (near & (scores[ids]>.25)).any(1).all():
        return None

    import cv2
    cap = cv2.VideoCapture(str(Path(project)/'input.mp4'))
    try:
        if (not cap.isOpened() or round(cap.get(cv2.CAP_PROP_FRAME_COUNT))!=len(rows)
                or abs(cap.get(cv2.CAP_PROP_FPS)-fps)>.05):
            return None
        stop = min(len(rows),start+round(fps)+1)
        nearby = []
        points,shifts = _observe(cap,start,stop,anchors[-1],unit,size,fps,nearby)
        k = _last_hold(points,shifts,palms[start:],scores[start:],unit,axis[-1],fps,nearby)
    except cv2.error:
        return None
    finally:
        cap.release()
    if k is None:
        return None
    if descent is not None and rows.shape[1]>=8:
        # A steep item can disappear in a container while the upper end
        # remains visible. Keep the measured descent and each palm's exit.
        height = (points[:k+1,1]-np.cumsum(shifts[:k+1,1]))/unit
        travel = np.maximum.accumulate(height-height[0])
        gap = np.linalg.norm(palms[start:start+k+1]-points[:k+1,None,:],axis=2)/unit
        valid = scores[start:start+k+1]>.25
        exits = [start+k,start+k]
        for j in (0,1):
            held = np.flatnonzero(valid[:,j] & (gap[:,j]<.20))
            if len(held) and k-held[-1]>=max(3,round(fps*.12)):
                tail = slice(held[-1]+1,None)
                if valid[tail,j].mean()>.75 and np.median(gap[tail,j])>.35:
                    exits[j] = int(start+held[-1])
        if (np.isfinite(travel).all() and .15<travel[-1]<1.5
                and max(exits)==start+k and rows[start,6]<-.6):
            descent.update(start=start,down=travel.tolist(),hands=exits)
    return start+k
