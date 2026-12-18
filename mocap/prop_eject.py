"""Confirm a detached part falling independently of a held object."""
from collections import deque, namedtuple
from pathlib import Path

import numpy as np

from .prop_autogrip import _norm, _palms, _scale, landmarks


# Coordinates in projected prop lengths, relative to the controlling palm.
# Keep gravity vertical even if the tracked line follows the loose part.
_U = 180
_X, _Y = round(.18*_U), round(.24*_U)
_W, _H = round(.93*_U), round(1.34*_U)
_Frame = namedtuple('_Frame','index masks pieces other')
_Part = namedtuple('_Part','x y width length top neck area')


def _masks(image, point, sign, length):
    import cv2
    s = length/_U
    matrix = np.array([[s*sign,0,point[0]-_X*s*sign],[0,s,point[1]-_Y*s]])
    crop = cv2.warpAffine(image,matrix,(_W,_H),flags=cv2.WARP_INVERSE_MAP|cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)
    # Opposite contrast polarities handle light and dark props. Opponent
    # chroma also separates shadows from a similarly dark textured ground.
    lum,u,_ = cv2.split(cv2.cvtColor(crop,cv2.COLOR_BGR2YUV))
    threshold,dark = cv2.threshold(lum,0,255,cv2.THRESH_BINARY_INV|cv2.THRESH_OTSU)
    light = 255-dark
    dark = cv2.compare(lum,round(.5*(threshold+cv2.mean(lum,mask=dark)[0])),cv2.CMP_LE)
    light = cv2.compare(lum,round(.5*(threshold+cv2.mean(lum,mask=light)[0])),cv2.CMP_GT)
    k = np.ones((5,5),np.uint8)
    shade = cv2.compare(lum,160,cv2.CMP_LT)
    for fg in (dark,light,shade & cv2.compare(u,130,cv2.CMP_GE),
               shade & cv2.compare(u,126,cv2.CMP_LE)):
        yield cv2.morphologyEx(fg,cv2.MORPH_OPEN,k)


def _pieces(mask):
    """Measure isolated, unclipped silhouettes below the palm."""
    import cv2
    for contour in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        x,y,w,h = cv2.boundingRect(contour)
        top = (y-_Y)/_U
        if (x==0 or x+w>=_W or not .005<top<.72 or y+h>=_H
                or not .105*_U<h<.72*_U):
            continue
        (a,b),dims,_ = cv2.minAreaRect(contour)
        width,length = sorted(d/_U for d in dims)
        area = cv2.contourArea(contour)/(_U*_U)
        if not (.035<=width<=.235 and .12<=length<=.73 and length>1.5*width
                and area>.42*width*length and -.18<(a-_X)/_U<.58):
            continue
        near = contour[:,0,1]<y+.18*h
        neck = (contour[near,0,0].mean()-_X)/_U
        yield _Part((a-_X)/_U,(b-_Y)/_U,width,length,top,neck,area)


def _follow(stream, channel, first, fps):
    """Require successive separated positions, with similar width and area."""
    last = first
    for i,frame in enumerate(stream):
        if i:
            dt = (frame.index-stream[i-1].index)/fps
            choices = [p for p in frame.pieces[channel]
                       if -.008<p.y-last.y<6.*dt and p.top>=last.top-.012
                       and abs(p.x-last.x)<.09 and .58<p.width/first.width<1.6
                       and .64<p.length/first.length<1.5 and .5<p.area/first.area<1.6]
            if not choices:
                break
            last = min(choices,key=lambda p:abs(p.x-last.x)+abs(p.area-first.area))
        if (frame.other is None or np.linalg.norm(frame.other-[last.x,last.y])<.11
                or np.hypot(last.x,last.y)<.15):
            break
        if (i>=2 and (frame.index-stream[0].index)/fps>=.08
                and last.top-first.top>.13 and last.y-first.y>.10):
            return i
    return None


def _seated(mask, x):
    """Test the neck below the receiver and its continuation along the body."""
    c = _X+round(x*_U)
    rows = mask[:,c-3:c+4].mean(1)>127.
    runs = np.flatnonzero(np.diff(np.r_[False,rows,False])).reshape(-1,2)
    # The upper run must actually touch the receiver. A detached piece
    # merely passing through this column is not an earlier attachment.
    near = runs[(runs[:,0]<_Y+.05*_U)&(runs[:,1]>_Y+.105*_U)]
    depth = max((b-_Y for a,b in near if b-a>.085*_U),default=0)/_U
    body = mask[_Y-round(.16*_U):_Y+round(.21*_U),_X+3:_X+round(.52*_U)]
    coverage = np.mean(np.count_nonzero(body,axis=0)>=.025*_U)
    return depth,coverage


def _confirm(window, index, fps):
    current = window[index]
    for channel,parts in enumerate(current.pieces):
        for part in parts:
            if not (.045<part.neck<.40 and part.top<.24 and part.x<.49):
                continue
            frames = _follow(window[index:],channel,part,fps)
            if frames is None:
                continue
            history = np.array([_seated(f.masks[channel],part.neck) for f in window])
            depth,coverage = history.T
            seated = (depth>.135)&(coverage>.53)
            if (not seated[index-1] or seated[:index].mean()<.64
                    or coverage[index:index+frames+1].mean()<.52):
                continue
            # The unsupported part visibly clears the area it used to fill.
            first = _Y+round(.12*_U)
            last = first+round(min(.24,.53*part.length)*_U)
            col = _X+round(part.neck*_U)
            stripe = slice(col-6,col+7)
            seen = np.array([np.mean(f.masks[channel][first:last,stripe]>0) for f in window])
            if np.median(seen[:index])<.20 or seen[index-1]-np.min(seen[-2:])<.20:
                continue
            # Compare a possible replacement to the observed seated depth.
            # A fixed length would miss the return of a shorter component.
            return part.neck,channel,max(.135,.75*np.median(depth[:index]))
    return None


def _scan(cap, size, rows, centers, scores, leaders, fps, stop):
    """Normalise translation, reflection and scale, retaining a bounded history."""
    import cv2
    span = (rows[:,2:4]-rows[:,:2])*size
    length = _norm(span)
    t = np.arange(len(rows))
    delta = centers[t,leaders]-rows[:,:2]*size
    along = np.sum(delta*span,axis=1)/np.maximum(length**2,1.)
    across = (span[:,0]*delta[:,1]-span[:,1]*delta[:,0])/np.maximum(length**2,1.)
    near = (along>-.12)&(along<.68)&(abs(across)<.25)&(scores[t,leaders]>.30)
    projected = near&(abs(span[:,0])>.55*length)&(rows[:,4]>.3)&(length>110.)
    if np.count_nonzero(projected[:stop])<3:
        return None
    direction = np.sign(span[:,0])
    hop = max(1,round(fps/30.))
    before = max(3,round(.16*fps/hop))
    after = max(3,round(.22*fps/hop))
    history = deque(maxlen=before+after+1)
    result = None
    active = None
    back = 0
    margin = max(3,round(.42*fps))
    if not cap.set(cv2.CAP_PROP_POS_FRAMES,0):
        return None
    for i in range(stop):
        ok,bgr = cap.read()
        if not ok or tuple(bgr.shape[:2])!=tuple(size[::-1]):
            return None
        if i%hop:
            continue
        sl = slice(max(0,i-margin),min(stop,i+margin+1))
        if (length[i]<110. or not near[i] or not direction[i] or
                np.count_nonzero(projected[sl]&(direction[sl]==direction[i]))<3):
            history.clear()
            continue
        side,lead = direction[i],leaders[i]
        if active!=(side,lead):
            history.clear()
            active = (side,lead)
        palm = centers[i,lead]
        other = None
        if scores[i,1-lead]>.3:
            other = (centers[i,1-lead]-palm)*[side,1.]/length[i]
        masks = tuple(_masks(bgr,palm,side,length[i]))
        if result is not None:
            # A sustained return of the original silhouette can indicate
            # a complete replacement rather than a single loose part.
            if i>=result+.4*fps and projected[i] and abs(span[i,0])>.85*length[i]:
                depth,coverage = _seated(masks[channel],neck)
                back = back+1 if depth>=attached and coverage>.70 else 0
                if back>=max(3,round(.14*fps/hop)):
                    return None
            else:
                back = 0
            continue
        parts = [list(_pieces(mask)) for mask in masks]
        history.append(_Frame(i,masks,parts,other))
        if len(history)==history.maxlen:
            event = _confirm(list(history),before,fps)
            if event:
                neck,channel,attached = event
                result = history[before].index-1
    return result


def detect(project,prop,fps):
    """Last attached frame of one visible fall, or None without confirmation."""
    if (project is None or prop.get('kind')!='rifle' or prop.get('motion')!='video'
            or not prop.get('track') or not prop.get('keys') or 'reload' in prop
            or not 12.<=fps<=120.):
        return None
    track = prop['track']
    try:
        size = track['size']
        rows = np.asarray(track['samples'],float)
    except (KeyError,TypeError,ValueError):
        return None
    if (rows.ndim!=2 or rows.shape[1]<5 or not np.isfinite(rows[:,:5]).all()
            or np.shape(size)!=(2,)):
        return None
    stop = min(len(rows),prop.get('drop_frame',len(rows)))
    if stop<.36*fps:
        return None
    body,hands = landmarks(project,size,len(rows))
    scale = _scale(body,hands,len(rows))
    if scale is None:
        return None
    palms,score,_ = _palms(body,hands,scale,size)
    leaders = np.zeros(len(rows),int)
    end = len(rows)
    for start,key in reversed(prop['keys']):
        leaders[start:end] = int(key.endswith('right'))
        end = start
    import cv2
    cap = cv2.VideoCapture(str(Path(project)/'input.mp4'))
    try:
        if (not cap.isOpened() or round(cap.get(cv2.CAP_PROP_FRAME_COUNT))!=len(rows)
                or abs(cap.get(cv2.CAP_PROP_FPS)-fps)>.05):
            return None
        return _scan(cap,size,rows,palms,score,leaders,fps,stop)
    except cv2.error:
        return None
    finally:
        cap.release()
