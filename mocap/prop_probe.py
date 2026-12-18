"""Motion cues for props too foreshortened or thin for the paired-edge screen."""
from pathlib import Path

import cv2
import numpy as np


def probe(project, frames, progress=None):
    """Gate the semantic detector. A line alone can never insert a prop."""
    from .prop_autogrip import _read, _palms, _scale
    if not (Path(project)/'input.mp4').stat().st_size:
        return []
    cap = cv2.VideoCapture(str(Path(project)/'input.mp4'))
    try:
        if not cap.isOpened() or round(cap.get(7))!=frames:
            return []
        size = np.array([round(cap.get(3)),round(cap.get(4))])
        b,h,fps = _read(project,size,frames)
        if b is None and h is None:
            return []
        if b is None:
            from .prop_auto import _boxes
            boxes = _boxes(Path(project),frames)
            if boxes is None:
                return []
        scale = _scale(b,h,frames)
        if scale is None:
            return []
        palms,scores,opened = _palms(b,h,scale,size)
        detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_NONE)
        # Without shoulder landmarks, sample extra views of the hand.
        count = 33 if b is None else 21
        indices = np.linspace(0,frames-1,min(count,frames)).round().astype(int)
        found = []
        ratio = min(1.,720./max(size))
        prev = -1
        for num,i in enumerate(indices):
            if progress:
                progress(num,len(indices))
            extent = scale[i]*ratio
            valid = b[i,:2,2]>.24 if b is not None else h[i,:,0,2]>.35
            hands = np.flatnonzero((scores[i]>.32)&~opened[i]&valid)
            if not len(hands) or extent<48.:
                continue
            if i-prev>20:
                cap.set(1,int(i))
            else:
                for _ in range(prev+1,i):
                    cap.grab()
            prev = i
            ok,bgr = cap.read()
            if not ok:
                return []
            image = cv2.resize(cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY),None,fx=ratio,fy=ratio,interpolation=cv2.INTER_AREA)
            segments = detector.detect(image)[0]
            if segments is None:
                continue
            lines = segments.reshape(-1,2,2).astype(float)
            length = np.linalg.norm(lines[:,1]-lines[:,0],axis=1)
            use = length>.135*extent
            lines,length = lines[use],length[use]
            if not len(lines):
                continue
            for j in hands:
                palm = palms[i,j]*ratio
                if b is None:
                    x,y,X,Y = boxes[i]
                    if not (X>x and Y>y and np.isfinite(boxes[i]).all()):
                        continue
                    shoulder = np.array([.5*(x+X),y+.22*(Y-y)])
                else:
                    shoulder = b[i,j,:2]
                arm = (palm-shoulder*ratio)/extent
                if np.linalg.norm(arm)<.22:
                    continue
                ends = (lines-palm)/extent
                u = (lines[:,1]-lines[:,0])/length[:,None]
                center = ends.mean(1)
                u[(u*center).sum(1)<0] *= -1
                along = (center*u).sum(1)
                near = along-.5*length/extent
                across = abs((center*u[:,::-1]*[1,-1]).sum(1))
                keep = (near<.16)&(across<.105)&(along+.5*length/extent>.21)&(u@arm>-.03)
                ids = np.flatnonzero(keep)
                if not len(ids):
                    continue
                for m in ids[np.argsort(-length[ids])[:6]]:
                    # A strip must have contrast with both sides of the background.
                    n = u[m,::-1]*[1,-1]
                    points = np.linspace(*lines[m],18)
                    xy = points[:,None,:]+n*np.linspace(-.064,.064,29)[None,:,None]*extent
                    xy = np.rint(xy).astype(int).clip(0,np.array(image.shape[::-1])-1)
                    patch = image[xy[:,:,1],xy[:,:,0]].astype(float)
                    outer = patch[:,[0,-1]]
                    strength = np.maximum(outer.min(1)-patch.min(1),patch.max(1)-outer.max(1))
                    if np.median(strength)>30. and (strength>24.).mean()>.65:
                        found.append((int(i),int(j),lines[m].mean(0)/ratio))
                        break
        return found
    finally:
        cap.release()


def sustained(rows,frames):
    for j in (0,1):
        ids = {i for i,hand,_ in rows if hand==j}
        if len(ids)>=4 and max(ids)-min(ids)>=.10*frames and len({i for i,_,_ in rows})>=5:
            return True
    return False


def confirmed(prop,rows):
    """The same elongated shape must follow the same palm across frames."""
    if not prop or prop['kind'] not in ('rifle','sword') or prop['motion']!='video':
        return False
    track = prop['track']
    end = prop.get('drop_frame',len(track['samples'])-1)
    # A separately verified detachment can leave just the last reliable
    # semantic reference before the actor swap. Still require geometry.
    detached = prop['kind']=='sword' and 'drop_frame' in prop
    if len(track['marks'])<(1 if detached else 2) or track.get('automatic')!=[m[0] for m in track['marks']]:
        return False
    if sum(s[4]>.18 for s in track['samples'][:end+1])<.25*(end+1):
        return False
    hits = [set(),set()]
    for i,j,point in rows:
        s = track['samples'][i]
        if i>end or s[4]<=.18:
            continue
        a,b = np.array(s[:4]).reshape(2,2)*track['size']
        line = b-a
        span = np.linalg.norm(line)
        if span<12.:
            continue
        t = (point-a)@line/span**2
        if -.16<t<1.16 and np.linalg.norm(point-(a+t*line))<max(7.,(.19 if detached else .16)*span):
            hits[j].add(i)
    return any(len(h)>=2 and max(h)-min(h)>=.05*end for h in hits)
