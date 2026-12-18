"""Recognise a held prop, initialise its image track and fit the character's grip.

No filenames, hand annotations, per-video presets or previous animation profiles
enter the estimate. The editor only receives a portable, editable proposal.
"""
from pathlib import Path
from zipfile import BadZipFile

import cv2
import numpy as np


def _pose(body, hands, frame):
    palm, shoulders = [], []
    if body is not None:
        shoulders = [p[:2] for p in body[frame,:2] if p[2]>.25]
    for j in range(2):
        if hands is not None:
            pts = hands[frame,j]
            ok = pts[:,2]>.24
            if ok.sum()>=5:
                palm.append(np.median(pts[ok,:2],axis=0))
                continue
        if body is not None and body[frame,4+j,2]>.32:
            palm.append(body[frame,4+j,:2])
    return np.asarray(palm),np.asarray(shoulders)


def _line(cloud, kind, palm, shoulders):
    """Fit the long rail of the silhouette, excluding guard, strap and grip."""
    center = cloud.mean(0)
    pts = cloud-center
    _,vecs = np.linalg.eigh(pts.T @ pts)
    direction = vecs[:,1]
    normal = np.array([-direction[1],direction[0]])
    # The longest uninterrupted strip is a better axis than the principal
    # component of a bent silhouette. Only sample a bounded number of pixels.
    subset = pts[::max(1,len(pts)//5000)]
    along = subset @ direction
    across = subset @ normal
    span = np.ptp(along)
    if span<8:
        return
    radius = max(1.6,span*dict(pistol=.095,rifle=.024,sword=.013)[kind])
    limit = 48 if kind=='pistol' else 17
    best = None
    for theta in np.arange(-limit,limit+1,2):
        c,s = np.cos(np.radians(theta)),np.sin(np.radians(theta))
        r = (c*across-s*along)/radius
        idx = np.rint(3*r).astype(int)
        start = idx.min()
        acc = np.bincount(idx-start)
        smooth = np.convolve(acc,[1,2,3,4,4,4,3,2,1])
        peak = int(np.argmax(smooth))
        score = smooth[peak]*(1.-.04*abs(theta)/limit)
        if best is None or score>best[0]:
            best = score,c,s,(peak-4+start)*radius/3.
    score,c,s,offset = best
    v = c*direction+s*normal
    n = -s*direction+c*normal
    xy = pts @ np.stack((v,n),axis=1)
    core = xy[np.abs(xy[:,1]-offset)<radius*2.15]
    if len(core)<12:
        return
    lo,hi = np.percentile(core[:,0],[.5,99.5])
    if hi-lo<max(8.,span*.64):
        return
    # Median slopes between distant slices give little influence to the
    # magazine, trigger guard, sights or isolated mask noise.
    bins = max(6,min(32,int((hi-lo)/2)))
    labels = ((core[:,0]-lo)*bins/(hi-lo)).astype(int)
    section = []
    for i in range(bins):
        z = core[labels==i]
        if len(z):
            section.append(np.median(z,axis=0))
    section = np.array(section)
    if len(section)<.56*bins:
        return
    dx,dy = (section[:,None,:]-section[None,:,:]).transpose(2,0,1)
    take = dx>.44*(hi-lo)
    if not take.any():
        return
    slope = np.median(dy[take]/dx[take])
    y = np.median(section[:,1]-section[:,0]*slope)
    axis = center+y*n+np.outer([lo,hi],v+slope*n)
    # Project the two ends into the actor's frame. The hand is closest
    # to the guard on a sword. A stock is closer to the shoulder.
    ref = shoulders if kind!='sword' and len(shoulders) else palm
    if len(ref):
        distances = np.linalg.norm(axis-ref.mean(0),axis=1)
        if distances[0]>distances[1]:
            axis = axis[::-1].copy()
    else:
        extent = core[:,0]
        if np.median(extent)>(lo+hi)*.5:
            axis = axis[::-1].copy()
    return axis


def _from_mask(kind, mask, size, palm, shoulders, box):
    y,x = np.nonzero(mask)
    if len(x)<18 or len(x)>.42*mask.size:
        return
    cloud = np.column_stack((x,y))*np.divide(size,mask.shape[::-1])
    if len(palm):
        nearest = min(np.linalg.norm(cloud-p,axis=1).min() for p in palm)
        reach = max(12.,min(size)*.055)
        if len(shoulders):
            reach = max(reach,.24*np.linalg.norm(palm.mean(0)-shoulders.mean(0)))
        if nearest>reach:
            return
    elif box is not None:
        a,b,c,d = box
        if (not np.isfinite(box).all() or c<=a or d<=b or
                not np.any((cloud[:,0]>=a)&(cloud[:,1]>=b)&(cloud[:,0]<=c)&(cloud[:,1]<=d))):
            return
    else:
        return
    # Older captures can contain finger tracks without body landmarks.
    # In a two-hand hold the palm midpoint is often nearer the muzzle.
    # Use the upper torso in the actor box to distinguish the stock.
    if kind=='rifle' and not len(shoulders) and box is not None and np.isfinite(box).all():
        a,b,c,d = box
        if c>a and d>b:
            shoulders = np.array([[(a+c)*.5,b+.22*(d-b)]])
    axis = _line(cloud,kind,palm,shoulders)
    if axis is None:
        return
    length = np.linalg.norm(axis[1]-axis[0])
    if length<max(9.,max(size)*(.012 if kind=='pistol' else .045)):
        return
    if kind=='sword' and len(palm):
        # A mask may include the whole hilt. Start the blade near the
        # forward hand, leaving the pommel out of the tracking strip.
        direction = (axis[1]-axis[0])/length
        grip = np.max((palm-axis[0]) @ direction)
        if grip>length*.45:
            return
        axis[0] += direction*np.clip(grip+.03*length,0.,.30*length)
    return np.clip(axis/size,0.,1.).ravel().tolist()


def _boxes(project, frames):
    from .camera_tracks import load_array
    try:
        boxes = load_array(project/'tracking.npz','boxes')
        if boxes.shape==(frames,4):
            return boxes
    except (OSError,ValueError,TypeError,KeyError,BadZipFile,EOFError):
        pass


def _slide(image, axis):
    """A short slide has parallel edges. A silhouette can include the grip."""
    size = image.shape[1::-1]
    pair = np.asarray(axis).reshape(2,2)*size
    center = pair.mean(0)
    span = np.linalg.norm(pair[1]-pair[0])
    v = (pair[1]-pair[0])/span
    low = np.maximum(0,(center-.94*span).astype(int))
    high = np.minimum(size,(center+.94*span).astype(int))
    crop = image[low[1]:high[1],low[0]:high[0]]
    lines = cv2.createLineSegmentDetector().detect(cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY))[0]
    if lines is None:
        return axis
    proposals = []
    for line in lines.reshape(-1,2,2)+low:
        delta = line[1]-line[0]
        length = np.linalg.norm(delta)
        p = line.mean(0)-center
        if length<.28*span or length>1.3*span or abs(delta@v)<.84*length:
            continue
        if abs(p@v)>.39*span or abs(p@[-v[1],v[0]])>.17*span:
            continue
        unit = delta*np.sign(delta@v)/length
        proposals.append((np.arctan2(unit@[-v[1],v[0]],unit@v),length**1.5,unit))
    if not proposals:
        return axis
    proposals.sort(key=lambda t:t[0])
    weights = np.cumsum([t[1] for t in proposals])
    direction = proposals[np.searchsorted(weights,.5*weights[-1])][2]
    return np.clip((center+np.outer([-.5,.5],direction*span))/size,0.,1.).ravel().tolist()


def evidence(project, frames, size, detections):
    from .prop_autogrip import landmarks
    body,hands = landmarks(project,size,frames)
    boxes = _boxes(project,frames)
    result = []
    for f,kind,score,mask in detections:
        if kind not in ('rifle','pistol','sword') or not 0<=f<frames or not .22<=score<=1.:
            continue
        palm,shoulders = _pose(body,hands,f)
        axis = _from_mask(kind,mask,size,palm,shoulders,None if boxes is None else boxes[f])
        if axis is not None:
            result.append((int(f),kind,float(score),axis))
    if any(k=='pistol' for _,k,_,_ in result):
        cap = cv2.VideoCapture(str(project/'input.mp4'))
        try:
            for i,(f,k,score,axis) in enumerate(result):
                if k=='pistol':
                    cap.set(cv2.CAP_PROP_POS_FRAMES,f)
                    ok,image = cap.read()
                    if ok:
                        result[i] = f,k,score,_slide(image,axis)
        finally:
            cap.release()
    return result


def choose(rows, size, frames):
    """Vote once per class and frame. Decline conflicting or weak guesses."""
    groups = {}
    for f,k,score,axis in rows:
        if k not in ('rifle','pistol','sword') or not 0<=f<frames or not .24<=score<=1.:
            continue
        pair = np.asarray(axis,float)
        if pair.shape!=(4,) or not np.isfinite(pair).all() or pair.min()<0. or pair.max()>1.:
            continue
        length = np.linalg.norm((pair[:2]-pair[2:])*size)
        if length<max(6.,max(size)*.004):
            continue
        by_frame = groups.setdefault(k,{})
        if f not in by_frame or by_frame[f][0]<score:
            by_frame[f] = float(score),length,pair.tolist()
    votes = []
    for kind,group in groups.items():
        scores = sorted((v[0] for v in group.values()),reverse=True)
        if scores[0]<.45 or (len(scores)<2 and (frames>3 or scores[0]<.80)):
            continue
        votes.append((sum(x*x for x in scores[:8]),kind))
    votes.sort(reverse=True)
    if not votes or (len(votes)>1 and votes[1][0]>.8*votes[0][0]):
        return None
    group = groups[votes[0][1]]
    length = np.percentile([v[1] for v in group.values()],75)
    # Prefer longer, clearer views. A sparse set of references lets
    # bidirectional flow fill motion and bridge changes in appearance.
    ranked = sorted(group,key=lambda f:group[f][0]*min(group[f][1]/length,1.14),reverse=True)
    marks = []
    for f in ranked:
        score,span,axis = group[f]
        if score<.32 or span<.45*length or span>1.75*length:
            continue
        if any(abs(f-other[0])<max(3,frames/9) for other in marks):
            continue
        marks.append([int(f),*axis])
        if len(marks)>=6:
            break
    if marks:
        return votes[0][1],sorted(marks)


def confidence(samples, size, automatic, marks):
    """Template agreement alone cannot establish the angle of a tiny prop.

    A few pixels of mask error affect a short segment much more than a
    long one. Let the arm estimate contribute on those frames. Corrections
    marked by the user take precedence over this automatic prior.
    """
    manual = [m[0] for m in marks if m[0] not in automatic]
    if not automatic:
        return
    for frame,row in enumerate(samples):
        if not row[4]:
            continue
        if manual and min(abs(frame-f) for f in manual)<=min(abs(frame-f) for f in automatic):
            continue
        span = np.linalg.norm((np.asarray(row[:2])-row[2:4])*size)
        row[4] = min(row[4],max(.33,span/(.16*max(size))))


def analyse(project, frames, fps, progress=None):
    """Run on a worker thread. InterruptedError must never become a retry."""
    from .prop_autogrip import fit,context
    from .prop_binding import bind
    from .prop_tracking import track
    from .retarget.prop_motion import validate
    project = Path(project)
    video = project/'input.mp4'
    cap = cv2.VideoCapture(str(video))
    try:
        size = [int(cap.get(v)) for v in (cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT)]
        if (not cap.isOpened() or min(size)<1 or frames!=round(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                or abs(cap.get(cv2.CAP_PROP_FPS)-fps)>.05):
            raise ValueError('Prepared video does not match the character take.')
    finally:
        cap.release()

    def stage(key):
        def update(done,total):
            if progress is not None:
                progress(key,int(done),int(total))
        update(0,0)
        return update

    indices = np.unique(np.linspace(0,frames-1,min(15,frames)).round().astype(int)).tolist()
    method = 'SAM 3.1'
    try:
        from .prop_detector import detect
        found = detect(project,indices,stage('detect'))
    except InterruptedError:
        raise
    except (RuntimeError,ImportError,OSError) as exc:
        print('Prop detection fallback:',exc)
        found = []
    choice = choose(evidence(project,frames,size,found),size,frames) if found else None
    if not choice:
        from .prop_candidates import candidates
        method = 'OpenCV'
        choice = choose(candidates(project,frames,stage('shape')),size,frames)
    if not choice:
        return None,method
    kind,marks = choice
    samples = track(video,frames,marks,progress=stage('track'))
    automatic = [m[0] for m in marks]
    confidence(samples,size,automatic,marks)
    stage('grip')
    prop = fit(project,size,kind,samples)
    prop['motion'] = 'video'
    prop['track'] = bind(project,size,prop,marks,samples)
    prop['track']['automatic'] = automatic
    from .prop_support import support_keys
    prop['keys'] = support_keys(project,prop,fps)
    context(prop,project)
    if kind=='rifle':
        from .prop_reload import events
        prop = events(project,prop,fps)
        _terminal_axis(prop,fps)
    elif kind=='sword' and 'drop_frame' not in prop:
        from .prop_separation import sword_release
        last = sword_release(project,prop,fps)
        if last is not None:
            # Exclude later detections belonging to another performer.
            t = prop['track']
            held = [m for m in marks if m[0]<=last]
            if held:
                prop['drop_frame'] = int(last)
                t.update(marks=held,automatic=[m[0] for m in held])
                prop['keys'] = [k for k in prop['keys'] if k[0]<=last]
                if len(prop['keys'])==1 and prop['keys'][0][1].startswith('both'):
                    from .prop_autogrip import landmarks,_scale,_palms
                    body,hands = landmarks(project,size,frames)
                    scale = _scale(body,hands,frames)
                    if scale is not None:
                        palms,score,_ = _palms(body,hands,scale,size)
                        start = max(0,last-round(.4*fps))
                        reach = np.linalg.norm(palms[:,1]-palms[:,0],axis=1)/scale
                        lead = int(prop['keys'][0][1].endswith('right'))
                        visible = (score[:,lead]>.32)&(score[:,1-lead]>.16)
                        section = reach[start:last+1][visible[start:last+1]]
                        if len(section)>=3 and (section>.42).mean()>.75:
                            prop['keys'] = [[0,prop['keys'][0][1][5:]]]
                for row in t['samples'][last+1:]:
                    row[4] = 0.
    return validate(prop,frames),method


def _terminal_axis(prop,fps):
    """Bridge a brief exit at the image boundary, without inventing evidence."""
    if 'drop_frame' in prop or prop['keys'][-1][1].startswith('both'):
        return
    samples = np.asarray(prop['track']['samples'])
    seen = np.flatnonzero(samples[:,4]>.55)
    if not len(seen):
        return
    i = int(seen[-1])
    if not (0<len(samples)-1-i<=.5*fps and i>=3 and i>=prop['keys'][-1][0]):
        return
    if (samples[i+1:,4].any() or np.min(samples[i-3:i+1,4])<.55
            or np.min(samples[i-3:i,5:8]@samples[i,5:8])<.96):
        return
    if np.max(abs(samples[i,2:4]-.5))>.48:
        prop['edge_hold'] = i
