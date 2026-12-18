"""Visual confirmation of a release. Only used when importing a bow in the GUI."""
import json
from pathlib import Path

import numpy as np


def _shaft(frame,pair,cv2):
    # Search a strip between the wrists for a long thin light or dark line.
    (a,b),(x,y) = pair
    span = abs(a-x)
    if span<max(40,frame.shape[1]*.134) or abs(y-b)>.68*span:
        return 0.
    left,right = sorted((x+.28*(a-x),x+.83*(a-x)))
    center = (b+y)*.5-span*.052
    x0,x1 = int(left),int(right)
    y0,y1 = int(center-.22*span),int(center+.22*span)
    if x0<0 or y0<0 or x1>frame.shape[1] or y1>frame.shape[0]:
        return 0.
    img = cv2.resize(frame[y0:y1,x0:x1],(136,108),interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY).astype(np.int16)
    core = gray[3:-3]
    top,bot = core-gray[:-6],core-gray[6:]
    signal = np.maximum(np.minimum(top,bot),np.minimum(-top,-bot))
    mask = (signal>16).astype(np.uint8)
    lines = cv2.HoughLinesP(mask,1,np.pi/180,threshold=46,minLineLength=78,maxLineGap=11)
    if lines is None:
        return 0.
    best = 0.
    for x1,y1,x2,y2 in lines[:,0]:
        if abs(y2-y1)>.55*abs(x2-x1):
            continue
        x = np.arange(136)
        y = np.rint(y1+(x-x1)*(y2-y1)/(x2-x1)).astype(int)
        y = y.clip(1,len(signal)-2)
        ridge = np.maximum.reduce([signal[y+i,x] for i in (-1,0,1)])
        best = max(best,float(np.mean(np.clip((ridge-8)/28,0.,1.))))
    return best


def _disappearances(score,fps):
    # Reject isolated lines, transient blur and slow loss of contrast.
    before,after = max(4,round(.25*fps)),max(2,round(.16*fps))
    events = []
    for i in np.flatnonzero((score[:-1]>.58)&(score[1:]<.3))+1:
        if i>=before and i+after<=len(score) and (
                (score[i-before:i]>.6).mean()>=.8 and score[i:i+after].max()<.4):
            events.append(int(i))
    return events


def releases(project,n,lead,fps):
    """Read the prepared local clip only. Missing observations fall back to 3D."""
    if n>max(1800,round(fps*60)):
        return []
    project = Path(project)
    try:
        import cv2
        from ..prop_autogrip import landmarks
        from .file_paths import io_path
        timing = json.loads(Path(io_path(project/'rgb_fusion.json')).read_text('utf8'))['timing']
        size = timing['width'],timing['height']
        if abs(float(timing['fps'])-fps)>.1:
            return []
        body,hands = landmarks(project,size,n)
    except (ImportError,OSError,KeyError,ValueError,TypeError):
        return []
    if hands is None and body is None:
        return []
    wrists = hands[:,:,0].copy() if hands is not None else body[:,4:6].copy()
    if body is not None:
        low = wrists[:,:,2]<.2
        wrists[low] = body[:,4:6][low]
    wrists = wrists[:,[lead,1-lead]]
    score = np.zeros(n)
    cap = cv2.VideoCapture()
    try:
        if not cap.open(str(io_path(project/'input.mp4'))):
            return []
        for i,pair in enumerate(wrists):
            if not cap.grab():
                return []
            if np.min(pair[:,2])<.16:
                continue
            ok,image = cap.retrieve()
            if ok and image.shape[1::-1]==size:
                score[i] = _shaft(image,pair[:,:2],cv2)
    except cv2.error:
        return []
    finally:
        cap.release()
    return _disappearances(score,fps)

