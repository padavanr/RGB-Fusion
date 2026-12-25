"""Track expressions in a prepared clip, separately for each existing person."""
import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from time import monotonic

from .face_data import CAPTURE_OPTIONS, CHANNELS, FILE, FaceArchive, POINT_INDEX, POINTS, capture_inputs, face_options, fingerprint, saved_options, save_options, write

# Sensitive Detection: small or turned faces often score under MediaPipe's 0.5
# default. Identity is still checked against the person's track.
SENSITIVE = dict(min_face_detection_confidence=.1, min_face_presence_confidence=.1, min_tracking_confidence=.1)
# Keep the old archive schema and selected neutral frame usable. Explicit Track
# Face re-runs old captures once; simply opening a saved take does not erase it.
CAPTURE_RECIPE = 'single-portrait-v4'


def crop(image, box, cv2, np):
    if box is None:
        return image, (0,0,image.shape[1],image.shape[0])
    x1,y1,x2,y2 = box
    h,w = image.shape[:2]
    # A finite rectangle can still be damaged. Reject impossible search crops
    # before passing dimensions/padding to OpenCV or casting huge coordinates.
    limits = np.asarray(box,dtype=np.float64)
    width64,height64 = limits[2:]-limits[:2]
    if not np.isfinite(limits).all() or not (width64>0 and height64>0):
        return None, None
    if .44*height64>max(64,2*max(h,w)):
        return None, None
    height = y2-y1
    side = round(max(64, .44*height, min(.9*(x2-x1), .59*height)))
    if side>max(64,2*max(h,w)):
        return None, None
    origin = np.rint(np.array(((x1+x2)/2,y1+.132*height))-side/2)
    if not np.isfinite(origin).all() or any(origin<=[-side,-side]) or any(origin>=[w,h]):
        return None, None
    left,top = origin.astype(int)
    a,b,c,d = max(0,left),max(0,top),min(w,left+side),min(h,top+side)
    if c<=a or d<=b:
        return None, None
    patch = cv2.copyMakeBorder(image[b:d,a:c],b-top,top+side-d,a-left,left+side-c,cv2.BORDER_REPLICATE)
    return patch, (left,top,side,side)


def read_face(patch, placement, detect, mp, cv2, np, *, single=False):
    if patch is None:
        return None
    ratio=384/max(patch.shape[:2])
    size=(max(1,round(patch.shape[1]*ratio)),max(1,round(patch.shape[0]*ratio)))
    rgb=cv2.cvtColor(cv2.resize(patch,size),cv2.COLOR_BGR2RGB)
    result=detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb))
    if not result.face_landmarks or not result.face_blendshapes:
        return None
    if single and (len(result.face_landmarks) != 1 or len(result.face_blendshapes) != 1):
        return None
    raw=np.asarray([(p.x,p.y,p.z) for p in result.face_landmarks[0]],dtype=np.float32)
    if raw.shape!=(478,3) or not np.isfinite(raw).all():
        return None
    x,y,w,h=placement
    return raw*[w,h,w]+[x,y,0], result.face_blendshapes[0]


def portrait_geometry(raw, image, own, previous, np):
    """Accept only a large, complete face of the single selected performer.

    The body-box nose test models a full-body person (nose near the top); a
    portrait can put the nose in the middle of the box and span its whole
    height. This separate gate does NOT relax the ordinary multi-person test.
    """
    h,w=image.shape[:2]
    face=raw[:468,:2]
    lo,hi=face.min(0),face.max(0)
    width,height=hi-lo
    short=min(w,h)
    if min(width,height)<.32*short:
        return False
    if any(lo<[-.02*w,-.02*h]) or any(hi>[1.02*w,1.02*h]):
        return False
    eye_width=np.linalg.norm(raw[33,:2]-raw[263,:2])
    if not .30*width<=eye_width<=.85*width:
        return False
    nose=raw[1,:2]
    if own is not None:
        a,b,c,d=own
        dw,dh=c-a,d-b
        if dw<=0 or dh<=0 or height<.32*dh:
            return False
        # The full face and its nose must actually belong to the saved crop.
        margin=np.array([.08*dw,.08*dh])
        if any(nose<own[:2]-margin) or any(nose>own[2:]+margin):
            return False
        overlap=np.prod(np.maximum(0,np.minimum(hi,own[2:]+margin)-np.maximum(lo,own[:2]-margin)))
        if overlap<.85*width*height:
            return False
    elif previous is not None:
        center,size=previous
        if np.linalg.norm(nose-center)>max(55,1.3*size):
            return False
    return True


class PortraitTracker:
    """Full-frame coordinates stay stable in their own VIDEO tracker.

    One strict independent IMAGE scout (up to two faces) confirms the large
    visible face before accepting a VIDEO sample. Full-body clips are probed
    only periodically; the ordinary crop tracker is never called twice at the
    same timestamp or reused with a different coordinate system.
    """
    def __init__(self, stream, scout):
        self.stream,self.scout=stream,scout
        self.active=False
        self.ambiguous=False

    def read(self, image, own, previous, frame, fps, mp, cv2, np):
        h,w=image.shape[:2]
        if not self.active:
            if not (own is None and self.ambiguous) and frame % max(1, round(.5*fps)):
                return None
            if own is not None and (own[2]-own[0]<.32*min(h,w) or own[3]-own[1]<.48*min(h,w)):
                return None
        place=(0,0,w,h)
        # If an unboxed single-performer clip explicitly contains multiple
        # detected faces, do not silently select one from the tile search.
        # Selected people with actual tracking boxes remain unchanged.
        def scout(rgb):
            detected=self.scout.detect(rgb)
            if own is None and max(len(detected.face_landmarks), len(detected.face_blendshapes))>1:
                self.ambiguous=True
            return detected

        probe=read_face(image,place,scout,mp,cv2,np,single=True)
        if probe is None or not portrait_geometry(probe[0],image,own,previous,np):
            self.active=False
            return None
        if own is None and self.ambiguous and previous is not None:
            center,size=previous
            # Reacquire only near the last trusted face. A remaining bystander
            # on the other side of a shot is not the selected performer.
            width=np.ptp(probe[0][:468,0])
            if (np.linalg.norm(probe[0][1,:2]-center)>max(35,.65*size)
                    or not .70<=width/max(size,1e-8)<=1.40):
                self.active=False
                return None
        timestamp=round(frame*1000/fps)
        result=read_face(image,place,lambda rgb:self.stream.detect_for_video(rgb,timestamp),
                         mp,cv2,np,single=True)
        if result is None or not portrait_geometry(result[0],image,own,previous,np):
            self.active=False
            return None
        # The smoothed VIDEO state must still describe the scout's detected face.
        if np.linalg.norm(result[0][1,:2]-probe[0][1,:2])>.25*np.ptp(probe[0][:468,0]):
            self.active=False
            return None
        self.active=True
        if own is None:
            self.ambiguous=False
        return result


def square_at(image, center, side, np):
    h,w=image.shape[:2]
    side=min(int(side),h,w)
    x,y=np.clip(np.rint(np.asarray(center)-side/2).astype(int),[0,0],[w-side,h-side])
    return image[y:y+side,x:x+side],(x,y,side,side)


def find_unboxed(image, previous, stream, scout, timestamp, mp, cv2, np):
    h,w=image.shape[:2]
    length=.49*min(h,w)
    if previous is not None:
        center, size=previous
        patch,place=square_at(image,center,max(115,3.4*size),np)
        result=read_face(patch,place,lambda image:stream.detect_for_video(image,timestamp),mp,cv2,np)
        if result is not None and np.linalg.norm(result[0][1,:2]-center)<max(55,1.3*size):
            return result
    # Older single-person projects have no saved body boxes. Search overlapping
    # source crops to recover small faces after a cut, then follow the face crop.
    tiles=[(fx*w,fy*h) for fy in (.18,.36,.55,.74,.9) for fx in (.22,.50,.78)]
    focus=previous[0] if previous is not None else np.array([w*.5,h*.4])
    tiles.sort(key=lambda xy:np.linalg.norm(focus-xy))
    found=[]
    for center in tiles:
        patch,place=square_at(image,center,length,np)
        result=read_face(patch,place,scout.detect,mp,cv2,np)
        if result is None:
            continue
        nose=result[0][1,:2]
        width=np.ptp(result[0][:468,0])
        distance=np.linalg.norm(focus-nose)
        if previous is None or distance<max(length*.8,previous[1]*2.5):
            found.append((width/(1+distance/max(length,1)),result))
        if previous is not None and found:
            break
    return max(found,key=lambda pair:pair[0])[1] if found else None


def belongs(nose, own, others, np):
    if own is None:
        return True
    x,y = nose[:2]
    x1,y1,x2,y2 = own
    width,height = x2-x1,y2-y1
    if not (x1-.08*width<=x<=x2+.08*width and y1-.1*height<=y<=y1+.38*height):
        return False

    def distance(box):
        a,b,c,d=box
        return np.hypot(x-(a+c)/2,y-(b+.11*(d-b)))
    return all(distance(own)<=distance(other)+.07*height for other in others)


def duplicates(landmarks, np):
    from itertools import combinations
    rejected = set()
    for (a_id,a),(b_id,b) in combinations(landmarks.items(),2):
        a,b = a[:468,:2],b[:468,:2]
        l1,l2 = a.min(0),b.min(0)
        h1,h2 = a.max(0),b.max(0)
        overlap = np.prod(np.maximum(0,np.minimum(h1,h2)-np.maximum(l1,l2)))
        union = np.prod(h1-l1)+np.prod(h2-l2)-overlap
        if overlap/max(union,1)>=.55 and np.linalg.norm(a[1]-b[1])<=.22*max(h1[0]-l1[0],h2[0]-l2[0]):
            rejected.update((a_id,b_id))
    return rejected


def lips_open(geometry, values, valid, channels, np):
    """Jaw from Lips: raise jawOpen to the inner-lip gap, which MediaPipe's jawOpen misses on small faces."""
    p = [POINT_INDEX[n] for n in (13, 14, 33, 263)]
    jaw = list(channels).index('jawOpen')
    for i, mask in enumerate(valid):
        if not mask.any():
            continue
        g = geometry[i, mask]
        gap = np.linalg.norm(g[:, p[0]]-g[:, p[1]], axis=-1)/np.maximum(np.linalg.norm(g[:, p[2]]-g[:, p[3]], axis=-1), 1e-6)
        # Resting lips differ per person; 0.35 eye widths over the resting gap reads as fully open.
        lips = np.clip((gap-np.percentile(gap, 20))/.35, 0, 1)
        values[i, mask, jaw] = np.maximum(values[i, mask, jaw], lips)


def capture(project, requested, emit, *, options=None):
    import numpy as np

    from . import face_runtime
    from .face_surface import expression_offsets, read_canonical, surface_binding

    project = project.resolve()
    media,info,tracks = capture_inputs(project)
    wanted = [key for key in tracks if not requested or key in requested]
    if not wanted:
        raise ValueError('Check a person in the People list to track their face.')
    try:
        previous = FaceArchive(project)
    except (ValueError,OSError,KeyError):
        previous = None
    chosen = saved_options(project, info) if options is None else face_options(options)
    identity = fingerprint(project,media,info,tracks,options=chosen)
    if previous is not None and previous.identity == identity and set(wanted) <= set(previous.ids):
        # Old captures remain readable. An explicit recapture uses the new
        # algorithm, rather than silently returning the old cached coefficients.
        try:
            with np.load(project/FILE, allow_pickle=False) as archive:
                if str(archive.get('capture_recipe', '')) == CAPTURE_RECIPE:
                    return len(wanted), True
        except (OSError,ValueError,KeyError):
            pass

    count, fps = info['frames'], info['fps']
    sensitive = SENSITIVE if chosen['sensitive_detection'] else {}
    # Analyze the whole checked overlapping group together if a face is
    # missing. Independently labeling the same face in separate runs can mix IDs.
    actors = sorted(set(wanted) | (set(previous.ids) if previous else set()))
    boxes = {}
    # Unchecked neighbors still constrain identity when their faces are nearby.
    for actor, source in tracks.items():
        if isinstance(source, Path):
            with np.load(source, allow_pickle=False) as track:
                boxes[actor] = (track['boxes'], track['observed'])
        elif isinstance(source, tuple):
            from .face_tracks import read_projected
            boxes[actor] = read_projected(source, info)
        if actor in boxes and (boxes[actor][0].shape != (count, 4) or boxes[actor][1].shape != (count,)):
            raise ValueError('Person tracking has a different frame count.')
    if all(actor in boxes for actor in wanted) and not any(boxes[actor][1].any() for actor in wanted):
        raise ValueError('No saved face search regions for the checked people. Prepare or reconstruct their motion first.')
    folder = face_runtime.setup(emit)
    import cv2
    import mediapipe as mp
    cv2.setNumThreads(2)
    canonical = read_canonical(folder/'canonical.obj')
    binding, indices, weights = surface_binding(info, canonical)
    task = mp.tasks.vision
    options = task.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(folder/'face_landmarker.task'),
                                         delegate=mp.tasks.BaseOptions.Delegate.CPU),
        running_mode=task.RunningMode.VIDEO,num_faces=1,output_face_blendshapes=True,**sensitive)
    geometry = np.zeros((len(actors),count,len(POINTS),3),np.float32)
    values = np.zeros((len(actors),count,52),np.float32)
    valid=np.zeros((len(actors),count),bool)
    channels=CHANNELS
    with ExitStack() as stack:
        predict = [stack.enter_context(task.FaceLandmarker.create_from_options(options)) for _ in actors]
        scout = None
        latest = {}
        if any(actor not in boxes for actor in actors):
            still = task.FaceLandmarkerOptions(base_options=options.base_options,
                       running_mode=task.RunningMode.IMAGE,num_faces=1,output_face_blendshapes=True,**sensitive)
            scout=stack.enter_context(task.FaceLandmarker.create_from_options(still))
        portrait=None
        if len(actors)==1 and len(tracks)==1:
            # No sensitive-detection override on this new route: a portrait
            # should be supported by a confident, unique face measurement.
            strict_video=task.FaceLandmarkerOptions(base_options=options.base_options,
                running_mode=task.RunningMode.VIDEO,num_faces=1,output_face_blendshapes=True)
            strict_still=task.FaceLandmarkerOptions(base_options=options.base_options,
                running_mode=task.RunningMode.IMAGE,num_faces=2,output_face_blendshapes=True)
            portrait=PortraitTracker(stack.enter_context(task.FaceLandmarker.create_from_options(strict_video)),
                                     stack.enter_context(task.FaceLandmarker.create_from_options(strict_still)))
        reader=cv2.VideoCapture(str(media))
        stack.callback(reader.release)
        for frame in range(count):
            success,image=reader.read()
            if not success:
                raise ValueError(f'Could not decode face tracking frame {frame+1} of {count}.')
            available={k:track[frame] for k,(track,seen) in boxes.items()
                       if seen[frame] and np.isfinite(track[frame]).all()}
            candidates={}
            for slot,actor in enumerate(actors):
                if actor in boxes and actor not in available:
                    continue
                own=available.get(actor)
                timestamp=round(frame*1000/fps)
                result=portrait.read(image,own,latest.get(actor),frame,fps,mp,cv2,np) if portrait is not None else None
                is_portrait=result is not None
                if result is None:
                    if own is None and portrait is not None and portrait.ambiguous:
                        # Keep an explicit missing sample until a complete,
                        # unique face can be confirmed. Existing smoothing/export
                        # policy determines what the UI displays on missing frames.
                        continue
                    if own is None:
                        result=find_unboxed(image,latest.get(actor),predict[slot],scout,timestamp,mp,cv2,np)
                    else:
                        patch, placement=crop(image,own,cv2,np)
                        result=read_face(patch,placement,lambda rgb:predict[slot].detect_for_video(rgb,timestamp),
                                         mp,cv2,np)
                if result is None:
                    continue
                raw, blendshapes=result
                if not is_portrait and not belongs(raw[1],own,[v for k,v in available.items() if k!=actor],np):
                    continue
                scores={item.category_name:item.score for item in blendshapes}
                neutral=scores.pop('_neutral',None)
                scores['tongueOut']=0.
                if neutral is None or set(scores)!=set(channels):
                    raise ValueError('Face Landmarker returned a different blendshape schema.')
                coefficients=np.asarray([scores[name] for name in channels],dtype=np.float64)
                if not np.isfinite(coefficients).all() or not np.isfinite(neutral):
                    continue
                if own is None:
                    latest[actor]=(raw[1,:2],np.ptp(raw[:468,0]))
                geometry[slot,frame]=raw[POINTS]
                values[slot,frame]=np.clip(coefficients,0,1)
                candidates[slot]=raw
            rejected=duplicates(candidates,np)
            for slot in candidates.keys()-rejected:
                valid[slot,frame]=True
            if frame%15==0 or frame==count-1:
                emit('progress',current=frame+1,total=count,message='Tracking faces')
    if chosen['jaw_from_lips']:
        lips_open(geometry,values,valid,channels,np)
    offsets=np.zeros(geometry.shape[:-1]+(2,),dtype=np.float32)
    channel = {key:i for i,key in enumerate(channels)}
    for i,mask in enumerate(valid):
        if not mask.any():
            continue
        score=values[i,mask]@np.array([1.25 if c=='jawOpen' else .45 if c=='mouthPucker' else
            .25 if c.startswith('eyeBlink') else .18 if c.startswith('mouthSmile') else 0
            for c in channels])
        best=np.argmin(score)
        samples=geometry[i,mask]
        offsets[i,mask]=expression_offsets(samples,samples[best],canonical)
    for i, mask in enumerate(valid):
        emit('info',message=f'Face tracking Person {actors[i]}: {int(mask.sum())}/{count} frames detected.')
    media,info,tracks=capture_inputs(project)
    if fingerprint(project,media,info,tracks,options=chosen)!=identity:
        raise ValueError('The input or Person tracks changed during face capture.')
    write(project,identity=identity,ids=np.asarray(actors,dtype=np.int32),channels=np.asarray(channels),
          valid=valid,values=values,offsets=offsets,indices=indices,weights=weights,binding_type=binding,
          capture_options=np.asarray([key for key in CAPTURE_OPTIONS if chosen[key]],dtype=str),
          capture_recipe=np.asarray(CAPTURE_RECIPE))
    return len(wanted),False


def main(arguments, emit):
    parser=argparse.ArgumentParser()
    parser.add_argument('--project',type=Path,required=True)
    parser.add_argument('--person',type=int,action='append',default=[])
    parser.add_argument('--face-options',type=json.loads,help='Track Face options as JSON; saved after successful capture.')
    args=parser.parse_args(arguments)
    began=monotonic()
    try:
        count,cached=capture(args.project,set(args.person),emit,options=args.face_options)
        if args.face_options is not None:
            save_options(args.project.resolve(),args.face_options)
    except Exception as error:
        import traceback
        traceback.print_exc()
        emit('failed',stage='face_track',message=str(error))
        return 1
    emit('face_ready',project=str(args.project),count=count)
    emit('complete',stage='face_track',output=str(args.project),elapsed=monotonic()-began,cached=cached)
    return 0
