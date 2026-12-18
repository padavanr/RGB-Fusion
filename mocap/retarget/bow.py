"""Recognise a bow and follow the gripping palm as one rigid object.

Coordinates are local Y along the bow, +Z away from the string. Only old
profiles with a saved draw track use the four-matrix deformation path.
"""
from functools import lru_cache

import numpy as np


def _continuous(v,f,size):
    # Limit work on ordinary dense meshes. An uncut cord has edges spanning
    # almost the whole asset, whereas a typical shaft has a much wider end.
    triangles = v[f]
    hit = np.ptp(triangles,axis=1).max(axis=1)>.65*size
    if not 2<=np.count_nonzero(hit)<=256:
        return None
    nodes = v[np.unique(f[hit])]
    j = np.argmax(np.ptp(nodes,axis=0))
    mid = nodes[:,j].mean()
    a,b = [np.mean(p,axis=0) for p in (nodes[nodes[:,j]<mid],nodes[nodes[:,j]>=mid])]
    length = np.linalg.norm(b-a)
    if length<.68*size:
        return None
    up = (b-a)/length
    delta = nodes-a
    if np.max(np.linalg.norm(delta-np.outer(delta@up,up),axis=1))>.005*length:
        return None
    return (a+b)*.5,up,length


def _cord(v,f):
    """Find a long straight wire. Prefer one span, then try a subdivided shell."""
    if len(f)<8:
        return None
    bounds = np.ptp(v,axis=0)
    size = float(bounds.max())
    if not size>0.:
        return None
    whole = _continuous(v,f,size)
    if whole is not None or np.partition(bounds,1)[1]<.05*size:
        return whole
    # Vectorised component labelling. Drop resolved edges at each step.
    # A segmented wire must be connected, not a series of unrelated fittings.
    parent = np.arange(len(v),dtype=np.int32)
    a,b = f[:,0].repeat(2),f[:,1:].ravel()
    for _ in range(20):
        x,y = parent[a],parent[b]
        keep = x!=y
        if not keep.any():
            break
        x,y = x[keep],y[keep]
        np.minimum.at(parent,np.maximum(x,y),np.minimum(x,y))
        parent = parent[parent]
        a,b = a[keep],b[keep]
    else:
        return None
    # Reject small shells before computing a principal axis. Evaluate only a
    # bounded number of long candidates, even on an unusually fragmented mesh.
    height = v[:,bounds.argmax()]
    lo,hi = np.full(len(v),np.inf),np.full(len(v),-np.inf)
    np.minimum.at(lo,parent,height)
    np.maximum.at(hi,parent,height)
    spans = hi-lo
    candidates = np.flatnonzero(spans>=.68*size)
    for i in candidates[np.argsort(-spans[candidates])[:8]]:
        nodes = v[parent==i]
        if len(nodes)<6:
            continue
        center = nodes.mean(0)
        p = nodes-center
        axis = np.linalg.eigh(p.T@p)[1][:,-1]
        if axis[np.argmax(abs(axis))]<0.:
            axis = -axis
        t = p@axis
        length = np.ptp(t)
        if np.max(np.sum((p-np.outer(t,axis))**2,axis=1))<(.004*length)**2:
            return center+axis*(.5*(t.min()+t.max())),axis,length
    return None


def detect(v,f):
    """Fit the bow plane and grip. Reject isolated rods and unrelated cables."""
    cord = _cord(v,f)
    if cord is None:
        return None
    from .prop_snap import _measure, _tracks
    center,up,length = cord
    q = v-center
    height = q@up
    span = float(np.ptp(height))
    if length<.72*span or abs(height.min()+height.max())>.15*span:
        return None
    radial = q-np.outer(height,up)
    r = np.linalg.norm(radial,axis=1)
    middle = (abs(height)<.17*span)&(r>.04*span)
    if middle.sum()<8:
        return None
    front = np.median(radial[middle],axis=0)
    front -= up*(up@front)
    depth = np.linalg.norm(front)
    if not .055*span<depth<.34*span:
        return None
    front /= depth
    p = q@np.column_stack((np.cross(up,front),up,front))
    # Require two curved limbs, attached at the cord ends on the same side.
    for sign in (-1,1):
        tip = (abs(height-sign*length*.5)<.055*span)&(r>.005*length)
        if not np.any(tip&(r<.035*span)):
            return None
        limb = p[(sign*height>.23*span)&(sign*height<.41*span)&(r>.01*span)]
        if (len(limb)<4 or np.median(limb[:,2])<.015*span or
                np.median(abs(limb[:,0]))>.06*span):
            return None
    # Work in nominal metres, so a unitless centimetre OBJ has the same
    # cross-section thresholds. Reuse the palm fitter on the central riser.
    factor = 1.65/span
    best,grip = -np.inf,None
    for track in _tracks(p[f]*factor):
        point,axis,offset,width = _measure(track,[0,1,2])
        if (abs(point[1])>.28 or abs(point[0])>.05 or axis[1]<.84
                or not .07<point[2]<.43 or np.ptp(offset)<.067):
            continue
        widths = width.mean(axis=1)
        if not .015<np.median(widths)<.076:
            continue
        wide = widths>=.86*np.percentile(widths,90)
        shift = float(np.median(offset[wide]))
        score = min(.16,np.ptp(offset))+.9*widths[wide].mean()-.5*abs(point[1]+shift)
        if score>best:
            best = score
            centerline = point+axis*shift
            diameter = float(np.median(widths[wide]))
            # A smooth one-piece bow can produce a single track extending
            # well past the grip. Its global line then cuts across empty air.
            if np.ptp(offset)>.35:
                nearest = np.argsort(abs(offset-shift))[:5]
                centerline[[0,2]] = np.median([track[i][1] for i in nearest],axis=0)
            grip = (p,span,centerline/factor,diameter/factor)
    return grip


def _split(v,f,c,string,nock):
    """Split only cord triangles crossing the draw point, keeping edge sharing."""
    heights = v[:,1]-nock
    h = heights[f]
    cut = string[f].all(1)&(h.min(1)<-1.e-7)&(h.max(1)>1.e-7)
    if not cut.any():
        return v,f,c,string
    extra,faces,edges = [],[],{}
    def intersect(a,b):
        if abs(heights[a])<=1.e-7:
            return a
        if abs(heights[b])<=1.e-7:
            return b
        key = (min(a,b),max(a,b))
        if key not in edges:
            t = heights[a]/(heights[a]-heights[b])
            edges[key] = len(v)+len(extra)
            extra.append([m[a]+t*(m[b]-m[a]) for m in (v,c)])
        return edges[key]
    for tri in f[cut]:
        for sign in (1,-1):
            ids = []
            for a,b in zip(tri,tri[[1,2,0]]):
                if sign*heights[a]>=-1.e-7:
                    ids.append(a)
                if min(heights[a],heights[b]) < -1.e-7 and max(heights[a],heights[b])>1.e-7:
                    ids.append(intersect(a,b))
            faces.extend((ids[0],ids[k],ids[k+1]) for k in range(1,len(ids)-1))
    add = np.asarray(extra,np.float32)
    return (np.vstack((v,add[:,0])),np.vstack((f[~cut],np.asarray(faces,np.uint32))),
            np.vstack((c,add[:,1])),np.r_[string,np.ones(len(extra),bool)])


def _key(prop):
    from .prop_mesh import placement_key
    custom = prop['custom']
    return (tuple(sorted(custom.items())),prop['length_cm'],prop['spacing_cm'],
            placement_key(prop['placement']) if 'placement' in prop else None)


@lru_cache(maxsize=4)
def _skin(custom,length,spacing,placement):
    from .prop_custom import aligned,_layout
    from .prop_motion import _rotation
    model = dict(custom)
    if _layout(model,'staff')[-1]!='bow':
        raise ValueError('The selected mesh has no bow and string.')
    v,f,c = aligned(dict(custom=model,kind='staff',bow={},length_cm=length,spacing_cm=spacing))
    cord = _cord(v.astype(float),f)
    if cord is None:
        raise ValueError('The bow requires a continuous string mesh.')
    center,up,span = cord
    tips = center+np.outer([.5*span,-.5*span],up)
    nock = np.array([center[0],span*.024,center[2]])
    # Connected narrow shells include the coloured wrapping near the centre.
    # Require every vertex of a face to lie on the cord, avoiding limb tips.
    near = np.linalg.norm((v-center)[:,[0,2]],axis=1)<span*.004
    string = np.zeros(len(v),bool)
    string[f[near[f].all(1)]] = True
    v,f,c,string = _split(v,f,c,string,nock[1])
    w = np.zeros((len(v),4),np.float32)
    for i,tip in enumerate(tips):
        t = np.clip((v[:,1]-nock[1])/(tip[1]-nock[1]),0.,1.)
        w[:,i+1] = np.where(string,t,np.clip((t-.28)/.72,0.,1.)**1.4)
    remain = np.maximum(0.,1.-w[:,1]-w[:,2])
    w[:,0],w[:,3] = np.where(string,0.,remain),np.where(string,remain,0.)
    ids = np.flatnonzero(string)
    if not len(ids):
        raise ValueError('The bow requires a narrow string mesh.')
    line = np.array([ids[np.argmin(np.sum((v[ids]-p)**2,axis=1))]
                     for p in (tips[0],nock,tips[1])],dtype=np.uint32)
    scale,r,shift = 1.,np.eye(3),np.zeros(3)
    if placement:
        scale,angles,translation = placement
        r = _rotation(angles)
        shift = np.asarray(translation)*.01
        v = (v@(r*scale).T+shift).astype(np.float32)
    return (v,f,c,w),(nock,tips,scale,r,shift),line


def skin(prop):
    """Preview and export mesh plus dense [body, upper, lower, nock] weights."""
    return _skin(*_key(prop))[0]


def string_indices(prop):
    """Top, draw point and bottom vertices in the very same skinned buffer."""
    return _skin(*_key(prop))[2]


def validate(prop,n):
    data = prop['bow']
    if (prop['kind']!='staff' or not isinstance(data,dict) or 'custom' not in prop
            or prop['motion']!='follow' or 'track' in prop or 'drop_frame' in prop
            or any(side not in ('left','right') for _,side in prop['keys'])):
        raise ValueError('Invalid bow settings.')
    if data:
        if (set(data)!={'hand','fps','pulls'} or data['hand'] not in ('left','right')
                or type(data['fps']) not in (int,float) or not 1.<=data['fps']<=240.
                or not isinstance(data['pulls'],list) or len(data['pulls'])>n):
            raise ValueError('Invalid bow motion.')
        prev = -1
        for pair in data['pulls']:
            if (not isinstance(pair,list) or len(pair)!=2 or not all(type(k) is int for k in pair)
                    or not prev<pair[0]<=pair[1]<n):
                raise ValueError('Invalid bow draw interval.')
            prev = pair[1]
    _skin(*_key(prop))


def _point(pose,a,role):
    i = a['roles'][role]
    return (pose[...,i,:,:]@a['bind'][i,:,3])[...,:3]


def grip_hand(anchors,prop):
    """Choose one side for the take. The holding arm stays extended."""
    from .contact_lock import frames_for
    from .prop_motion import HANDS, _basic_hands
    frames = frames_for(anchors)
    neck = _point(frames,anchors,'Neck')
    hands = _basic_hands(anchors,prop)
    reach = []
    for hand in HANDS:
        grip = (frames[:,anchors['roles'][hand]] @ hands[hand][0])[:,:3,3]
        reach.append(np.linalg.norm((grip-neck)[:,[0,2]],axis=1))
    return 'left' if np.median(reach[0]-reach[1])>=0. else 'right'


def grasp_rotation(prop,side):
    """Seat the riser against the extended arm, mirrored for either hand.

    The palm socket sits inward by the pad depth plus handle radius. Point
    the wrist-to-socket lever down the bow's forward axis. Use nominal adult
    dimensions (24 mm pad, 85 mm to knuckles) for this model-space socket,
    which is shared between the character rig and the geometry fitter.
    """
    from .full_body_ik import _turn
    yaw = np.arctan2(24.+prop['diameter_mm']*.5,85.)
    return _turn(np.array([0.,-yaw if side else yaw,0.]))


def _rotations(matrices):
    """Project a batch of rotation averages onto SO(3), excluding reflections."""
    u,_,vt = np.linalg.svd(matrices)
    u[...,2] *= np.linalg.det(u@vt)[...,None]
    return u@vt


def _steady_palms(palms,fps):
    """Suppress isolated orientation failures and sub-frame jitter in the take."""
    if len(palms)<3:
        return palms
    def cosine(a,b):
        return np.clip(((a*b).sum(axis=(-2,-1))-1.)*.5,-1.,1.)
    # Repair a single flipped observation only when its two neighbours agree.
    before,sample,after = palms[:-2],palms[1:-1],palms[2:]
    jump = (cosine(before,after)>.97)&(cosine(before,sample)<.8)&(cosine(after,sample)<.8)
    clean = palms.copy()
    if jump.any():
        clean[np.flatnonzero(jump)+1] = _rotations(before[jump]+after[jump])
    # Symmetric, angle-aware weights keep the wrist responsive across a swing.
    width = max(1,min(10,round(.09*fps)))
    result = clean.copy()
    for gap in range(1,min(width+1,len(clean))):
        a,b = clean[:-gap],clean[gap:]
        w = np.exp(-.5*(gap/(fps*.04))**2+(cosine(a,b)-1.)/.035)[:,None,None]
        result[:-gap] += b*w
        result[gap:] += a*w
    return _rotations(result)


def _calibration(anchors,prop,lead,fps):
    """Fit a single palm-to-riser rotation while the bow arm is extended.

    The upright reference calibrates the neutral hold once. Applying it every
    frame would erase the wrist tilt, especially when the other hand departs.
    """
    from .contact_lock import frames_for
    from .prop_motion import HANDS, _basic_hands, _grasp
    frames = frames_for(anchors)
    hand = HANDS[lead]
    index = anchors['roles'][hand]
    socket = _basic_hands(anchors,prop)[hand][0]
    world = frames[:,index] @ socket
    palm = _rotations(world[:,:3,:3])
    smooth = _steady_palms(palm,fps) if prop.get('stabilize',True) else palm
    delta = palm.swapaxes(1,2) @ smooth
    lever = socket[:3,:3].T @ (socket[:3,3]-anchors['bind'][index,:3,3])
    shift = delta @ lever-lever
    side = ('Left','Right')[lead]
    arm = _point(frames,anchors,side+'Arm')
    elbow = _point(frames,anchors,side+'ForeArm')
    wrist = _point(frames,anchors,hand)
    length = (np.linalg.norm(elbow-arm,axis=1)+np.linalg.norm(wrist-elbow,axis=1)
              +np.linalg.norm(lever))
    forward = world[:,:3,3]-arm
    forward[:,1] = 0.
    distance = np.linalg.norm(forward,axis=1)
    # A bent, lowered or near-vertical arm supplies no stable azimuth.
    weight = np.clip((distance/np.maximum(length,1.e-7)-.75)/.20,0.,1.)**2
    offset = _grasp(prop,lead).T
    if weight.sum()>0.:
        forward /= np.maximum(distance[:,None],1.e-7)
        up = np.broadcast_to([0.,1.,0.],forward.shape)
        reference = np.stack((np.cross(up,forward),up,forward),axis=2)
        local = smooth.swapaxes(1,2) @ reference
        estimate = np.einsum('t,tij->ij',weight/weight.sum(),local)
        # A conflicting set of grips cannot define a reliable mounting angle.
        if np.linalg.det(estimate)>.5:
            # Downweight the moving wrist at the ends of a sustained hold.
            # The cosine residual is independent of the handedness and rig axes.
            cosine = np.clip(((local*_rotations(estimate)).sum((1,2))-1.)*.5,-1.,1.)
            weight /= 1.+(1.-cosine)/.01
            offset = _rotations(np.einsum('t,tij->ij',weight/weight.sum(),local))
    return delta @ offset,shift


def rigid_aim(posed,frame,anchors,prop,sockets,arms,lead,direction,fps):
    """Rotate around the held grip. Preserve FK edits and IK translation goals."""
    from .prop_motion import _basis, _grasp, grip_contact
    palm = _basis(sockets[lead][:3,:3])
    grip = sockets[lead][:3,3]
    if 'folder' in anchors:
        key = (lead,prop['diameter_mm'],fps,prop.get('stabilize',True))
        cache = anchors.get('_rigid_bow')
        if cache is None or cache[0]!=key:
            cache = (key,*_calibration(anchors,prop,lead,fps))
            anchors['_rigid_bow'] = cache
        rotation = cache[1][frame]
        grip = grip+palm@cache[2][frame]
    else:
        rotation = _grasp(prop,lead).T
    basis = palm @ rotation @ direction
    return basis,grip-basis@grip_contact(prop,lead,lead,base=True)[0][:3,3]


def _hook(pose,a,side):
    hand = ('LeftHand','RightHand')[side]
    roles = [hand+s for s in ('Index3','Middle3') if hand+s in a['roles']]
    if roles:
        return sum(_point(pose,a,h) for h in roles)/len(roles)
    return _point(pose,a,hand)


def _windows(mask):
    return np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)


def _intervals(palm,hook,neck,fps,events):
    # A hand near the face is meaningful only with the other arm extended.
    # A draw can begin off screen. Do not invent a release at the clip end.
    gap = np.linalg.norm(palm-hook,axis=1)
    raised = (palm[:,1]>neck[:,1]-.34)&(hook[:,1]>neck[:,1]-.24)
    reach = np.linalg.norm(palm-neck,axis=1)
    close = np.linalg.norm(hook-neck,axis=1)
    active = raised&(reach>.27)&((close<.43)|(gap<.36))
    width = max(2,round(.2*fps))
    for start,end in _windows(~active):
        if start and end<len(active) and end-start<=width:
            active[start:end] = True
    pulls = []
    for start,end in _windows(active):
        if end-start<width or np.max(gap[start:end])<.28:
            continue
        if pulls and np.min(gap[start:start+width])>.43:
            continue
        # A second draw may begin without lowering the bow. The hands must
        # return together to pick up the string again after a confirmed shot.
        shot = None
        for event in events:
            if not start+width<=event<=end+width or gap[event-1]<=.32:
                continue
            if shot is not None:
                again = np.flatnonzero(gap[shot:event-width]<.39)
                if not len(again):
                    continue
                pulls.append([int(start),int(shot-1)])
                start = shot+again[0]
            shot = event
        if shot is None and end<len(active):
            # Trace a departure back to its first decisive motion, not to
            # the much later point at which the arm has fallen below the waist.
            speed = np.linalg.norm(np.diff((hook-neck)[start:end+1],axis=0),axis=1)*fps
            last = len(speed)
            while last>width and speed[last-1]>.31:
                last -= 1
            if len(speed)-last>=max(2,round(.08*fps)):
                shot = start+last+1
        pulls.append([int(start),int((shot if shot is not None else end)-1)])
    return pulls


def analyze(anchors,prop,fps,project=None,hand=None):
    """Analyse only the immutable source take. Store sparse events, never poses."""
    from .contact_lock import frames_for
    from .prop_motion import _basic_hands,HANDS
    if hand not in (None,'left','right'):
        raise ValueError('Invalid bow hand.')
    frames = frames_for(anchors)
    neck = _point(frames,anchors,'Neck')
    hands = _basic_hands(anchors,prop)
    palms = [(frames[:,anchors['roles'][h]]@hands[h][0])[:,:3,3] for h in HANDS]
    # The string hand travels towards the face and the riser stays extended.
    reach = [np.linalg.norm(p-neck,axis=1) for p in palms]
    if hand is None:
        hand = 'left' if np.median(reach[0]-reach[1])>=0. else 'right'
    lead = int(hand=='right')
    hook = _hook(frames,anchors,1-lead)
    events = []
    if project is not None:
        from .bow_video import releases
        events = releases(project,len(frames),lead,fps)
    pulls = _intervals(palms[lead],hook,neck,fps,events)
    return dict(hand=hand,fps=float(fps),pulls=pulls)


def _phase(prop,frame,lead,*,orient=False):
    data = prop['bow']
    if not data or data['hand']!=('left','right')[lead]:
        return 0.
    from .prop_motion import _smooth
    for start,last in data['pulls']:
        if frame<start:
            break
        rise = min(max(2,round((.28 if orient else .17)*data['fps'])),max(1,last-start))
        fall = max(2,round((.27 if orient else .075)*data['fps']))
        if frame<last+fall:
            return (1. if not start else _smooth((frame-start)/rise))*(1.-_smooth((frame-last)/fall))
    return 0.


def aim(posed,frame,anchors,prop,sockets,arms,lead,direction):
    """Orient the grip toward the extended arm. During contact use both hands."""
    from .prop_motion import _unit,grip_contact
    grip = sockets[lead][:3,3]
    up = np.array([0.,1.,0.])
    arm = _unit(grip-arms[lead],np.array([0.,0.,1.]))
    delta = grip-_hook(posed,anchors,1-lead)+.04*up
    # Keep a stable aiming direction when the hands coincide and on release.
    amount = _phase(prop,frame,lead,orient=True)*np.clip((np.linalg.norm(delta)-.12)/.15,0.,1.)
    forward = _unit(arm*(1.-amount)+amount*_unit(delta,arm),arm)
    side = _unit(np.cross(up,forward),np.array([1.,0.,0.]))
    basis = np.column_stack((side,np.cross(forward,side),forward))@direction
    return basis,grip-basis@grip_contact(prop,lead,lead,base=True)[0][:3,3]


def palette(pose,frame,anchors,prop,matrix):
    """Four skin matrices. All points move in model space before scene placement."""
    from .prop_motion import mode
    out = np.repeat(np.asarray(matrix,dtype=float)[None],4,axis=0)
    lead = int(mode(prop,frame).endswith('right'))
    alpha = _phase(prop,frame,lead)
    if alpha<=0.:
        return out
    nock,tips,scale,rotation,shift = _skin(*_key(prop))[1]
    delta = _hook(pose,anchors,1-lead)-out[0,:3,3]
    basis = out[0,:3,:3]
    hook = rotation.T@(basis.T@delta-shift)/scale
    length = tips[0,1]-tips[1,1]
    pull = np.clip(nock[2]-hook[2],0.,.55*length)
    influence = min(1.,pull/(length*.025))
    move = alpha*np.array([np.clip(hook[0]-nock[0],-.04,.04)*influence,
                           np.clip(hook[1]-nock[1],-.12,.12)*influence,-pull])
    # Intersect the string and limb arcs in the bow plane. Treat the edge
    # of the rigid riser as a virtual pivot. Each half has its own length.
    changes = []
    for tip in tips:
        dy = tip[1]-nock[1]
        pivot = np.array([nock[1]+dy*.24,0.])
        target = (nock+move)[1:]
        axis = pivot-target
        distance = max(1.e-7,np.linalg.norm(axis))
        axis /= distance
        reach2 = dy*dy-move[0]**2
        arm2 = np.sum((tip[1:]-pivot)**2)
        along = (reach2-arm2+distance**2)/(2.*distance)
        height = np.sign(dy)*np.sqrt(max(0.,reach2-along**2))
        new = target+axis*along+height*np.array([axis[1],-axis[0]])
        changes.append([0.,*(new-tip[1:])])
    changes.append(move)
    out[1:,:3,3] += np.asarray(changes)@(basis@rotation*scale).T
    return out

