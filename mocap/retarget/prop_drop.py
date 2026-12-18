"""A deterministic rigid-item release. Preview and export sample the same fall."""
import numpy as np

from .full_body_ik import _turn


def seated(anchors,profile,frame,fps,basis,center):
    """Keep the supported prop in world space while the actor turns away."""
    from .animation_layers import preview_frame
    from .contact_lock import frames_for
    from .prop_motion import transform, _swing, _unit, _smooth, _weighted_turn
    from .prop_mesh import geometry
    prop = profile['prop']
    motion = prop['settle']
    start = motion['start']
    ref = max(0,start-max(3,round(.16*fps)))
    if frame<=ref:
        return basis,center,False
    cache = anchors.get('_seated')
    if not cache or cache[0] is not prop or cache[1] is not profile:
        # Ref precedes this blend, so evaluating it cannot recurse into it.
        # Work on a separate copy to preserve the current solver sample.
        tmp = dict(anchors)
        tmp.pop('_prop_output',None)
        source = frames_for(tmp)
        pose = preview_frame(source[ref],ref,tmp,profile)
        initial = transform(pose,ref,tmp,prop)
        forward = _unit(np.asarray(prop['track']['samples'][start][5:8]),-np.eye(3)[1])
        target = _swing(initial[:3,2],forward) @ initial[:3,:3]
        feet = []
        for side in ('Left','Right'):
            j = anchors['roles'].get(side+'ToeBase')
            if j is not None:
                feet.append((pose[j] @ anchors['bind'][j])[1,3]-.025)
        lower = min(feet,default=0.)-np.min(geometry(prop)[0] @ target[1])
        cache = anchors['_seated'] = prop,profile,initial,target,lower
    _,_,initial,target,lower = cache
    amount = _smooth(min(1.,(frame-ref)/(start-ref)))
    point = initial[:3,3].copy()
    point[1] = max(lower,point[1]-motion['down'][max(0,frame-start)])
    return (_weighted_turn(initial[:3,:3],target,amount) @ initial[:3,:3],
            center*(1.-amount)+amount*point,True)


def prepare(anchors,profile):
    from .animation_layers import preview_frame
    from .contact_lock import frames_for
    from .prop_mesh import geometry
    from .prop_motion import transform
    prop = profile['prop']
    cache = anchors.get('_fall')
    if cache is not None and cache[0] is prop and cache[1] is profile:
        return
    frame = prop['drop_frame']
    fps = profile.get('contacts',{}).get('fps',30.)
    frames = frames_for(anchors)
    try:
        # Only evaluate attached frames. The release key is still seated.
        def sample(f):
            pose = preview_frame(frames[f],f,anchors,profile)
            return transform(pose,f,anchors,prop),pose
        start,pose = sample(frame)
        if prop.get('resting'):
            # A support caught the item. Keep the final observed world pose.
            anchors['_fall'] = prop,profile,[start],pose
            return
        prev = max(0,frame-max(1,round(.06*fps)))
        before = sample(prev)[0] if prev<frame else start
    finally:
        del frames
    dt = max(1,frame-prev)/fps
    if 'reload' in prop and 'pickup' not in prop['reload']:
        from .magazine import body
        vertices = body(prop)[0].astype(float)
    else:
        vertices = geometry(prop)[0].astype(float)
    pivot = .5*(vertices.min(0)+vertices.max(0))
    p = start[:3,:3] @ pivot+start[:3,3]
    velocity = (p-before[:3,:3]@pivot-before[:3,3])/dt
    velocity *= min(1.,8./max(1.e-6,np.linalg.norm(velocity)))
    delta = start[:3,:3] @ before[:3,:3].T
    spin = np.array([delta[2,1]-delta[1,2],delta[0,2]-delta[2,0],delta[1,0]-delta[0,1]])/(2.*dt)
    spin *= min(1.,7./max(1.e-6,np.linalg.norm(spin)))
    # Estimate the horizontal support plane from the lower planted foot.
    feet = []
    for side in ('Left','Right'):
        for role,h in (('ToeBase',.025),('Foot',.08)):
            i = anchors['roles'].get(side+role)
            if i is not None:
                feet.append((pose[i] @ anchors['bind'][i])[1,3]-h)
    local = vertices-pivot
    floor = min(min(feet,default=0.),p[1]+np.min(local@start[1,:3]))
    gravity = 9.81
    # Compute only the moving part once. A seek past the impact returns
    # the final resting matrix directly, even on very long captures.
    poses = [start]
    hit = None
    for i in range(1,min(anchors['frames']-frame,round(10*fps)+1)):
        t = i/fps
        mat = np.eye(4)
        rot = _turn(spin*t) @ start[:3,:3]
        center = p+velocity*t
        center[1] -= .5*gravity*t*t
        base = floor-np.min(local@rot[1])
        if hit is None and center[1]<=base:
            hit = t
            impact = rot
            # Settle on the flattest face by the shortest rotation.
            short = np.argmin(np.ptp(local,axis=0))
            normal = rot[:,short]
            up = np.array([0.,1. if normal[1]>=0. else -1.,0.])
            axis = np.cross(normal,up)
            turn = axis*float(np.arccos(np.clip(normal@up,-1.,1.)))/max(1.e-8,np.linalg.norm(axis))
        if hit is not None:
            u = min(1.,(t-hit)/.25)
            rot = _turn(turn*(u*u*(3.-2.*u))) @ impact
            center = p+velocity*(hit+.08*(1.-(1.-u)**3))
            center[1] = floor-np.min(local@rot[1])
        mat[:3,:3] = rot
        mat[:3,3] = center-rot@pivot
        poses.append(mat)
        if hit is not None and u>=1.:
            break
    anchors['_fall'] = prop,profile,poses,pose


def falling(anchors,prop,frame):
    current,_,poses,_ = anchors['_fall']
    if current is not prop:
        raise ValueError('Evaluate the released pose before drawing the prop.')
    return poses[min(frame-prop['drop_frame'],len(poses)-1)].copy()


def let_go(posed, frame, anchors, profile, goals):
    """Uncurl each holding hand before fading back to the captured arm."""
    from .prop_motion import HANDS, _fingers, _hands, _smooth, timing, contact_diameter
    from .prop_hands import release
    prepare(anchors,profile)
    prop,_,poses,held = anchors['_fall']
    fps = profile.get('contacts',{}).get('fps',30.)
    start = prop['drop_frame']
    dt = (frame-start)/fps
    if dt>=.48:
        return {}
    row = timing(anchors,prop,fps)[start]
    lead = int(row[2])
    hands = _hands(anchors,prop,lead)
    drift = poses[min(frame-start,round(.13*fps),len(poses)-1)] @ np.linalg.inv(poses[0])
    amount = 1.-_smooth((dt-.13)/.35)
    fingers = {}
    for j,h in enumerate(HANDS):
        if row[j]<.999 or h in goals:
            continue
        idx = anchors['roles'][h]
        wrist = drift @ held[idx] @ anchors['bind'][idx]
        normal = (drift @ held[idx] @ hands[h][0])[:3,0]
        # A fore-end rests on top of the support palm. After opening,
        # move sideways so the falling barrel can pass below the wrist.
        side = 1.-2.*j
        if prop['kind']=='rifle' and j!=lead:
            offset = normal*side*.084*_smooth(dt/.115)
            offset += poses[0][:3,0]*side*.17*_smooth((dt-.03)/.13)
        else:
            offset = normal*side*(.082*_smooth(dt/.095)+.054*_smooth((dt-.05)/.1))
            if prop['kind']=='rifle':
                # The index finger straightens below the receiver.
                offset -= poses[0][:3,1]*.015*_smooth(dt/.043)
        goals[h] = wrist[:3,3]+offset,wrist[:3,:3],amount
        opened,strength = release(anchors,h,hands[h],1.-.24*_smooth(dt/.062),contact_diameter(prop,j,lead))
        fingers.update(_fingers(anchors,posed,opened,amount*strength))
    return fingers
