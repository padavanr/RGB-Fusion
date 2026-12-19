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


def arc_poses(start, points, floor, arc):
    """Sample an animation path, not a ballistic solve; hold the exact last pose."""
    endpoint = start[:3,3] + np.array([arc['x_cm']*.01,0.,arc['z_cm']*.01])
    endpoint[1] = floor-np.min(points@start[1,:3])
    poses = [start]
    for i in range(1,arc['frames']+1):
        u = i/arc['frames']
        pose = start.copy()
        pose[:3,3] += (endpoint-start[:3,3])*u
        pose[1,3] += arc['rise_cm']*.01*4.*u*(1.-u)
        poses.append(pose)
    return poses


def _ball_floor(anchors,source,frame,fps,fallback):
    """The pose at release may be airborne. Sample the preceding support."""
    from .foot_lock import _soles
    folder=anchors.get('folder')
    if folder is None:
        return fallback
    try:
        # Use the actual target rig soles; a toe joint is not the ground.
        start=max(0,frame-max(6,round(.75*fps)))
        points=_soles(folder,source[start:frame+1],anchors)
    except (OSError,ValueError,KeyError):
        return fallback
    if not points:
        return fallback
    heights=np.min(np.stack([v[:,1] for part in points.values() for v in part]),axis=0)
    if not np.isfinite(heights).all():
        return fallback
    level=float(np.quantile(heights,.16))
    # For typical already-grounded takes, centroids sit just above the actual sole.
    return 0. if -.026<=level<=.055 else (level if np.ptp(heights)>.035 else fallback)


def prepare(anchors,profile):
    from .animation_layers import preview_frame
    from .contact_lock import frames_for
    from .prop_mesh import display_geometry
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
        held = None
        if prop.get('physical_release'):
            from .prop_motion import mode
            grip = mode(prop,frame)
            first = frame
            while first>max(0,frame-max(2,round(.13*fps))) and mode(prop,first-1)==grip:
                first-=1
            held = [sample(f)[0] for f in range(first,frame)]+[start]
    finally:
        del frames
    dt = max(1,frame-prev)/fps
    if 'reload' in prop and 'pickup' not in prop['reload']:
        from .magazine import body
        vertices = body(prop)[0].astype(float)
    else:
        vertices = display_geometry(prop)[0].astype(float)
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
    if held is not None:
        from .prop_body import character_track
        from .prop_floor import release_velocity,ball_release_velocity,ball_radius,simulate
        from .prop_motion import timing
        source = frames_for(anchors)
        sphere = ball_radius(local) if 'custom' in prop else None
        try:
            if sphere is not None:
                floor=_ball_floor(anchors,source,frame,fps,floor)
            body = character_track(anchors,profile,source,frame,pose,fps)
        finally:
            del source
        velocity,spin=(ball_release_velocity if sphere is not None else release_velocity)(held,pivot,fps)
        active = timing(anchors,prop,fps)[frame,:2]>.01
        grace = np.flatnonzero(active)+1
        poses=simulate(start,vertices,floor,velocity,spin,fps,anchors['frames']-frame,
                       body=body,faces=display_geometry(prop)[1],grace=grace,sphere=sphere)
        anchors['_fall'] = prop,profile,poses,pose
        return
    if 'throw_arc' in prop:
        anchors['_fall'] = prop,profile,arc_poses(start,vertices,floor,prop['throw_arc']),pose
        return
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


def release_blend(anchors, profile, frame, goals):
    """Blend from the last local grip correction, not from the falling mesh."""
    from .animation_layers import preview_frame
    from .contact_lock import frames_for
    from .easy import FINGERS
    from .full_body_ik import _basis, _quat, _weighted_turn
    from .prop_motion import HANDS, _smooth, timing
    prop = profile['prop']
    drop = prop['drop_frame']
    fps = profile.get('contacts', {}).get('fps', 30.)
    # About 1/5 second, and identical at ordinary video frame rates in time.
    duration = max(3, round(.20*fps))
    elapsed = frame-drop
    if not 0 < elapsed < duration:
        return {}
    fall = anchors.get('_fall')
    if fall is None or fall[0] is not prop or fall[1] is not profile:
        return {}
    cached = anchors.get('_release_blend')
    if cached is None or cached[0] is not fall:
        neutral = {k:v for k,v in profile.items() if k != 'prop'}
        ref = {k:v for k,v in anchors.items() if not k.startswith('_')}
        source = frames_for(ref)
        free = preview_frame(source[drop], drop, ref, neutral)
        bind = anchors['bind']
        free, held = free[:len(bind)] @ bind, fall[3][:len(bind)] @ bind
        roles, parents = anchors['roles'], anchors['parents']
        weights = timing(anchors, prop, fps)[drop, :2]
        offsets = {}
        for hand, weight in zip(HANDS, weights):
            if weight <= .01:
                continue
            side = hand[:-4]
            names = [side+'Arm', side+'ForeArm', hand]
            names.extend(r for r in FINGERS if r.startswith(side))
            for role in names:
                if role not in roles:
                    continue
                i = roles[role]
                j = parents[i]
                u, v = free[i, :3, :3], held[i, :3, :3]
                if j >= 0:
                    u = np.linalg.solve(free[j, :3, :3], u)
                    v = np.linalg.solve(held[j, :3, :3], v)
                turn = _basis(u).T @ _basis(v)
                if np.max(np.abs(turn-np.eye(3))) > 1e-6:
                    offsets[role] = hand, turn
        cached = anchors['_release_blend'] = fall, offsets
    weight = 1.-_smooth(elapsed/duration)
    return {role: _quat(_weighted_turn(np.eye(3), turn, weight))
            for role, (hand, turn) in cached[1].items() if hand not in goals}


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
