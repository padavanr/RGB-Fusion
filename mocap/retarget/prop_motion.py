"""One rigid prop controlled by one or both hands, in Y-up metres.

Runs in the editor and Blender. Every sample is independent so seeking and
offline baking evaluate the same handoff, even when scrubbing backwards.
"""
from bisect import bisect_right
import numpy as np

from .full_body_ik import Approach, _basis, _quat, _turn, _unit, _weighted_turn, _swing
from .layer_weight import weighted_layers, weight_at

HANDS = ('LeftHand','RightHand')
MODES = ('right','left','both_right','both_left')
FIREARMS = ('rifle','pistol')
KINDS = ('sword','staff','hammer','torch')+FIREARMS
MOTIONS = ('follow','guard','strike','thrust','video')
I = np.eye(3)


def validate(prop, n):
    def number(x, lo, hi):
        return type(x) in (float,int) and lo<=x<=hi

    if (not isinstance(prop,dict) or prop.get('kind') not in KINDS or prop.get('motion') not in MOTIONS
            or not number(prop.get('diameter_mm'),12.,70.) or not number(prop.get('spacing_cm'),0.,38.)
            or not number(prop.get('length_cm'),10. if 'custom' in prop else 16.,300.)
            or type(prop.get('stance',False)) is not bool or type(prop.get('restore_grip',False)) is not bool
            or type(prop.get('stabilize',True)) is not bool
            or type(prop.get('surface_fit',False)) is not bool
            or type(prop.get('resting',False)) is not bool
            or (prop.get('resting') and 'drop_frame' not in prop)
            or not isinstance(prop.get('keys'),list) or not 1<=len(prop['keys'])<=n):
        raise ValueError('Invalid prop settings.')
    kind, length, spacing = prop['kind'], prop['length_cm'], prop['spacing_cm']
    if kind in FIREARMS:
        if (not 24. <= prop['diameter_mm'] <= 46. or prop['motion'] in ('strike','thrust')
                or type(prop.get('shoulder', True)) is not bool
                or (kind=='rifle' and not (78. <= length <= 125. and 22. <= spacing <= 38.))
                or (kind=='pistol' and (not 16. <= length <= 32. or spacing != 0.))):
            raise ValueError('Invalid firearm prop dimensions or motion.')
    elif spacing < 10. or (length < spacing+28. and not ('custom' in prop and spacing==10.)):
        raise ValueError('Invalid prop dimensions.')
    if prop['motion']=='video' or 'track' in prop:
        from .prop_observation import validate_track
        validate_track(prop.get('track'), n)
    if 'edge_hold' in prop and (type(prop['edge_hold']) is not int or not 0<=prop['edge_hold']<n
            or prop['motion']!='video'):
        raise ValueError('Invalid terminal prop reference.')
    if 'custom' in prop:
        from .prop_custom import validate as validate_mesh
        validate_mesh(prop['custom'])
    if 'drop_frame' in prop and (type(prop['drop_frame']) is not int or not 0<=prop['drop_frame']<n-1):
        raise ValueError('Invalid prop release frame.')
    if 'manual_release' in prop and (prop['manual_release'] is not True or 'drop_frame' not in prop
            or {'settle','joint_sockets','bow'}.intersection(prop)):
        raise ValueError('Invalid manual prop release.')
    if 'physical_release' in prop and (prop['physical_release'] is not True
            or not physical_release_available(prop) or not prop.get('manual_release')
            or prop.get('resting') or 'throw_arc' in prop):
        raise ValueError('Invalid automatic prop release.')
    if 'throw_arc' in prop:
        arc = prop['throw_arc']
        if (not throw_arc_available(prop) or not prop.get('manual_release') or prop.get('resting')
                or not isinstance(arc,dict) or set(arc)!={'x_cm','z_cm','rise_cm','frames'}
                or not number(arc['x_cm'],-500.,500.) or not number(arc['z_cm'],-500.,500.)
                or not number(arc['rise_cm'],0.,250.) or type(arc['frames']) is not int
                or not 2<=arc['frames']<=120 or prop['drop_frame']+arc['frames']>=n):
            raise ValueError('The throw arc must finish inside the clip.')
    if 'settle' in prop:
        event = prop['settle']
        if (not prop.get('resting') or kind!='rifle' or prop['motion']!='video'
                or not isinstance(event,dict) or set(event)!={'start','down','hands'}
                or type(event['start']) is not int or not 0<=event['start']<prop['drop_frame']
                or not isinstance(event['down'],list) or len(event['down'])!=prop['drop_frame']-event['start']+1
                or not all(number(v,0.,1.5) for v in event['down'])
                or not isinstance(event['hands'],list) or len(event['hands'])!=2
                or not all(type(v) is int and event['start']<=v<=prop['drop_frame'] for v in event['hands'])
                or max(event['hands'])!=prop['drop_frame']):
            raise ValueError('Invalid set-down motion.')
    if 'stock_contact' in prop:
        weights = prop['stock_contact']
        if (kind!='rifle' or not isinstance(weights,list) or len(weights)!=n
                or not all(number(v,0.,1.) for v in weights)):
            raise ValueError('Invalid stock contact track.')
    grips = prop.get('grips',{})
    if not isinstance(grips,dict) or not set(grips).issubset({'left','right'}):
        raise ValueError('Invalid grip adjustments.')
    adjustments = dict(grips)
    if 'carry' in prop:
        adjustments['carry'] = prop['carry']
    if 'placement' in prop:
        adjustments['placement'] = prop['placement']
    for key,placement in adjustments.items():
        fields = {'angles','offset_cm'}
        if key=='placement':
            fields.add('scale')
        if (not isinstance(placement,dict) or set(placement)!=fields
                or not number(placement.get('scale',1.),.01,100.)):
            raise ValueError('Invalid prop placement.')
        for field,limit in [('angles',180.),('offset_cm',500. if key=='placement' else 150.)]:
            v = placement[field]
            if not isinstance(v,list) or len(v)!=3 or not all(number(x,-limit,limit) for x in v):
                raise ValueError('Invalid grip transform.')
    for field,limit in [('angles',180.),('offset_cm',100.)]:
        v = prop.get(field)
        if not isinstance(v,list) or len(v)!=3 or not all(number(x,-limit,limit) for x in v):
            raise ValueError('Invalid prop transform.')
    if 'model_angles' in prop:
        angles = prop['model_angles']
        if (not model_rotation_available(prop) or not isinstance(angles,list)
                or len(angles)!=3 or not all(number(x,-180.,180.) for x in angles)):
            raise ValueError('Invalid independent model rotation.')
    previous = -1
    for key in prop['keys']:
        if (not isinstance(key,list) or len(key)!=2 or type(key[0]) is not int
                or not previous<key[0]<n or key[1] not in MODES):
            raise ValueError('Invalid prop handoff.')
        previous = key[0]
    if prop['keys'][0][0]!=0:
        raise ValueError('The first grip must start on frame one.')
    if 'joint_sockets' in prop:
        from .native_prop import validate_sockets
        validate_sockets(prop)
    if 'reload' in prop:
        from .magazine import validate as validate_reload
        validate_reload(prop,n)
    if 'bow' in prop:
        from .bow import validate as validate_bow
        validate_bow(prop,n)
    if 'grip_solver' in prop and (type(prop['grip_solver']) is not int or prop['grip_solver'] not in (2,3)):
        raise ValueError('Unknown prop grip solver.')
    if 'reverse_grip' in prop:
        from .blade_grip import short_blade
        if type(prop['reverse_grip']) is not bool or not short_blade(prop):
            raise ValueError('Invalid short blade grip.')
    if 'rigid_bow' in prop and (prop['rigid_bow'] is not True or 'bow' in prop or 'custom' not in prop
            or kind!='staff' or prop['motion']!='follow' or 'track' in prop
            or len(prop['keys'])!=1 or prop['keys'][0][1] not in ('left','right')):
        raise ValueError('A rigid bow needs a single grip hand.')
    return prop


def physical_release_available(prop):
    """Only separately attached, rigid animation meshes; no articulated or tracked item."""
    return bool(prop and prop.get('kind') in KINDS and prop.get('motion')=='follow'
                and not {'track','bow','joint_sockets','reload','settle'}.intersection(prop))


def throw_arc_available(prop):
    """Release simulation on a separately attached non-weapon prop."""
    return bool(prop and prop.get('kind')=='torch' and prop.get('motion')=='follow'
                and not {'track','bow','joint_sockets','reload','settle'}.intersection(prop))


def model_rotation_available(prop):
    """Legacy articulated items use several independent mesh frames."""
    return bool(prop and not {'bow','reload','joint_sockets'}.intersection(prop))


def active_keys(prop):
    """Keep later grip keys for undo, but never let them influence an explicit release."""
    keys = prop['keys']
    if prop.get('manual_release'):
        return keys[:bisect_right(keys,prop['drop_frame'],key=lambda row:row[0])]
    return keys


def mode(prop, frame):
    keys = active_keys(prop)
    return keys[bisect_right(keys,frame,key=lambda row:row[0])-1][1]


def _smooth(t):
    x = max(0.,min(float(t),1.))
    return x*x*(3.-2.*x)


def _basic_hands(anchors, prop, lead=None):
    diameter = prop['diameter_mm']
    cache = anchors.get('_prop_hands')
    if cache is None or cache[0]!=diameter:
        from .prop_hands import prepare
        cache = (diameter,prepare(anchors,diameter))
        anchors['_prop_hands'] = cache
    if prop.get('kind') == 'pistol':
        if lead is None:
            lead = int(prop['keys'][0][1].endswith('right'))
        from .prop_hands import prepare
        diameter = min(70., diameter+35.)
        support = anchors.get('_prop_support')
        if support is None or support[0]!=diameter:
            support = (diameter,prepare(anchors,diameter))
            anchors['_prop_support'] = support
        h = HANDS[1-lead]
        return {**cache[1], h:support[1][h]}
    return cache[1]


def _hands(anchors, prop, lead=None):
    if not prop.get('surface_fit') or 'custom' not in prop:
        return _basic_hands(anchors,prop,lead)
    from .prop_hands import prepare
    from .prop_surface import fit
    if lead is None:
        lead = int(prop['keys'][0][1].endswith('right'))
    # A rigid move does not change the local contact. Keep a bounded set
    # per character, including both sockets across handoffs and undo.
    cache = anchors.setdefault('_surface_hands',{})
    placement = prop.get('placement')
    model = (prop['custom']['data'],prop['kind'],prop['length_cm'],prop['spacing_cm'],
             placement['scale'] if placement else 1.)
    result = {}
    for j,h in enumerate(HANDS):
        local,d = grip_contact(prop,j,lead)
        relative = local.copy()
        if placement:
            # Rigidly transforming a model and its sockets together leaves
            # the finger contacts unchanged. Key by the relative pose.
            inverse = _rotation(placement['angles']).T
            relative[:3,3] -= np.asarray(placement['offset_cm'])*.01
            relative[:3] = inverse @ relative[:3]
        key = (model,j,lead,round(d,5),tuple(np.round(relative.ravel(),8)))
        if anchors.get('_quick_grip') and key not in cache:
            # Follow the wrist immediately, keep the last finger solution
            # only during pointer motion. A settled fit is never approximated.
            nearby = [k for k in cache if k[1:3]==(j,lead) and k[0][0]==model[0]]
            reused = cache[min(nearby,key=lambda k:abs(d-k[3]))][1] if nearby else None
            result[h] = prepare(anchors,d,only=h,reuse=reused)[h]
            continue
        if key not in cache:
            pair = prepare(anchors,d,only=h)[h]
            if j==lead or prop['kind']!='pistol':
                pair = fit(anchors,h,pair,prop,local,d)
            if len(cache)>=12:
                del cache[next(iter(cache))]
            cache[key] = pair
        result[h] = cache[key]
    return result


def timing(anchors, prop, fps):
    cache = anchors.get('_prop_timing')
    if cache is not None and cache[0] is prop and cache[1]==fps:
        return cache[2]
    n = anchors['frames']
    timing = np.zeros((n,3))
    keys = active_keys(prop)
    fade = max(2,round(.24*fps))
    for j,(start,which) in enumerate(keys):
        end = keys[j+1][0] if j+1<len(keys) else n
        i = int(which.endswith('right'))
        timing[start:end,2] = i
        timing[start:end,i] = 1.
        if which.startswith('both'):
            timing[start:end,1-i] = 1.
    # A receiving hand arrives before the outgoing hand releases.
    for j in (0,1):
        for a,b in np.flatnonzero(np.diff(np.r_[False,timing[:,j]==0.,False])).reshape(-1,2):
            width = max(1,min(fade,(b-a+1)//2 if a and b<n else b-a))
            alpha = np.arange(width)/width
            ramp = alpha*alpha*(3.-2.*alpha)
            if a:
                timing[a:a+width,j] = ramp[::-1]
            if b<n:
                timing[b-width:b,j] = ramp
    if 'settle' in prop:
        for hand,leave in enumerate(prop['settle']['hands']):
            if leave<prop['drop_frame']:
                width = max(2,round(.12*fps))
                fraction = np.minimum(1.,np.arange(1,n-leave)/width)
                timing[leave+1:,hand] *= 1.-fraction**2*(3.-2.*fraction)
    if 'drop_frame' in prop:
        timing[prop['drop_frame']+1:,:2] = 0.
    anchors['_prop_timing'] = (prop,fps,timing)
    return timing


def _slot(prop,j):
    if 'bow' in prop or prop.get('rigid_bow'):
        return 0.
    first = int(prop['keys'][0][1].endswith('right'))
    return (1. if j==first else -1.)*prop['spacing_cm']*.005


def _grasp(prop,j):
    if prop.get('rigid_bow'):
        from .bow import grasp_rotation
        return grasp_rotation(prop,j)
    # Both forearms point towards the grip, with the palms facing one another.
    socket = _turn(I[1]*(-.38 if j==0 else .38))
    if prop.get('reverse_grip'):
        # Turn the mesh end for end around the hand, not the wrist through 180°.
        return np.diag([-1.,-1.,1.]) @ socket
    return socket


def _nominal(prop, j, lead):
    """Local transform of the palm socket. Y points toward the thumb."""
    m = np.eye(4)
    if prop['kind'] not in FIREARMS:
        m[:3,:3] = _grasp(prop,j)
        m[1,3] = _slot(prop,j)
    elif j == lead:
        m[:3,:3] = _turn(I[1]*(.08 if j else -.08))
        m[1,3] = -.020
    elif prop['kind']=='rifle':
        side = 1.-2.*j
        m[:3,:3] = [[0.,0.,-side],[-side,0.,0.],[0.,1.,0.]]
        m[:3,3] = [0.,.065,.01*prop['spacing_cm']]
    else:
        side = 1.-2.*j
        m[:3,:3] = _turn(I[1]*np.deg2rad(-25.*side))
        t = min(1.,abs(prop['diameter_mm']-32.)/8.)
        m[:3,3] = [side*(.026+.006*t),-.038-.003*t,.015+.006*t]
    return m


def grip_contact(prop,j,lead,*,base=False):
    """Palm frame and actual diameter. Manual edits start at the fitted grip."""
    native = prop.get('joint_sockets')
    m = np.array(native.get(HANDS[j],np.eye(4)),dtype=float) if native else _nominal(prop,j,lead)
    d = prop['diameter_mm']
    surface = prop.get('surface_fit') and 'custom' in prop
    if surface:
        from .prop_snap import snap
        p = prop.get('placement')
        if p:
            r = _rotation(p['angles'])
            m[:3,3] = p['scale']*(r @ m[:3,3])+np.array(p['offset_cm'])*.01
            m[:3,:3] = r @ m[:3,:3]
        fitted,size = snap(prop,j,lead,m)
        # A continuous curved bow may be mistaken for a long straight grip.
        # Preserve its measured cross section if the fit leaves the handle.
        if (('bow' not in prop and not prop.get('rigid_bow'))
                or np.linalg.norm(fitted[:3,3]-m[:3,3])<=d*.0005* (p['scale'] if p else 1.)):
            m,d = fitted,size
        elif p:
            d = float(np.clip(d*p['scale'],12.,70.))
    correction = None if base else prop.get('grips',{}).get('right' if j else 'left')
    if correction:
        m[:3,3] += np.asarray(correction['offset_cm'])*.01
        m[:3,:3] = _rotation(correction['angles']) @ m[:3,:3]
        if surface and (any(correction['offset_cm']) or any(correction['angles'])):
            m,d = snap(prop,j,lead,m,manual=True)
    return m,d


def contact_diameter(prop,j,lead):
    return grip_contact(prop,j,lead)[1]


def socket_frame(prop,j,lead):
    return grip_contact(prop,j,lead)[0]


def butt(prop):
    return np.array([0., .070, -.003*prop['length_cm']])


def shoulder_point(arms, chest, lead, forward=None, support=1.):
    # Offset from the upper-arm joint onto the front surface of the shoulder.
    width = np.clip(np.linalg.norm(arms[0]-arms[1]),.18,.62)
    depth = .285
    if forward is not None:
        # A downward tilt brings the lower rim of the butt plate closer to
        # the chest. Allow for that rim without sliding along the shoulder.
        # Leave slightly more room for the raised edge when the supporting
        # hand lets go and the leading wrist alone controls the inclination.
        depth += np.clip(-.13*(chest[:,1] @ forward)-.010,-.012+.004*(1.-support**2),.020)
    return arms[lead]+chest @ np.array([(.075 if lead else -.075)*width, -.04*width, depth*width])


def transform(pose, frame, anchors, prop):
    """Recover the item from the solved leading palm, including after IK limits."""
    if frame>prop.get('drop_frame',frame):
        from .prop_drop import falling
        return falling(anchors,prop,frame)
    control = anchors.get('_prop_control')
    if control and control[0] is prop and control[1]==frame:
        return control[2].copy()
    j = int(mode(prop,frame).endswith('right'))
    hand = HANDS[j]
    socket,_ = _hands(anchors,prop,j)[hand]
    world = pose[anchors['roles'][hand]] @ socket
    local = socket_frame(prop,j,j)
    world[:3,:3] = _basis(world[:3,:3]) @ local[:3,:3].T
    world[:3,3] -= world[:3,:3] @ local[:3,3]
    return world


def _path(prop,t):
    # Chest-local centre in units of arm length and orientation in degrees.
    guard = [0.,-.35,.85, 24.,0.,-6.]
    if prop['motion']=='strike':
        marks = [0.,.26,.39,.61,.74,1.]
        points = [guard,[-.27,.10,.84,-18.,-7.,14.],[-.22,.17,.84,-22.,-5.,11.],
                  [.04,-.33,1.08,59.,11.,-13.],[.08,-.53,.88,82.,13.,-16.],guard]
    elif prop['motion']=='thrust':
        marks = [0.,.32,.56,.67,1.]
        points = [guard,[-.28,-.38,.86,71.,5.,12.],[.02,-.16,1.22,88.,0.,0.],
                  [0.,-.19,1.13,87.,0.,0.],guard]
    else:
        return np.asarray(guard)
    i = min(len(marks)-2,bisect_right(marks,t)-1)
    u = (t-marks[i])/(marks[i+1]-marks[i])
    p,q = np.array(points[i]),np.array(points[i+1])
    v = (q-np.array(points[i-1]))/(marks[i+1]-marks[i-1]) if i else 0.
    w = (np.array(points[i+2])-p)/(marks[i+2]-marks[i]) if i+2<len(marks) else 0.
    return p+(q-p)*_smooth(u)+(marks[i+1]-marks[i])*u*(1-u)*((1-u)*v-u*w)


def _rotation(angles):
    x,y,z = np.deg2rad(angles)
    return _turn(I[2]*z) @ _turn(I[1]*y) @ _turn(I[0]*x)


def _fingers(anchors,pose,rotations,amount):
    if amount<=0. or not rotations:
        return {}
    from .animation_layers import _mul
    names = list(rotations)
    ids = np.array([anchors['roles'][name] for name in names])
    parents = np.asarray(anchors['parents'])[ids]
    bind = _basis(anchors['bind'][ids,:3,:3])
    relative = _basis(pose[parents,:3,:3]).transpose(0,2,1) @ _basis(pose[ids,:3,:3])
    current = bind.transpose(0,2,1) @ relative @ bind
    result = {}
    for name,m in zip(names,current):
        delta = _mul(_quat(m.T),rotations[name])
        if delta[0]<0.:
            delta = -delta
        delta = delta*amount
        delta[0] += 1.-amount
        result[name] = delta/max(1.e-10,np.linalg.norm(delta))
    return result


def stance(posed, frame, anchors, prop):
    """Optional counter-rotation and weight transfer for a pose created without video."""
    if not prop.get('stance') or prop['motion'] in ('follow','video') or frame>prop.get('drop_frame',frame):
        return {}
    t = frame/max(1,anchors['frames']-1)
    sample = _path(prop,t)
    sign = -1. if prop['keys'][0][1].endswith('left') else 1.
    windup = sign*sample[0]
    lean = np.clip((sample[2]-.7)*.4,-.14,.18)
    roles = anchors['roles']
    bind = anchors['bind']
    hip = roles['Hips']
    scale = np.linalg.norm(bind[hip,:3,3]-bind[roles['Neck'],:3,3])
    basis = _basis(posed[hip,:3,:3])
    result = {'Root':basis @ np.array([.15*windup,-.09-.1*abs(windup),.24*lean])*scale}
    for role,rot in [('Hips',[.06+.45*lean,.38*windup,0.]),
                     ('Spine',[.05+.45*lean,.4*windup,-.18*windup]),
                     ('Spine1',[.035,.33*windup,-.07*windup]),
                     ('Neck',[-.08-.52*lean,-.58*windup,.14*windup])]:
        i = roles[role]
        local = basis.T @ _basis((posed[i]@bind[i])[:3,:3])
        result[role] = _quat(local.T @ _turn(np.asarray(rot)) @ local)
    return result


def _pivot(radial, shoulder, length):
    """Closest direction inside the support arm's reach cone about the butt."""
    if np.linalg.norm(radial-shoulder) <= length:
        return I
    r,d = np.linalg.norm(radial),np.linalg.norm(shoulder)
    if min(r,d)<1.e-7:
        return I
    axis = shoulder/d
    v = radial/r
    cos = np.clip((r*r+d*d-length*length)/(2.*r*d),-1.,1.)
    tangent = _unit(v-axis*(axis@v),I[2])
    return _swing(v,axis*cos+tangent*np.sqrt(1.-cos*cos))


def _firearm(prop,frame,sockets,arms,chest,lengths,lead,weights,direction):
    rifle = prop['kind']=='rifle'
    center = sockets[lead][:3,3].copy()
    contact = 0.
    if rifle:
        if 'stock_contact' in prop:
            contact = prop['stock_contact'][frame]
        elif 'shoulder' in prop or prop['motion']=='guard':
            contact = float(prop.get('shoulder',True))
        else:
            # For an imported item without image observations, follow the
            # captured hand down as it moves away from shoulder height.
            low = (arms[lead]-center)@chest[:,1]/max(.1,lengths[lead])
            contact = 1.-_smooth((low-.27)/.43)
    stock = shoulder_point(arms,chest,lead) if contact else None
    if prop['motion']=='guard':
        forward = _unit(chest[:,2]-.1*chest[:,1],I[2])
        center = arms.mean(0)+chest @ np.array([0.,-.19,.99])*lengths.mean()
    else:
        forward = _unit(sockets[lead][:3,2],chest[:,2])
        if rifle:
            front = sockets[1-lead][:3,3]
            ray = front-center-.065*chest[:,1]
            if stock is not None:
                ray = contact*(front-stock)+(1.-contact)*ray
            gain = .78*weights[1-lead]*_smooth((np.linalg.norm(ray)-.09)/.14)
            forward = _unit((1.-gain)*forward+gain*_unit(ray,forward),forward)
    right = _unit(np.cross(chest[:,1]+I[1],forward),chest[:,0])
    basis = np.column_stack((right,np.cross(forward,right),forward))
    if prop['motion']=='video':
        from .prop_observation import adjust
        basis,shift = adjust(prop,frame,basis,2)
        center += shift
    basis = basis @ direction
    pivot = _nominal(prop,lead,lead) if prop.get('surface_fit') else socket_frame(prop,lead,lead)
    center -= basis @ pivot[:3,3]
    if stock is not None:
        target = shoulder_point(arms,chest,lead,basis[:,2],weights[1-lead])
        center = contact*(target-basis @ butt(prop))+(1.-contact)*center
        stock = center+basis @ butt(prop)
    return basis,center,stock,contact


def _staff_axis(prop, palms, basis, center, weight):
    """Aim the signed grip span, keeping the captured roll and fixed slots."""
    # Slot order belongs to the prop, not to the current leader. Reversing
    # the lead or crossing a right angle must not swap the two ends.
    first = int(prop['keys'][0][1].endswith('right'))
    ray = palms[first]-palms[1-first]
    distance = np.linalg.norm(ray)
    # Very close or coincident palms give an unreliable direction.
    gain = weight*_smooth((distance-.04)/.06)
    if not gain:
        return basis,center
    axis = ray/distance
    swing = _swing(basis[:,1],axis)
    turn = _weighted_turn(I,swing,gain) if gain<1. else swing
    # At reversal the shortest arc changes sides. Route through a fixed
    # palm-local half turn there, including during a partial handoff.
    reverse = _smooth((-.86-basis[:,1]@axis)/.12)
    if reverse:
        near = _swing(-basis[:,1],axis)
        pole = _weighted_turn(I,near,gain) @ _turn(basis[:,0]*(np.pi*gain))
        # Two solutions can differ by exactly half a roll. Use the same
        # hemisphere on adjacent samples instead of a roundoff-dependent sign.
        side = 1. if axis @ basis[:,0]>=0. else -1.
        reference = _turn(axis*(side*.5*np.pi))
        turn = _weighted_turn(turn,Approach(pole,reference),reverse) @ turn
    middle = .5*(palms[0]+palms[1])
    return turn @ basis,center+gain*(middle-center)


def constrain(posed, frame, anchors, profile, goals, *, probe=False, pivot_edits=(), source_pose=None,
              respect_manual=True):
    prop = profile['prop']
    if not probe:
        anchors.pop('_pivot_limit',None)
        prior=anchors.get('_prop_control')
        if prior and prior[0] is prop and prior[1]==frame:
            anchors.pop('_prop_control',None)
    if 'reload' in prop and not probe:
        anchors['_magazine_profile'] = profile
    if frame>prop.get('drop_frame',frame):
        if prop.get('manual_release'):
            from .prop_drop import prepare
            prepare(anchors,profile)
            return {}  # Both hands and all their finger channels are free.
        from .prop_drop import let_go
        return let_go(posed,frame,anchors,profile,goals)
    roles,bind = anchors['roles'],anchors['bind']
    fps = profile.get('contacts',{}).get('fps',30.)
    row = timing(anchors,prop,fps)[frame]
    weights = row[:2].copy()
    lead = int(row[2])
    from .contact_lock import released
    free = {h for h in HANDS if respect_manual and not probe and
            released(profile.get('contacts'), h, frame)}
    free_goals = {h: goals[h] for h in free if h in goals}
    control = None
    if HANDS[lead] in free and source_pose is not None:
        # Keep the captured prop path independent of edits to its released
        # lead hand. Re-evaluate the ordinary grip on the unedited take.
        from .animation_layers import _pose
        from .full_body_ik import solve
        baseline_goals = {}
        baseline = constrain(source_pose, frame, anchors, profile, baseline_goals, respect_manual=False)
        if baseline_goals:
            baseline.update(solve(source_pose, anchors, baseline_goals, frame))
        control = transform(_pose(source_pose, frame, anchors, baseline), frame, anchors, prop)
    for j,h in enumerate(HANDS):
        if h in free:
            weights[j] = 0.
    source = _basic_hands(anchors,prop,lead)
    hands = source if probe else _hands(anchors,prop,lead)
    world = posed[:len(bind)] @ bind

    def point(name):
        return world[roles[name],:3,3]

    arms = np.array([point(s+'Arm') for s in ('Left','Right')])
    lengths = np.array([sum(np.linalg.norm(point(s+a)-point(s+b)) for a,b in
                            [('Arm','ForeArm'),('ForeArm','Hand')]) for s in ('Left','Right')])
    up = _unit(point('Neck')-point('Hips'),I[1])
    forward = _unit(np.cross(arms[0]-arms[1],up),I[2])
    chest = np.column_stack((np.cross(up,forward),up,forward))
    direction = _rotation(prop['angles'])
    stock = None
    staff = False
    long_sword = (prop['kind']=='sword' and prop['length_cm']>50. and 'custom' in prop
                  and prop.get('grip_solver') in (2,3) and prop['motion']=='follow' and 'track' not in prop)
    if prop['kind'] in FIREARMS:
        sockets = [posed[roles[h]] @ source[h][0] for h in HANDS]
        for j,h in enumerate(HANDS):
            if h in goals:
                sockets[j][:3,3] += (goals[h][0]-point(h))*goals[h][2]
        basis,center,stock,contact = _firearm(prop,frame,sockets,arms,chest,lengths,lead,weights,direction)
    elif 'bow' in prop or prop.get('rigid_bow'):
        from . import bow
        sockets = [posed[roles[h]] @ source[h][0] for h in HANDS]
        for j,h in enumerate(HANDS):
            if h in goals:
                sockets[j][:3,3] += (goals[h][0]-point(h))*goals[h][2]
        if prop.get('rigid_bow'):
            basis,center = bow.rigid_aim(posed,frame,anchors,prop,sockets,arms,lead,direction,fps)
        else:
            basis,center = bow.aim(posed,frame,anchors,prop,sockets,arms,lead,direction)
    elif prop['motion'] in ('follow','video'):
        # Interpolate source palm frames over the transfer, using a fixed world
        # clock and the underlying animation, never the last displayed frame.
        sockets = [posed[roles[h]] @ source[h][0] for h in HANDS]
        if 'joint_sockets' in prop:
            local = [grip_contact(prop,j,lead,base=True)[0] for j in (0,1)]
            bases = [_basis(s[:3,:3]) @ l[:3,:3].T for s,l in zip(sockets,local)]
            centers = [s[:3,3]-r @ l[:3,3] for s,r,l in zip(sockets,bases,local)]
        else:
            bases = [_basis(s[:3,:3]) @ _grasp(prop,j).T for j,s in enumerate(sockets)]
            centers = [s[:3,3]-bases[j][:,1]*_slot(prop,j) for j,s in enumerate(sockets)]
        for j,h in enumerate(HANDS):
            if h in goals:
                correction = (goals[h][0]-point(h))*goals[h][2]
                centers[j] += correction
                if long_sword:
                    sockets[j][:3,3] += correction
        alpha = float(lead)
        width = max(1,round(.17*fps))
        keys = active_keys(prop)
        k = bisect_right(keys,frame,key=lambda key:key[0])-1
        for index in (k,k+1):
            if not 0<index<len(keys):
                continue
            edge,state = keys[index]
            start = keys[index-1][0]
            stop = keys[index+1][0] if index+1<len(keys) else anchors['frames']
            r = min(width,(edge-start)*.5,(stop-edge)*.5)
            if abs(frame-edge)<=r:
                u = _smooth(.5+.5*(frame-edge)/r)
                old = int(keys[index-1][1].endswith('right'))
                alpha = old+(int(state.endswith('right'))-old)*u
        basis = _weighted_turn(bases[0],bases[1],alpha) @ bases[0]
        center = centers[0]+alpha*(centers[1]-centers[0])
        if (prop['kind']=='staff' and 'custom' in prop and prop['motion']=='follow'
                and 'track' not in prop):
            palms = [centers[j]+bases[j][:,1]*_slot(prop,j) for j in (0,1)]
            fitted = None
            if prop.get('grip_solver') in (2,3) and prop.get('stabilize',True) and 'folder' in anchors:
                from .staff_grip import aim
                fitted = aim(anchors,prop,frame,fps,source,palms,bases,center,lead,weights[1-lead])
            if fitted is not None:
                basis,center = fitted
                staff = True
            elif weights[1-lead]>0.:
                basis,center = _staff_axis(prop,palms,basis,center,weights[1-lead])
        if long_sword:
            from .sword_grip import aim
            basis,center = aim(anchors,prop,sockets,arms,basis,center,weights,lead,
                               elbow=point(('Left','Right')[lead]+'ForeArm'))
        elif (prop.get('grip_solver')==3 and prop['kind']=='sword' and prop['length_cm']<=50.
              and 'custom' in prop and prop['motion']=='follow' and 'track' not in prop):
            from .blade_grip import aim
            basis,center = aim(anchors,prop,frame,fps,source,basis,center,weights,lead)
        basis = basis @ direction
        if prop['motion']=='video':
            from .prop_observation import adjust
            basis,shift = adjust(prop,frame,basis,1)
            center += shift
    else:
        sample = _path(prop,frame/max(1,anchors['frames']-1))
        if prop['kind']=='staff':
            # Keep the ferrule clear of the trunk on the recovery.
            sample[3] *= .79
            sample[0] *= .67
            sample[2] += .08
        if prop['keys'][0][1].endswith('left'):
            sample[[0,4,5]] *= -1.
        center = arms.mean(0)+chest @ sample[:3]*lengths.mean()
        basis = chest @ _rotation(sample[3:]) @ direction
    if probe:
        return basis,center
    if ((long_sword or (prop['motion']=='video' and prop['track'].get('automatic'))) and 'folder' in anchors
            and prop.get('stabilize',True) and not any(h in goals for h in HANDS)):
        from .prop_steady import stabilise
        basis,center = stabilise(anchors,profile,frame,fps,basis,center)
        if stock is not None and contact>=1.:
            stock = shoulder_point(arms,chest,lead,basis[:,2],weights[1-lead])
            center = stock-basis @ butt(prop)
        elif stock is not None:
            stock = center+basis @ butt(prop)
    if stock is not None:
        # Long fore-ends turn the butt across the shoulder as the support
        # arm reaches its limit. Move slightly inwards as well as forwards
        # to reduce the required pivot instead of lifting the butt off the chest.
        reach = .003*prop['length_cm']+.01*prop['spacing_cm']
        extension = np.clip(reach-1.08*lengths[1-lead],0.,.07)
        pad = (chest[:,2]*.10+chest[:,0]*(.14 if lead else -.14))*extension*contact
        center += pad
        stock += pad
    offset = chest @ np.asarray(prop['offset_cm'])*.01
    center += offset
    if stock is not None:
        stock += offset
    # Compute one reference trajectory. Editing an individual palm must
    # never turn the item about the butt or pull it along with that palm.
    def targets_for(pairs,base,orientation=None):
        b=basis if orientation is None else orientation
        targets = []
        for j,h in enumerate(HANDS):
            socket = pairs[h][0]
            local = grip_contact(prop,j,lead,base=base)[0]
            rot = b @ local[:3,:3] @ socket[:3,:3].T
            delta = rot @ (bind[roles[h],:3,3]-socket[:3,3])+b @ local[:3,3]
            targets.append((delta,rot @ bind[roles[h],:3,:3]))
        return targets

    separate = bool((prop.get('surface_fit') or 'joint_sockets' in prop) and prop.get('grips'))
    original = _hands(anchors,dict(prop,grips={}),lead) if separate else hands
    targets = targets_for(original,separate)
    if stock is not None:
        # Rotate about the butt to bring the front wrist within reach before
        # considering translation. This preserves stock contact on short arms.
        j = 1-lead
        if weights[j]:
            change = _pivot(center+targets[j][0]-stock,arms[j]-stock,lengths[j]*.994)
            if weights[j]*contact<1.:
                change = _weighted_turn(I,change,float(weights[j]*contact))
            center = stock+change @ (center-stock)
            basis = change @ basis
            targets = [(change@v,change@r) for v,r in targets]
    # Reach limiting translates the whole object. Clipping the two wrists
    # independently would separate the hands from the same rigid handle.
    for _ in range(6):
        moved = False
        for j,(delta,_) in enumerate(targets):
            if not weights[j]:
                continue
            reach = center+delta-arms[j]
            distance = np.linalg.norm(reach)
            if distance>lengths[j]*.995:
                limit = reach*(1.-lengths[j]*.995/max(distance,1.e-8))
                center -= limit*min(1.,weights[j]**2*1.5)
                moved = True
        if not moved:
            break
    carry = prop.get('carry')
    if carry:
        center += basis @ np.asarray(carry['offset_cm'])*.01
        basis = basis @ _rotation(carry['angles'])
    settling = False
    if 'settle' in prop and 'folder' in anchors:
        from .prop_drop import seated
        basis,center,settling = seated(anchors,profile,frame,fps,basis,center)
    if control is not None:
        basis, center = control[:3,:3].copy(), control[:3,3].copy()
    pivot_edit=False
    if pivot_edits:
        from .pivot_layers import prop_allowed, rigid_goals
        if prop_allowed(prop):
            basis0,center0=basis,center
            center,basis,amount=rigid_goals(center,basis,pivot_edits,posed,anchors,goals,
                                             lambda _p,r: targets_for(hands,False,r),
                                             arms,lengths,weights)
            anchors['_pivot_limit']=amount
            pivot_edit=amount>1.e-6 and (np.any(np.abs(center-center0)>1.e-12) or
                                        np.any(np.abs(basis-basis0)>1.e-12))
    if separate or carry or settling or pivot_edit or control is not None:
        targets = targets_for(hands,False)
    # Ejecting a magazine alone neither occupies a hand nor changes
    # the usual grip control when the arms approach their reach limits.
    replacing = 'pickup' in prop.get('reload',{})
    if separate or carry or replacing or settling or pivot_edit or control is not None or 'joint_sockets' in prop:
        # Keep the rigid control fixed even if the arm hits its IK limit.
        # Save only the current sample, never integrate from a previous pose.
        rigid = np.eye(4)
        rigid[:3,:3],rigid[:3,3] = basis,center
        anchors['_prop_control'] = prop,frame,rigid
        if replacing:
            from .magazine import new_transform
            anchors['_magazine_current'] = prop,frame,new_transform(posed,frame,anchors,prop,rigid)
    fingers = {}
    for j,h in enumerate(HANDS):
        if h in free:
            continue
        w = weights[j]
        delta,orientation = targets[j]
        rest = None
        automatic = (w<1. and h not in goals and
                     not any(l['keys'].get(h[:-4]+r) for l in weighted_layers(profile) if not l['mute'] and weight_at(l,frame)
                             for r in ('Arm','ForeArm','Hand','HandIK')))
        clearance = w
        if automatic and prop.get('stance') and prop['motion'] not in ('follow','video'):
            # A fresh clip starts in a T pose. Give the supporting arm a
            # relaxed counterpose, unless the animator already keyed it.
            side = 1.-2.*j
            p = arms[j]+chest @ np.array([side*.18,-.69,.46])*lengths[j]
            r = chest @ _turn(np.array([.32,0.,side*.24])) @ _grasp(prop,j)
            rest = p,r @ hands[h][0][:3,:3].T @ bind[roles[h],:3,:3]
        elif (automatic and j!=lead and w<.68 and (prop['kind']=='rifle' or
              (prop['kind']=='sword' and prop['motion']=='video'))):
            # A release key can disagree with a captured two-hand hold.
            # Guide the palm away from the handle while the fingers open.
            # Preserve distant wrists and deliberate arm edits.
            keys = active_keys(prop)
            k = bisect_right(keys,frame,key=lambda row:row[0])-1
            if any(mode.startswith('both') for _,mode in keys[max(0,k-1):k+2]):
                b = bind[roles[h]]
                rel = _basis(b[:3,:3]).T @ (hands[h][0][:3,3]-b[:3,3])
                expected = center+delta+_basis(orientation) @ rel
                distance = np.linalg.norm(sockets[j][:3,3]-expected)
                clearance = max(w,.68*_smooth((.22-distance)/.08))
        if rest is None:
            if clearance<=0.:
                continue
            if w<1.:
                # The free pose may be a capture, an FK edit or an IK goal.
                # Use its actual wrist frame for the passage, including follow mode.
                wrist = world[roles[h]]
                p,r = wrist[:3,3],wrist[:3,:3]
                if h in goals:
                    point0,turn,weight = goals[h]
                    p = p+weight*(point0-p)
                    if turn is not None:
                        r = _weighted_turn(_basis(r),turn,weight) @ r
                rest = p,r
        # Close late on approach and open before the wrist leaves.
        close = _smooth((w-.65)/.35)
        if rest is not None:
            p,r = rest
            goals[h] = p+w*(center+delta-p),_weighted_turn(_basis(r),orientation,w) @ r,1.
        else:
            goals[h] = (center+delta,orientation,w)
        if rest is not None and 0.<clearance<1.:
            from .prop_hands import release, passage
            opened,amount = release(anchors,h,hands[h],w,contact_diameter(prop,j,lead))
            edits = _fingers(anchors,posed,opened,amount)
            surface = None
            if (prop.get('surface_fit') and 'custom' in prop and prop['kind']!='pistol'):
                surface = dict(prop=prop,local=socket_frame(prop,j,lead),posed=posed,fingers=edits,amount=w)
            goals[h] = passage(anchors,h,hands[h][0],center+delta,orientation,goals[h],clearance,surface=surface)
            fingers.update(edits)
        else:
            fingers.update(_fingers(anchors,posed,hands[h][1],close))
        if staff:
            from .full_body_ik import GripOrientation
            point0, turn, strength = goals[h]
            forward = _basis(turn) @ _basis(bind[roles[h],:3,:3]).T @ hands[h][0][:3,2]
            goals[h] = point0, GripOrientation(turn,forward,w,prop.get('grip_solver',0)), strength
    if replacing:
        from .magazine_hand import constrain as magazine_hand
        magazine_hand(posed,frame,anchors,profile,goals,fingers,basis,center,lead)
        for h in free:
            if h in free_goals:
                goals[h] = free_goals[h]
            else:
                goals.pop(h, None)
        fingers = {r: v for r,v in fingers.items() if not r.startswith(tuple(free))} if free else fingers
    return fingers


def baked(anchors, profile):
    result = anchors.get('_prop_output')
    if result is None or not np.isfinite(result).all():
        raise ValueError('Prop motion has not been evaluated for the entire take.')
    return result
