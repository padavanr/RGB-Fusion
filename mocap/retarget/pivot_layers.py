"""Editable pivots for target-character correction layers, in take space.

Offset is local centimetres, with orthonormal axes (including for scaled FBX
rigs). W and E keys are world-space additive cm/degrees. Nothing mutates
the source take or depends on the previous displayed frame.
"""
import numpy as np

from .full_body_ik import _basis, _weighted_turn
from .layer_weight import enabled, weighted_layers, weight_at

MOVE, TURN = 'PivotMove', 'PivotRotate'
CHANNELS = (MOVE, TURN)
EFFECTORS = ('LeftHand', 'RightHand', 'LeftFoot', 'RightFoot')
TARGETS = (*EFFECTORS, 'Hips', 'Prop')
I = np.eye(3)


def validate(spec, roles):
    if (not isinstance(spec, dict) or set(spec) != {'target','offset_cm','preserve_feet'}
            or spec['target'] not in TARGETS
            or (roles is not None and spec['target'] != 'Prop' and spec['target'] not in roles)
            or not isinstance(spec['offset_cm'],list) or len(spec['offset_cm'])!=3
            or not all(type(v) in (float,int) and -500.<=v<=500. for v in spec['offset_cm'])
            or type(spec['preserve_feet']) is not bool):
        raise ValueError('Invalid IK pivot settings.')


def prop_allowed(prop):
    return bool(prop and prop.get('motion') in ('follow','video') and
                prop.get('kind') not in ('pistol','rifle') and
                not {'joint_sockets','bow','rigid_bow','reload','settle'}.intersection(prop))


def active_layer(layer):
    return (layer.get('pivot') and enabled(layer) and
            any(layer['keys'].get(ch) for ch in CHANNELS))


def samples(profile, frame):
    from .animation_layers import value, rotation_at, _qmatrix
    for layer in weighted_layers(profile):
        if not layer.get('pivot') or layer['mute']:
            continue
        mix=weight_at(layer,frame)
        if not mix:
            continue
        move=np.asarray(value(layer,MOVE,frame))*mix*.01
        turn = rotation_at(layer,TURN,frame,mix)
        if np.any(move) or np.any(turn[1:]):
            yield layer['pivot'], move, _qmatrix(turn)


def transform(origin, basis, local_cm, move, turn):
    """Apply a world-space rotation about the configured local point."""
    offset=basis @ (np.asarray(local_cm)*.01)
    return origin + move + offset - turn @ offset, turn @ basis


def protected_hands(anchors, profile, frame):
    prop=profile.get('prop')
    if prop and frame<=prop.get('drop_frame',frame):
        from .prop_motion import timing
        from .contact_lock import released
        weights=timing(anchors,prop,profile.get('contacts',{}).get('fps',30.))[frame]
        return {r for r,w in zip(EFFECTORS[:2],weights[:2]) if w>0.001
                and not released(profile.get('contacts'),r,frame)}
    return set()


def hips_edit(posed, anchors, edits):
    relevant=[e for e in edits if e[0]['target']=='Hips']
    if not relevant:
        return {},False
    from .full_body_ik import _quat
    i=anchors['roles']['Hips']
    world=posed[i] @ anchors['bind'][i]
    origin,basis=world[:3,3],_basis(world[:3,:3])
    pos,rot=origin,basis
    for spec,move,turn in relevant:
        pos,rot=transform(pos,rot,spec['offset_cm'],move,turn)
    return dict(Root=pos-origin,Hips=_quat(basis.T @ rot)),any(s['preserve_feet'] for s,_,_ in relevant)


def body_goals(posed, frame, anchors, profile, goals, edits):
    relevant=[(p,move,turn) for p,move,turn in edits if p['target'] in EFFECTORS]
    if not relevant:
        return
    roles,bind=anchors['roles'],anchors['bind']
    locked=protected_hands(anchors,profile,frame)
    preserve=False
    for spec,move,turn in relevant:
        role=spec['target']
        if role in locked or role not in roles:
            continue
        # Manual contact pin is authoritative. Automatic foot stabilization
        # is deliberately editable when its own pivot is selected.
        config=profile.get('contacts',{})
        if any(a<=frame<b and mode is not None for a,b,mode in config.get('edits',{}).get(role,())):
            continue
        world=posed[roles[role]] @ bind[roles[role]]
        origin,basis=world[:3,3],_basis(world[:3,:3])
        if role in goals:
            prev,orient,weight=goals[role]
            origin=origin+weight*(prev-origin)
            if orient is not None:
                basis=_weighted_turn(basis,orient,weight) @ basis
        point,rot=transform(origin,basis,spec['offset_cm'],move,turn)
        goals[role]=point,rot,1.
        preserve |= spec['preserve_feet']
    if preserve:
        support_feet(posed,anchors,goals)


def support_feet(posed, anchors, goals):
    for role in EFFECTORS[2:]:
        if role in goals:
            continue
        i=anchors['roles'][role]
        world=posed[i] @ anchors['bind'][i]
        goals[role]=(world[:3,3],world[:3,:3],1.)


def rigid_goals(center,basis,edits,posed,anchors,goals,evaluate,arms,lengths,weights):
    """Apply the edit as one rigid transform. Trim excess reach before IK so
    reachable handles do not visibly slide out of either hand.
    """
    def candidate(strength):
        p,r=center,basis
        for spec,move,turn in edits:
            step=turn if strength==1. else _weighted_turn(I,turn,strength)
            p,r=transform(p,r,spec['offset_cm'],move*strength,step)
        return p,r
    goal_center,goal_basis=candidate(1.)
    baseline=evaluate(center,basis)
    limits=np.maximum(lengths*.997,np.array([np.linalg.norm(center+v-arms[i]) for i,(v,_) in enumerate(baseline)]))
    def reachable(p,r):
        return all(not weights[i] or np.linalg.norm(p+v-arms[i])<=limits[i]+1.e-6
                   for i,(v,_) in enumerate(evaluate(p,r)))
    if not reachable(goal_center,goal_basis):
        lo,hi=0.,1.
        for _ in range(13):
            mid=(lo+hi)*.5
            p,r=candidate(mid)
            if reachable(p,r):lo=mid
            else:hi=mid
        goal_center,goal_basis=candidate(lo)
    else:
        lo=1.
    if any(p['preserve_feet'] for p,_,_ in edits):
        support_feet(posed,anchors,goals)
    return goal_center,goal_basis,lo


def ray_hit(vertices, faces, origin, ray):
    # Nearest prop-local triangle hit, if any.
    a,b,c=np.asarray(vertices)[faces].transpose(1,0,2)
    u,v=b-a,c-a
    cross=np.cross(ray,v)
    det=np.einsum('ij,ij->i',u,cross)
    good=np.abs(det)>1.e-10
    inv=np.divide(1.,det,out=np.zeros_like(det),where=good)
    d=np.asarray(origin)-a
    s=np.einsum('ij,ij->i',d,cross)*inv
    q=np.cross(d,u)
    t=(q @ ray)*inv
    distance=np.einsum('ij,ij->i',v,q)*inv
    pick=good & (s>=-1.e-7) & (t>=-1.e-7) & (s+t<=1.+1.e-7) & (distance>1.e-6)
    if np.any(pick):
        return origin+float(distance[pick].min())*ray
    return None


def world_point(spec, pose, anchors, prop, frame):
    role=spec['target']
    if role=='Prop':
        if not prop_allowed(prop) or frame>prop.get('drop_frame',frame):
            return None
        from .prop_motion import transform as rigid_transform
        mat=rigid_transform(pose,frame,anchors,prop)
    else:
        i=anchors['roles'][role]
        mat=pose[i] @ anchors['bind'][i]
    return mat[:3,3]+_basis(mat[:3,:3]) @ (np.asarray(spec['offset_cm'])*.01)

