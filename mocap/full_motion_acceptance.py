"""Read-only acceptance checks for full native body + articulated fingers.

These are structural/timing and motion-preservation checks, not estimates of
tracking accuracy. A hand held still is legitimate; a source-known moving
finger disappearing from an export is not. Deliberately articulate all ten
digits when qualifying new inference hardware.
"""
import math
import re
from pathlib import Path

import numpy as np

from .retarget.easy import ROLES, FINGERS, validate as validate_mapping, suggest
from .retarget.mapping import PARENTS as BODY_PARENTS


NAMES = tuple(ROLES)
PARENTS = tuple(int(p) for p in BODY_PARENTS) + tuple(
    (20 + side if joint % 3 == 0 else 21 + side*15 + joint)
    for side in range(2) for joint in range(15))
FINGER_THRESHOLD_DEG = .25
_NATIVE_FINGERS = np.asarray([12, 13, 14, 0, 1, 2, 3, 4, 5, 9, 10, 11, 6, 7, 8])


def resolve_roles(names,profile='auto'):
    """Production role matching (UE4/5, CC, Mixamo), plus native SOMA77."""
    names=tuple(names)
    if profile=='auto' and set(NAMES)<=set(names):
        return {name:name for name in NAMES}
    if profile in ('auto','soma','gemx'):
        from .gemx_retarget import BODY
        if set(BODY)<=set(names) and 'LeftHandIndex4' in names and 'RightHandIndex4' in names:
            result=dict(zip(NAMES[:22],BODY))
            for role in FINGERS:
                # SOMA tracks the metacarpal before the three phalanges
                # in four-finger chains; the thumb itself has three.
                result[role]=role if 'Thumb' in role else role[:-1]+str(int(role[-1])+1)
            return result
        if profile!='auto':raise ValueError('Incomplete native SOMA77 role names')
    return suggest(names,profile)


def _hierarchy(names, parents, roles):
    names = tuple(str(n) for n in names)
    if len(set(names)) != len(names) or len(names) != len(parents):
        raise ValueError('Duplicate bone names or invalid parent count')
    if isinstance(parents, dict):
        if set(parents) != set(names):
            raise ValueError('Parent names differ from the actual skeleton')
        links = dict(parents)
    else:
        p = np.asarray(parents)
        if p.dtype.kind not in 'iu' or p.shape != (len(names),) or ((p < -1)|(p >= len(names))).any():
            raise ValueError('Invalid parent indices')
        links = {name: None if parent == -1 else names[parent] for name, parent in zip(names, p)}
    for name in names:
        seen = set()
        bone = name
        while bone is not None:
            if bone in seen or bone not in links:
                raise ValueError('Invalid or cyclic bone parent tree')
            seen.add(bone)
            bone = links[bone]
    chosen = dict(roles) if roles is not None else resolve_roles(names)
    missing = [role for role in NAMES if not chosen.get(role) or chosen[role] not in links]
    if missing:
        raise ValueError('Not a full 52-role skeleton; missing '+', '.join(missing))
    chosen = {role: chosen[role] for role in NAMES}
    validate_mapping(links, chosen)
    return [names.index(chosen[role]) for role in NAMES]


def _timing(frames, fps, expected_frames, expected_fps):
    fps = float(fps)
    if frames < 1 or not math.isfinite(fps) or fps <= 0:
        raise ValueError('Invalid full-motion frame count/rate')
    if expected_frames is not None and frames != expected_frames:
        raise ValueError(f'Animation length changed: {frames} != {expected_frames}')
    if expected_fps is not None and not math.isclose(fps, float(expected_fps), rel_tol=1.e-6, abs_tol=1.e-6):
        raise ValueError(f'Animation rate changed: {fps} != {expected_fps}')
    return fps


def _progress(angles):
    return np.rad2deg(np.arccos(np.clip((angles-1.)*.5, -1., 1.)))


def _check_rotations(value):
    if not np.isfinite(value).all():
        raise ValueError('Non-finite local/bone rotations')
    if (np.max(np.abs(value.swapaxes(-1,-2) @ value - np.eye(3))) > 2.e-4
            or np.max(np.abs(np.linalg.det(value) - 1.)) > 2.e-4):
        raise ValueError('Bone rotation is not a proper SO(3) matrix')


def _summarize(local, fps, *, expected_frames=None, expected_fps=None,
               source_motion=None, require_all_fingers_moving=False):
    # Work in small blocks even when a native preview is a disk-mapped take.
    n = len(local)
    if local.shape != (n,52,3,3):
        raise ValueError('Invalid full-motion rotation dimensions')
    fps = _timing(n, fps, expected_frames, expected_fps)
    reference = np.asarray(local[0], float)
    _check_rotations(reference)
    excursion = np.zeros(52)
    absolute = np.zeros(52)
    for first in range(0,n,256):
        x = np.asarray(local[first:first+256],float)
        _check_rotations(x)
        # SO(3) geodesic, invariant to a fixed change of rest axes; unlike
        # raw Euler differences, 180 and -180 are not a motion event.
        delta = np.sum(reference*x, axis=(-1,-2))
        excursion = np.maximum(excursion,_progress(delta).max(0))
        absolute = np.maximum(absolute,_progress(np.trace(x,axis1=-2,axis2=-1)).max(0))
    return _receipt(n,fps,excursion,absolute,source_motion,require_all_fingers_moving)


def _receipt(n,fps,excursion,absolute,source_motion,require_all_fingers_moving):
    hand = {name: float(angle) for name,angle in zip(FINGERS,excursion[22:])}
    active = {name for name,angle in hand.items() if angle >= FINGER_THRESHOLD_DEG}
    required = set(FINGERS) if require_all_fingers_moving else set()
    if source_motion is not None:
        source = source_motion.get('finger_motion_deg')
        if not isinstance(source,dict) or set(source)!=set(FINGERS) or any(
                not math.isfinite(float(x)) or float(x)<0 for x in source.values()):
            raise ValueError('A source-motion receipt must cover all 30 phalanges')
        required.update(name for name,angle in source.items() if float(angle)>=FINGER_THRESHOLD_DEG)
        _timing(n,fps,source_motion.get('frames'),source_motion.get('fps'))
    missing=required-active
    if missing:
        raise ValueError('Animated finger tracks lost: '+', '.join(sorted(missing)))
    moving_body=int(np.count_nonzero(excursion[:22]>=FINGER_THRESHOLD_DEG))
    if source_motion is not None and source_motion.get('moving_body_joints',0)>0 and moving_body==0:
        raise ValueError('All moving body rotations were lost')
    return dict(frames=n,fps=fps,duration_s=(n-1)/fps,mapped_bones=52,moving_body_joints=moving_body,
                moving_fingers=len(active),finger_motion_deg=hand,
                identity_only_fingers=[role for role,angle in zip(FINGERS,absolute[22:])
                                       if angle<FINGER_THRESHOLD_DEG],
                required_active_fingers=sorted(required),
                body_motion_deg={name:float(angle) for name,angle in zip(NAMES[:22],excursion[:22])})


def _with_trajectory(receipt,positions,source_motion=None):
    """Measure trajectory in the artifact's own units (BVH/FBX may differ)."""
    expected=source_motion.get('root_translation_excursion',0.) if source_motion else 0.
    if expected is not None and not math.isfinite(float(expected)):
        raise ValueError('Invalid source root-motion receipt')
    if positions is None:
        excursion=length=None
    else:
        p=np.asarray(positions,float)
        if p.shape!=(receipt['frames'],3) or not np.isfinite(p).all():
            raise ValueError('Invalid full-motion root trajectory')
        excursion=float(np.linalg.norm(p-p[0],axis=1).max())
        length=float(np.linalg.norm(np.diff(p,axis=0),axis=1).sum())
    # Do not require equal numeric distances across units or retarget scales.
    # A deliberately moving source must not become a stationary destination.
    if (expected or 0.)>.005 and (excursion is None or excursion<1.e-6):
        raise ValueError('Moving root translation was lost')
    return dict(receipt,root_translation_excursion=excursion,root_path_length=length)


def validate_world_motion(names, parents, world, fps, *, roles=None, expected_frames=None,
                          expected_fps=None, source_motion=None, require_all_fingers_moving=False):
    """Validate evaluated world transforms (not skinning difference matrices).

    The supplied role map may include intermediate unmapped helper bones. Each
    role is evaluated relative to its nearest mapped anatomical parent, as in
    the production full-rig mapping, so wrist motion alone cannot impersonate
    movement of the fingers.
    """
    ids = _hierarchy(names,parents,roles)
    world = np.asarray(world)
    if world.ndim!=4 or world.shape[1]!=len(names) or world.shape[-2:] not in ((3,3),(4,4)):
        raise ValueError('Invalid full skeleton world transform dimensions')
    n = len(world)
    fps = _timing(n,fps,expected_frames,expected_fps)
    excursion=np.zeros(52);absolute=np.zeros(52);reference=None
    for first in range(0,n,256):
        x=np.asarray(world[first:first+256],float)
        if not np.isfinite(x).all():
            raise ValueError('Non-finite full skeleton transforms')
        if x.shape[-1]==4 and not np.allclose(x[...,3,:],[0.,0.,0.,1.],atol=2.e-5,rtol=0.):
            raise ValueError('Invalid homogeneous bone transform')
        _check_rotations(x[...,:3,:3])
        r=x[:,ids,:3,:3]
        local=r.copy()
        for joint,parent in enumerate(PARENTS):
            if parent>=0:local[:,joint]=r[:,parent].swapaxes(-1,-2)@r[:,joint]
        if reference is None:reference=local[0].copy()
        excursion=np.maximum(excursion,_progress(np.sum(reference*local,axis=(-1,-2))).max(0))
        absolute=np.maximum(absolute,_progress(np.trace(local,axis1=-2,axis2=-1)).max(0))
    result=dict(_receipt(n,fps,excursion,absolute,source_motion,require_all_fingers_moving),
                bone_count=len(names))
    return _with_trajectory(result,world[:,ids[0],:3,3] if world.shape[-1]==4 else None,source_motion)


def validate_smplx(params,fps,*,hand_means=None,expected_frames=None,expected_fps=None,
                   require_all_fingers_moving=False):
    """Check actual full axis-angle SMPL-X fields (no PCA/body-only substitutes)."""
    from scipy.spatial.transform import Rotation
    params=params.get('smpl_params_global',params)
    body=np.asarray(params.get('body_pose'))
    if body.ndim!=2 or body.shape[1]!=63:
        raise ValueError('SMPL-X body must contain 21 complete local rotations')
    n=len(body)
    betas=np.asarray(params.get('betas'))
    if (betas.ndim!=2 or betas.shape[0] not in (1,n) or betas.shape[1] not in (10,16)
            or betas.dtype.kind not in 'fiu' or not np.isfinite(betas).all()):
        raise ValueError('Missing or invalid SMPL-X shape coefficients')
    values=[]
    for field,size in (('global_orient',3),('body_pose',63),('left_hand_pose',45),
                       ('right_hand_pose',45),('transl',3)):
        a=np.asarray(params.get(field))
        if a.shape!=(n,size) or a.dtype.kind not in 'fiu' or not np.isfinite(a).all():
            raise ValueError('Missing or invalid full SMPL-X field '+field)
        values.append(a)
    global_,body,l,r,translation=values
    hands=[]
    for side,a in zip(('left','right'),(l,r)):
        if hand_means is not None:
            mean=np.asarray(hand_means[side],float).reshape(1,45)
            if not np.isfinite(mean).all():raise ValueError('Non-finite SMPL-X hand mean')
            a=a+mean
        hands.append(a.reshape(n,15,3)[:,_NATIVE_FINGERS])
    rv=np.concatenate([global_[:,None,:],body.reshape(n,21,3),*hands],axis=1)
    mats=Rotation.from_rotvec(rv.reshape(-1,3)).as_matrix().reshape(n,52,3,3)
    result=_summarize(mats,fps,expected_frames=expected_frames,expected_fps=expected_fps,
                      require_all_fingers_moving=require_all_fingers_moving)
    return _with_trajectory(result,translation)


def validate_smplh(params,fps,*,expected_frames=None,expected_fps=None,
                   require_all_fingers_moving=False):
    """Check FlowHMR's full 52-joint 6D result without inference/GPU."""
    data=np.asarray(params.get('rot6d'))
    if data.ndim!=4 or data.shape[0]!=1 or data.shape[2:]!=(52,6) or data.dtype.kind not in 'fiu':
        raise ValueError('Missing full native SMPL-H 52x6 rotations')
    n=data.shape[1]
    shape=np.asarray(params.get('shapes'))
    if shape.shape!=(1,1,16) or shape.dtype.kind not in 'fiu' or not np.isfinite(shape).all():
        raise ValueError('Missing or invalid FlowHMR shape coefficients')
    trans=np.asarray(params.get('trans'))
    if trans.shape!=(1,n,3) or trans.dtype.kind not in 'fiu' or not np.isfinite(trans).all():
        raise ValueError('Invalid FlowHMR trajectory')
    # The upstream layout stores two rotation columns interleaved by rows.
    pair=np.asarray(data[0],float).reshape(n,52,3,2)
    if not np.isfinite(pair).all():raise ValueError('Non-finite SMPL-H 6D rotations')
    first,second=pair[...,0],pair[...,1]
    norm=np.linalg.norm(first,axis=-1,keepdims=True)
    if np.any(norm<1.e-8):raise ValueError('Degenerate SMPL-H 6D rotation')
    first=first/norm
    second=second-np.sum(first*second,axis=-1,keepdims=True)*first
    norm=np.linalg.norm(second,axis=-1,keepdims=True)
    if np.any(norm<1.e-8):raise ValueError('Collinear SMPL-H 6D rotation')
    second=second/norm
    mats=np.stack([first,second,np.cross(first,second)],axis=-1)
    ids=[*range(22),*(22+_NATIVE_FINGERS),*(37+_NATIVE_FINGERS)]
    result=_summarize(mats[:,ids],fps,expected_frames=expected_frames,expected_fps=expected_fps,
                      require_all_fingers_moving=require_all_fingers_moving)
    return _with_trajectory(result,trans[0])


def validate_bvh(path,*,expected_frames=None,expected_fps=None,source_motion=None,
                 require_all_fingers_moving=False):
    """Read back canonical app-produced BVH, including actual Euler channel order."""
    from scipy.spatial.transform import Rotation
    with Path(path).open('r',encoding='ascii') as f:
        header=[]
        for line in f:
            if line.strip()=='MOTION':break
            header.append(line)
        else:raise ValueError('BVH has no motion section')
        tokens=iter(re.findall(r'[^\s{}]+|[{}]',''.join(header)))
        def take(want=None):
            value=next(tokens,None)
            if value is None or (want is not None and want!=value):
                raise ValueError('Invalid BVH hierarchy')
            return value
        names=[];parents=[];columns=[];orders=[];position_columns=[];width=0
        def parse(parent,root=False):
            nonlocal width
            take('ROOT' if root else 'JOINT')
            names.append(take());parents.append(parent)
            i=len(names)-1
            take('{');take('OFFSET')
            offset=np.asarray([float(take()) for _ in range(3)])
            if not np.isfinite(offset).all():raise ValueError('Invalid BVH bone offset')
            take('CHANNELS');count=int(take())
            if count not in (3,6):raise ValueError('Missing BVH rotation channels')
            tags=[take() for _ in range(count)];rotation=[(j,t[0]) for j,t in enumerate(tags)
                if t in ('Xrotation','Yrotation','Zrotation')]
            if len(rotation)!=3 or {axis for _,axis in rotation}!={'X','Y','Z'}:
                raise ValueError('Missing BVH rotation channels')
            positions=[t for t in tags if t.endswith('position')]
            if any(t not in ('Xposition','Yposition','Zposition','Xrotation','Yrotation','Zrotation') for t in tags):
                raise ValueError('Unknown BVH channel')
            if (root or count==6) and set(positions)!={'Xposition','Yposition','Zposition'}:
                raise ValueError('Missing BVH root translation channels')
            position_columns.append([width+tags.index(axis+'position') for axis in 'XYZ']
                                    if count==6 else None)
            columns.append([width+j for j,_ in rotation])
            orders.append(''.join(axis for _,axis in rotation));width+=count
            while True:
                marker=take()
                if marker=='}':break
                if marker=='JOINT':
                    # Hand the peeked token to the recursive parser.
                    import itertools
                    nonlocal tokens
                    tokens=itertools.chain((marker,),tokens)
                    parse(i)
                elif marker=='End':
                    take('Site');take('{');take('OFFSET')
                    end=np.asarray([float(take()) for _ in range(3)])
                    if not np.isfinite(end).all():raise ValueError('Invalid BVH terminal offset')
                    take('}')
                else:raise ValueError('Invalid BVH joint section')
        take('HIERARCHY');parse(-1,root=True)
        if next(tokens,None) is not None:raise ValueError('Extra BVH hierarchy content')
        ids=_hierarchy(names,parents,None)
        count=re.fullmatch(r'\s*Frames:\s*(\d+)\s*',f.readline())
        step=re.fullmatch(r'\s*Frame\s+Time:\s*([0-9.eE+\-]+)\s*',f.readline())
        if not count or not step or float(step[1])<=0:raise ValueError('Invalid BVH timing')
        n=int(count[1]);fps=_timing(n,1./float(step[1]),expected_frames,expected_fps)
        data=np.loadtxt(f,ndmin=2)
    if data.shape!=(n,width) or not np.isfinite(data).all():
        raise ValueError('Invalid BVH motion frame rows')
    matrices=np.empty((n,52,3,3),np.float64)
    for role,j in enumerate(ids):
        matrices[:,role]=Rotation.from_euler(orders[j],data[:,columns[j]],degrees=True).as_matrix()
    result=dict(_summarize(matrices,fps,expected_frames=expected_frames,expected_fps=expected_fps,
                          source_motion=source_motion,require_all_fingers_moving=require_all_fingers_moving),
                bone_count=len(names))
    # Canonical BVH uses Hips itself as the translation root. For a native
    # hierarchy with an extra trajectory parent, use that tree root instead.
    root=ids[0]
    while parents[root]>=0:root=parents[root]
    return _with_trajectory(result,data[:,position_columns[root]],source_motion)


def validate_blender_armature(arm,scene,*,roles=None,expected_frames=None,expected_fps=None,
                              source_motion=None,require_all_fingers_moving=False,fbx_readback=False):
    """Accept an imported FBX or baked Blender rig via actual evaluated local pose."""
    bone_names=[b.name for b in arm.pose.bones]
    parents={b.name: b.parent.name if b.parent else None for b in arm.pose.bones}
    ids=_hierarchy(bone_names,parents,roles)
    chosen=[arm.pose.bones[bone_names[j]] for j in ids]
    observed_fps=scene.render.fps/scene.render.fps_base
    step=1.
    if fbx_readback:
        # The FBX importer stores key times using integer render.fps even
        # when fps_base carries a fractional video rate. Validate the action
        # clock (the scene end is not reliably set by an FBX import).
        action=arm.animation_data.action if arm.animation_data else None
        if action is None:raise ValueError('FBX has no animation action')
        start,last=map(float,action.frame_range)
        fps=float(expected_fps if expected_fps is not None else observed_fps)
        if abs(observed_fps-fps)>max(.001,fps*.00005):
            raise ValueError('FBX frame rate changed')
        step=scene.render.fps/fps
        n=round((last-start)/step)+1
        if abs(last-(start+(n-1)*step))>.01:
            raise ValueError('FBX action duration changed')
        fps=_timing(n,fps,expected_frames,expected_fps)
    else:
        start,end=scene.frame_start,scene.frame_end;n=end-start+1
        fps=_timing(n,observed_fps,expected_frames,expected_fps)
    local=np.empty((n,52,3,3))
    trajectory=np.empty((n,3))
    original=scene.frame_current
    original_subframe=scene.frame_subframe
    try:
        for i in range(n):
            time=start+i*step
            frame=math.floor(time)
            scene.frame_set(frame,subframe=time-frame)
            if any(not np.isfinite(np.asarray(b.matrix)).all() for b in arm.pose.bones):
                raise ValueError('Non-finite evaluated skeleton transforms')
            trajectory[i]=np.asarray((arm.matrix_world@chosen[0].matrix).translation,float)
            for joint,bone in enumerate(chosen):
                m=bone.matrix
                parent=PARENTS[joint]
                if parent>=0:m=chosen[parent].matrix.inverted()@m
                x=np.asarray(m,float)
                if not np.isfinite(x).all() or np.linalg.det(x[:3,:3])<=1.e-10:
                    raise ValueError('Invalid evaluated bone transform: '+bone.name)
                # Importers may encode positive scale in a pose frame.
                local[i,joint]=np.asarray(m.to_quaternion().to_matrix())
    finally:scene.frame_set(original,subframe=original_subframe)
    result=dict(_summarize(local,fps,expected_frames=expected_frames,expected_fps=expected_fps,
                          source_motion=source_motion,require_all_fingers_moving=require_all_fingers_moving),
                bone_count=len(bone_names))
    return _with_trajectory(result,trajectory,source_motion)
