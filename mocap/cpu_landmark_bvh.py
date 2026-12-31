"""Experimental, hip-relative BVH from MediaPipe Lite landmarks.

This is a fixed-length proxy skeleton, not SMPL-X or a full body reconstruction.
The pelvis is fixed at the origin. No scene root path, floor, contact solver,
facial animation or finger animation is inferred. Limb long-axis twist is
underdetermined and uses minimal rotation transport, not measured twist.
Only explicitly selected, contiguous, high-confidence CFR frames are exported.
"""
from __future__ import annotations

import math
from pathlib import Path
import warnings
from zipfile import ZipFile

import numpy as np
from scipy.spatial.transform import Rotation

from .device_capabilities import FORMAT, MAX_FRAMES, SINGLE, _publication

# Depth-first hierarchy. All positions/rest offsets are in metres, Y up, Z
# toward the camera. BVH has no native unit declaration; use metres at import.
NAMES = ('Hips', 'LeftUpLeg', 'LeftLeg', 'LeftFoot',
         'RightUpLeg', 'RightLeg', 'RightFoot', 'Chest', 'Head',
         'LeftArm', 'LeftForeArm', 'LeftHand', 'RightArm', 'RightForeArm', 'RightHand')
PARENTS = (-1, 0, 1, 2, 0, 4, 5, 0, 7, 7, 9, 10, 7, 12, 13)
LEAVES = (3, 6, 8, 11, 14)
REQUIRED = (0, 7, 8, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
            23, 24, 25, 26, 27, 28, 31, 32)
MIN_CONFIDENCE = .5
MIN_SEGMENT = .005  # Reject degenerate anatomy, rather than fabricate an axis.
MAX_SEGMENT = 2.
EULER = 'ZXY'


def _unit(v):
    n = np.linalg.norm(v)
    if not np.isfinite(n) or n < MIN_SEGMENT:
        raise ValueError('Degenerate visible landmark direction.')
    return v / n


def _xz(x, z):
    x = _unit(x)
    z = _unit(z - x * np.dot(x, z))
    return np.column_stack((x, np.cross(z, x), z))


def _anchor_rotation(rest, observed):
    """Least-squares rigid rotation of the three torso anchors; no translations."""
    lateral = _unit(observed[0]-observed[1])
    upward = _unit(observed[2])
    # These three offsets must constrain two non-collinear directions.
    if np.linalg.norm(np.cross(lateral,upward)) < .05:
        raise ValueError('Degenerate torso landmarks.')
    u, _, vt = np.linalg.svd(rest.T @ observed)
    fix = np.eye(3)
    fix[2,2] = 1. if np.linalg.det(vt.T @ u.T)>0 else -1.
    return vt.T @ fix @ u.T


def _align(v, target):
    # Rodrigues/quaternion shortest-arc transport. Antipodal direction alone
    # cannot identify the roll axis, so use a deterministic perpendicular.
    a, b = _unit(v), _unit(target)
    dot = float(np.clip(np.dot(a, b), -1., 1.))
    cross = np.cross(a, b)
    if dot < -1. + 1e-10:
        if np.linalg.norm(cross) > 1e-10:
            axis = cross / np.linalg.norm(cross)
            return Rotation.from_rotvec(axis * math.atan2(np.linalg.norm(cross), dot)).as_matrix()
        axis = np.cross(a, np.eye(3)[np.argmin(np.abs(a))])
        axis /= np.linalg.norm(axis)
        return Rotation.from_rotvec(axis * np.pi).as_matrix()
    return Rotation.from_quat(np.r_[cross, 1. + dot]).as_matrix()


def _checked_selection(state, stamps, fps, world, start, frames):
    if state.ndim!=1: raise ValueError('Malformed CPU capture state dimensions.')
    n = len(state)
    if not 1 <= n <= MAX_FRAMES or state.shape != (n,) or stamps.shape != (n,) or world.shape != (n, 33, 5):
        raise ValueError('Malformed CPU capture dimensions.')
    if not math.isfinite(fps) or not 0 < fps <= 1000:
        raise ValueError('Invalid capture frame rate.')
    if not np.issubdtype(stamps.dtype, np.integer):
        raise ValueError('Expected integer millisecond capture timestamps.')
    if not 0 <= start < n or (frames is not None and not 1 <= frames <= n - start):
        raise ValueError('Selected BVH frame range is outside the capture.')
    stop = n if frames is None else start + frames
    if np.any(state[start:stop] != SINGLE):
        raise ValueError('Selected frames contain absent, ambiguous or invalid poses; choose an uninterrupted range.')
    selected = world[start:stop, REQUIRED, :]
    if not np.isfinite(selected).all() or np.any((selected[..., 3:] < MIN_CONFIDENCE) | (selected[..., 3:] > 1)):
        raise ValueError('Selected frames contain invalid/low-confidence body landmarks; no BVH was written.')
    ts = stamps[start:stop]
    relative = ts.astype(np.float64) - float(ts[0])
    ideal = np.arange(len(ts), dtype=float) * (1000. / fps)
    # Integer rounding of both the start timestamp and current timestamp can
    # introduce up to 1ms residual even for a true CFR stream.
    if int(ts[0]) < 0 or np.any(np.diff(ts) <= 0) or np.max(np.abs(relative - ideal)) > 1.01:
        raise ValueError('Selected timing is not constant frame rate; use the timestamped NPZ instead.')
    p = world[start:stop, :, :3].astype(np.float64)
    p *= (1., -1., -1.)  # Right-handed coordinate conversion, never a mirror.
    p -= (p[:, 23:24, :] + p[:, 24:25, :]) * .5
    return p, start, stop, float(ts[0]), float(ts[-1])


def proxy_skeleton(p):
    """Estimate symmetric torso widths and per-limb lengths once, from chosen frames."""
    count = len(p)
    positions = np.zeros((count, len(NAMES), 3))
    # All joint targets correspond to observed/averaged landmark positions.
    for j, lm in ((1,23),(2,25),(3,27),(4,24),(5,26),(6,28),
                  (9,11),(10,13),(11,15),(12,12),(13,14),(14,16)):
        positions[:, j] = p[:, lm]
    positions[:, 7] = .5 * (p[:, 11] + p[:, 12])
    positions[:, 8] = .5 * (p[:, 7] + p[:, 8])
    endpoints = {3:p[:,31], 6:p[:,32], 8:p[:,0],
                 11:.5*(p[:,17]+p[:,19]), 14:.5*(p[:,18]+p[:,20])}
    distances = np.zeros((count, len(NAMES)))
    for j, parent in enumerate(PARENTS):
        if parent >= 0:
            distances[:, j] = np.linalg.norm(positions[:, j] - positions[:, parent], axis=-1)
    # Forbid degenerate measured segments in every selected frame, not just
    # at calibration. Segment lengths are constant over the whole exported clip.
    def length(values):
        if not np.isfinite(values).all() or np.any((values < MIN_SEGMENT) | (values > MAX_SEGMENT)):
            raise ValueError('Degenerate or implausible measured bone lengths.')
        return float(np.median(values))
    sizes = {j:length(distances[:, j]) for j in range(1,len(NAMES))}
    hip = length(np.linalg.norm(positions[:, 1]-positions[:, 4],axis=-1))*.5
    shoulder = length(np.linalg.norm(positions[:, 9]-positions[:, 12],axis=-1))*.5
    offsets = np.zeros((len(NAMES),3))
    offsets[1] = (hip,0,0)
    offsets[4] = (-hip,0,0)
    offsets[9] = (shoulder,0,0)
    offsets[12] = (-shoulder,0,0)
    for j in (2,3,5,6):
        offsets[j] = (0,-sizes[j],0)
    for j in (7,8):
        offsets[j] = (0,sizes[j],0)
    for j in (10,11,13,14):
        offsets[j] = (sizes[j] if j<13 else -sizes[j],0,0)
    ends = {}
    for j in LEAVES:
        tip_len = length(np.linalg.norm(endpoints[j] - positions[:,j], axis=-1))
        # Neutral directions describe a proxy T pose, not the first input frame.
        neutral = {3:(0,-.25,1),6:(0,-.25,1),8:(0,0,1),11:(1,0,0),14:(-1,0,0)}[j]
        ends[j] = tip_len*_unit(np.asarray(neutral,dtype=float))
    return positions,endpoints,offsets,ends


def solve(p,progress=None):
    positions,endpoints,offsets,ends = proxy_skeleton(p)
    count = len(p)
    local = np.zeros((count,len(NAMES),3,3))
    world = np.zeros_like(local)
    solved = np.zeros_like(positions)
    tip_errors=[]
    child = {1:2,2:3,4:5,5:6,9:10,10:11,12:13,13:14}
    for t,pos in enumerate(positions):
        # Reliable axis constraints where bilateral observations exist.
        hip_children=[1,4,7]
        chest_children=[9,12,8]
        fixed = {0:_anchor_rotation(offsets[hip_children],pos[hip_children]),
                 7:_anchor_rotation(offsets[chest_children],pos[chest_children]-pos[7]),
                 8:_xz(p[t,7]-p[t,8],endpoints[8][t]-pos[8])}
        for j,parent in enumerate(PARENTS):
            parent_rot = np.eye(3) if parent<0 else world[t,parent]
            if j in fixed:
                # Absolute observed orientation converted to a local BVH key.
                local[t,j] = parent_rot.T @ fixed[j]
            else:
                rest = offsets[child[j]] if j in child else ends[j]
                target = pos[child[j]]-pos[j] if j in child else endpoints[j][t]-pos[j]
                direction = parent_rot.T @ target
                previous = local[t-1,j] if t else np.eye(3)
                local[t,j] = _align(previous @ rest, direction) @ previous
            world[t,j] = parent_rot @ local[t,j]
            if parent>=0:
                solved[t,j] = solved[t,parent]+parent_rot@offsets[j]
            if j in LEAVES:
                tip_errors.append(np.linalg.norm(solved[t,j]+world[t,j]@ends[j]-endpoints[j][t]))
        if progress and (t==0 or (t+1)%10==0 or t+1==count):
            progress('bvh',t+1,count)
    if not np.isfinite(local).all() or np.max(np.abs(local.swapaxes(-1,-2)@local-np.eye(3)))>1e-6 or np.min(np.linalg.det(local))<.999999:
        raise ValueError('Invalid solved local rotations.')
    errors = np.linalg.norm(solved[:,1:]-positions[:,1:],axis=-1)
    # Error to measured landmarks only, not mocap ground truth.
    report={'proxy_joint_median_error_m':round(float(np.median(errors)),6),
            'proxy_joint_p95_error_m':round(float(np.quantile(errors,.95)),6),
            'proxy_joint_max_error_m':round(float(errors.max()),6),
            'proxy_tip_median_error_m':round(float(np.median(tip_errors)),6)}
    return offsets,ends,local,report


def _euler(local):
    n,j=local.shape[:2]
    result=np.empty((n,j,3))
    # Intrinsic channel order as in Fusion's source BVH writer.
    for bone in range(j):
        rot=Rotation.from_matrix(local[:,bone])
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',message='Gimbal lock detected')
            raw=rot.as_euler(EULER)
        previous=np.zeros(3)
        for t,a in enumerate(raw):
            b=a+np.array((np.pi,0,np.pi))
            b[1]=np.pi-a[1]
            a=a+2*np.pi*np.round((previous-a)/(2*np.pi))
            b=b+2*np.pi*np.round((previous-b)/(2*np.pi))
            result[t,bone]=previous=a if np.linalg.norm(a-previous)<=np.linalg.norm(b-previous) else b
        reconstructed=Rotation.from_euler(EULER,result[:,bone]).as_matrix()
        if not np.allclose(reconstructed,local[:,bone],rtol=0,atol=1e-6):
            raise ValueError('BVH rotation conversion did not preserve the solved keys.')
    return np.degrees(result)


def _serialize(offsets,ends,angles,fps):
    lines=['HIERARCHY']
    order=[]
    def visit(j,depth):
        order.append(j)
        pad='  '*depth
        lines.extend([pad+('ROOT ' if j==0 else 'JOINT ')+NAMES[j],pad+'{',
                      pad+'  OFFSET '+' '.join(f'{v:.9f}' for v in offsets[j]),
                      pad+'  CHANNELS '+('6 Xposition Yposition Zposition ' if j==0 else '3 ')+
                      ' '.join(axis+'rotation' for axis in EULER)])
        children=[i for i,p in enumerate(PARENTS) if p==j]
        for i in children: visit(i,depth+1)
        if not children:
            lines.extend([pad+'  End Site',pad+'  {',
                          pad+'    OFFSET '+' '.join(f'{v:.9f}' for v in ends[j]),pad+'  }'])
        lines.append(pad+'}')
    visit(0,0)
    lines.extend(['MOTION',f'Frames: {len(angles)}',f'Frame Time: {1/fps:.12f}'])
    lines.extend('0 0 0 '+' '.join(f'{value:.9f}' for value in a[order].ravel()) for a in angles)
    return ('\n'.join(lines)+'\n').encode('ascii')


def export_bvh(source,out,*,start=0,frames=None,progress=None):
    """Export a new file from a verified-format local CPU capture; never overwrite."""
    source,out=Path(source),Path(out)
    if not source.is_file() or source.stat().st_size>8*1024**2:
        raise ValueError('Expected a bounded CPU Pose Lite NPZ file.')
    # Capture itself is capped at MAX_FRAMES. Bound the total uncompressed
    # payload too so malformed archives cannot bypass that small-data contract.
    from zipfile import BadZipFile
    try:
        with ZipFile(source) as archive:
            files=archive.infolist()
            if len(files)>24 or sum(f.file_size for f in files)>10*1024**2:
                raise ValueError('CPU capture archive exceeds the bounded payload.')
    except BadZipFile as exc:
        raise ValueError('Invalid CPU capture NPZ archive.') from exc
    with np.load(source,allow_pickle=False) as data:
        if (data['format'].item()!=FORMAT or data['backend'].item()!='mediapipe_cpu'
            or data['world_coordinate_system'].item()!='hip_centered_meters_not_global'
            or list(data['columns'])!=['x','y','z','visibility','presence']):
            raise ValueError('Expected RGB Fusion CPU Pose Lite hip-relative capture.')
        fps=float(data['nominal_fps'].item())
        p,start,stop,first_ms,last_ms=_checked_selection(data['state'],data['timestamp_ms'],
                                                       fps,data['world_landmarks'],start,frames)
    if progress: progress('bvh',0,len(p))
    offsets,ends,local,report=solve(p,progress=progress)
    raw=_serialize(offsets,ends,_euler(local),fps)
    with _publication(out,suffix='.bvh') as f:
        f.write(raw)
    return {'output':str(out),'format':'experimental_hip_relative_bvh','units':'metres',
            'axis':'Y-up, Z toward camera','joint_count':len(NAMES),'frames':stop-start,
            'fps':fps,'source_frame_range_zero_based':[start,stop-1],
            'source_timestamp_range_ms':[first_ms,last_ms],
            'timing':'Constant-rate encoding validated against the capture timestamps, including nominal fallback if decoder PTS were absent.',
            'root_translation':'zero','minimum_landmark_confidence':MIN_CONFIDENCE,
            'warnings':['Proxy skeleton, not Fusion SMPL-X reconstruction.',
                        'No scene root path, contact, fingers or facial animation.',
                        'Limb roll is not observed; it uses minimal rotation transport.'],
            **report}
