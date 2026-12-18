"""Lift an observed screen-space segment into the character take before scene placement."""
from pathlib import Path
from zipfile import BadZipFile
import numpy as np

from .retarget.prop_observation import validate_track


def _camera(project, frames):
    from .camera_tracks import load_array, read, valid_rotations
    try:
        # Use the same camera orientation as the FlowHMR preview.
        basis = np.asarray(read(project/'flow_world.json')['scene_basis'],float)
        camera = load_array(project/'flow_camera.npz','camera_RT_yup')
        if camera.shape == (frames,4,4) and basis.shape == (3,3):
            rotations = camera[:,:3,:3] @ basis.T
            valid_rotations(rotations)
            return rotations
    except (OSError,ValueError,TypeError,KeyError,BadZipFile,EOFError):
        pass
    return np.broadcast_to(np.diag([-1.,-1.,1.]), (frames,3,3))


def _position(project, size, prop, points, cameras, score):
    # Register to the observed wrist in each frame. Retargeted characters and
    # their source videos usually differ in scale, depth and root trajectory.
    from .handle_grip import keypoints
    from .camera_tracks import read
    n = len(points)
    empty = np.zeros((n,3))
    try:
        timing = read(project/'rgb_fusion.json')['timing']
        hands = keypoints(project, timing, n, size)
    except (OSError,KeyError,ValueError,TypeError):
        return empty
    if hands is None:
        return empty
    idx = np.zeros(n,int)
    for f, hand in prop['keys']:
        idx[f:] = int(hand.endswith('right'))
    cloud = hands[np.arange(n),idx]
    valid = np.isfinite(cloud).all(-1) & (cloud[:,:,2] > .28)
    # Median offset from the palm to the base of the tracked line, measured
    # on reliable frames, cancels differences in where the user placed mark A.
    palm = np.ma.median(np.ma.array(cloud[:,:,:2],mask=np.repeat(~valid[:,:,None],2,axis=2)),axis=1).filled(0.)
    start, stop = points[:,0],points[:,1]
    ref = start + {'rifle':.30,'pistol':.20}.get(prop['kind'],0.)*(stop-start)
    delta = ref-palm
    good = (score>.12) & (valid.sum(1)>=5)
    if not good.any():
        return empty
    width = np.linalg.norm(cloud[:,0,:2]-cloud[:,9,:2],axis=1)
    scale = np.median(width[good & valid[:,0] & valid[:,9]]) if np.any(good & valid[:,0] & valid[:,9]) else 0.
    metres = .10/max(scale,.027*max(size))
    delta = (delta-np.median(delta[good],axis=0))*metres
    delta *= np.minimum(1.,.057/np.maximum(np.linalg.norm(delta,axis=1),1.e-8))[:,None]
    delta[~good] = 0.
    filtered = np.pad(delta, ((1,1),(0,0)),mode='edge')
    delta = .25*(filtered[:-2]+2.*filtered[1:-1]+filtered[2:])
    return np.einsum('tij,ti->tj',cameras[:,:2],delta)


def bind(project, size, prop, marks, samples):
    """Freeze a compact, path-free observation per frame, reusable at FBX export."""
    project = Path(project)
    size = [int(v) for v in size]
    data = np.array(samples,dtype=float,copy=True)
    n = len(data)
    if data.shape!=(n,5) or not n or not np.isfinite(data).all():
        raise ValueError('Invalid prop observations.')
    cameras = _camera(project,n)
    pts = data[:,:4].reshape(-1,2,2)*size
    axis = pts[:,1]-pts[:,0]
    length = np.linalg.norm(axis,axis=1)
    direction = np.einsum('tij,ti->tj',cameras[:,:2],axis/np.maximum(1.e-9,length)[:,None])
    data[length<2.,4] = 0.
    shift = _position(project,size,prop,pts,cameras,data[:,4])
    result = dict(version=1,size=size,marks=sorted(marks,key=lambda row:row[0]),
                  samples=np.column_stack((data,direction,cameras[:,2],shift)).round(6).tolist())
    validate_track(result,n)
    return result


def rebind(project, prop, old_keys):
    """Re-register the base to the new palm without decoding the video again."""
    track = prop['track']
    def leads(keys):
        sides = np.zeros(len(track['samples']),bool)
        for frame,hand in keys:
            sides[frame:] = hand.endswith('right')
        return sides
    changed = leads(old_keys)!=leads(prop['keys'])
    if not changed.any():
        return track
    rows = np.array(track['samples'],float)
    if project is None:
        # A portable clip has no wrist landmarks for a different actor.
        rows[changed,11:] = 0.
    else:
        cameras = _camera(project,len(rows))
        pts = rows[:,:4].reshape(-1,2,2)*track['size']
        shift = _position(project,track['size'],prop,pts,cameras,rows[:,4])
        rows[changed,11:] = shift[changed].round(6)
    return dict(track,samples=rows.tolist())
