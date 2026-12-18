"""Portable prop observation data. Blender only needs NumPy during baking."""
import numpy as np

from .full_body_ik import _swing, _unit


def validate_track(track, frames):
    # Video selection stays in the GUI. A saved animation has no executable
    # callback, source path or dependency on the original video.
    if (not isinstance(track,dict) or set(track)-{'automatic'} != {'version','size','marks','samples'}
            or type(track['version']) is not int or track['version']!=1
            or not isinstance(track['size'],list) or len(track['size']) != 2
            or not all(type(v) is int and 1 <= v <= 65536 for v in track['size'])
            or not isinstance(track['samples'],list) or len(track['samples']) != frames
            or not isinstance(track['marks'],list) or not 1<=len(track['marks'])<=frames):
        raise ValueError('Invalid prop video track.')
    last = -1
    for m in track['marks']:
        if (not isinstance(m,list) or len(m)!=5 or type(m[0]) is not int or not last<m[0]<frames
                or not all(type(x) in (float,int) and 0.<=x<=1. for x in m[1:])
                or m[1:3]==m[3:5]):
            raise ValueError('Invalid video reference.')
        last = m[0]
    auto = track.get('automatic',[])
    if (not isinstance(auto,list) or len(auto)>len(track['marks']) or
            not all(type(f) is int for f in auto) or sorted(set(auto))!=auto or
            not set(auto).issubset(m[0] for m in track['marks'])):
        raise ValueError('Invalid automatic references.')
    for row in track['samples']:
        if (not isinstance(row,list) or len(row)!=14
                or not all(type(x) in (float,int) and -4. <= x <= 4. for x in row)
                or not 0. <= row[4] <= 1.):
            raise ValueError('Invalid tracking sample.')
    values = np.asarray(track['samples'])
    u,n = values[:,5:8], values[:,8:11]
    if (np.max(np.abs(np.linalg.norm(n,axis=1)-1.))>.001
            or np.any((values[:,4]>0.) & (np.abs(np.linalg.norm(u,axis=1)-1.)>.001))
            or np.max(abs((n*u).sum(1)))>.001 or np.max(np.linalg.norm(values[:,11:],axis=1))>.15):
        raise ValueError('Invalid tracking basis.')


def adjust(prop, frame, basis, axis):
    """Match the image direction, preserving the depth component of the arm estimate."""
    samples = prop['track']['samples']
    end = prop.get('edge_hold',len(samples)-1)
    beyond = max(0,frame-end)
    frame = min(frame,end)
    row = samples[frame]
    weight = min(1.,row[4]/.70)
    if not weight:
        return basis,np.zeros(3)
    # Fade at either end of a gap. Seeking any frame must recreate the
    # same transition, independently of the direction of playback.
    for k in range(1,5):
        if ((frame>=k and not samples[frame-k][4])
                or (frame+k<=end and not samples[frame+k][4])):
            t = k/5.
            weight *= t*t*(3.-2.*t)
            break
    v,n = np.asarray(row[5:8]), np.asarray(row[8:11])
    current = basis[:,axis]
    depth = np.clip(current@n,-.985,.985)
    # A nearly end-on object is poorly constrained in a single view.
    visible = np.sqrt(1.-depth*depth)
    weight *= min(1., visible/.30)
    direction = v*visible+n*depth
    target = _unit((1.-weight)*current+weight*direction,current)
    return _swing(current,target) @ basis, np.asarray(row[11:])*weight*max(0.,1.-beyond/5.)
