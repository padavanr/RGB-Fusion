"""Monotone retiming of measured finger rotations at a change of grasp."""
import numpy as np

from .finger_fit import _triangle_distance
from .grip_alignment import _unit


def _gap(points, faces, line, radius):
    # A full triangle straddling a cap is conservative: it can reduce the
    # clearance estimate but cannot hide an intersection inside the shaft.
    axis = line[3:6]
    u = _unit(np.cross(axis,np.eye(3)[np.argmin(abs(axis))]))
    x,y,z = ((points-line[:3]) @ np.stack((u,np.cross(axis,u),axis),axis=1)).T
    half = .5*line[6]
    d2 = (x*x+y*y)[abs(z)<=half].min(initial=np.inf)
    if faces is not None and len(faces):
        if abs(z).max()>half:
            ends = z[faces]
            faces = faces[(ends.min(1)<=half)&(ends.max(1)>=-half)]
        if len(faces):
            tri = _triangle_distance(np.array([[x,y]]),faces)
            d2 = min(d2,float(tri.min()))
    return np.sqrt(d2)-radius


def fit(anchors, hand, pose, fingers, arm, i, t, lines, radii):
    """Keep the original joint arcs and both endpoints of every interval.

    Where pads intersect the moving surface, try opening earlier or closing
    later. One speed curve per interval avoids an independent jittering pose
    per sample. Do not worsen a previous contact to rescue another finger.
    """
    cache = anchors['_contacts']
    faces = cache.get('finger_faces',{}).get(hand)
    palette,skin = cache['surface'][2][hand]
    inverse = np.linalg.inv(anchors['bind'])

    def trial(rows,speed):
        f = t[rows]
        blend = f + speed*f*(1.-f)
        world,local = pose(i[rows],f,corrections={j:r[rows] for j,r in arm.items()},
                           finger_time=dict.fromkeys(fingers,blend))
        gaps = []
        for n,k in enumerate(rows):
            moved = [world[j][n] @ inverse[j] if j<len(inverse) else np.eye(4) for j in palette]
            xyz = skin @ np.array(moved)[:,:3].transpose(0,2,1).reshape(-1,3)
            gaps.append(_gap(xyz,faces,lines[k],radii[k]))
        return np.array(gaps),local

    gap,local = trial(np.arange(len(i)),0.)
    for frame in np.unique(i[gap<.00006]):
        rows = np.flatnonzero(i==frame)
        for speed in (.25,-.25,.55,-.55,.9,-.9):
            candidate,change = trial(rows,speed)
            if (candidate.min()>gap[rows].min()+.00001
                    and np.all(candidate>=np.minimum(gap[rows],.00006)-1.e-6)):
                gap[rows] = candidate
                for j in fingers:
                    local[j][rows] = change[j]
                if candidate.min()>=.00006:
                    break
    # Include changing finger arcs in the FBX. An Euler reader can otherwise
    # interpolate through the handle even if the quaternion path is clear.
    output = {}
    for j in fingers:
        mat = local[j]
        moving = (i[1:]==i[:-1]) & (np.max(abs(np.diff(mat,axis=0)),axis=(1,2))>1.e-4)
        mask = np.isin(i,i[1:][moving])
        if mask.any():
            output[j] = mask,mat[mask]
    return output
