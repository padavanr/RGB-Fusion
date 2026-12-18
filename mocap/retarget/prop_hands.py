"""Bind-space prop sockets and local finger rotations for an untracked handle."""
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from .file_paths import io_path
from .full_body_ik import _basis as _rotation, _quat, _swing, _turn
from .fusion_fingers import _DIGITS, _basis, _segment
from .fusion_handle import _unit, fit_handle, handle_frame


def _mesh(anchors):
    """Unpack the optional preview. Its vertex positions already use bind space."""
    if not anchors.get('folder'):
        return None
    try:
        path = Path(io_path(Path(anchors['folder'])/'preview.npz'))
        with np.load(path, allow_pickle=False) as data:
            p, rows, pairs = (data[key] for key in ('vertices','rows','weights'))
            faces = data.get('faces', np.empty((0,3), int))
        if (p.ndim != 2 or p.shape[1] != 3 or rows.shape != (len(p),2)
                or pairs.ndim != 2 or pairs.shape[1] != 2 or not len(pairs)
                or rows.dtype.kind not in 'ui' or np.any(rows[:,1]<0)
                or rows[:,1].sum() != len(pairs) or np.any(rows[:,1]>len(pairs))
                or not np.array_equal(rows[:,0],np.cumsum(rows[:,1])-rows[:,1])
                or not np.isfinite(p).all() or not np.isfinite(pairs).all()
                or np.any(pairs[:,1]<0.) or np.any(pairs[:,1]>1.)):
            return None
        if (faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'ui'
                or np.any(faces<0) or np.any(faces>=len(p))):
            faces = np.empty((0,3), int)
        vertices = np.repeat(np.arange(len(p)),rows[:,1].astype(int))
        ids = pairs[:,0].astype(int)
        peak = np.zeros(len(p))
        np.maximum.at(peak,vertices,pairs[:,1])
        strongest = (pairs[:,1] == peak[vertices]) & (pairs[:,1] > .15)
        owner = np.full(len(p), -1, int)
        owner[vertices[strongest]] = ids[strongest]
        return p, faces, vertices, ids, pairs[:,1], owner
    except (OSError, EOFError, KeyError, TypeError, ValueError, BadZipFile):
        return None


def _pad(mesh, chain, roles):
    """Reduce the preview to the same three-link skin used by the Rod fitter."""
    if mesh is None:
        return None, {}
    p, faces, vertices, ids, weights, owner = mesh
    bones = [roles[name] for _,name,_ in chain]
    keep = np.isin(owner, bones)
    if not keep.any():
        return None, {}
    remap = np.cumsum(keep)-1
    w = np.zeros((keep.sum(),len(chain)))
    for j,bone in enumerate(bones):
        use = (ids==bone) & keep[vertices]
        np.add.at(w[:,j], remap[vertices[use]], weights[use])
    triangles = remap[faces[keep[faces].all(axis=1)]]
    sample = (p[keep], w, [triangles])
    # Estimate the distal segment from the outer quarter of the pad. Native
    # FBX tails may point across a finger or be missing entirely in a take.
    _, name, root = chain[-1]
    points = sample[0][w[:,-1]>=.5]
    if len(points) >= 6:
        distance = np.linalg.norm(points-root,axis=1)
        valid = distance <= 2.5*np.median(distance)
        if valid.sum() >= 6:
            tip = points[valid & (distance>=np.percentile(distance[valid],75))]
            return sample, {name:np.median(tip,axis=0)}
    return sample, {}


def _knuckles(anchors, side, chains, wrist):
    """Use mapped roots first. Fit missing lanes across the remaining knuckles."""
    roots = {j:c[0][2] for j,c in enumerate(chains[1:]) if c}
    if len(roots)>=2:
        lo, hi = min(roots), max(roots)
        step = (roots[hi]-roots[lo])/(hi-lo)
        points = np.array([roots.get(j, roots[lo]+(j-lo)*step) for j in range(4)])
        if np.linalg.norm(np.cross(step,points[1:3].mean(0)-wrist)) > 1.e-8:
            return points

    # A body-only palette has no knuckle landmarks. Estimate palm length
    # from the forearm and orient the thumb side towards the body's front.
    roles, bind = anchors['roles'], anchors['bind']
    def point(name, default):
        return bind[roles[name],:3,3] if name in roles else default

    forearm = wrist-point(side+'ForeArm', wrist)
    length = np.linalg.norm(forearm)
    forward = _unit(forearm if length>1.e-6 else bind[roles[side+'Hand'],:3,1])
    span = length if length>1.e-6 else .26
    across = point('LeftShoulder',np.array([1.,0.,0.]))-point('RightShoulder',np.zeros(3))
    up = point('Neck',np.array([0.,1.,0.]))-point('Hips',np.zeros(3))
    thumb = chains[0][0][2]-wrist if chains[0] else np.cross(across,up)
    normal = np.cross(forward,thumb)
    if np.linalg.norm(normal)<1.e-7:
        normal = np.cross(forward,np.eye(3)[np.argmin(abs(forward))])
    radial = _unit(np.cross(normal,forward))
    return wrist+span*(.36*forward+np.linspace(.13,-.13,4)[:,None]*radial)


def _curl(anchors, mesh, chains, axes, grip):
    bind, roles = anchors['bind'], anchors['roles']
    rotations = {}
    for digit,chain in enumerate(chains):
        if len(chain)<2:
            continue
        sample, tips = _pad(mesh,chain,roles)
        segments = np.array([_segment(chain,j,None,tips,roles,np.eye(3)) for j in range(len(chain))])
        if np.min(np.linalg.norm(segments,axis=1))<1.e-7:
            continue
        goal = _unit(segments)[None].copy()
        fit_handle(goal,digit,chain,segments,axes,grip,sample=sample)
        pole = axes[1] if digit else axes[2]
        parent = np.eye(3)
        for (_,name,_), segment, direction in zip(chain,segments,goal[0]):
            turn = _basis(direction,pole) @ _basis(segment,pole).T
            if np.linalg.det(turn)<.99:
                turn = _swing(_unit(segment),direction)
            # The fitter returns absolute turns in bind coordinates. A
            # local key inherits the previous phalanx's rotation once.
            bone = _rotation(bind[roles[name],:3,:3])
            rotations[name] = _quat(bone.T @ parent.T @ turn @ bone)
            parent = turn
    return rotations


def prepare(anchors, diameter_mm, only=None, *, reuse=None):
    """Return {hand: (bind-space socket, local WXYZ rotations from bind)}.

    Multiply the socket by the hand's skin matrix to get its world transform.
    +Y runs toward the thumb, +Z toward the knuckles, +X completes the frame.
    """
    diameter = float(diameter_mm)
    if not 12. <= diameter <= 70.:
        raise ValueError('Handle diameter must be in the range 12–70 mm.')
    roles, bind = anchors['roles'], anchors['bind']
    if '_prop_skin' not in anchors:
        anchors['_prop_skin'] = (_mesh(anchors) if any(name.startswith(('LeftHand','RightHand'))
                                  and name.endswith('2') for name in roles) else None)
    mesh = anchors['_prop_skin']
    result = {}
    for side, sign in (('Left',1.),('Right',-1.)):
        hand = side+'Hand'
        if hand not in roles or (only and hand!=only):
            continue
        wrist = bind[roles[hand],:3,3]
        chains = []
        for digit in _DIGITS:
            chain = []
            for j in range(3):
                name = hand+digit+str(j+1)
                if name not in roles:
                    break
                chain.append((j,name,bind[roles[name],:3,3]))
            chains.append(chain)
        roots = _knuckles(anchors,side,chains,wrist)
        center, axis = handle_frame(wrist,roots,sign,diameter)
        forward = _unit(roots[1:3].mean(0)-wrist)
        x = _unit(np.cross(axis,forward))
        inward = -sign*x
        axes = forward, sign*_unit(np.cross(inward,forward)), inward
        socket = np.eye(4)
        socket[:3,:3] = np.column_stack((x,axis,np.cross(x,axis)))
        socket[:3,3] = center
        grip = np.ones(1), center, axis, np.linalg.norm(roots[0]-roots[3]), diameter*.0005
        result[hand] = socket, reuse if reuse is not None else _curl(anchors,mesh,chains,axes,grip)
    return result


def release(anchors, hand, fitted, weight, diameter_mm):
    """Open the supporting hand as its wrist moves to/from the free stance.

    Return a local target plus its influence over the source animation.
    The timing weight is eased by prop_motion and runs in either direction.
    """
    socket, closed = fitted
    if weight >= 1.:
        return closed, 1.
    fade = min(1., max(0., (weight-.43)/.33))
    if not fade or not closed:
        return {}, 0.
    # A thin grip folds the fingertips well past the cylinder centreline.
    # Begin unwinding immediately, before the retreating palm pulls them
    # through the shaft. With a wide grip there is room for a slower curl.
    open_by = min(1., (1.-weight)*np.clip(175./(diameter_mm+7.),3.,9.))
    identity = np.array([1.,0.,0.,0.])
    target = {name:_unit(q+open_by*(identity-q)) for name,q in closed.items()
              if not name.startswith(hand+'Thumb')}

    # The bind thumb may point through the shaft. Swing its tip away first,
    # about the same handle axis for each joint, then fade to the free pose.
    axis = socket[:3,1]*(-1. if hand=='LeftHand' else 1.)
    spread = min(1., (1.-weight)*12.)
    parent = np.eye(3)
    for j, angle in enumerate((12.,20.,8.), 1):
        name = hand+'Thumb'+str(j)
        if name not in closed:
            break
        bone = _rotation(anchors['bind'][anchors['roles'][name],:3,:3])
        joint = parent @ bone
        q = closed[name]
        curl = _turn(_unit(q[1:])*2.*np.arccos(np.clip(q[0],0.,1.)))
        swing = _turn(axis*np.deg2rad(angle)*spread)
        target[name] = _quat(joint.T @ swing @ joint @ curl)
        parent = joint @ curl @ bone.T
    return target, fade*fade*(3.-2.*fade)


def passage(anchors, hand, socket, target, orientation, goal, weight, *, surface=None):
    """Keep the shaft in the opening between the thumb and the fingers.

    The wrist's straight path to its free stance can cross the shaft during
    a backswing. Guide the socket along the palm normal while it is close.
    """
    if weight >= 1. or (weight <= .1 and surface is None):
        return goal
    point, turn, strength = goal
    bind = anchors['bind'][anchors['roles'][hand]]
    inverse = _rotation(bind[:3,:3]).T
    seated = _rotation(orientation) @ inverse
    current = _rotation(turn) @ inverse
    offset = point-target+(current-seated) @ (socket[:3,3]-bind[:3,3])
    normal, _, forward = (seated @ socket[:3,:3]).T
    if hand=='RightHand':
        normal = -normal
    # Allow sliding along the actual shaft. Across it, widen the exit
    # gradually as the fingers straighten and blend back to the free arm.
    radial, along = offset @ normal, offset @ forward
    t = 1.-weight
    out = max(radial, min(.24*t,.106))
    # Keep the trailing thumb clear on a thrust. On the other side the
    # long fingers unfold more quickly and allow a wider departure angle.
    room = .34*out+.23*t*t
    change = normal*(out-radial)+forward*(np.clip(along,-room,.04*out)-along)
    fade = max(0.,min(1., (weight-.1)/.58))
    result = point+change*(fade*fade*(3.-2.*fade)), turn, strength
    if surface is not None:
        from .prop_surface import passage_surface
        return passage_surface(anchors,hand,socket,target,orientation,result,**surface)
    return result
