"""Refine a bind-space cylindrical grasp against the placed prop's real triangles."""
from itertools import product

import numpy as np

from .full_body_ik import _basis, _quat, _turn
from .prop_hands import _DIGITS, _mesh, _pad
from .prop_mesh import geometry


def _surface(vertices, faces, local, *, passage=False):
    """Scan a small box in socket space. Paired hits work for either winding.

    Each ray parallel to X samples one YZ pixel. Winding counts preserve
    overlapping pieces, gaps and holes including the end of a short grip.
    Keep the scratch grid and triangle work bounded for imported meshes.
    """
    step = .0035 if passage else .0015
    size = 137
    origin = np.array([68.117,68.203,68.309])
    points = ((vertices-local[:3,3]) @ local[:3,:3])/step+origin
    a,b,c = points[faces].transpose(1,0,2)
    lo = np.ceil(np.minimum(np.minimum(a,b),c)[:,1:]).clip(0,size).astype(int)
    hi = np.floor(np.maximum(np.maximum(a,b),c)[:,1:]).clip(-1,size-1).astype(int)
    u,v = b-a,c-a
    area = u[:,1]*v[:,2]-v[:,1]*u[:,2]
    height,width = np.maximum(0,hi+1-lo).T
    counts = np.where(abs(area)>1.e-9,height*width,0)
    total = int(counts.sum())
    if not 1<=total<=1_000_000:
        return None
    ids = np.repeat(np.arange(len(a)),counts)
    offsets = np.arange(total)-np.repeat(np.cumsum(counts)-counts,counts)
    y = lo[ids,0]+offsets//width[ids]
    z = lo[ids,1]+offsets%width[ids]
    dy,dz = y-a[ids,1],z-a[ids,2]
    s = (dy*v[ids,2]-dz*v[ids,1])/area[ids]
    t = (dz*u[ids,1]-dy*u[ids,2])/area[ids]
    valid = (s>=0.)&(t>=0.)&(s+t<=1.)
    x = a[ids,0]+s*u[ids,0]+t*v[ids,0]
    x = np.ceil(x[valid]).clip(0,size).astype(int)
    hits = np.zeros((size+1,size,size),np.int32)
    np.add.at(hits,(x,y[valid],z[valid]),np.sign(area[ids[valid]]).astype(int))
    np.cumsum(hits,axis=0,out=hits)
    inside = (hits[:-1]!=0)&(hits[:-1]!=hits[-1])
    if not inside.any() or inside.all():
        return None

    # Signed, linearly sampled distance in mm. A Manhattan transform gives
    # a continuous penalty on both sides, including inside the handle.
    dist = np.full(inside.shape,size,np.float32)
    for axis in range(3):
        q = inside.swapaxes(axis,0)
        edge = q[:-1]!=q[1:]
        d = dist.swapaxes(axis,0)
        d[:-1][edge] = .5
        d[1:][edge] = .5
    for axis in range(3):
        d = dist.swapaxes(axis,0)
        for sweep in (d,d[::-1]):
            for i in range(1,len(d)):
                np.minimum(sweep[i],sweep[i-1]+1.,out=sweep[i])
    dist[inside] *= -1.
    field = dist.ravel()*(step*1000.)

    def gap(xyz):
        grid = xyz/step+origin
        p = grid.clip(0.,size-1.00001)
        cells = p.astype(np.int32)
        x,y,z = np.moveaxis(cells,-1,0)
        i = (x*size+y)*size+z
        u,v,w = np.moveaxis(p-cells,-1,0)
        def plane(i):
            return ((1.-v)*((1.-w)*field[i]+w*field[i+1])
                     +v*((1.-w)*field[i+size]+w*field[i+size+1]))
        return (1.-u)*plane(i)+u*plane(i+size*size)+np.abs(grid-p).sum(-1)*(step*1000.)
    return gap


def _digit(sample, roots, absolute, socket, gap, thumb):
    """Factor linear blend skinning into one small product per candidate."""
    vertices,weights,faces = sample
    fixed = (roots[0]-socket[:3,3]+(vertices-roots[0])*(1.-weights.sum(1,keepdims=True))) @ socket[:3,:3]
    links = weights[...,None]*(vertices[:,None]-roots)
    downstream = np.cumsum(weights[:,::-1],axis=1)[:,::-1]
    links[:,:-1] += downstream[:,1:,None]*np.diff(roots,axis=0)
    placed = socket[:3,:3].T @ absolute
    xyz = np.einsum('kij,nkj->nki',placed,links)
    # A vertex-only fit can miss a corner entering the centre of a triangle.
    # Barycentres share the same linear transform as their three vertices.
    tri = faces[0]
    coeff = np.column_stack((xyz.reshape(len(vertices),-1),fixed,weights[:,-1]))
    if len(tri):
        edges = np.stack((tri,tri[:,[1,2,0]]),axis=-1).reshape(-1,2)
        i,j = edges.T
        long = (i<j)&(np.sum((vertices[i]-vertices[j])**2,axis=1)>.006**2)
        coeff = np.concatenate((coeff,coeff[tri].mean(1),coeff[edges[long]].mean(1)))
    digit = len(roots)
    if len(coeff)>3072:
        coeff = coeff[::int(np.ceil(len(coeff)/3072))]
    skin = coeff[:,:-4].T.copy()
    fixed = coeff[:,-4:-1].copy()
    distal = coeff[:,-1]>.5
    if not distal.any():
        return None

    def bends(angles):
        # Each flexion is absolute about socket Y. Limited spread at the
        # base helps a thumb wrap under a projecting guard or a short grip.
        c,s = np.cos(angles),np.sin(angles)
        x,y = c[:,-2],s[:,-2]
        u,v = c[:,-1],s[:,-1]
        rotation = np.stack((u,-v*x,v*y,v,u*x,-u*y,np.zeros(len(v)),y,x),axis=1)
        rotation = rotation.reshape(-1,3,3)
        r = np.zeros((len(angles),digit,3,3))
        r[:,:,0,0] = r[:,:,2,2] = c[:,:digit]
        r[:,:,1,1] = 1.
        r[:,:,0,2] = s[:,:digit]
        r[:,:,2,0] = -s[:,:digit]
        return rotation[:,None] @ r

    tip_axis = skin[:,distal].mean(1)
    tip_origin = fixed[distal].mean(0)
    def transform(angles):
        return bends(angles).transpose(0,2,1,3).reshape(-1,digit*3)

    def distances(angles, bank):
        parts,offset,_ = bank
        rotation = transform(angles)
        p = (rotation @ parts).reshape(len(angles),3,-1).transpose(0,2,1)
        return gap(p+offset)

    def cost(angles, bank):
        d = distances(angles,bank)
        # Leave one voxel of clearance for small corners between samples.
        cut = np.maximum(1.6-d,0.)**2
        tip = d[:,bank[2]].min(1)
        delta = np.rad2deg(angles)
        # A short foregrip can sit underneath another solid part. Avoid
        # reaching upwards around that part in place of gripping the shaft.
        center = (transform(angles) @ tip_axis).reshape(-1,3)+tip_origin
        far = np.maximum(0.,np.linalg.norm(center[:,[0,2]],axis=1)*1000.-42.)
        high = np.maximum(0.,center[:,1]*1000.-48.)
        return (90.*cut.max(1)+510.*cut.mean(1)+np.maximum(tip-1.7,0.)**2
                +.3*far**2+.15*high**2
                +.004*np.sum(delta[:,:digit]**2,axis=1)+.012*np.sum(delta[:,digit:]**2,axis=1))

    full = skin,fixed,distal
    original = np.zeros(digit+2)
    if cost(original[None],full)[0]<.02:
        return None
    def focus(angles, width):
        # Keep possible contacts and a regular subset covering the rest
        # of the finger. Re-evaluate the exact sample before committing.
        d = distances(angles[None],full)[0]
        active = (d<=d.min()+width) | (distal & (d<=d[distal].min()+width))
        active[::max(1,len(active)//150)] = True
        return skin[:,active].copy(),fixed[active],distal[active]

    flex = np.asarray(list(product((-1.,0.,1.),repeat=digit)))
    spread = np.asarray(list(product((-1.,0.,1.),repeat=2)))
    steps = np.concatenate((np.pad(flex,((0,0),(0,2))),np.pad(spread,((0,0),(digit,0)))))
    limit = np.deg2rad([28.]*digit+([43.,43.] if thumb else [9.,9.]))
    def refine(best, bank):
        for step in (12.,6.,3.,1.5,.75,.375):
            if step in (6.,1.5,.375):
                bank = focus(best,step+1.)
            candidates = np.clip(best+np.deg2rad(step)*steps,-limit,limit)
            best = candidates[cost(candidates,bank).argmin()]
        return best

    bank = focus(original,2.)
    if thumb:
        directions = np.asarray(list(product((-24.,-12.,0.,12.,24.),(-30.,-15.,0.,15.,30.),(-40.,-30.,-15.,0.,15.,30.,40.))))
        directions = np.column_stack((np.repeat(directions[:,:1],digit,axis=1),directions[:,1:]))
        angles = np.deg2rad(directions)
        rough = cost(angles,bank)
        seeds = [angles[np.where(side,rough,np.inf).argmin()] for side in (angles[:,-1]<0.,angles[:,-1]>=0.)]
        solutions = np.stack([refine(seed,bank) for seed in seeds])
        best = solutions[cost(solutions,full).argmin()]
    else:
        best = refine(original,bank)
    if not best.any() or cost(np.stack((original,best)),full).argmin()==0:
        return None
    return socket[:3,:3] @ bends(best[None])[0] @ placed


def fit(anchors,hand,fitted,prop,local,diameter_mm):
    """Preserve the chosen socket and tune only mapped finger flexion."""
    socket,closed = fitted
    if not closed:
        return fitted
    mesh = anchors['_prop_skin'] if '_prop_skin' in anchors else _mesh(anchors)
    if mesh is None:
        return fitted
    vertices,faces,_ = geometry(prop)
    gap = _surface(vertices,faces,local)
    if gap is None:
        return fitted
    # Avoid snapping to a different component when the requested axis is
    # in empty space or the mesh has no usable surface around the grip.
    if gap(np.zeros((1,3)))[0] > .5*diameter_mm:
        return fitted
    result = dict(closed)
    bind,roles = anchors['bind'],anchors['roles']
    for digit in _DIGITS:
        chain = []
        for j in range(3):
            name = hand+digit+str(j+1)
            if name not in closed or name not in roles:
                break
            chain.append((j,name,bind[roles[name],:3,3]))
        if len(chain)<2:
            continue
        sample,_ = _pad(mesh,chain,roles)
        if sample is None:
            continue
        bones = _basis(bind[[roles[name] for _,name,_ in chain],:3,:3])
        absolute = []
        parent = np.eye(3)
        for bone,(_,name,_) in zip(bones,chain):
            q = closed[name]
            angle = 2.*np.arctan2(np.linalg.norm(q[1:]),q[0])
            turn = _turn(q[1:]*angle/max(1.e-12,np.linalg.norm(q[1:])))
            parent = parent @ bone @ turn @ bone.T
            absolute.append(parent)
        roots = np.array([p for _,_,p in chain])
        turns = _digit(sample,roots,np.stack(absolute),socket,gap,digit=='Thumb')
        if turns is not None:
            parent = np.eye(3)
            for turn,bone,(_,name,_) in zip(turns,bones,chain):
                result[name] = _quat(bone.T @ parent.T @ turn @ bone)
                parent = turn
    return socket,result


def passage_surface(anchors, hand, socket, target, orientation, goal, *, prop, local, posed, fingers, amount):
    """Clear the actual grip and nearby body as a support hand opens or returns.

    Evaluate the current skin in the *target* wrist frame, before arm IK.
    The adjacent free frames can still touch an overhang at zero grip weight.
    """
    from .animation_layers import _pose
    from .prop_mesh import placement_key
    mesh = anchors.get('_prop_skin')
    if mesh is None:
        return goal
    point,turn,strength = goal
    roles = anchors['roles']
    wrist = roles[hand]
    bind = anchors['bind'][wrist]
    seated = _basis(orientation) @ _basis(bind[:3,:3]).T
    center = target+seated @ (socket[:3,3]-bind[:3,3])
    frame = seated @ socket[:3,:3]
    if np.linalg.norm(point-center)>.42:
        return goal
    key = (prop['custom']['data'],prop['kind'],prop['length_cm'],prop['spacing_cm'],
           placement_key(prop['placement']) if 'placement' in prop else None,local.tobytes())
    cache = anchors.setdefault('_prop_passage',{})
    if hand not in cache or cache[hand][0]!=key:
        v,f,_ = geometry(prop)
        gap = _surface(v,f,local,passage=True)
        p,_,vertices,indices,weights,owner = mesh
        keep = np.isin(owner,[i for role,i in roles.items() if role.startswith(hand)])
        use = keep[vertices]
        ids = vertices[use]
        bones = indices[use]
        if not len(ids) or bones.min()<0 or bones.max()>=len(posed):
            return goal
        rows = np.r_[0,np.flatnonzero(np.diff(ids))+1]
        weighted = np.column_stack((p[ids],np.ones(len(ids))))*weights[use,None]
        cache[hand] = key,gap,weighted,bones,rows
    _,gap,weighted,bones,rows = cache[hand]
    if gap is None:
        return goal
    skin = _pose(posed,0,anchors,fingers) if fingers else posed
    current = skin[wrist] @ bind
    xyz = np.add.reduceat(np.einsum('vij,vj->vi',skin[bones,:3],weighted),rows,axis=0)
    turn_to = _basis(current[:3,:3]) @ _basis(turn).T @ frame
    points = (xyz-current[:3,3]) @ turn_to + (point-center) @ frame
    # FK interpolation sweeps the fingers inside the chord between two
    # samples. Leave extra room while the wrist is turning fastest, then
    # taper the clearance to let the fingers close around the grip.
    margin = 3.+4.*(1.-amount)+40.*amount*(1.-amount)
    d = gap(points)
    if d.min()>=margin:
        return goal
    # A bent thumb can pass beneath the overhang while the fingers move
    # outward along the palm normal. Prefer a small shift to either motion.
    direction = 1. if hand=='LeftHand' else -1.
    options = np.array(list(product((0.,4.,8.,12.,16.,24.,32.,40.,48.,56.,64.,72.,84.,96.),
                                    (0.,-5.,-10.,-16.,-24.,-32.,-44.,-56.))))
    offsets = np.column_stack((direction*options[:,0],options[:,1],np.zeros(len(options))))
    # A glove which starts above a short grip has to descend to the grip
    # before it can wrap around it. Prefer this path to crossing a lip.
    seat = point+_basis(turn) @ _basis(bind[:3,:3]).T @ (socket[:3,3]-bind[:3,3])
    height = ((seat-center) @ frame[:,1])*1000.
    level = np.clip((amount-.65)/.15,0.,1.)
    near = np.flatnonzero(d<.0)
    index = np.unique(np.r_[d.argmin(),near[::max(1,len(near)//70)],np.arange(0,len(d),max(1,len(d)//300))])
    def choose(delta,active):
        clearance = gap(points[active][None]+delta[:,None]*.001).min(1)
        cost = (240.*np.maximum(margin-clearance,0.)**2+np.sum(delta**2,axis=1)
                +4.*max(0.,1.-amount*2.)*delta[:,1]**2
                +32.*level*np.maximum(0.,height+delta[:,1])**2)
        return delta[cost.argmin()]
    change = choose(offsets,index)
    trial = gap(points+change*.001)
    if trial.min()<margin-1.:
        low = np.flatnonzero(trial<margin)
        index = np.unique(np.r_[index,trial.argmin(),low[::max(1,len(low)//300)]])
        change = choose(offsets,index)
    return point+frame @ change*.001,turn,strength
