"""Kinematic capsule proxy for contact with an animated character."""
import numpy as np


def mesh_samples(vertices, faces):
    """Sample actual surfaces, including long edges and broad face interiors."""
    if faces is None or not len(faces):
        return vertices
    f=np.asarray(faces)
    if len(f)>1800:
        f=f[np.linspace(0,len(f)-1,1800,dtype=int)]
    tr=vertices[f]
    lengths=np.linalg.norm(tr-np.roll(tr,1,axis=1),axis=2).max(axis=1)
    levels=np.clip(np.ceil(lengths/.032).astype(int),1,18)
    samples=[vertices if len(vertices)<=2800 else vertices[np.linspace(0,len(vertices)-1,2800,dtype=int)]]
    for n in np.unique(levels):
        tt=tr[levels==n]
        uv=np.array([(i/n,j/n) for i in range(n+1) for j in range(n+1-i)])
        if len(uv)*len(tt)>25000:
            uv=uv[np.linspace(0,len(uv)-1,max(3,25000//len(tt)),dtype=int)]
        p=tt[:,0,None,:]+uv[None,:,0,None]*(tt[:,1,None,:]-tt[:,0,None,:])+uv[None,:,1,None]*(tt[:,2,None,:]-tt[:,0,None,:])
        samples.append(p.reshape(-1,3))
    result=np.unique(np.round(np.concatenate(samples),5),axis=0)
    if len(result)>8500:
        result=result[np.linspace(0,len(result)-1,8500,dtype=int)]
    return result


def character_track(anchors, profile, source, first, held_pose, fps):
    """Build moving body capsules from the same corrected pose shown in the editor."""
    from .animation_layers import preview_frame
    roles,bind=anchors['roles'],anchors['bind']
    groups=[
        ('Hips','Spine1',.32,0),('Spine1','Spine2',.34,0),('Spine2','Neck',.31,0),
        ('Neck','Head',.16,0),('Head','Head',.235,0),
        ('LeftShoulder','RightShoulder',.20,0),('LeftUpLeg','RightUpLeg',.22,0)]
    for side,code in [('Left',1),('Right',2)]:
        def add(a,b,r):
            groups.append((side+a,side+b,r,code if a in ('ForeArm','Hand') else 0))
        add('Arm','ForeArm',.14);add('ForeArm','Hand',.115);add('Hand','Hand',.102)
        add('UpLeg','Leg',.20);add('Leg','Foot',.137);add('Foot','ToeBase',.115)
    groups=[g for g in groups if g[0] in roles and g[1] in roles]
    if not groups:
        return None
    shoulder=[bind[roles[k],:3,3] for k in ('LeftArm','RightArm') if k in roles]
    scale=np.clip(np.linalg.norm(shoulder[0]-shoulder[1]) if len(shoulder)==2 else .40,.18,.90)
    ids=np.array([[roles[g[0]],roles[g[1]]] for g in groups])
    copy={k:v for k,v in anchors.items() if not k.startswith('_')}
    free={k:v for k,v in profile.items() if k!='prop'}
    def sample(pose):
        pts=(pose[:len(bind)]@bind)[:,:3,3]
        endpoints=pts[ids].copy()
        for i,(name,_,_,_) in enumerate(groups):
            if name=='Head' and 'Neck' in roles:
                v=pts[roles['Head']]-pts[roles['Neck']]
                endpoints[i,1]+=v*(.18*scale/max(1e-8,np.linalg.norm(v)))
            elif name.endswith('Hand'):
                side=name[:-4]
                if side+'ForeArm' in roles:
                    v=pts[roles[name]]-pts[roles[side+'ForeArm']]
                    endpoints[i,1]+=v*(.17*scale/max(1e-8,np.linalg.norm(v)))
        return endpoints
    points=[sample(held_pose)]
    for f in range(first+1,min(len(source),first+int(8*fps)+1)):
        points.append(sample(preview_frame(source[f],f,copy,free)))
    return np.stack(points),np.array([g[2]*scale for g in groups]),np.array([g[3] for g in groups])


def sphere_contact(center,ball,body,radii,skip):
    """Exact sphere versus moving capsules, independent of ball mesh rotation."""
    a,b=body[:,0],body[:,1]
    d=b-a
    t=np.clip(np.sum((center-a)*d,axis=1)/np.maximum(np.sum(d*d,axis=1),1e-12),0.,1.)
    delta=center-(a+t[:,None]*d)
    distance=np.linalg.norm(delta,axis=1)
    depth=ball+radii-distance
    depth=np.where(skip,-np.inf,depth)
    j=int(np.argmax(depth))
    if depth[j]<=0.:
        return None
    normal=delta[j]/distance[j] if distance[j]>1.e-9 else np.array([0.,1.,0.])
    return depth[j],normal,center-ball*normal,j,t[j]


def deepest_contact(points, body, radius, center, bound, skip):
    """Return deepest sampled surface-to-capsule contact."""
    a,b=body[:,0],body[:,1]
    d=b-a
    denom=np.maximum(np.einsum('ij,ij->i',d,d),1e-12)
    hit=None
    for j in range(len(radius)):
        if skip[j]:
            continue
        v=center-a[j]
        u=np.clip(v@d[j]/denom[j],0.,1.)
        delta=v-u*d[j]
        reach=radius[j]+bound
        if delta@delta>reach*reach:
            continue
        rel=points-a[j]
        t=np.clip(rel@d[j]/denom[j],0.,1.)
        v=rel-t[:,None]*d[j]
        ds=np.einsum('ij,ij->i',v,v)
        i=int(np.argmin(ds))
        if ds[i]>=radius[j]**2:
            continue
        depth=radius[j]-np.sqrt(ds[i])
        if hit is None or depth>hit[0]:
            normal=v[i]/np.sqrt(ds[i]) if ds[i]>1e-12 else delta/max(1e-6,np.linalg.norm(delta))
            if np.linalg.norm(normal)<.7:
                normal=np.array([1.,0.,0.])
            hit=depth,normal,points[i],j,t[i]
    return hit
