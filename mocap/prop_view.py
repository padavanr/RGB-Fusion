"""Coloured rigid props in the same camera and depth layer as their character."""
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=6)
def _asset(kind, diameter_mm, length_cm, spacing_cm, custom=None, placement=None, magazines=0, bow=False, model_angles=None):
    from .mesh_data import adjacency
    from .retarget.prop_mesh import display_geometry
    prop = dict(kind=kind, diameter_mm=diameter_mm, length_cm=length_cm, spacing_cm=spacing_cm)
    if custom is not None:
        prop['custom'] = dict(custom)
    if placement is not None:
        prop['placement'] = dict(zip(('scale','angles','offset_cm'),placement))
    if model_angles is not None:
        prop['model_angles'] = model_angles
    if bow:
        from .retarget.bow import skin as bow_skin, string_indices
        v,f,c,influence = bow_skin(prop)
        offsets,neighbors = adjacency(f,len(v))
        keep = influence>0.
        counts = keep.sum(1)
        if (influence.shape!=(len(v),4) or np.any(counts==0) or
                not np.allclose(influence.sum(1),1.,atol=1.e-5)):
            raise ValueError('Invalid bow skin.')
        rows = np.column_stack((counts.cumsum()-counts,counts)).astype(np.uint32)
        weights = np.column_stack((np.nonzero(keep)[1],influence[keep])).astype(np.float32)
        return dict(key=('bow',kind,diameter_mm,length_cm,spacing_cm,custom,placement),
                    vertices=v,faces=f,colors=c,offsets=offsets,neighbors=neighbors,
                    rows=rows,weights=weights,strand=string_indices(prop))
    if magazines:
        from .retarget import magazine
        shell,mag = magazine.body(prop),magazine.geometry(prop)
        count,size = len(shell[0]),len(mag[0])
        v = np.concatenate([shell[0]]+[mag[0]]*magazines)
        f = np.concatenate([shell[1]]+[mag[1]+count+i*size for i in range(magazines)]).astype(np.uint32)
        c = np.concatenate([shell[2]]+[mag[2]]*magazines)
    else:
        v,f,c = display_geometry(prop)
    offsets,neighbors = adjacency(f,len(v))
    # One rigid bind weight per vertex. The GPU only needs to compute the
    # local normals once. A model transform moves the object on every draw.
    weights = np.zeros((len(v),2),np.float32)
    weights[:,1] = 1.
    if magazines:
        weights[count:,0] = np.repeat(np.arange(1,magazines+1),size)
    return dict(key=('prop',kind,diameter_mm,length_cm,spacing_cm,custom,placement,magazines,model_angles),
                vertices=v, faces=f, colors=c, offsets=offsets, neighbors=neighbors,
                rows=np.column_stack((np.arange(len(v)),weights[:,1])).astype(np.uint32),
                weights=weights)


def place(pose, frame, binding, scene=None, *, controls=False):
    """Solve in the original take first, then apply scene/camera placement once."""
    if binding is None:
        return None
    from .retarget.prop_motion import transform
    from .retarget.prop_mesh import placement_key
    anchors,prop = binding
    if prop.get('joint_sockets'):
        return (None,transform(pose,frame,anchors,prop)) if controls else None
    custom = None
    if 'custom' in prop:
        from .retarget.prop_custom import validate
        validate(prop['custom'])
        custom = tuple(sorted(prop['custom'].items()))
    placement = placement_key(prop['placement']) if 'placement' in prop else None
    magazines = 2 if 'pickup' in prop.get('reload',{}) else int('reload' in prop)
    asset = _asset(prop['kind'],prop['diameter_mm'],prop['length_cm'],prop['spacing_cm'],
                   custom,placement,magazines,'bow' in prop,
                   tuple(prop['model_angles']) if 'model_angles' in prop else None)
    matrix = transform(pose,frame,anchors,prop)
    if 'reload' in prop or 'bow' in prop:
        if 'bow' in prop:
            from .retarget import bow
            palette = bow.palette(pose,frame,anchors,prop,matrix)
        else:
            from .retarget import magazine
            old,new = magazine.preview(pose,frame,anchors,prop,matrix)
            palette = np.stack((matrix,old) if new is None else (matrix,old,new))
        if scene is not None:
            palette = np.asarray(scene) @ palette
        return asset,palette[0],palette
    if scene is not None:
        matrix = np.asarray(scene) @ matrix
    return asset,matrix


def draw(renderer, placed, camera, view):
    asset,world = placed[:2]
    if len(placed)==3:
        # World-space skin matrices already include the scene placement.
        renderer.load(asset,len(placed[2]))
        palette = placed[2].astype(np.float32)
        renderer.deform_frame(palette,palette.tobytes())
        world = None
    else:
        renderer.load(asset,1)
        renderer.deform_frame(np.eye(4,dtype=np.float32),0)
    renderer.draw(*camera,view.width(),view.height(),transform=world,clear_depth=False)


def _apply(points, matrix):
    if matrix is None:
        return points
    world = np.asarray(matrix)
    return points @ world[:3,:3].T + world[:3,3]


def mesh(placed):
    if len(placed)==3:
        return skin(placed[0],placed[2])
    asset,world = placed
    return _apply(asset['vertices'],world), asset['faces'], asset['colors']


def skin(data, pose, scene=None):
    """CPU path for platforms without a GL widget."""
    rows, weights = data['rows'], data['weights']
    indices = np.repeat(np.arange(len(rows)),rows[:,1])
    matrices = pose[weights[:,0].astype(int),:3,:]
    moved = np.einsum('ijk,ik->ij',matrices[:,:,:3],data['vertices'][indices]) + matrices[:,:,3]
    points = np.add.reduceat(moved*weights[:,1:],rows[:,0],axis=0)
    return _apply(points,scene), data['faces'], data['colors']


def software(view, painter, parts, project):
    """Depth-sort the combined scene so hands can occlude the sides of a grip."""
    import cv2
    from PySide6.QtGui import QImage
    if not parts:
        return
    offsets = np.cumsum([0]+[len(v) for v,_,_ in parts[:-1]])
    vertices = np.vstack([v for v,_,_ in parts])
    faces = np.vstack([f+int(i) for i,(_,f,_) in zip(offsets,parts)])
    colors = np.vstack([c for _,_,c in parts])
    xy,z = project(vertices)[:2]
    faces = faces[(z[faces] > .03).all(1)]
    if not len(faces):
        return
    a,b,c = vertices[faces].transpose(1,0,2)
    normals = np.cross(b-a,c-a)
    normals /= np.maximum(1.e-9,np.linalg.norm(normals,axis=1,keepdims=True))
    light = np.abs(normals @ np.array([-.45,.71,.54]))
    colors = np.clip(colors[faces[:,0]]*(105+148*light[:,None]),0,255).astype(np.uint8)
    canvas = np.zeros((view.height(),view.width(),4),dtype=np.uint8)
    pixels = np.rint(xy[faces]).astype(np.int32)
    for i in np.argsort(-z[faces].mean(1)):
        cv2.fillConvexPoly(canvas,pixels[i],(*colors[i].tolist(),255))
    painter.drawImage(0,0,QImage(canvas.data,view.width(),view.height(),QImage.Format_RGBA8888))
