"""Read back the candidate FBX in the isolated Blender export process before publication."""
from pathlib import Path
import tempfile

import numpy as np

from .file_paths import io_path


def compare(reference, actual):
    """Report maximum translation in mm, rotation in degrees and relative scale."""
    if reference.shape != actual.shape or reference.shape[-2:] != (3,4):
        raise ValueError('FBX: transform dimensions differ.')
    if not np.isfinite(reference).all() or not np.isfinite(actual).all():
        raise ValueError('FBX: invalid bone transform.')
    a = reference[..., :3].astype(float)
    b = actual[..., :3].astype(float)
    sa, sb = (np.linalg.norm(r,axis=-2,keepdims=True) for r in (a,b))
    if np.any(sa < 1.e-10) or np.any(sb < 1.e-10):
        raise ValueError('FBX: singular bone transform.')
    diff = np.linalg.norm(a/sa-b/sb,axis=(-2,-1))
    angle = 2*np.rad2deg(np.arcsin(np.minimum(1., diff/np.sqrt(8.))))
    return np.array([1000.*np.linalg.norm(reference[...,3]-actual[...,3],axis=-1).max(),
                     angle.max(), np.max(abs(sb/sa-1.))])


def _pose(scene, arm, bones, frame, props=()):
    whole = int(np.floor(frame))
    scene.frame_set(whole, subframe=float(frame-whole))
    world = arm.matrix_world
    sample = [(world @ b.matrix)[:3] for b in bones]
    sample.extend(prop.matrix_world[:3] for prop in props)
    return np.asarray(sample,dtype=np.float32)


def _bow_points(scene, prop, frame):
    """Evaluate the actual exported string and limbs, including shape key mode."""
    import bpy
    whole = int(np.floor(frame))
    scene.frame_set(whole, subframe=float(frame-whole))
    evaluated = prop.evaluated_get(bpy.context.evaluated_depsgraph_get())
    xyz = np.empty((len(evaluated.data.vertices),3),np.float32)
    evaluated.data.vertices.foreach_get('co',xyz.ravel())
    matrix = np.asarray(evaluated.matrix_world)
    return xyz @ matrix[:3,:3].T+matrix[:3,3]


def verify(path, arm, names, scratch, *, include_mesh, props=(), joints=()):
    """Release the source scene before import. The caller must be a one-shot export job."""
    import bpy
    from .blender_bake import curves
    scene = bpy.context.scene
    n = scene.frame_end-scene.frame_start+1
    fps = scene.render.fps/scene.render.fps_base
    names = sorted(names)
    if n < 1 or not names:
        raise ValueError('FBX: no character animation.')
    parents = {name:(arm.data.bones[name].parent.name if arm.data.bones[name].parent else None)
               for name in names}
    bow = (len(joints)==4 and joints[-1].startswith('RGB_Bow_Nock') or
           len(props)==1 and props[0].name.startswith('RGB_Prop_bow'))
    if joints and (not set(joints).issubset(names) or not parents[joints[0]]
                   or len({parents[j] for j in joints})!=1
                   or (include_mesh and len(props)!=(1 if bow else len(joints)))):
        raise ValueError('FBX: invalid prop hierarchy or missing mesh.')
    bow_samples = {}
    if bow and props:
        for i in np.linspace(0,n-1,min(n,7),dtype=int):
            bow_samples[i] = _bow_points(scene,props[0],scene.frame_start+i)
    with tempfile.TemporaryDirectory(dir=io_path(scratch),prefix='readback-') as tmp:
        # Keep the readback bounded even for long takes, without a second copy of the meshes.
        file = Path(tmp)/'reference.f32'
        block = min(128,n)
        bones = [arm.pose.bones[name] for name in names]
        prop_names = tuple(p.name for p in props)
        samples_per_frame = len(names)+len(props)
        with file.open('wb') as stream:
            for i in range(n):
                stream.write(_pose(scene, arm, bones, scene.frame_start+i, props).tobytes())
        del bones, arm, props
        bpy.ops.wm.read_factory_settings(use_empty=True)
        status = bpy.ops.import_scene.fbx(filepath=io_path(path),use_anim=True,
                                          anim_offset=1.,use_image_search=False,
                                          use_custom_props=False,ignore_leaf_bones=False)
        if 'FINISHED' not in status:
            raise RuntimeError('FBX: cannot reload exported animation.')
        scene = bpy.context.scene
        rigs = [obj for obj in scene.objects if obj.type=='ARMATURE']
        if len(rigs) != 1 or bool(any(obj.type=='MESH' for obj in scene.objects)) != include_mesh:
            raise ValueError('FBX: character or mesh missing after export.')
        arm = rigs[0]
        props = tuple(scene.objects.get(name) for name in prop_names)
        if any(p is None or p.type!='MESH' or not len(p.data.vertices) for p in props):
            raise ValueError('FBX: missing prop mesh.')
        if bow and joints and props:
            if (props[0].find_armature()!=arm or
                    any(props[0].vertex_groups.get(j) is None for j in joints)):
                raise ValueError('FBX: missing bow skin influences.')
        for joint,prop in (() if bow else zip(joints,props)):
            group = prop.vertex_groups.get(joint)
            if (group is None or prop.find_armature()!=arm or
                    any(abs(group.weight(v.index)-1.)>1.e-5 for v in prop.data.vertices)):
                raise ValueError('FBX: invalid prop joint binding.')
        for name,parent in parents.items():
            b = arm.data.bones.get(name)
            if b is None or (b.parent.name if b.parent else None) != parent:
                raise ValueError('FBX: bone hierarchy changed at '+name)
        read_fps = scene.render.fps/scene.render.fps_base
        if abs(read_fps-fps) > max(.001, fps*.00005):
            raise ValueError(f'FBX: expected {fps:.5f} fps, got {read_fps:.5f}.')
        if not arm.animation_data or not arm.animation_data.action:
            raise ValueError('FBX: missing animation.')
        first,last = arm.animation_data.action.frame_range
        # Blender 4.5 imports the FBX clock using integer render.fps even
        # when fps_base is 1.001. Validate the duration in seconds.
        step = scene.render.fps/fps
        bow_error = 0.
        for i,expected in bow_samples.items():
            actual = _bow_points(scene,props[0],1.+i*step)
            if actual.shape!=expected.shape or not np.isfinite(actual).all():
                raise ValueError('FBX: invalid bow mesh after import.')
            bow_error = max(bow_error,1000.*float(np.linalg.norm(expected-actual,axis=1).max()))
        if bow_error>.75:
            raise ValueError(f'FBX: bow deformation differs by {bow_error:.4f} mm.')
        if abs(first-1.)>.01 or abs(last-(1.+(n-1)*step))>.01:
            raise ValueError(f'FBX: expected frames 1–{n}, got {first:g}–{last:g}.')
        # Fractional keys are valid. Check the original frame grid separately.
        covered = np.zeros(n,bool)
        for channel in curves(arm.animation_data.action):
            if len(channel.keyframe_points)<n:
                continue
            samples = np.empty((len(channel.keyframe_points),2),np.float32)
            channel.keyframe_points.foreach_get('co',samples.ravel())
            grid_time = 1.+(samples[:,0].astype(float)-1.)/step
            rounded = np.rint(grid_time).astype(int)
            grid = (np.abs(rounded-grid_time)<.01)&(rounded>=1)&(rounded<=n)
            covered[rounded[grid]-1] = True
            if covered.all():
                break
        if not covered.all():
            raise ValueError('FBX: missing frame samples.')
        bones = [arm.pose.bones[name] for name in names]
        worst = np.zeros(3)
        with file.open('rb') as stream:
            for start in range(0,n,block):
                count = min(n-start,block)
                expected = np.frombuffer(stream.read(count*samples_per_frame*48),dtype=np.float32)
                actual = np.stack([_pose(scene,arm,bones,1.+f*step,props) for f in range(start,start+count)])
                worst = np.maximum(worst, compare(expected.reshape(count,samples_per_frame,3,4),actual))
        if (worst > [.75,.18,.004]).any():
            raise ValueError(f'FBX: max error {worst[0]:.4f} mm, {worst[1]:.4f} deg, {worst[2]:.5f} scale.')
    result = dict(frames=n, fps=read_fps, bones=len(names), prop=prop_names[0] if prop_names else None, position_mm=float(worst[0]),
                  rotation_deg=float(worst[1]), relative_scale=float(worst[2]))
    if joints:
        result['prop_joint'] = joints[0]
    if bow_samples:
        result['bow_mesh_error_mm'] = bow_error
    if bow and joints:
        result['bow_joints'] = list(joints[1:])
    elif len(joints)>1:
        result['magazine_joints'] = list(joints[1:])
    if len(prop_names)>1:
        result['magazine_meshes'] = list(prop_names[1:])
    return result
