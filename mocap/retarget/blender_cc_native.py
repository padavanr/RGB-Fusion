"""Experimental CC native bone+raw corrective animation for one FBX export."""
import numpy as np


def read_native_track(path, frames):
    """Strict complete canonical values; legacy shape-only clipping is unchanged."""
    from ..face_rig import CHANNELS
    from .file_paths import io_path
    from pathlib import Path
    from zipfile import ZipFile
    path=Path(io_path(path))
    limit=64*1024**2
    if not 0 < frames <= limit//(4*len(CHANNELS)) or path.stat().st_size>limit:
        raise ValueError('Native CC face track exceeds the bounded size.')
    with ZipFile(path) as archive:
        if sum(item.file_size for item in archive.infolist())>limit:
            raise ValueError('Native CC face track exceeds the bounded size.')
    with np.load(path,allow_pickle=False) as data:
        names,weights=data['channels'],data['weights']
    if (names.ndim!=1 or names.dtype.kind!='U' or len(names)!=len(CHANNELS)
            or set(names.tolist())!=set(CHANNELS) or weights.shape!=(frames,len(CHANNELS))
            or weights.dtype.kind not in 'fiu' or not np.isfinite(weights).all()
            or np.any((weights<0)|(weights>1))):
        raise ValueError('Native CC requires a complete canonical track with finite coefficients in [0,1].')
    return names.tolist(),weights.astype(np.float32,copy=False)


def bake_native_face(arm, objects, path, start, end, plan, protected, report,
                     *, explicit_profile=None):
    """Key exactly three previously neutral undriven bones and raw correctives.

    Caller must validate_bound_native on the original raw loaded rig before
    scene placement changes. Body action is retained; no saved project changed.
    """
    from mathutils import Quaternion
    from ..face_rig import CHANNELS, validate_profile
    from .blender_face import bake_face
    from .blender_bake import curves
    from .custom_face import rig_names, signals
    from .cc_native import sample_native
    names = set(plan['bones'])
    if names & set(protected) or len(names) != 3:
        raise ValueError('Native CC facial bones overlap the body animation.')
    profile = validate_profile(plan['profile'], rig_names(objects))
    if explicit_profile is not None and validate_profile(explicit_profile, rig_names(objects), ()) != profile:
        raise ValueError('Experimental native CC uses only its original corrective mapping; use normal FBX import for custom face mapping.')
    channels, values = read_native_track(path, end-start+1)
    if len(channels) != len(CHANNELS) or set(channels) != set(CHANNELS):
        raise ValueError('Native CC face needs the complete canonical expression track.')
    animation = arm.animation_data
    if animation is None or animation.action is None:
        raise ValueError('Native CC export requires a body animation action.')
    bag = curves(animation.action)
    used = {c.data_path for c in bag} | {c.data_path for c in animation.drivers}
    for name in names:
        pb = arm.pose.bones[name]
        attrs = ('location','rotation_axis_angle','rotation_euler','rotation_quaternion','scale')
        if (any(pb.path_from_id(attr) in used for attr in attrs)
                or any(not c.mute and c.influence > 0 for c in pb.constraints)
                or not np.allclose(np.array(pb.matrix_basis), np.eye(4), atol=1e-5, rtol=0)):
            raise ValueError('Native CC facial bone is already animated or driven: '+name)
    # Resolve all data first, not partially animate a rig on malformed input.
    mapped = {k[0]:np.clip(v,0,1) for k,v in signals(profile, channels, values).items() if k[1]=='morph'}
    poses = [sample_native(plan, dict(zip(channels, row))) for row in values]
    def key(data_path, samples):
        source=np.asarray(samples,dtype=np.float32)
        for i,col in enumerate(source.T):
            c=bag.new(data_path,index=i)
            points=c.keyframe_points;points.add(len(col))
            points.foreach_set('co',np.column_stack((np.arange(start,end+1),col)).astype(np.float32).ravel())
            for k in points:k.interpolation='LINEAR'
            c.update()
    for name in sorted(names):
        pb=arm.pose.bones[name];q=[]
        for pose in poses:
            value=Quaternion(pose[name]['rotation'])
            if q and value.dot(Quaternion(q[-1]))<0:value.negate()
            q.append(tuple(value))
        pb.rotation_mode='QUATERNION'
        key(pb.path_from_id('rotation_quaternion'),q)
        key(pb.path_from_id('location'),[pose[name]['location'] for pose in poses])
    checks=bake_face(objects,path,start,end,report,mapped=mapped)
    report('Face: experimental native CC facial bones plus original raw corrective keys')
    return names, checks