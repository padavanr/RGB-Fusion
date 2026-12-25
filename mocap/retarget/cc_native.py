"""Experimental opt-in CC raw corrective blendshapes + authored facial bones.

Single channel exactly interpolates the validated exporter-sidecar bone pose.
Compound same-bone rotations use an explicit order-independent log-space blend.
This is Fusion's prototype convention, not a purported Reallusion mixer oracle.
No shape coordinates, rest skeleton, parent transforms, or input files mutated.
"""
from collections.abc import Mapping
import hashlib
import json
import math
import re
from numbers import Real

_SCHEME='cc-authored-raw-correctives+log-rotation-v1'
_BONES={'CC_Base_JawRoot','CC_Base_L_Eye','CC_Base_R_Eye'}


def _log(v):
    # Unit quaternion wxyz -> shortest axis-angle rotation vector (radians).
    w,x,y,z=map(float,v)
    if w<0:w,x,y,z=-w,-x,-y,-z
    s=math.sqrt(x*x+y*y+z*z)
    if s<=1e-14:return [0.,0.,0.]
    k=2.*math.atan2(s,w)/s
    return [k*x,k*y,k*z]


def _exp(v):
    a=math.sqrt(sum(x*x for x in v))
    if a<=1e-14:return [1.,0.,0.,0.]
    s=math.sin(.5*a)/a
    q=[math.cos(.5*a),*[s*x for x in v]]
    n=math.sqrt(sum(x*x for x in q))
    return [x/n for x in q]


def prepare_native(arm, objects, filename):
    """Strictly validate pristine raw imported rig; return (status, JSON plan).

    Call once before any synthetic morph baking, while all pose/key values are
    neutral. Missing metadata, custom profile, incompatible or already-baked CC
    rigs are NOT a native path candidate. Caller retains normal mode untouched.
    """
    from . import cc_jaw_morphs as c
    from mathutils import Vector
    try:
        status,data,dg=c._prepare(arm,objects,filename)
        if status!='ready':return status,None
        meshes,bones,offsets,bases,neutral=data
        # No morph changes: retain exactly the resolved default original profile.
        profile=c.auto_profile(c.rig_names(objects))
        rows={}
        for channel,(target,bone,delta,quat) in offsets.items():
            b=bones[bone]
            parent=(arm.matrix_world@b.parent.matrix_local).to_3x3().normalized()
            local=(arm.matrix_world@b.matrix_local).to_3x3()
            x=local.inverted()@(parent@(Vector(delta)*.01))
            q=[float(quat[3]),*map(float,quat[:3])]
            if q[0]<0:q=[-v for v in q]
            rows[channel]={'target':target,'bone':b.name,'location':[float(v) for v in x],
                           'quaternion_wxyz':q,'rotation_vector':_log(q),
                           'source_parent_cm':list(map(float,delta))}
        names=sorted(bones[n].name for n in _BONES)
        if set(r['bone'] for r in rows.values())!=set(names):raise ValueError('Unexpected CC support bones')
        return 'ready',{'schema':_SCHEME,'bones':names,'profile':profile,'offsets':rows,'source_kind':c.cc_profile_kind(c.rig_names(objects))}
    except (OSError,ValueError,TypeError,KeyError,AttributeError,IndexError,RecursionError,RuntimeError,ArithmeticError):
        return 'incompatible-sidecar',None


def sample_native(plan, values):
    """Sample ARKit coefficient mapping -> exact three relative pose bases.

    Bounds/nonfinite invalidated (no guessing/clipping). Absent channels mean
    zero. Slerp identity->authored unit quaternion for one channel equals
    exp(w*log(q)). For simultaneous eye channels use exp(sum(w_i*log(q_i))),
    independent of dict order, preserves individual axes/limits. Translation
    offsets add in bone-local rest coordinates. Raw shape values unchanged.
    """
    if not isinstance(values,Mapping) or plan.get('schema')!=_SCHEME:raise ValueError('Invalid native CC sample')
    names=plan['bones']
    if len(names)!=3 or {n.rsplit(':',1)[-1] for n in names}!=_BONES:raise ValueError('Invalid native bones')
    accum={n:[[0.,0.,0.],[0.,0.,0.]] for n in names}
    # Fixed order guarantees byte-identical accumulation across mapping order.
    for channel,r in sorted(plan['offsets'].items()):
        value=values.get(channel,0.)
        if isinstance(value,bool) or not isinstance(value,Real):raise ValueError('Invalid native CC coefficient type: '+channel)
        w=float(value)
        if not math.isfinite(w) or not 0.<=w<=1.:raise ValueError('Invalid authored CC expression coefficient: '+channel)
        rot,loc=accum[r['bone']]
        for j in range(3):rot[j]+=w*r['rotation_vector'][j];loc[j]+=w*r['location'][j]
    return {n:{'rotation':_exp(rot),'location':loc} for n,(rot,loc) in accum.items()}


def apply_native(arm, transforms):
    """Assign only the 3 actual facial bones; leave all body/upper jaw untouched.

    This is relative pose-basis rotation quaternion and location; caller owns
    keyframing and timeline. All three are assigned every frame (zero resets).
    """
    if len(transforms)!=3 or {n.rsplit(':',1)[-1] for n in transforms}!=_BONES:raise ValueError('Invalid native pose bones')
    checked=[]
    for n,t in transforms.items():
        pb=arm.pose.bones[n];q=list(map(float,t['rotation']));v=list(map(float,t['location']))
        if len(q)!=4 or len(v)!=3 or not all(math.isfinite(x) for x in q+v) or not .99999<sum(x*x for x in q)<1.00001:
            raise ValueError('Invalid native pose transform')
        checked.append((pb,q,v))
    for pb,q,loc in checked:
        pb.rotation_mode='QUATERNION';pb.rotation_quaternion=q;pb.location=loc


MODE = 'authored-native'
BIND_MARKER = '_rgbfusion_cc_native_binding'
_METADATA_KEYS = {'schema', 'mode', 'plan', 'rig_key', 'plan_sha256'}
_SHA = re.compile(r'^[0-9a-f]{64}$')
_MAX_KEYS = 768
_MAX_COORD_BYTES = 512 * 1024**2


def _digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()


def _vector(value, count, bound):
    if (not isinstance(value, list) or len(value) != count
            or any(type(v) not in (int, float) or abs(v) > bound or not math.isfinite(v) for v in value)):
        raise ValueError('Invalid native CC transform')
    return [float(v) for v in value]


def _leaf(name):
    if not isinstance(name, str) or not 1 <= len(name) <= 256 or any(ord(c) < 32 for c in name):
        raise ValueError('Invalid native CC bone name')
    return name.rsplit(':', 1)[-1]


def validate_native_metadata(metadata):
    """Validate the inert persisted plan without Blender; return safe normalized plan.

    This is only metadata validation. Native Blender binding validation must also
    compare the raw rest skeleton/topology/skin/key fingerprint. No path, custom
    bone target or executable content may enter the metadata.
    """
    from ..face_rig import validate_profile, auto_profile, cc_profile_kind
    from . import cc_jaw_morphs as c
    if (not isinstance(metadata, dict) or set(metadata) != _METADATA_KEYS
            or type(metadata['schema']) is not int or metadata['schema'] != 1
            or metadata['mode'] != MODE or any(not isinstance(metadata[k], str)
            or not _SHA.fullmatch(metadata[k]) for k in ('rig_key', 'plan_sha256'))):
        raise ValueError('Native CC metadata is missing or incompatible; reimport the original FBX and JSON.')
    plan = metadata['plan']
    if (not isinstance(plan, dict) or set(plan) != {'schema', 'bones', 'profile', 'offsets', 'source_kind'}
            or plan['schema'] != _SCHEME or plan['source_kind'] not in ('standard', 'extended')):
        raise ValueError('Invalid native CC expression plan.')
    names = plan['bones']
    if (not isinstance(names, list) or len(names) != 3 or not all(isinstance(n,str) for n in names)
            or names != sorted(names) or {_leaf(n) for n in names} != _BONES):
        raise ValueError('Invalid native CC facial bones.')
    # The only native profile is the actual default CC raw corrective mapping.
    profile = validate_profile(plan['profile'])
    bindings = profile['bindings']
    targets = [row['target'] for row in bindings]
    if (not 1 <= len(bindings) <= 72 or len(set(targets)) != len(targets)
            or any(row['kind'] != 'morph' or row['amount'] != 1 for row in bindings)
            or cc_profile_kind(targets) != plan['source_kind'] or auto_profile(targets) != profile):
        raise ValueError('Native CC requires the original automatic corrective mapping.')
    offsets = plan['offsets']
    if not isinstance(offsets, dict) or set(offsets) != set(c._CHANNELS):
        raise ValueError('Invalid native CC authored channels.')
    actual = {_leaf(n): n for n in names}
    result = {}
    for channel in c._CHANNELS:
        row = offsets[channel]
        if not isinstance(row, dict) or set(row) != {'target','bone','location','quaternion_wxyz',
                                                      'rotation_vector','source_parent_cm'}:
            raise ValueError('Invalid native CC authored offset.')
        target = [r['target'] for r in bindings if r['channel'] == channel]
        bone = c._JAW if channel.startswith('jaw') else c._EYES['Left' if channel.endswith('Left') else 'Right']
        if len(target) != 1 or row['target'] != target[0] or row['bone'] != actual[bone]:
            raise ValueError('Unexpected native CC authored target.')
        q = _vector(row['quaternion_wxyz'], 4, 1.001)
        loc = _vector(row['location'], 3, 100.)
        delta = _vector(row['source_parent_cm'], 3, 2.)
        rv = _vector(row['rotation_vector'], 3, math.pi)
        norm = math.sqrt(sum(x*x for x in q))
        if abs(norm-1) > 1e-6 or q[0] < 0:
            raise ValueError('Invalid native CC authored quaternion.')
        q = [x/norm for x in q]
        exact = _log(q)
        if max(abs(x-y) for x,y in zip(rv,exact)) > 1e-6:
            raise ValueError('Invalid native CC redundant rotation.')
        angle = math.degrees(math.sqrt(sum(x*x for x in exact)))
        length = math.sqrt(sum(x*x for x in delta))
        if channel == 'jawOpen':
            valid = 10 <= angle <= 50 and length < .1 and q[3]*q[0] > 0
        elif channel.startswith('jaw'):
            axis = 1 if channel == 'jawForward' else 2
            direction = -1 if channel == 'jawRight' else 1
            valid = (angle <= 1 and .05 <= direction*delta[axis] <= 2.
                     and all(abs(v) <= .1 for i,v in enumerate(delta) if i != axis))
        else:
            valid = 5 <= angle <= 60 and length < .1
        if not valid:
            raise ValueError('Native CC authored offset is out of supported range.')
        result[channel] = dict(target=target[0], bone=actual[bone], location=loc,
                               quaternion_wxyz=q, rotation_vector=exact, source_parent_cm=delta)
    if _digest(plan) != metadata['plan_sha256']:
        raise ValueError('Native CC expression plan checksum differs; reimport the original rig.')
    return dict(schema=_SCHEME, bones=list(names), profile=profile, offsets=result,
                source_kind=plan['source_kind'])


def _fingerprint(arm, objects, profile):
    """Bind fingerprint independent of current body pose or scene playback."""
    import numpy as np
    from . import cc_jaw_morphs as c
    meshes = sorted([o for o in objects if o.type == 'MESH'], key=lambda o:o.name)
    if (not 0 < sum(len(o.data.vertices) for o in meshes) <= c.MAX_FACE_VERTICES
            or len(meshes) > 64 or len(arm.data.bones) > 512
            or len({o.name for o in meshes}) != len(meshes)):
        raise ValueError('Unsupported native CC rig size.')
    digest = hashlib.sha256()
    def add(data):
        digest.update(len(data).to_bytes(8,'little'))
        digest.update(data)
    def text(*fields):
        add(json.dumps(fields, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf8'))
    def array(a, dtype='<f4'):
        a = np.ascontiguousarray(a, dtype=dtype)
        if not np.isfinite(a).all():
            raise ValueError('Non-finite native CC binding.')
        # Avoid signed-zero representation from Blender's saved float arrays.
        if a.dtype.kind == 'f':
            a = a.copy(); a[a == 0] = 0
        text(a.shape, str(a.dtype)); add(a.tobytes())
    text('CC native bind v1', len(meshes), len(arm.data.bones))
    for b in sorted(arm.data.bones, key=lambda b:b.name):
        text(b.name, b.parent.name if b.parent else '', bool(b.use_connect), bool(b.use_deform))
        array(b.matrix_local)
    targets = {b['target'] for b in profile['bindings']}
    nkeys = bytes_used = 0
    for obj in meshes:
        m = obj.data; sh = m.shape_keys
        text(obj.name, len(m.vertices), len(m.loops), len(m.polygons), obj.parent.name if obj.parent else '', obj.parent_type, obj.parent_bone)
        array(obj.matrix_basis); array(obj.matrix_parent_inverse)
        array(c._vertices(m))
        loops=np.empty(len(m.loops),dtype=np.int32);m.loops.foreach_get('vertex_index',loops);array(loops,'<i4')
        totals=np.empty(len(m.polygons),dtype=np.int32);m.polygons.foreach_get('loop_total',totals);array(totals,'<i4')
        # Exact skin influence names and float weights; animation poses do not
        # change raw membership. Require the one original armature skin.
        enabled=[mod for mod in obj.modifiers if mod.show_viewport or mod.show_render]
        if len(enabled)!=1 or enabled[0].type!='ARMATURE' or enabled[0].object!=arm:
            raise ValueError('Native CC mesh skin differs from the original rig.')
        mod=enabled[0]
        if (not mod.show_viewport or not mod.show_render or not mod.use_vertex_groups
                or mod.use_bone_envelopes or mod.use_deform_preserve_volume or mod.vertex_group):
            raise ValueError('Native CC requires ordinary vertex-group linear skinning for matching preview and export.')
        text(bool(mod.use_vertex_groups), bool(mod.use_bone_envelopes), bool(mod.use_deform_preserve_volume), mod.vertex_group)
        text(*(g.name for g in obj.vertex_groups))
        counts=np.empty(len(m.vertices),dtype=np.int32);groups=[];weights=[]
        for v in m.vertices:
            counts[v.index]=len(v.groups)
            for g in v.groups:
                groups.append(g.group);weights.append(g.weight)
        array(counts,'<i4');array(groups,'<i4');array(weights)
        if sh is None:
            text('no keys');continue
        if not sh.use_relative or sh.animation_data:
            raise ValueError('Native CC requires unanimated raw relative corrective keys.')
        text('relative keys', sh.reference_key.name)
        nkeys += len(sh.key_blocks)
        if nkeys > _MAX_KEYS:
            raise ValueError('Native CC exceeds the raw corrective key budget.')
        array(c._array(sh.reference_key))
        for k in sh.key_blocks:
            text(k.name,k.relative_key.name,k.vertex_group,bool(k.mute),float(k.slider_min),float(k.slider_max))
            if k != sh.reference_key and abs(k.value) > 1e-6:
                raise ValueError('Native CC raw corrective keys are not neutral.')
            if k.name in targets:
                if k.relative_key != sh.reference_key or k.vertex_group or k.mute:
                    raise ValueError('Native CC mapped corrective binding was edited.')
                bytes_used += len(k.data)*12
                if bytes_used > _MAX_COORD_BYTES:
                    raise ValueError('Native CC exceeds the mapped geometry budget.')
                array(c._array(k))
    return digest.hexdigest()


def create_metadata(arm, objects, plan):
    """Persist only the validated raw plan and its binding checksum."""
    metadata = dict(schema=1, mode=MODE, plan=plan,
                    rig_key=_fingerprint(arm, objects, plan['profile']), plan_sha256=_digest(plan))
    validate_native_metadata(metadata)
    # Inert consistency marker in the new raw saved blend: if both JSON markers
    # disappear later, an export must not silently pretend this is a normal rig.
    arm[BIND_MARKER] = metadata['rig_key'] + ':' + metadata['plan_sha256']
    return metadata


def validate_bound_native(arm, objects, metadata, *, neutral=False):
    """Verify the saved native plan still belongs to this raw, undriven rig."""
    import numpy as np
    from mathutils import Vector
    from . import cc_jaw_morphs as c
    plan = validate_native_metadata(metadata)
    if arm.get(BIND_MARKER) != metadata['rig_key'] + ':' + metadata['plan_sha256']:
        raise ValueError('Native CC binding receipt is missing or changed; reimport the original rig.')
    current = c.rig_names(objects)
    if c.cc_profile_kind(current) != plan['source_kind'] or c.auto_profile(current) != plan['profile']:
        raise ValueError('Native CC raw corrective mapping differs; reimport the original FBX and JSON.')
    names = c._index(arm.data.bones)
    meshes = c._index(o for o in objects if o.type == 'MESH')
    relationships={c._JAW:c._FACE, c._EYES['Left']:c._FACE, c._EYES['Right']:c._FACE,
        'CC_Base_UpperJaw':c._FACE, 'CC_Base_Teeth01':'CC_Base_UpperJaw', 'CC_Base_Teeth02':c._JAW,
        'CC_Base_Tongue01':c._JAW, 'CC_Base_Tongue02':'CC_Base_Tongue01','CC_Base_Tongue03':'CC_Base_Tongue02'}
    if (not c._PARTS <= meshes.keys() or not (set(relationships)|set(relationships.values())|{'CC_Base_Head','CC_Base_Hip'}) <= names.keys()
            or any(names[child].parent != names[parent] for child,parent in relationships.items())):
        raise ValueError('Native CC core bone hierarchy or meshes differ.')
    for channel,row in plan['offsets'].items():
        rigid=meshes['CC_Base_Teeth' if channel.startswith('jaw') else 'CC_Base_Eye']
        key=c._key(rigid,row['target'])
        if key is not None and np.max(c._distance(rigid,c._array(key),c._basis(rigid)))>.00002:
            raise ValueError('Native CC rigid eye or jaw shape is already baked.')
    animation=arm.animation_data
    if animation is not None:
        from .blender_bake import curves
        used={c.data_path for c in animation.drivers}
        if animation.action is not None:used.update(c.data_path for c in curves(animation.action))
        if (animation.use_nla and any(not track.mute and len(track.strips) for track in animation.nla_tracks)) or any(
                arm.pose.bones[name].path_from_id(attr) in used for name in plan['bones']
                for attr in ('location','scale','rotation_quaternion','rotation_euler','rotation_axis_angle')):
            raise ValueError('Native CC facial bones already have animation or drivers.')
    if _fingerprint(arm, objects, plan['profile']) != metadata['rig_key']:
        raise ValueError('Native CC raw binding changed; reimport the original FBX and JSON.')
    offsets={}
    for channel, row in plan['offsets'].items():
        pb=arm.pose.bones.get(row['bone']);bone=names[_leaf(row['bone'])]
        if pb is None or any(not q.mute and q.influence>0 for q in pb.constraints):
            raise ValueError('Native CC facial bone has an unsupported driver or constraint.')
        if not np.allclose(np.array(pb.matrix_basis), np.eye(4), atol=1e-5, rtol=0):
            raise ValueError('Native CC facial bones must be neutral before expression baking.')
        local=(arm.matrix_world@bone.matrix_local).to_3x3()
        parent=(arm.matrix_world@bone.parent.matrix_local).to_3x3().normalized()
        loc=local.inverted()@(parent@(Vector(row['source_parent_cm'])*.01))
        if max(abs(v-w) for v,w in zip(loc,row['location'])) > 1e-6:
            raise ValueError('Native CC saved relative translation differs from the current binding.')
        row['location']=list(map(float,loc))
        q=row['quaternion_wxyz']
        offsets[channel]=(row['target'],_leaf(row['bone']),row['source_parent_cm'],q[1:]+q[:1])
    c._direction_checks(arm,names,offsets)
    if neutral and any(not np.allclose(np.array(pb.matrix_basis),np.eye(4),atol=1e-5,rtol=0) for pb in arm.pose.bones):
        raise ValueError('Native CC raw bind must be neutral at import.')
    return plan


def metadata_summary(metadata):
    plan=validate_native_metadata(metadata)
    return dict(schema=1, mode=MODE, status='ready', source_kind=plan['source_kind'])
