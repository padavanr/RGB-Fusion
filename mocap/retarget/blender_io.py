"""Known humanoid import and compact, bone-driven viewport data."""
import json
import sys
import struct
from contextlib import contextmanager
from pathlib import Path
import numpy as np
import bpy
import addon_utils
from .mapping import A, PARENTS, body_mapping, body_trajectory_root
from .file_paths import io_path, save_blend


@contextmanager
def preserve_fbx_specular_tint(enabled):
    if not enabled:
        yield
        return

    from io_scene_fbx import export_fbx_bin
    sockets = getattr(export_fbx_bin, 'PRINCIPLED_TEXTURE_SOCKETS_TO_FBX', None)
    if sockets is None or any(channel == b'SpecularColor' for _, channel in sockets):
        yield
        return

    # Blender 4.5 imports FBX SpecularColor textures as Specular Tint,
    # but its exporter only writes the reflection strength texture by default.
    export_fbx_bin.PRINCIPLED_TEXTURE_SOCKETS_TO_FBX = sockets + (
        ('specular_tint_texture', b'SpecularColor'),
    )
    try:
        yield
    finally:
        export_fbx_bin.PRINCIPLED_TEXTURE_SOCKETS_TO_FBX = sockets


def report(message):
    print('CHARACTER: '+message, flush=True)


def _nearby_texture(filename, source):
    """Match the longest original folder suffix near the model, without a disk scan."""
    from pathlib import PureWindowsPath
    reference=PureWindowsPath(source)
    parts=reference.parts[1:] if reference.anchor else reference.parts
    if not parts or reference.suffix.lower() not in bpy.path.extensions_image:
        return None
    local=filename.resolve().parent
    bases=[base for base in (local,local.parent) if base!=base.parent]
    for depth in range(min(6,len(parts)),0,-1):
        tail=parts[-depth:]
        if any(s in ('.','..') or ':' in s for s in tail):
            continue
        for base in bases:
            candidate=base.joinpath(*tail)
            if candidate.is_file() and candidate.resolve().is_relative_to(base):
                return candidate
    for folder in ('Textures','Tex',filename.stem+'.fbm'):
        for base in bases:
            candidate=base/folder/reference.name
            if candidate.is_file() and candidate.resolve().is_relative_to(base):
                return candidate
    return None


def _pack_fbx_textures(filename):
    """Missing external maps are optional. Never edit the original FBX or its images."""
    missing=set()
    restored=set()
    for image in list(bpy.data.images):
        if image.source!='FILE' or image.packed_file:
            continue
        name=Path(image.filepath).name or image.name
        try:
            path=Path(bpy.path.abspath(image.filepath))
            if not path.is_file():
                path=_nearby_texture(filename,image.filepath)
                if path is None:
                    missing.add(name)
                    continue
                # Missing FBX placeholders can stay zero-sized after reload in Blender 4.5.
                replacement=bpy.data.images.load(str(path),check_existing=False)
                if min(replacement.size)<=0:
                    missing.add(name)
                    continue
                replacement.colorspace_settings.name=image.colorspace_settings.name
                replacement.alpha_mode=image.alpha_mode
                replacement.pack()
                if not replacement.packed_file:
                    missing.add(name)
                    continue
                old_name=image.name
                image.user_remap(replacement)
                bpy.data.images.remove(image)
                replacement.name=old_name
                restored.add(name)
            else:
                image.pack()
                if not image.packed_file:
                    missing.add(name)
        except (OSError,RuntimeError,ValueError) as error:
            report(f'Cannot embed texture {name}: {error}')
            missing.add(name)
    if restored:
        report('Found nearby textures: '+', '.join(sorted(restored)))
    if missing:
        report('Unavailable textures, keeping material colors: '+', '.join(sorted(missing)))
    return sorted(missing)


def import_character(filename, out, *, inspect_only=False, custom=None, native_cc=False, auto_native_cc=False):
    Path(io_path(out)).mkdir(parents=True,exist_ok=True)
    kind={'.fbx':'mixamo','.vrm':'vrm','.pmx':'pmx'}[filename.suffix.lower()]
    if type(native_cc) is not bool or type(auto_native_cc) is not bool or (native_cc and auto_native_cc):
        raise ValueError('Invalid native CC import selection.')
    if (native_cc or auto_native_cc) and (kind != 'mixamo' or inspect_only or (auto_native_cc and custom is not None)):
        raise ValueError('Native CC face requires a new original CC4 FBX with its matching JSON; automatic mode requires direct import.')
    bpy.ops.wm.read_factory_settings(use_empty=True)
    addons=Path(__file__).resolve().parents[2]/'third_party/character_import'
    sys.path.insert(0,str(addons))
    semantic={}
    report('Importing '+filename.name)
    if kind=='mixamo':
        bpy.ops.wm.fbx_import(filepath=str(filename))
    elif kind=='vrm':
        addon_utils.enable('io_scene_vrm',default_set=True,persistent=False)
        bpy.ops.import_scene.vrm(filepath=str(filename))
        with open(io_path(filename),'rb') as f:
            if f.read(4)!=b'glTF':raise ValueError('Invalid VRM container')
            f.read(8);length,chunk=struct.unpack('<II',f.read(8))
            if length>32*1024*1024:raise ValueError('VRM metadata is too large')
            gltf=json.loads(f.read(length))
        ext=gltf['extensions']
        if 'VRM' in ext:
            semantic={b['bone']:gltf['nodes'][b['node']]['name'] for b in ext['VRM']['humanoid']['humanBones'] if 'node' in b}
        else:
            semantic={k:gltf['nodes'][b['node']]['name'] for k,b in ext['VRMC_vrm']['humanoid']['humanBones'].items()}
            # Normalize VRM 1's thumb labels to the three physical phalanges
            # used by the common finger mapper (VRM 0 terminology).
            for side in ('left','right'):
                thumb=[semantic.get(side+'Thumb'+part) for part in ('Metacarpal','Proximal','Distal')]
                for part,name in zip(('Proximal','Intermediate','Distal'),thumb):
                    if name:semantic[side+'Thumb'+part]=name
    else:
        addon_utils.enable('mmd_tools',default_set=True,persistent=False)
        bpy.ops.mmd_tools.import_model(filepath=str(filename),types={'MESH','ARMATURE','MORPHS'},
                                       scale=.08,log_level='ERROR')
    arms=[o for o in bpy.context.scene.objects if o.type=='ARMATURE']
    if len(arms)!=1:raise ValueError('Import one humanoid armature per character file.')
    arm=arms[0]
    parents={bone.name:bone.parent.name if bone.parent else None for bone in arm.data.bones}
    if inspect_only:
        Path(io_path(out/'bones.json')).write_text(json.dumps(parents),encoding='utf8')
        return
    preset_profile=custom if isinstance(custom,str) else None
    if preset_profile:
        from .easy import suggest
        custom=suggest(parents,custom)
        Path(io_path(out/'mapping.json')).write_text(json.dumps(custom,ensure_ascii=False),encoding='utf8')
    if custom is not None:
        from .easy import validate, validate_prop_mapping, FINGERS
        if kind!='mixamo':
            raise ValueError('Easy Mode requires FBX.')
        mapping=validate(parents,custom)
        semantic['easy_fingers']={key:custom[key] for key in FINGERS if key in custom}
        prop = validate_prop_mapping(parents,custom)
        if prop:
            from .native_prop import has_skin
            bone = arm.data.bones[prop['PropRoot']]
            if bone.use_connect or arm.pose.bones[bone.name].constraints:
                raise ValueError('The prop root must be an unconnected bone without constraints.')
            if not has_skin(arm,bone.name,bpy.context.scene.objects):
                raise ValueError('The prop must have skin weights on its root or descendant bones.')
            semantic['native_prop'] = prop
    elif kind=='mixamo':
        from .fbx_roles import direct_fbx_mapping
        mapping=direct_fbx_mapping(parents, semantic)
    else:
        mapping=body_mapping(kind,parents,semantic,parents=parents)
    trajectory_root=body_trajectory_root(parents,mapping)
    for o in bpy.context.scene.objects:
        o.animation_data_clear()
        if o.type=='MESH':
            for mod in o.modifiers:
                if mod.type=='NODES':mod.show_viewport=False;mod.show_render=False
    for pb in arm.pose.bones:pb.matrix_basis.identity()
    bpy.context.view_layer.update()
    # Place the native rest shape at the scene origin, without scaling its bones.
    from mathutils import Vector
    hip=arm.matrix_world@arm.data.bones[mapping[0]].head_local
    meshes=[o for o in bpy.context.scene.objects if o.type=='MESH']
    if not meshes:raise ValueError('Import a skinned character FBX with mesh, not a skeleton-only file.')
    bottom=min((o.matrix_world@Vector(c)).z for o in meshes for c in o.bound_box)
    shift=Vector((-hip.x,-hip.y,-bottom))
    for obj in bpy.context.scene.objects:
        if obj.parent is None:obj.location+=shift
    bpy.context.view_layer.update()
    rest=np.array([arm.matrix_world@arm.data.bones[n].head_local for n in mapping])@A
    limb=np.array([1,2,4,5,7,8,10,11,16,17,18,19,20,21])
    if np.any(np.linalg.norm(rest[limb]-rest[PARENTS[limb]],axis=1)<1e-5):
        raise ValueError('The humanoid rig has zero-length body segments.')
    meshes=[o for o in bpy.context.scene.objects if o.type=='MESH']
    count=sum(len(o.data.vertices) for o in meshes)
    if not 0<count<=1_000_000:raise ValueError('Character preview supports 1 to 1,000,000 vertices.')
    rig=dict(kind=kind,armature=arm.name,semantic=semantic,trajectory_root=trajectory_root,bones=[dict(name=b.name,parent=b.parent.name if b.parent else None) for b in arm.data.bones],meshes=[dict(name=o.name,vertices=len(o.data.vertices)) for o in meshes])
    from .custom_face import rig_names
    native_meta = None
    if native_cc or auto_native_cc:
        from .cc_native import BIND_MARKER, prepare_native, create_metadata, validate_bound_native
        status, plan = prepare_native(arm, meshes, filename)
        if status == 'ready':
            # Nothing has been baked/committed. A fresh raw CC source must not
            # already carry our binding receipt. Keep explicit native strict.
            reserved=set(mapping)|set(semantic.get('easy_fingers',{}).values())
            if semantic.get('native_prop'):reserved.add(semantic['native_prop']['PropRoot'])
            if BIND_MARKER in arm:
                raise ValueError('CC source already carries a Fusion native binding. Reimport the original CC4 FBX and corresponding JSON.')
            if set(plan['bones']) & reserved:
                status='facial-body-role-conflict'
            else:
                pending=None
                try:
                    pending=create_metadata(arm, meshes, plan)
                    validate_bound_native(arm, meshes, pending, neutral=True)
                except (ValueError,TypeError,KeyError,AttributeError,IndexError,ArithmeticError) as error:
                    # create_metadata writes only an inert marker after validation.
                    # Remove only the marker created in this import, not user data.
                    if pending is not None:
                        marker=pending['rig_key'] + ':' + pending['plan_sha256']
                        if arm.get(BIND_MARKER)==marker:del arm[BIND_MARKER]
                    if native_cc:raise
                    status='incompatible-native-binding'
                    report('Face: native CC binding rejected: '+str(error))
                else:native_meta=pending
        if native_cc and native_meta is None:
            raise ValueError('Native CC face unavailable ('+status+'). Reimport the matching original CC4 FBX and Expression JSON, or use ordinary compatibility import.')
        if auto_native_cc and native_meta is None:
            report('Face: automatic native CC unavailable ('+status+'); using compatible shape mode.')
    if native_meta is not None:
        rig['cc_native_face'] = native_meta
        report('Face: native CC mode; raw corrective shapes and three authored facial bones')
    elif kind=='mixamo':
        from .cc_jaw_morphs import bake_cc_expressions
        from .cc_eye_morphs import add_missing_look
        cc = bake_cc_expressions(arm, meshes, filename)
        eyes = add_missing_look(arm,meshes) if cc['status'] != 'applied' else 0
        if cc['status'] != 'not-cc':
            rig['cc_expression_bake'] = dict(schema=1, **cc, synthetic_eye_keys=eyes)
            if cc['status'] == 'applied':
                report(f"Face: baked {cc['targets']} authored CC expressions ({cc['mesh_keys']} mesh shape keys)")
            elif cc['status'] == 'missing-sidecar':
                report('Face: no CC Expression sidecar; keep the original morphs. For authored jaw and eye motion, reimport the FBX with its matching JSON.')
            else:
                report('Face: incompatible CC Expression sidecar; keep the original morphs. Reimport a matching CC FBX and JSON for authored jaw and eye motion.')
        if eyes:
            report(f'Face: added {eyes} approximate CC eyeball morphs')
    rig['face_morphs']=rig_names(meshes)
    if preset_profile:rig['preset_profile']=preset_profile
    Path(io_path(out/f'{kind}-rig.json')).write_text(json.dumps(rig,ensure_ascii=False),encoding='utf8')
    np.savez(io_path(out/f'{kind}-canonical.npz'),rest=rest,names=mapping,parents=PARENTS)
    from .blender_geometry import register
    report('Registering soles, palms and humanoid proportions')
    register(out,kind,rig,arm,mapping,rest)
    missing_textures=[]
    if kind=='mixamo':
        missing_textures=_pack_fbx_textures(filename)
    else:
        bpy.ops.file.pack_all()
    save_blend(out/f'{kind}-rest.blend')
    preview(out,arm,None,1)
    metadata=dict(kind=kind,name=filename.stem,vertices=count,bones=len(arm.data.bones))
    if 'cc_expression_bake' in rig:metadata['cc_expression_bake']=rig['cc_expression_bake']
    if 'cc_native_face' in rig:
        from .cc_native import metadata_summary
        metadata['cc_native_face']=metadata_summary(rig['cc_native_face'])
    if missing_textures:metadata['missing_textures']=missing_textures
    if kind=='pmx':metadata['mmd_import_scale']=.08
    Path(io_path(out/'import.json')).write_text(json.dumps(metadata),encoding='utf8')
    from .blender_textures import extract
    report('Preparing original-resolution textures')
    extract(out)


def vertex_colors(obj):
    """Sample packed base-color textures once. Runtime uses a bounded color buffer."""
    mesh=obj.data
    result=np.zeros((len(mesh.vertices),4),np.float32);hits=np.zeros(len(mesh.vertices),np.int32)
    materials=[]
    for mat in mesh.materials:
        col=np.array(mat.diffuse_color if mat else (.65,.65,.65,1),float)
        tex=None
        if mat and mat.use_nodes:
            nodes=mat.node_tree.nodes
            bs=next((n for n in nodes if n.type=='BSDF_PRINCIPLED'),None)
            if bs:
                inp=bs.inputs.get('Base Color')
                if inp:
                    col=np.array(inp.default_value)
                    if inp.is_linked:
                        node=inp.links[0].from_node
                        if node.type=='TEX_IMAGE' and node.image:tex=node.image
            if tex is None:
                node=next((n for n in nodes if n.type=='TEX_IMAGE' and n.image and ('shade' not in n.name.lower())),None)
                if node:tex=node.image
        pixels=None
        if tex and 0<tex.size[0]*tex.size[1]<=16_777_216:
            pixels=np.empty(tex.size[0]*tex.size[1]*4,np.float32)
            tex.pixels.foreach_get(pixels);pixels=pixels.reshape(tex.size[1],tex.size[0],4)
        materials.append((col,pixels))
    uv=mesh.uv_layers.active
    for polygon in mesh.polygons:
        col,pixels=materials[min(polygon.material_index,len(materials)-1)] if materials else (np.array([.65,.65,.65,1]),None)
        for li in polygon.loop_indices:
            vi=mesh.loops[li].vertex_index;c=col
            if pixels is not None and uv:
                u,v=uv.data[li].uv;c=pixels[int((v%1)*pixels.shape[0])%pixels.shape[0],int((u%1)*pixels.shape[1])%pixels.shape[1]]
            result[vi]+=c;hits[vi]+=1
    result/=np.maximum(hits[:,None],1)
    return result[:,:3]


def preview(out,arm,keyed,n,face_weights=None,*,experimental_postprocessing=False):
    from .selective_fbx import body_dependencies
    metadata=Path(io_path(out/'import.json'))
    kind=json.loads(metadata.read_text(encoding='utf-8'))['kind'] if metadata.exists() else next(p.stem.split('-')[0] for p in Path(io_path(out)).glob('*-rig.json'))
    dynamic=set(keyed or [])|body_dependencies(kind,arm)
    if not keyed:dynamic={b.name for b in arm.data.bones}
    elif kind=='mixamo':
        rig_path = Path(io_path(out/'mixamo-rig.json'))
        if rig_path.is_file():
            native = json.loads(rig_path.read_text(encoding='utf8')).get('semantic',{}).get('native_prop')
            if native:
                dynamic.add(native['PropRoot'])
    scene = bpy.context.scene
    if face_weights is not None and kind == 'pmx':
        from .pmx_gaze import bake_gaze
        try:
            eyes = bake_gaze(scene, arm, face_weights, scene.frame_start, scene.frame_end)
            dynamic.update(eyes)
            if eyes:
                report(f'Face preview: {len(eyes)} PMX eye bones')
        except (OSError, ValueError, KeyError, TypeError) as error:
            report(f'Eye preview unavailable: {error}')
    native_meta = native_plan = native_values = native_channels = None
    if kind == 'mixamo':
        rig_path = Path(io_path(out/'mixamo-rig.json'))
        rig_record = json.loads(rig_path.read_text(encoding='utf8')) if rig_path.is_file() else {}
        import_record = json.loads(metadata.read_text(encoding='utf8')) if metadata.is_file() else {}
        from .cc_native import BIND_MARKER
        rig_native = rig_record.get('cc_native_face')
        import_native = import_record.get('cc_native_face')
        if 'cc_native_face' in rig_record or 'cc_native_face' in import_record or BIND_MARKER in arm:
            from .cc_native import validate_bound_native, metadata_summary
            from .blender_cc_native import read_native_track
            from ..face_rig import CHANNELS
            if rig_native is None or (metadata.is_file() and import_native != metadata_summary(rig_native)):
                raise ValueError('Native CC preview metadata differs; reimport the original rig.')
            native_meta = rig_native
            native_plan = validate_bound_native(arm, list(scene.objects), native_meta)
            if keyed and set(native_plan['bones']) & set(keyed):
                raise ValueError('Native CC facial bones overlap body animation.')
            dynamic.update(native_plan['bones'])
            if not 0 < n <= (16 * 1024**2) // (4*len(CHANNELS)):
                raise ValueError('Native CC face preview exceeds the frame budget.')
            native_channels = np.asarray(CHANNELS)
            if face_weights is None:
                native_values = np.zeros((n,len(CHANNELS)), np.float32)
            else:
                src,values = read_native_track(face_weights,n)
                if len(src) != len(CHANNELS) or set(src) != set(CHANNELS):
                    raise ValueError('Native CC preview requires complete canonical face weights.')
                native_values = values[:,[src.index(c) for c in CHANNELS]]
    dynamic={name for name in dynamic if name in arm.data.bones}
    palette=sorted(dynamic);index={name:i for i,name in enumerate(palette)}
    # Unkeyed descendants inherit the nearest moving bone's deformation.
    owner={}
    for bone in arm.data.bones:
        b=bone
        while b is not None and b.name not in index:b=b.parent
        owner[bone.name]=index[b.name] if b else len(palette)
    vertices=[];colors=[];faces=[];rows=[];influences=[];offset=0
    meshes=[obj for obj in scene.objects if obj.type=='MESH']
    for obj in meshes:
        mesh=obj.data;mesh.calc_loop_triangles();M=np.array(obj.matrix_world)
        v=np.empty(len(mesh.vertices)*3);mesh.vertices.foreach_get('co',v);v=v.reshape(-1,3)
        vertices.append((v@M[:3,:3].T+M[:3,3])@A);colors.append(vertex_colors(obj))
        faces.extend([[offset+i for i in t.vertices] for t in mesh.loop_triangles]);offset+=len(v)
        for vertex in mesh.vertices:
            weights={}
            for g in vertex.groups:
                name=obj.vertex_groups[g.group].name
                if name in owner:weights[owner[name]]=weights.get(owner[name],0)+g.weight
            total=sum(weights.values())
            if total<=1e-8:weights={len(palette):1.};total=1.
            rows.append((len(influences),len(weights)))
            influences.extend((bone,w/total) for bone,w in weights.items())
    from mocap.mesh_data import adjacency
    vertices=np.concatenate(vertices).astype('float32');faces=np.asarray(faces,np.uint32)
    offsets,neighbors=adjacency(faces,len(vertices))
    np.savez(io_path(out/'preview.npz'),vertices=vertices,colors=np.concatenate(colors),faces=faces,weights=np.asarray(influences,np.float32),rows=np.asarray(rows,np.uint32),offsets=offsets,neighbors=neighbors)
    if native_plan is not None:
        from .face_preview import FILE, write_preview
        # Store only ordinary raw corrective geometry plus canonical fallback.
        # A temporary neutral source is used even for a newly imported rest rig.
        import tempfile
        with tempfile.TemporaryDirectory(dir=io_path(out),prefix='native-face-') as tmp:
            path=Path(tmp)/'weights.npz'
            np.savez(io_path(path),channels=native_channels,weights=native_values)
            matched=write_preview(out/FILE, meshes, A, path, n, pmx=False)
        if not matched:
            raise ValueError('Native CC raw corrective preview is unavailable.')
        report(f'Face preview: {matched} raw morphs and experimental native bones')
    elif face_weights is not None:
        from .face_preview import FILE, write_preview
        face_path = out / FILE
        try:
            matched = write_preview(face_path, meshes, A, face_weights, n, pmx=kind=='pmx')
            if matched:
                report(f'Face preview: {matched} mapped morphs')
        except (OSError, ValueError, KeyError, TypeError) as error:
            report(f'Face preview unavailable: {error}')
    frames=np.lib.format.open_memmap(io_path(out/'preview-frames.npy'),mode='w+',dtype='float32',shape=(n,len(palette)+1,4,4))
    C=np.eye(4);C[:3,:3]=A.T
    rest_inv={name:(arm.matrix_world@arm.data.bones[name].matrix_local).inverted() for name in palette}
    for i in range(n):
        scene.frame_set(i+1);bpy.context.view_layer.update()
        for j,name in enumerate(palette):
            frames[i,j]=C@np.array(arm.matrix_world@arm.pose.bones[name].matrix@rest_inv[name])@C.T
        frames[i,-1]=np.eye(4)
        if i%30==0:report(f'Preparing animation preview {i+1}/{n}')
    if experimental_postprocessing and keyed and kind == 'mixamo' and (out/'fusion-grasp.json').is_file():
        from .rod_bake import write_centers
        write_centers(out, arm, palette, frames)
    frames.flush();del frames
    if native_plan is not None:
        from .face_preview import _digest, FILE
        face_names=native_plan['bones'];face_set=set(face_names)
        ancestors=[]
        for name in face_names:
            bone=arm.data.bones[name].parent
            while bone is not None and bone.name not in face_set:bone=bone.parent
            ancestors.append(bone.name if bone else '')
        bind=np.asarray([arm.matrix_world@arm.data.bones[name].matrix_local for name in face_names],dtype=np.float64)
        np.savez(io_path(out/'preview-native-face.npz'),schema=np.asarray(1,dtype=np.int32),mode=np.asarray(native_meta['mode']),
            rig_key=np.asarray(native_meta['rig_key']),plan_sha256=np.asarray(native_meta['plan_sha256']),
            palette_names=np.asarray(palette),face_bones=np.asarray(face_names),face_ancestor=np.asarray(ancestors),bind_world=bind,
            face_native_channels=native_channels,face_native_values=native_values,
            preview_sha256=np.asarray(_digest(out/'preview.npz')),face_sha256=np.asarray(_digest(out/FILE)),
            frames_sha256=np.asarray(_digest(out/'preview-frames.npy')))


def main(args):
    mode,folder,*rest=args;out=Path(folder)
    if mode=='keyframe_base':
        from . import animation_layers as layers
        n, fps = int(rest[0]), float(rest[1])
        if not (2 <= n <= 7200 and 1 <= fps <= 120):
            raise ValueError('Invalid keyframe clip duration or frame rate.')
        arm, keyed = layers.blank(out, n, fps)
        rig=json.loads(Path(io_path(out/'mixamo-rig.json')).read_text(encoding='utf8'))
        if 'cc_native_face' in rig:
            from .cc_native import validate_native_metadata
            plan=validate_native_metadata(rig['cc_native_face'])
            with np.load(io_path(out/'mixamo-canonical.npz')) as canonical:
                layers.write_anchors(out,arm,sorted(set(keyed)|set(plan['bones'])),canonical['names'].tolist()[:22],rig,n)
        preview(out, arm, keyed, n)
        Path(io_path(out/'bake.json')).write_text(json.dumps(dict(
            keyed_bones=keyed,frames=n,object_animation_channels=0)),encoding='utf8')
    elif mode=='layer_anchors':
        from . import animation_layers as layers
        folder = Path(rest[0])
        bpy.ops.wm.open_mainfile(filepath=io_path(folder/'animation.blend'),load_ui=False)
        arm=next(o for o in bpy.context.scene.objects if o.type=='ARMATURE')
        info=json.loads(Path(io_path(folder/'bake.json')).read_text(encoding='utf8'))
        rig=json.loads(Path(io_path(folder/'mixamo-rig.json')).read_text(encoding='utf8'))
        if bpy.context.scene.frame_start != 1 or bpy.context.scene.frame_end != info['frames']:
            raise ValueError('Saved animation length differs from its preview.')
        keyed=info['keyed_bones']
        if 'cc_native_face' in rig:
            from .cc_native import validate_native_metadata
            keyed=sorted(set(keyed)|set(validate_native_metadata(rig['cc_native_face'])['bones']))
        names = layers.existing_names(folder, keyed, info['frames'], rig['semantic'].get('native_prop'))
        layers.write_anchors(out,arm,keyed,names,rig,info['frames'])
    elif mode=='face_targets':
        from .custom_face import rig_names
        bpy.ops.wm.open_mainfile(filepath=io_path(Path(rest[0])/'animation.blend'),load_ui=False)
        arm=next(o for o in bpy.context.scene.objects if o.type=='ARMATURE')
        payload=dict(face_morphs=rig_names(bpy.context.scene.objects),bones=list(arm.pose.bones.keys()))
        (out/'face_targets.json').write_text(json.dumps(payload),encoding='utf8')
    elif mode=='inspect_fbx':
        import_character(Path(rest[0]),out,inspect_only=True)
    elif mode=='import':
        native_cc=bool(rest and rest[-1]=='--cc-native-face')
        auto_native_cc=bool(rest and rest[-1]=='--cc-auto-native-face')
        if native_cc or auto_native_cc:rest.pop()
        if any(x in ('--cc-native-face','--cc-auto-native-face') for x in rest):
            raise ValueError('Invalid native CC import selection.')
        if len(rest)==3 and rest[1]=='preset':
            custom={'manny':'ue5','quinn':'ue5','ue4':'ue4','mixamo':'mixamo'}[rest[2]]
        else:
            custom=json.loads((out/'mapping.json').read_text(encoding='utf8')) if len(rest)>1 else None
        import_character(Path(rest[0]),out,custom=custom,native_cc=native_cc,auto_native_cc=auto_native_cc)
    elif mode=='textures':
        kind=json.loads(Path(io_path(out/'import.json')).read_text(encoding='utf8'))['kind']
        if kind not in {'mixamo','vrm','pmx'}:raise ValueError('Unsupported character kind')
        bpy.ops.wm.open_mainfile(filepath=io_path(out/f'{kind}-rest.blend'),load_ui=False)
        from .blender_textures import extract
        extract(out)
    elif mode in ('bake','bake_soma'):
        experimental = rest[-1] == '--experimental-postprocessing'
        if experimental:
            rest.pop()
        if mode=='bake_soma':
            from .blender_soma import bake
            arm,keyed=bake(out,rest[0],Path(rest[1]),Path(rest[2]) if len(rest)>2 else None)
            face_weights=Path(rest[3]) if len(rest)>3 else None
        else:
            from . import blender_bake
            blender_bake.OUT=out
            arm,keyed=blender_bake.bake(rest[0],'motion','stance',experimental_postprocessing=experimental)
            face_weights=Path(rest[1]) if len(rest)>1 else None
        n=bpy.context.scene.frame_end
        if rest[0]=='mixamo' and (experimental or Path(io_path(out/'animation-layers.json')).is_file()):
            from . import animation_layers as layers
            rig=json.loads(Path(io_path(out/'mixamo-rig.json')).read_text(encoding='utf8'))
            anchor_keyed=keyed
            if 'cc_native_face' in rig:
                from .cc_native import validate_native_metadata
                anchor_keyed=sorted(set(keyed)|set(validate_native_metadata(rig['cc_native_face'])['bones']))
            with np.load(io_path(out/'mixamo-canonical.npz')) as canonical:
                layers.write_anchors(out,arm,anchor_keyed,canonical['names'].tolist(),rig,n)
        preview(out,arm,keyed,n,face_weights,experimental_postprocessing=experimental)
        Path(io_path(out/'bake.json')).write_text(json.dumps(dict(keyed_bones=keyed,frames=n,object_animation_channels=0)),encoding='utf8')
    elif mode=='export':
        from .selective_fbx import body_only_sampler,body_dependencies
        from mathutils import Matrix
        import uuid
        folder=Path(rest[0]);target=Path(rest[1]);transform=json.loads(rest[2])
        options=json.loads(rest[4]) if len(rest)>4 else {}
        fmt=options.get('format','fbx')
        if fmt not in {'fbx','vmd'}:raise ValueError('Unsupported character export format')
        include_mesh = options.get('include_mesh', True)
        face_weights = options.get('face_weights')
        if face_weights and fmt == 'fbx' and not include_mesh:
            raise ValueError('Character shape keys require FBX export with the mesh included.')
        import_info=json.loads(Path(io_path(folder/'import.json')).read_text(encoding='utf8'))
        kind=import_info['kind']
        if fmt=='vmd':
            if kind!='pmx':raise ValueError('VMD export requires a PMX character')
            from .vmd_export import export_vmd
            export_vmd(folder, target, transform, rest[3], options.get('vmd_placement', 'original'),
                       options.get('vmd_root_bone', 'root'), foot_ik=options.get('vmd_foot_ik', False),
                       face_weights=face_weights)
            return
        bpy.ops.wm.open_mainfile(filepath=io_path(folder/'animation.blend'),load_ui=False)
        arm=next(o for o in bpy.context.scene.objects if o.type=='ARMATURE')
        rig_file=Path(io_path(folder/f'{kind}-rig.json'))
        rig_data=json.loads(rig_file.read_text(encoding='utf8')) if rig_file.is_file() else {}
        preset=rig_data.get('preset_profile')
        native_plan=None
        from .cc_native import BIND_MARKER
        if face_weights and ('cc_native_face' in rig_data or 'cc_native_face' in import_info or BIND_MARKER in arm):
            from .cc_native import validate_bound_native, metadata_summary
            native_meta=rig_data.get('cc_native_face')
            if kind!='mixamo' or native_meta is None or import_info.get('cc_native_face') != metadata_summary(native_meta):
                raise ValueError('Native CC metadata differs; reimport the original FBX and JSON.')
            native_plan=validate_bound_native(arm,list(bpy.context.scene.objects),native_meta)
        arm.name='Armature' if preset else rest[3]
        info=json.loads(Path(io_path(folder/'bake.json')).read_text(encoding='utf8'))
        kind=json.loads(Path(io_path(folder/'import.json')).read_text(encoding='utf8'))['kind']
        refine_grip = None
        props = ()
        joints = ()
        native_joints = ()
        profile_path = Path(io_path(folder/'animation-layers.json'))
        if options.get('experimental_postprocessing') is True and kind=='mixamo' and profile_path.is_file():
            from . import animation_layers as layers
            from .layer_profile import read_profile
            anchors = layers.load_anchors(folder)
            profile = read_profile(folder, anchors)
            anchors['_export_grip'] = True
            layers.apply(arm, anchors, profile)
            if profile.get('prop',{}).get('joint_sockets'):
                from .native_prop import bake
                from .prop_motion import baked
                native_joints = (bake(arm,anchors,baked(anchors,profile)),)
            elif profile.get('prop') and (include_mesh or options.get('prop_joint')):
                from . import prop_export
                motions = prop_export.tracks(anchors,profile)
                if options.get('prop_joint'):
                    joints = prop_export.add_joints(arm,anchors,motions)
                if include_mesh:
                    props = prop_export.add_meshes(arm,profile['prop'],transform,motions,joints)
            if joints or props or (not profile.get('prop') and profile.get('contacts', {}).get('grip')):
                from .grip_subframes import prepare
                refine_grip = prepare(arm, anchors, profile)
                if joints:
                    units = np.linalg.norm(np.asarray(arm.matrix_world)[:3,0])
                    parts = tuple(zip(joints,motions.values()))
                    refine_grip = prop_export.joint_sampler(*parts[0],refine_grip,units,parts[1:])
                elif len(props)>1:
                    refine_grip = prop_export.object_sampler(refine_grip,len(props))
            if any(layer.get('gaits') for layer in profile['layers']):
                from .gait_export import prepare
                refine_grip = prepare(arm, anchors, profile, refine_grip)
        if transform is not None:
            C=np.eye(4);C[:3,:3]=A
            M=Matrix((C@np.asarray(transform)@C.T).tolist())
            for obj in bpy.context.scene.objects:
                if obj.parent is None and obj not in props:obj.matrix_world=M@obj.matrix_world
        bpy.ops.object.select_all(action='DESELECT')
        types={'ARMATURE','MESH'} if include_mesh else {'ARMATURE'}
        for obj in bpy.context.scene.objects:
            if obj.type in types:obj.select_set(True)
        bpy.context.view_layer.objects.active=arm
        allowed = set(info['keyed_bones']) | body_dependencies(kind, arm)
        allowed.update((*joints,*native_joints))
        if face_weights:
            from .blender_face import bake_face, verify_fbx_face
            face_objects = [obj for obj in bpy.context.selected_objects if obj not in props]
            scene = bpy.context.scene
            path = Path(face_weights)
            if native_plan is not None:
                from .blender_cc_native import bake_native_face
                profile=json.loads(Path(io_path(options['face_rig'])).read_text(encoding='utf8')) if options.get('face_rig') else None
                bones,face_channels=bake_native_face(arm,face_objects,path,scene.frame_start,scene.frame_end,
                    native_plan,allowed,report,explicit_profile=profile)
                allowed.update(bones)
            elif options.get('face_rig'):
                from .custom_face import bake_custom
                profile=json.loads(Path(io_path(options['face_rig'])).read_text(encoding='utf8'))
                bones,face_channels=bake_custom(arm,face_objects,path,
                    scene.frame_start,scene.frame_end,profile,allowed,report)
                allowed.update(bones)
            else:
                eyes = set()
                if kind == 'pmx':
                    from .pmx_gaze import bake_gaze
                    eyes = bake_gaze(scene, arm, path, scene.frame_start, scene.frame_end)
                    allowed.update(eyes)
                    if eyes:
                        report(f'FBX face: {len(eyes)} PMX eye bones')
                face_channels = bake_face(face_objects, path,
                                          scene.frame_start, scene.frame_end, report,
                                          pmx=kind=='pmx', allow_empty=bool(eyes))
        temp=target.with_name('.'+target.stem+'-'+uuid.uuid4().hex+'.partial.fbx')
        try:
            with body_only_sampler(arm, allowed, refine=refine_grip, props=() if joints else props), preserve_fbx_specular_tint(kind == 'mixamo' and include_mesh):
                # Presets keep their exact hierarchy. For other rigs,
                # explicit terminal markers keep Blender's Ignore Leaf Bones
                # option from removing real terminal finger bones.
                status = bpy.ops.export_scene.fbx(filepath=io_path(temp),use_selection=True,object_types=types,add_leaf_bones=not (preset or (folder/'fusion-curls.npy').is_file()),
                    bake_anim=True,bake_anim_use_all_bones=False,bake_anim_use_all_actions=False,bake_anim_use_nla_strips=False,
                    bake_anim_simplify_factor=0.,use_mesh_modifiers=True,path_mode='COPY',embed_textures=True)
            if 'FINISHED' not in status:
                raise RuntimeError('Blender could not export the character FBX.')
            if face_weights:
                verify_fbx_face(temp, *face_channels)
            if kind == 'mixamo':
                from .fbx_check import verify
                report('Checking exported skeleton, frame timing and motion')
                checked = verify(temp, arm, allowed, out, include_mesh=include_mesh, props=props, joints=joints)
                report('FBX verified: '+json.dumps(checked))
                with Path(io_path(out/'fbx-checks.jsonl')).open('a', encoding='utf8') as stream:
                    stream.write(json.dumps(checked)+'\n')
            Path(io_path(temp)).replace(io_path(target))
        finally:Path(io_path(temp)).unlink(missing_ok=True)
    else:raise ValueError('Unknown character operation')
