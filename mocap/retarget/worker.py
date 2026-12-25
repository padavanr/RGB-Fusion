"""Transactional import/retarget jobs. A failed job never replaces a usable character."""
import json,os,shutil,subprocess,sys,time
from pathlib import Path
from uuid import uuid4
from zipfile import BadZipFile
from mocap.storage import atomic_json
from .file_paths import io_path
from .runtime import blender

BAKED_FACE_FORMATS = {'shape_keys': 'fbx', 'pmx_morphs': 'vmd'}

def report(text):print('CHARACTER: '+text,flush=True)


def _auto_pulse(anchors, profile, fps):
    """Optional clean-up must never discard a completed character bake."""
    from numpy.linalg import LinAlgError
    last = -1

    def progress(pct):
        nonlocal last
        if pct//10 > last:
            last = pct//10
            report(f'Pulse: checking motion {pct}%')

    start = time.perf_counter()
    try:
        from ..motion_audit import automatic
        profile, info = automatic(anchors,profile,fps,progress)
    except (OSError, EOFError, BadZipFile, ValueError, TypeError, KeyError, IndexError,
            ArithmeticError, RuntimeError, LinAlgError, MemoryError) as error:
        report('Pulse unavailable: '+str(error))
        info = dict(applied=False, reason='unavailable')
    return profile, dict(info, seconds=round(time.perf_counter()-start,4))


def invoke(mode,out,*args):
    command=[str(blender()),'-b','--factory-startup','--disable-autoexec','--threads','3','--python-exit-code','1','--python',str(Path(__file__).with_name('blender_entry.py')),'--',mode,str(out),*map(str,args)]
    env=dict(os.environ,PYTHONUTF8='1',PYTHONIOENCODING='utf-8')
    with (out/'blender.log').open('a',encoding='utf8') as log:
        p=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding='utf8',errors='replace',env=env,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        tail=[]
        for line in p.stdout:
            log.write(line);tail=(tail+[line])[-25:]
            if line.startswith('CHARACTER:'):print(line.strip(),flush=True)
        p.stdout.close()
        if p.wait():raise RuntimeError('Character processing failed:\n'+''.join(tail)[-2500:])

def face_weights(take,path,smooth):
    """Write the take's tracked ARKit weights for baking onto the character's shape keys."""
    import numpy as np
    from ..face_export import character_weights
    if not take.get('source'):
        raise ValueError('Character face needs the source take. Retarget the character again.')
    channels,weights=character_weights(take['source'],smooth=smooth)
    np.savez(io_path(path),channels=np.asarray(channels),weights=weights)
    return str(path)


def preview_face_weights(project, folder):
    from ..face_data import FILE, root_for

    try:
        if (root_for(project) / FILE).is_file():
            path = folder / 'face-preview-weights.npz'
            face_weights(dict(source=str(project)), path, smooth=True)
            return (path,)
    except (OSError, ValueError, KeyError, TypeError, BadZipFile, EOFError) as error:
        report(f'Face preview unavailable: {error}')
    try:
        # A supported relative-morph rig may be retargeted before Track Face.
        # Save its static binding once with neutral weights, so a later capture
        # can animate the same body take without retargeting the body again.
        from ..face_data import CHANNELS, manifest
        from ..face_rig import auto_profile
        import numpy as np
        info = json.loads((folder/'import.json').read_text(encoding='utf8'))
        kind = info['kind']
        if kind != 'pmx':
            rig = json.loads((folder/(kind+'-rig.json')).read_text(encoding='utf8'))
            if auto_profile(rig.get('face_morphs', ()))['bindings']:
                frames = int(manifest(project)['frames'])
                if 0 < frames <= (16 * 1024**2) // (4 * len(CHANNELS)):
                    path = folder / 'face-preview-weights.npz'
                    np.savez(io_path(path), channels=np.asarray(CHANNELS),
                             weights=np.zeros((frames,len(CHANNELS)),dtype=np.float32))
                    return (path,)
    except (OSError, ValueError, KeyError, TypeError, BadZipFile, EOFError) as error:
        report(f'Face preview unavailable: {error}')
    return ()


def export_take(job, out, take, target, weights=None):
    folder = Path(job['animation']) / take['folder']
    experimental = job.get('experimental_postprocessing') is True
    options = dict(format=job.get('format', 'fbx'), include_mesh=job.get('include_mesh', True),
                   experimental_postprocessing=experimental)
    if experimental and job.get('prop_joint'):
        options['prop_joint'] = True
    if weights is not None:
        options['face_weights'] = weights
        if job.get('face_rig') is not None:
            from ..face_rig import save_profile
            if options['format'] != 'fbx':
                raise ValueError('Custom face rig requires FBX.')
            profile = out / 'face-rig.json'
            save_profile(profile, job['face_rig'])
            options['face_rig'] = str(profile)
    if options['format'] == 'vmd':
        options['vmd_placement'] = job.get('vmd_placement', 'original')
        options['vmd_root_bone'] = job.get('vmd_root_bone', 'root')
        options['vmd_foot_ik'] = job.get('vmd_foot_ik', False)
    transform = take.get('transform')
    receipt_path = folder / 'receipt.json'
    if take.get('source') and receipt_path.is_file():
        from ..export_options import align_auto_floor, recorded_auto_floor
        from ..result_artifacts import file_stat

        receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
        kind = receipt.get('result')
        source = Path(take['source'])
        from ..scene_floor import scene_root
        root = scene_root(source)
        if root is not None:
            from ..camera_alignment import SCENE_FILENAME, read_scene
            if (root / SCENE_FILENAME).is_file():
                from ..motion_tools import result_is_current
                if kind and not result_is_current(source, kind):
                    raise ValueError('Scene motion changed. Retarget the character again before exporting.')
                if read_scene(root) is not None:
                    from ..scene_export import context
                    transform = context(root, source)['transform']
        correction_report = source / f'{kind}_correction.json'
        expected = receipt.get('source_stats', {}).get(str(correction_report))
        if correction_report.is_file():
            if expected is not None and file_stat(correction_report) != expected:
                raise ValueError('Motion Correction changed. Retarget the character again before exporting.')
            if root is not None and not receipt.get('shared_camera_contacts'):
                correction = json.loads(correction_report.read_text(encoding='utf-8'))
                if (correction.get('shared_floor') or {}).get('camera_aligned'):
                    raise ValueError('This character uses an outdated adjusted floor. Retarget it again before exporting.')
            if expected is not None:
                aligned = align_auto_floor(transform, recorded_auto_floor(source, kind))
                if aligned is not transform:
                    transform = aligned.tolist()
    invoke('export',out,folder,target,json.dumps(transform),job['source_name'],json.dumps(options))


def remove_export_temp(path):
    try:
        path.unlink(missing_ok=True)
    except OSError as error:
        report(f'Could not remove temporary export file {path}: {error}')


def publish_face_takes(staged, targets):
    """Preserve every existing destination if publishing any take fails."""
    backups = {}
    published = []
    try:
        for target in targets:
            if target.exists() or target.is_symlink():
                backup = target.with_name(f'.rgbmocap-{uuid4().hex}.backup')
                try:
                    os.link(target, backup, follow_symlinks=False)
                except OSError:
                    try:
                        shutil.copy2(target, backup, follow_symlinks=False)
                    except OSError:
                        remove_export_temp(backup)
                        raise
                backups[target] = backup
        for pending, target in zip(staged, targets):
            pending.replace(target)
            published.append(target)
    except OSError as error:
        recovery_paths = []
        for target in reversed(published):
            backup = backups.pop(target, None)
            try:
                if backup is None:
                    target.unlink()
                else:
                    backup.replace(target)
            except OSError:
                recovery_paths.append(str(backup if backup is not None else target))
        if recovery_paths:
            raise RuntimeError(f'Could not roll back the character export. Recovery files: {", ".join(recovery_paths)}') from error
        raise
    finally:
        for backup in backups.values():
            remove_export_temp(backup)


def export_takes(job, out):
    takes, files = job['takes'], job['files']
    baked_format = BAKED_FACE_FORMATS.get(job.get('face_format')) if job.get('export_face') else None
    if baked_format is None:
        for i, (take, target) in enumerate(zip(takes, files), 1):
            report(f'Exporting character take {i}/{len(takes)}')
            export_take(job, out, take, target)
        return

    if baked_format == 'vmd' and job.get('format') != 'vmd':
        raise ValueError('PMX facial morphs require VMD export.')
    if baked_format == 'fbx' and (job.get('format', 'fbx') != 'fbx' or not job.get('include_mesh', True)):
        raise ValueError('Character shape keys require FBX export with the mesh included.')
    targets = [Path(io_path(file)) for file in files]
    if len(takes) != len(targets) or len(set(targets)) != len(targets):
        raise ValueError('Character export requires a distinct output file for each take.')
    if baked_format == 'fbx' and job.get('animation'):
        for take in takes:
            if not take.get('folder'):
                continue
            record=Path(job['animation'])/take['folder']/'import.json'
            if record.is_file() and 'cc_native_face' in json.loads(record.read_text(encoding='utf8')) and job.get('smooth_face') is not True:
                raise ValueError('Experimental native CC export uses the same smoothed canonical face track as preview.')
    weights = [
        face_weights(take, out / f'face-{i}.npz', job.get('smooth_face', False))
        for i, take in enumerate(takes)
    ]
    staged = [target.with_name(f'.rgbmocap-{uuid4().hex}.{baked_format}') for target in targets]
    try:
        for i, (take, pending, face) in enumerate(zip(takes, staged, weights), 1):
            report(f'Exporting character take {i}/{len(takes)}')
            export_take(job, out, take, pending, face)
        publish_face_takes(staged, targets)
    finally:
        for pending in staged:
            remove_export_temp(pending)


def main(args):
    # Packaged workers run with -I, which ignores PYTHONIOENCODING/PYTHONUTF8.
    # QProcess decodes these pipes as UTF-8, regardless of the Windows locale.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8', errors='backslashreplace')
    request=Path(args[args.index('--request')+1]);job=json.loads(request.read_text(encoding='utf8'))
    out=Path(job['output']);out.mkdir(parents=True,exist_ok=False);start=time.perf_counter()
    if job['mode']=='keyframe_base':
        asset=Path(job['asset'])
        for name in ('mixamo-rest.blend','mixamo-rig.json','mixamo-canonical.npz','import.json'):
            shutil.copy2(asset/name,out/name)
        invoke('keyframe_base',out,job['frames'],job['fps'])
        result=dict(frames=job['frames'],fps=job['fps'])
    elif job['mode']=='layer_anchors':
        invoke('layer_anchors',out,job['folder'])
        path=out/'animation-anchors.json'
        atomic_json(Path(job['folder'])/path.name,json.loads(path.read_text(encoding='utf8')))
        result={}
    elif job['mode']=='export_group':
        from .group_export import publish_group
        result=publish_group(job, out)
    elif job['mode']=='adopt':
        rows=[]
        for c in job['characters']:
            report('Saving imported character '+c['name'])
            shutil.copytree(Path(job['source'])/c['asset'],out/c['id']/'asset')
            rows.append(dict(c,asset=job['prefix']+'/'+c['id']+'/asset'))
        result=dict(characters=rows)
    elif job['mode']=='inspect_fbx':
        invoke('inspect_fbx',out,job['file'])
        result=dict(parents=json.loads((out/'bones.json').read_text(encoding='utf8')))
    elif job['mode']=='import':
        for option in ('cc_native_face','cc_auto_native'):
            if option in job and type(job[option]) is not bool:
                raise ValueError('Invalid native CC face selection.')
        explicit=job.get('cc_native_face') is True
        automatic=job.get('cc_auto_native') is True
        if automatic and (explicit or 'mapping' in job or job.get('preset')):
            raise ValueError('Automatic native CC requires an ordinary direct FBX import.')
        native=('--cc-native-face',) if explicit else (('--cc-auto-native-face',) if automatic else ())
        if job.get('preset'):
            if job['preset'] not in ('ue4','manny','quinn','mixamo'):
                raise ValueError('Unknown preset')
            invoke('import',out,job['file'],'preset',job['preset'],*native)
        elif 'mapping' in job:
            atomic_json(out/'mapping.json',job['mapping'])
            invoke('import',out,job['file'],'custom',*native)
        else:
            invoke('import',out,job['file'],*native)
        result=json.loads((out/'import.json').read_text(encoding='utf8'))
    elif job['mode']=='export':
        export_takes(job, out)
        if job.get('export_face') and job.get('face_format') not in BAKED_FACE_FORMATS:
            from ..face_export import publish
            rows=[(dict(project=take['source'],target=target,rig_name=job['source_name'],
                        face_format=job.get('face_format','txt'),smooth_face=job.get('smooth_face',False)),None,False)
                  for take,target in zip(job['takes'],job['files']) if take.get('source')]
            # Face sidecars also report face_output/face_error metadata. A
            # completed FBX must not become a failed worker because a status
            # callback rejected an otherwise valid publication.
            publish(rows,lambda _event, **info: report(info.get('message') or info.get('face_error') or 'Face export status'))
        result=dict(files=job['files'])
    else:
        from .source import prepare,stamp
        from mocap import gemx_result
        experimental = job.get('experimental_postprocessing') is True
        asset=Path(job['asset']);kind=json.loads((asset/'import.json').read_text(encoding='utf-8'))['kind'];takes=[]
        for i,take in enumerate(job['takes']):
            folder=out/f'take-{i}';folder.mkdir()
            report(f'Take {i+1}/{len(job["takes"])}: preparing selected source')
            for name in [f'{kind}-rest.blend',f'{kind}-rig.json',f'{kind}-canonical.npz',f'{kind}-contact-geometry.npz','import.json']:
                shutil.copy2(asset/name,folder/name)
            project=Path(take['project'])
            face = preview_face_weights(project, folder) if job.get('preview_face') else ()
            bake_args = (*face, '--experimental-postprocessing') if experimental else face
            if not experimental and kind == 'mixamo' and take.get('layers') is not None:
                # Preserve edits across a stable retarget. Blender records their new
                # bind matrices, but neither the bake nor the export applies the profile.
                atomic_json(folder/'animation-layers.json', take['layers'])
            fusion_initial = False
            if gemx_result.is_project(project):
                from mocap.motion_tools import result_is_current
                from mocap.gemx_correct import selected
                if not result_is_current(project, job['result']):
                    raise ValueError('The selected native SOMA result is unavailable.')
                state=gemx_result.manifest(project)
                files=('project.json',gemx_result.RECEIPT,*gemx_result.FILES)
                folder_source = project if job['result']=='initial' else selected(project)[0]
                files = [project/name for name in files]
                if folder_source != project:
                    from mocap.gemx_correct import RECORD
                    files += [project/RECORD, folder_source/gemx_result.POSE, folder_source/gemx_result.MESH]
                receipt=dict(frames=state['frames'],fps=state['fps'],source_stats=stamp(files))
                diagnostic=dict(source='SOMA Native77',method='rest-relative')
                report(f'Take {i+1}/{len(job["takes"])}: baking native SOMA motion')
                invoke('bake_soma',folder,kind,project,folder_source,*bake_args)
            else:
                from .pipeline import run
                receipt=prepare(project,job['result'],folder)
                report(f'Take {i+1}/{len(job["takes"])}: solving contact retargeting')
                fusion = (project/'rgb_fusion.json').is_file()
                diagnostic=run(folder,kind)
                from .fusion_polish import polish, verify_bake
                fusion_initial = experimental and kind == 'mixamo' and job['result'] == 'initial' and fusion
                if fusion_initial:
                    from .adaptive_retarget import adapt
                    diagnostic['adaptive_arms'] = adapt(folder, take, receipt)
                polish(project,folder,kind,receipt,job['result'])
                if experimental and take.get('rod'):
                    from .rod_bake import prepare_handle
                    prepare_handle(folder,take,receipt)
                report(f'Take {i+1}/{len(job["takes"])}: baking body bones')
                invoke('bake',folder,kind,*bake_args)
                verify_bake(folder,receipt)
                if experimental and receipt.get('rod') and take['rod'].get('trajectory'):
                    from ..handle_grip import bake_shaft, refine_widths
                    bake_shaft(folder, take, receipt)
                    if refine_widths(folder, receipt):
                        report('Fitting fingers to the final handle profile')
                        invoke('bake',folder,kind,*bake_args)
                        verify_bake(folder,receipt)
                        bake_shaft(folder, take, receipt)
            if experimental and kind == 'mixamo':
                from . import animation_layers as layers, contact_lock
                anchors = layers.load_anchors(folder)
                if anchors['frames'] != receipt['frames']:
                    raise ValueError('Animation layers and retargeted clip differ in length.')
                profile = take.get('layers') or dict(version=1, layers=[], contacts=contact_lock.settings(receipt['fps']))
                layers.validate(profile, receipt['frames'], anchors['roles'])
                if fusion_initial and take.get('layers') is None:
                    profile, diagnostic['pulse'] = _auto_pulse(anchors,profile,receipt['fps'])
                    # A prop is an explicit editing choice. Never scan footage or
                    # add constraints to a new body capture behind the user's back.
                atomic_json(folder/'animation-layers.json',profile)
            if face:
                remove_export_temp(Path(io_path(face[0])))
            if stamp(map(Path,receipt['source_stats']))!=receipt['source_stats']:
                raise RuntimeError('Source changed during retargeting. Apply your changes and retarget again.')
            atomic_json(folder/'receipt.json',dict(receipt,diagnostic=diagnostic))
            takes.append(dict(folder=f'take-{i}',start=take['start'],frames=receipt['frames'],fps=receipt['fps'],transform=take.get('transform'),source=take['project']))
            if receipt.get('rod') and (folder/'handle-preview.npy').is_file():
                takes[-1]['rod']=receipt['rod']
        result=dict(takes=takes,source_name=job['source_name'],result=job['result'])
    result['seconds']=time.perf_counter()-start
    atomic_json(out/'complete.json',result)
    report('Complete')

if __name__=='__main__':main(sys.argv[1:])
