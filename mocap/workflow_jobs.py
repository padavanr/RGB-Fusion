"""Workflow job arguments shared by the desktop and CLI."""
from pathlib import Path

from .queue_groups import grouped_jobs, join_single_pipeline

RESULT_STAGES = {'export', 'flow_export', 'footmr', 'handflow', 'correct'}
POST_STAGES = {'correct', 'export', 'flow_export'}


def correction_arguments(options, *, floor_last=False):
    floor = ['--floor', str(options['floor'])] if not options['auto_floor'] else []
    locks = ['--correction-preset', options['preset'], '--correction-mode', options['mode'],
             '--foot-lock', str(int(options['foot_lock'])), '--hand-lock', str(int(options['hand_lock'])),
             '--body-contact', str(int(options['body_contact'])),
             '--hand-floor-guard', str(int(options['hand_floor_guard'])), '--knee-pin', str(int(options['knee_pin'])),
             '--stay-in-place', str(int(options['stay_in_place'])),
             '--finger-smoothing', str(int(options['finger_smoothing'])),
             '--pelvis-offset', str(options['pelvis_offset'])]
    return locks + floor if floor_last else floor + locks


def video_jobs(video, start, end, model, stages, *, result=None, correction=None,
               workspace=None, interpolation=False, people_options=None, fps_mode='default'):
    args = ['--video', str(video), '--start', str(start), '--end', str(end)]
    if interpolation:
        args.append('--rife-interpolation')
    if fps_mode=='original':
        args += ['--fps-mode', fps_mode]
    if workspace is not None:
        args += ['--project', str(workspace)]
    if result or model != 'gvhmr':
        args += ['--motion-tool', model]
    if result:
        args += ['--result', result]
        if result.startswith('corrected_'):
            args += correction_arguments(correction)
    jobs = [('prepare', args)]
    for stage in stages:
        arguments = None
        if stage == 'sam31_people':
            arguments = people_options
        elif stage in RESULT_STAGES and result:
            arguments = ['--result', result]
        jobs.append((stage, arguments))
    return jobs


def next_job(jobs, project):
    remaining = join_single_pipeline(jobs, project)
    stage, arguments = remaining.pop(0)
    if arguments is None:
        arguments = ['--project', str(project)]
    elif stage in RESULT_STAGES | {'sam31_people','vidihand_arms'} and '--project' not in arguments:
        arguments = ['--project', str(project), *arguments]
    return stage, arguments, remaining


def person_jobs(root, ids, first, end, manifest, result, correction):
    fps = manifest['fps']
    begin = round((first - manifest['start']) * fps)
    finish = round((end - manifest['start']) * fps)
    return [('person', ['--project', str(root), '--person-id', str(person),
                        '--first-frame', str(begin), '--end-frame', str(finish),
                        '--result', result, *correction_arguments(correction, floor_last=True)])
            for person in ids]


def take_jobs(paths, stages, result):
    inference, post = [], []
    for path in paths:
        for stage in stages:
            queue = post if stage in POST_STAGES else inference
            queue.append((stage, ['--project', str(path), '--result', result]))
    return inference, post


def grouped_take_jobs(root, inference, pending, post):
    return grouped_jobs(inference, root) + pending + post


def export_row(project, kind, source, target, name, options, *, people_root=None, person_id=None):
    row = dict(project=str(project), kind=kind, source=str(source), target=str(target))
    row.update(rig_name=name, prepend_tpose=options.get('prepend_tpose', False),
               export_face=options.get('export_face', False), face_format=options.get('face_format', 'txt'),
               smooth_face=options.get('smooth_face', False), bvh_profile=options.get('bvh_profile', 'generic'))
    fmt = options.get('format', 'fbx')
    if fmt == 'fbx':
        if options.get('fbx_compatibility', False):
            row['fbx_compatibility'] = True
        for key in ('fbx_profile', 'fbx_rest_pose', 'ue5_target', 'ue5_in_place', 'ue5_include_mesh'):
            if key in options:
                row[key] = options[key]
    for key in ('place_at_origin', 'symmetric_rest'):
        row[key] = options.get(key, False) and fmt in ('fbx', 'bvh')
    row['origin_group'] = str(Path(project).resolve()) if person_id is None else f'person:{person_id}'
    for key, default in (('animate_camera', True), ('background_refine', False), ('camera_translation_scale', 1.)):
        row[key] = options.get(key, default)
    if people_root is not None:
        from .scene_export import context
        row['scene'] = context(people_root, project)
    return row


def scene_correction_jobs(root, people, kind, *, stages=('correct', 'export')):
    from .motion_tools import RESULTS, base_result, result_is_current, result_sources
    from .people_store import safe_child

    jobs, skipped = [], []
    bases = result_sources(base_result(kind))
    for person in people:
        for number, take in enumerate(person.get('takes', []), 1):
            project = safe_child(root, take['project'])
            available = all((project / RESULTS[base][0]).is_file() and result_is_current(project, base)
                            for base in bases)
            if available:
                jobs.extend((stage, ['--project', str(project), '--result', kind]) for stage in stages)
            elif person.get('checked'):
                skipped.append(f"{person['name']}, Take {number}")
    return jobs, skipped



def publish_output(source, target, *, replace=True):
    import os
    if replace:
        os.replace(source, target)
    elif os.name == 'nt':
        os.rename(source, target)
    else:
        os.link(source, target)
        source.unlink()


def publish_output_batch(rows):
    """Publish fully staged source motion files as one recoverable batch.

    Existing destinations are backed up in their own directory *before* any
    replacement. Prefer hardlinks (no second large export on NTFS); otherwise
    copy only the old destination, never the source motion. A failed
    replacement restores earlier destinations or reports retained backups.
    This does not claim atomic visibility across directories or recovery
    from forced process termination.
    """
    import os
    import shutil
    import stat
    import uuid
    import warnings
    rows=[(Path(source),Path(target),replace) for source,target,replace in rows]
    if len(rows)<=1:
        for source,target,replace in rows:publish_output(source,target,replace=replace)
        return
    if len({target.resolve() for _,target,_ in rows})!=len(rows):
        raise ValueError('Duplicate export destination.')
    def identity(path):
        value=path.lstat()
        return value.st_dev,value.st_ino,value.st_size,value.st_mtime_ns,stat.S_IFMT(value.st_mode)
    def present(path):
        try:return identity(path)
        except FileNotFoundError:return None
    backups={}
    before={}
    published=[]
    recovery=[]
    keep=set()
    try:
        # Prepare rollback data for every existing replaceable destination.
        # Abort before publishing if even one cannot be protected.
        for _,target,replace in rows:
            old=present(target);before[target]=old
            if old is None:continue
            if not replace:raise FileExistsError('Export destination already exists: '+str(target))
            if old[-1]!=stat.S_IFREG:
                raise ValueError('Choose a regular file as the export destination: '+str(target))
            backup=target.with_name('.rgbmocap-export-'+uuid.uuid4().hex+'.backup')
            try:
                os.link(target,backup,follow_symlinks=False)
            except FileExistsError:raise
            except OSError:
                with backup.open('xb') as dst:
                    backups[target]=backup
                    with target.open('rb') as src:shutil.copyfileobj(src,dst,4*1024**2)
                shutil.copystat(target,backup,follow_symlinks=False)
            else:backups[target]=backup
            if present(target)!=old:
                raise OSError('Export destination changed while preparing the batch: '+str(target))
        for source,target,_ in rows:
            old=before[target]
            if present(target)!=old:
                raise OSError('Export destination changed during the batch: '+str(target))
            # New paths must remain no-replace even if a dialog accepted
            # replacement of some of the other old destinations.
            after=identity(source)
            publish_output(source,target,replace=old is not None)
            published.append((target,after))
    except Exception as error:
        for target,after in reversed(published):
            backup=backups.get(target)
            try:
                # A concurrent external writer wins; never undo their data.
                if present(target)!=after:raise OSError('Export destination changed after publication.')
                if backup is None:target.unlink()
                else:os.replace(backup,target)
            except OSError:
                if backup is not None:keep.add(backup)
                recovery.append(str(backup if backup is not None else target))
        if recovery:
            raise OSError('Could not roll back every export. Recovery files or affected paths: '+', '.join(recovery)+'; original error: '+str(error)) from error
        raise
    finally:
        for backup in backups.values():
            if backup in keep:continue
            try:backup.unlink(missing_ok=True)
            except OSError as error:
                # Committed outputs are usable even if an antivirus briefly
                # prevents removal of an old recovery copy.
                warnings.warn('Could not remove export recovery copy '+str(backup)+': '+str(error))



def sam31_arguments(prompt, time, points):
    import json
    return ['--sam31-options', json.dumps(dict(prompt=prompt, time=time, points=points), ensure_ascii=True)]
