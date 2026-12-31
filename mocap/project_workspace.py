"""One project, independent model result directories, and small UI metadata."""
from pathlib import Path
import json
import os
from .storage import atomic_json
from .motion_tools import require_offline_tool as require_supported_tool
from .motion_fps import DEFAULT, ORIGINAL, saved_mode

VERSION = 2



def _finite_view_number(value, name):
    from math import isfinite
    try:
        if type(value) in (int,float) and isfinite(value):return float(value)
    except OverflowError:
        pass
    raise ValueError('Invalid saved workspace '+name)


def validated_camera(camera):
    # Only the fields written by workspace_view are allowed to affect the
    # actual viewport. Unknown future metadata must never overwrite methods,
    # Qt state or renderer internals via setattr.
    if camera is None:return {}
    if not isinstance(camera,dict):raise ValueError('Invalid saved workspace camera.')
    result={}
    for key in ('yaw','pitch','distance'):
        if key in camera:
            value=_finite_view_number(camera[key], 'camera '+key)
            if key=='distance' and value<=0:raise ValueError('Invalid saved workspace camera distance.')
            result[key]=value
    for key in ('pan','scene_center','target'):
        if key in camera:
            value=camera[key]
            if not isinstance(value,(list,tuple)) or len(value)!=3:
                raise ValueError('Invalid saved workspace camera '+key)
            result[key]=[_finite_view_number(x,'camera '+key) for x in value]
    return result


def validated_view(view):
    # Validate all values before any current editor association is modified.
    if not isinstance(view,dict):raise ValueError('Invalid saved workspace view.')
    if 'source_time' in view:_finite_view_number(view['source_time'],'time')
    times=view.get('trim_time')
    if times is not None and times != []:
        if not isinstance(times,(list,tuple)) or len(times)!=2:
            raise ValueError('Invalid saved workspace trim.')
        first,last=(_finite_view_number(x,'trim') for x in times)
        if last<=first:raise ValueError('Invalid saved workspace trim.')
    validated_camera(view.get('camera'))
    return view

def read(root):
    value=json.loads((Path(root)/'project.json').read_text(encoding='utf-8'))
    if not isinstance(value,dict) or value.get('workspace_version')!=VERSION:
        raise ValueError('This is not a model-folder project. Create a new project from the video.')
    if type(value.get('active_model')) is not str:raise ValueError('Invalid saved workspace active model.')
    require_supported_tool(value['active_model'])
    models=value.get('models',{})
    if not isinstance(models,dict):raise ValueError('Invalid saved workspace models.')
    validated_view(value.get('view',{}))
    for model,entry in models.items():
        require_supported_tool(model)
        if not isinstance(entry,dict):raise ValueError('Invalid saved workspace model.')
        validated_view(entry.get('view',{}))
        for key in ('active','original_active'):
            if key in entry and (not isinstance(entry[key],str) or not entry[key].strip()):
                raise ValueError('Invalid saved workspace '+key)
        if saved_mode(entry) not in (DEFAULT,ORIGINAL):
            raise ValueError('Invalid saved workspace FPS mode.')
        if 'settings' in entry and not isinstance(entry['settings'],dict):
            raise ValueError('Invalid saved workspace settings.')
    return value


def is_workspace(project):
    try:
        value=json.loads((Path(project)/'project.json').read_text(encoding='utf-8'))
        return isinstance(value,dict) and value.get('workspace_version')==VERSION
    except (OSError,ValueError):return False


def root_for(project,state=None):
    project=Path(project).resolve()
    state=state if state is not None else json.loads((project/'project.json').read_text(encoding='utf-8'))
    if not isinstance(state,dict):raise ValueError('Invalid project manifest.')
    if state.get('workspace_version')==VERSION:
        read(project)
        return project
    relative=state.get('workspace_root')
    if relative is None:return None
    if not isinstance(relative,str) or not relative.strip():raise ValueError('Invalid workspace location')
    root=(project/relative).resolve()
    if root==project or not project.is_relative_to(root):raise ValueError('Invalid workspace location')
    read(root)
    return root


def child(root,relative,model=None):
    if not isinstance(relative,(str,os.PathLike)):
        raise ValueError('Invalid model project location')
    root=Path(root).resolve();path=(root/relative).resolve()
    boundary=root/model if model else root
    if path==root or not path.is_relative_to(boundary):raise ValueError('Invalid model project location')
    return path


def model_project(root,model,state=None,*,fps_mode=None):
    require_supported_tool(model)
    state=state if state is not None else read(root)
    entry=state.get('models',{}).get(model,{})
    mode=saved_mode(entry) if fps_mode is None else fps_mode
    relative=entry.get('original_active',f'{model}/original') if mode==ORIGINAL else entry.get('active',model)
    path=child(root,relative,model)
    if (path/'project.json').is_file():
        saved=json.loads((path/'project.json').read_text(encoding='utf-8'))
        if take_model(saved)!=model:
            raise ValueError('Saved model identity does not match its folder. Its files were preserved.')
    return path


def take_model(state):
    if not isinstance(state,dict) or not isinstance(state.get('pipeline',{}),dict):
        raise ValueError('Invalid saved take pipeline.')
    pipeline=state.get('pipeline',{})
    model=pipeline.get('model','gvhmr')
    if not isinstance(model,str):
        raise ValueError('Invalid saved take model.')
    return require_supported_tool(model).key


def incomplete_publication(project,state=None):
    """Check recoverable interrupted model publication before changing the editor."""
    project=Path(project)
    if state is None:
        path=project/'project.json'
        if not path.is_file():return None
        state=json.loads(path.read_text(encoding='utf-8'))
    model=state.get('pipeline',{}).get('model')
    if model not in ('prompthmr','mamma'):return None
    relative=state.get('people_root')
    if relative is not None and (not isinstance(relative,str) or not relative.strip()):
        raise ValueError('Invalid person group')
    # Use the same ancestry contract as the normal multi-person loader.
    from .people_store import root_for as person_group
    group=person_group(project,state)
    if not (group/(model+'_pending.json')).exists():return None
    if model=='prompthmr':
        return 'PromptHMR publication is incomplete. Reconstruct again; previous projects were preserved.'
    return 'MAMMA publication is incomplete. Reconstruct again to finish; previous projects were preserved.'


def take_open_error(project,state=None):
    """Validate fields required by the existing take loader, without opening it."""
    import math
    from .project_storage import source_video
    from .motion_fps import saved_rate
    project=Path(project)
    try:
        if state is None:
            path=project/'project.json'
            if not path.is_file():return None
            state=json.loads(path.read_text(encoding='utf-8'))
        take_model(state)
        if 'result' in state.get('pipeline',{}) and not isinstance(state['pipeline']['result'],str):
            raise ValueError('Invalid saved take result')
        if saved_mode(state) not in (DEFAULT,ORIGINAL):
            raise ValueError('Invalid saved take FPS mode')
        source=state.get('source',{})
        if not isinstance(source,dict):
            raise ValueError('Invalid saved take source')
        source_fps=source.get('fps')
        if source_fps is not None and (type(source_fps) not in (int,float) or not math.isfinite(source_fps) or source_fps<0):
            raise ValueError('Invalid saved source FPS')
        pending=incomplete_publication(project,state)
        if pending:return pending
        for key in ('frames','width','height'):
            if type(state[key]) is not int or state[key]<1:
                raise ValueError('Invalid '+key)
        fps=state.get('fps',30)
        start,end=state['start'],state['end']
        if any(type(x) not in (int,float) or not math.isfinite(x) for x in (fps,start,end)) or fps<=0 or end<=start:
            raise ValueError('Invalid take timing')
        if saved_mode(state)==ORIGINAL and saved_rate(state)<=0:
            raise ValueError('Invalid original frame rate')
        # The existing loader resolves these paths before using them. Missing
        # old media remains recoverable through the prepared project clip.
        source_video(project,state)
        if state['pipeline']['model']=='mamma':
            root=root_for(project,state)
            if root is not None:
                from .mamma_inputs import resolved_entries
                resolved_entries(root,read(root).get('mamma_inputs',[]))
    except (OSError,ValueError,TypeError,KeyError,AttributeError,ArithmeticError) as error:
        return 'Invalid saved take: '+str(error)
    return None


def range_key(start,end,*,rate=None,frames=None,source_hash=None):
    import hashlib
    if rate is not None:
        return hashlib.sha256(f'{frames[0]}|{frames[1]}|{rate}|{source_hash}|original-v1'.encode()).hexdigest()[:14]
    return hashlib.sha256(f'{start:.6f}|{end:.6f}|working-v1'.encode()).hexdigest()[:14]


def matches_timing(state, mode, trim):
    """Match only a valid cached time grid; never repair or coerce a manifest."""
    import math
    if not isinstance(state,dict) or saved_mode(state)!=mode:return False
    start,end,fps=(state.get(k) for k in ('start','end','fps'))
    try:
        if not all(type(v) in (int,float) and math.isfinite(v) for v in (start,end,fps)):
            return False
        return fps>0 and end>start and max(abs(start-trim[0]),abs(end-trim[1]))<=0.5/fps+1e-6
    except OverflowError:
        return False


def matching_timing_project(root,model,mode,trim):
    from .people_store import load_people, safe_child
    base=Path(root)/model
    missing=base/('original' if mode==ORIGINAL else 'clips')
    if model=='prompthmr':
        # A writer may finish or relocate a result while the editor lists it.
        dated=[]
        for path in (base/'results').glob('*/project.json'):
            try:dated.append((path.stat().st_mtime_ns,path))
            except OSError:continue
        paths=[p for _,p in sorted(dated,reverse=True)]
    else:
        paths=sorted(missing.glob('*/project.json'))
        if mode==DEFAULT:paths=[base/'project.json',*paths]
    for path in paths:
        try:
            state=json.loads(path.read_text(encoding='utf-8'))
            if not matches_timing(state,mode,trim):continue
            if state.get('pipeline',{}).get('model','gvhmr')!=model:continue
            if (path.parent/'prompthmr_pending.json').exists():continue
            selected=path.parent
            group=load_people(selected)
            if group:
                person=next((row for row in group['people'] if row['id']==group.get('active')),None)
                if person and person.get('takes'):
                    selected=safe_child(selected,person['takes'][0]['project'])
                    state=json.loads((selected/'project.json').read_text(encoding='utf-8'))
                    if state.get('pipeline',{}).get('model','gvhmr')!=model:continue
            if take_open_error(selected,state) is None:return selected
        except (OSError,ValueError,TypeError,KeyError,AttributeError,ArithmeticError):
            # An unrelated unreadable cache entry must not hide a healthy one.
            continue
    return missing


def create(root,source,info,model):
    require_supported_tool(model)
    root=Path(root).resolve()
    if (root/'project.json').exists():
        read(root)
        return root
    root.mkdir(parents=True,exist_ok=True)
    atomic_json(root/'project.json',dict(workspace_version=VERSION,name=root.name,
        source=info,media=None,time_offset=0.,active_model=model,models={},view={},origins=[]))
    return root


def _active_state(root,model,project=None,view=None,*,fps_mode=None,settings=None,take_state=None):
    # Build the next selection before publishing it. The editor also uses this
    # to stage both metadata files without modifying either existing manifest.
    state=read(root);require_supported_tool(model)
    state['active_model']=model
    entry=state.setdefault('models',{}).setdefault(model,{})
    if project is not None:
        project=Path(project).resolve()
        child(root,project.relative_to(Path(root).resolve()),model)
        take=take_state if take_state is not None else json.loads((project/'project.json').read_text(encoding='utf-8'))
        mode=saved_mode(take)
        relative=project.relative_to(Path(root).resolve()).as_posix()
        entry['original_active' if mode==ORIGINAL else 'active']=relative
        state['reference']=relative
        fps_mode=mode
    if fps_mode == ORIGINAL:
        entry['fps_mode']=ORIGINAL
    elif fps_mode == DEFAULT:
        entry.pop('fps_mode',None)
    if view is not None:
        entry['view']=view
        state['view']=view
    if settings is not None:
        previous=entry.get('settings')
        entry['settings']={**(previous if isinstance(previous,dict) else {}),**settings}
    return state


def set_active(root,model,project=None,view=None,*,fps_mode=None,settings=None):
    state=_active_state(root,model,project,view,fps_mode=fps_mode,settings=settings)
    atomic_json(Path(root)/'project.json',state)
    return state


def save_editor_selection(root,model,project,view,settings,*,take_state=None,mamma_inputs=None,mamma_active_camera=None):
    # The legacy save published take, root, then root again. A full disk or a
    # locked destination between those writes left incompatible editor state.
    # Preserve the old pair until both small replacement files are ready.
    state=_active_state(root,model,project,view,settings=settings,take_state=take_state)
    state['models'][model]['settings']=settings
    if mamma_inputs:
        state['mamma_inputs']=mamma_inputs
        state['mamma_active_camera']=mamma_active_camera
    root_manifest=Path(root)/'project.json'
    if take_state is None:
        atomic_json(root_manifest,state)
        return state
    if project is None or take_model(take_state)!=model:
        raise ValueError('Invalid active take; reopen the workspace before saving.')
    from .workflow_jobs import publish_output_batch
    import uuid
    import warnings
    rows=[]
    try:
        # Use same-directory staging and the existing recoverable replace
        # mechanism. Do not copy motion files or alter derived cache receipts.
        for target,value in ((Path(project)/'project.json',take_state),(root_manifest,state)):
            temporary=target.with_name('.rgbmocap-editor-'+uuid.uuid4().hex+'.tmp')
            rows.append((temporary,target,True))
            atomic_json(temporary,value)
        publish_output_batch(rows)
    finally:
        for temporary,_,_ in rows:
            try:temporary.unlink(missing_ok=True)
            except OSError as error:
                warnings.warn('Could not remove editor staging file '+str(temporary)+': '+str(error))
    return state


def media_path(root,state=None):
    root=Path(root).resolve();state=state if state is not None else read(root)
    return child(root,state['media']) if state.get('media') else Path(state['source']['path'])


def inherit(parent,target,state):
    root=root_for(parent,state)
    if root is not None:state['workspace_root']=os.path.relpath(root,target)
    return state
