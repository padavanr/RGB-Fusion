"""One project, independent model result directories, and small UI metadata."""
from pathlib import Path
import json
import os
from .storage import atomic_json
from .motion_tools import require_offline_tool as require_supported_tool, require_supported_project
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
    root=(project/relative).resolve()
    if root==project or not project.is_relative_to(root):raise ValueError('Invalid workspace location')
    read(root)
    return root


def child(root,relative,model=None):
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
    if (path/'project.json').is_file() and require_supported_project(path).key!=model:
        raise ValueError('Saved model identity does not match its folder. Its files were preserved.')
    return path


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


def matching_timing_project(root,model,mode,trim):
    base=Path(root)/model
    missing=base/('original' if mode==ORIGINAL else 'clips')
    paths=sorted(missing.glob('*/project.json'))
    if mode==DEFAULT:
        paths=[base/'project.json',*paths]
    if model=='prompthmr':
        paths=sorted((base/'results').glob('*/project.json'),key=lambda path:path.stat().st_mtime_ns,reverse=True)
    for path in paths:
        try:
            state=json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        if saved_mode(state)==mode and max(abs(state['start']-trim[0]),abs(state['end']-trim[1]))<=0.5/state['fps']+1e-6:
            from .people_store import load_people, safe_child
            if (path.parent/'prompthmr_pending.json').exists():
                continue
            try:
                group=load_people(path.parent)
            except (OSError, ValueError):
                continue
            if group:
                people=group['people']
                person=next((row for row in people if row['id']==group.get('active')),None)
                if person and person.get('takes'):
                    return safe_child(path.parent,person['takes'][0]['project'])
            return path.parent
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


def set_active(root,model,project=None,view=None,*,fps_mode=None,settings=None):
    state=read(root);require_supported_tool(model)
    state['active_model']=model
    entry=state.setdefault('models',{}).setdefault(model,{})
    if project is not None:
        project=Path(project).resolve()
        child(root,project.relative_to(Path(root).resolve()),model)
        mode=saved_mode(json.loads((project/'project.json').read_text(encoding='utf-8')))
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
    atomic_json(Path(root)/'project.json',state)
    return state


def media_path(root,state=None):
    root=Path(root).resolve();state=state if state is not None else read(root)
    return child(root,state['media']) if state.get('media') else Path(state['source']['path'])


def inherit(parent,target,state):
    root=root_for(parent,state)
    if root is not None:state['workspace_root']=os.path.relpath(root,target)
    return state
