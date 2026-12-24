"""Sequential Fusion coordinator. Each model stays in its own pinned worker."""
from pathlib import Path
import json
import os
import sys


def event(kind, **values):
    print('@@MOCAP@@'+json.dumps(dict(type=kind,**values)),flush=True)


def run(video,folder,first,end,mode,camera,rife,levels=None,depth=None,people=None,lens=None):
    from mocap.cli_workflows import run_jobs,environment,missing_models
    from mocap.workflow_jobs import video_jobs
    from mocap.motion_tools import MOTION_TOOLS
    from mocap.rgb_fusion import stage_source
    from mocap.resource_safety import enabled
    from mocap.storage import atomic_json
    if mode not in ('default','original') or camera not in ('static','moving','auto') or not 0<=first<end:
        raise ValueError('Invalid RGB Fusion settings.')
    folder=folder.resolve()
    from mocap.fusion_depth import validate_depth
    depth=validate_depth({"mode":"auto"} if depth is None else depth,fixed=camera=='static')
    if depth["mode"]=="precision" and abs(depth["time"]-first)>.51:
        raise ValueError("Calibration frame does not match the requested clip.")
    from mocap.manual_lens import ENV, KEY, matrix
    if lens is not None:
        if not isinstance(lens, dict):
            raise ValueError('Invalid manual lens settings.')
        matrix(lens, lens.get('width'), lens.get('height'))
    if camera == 'auto':
        from mocap.fusion_camera import is_static_camera
        camera = 'static' if is_static_camera(video, first, end) else 'moving'
        event('info', message='RGB Fusion · Camera: ' + camera)
    static=camera=='static'
    flow=dict(camera_interval=-1 if static else 0,fast_sam=True,sam_batch4=True,
              sam_gpu_crop=True,sam_hand_stride4=True,hamer=False,vggt_opt=True)
    env=environment(os.environ.get('RGB_MOCAP_COMPUTE_MODE','auto'),
                    dict(static_camera=static,smoothing='global'),flow)
    # Explicit Auto prevents a parent environment from leaking intrinsics into another clip.
    env[ENV] = json.dumps(lens, allow_nan=False, separators=(',', ':'))
    env['RGB_MOCAP_RESOURCE_SAFETY']='1' if enabled() else '0'
    if people is not None:
        from mocap.fusion_people import selection, reconstruct
        selected=selection(people,video,first,end,mode,rife,depth)
    plans=[]
    for model,label in [('exmr','ExMR'),('flowhmr','RGB Fusion')]:
        stages=MOTION_TOOLS[model].stages()
        if people is not None:
            stages=[s for s in stages if s!='track']
        missing=missing_models([s for s in stages if not (static and s=='flow_camera')],tool=model)
        if missing:raise ValueError('Missing model files: '+', '.join(missing))
        if people is None:
            plans.append(video_jobs(video,first,end,model,stages,result='initial',
                         workspace=folder/label,interpolation=rife,fps_mode=mode))
    folder.mkdir(parents=True,exist_ok=False)
    def report(message):
        event('info',message=message[-600:])
    if people is not None:
        ex,flow_project=reconstruct(selected,folder,video,first,end,levels,depth,flow,env,report)
    else:
        report('RGB Fusion 1/2 · ExMR')
        ex=run_jobs(plans[0],None,env,report)
        report('RGB Fusion 2/2 · FlowHMR')
        flow_project=run_jobs(plans[1][:1],None,env,report)
        stage_source(ex,flow_project,levels,depth)
        run_jobs(plans[1][1:],flow_project,env,report)
    atomic_json(folder/'fusion.json',dict(version=1,exmr=ex.relative_to(folder).as_posix(),
                result=flow_project.relative_to(folder).as_posix(),camera=camera,fps_mode=mode,depth=depth,
                **({KEY:lens} if lens is not None else {}), **({'people':selected.ids} if people is not None else {})))
    event('fusion_ready',root=str(folder/'RGB Fusion'),project=str(flow_project))


if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(root))
    from tools.source_launch import configure
    configure(root)
    try:
        video,folder,start,end,mode,camera,rife,*levels=sys.argv[1:]
        lens = None
        if len(levels) >= 2 and levels[-2] == '--lens-json':
            lens = json.loads(levels.pop())
            levels.pop()
        people=json.loads(levels.pop()) if len(levels)==6 else None
        depth=json.loads(levels.pop()) if len(levels)==5 else None
        run(Path(video),Path(folder),float(start),float(end),mode,camera,rife=='1',list(map(int,levels)) or None,depth,people,lens)
    except Exception as exc:
        event('failed',message='RGB Fusion: '+str(exc))
        raise
