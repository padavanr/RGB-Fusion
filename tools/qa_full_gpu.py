"""Explicit hardware acceptance. --plan performs no hardware probing or writes.

Run only on a separately prepared Fusion installation on the target GPU.
A real execution needs the GPU UUID, expected compute capability, dedicated
test-installation confirmation and a NEW results folder. No pack/download.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROUTES={
    'gvhmr': ['--camera','static','--handflow','--no-htd','--no-footmr','--no-correction','--no-rife'],
    'exmr': ['--camera','static','--no-correction','--no-rife'],
    'flowhmr':['--camera','static','--hamer','--no-correction','--no-rife'],
    'gemx':['--gemx-smoothing','off','--no-correction','--no-rife'],
}
MATRIX=[
    ('Maxwell','5.0/5.2'),('Pascal','6.0/6.1'),('Volta','7.0'),
    ('Turing','7.5'),('Ampere','8.0/8.6'),('Ada','8.9'),('Blackwell','12.0'),
]

def sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as src:
        for chunk in iter(lambda:src.read(1024**2),b''):digest.update(chunk)
    return digest.hexdigest()

def write_json(path,value):
    from uuid import uuid4
    tmp=path.with_name(path.name+'.'+uuid4().hex+'.tmp')
    try:
        tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
        os.replace(tmp,path)
    finally:tmp.unlink(missing_ok=True)

def commands(root,work,video,model,start,end,compute,refine):
    if model not in ROUTES:raise ValueError('Unknown full-body GPU route')
    if not all(math.isfinite(x) for x in (start,end)) or not 0<=start<end:
        raise ValueError('Choose a finite, nonempty benchmark trim')
    base=[str(root/'runtime/python.exe'),'-I','-X','utf8','-B','-u',str(root/'cli_boot.py')]
    route=list(ROUTES[model])
    if model=='gvhmr' and refine:
        route=[x for x in route if x not in ('--no-htd','--no-footmr')]+['--htd','--footmr']
    elif refine:raise ValueError('--with-body-refiners only applies to GVHMR')
    return {'reconstruct':base+['reconstruct',str(video),'--model',model,'--project',str(work/'workspace'),
              '--start',str(start),'--end',str(end),'--compute',compute,*route,'--json'],
            'export_bvh':base+['export',str(work/'workspace'),'--model',model,'--format','bvh',
                              '--output',str(work/'motion.bvh'),'--json'],
            'export_fbx':base+['export',str(work/'workspace'),'--model',model,'--format','fbx',
                              '--output',str(work/'motion.fbx'),'--json']}

def require_isolated(args):
    root=args.root.resolve(strict=True);video=args.video.resolve(strict=True)
    out=args.out.resolve()
    # Dedicated prepared source/runtime instance, not the existing G:\Mocap
    # installation; user chooses a fresh results directory outside it.
    if not args.dedicated_installation or not args.gpu_uuid or not args.expected_cc:
        raise ValueError('Execution requires --dedicated-installation, --gpu-uuid and --expected-cc')
    if root==Path(r'G:\Mocap').resolve():raise ValueError('Use a separate prepared QA installation.')
    if out.exists() or out==root or out.is_relative_to(root) or root.is_relative_to(out):
        raise ValueError('Choose a new results directory outside the tested installation.')
    protected=Path(r'G:\Mocap').resolve()
    for folder in ('projects','models','config','cache','character_scenes','runtime','runtime_hand','runtime_flow','runtime_exmr','runtime_gemx'):
        if out.is_relative_to(protected/folder):
            raise ValueError('Results cannot be written into an installed Fusion data directory.')
    if not video.is_file() or not (root/'cli_boot.py').is_file() or not (root/'runtime/python.exe').is_file():
        raise ValueError('Use a readable video and a fully prepared test installation; no installation is performed.')
    if not (root/'runtime_character/blender.exe').is_file():
        raise ValueError('The test installation needs its existing Blender runtime for FBX readback.')
    return root,video,out

def gpu_inventory(root,args,env,record):
    # This function is called only after all explicit execution confirmations.
    query=['nvidia-smi','--query-gpu=uuid,name,driver_version,memory.total,memory.free','--format=csv,noheader,nounits']
    import csv
    rows=list(csv.reader(subprocess.check_output(query,text=True,encoding='utf-8',errors='replace').splitlines()))
    hits=[list(map(str.strip,row)) for row in rows if len(row)==5 and row[0].strip()==args.gpu_uuid]
    if len(hits)!=1:raise RuntimeError('The exact NVIDIA UUID is not available; no other accelerator is substituted.')
    uuid,name,driver,total,free=hits[0]
    env['CUDA_VISIBLE_DEVICES']=uuid
    # Query the actual installed Torch on the selected CUDA device. A known
    # kernel must execute; architecture metadata alone is not a pass.
    code="""import json,torch
if not torch.cuda.is_available() or torch.cuda.device_count()!=1: raise RuntimeError('Exactly one requested CUDA adapter must be visible')
p=torch.cuda.get_device_properties(0)
a=torch.arange(16,device='cuda',dtype=torch.float32).reshape(4,4)
b=a@torch.eye(4,device='cuda',dtype=torch.float32)
assert torch.equal(a,b), 'CUDA known answer mismatch'
torch.cuda.synchronize()
print(json.dumps(dict(name=p.name,cc=[p.major,p.minor],vram_bytes=p.total_memory,torch=torch.__version__,cuda=torch.version.cuda,arch=torch.cuda.get_arch_list(),python=__import__('sys').version.split()[0],fp32_kernel=True)))"""
    python=root/'runtime/python.exe'
    activate="import sys;from pathlib import Path;sys.path.insert(0,str(Path.cwd()));from mocap.runtime_registry import activate;activate(Path.cwd(),PROFILE);"
    profile={'gvhmr':'shared','flowhmr':'flow','exmr':'exmr'}.get(args.model)
    if args.model=='gemx':
        # The GEM-X environment is generation-pinned. Its configuration is
        # validated in the installed app; no package setup or fallback.
        cfg_code="import sys;from pathlib import Path;sys.path.insert(0,str(Path.cwd()));from mocap.gemx_runtime import configuration;print(configuration()['python'])"
        python=Path(subprocess.check_output([str(python),'-I','-B','-c',cfg_code],cwd=root,env=env,text=True).strip())
        probes=[('gemx',python,code)]
    else:
        if profile=='exmr':python=root/'runtime_exmr/python.exe'
        probes=[(profile,python,activate.replace('PROFILE',repr(profile))+code)]
        if args.model=='gvhmr':
            probes.append(('hand',python,activate.replace('PROFILE',repr('hand'))+code))
    runtime={}
    inventory=dict(uuid=uuid,name=name,driver=driver,vram_mib=int(total),free_mib_before=int(free),runtime=runtime)
    record['gpu']=inventory
    for key,py,program in probes:
        result=subprocess.run([str(py),'-I','-B','-c',program],cwd=root,env=env,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=120)
        if result.returncode:raise RuntimeError(f'{key} CUDA runtime cannot execute on selected adapter: '+(result.stderr[-1800:] or result.stdout[-1800:]))
        detail=json.loads(result.stdout.splitlines()[-1])
        if '.'.join(map(str,detail['cc']))!=args.expected_cc:
            raise RuntimeError('Selected adapter compute capability differs from expected target.')
        runtime[key]=detail
    return inventory

def run_cli(cmd,root,env,log,timeout):
    start=time.monotonic()
    with log.open('wb') as stderr:
        # Worker CLI has its own guard and tears down its child workers on
        # failure; no update/install or automatic model fetch is attempted.
        from mocap.cli_runner import stop_worker
        with subprocess.Popen(cmd,cwd=root,env=env,stdout=subprocess.PIPE,stderr=stderr) as p:
            try:stdout,_=p.communicate(timeout=timeout)
            except BaseException:
                # The CLI/worker tree was created by this invocation. Stop
                # only that owned tree if the acceptance deadline expires.
                stop_worker(p)
                raise
            if p.returncode:
                raise RuntimeError(f'CLI exited {p.returncode}; see {log.name}. No fallback to CPU Lite.')
    raw=stdout.decode('utf-8',errors='strict').strip()
    result=json.loads(raw)
    if not isinstance(result,dict) or result.get('failed'):raise RuntimeError(f'CLI reported incomplete work; see {log.name}')
    return result,round(time.monotonic()-start,3)

def check_source(args,project,kind):
    import numpy as np
    from mocap import full_motion_acceptance as validation
    from mocap.motion_tools import RESULTS,result_is_current
    state=json.loads((project/'project.json').read_text(encoding='utf-8'))
    frames,fps=state['frames'],float(state['fps'])
    if state['pipeline']['model']!=args.model or not result_is_current(project,kind):
        raise ValueError('Native motion receipt missing, stale or not the requested engine.')
    options=dict(expected_frames=frames,expected_fps=fps,require_all_fingers_moving=not args.allow_static_fingers)
    if args.model=='gemx':
        from mocap.gemx_result import load_rig,POSE
        rig=load_rig(project);world=np.load(project/POSE,mmap_mode='r')
        summary=validation.validate_world_motion(rig['names'],rig['parents'],world,fps,**options)
        path=world[:,0,:3,3]
        del world
        if len(rig['names'])!=77:raise ValueError('Native GEM-X must retain all 77 SOMA bones.')
        extra={'native_bones':len(rig['names'])}
    elif args.model=='flowhmr':
        import torch
        params=torch.load(project/RESULTS[kind][0],map_location='cpu',weights_only=False)
        summary=validation.validate_smplh(params,fps,**options)
        path=params['trans'][0].detach().cpu().numpy()
        from mocap.flow_hamer import load_hands
        if not (project/'flow_hamer_receipt.json').is_file():raise ValueError('Requested HaMeR hand refinement is missing.')
        _,valid=load_hands(project,frames)
        if not valid.any(0).all():raise ValueError('HaMeR did not capture both hands.')
        extra={'native_bones':52,'hand_detection_coverage':valid.mean(0).tolist()}
    else:
        import torch
        filename,key=RESULTS[kind]
        params=torch.load(project/filename,map_location='cpu',weights_only=False)[key]
        # HandFlow/ExMR/Flow must publish all physical residual rotations;
        # a body-only take, PCA-only fingers or CPU Lite cannot pass.
        for side in ('left_hand_pose','right_hand_pose'):
            if side not in params or tuple(params[side].shape)!=(frames,45):
                raise ValueError('Full physical 45D finger channels are missing: '+side)
        import smplx
        from mocap.models import BY_KEY
        model=smplx.SMPLX(str(BY_KEY['smplx'].path),use_pca=False,flat_hand_mean=False).eval()
        means={side:getattr(model,side+'_hand_mean').detach().cpu().numpy() for side in ('left','right')}
        summary=validation.validate_smplx(params,fps,hand_means=means,**options)
        path=params['transl'].detach().cpu().numpy()
        extra={'physical_finger_residuals_per_hand':45}
        if args.model=='gvhmr':
            if not kind.startswith('handflow_'):raise ValueError('HandFlow result missing after full GPU reconstruction.')
            receipt=json.loads((project/'handflow_report.json').read_text(encoding='utf-8'))
            coverage=receipt['detection_coverage'];details=receipt['details']
            if (receipt['frames']!=frames or not isinstance(coverage,list) or len(coverage)!=2
                    or any(not 0<x<=1 for x in coverage) or not details.get('fp32')
                    or not receipt.get('body_and_wrists_unchanged') or receipt.get('cached') is not False):
                raise ValueError('No fresh full-FP32 HandFlow capture of both hands; result cannot count as full acceptance.')
            extra.update(hand_detection_coverage=coverage,crop_batch=details['crop_batch'],window_batch=details['window_batch'])
    if path.shape!=(frames,3) or not np.isfinite(path).all():raise ValueError('Invalid native body root trajectory.')
    extra['root_path_metres']=float(np.linalg.norm(np.diff(path,axis=0),axis=-1).sum())
    return summary,extra,frames,fps

def blender_readback(root,work,source,frames,fps,env,allow_static):
    blender=root/'runtime_character/blender.exe'
    payload=work/'fbx-readback-request.json'
    write_json(payload,dict(root=str(root),fbx=str(work/'motion.fbx'),source=source,frames=frames,fps=fps,
                            require_all_fingers_moving=not allow_static,output=str(work/'fbx-readback.json')))
    profile=work/'blender-profile';profile.mkdir()
    with (work/'fbx-readback.log').open('wb') as log:
        p=subprocess.run([str(blender),'--background','--factory-startup','--disable-autoexec','--offline-mode',
                          '--threads','2','--python-exit-code','1','--python',str(Path(__file__).resolve()),'--','--readback',str(payload)],
                          cwd=work,env={**env,'BLENDER_USER_RESOURCES':str(profile)},stdout=log,stderr=subprocess.STDOUT,timeout=120)
    if p.returncode:raise RuntimeError('FBX import/readback failed; see fbx-readback.log')
    return json.loads((work/'fbx-readback.json').read_text(encoding='utf-8'))

def readback(payload):
    item=json.loads(Path(payload).read_text(encoding='utf-8'))
    sys.path.insert(0,item['root'])
    import bpy
    from mocap.full_motion_acceptance import validate_blender_armature
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene=bpy.context.scene
    # FBX import expresses its seconds on the destination scene's timeline.
    # Set the intended sample clock before import; do not retime any keys.
    scene.render.fps=round(item['fps'])
    scene.render.fps_base=scene.render.fps/item['fps']
    bpy.ops.import_scene.fbx(filepath=item['fbx'])
    armatures=[obj for obj in bpy.context.scene.objects if obj.type=='ARMATURE']
    if len(armatures)!=1:raise ValueError('Expected exactly one exported animated humanoid armature.')
    # The validator derives the actual imported action clock (including
    # fractional frame rates), not a scene range forced to the expectation.
    result=validate_blender_armature(armatures[0],scene,roles=None,expected_frames=item['frames'],
                  expected_fps=item['fps'],source_motion=item['source'],require_all_fingers_moving=item['require_all_fingers_moving'],
                  fbx_readback=True)
    write_json(Path(item['output']),result)

def execute(args):
    root,video,out=require_isolated(args)
    out.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(root))
    os.environ['RGB_MOCAP_DATA']=str(root)
    env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PIP_NO_INDEX='1',PYTHONDONTWRITEBYTECODE='1',
             WANDB_MODE='disabled',HTTP_PROXY='http://127.0.0.1:9',HTTPS_PROXY='http://127.0.0.1:9')
    record=dict(status='RUNNING',model=args.model,source_sha256=sha256(video),trim=[args.start,args.end],
        compute=args.compute,body_refiners=args.with_body_refiners,require_all_fingers_moving=not args.allow_static_fingers,
        runs={})
    try:
        record['gpu']=gpu_inventory(root,args,env,record)
        write_json(out/'acceptance.json',record)
        from mocap.full_motion_acceptance import validate_bvh
        for label in ('cold','warm'):
            work=out/label;work.mkdir()
            # A second fresh workspace guarantees no body/hand cache reuse.
            plan=commands(root,work,video,args.model,args.start,args.end,args.compute,args.with_body_refiners)
            result,duration=run_cli(plan['reconstruct'],root,env,work/'reconstruction.log',args.timeout)
            project=Path(result['project']).resolve(strict=True)
            if not project.is_relative_to(work/'workspace'):raise ValueError('Worker result escaped its test workspace.')
            kind=result.get('result')
            if not isinstance(kind,str):raise ValueError('Native result kind missing.')
            source,extra,frames,fps=check_source(args,project,kind)
            timing={'reconstruction_s':duration}
            for fmt in ('bvh','fbx'):
                output,seconds=run_cli(plan['export_'+fmt],root,env,work/(fmt+'-export.log'),args.timeout)
                target=work/('motion.'+fmt)
                if output.get('outputs')!=[str(target)] or not target.is_file():raise ValueError('Expected committed export missing.')
                timing[fmt+'_export_s']=seconds
            bvh=validate_bvh(work/'motion.bvh',expected_frames=frames,expected_fps=fps,source_motion=source,
                             require_all_fingers_moving=not args.allow_static_fingers)
            fbx=blender_readback(root,work,source,frames,fps,env,args.allow_static_fingers)
            record['runs'][label]=dict(result=kind,frames=frames,fps=fps,timing=timing,source=source,extra=extra,
                bvh=bvh,fbx=fbx,sha256={'bvh':sha256(work/'motion.bvh'),'fbx':sha256(work/'motion.fbx')})
            write_json(out/'acceptance.json',record)
        record['status']='PASS'
    except BaseException as error:
        record['status']='FAILED';record['error']=str(error)
        raise
    finally:
        write_json(out/'acceptance.json',record)

def main(argv=None):
    if argv is None and '--' in sys.argv and '--readback' in sys.argv[sys.argv.index('--')+1:]:
        index=sys.argv.index('--readback');readback(sys.argv[index+1]);return
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True,help='Separately prepared candidate installation')
    p.add_argument('--video',type=Path,required=True,help='Authorized real clip with both articulated hands visible')
    p.add_argument('--out',type=Path,required=True,help='New separate result directory')
    p.add_argument('--model',choices=tuple(ROUTES),default='gvhmr')
    p.add_argument('--start',type=float,default=0.);p.add_argument('--end',type=float,required=True)
    p.add_argument('--compute',choices=('auto','low_memory'),default='low_memory')
    p.add_argument('--with-body-refiners',action='store_true')
    p.add_argument('--allow-static-fingers',action='store_true',help='Only intentional static-finger tests; required active source fingers are always checked.')
    p.add_argument('--run-new-gpu',action='store_true',help='Explicitly run GPU kernels; without this flag output plan only')
    p.add_argument('--dedicated-installation',action='store_true')
    p.add_argument('--gpu-uuid');p.add_argument('--expected-cc')
    p.add_argument('--timeout',type=int,default=3600)
    args=p.parse_args(argv)
    if args.timeout<=0:p.error('--timeout must be positive')
    plans={label:commands(args.root.resolve(),args.out.resolve()/label,args.video.resolve(),args.model,args.start,args.end,
                         args.compute,args.with_body_refiners) for label in ('cold','warm')}
    if not args.run_new_gpu:
        print(json.dumps(dict(status='PLAN_ONLY_NO_GPU',matrix=[{'family':family,'cc':cc,'status':'UNTESTED'} for family,cc in MATRIX],
            expected_gpu={'uuid':args.gpu_uuid,'compute_capability':args.expected_cc},plans=plans,
            acceptance_fields=['exact GPU UUID/name/CC/VRAM/driver/torch CUDA runtime','fresh cold/warm reconstruction durations',
              'native root and full body/fingers','HandFlow detection/crop/window FP32 receipts','actual BVH and independent imported FBX motion'],
            note='No card is supported merely because a CUDA architecture is compiled. CPU Lite is not an allowed substitute.'),indent=2))
    else:execute(args)

if __name__=='__main__':main()
