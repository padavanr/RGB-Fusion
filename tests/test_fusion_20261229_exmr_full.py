"""Legacy CUDA compatibility: test the actual upstream math with tiny CPU weights."""
import ast
import contextlib
import importlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import types
import typing
import unittest
from unittest.mock import patch

try:
    import torch
    import cv2
    import numpy as np
except ModuleNotFoundError:
    torch=None

from mocap import exmr_backend as backend


def select_classes(path,names):
    """Load these real class definitions without importing optional training dependencies."""
    source=ast.parse(path.read_text(encoding='utf-8'),filename=str(path))
    tree=ast.Module(body=[node for node in source.body if isinstance(node,ast.ClassDef) and node.name in names],type_ignores=[])
    scope=dict(vars(typing),torch=torch,nn=torch.nn,F=torch.nn.functional,Tensor=torch.Tensor,math=math,np=np)
    exec(compile(tree,str(path),'exec'),scope)
    return tuple(scope[name] for name in names)


@contextlib.contextmanager
def temporary_modules(modules):
    sentinel=object()
    prior={name:sys.modules.get(name,sentinel) for name in modules}
    sys.modules.update(modules)
    try:yield
    finally:
        for name,value in prior.items():
            if value is sentinel:sys.modules.pop(name,None)
            else:sys.modules[name]=value


@unittest.skipIf(torch is None,'ExMR tensor runtime is unavailable')
class LegacyExmrTests(unittest.TestCase):
    def test_real_sapiens_rope_and_attention_no_bf16_on_legacy(self):
        path=backend.UPSTREAM/'ExMR/third_party/sapiens2/sapiens/backbones/sapiens2.py'
        rope_type,attention_type=select_classes(path,('RopePositionEmbedding','GroupedQueryAttention'))
        rope=rope_type(32,num_heads=2,dtype=torch.bfloat16).half().eval()
        original=rope.periods.clone()
        # This is the actual remaining bug after upstream .half().
        self.assertEqual(rope.periods.dtype,torch.float16)
        self.assertEqual(rope.dtype,torch.bfloat16)
        holder=types.SimpleNamespace(model=types.SimpleNamespace(backbone=types.SimpleNamespace(rope_embed=rope)))
        backend._configure_sapiens_rope(holder,'native')
        self.assertEqual(rope.dtype,torch.bfloat16)
        backend._configure_sapiens_rope(holder,'fp32')
        self.assertTrue(torch.equal(rope.periods,original))
        sin,cos=rope(H=3,W=4)
        self.assertEqual(sin.dtype,torch.float32)
        self.assertEqual(cos.dtype,torch.float32)
        self.assertTrue(torch.isfinite(sin).all())
        attn=attention_type(32,2).half().eval()
        original_sdpa=attn.attn_op
        seen=[]
        def inspect(q,k,v,**kw):
            seen.append((q.dtype,k.dtype,v.dtype))
            return original_sdpa(q,k,v,**kw)
        attn.attn_op=inspect
        x=torch.linspace(-.5,.5,13*32).reshape(1,13,32).half()
        with torch.inference_mode():out=attn(x,rope=(sin,cos))
        self.assertEqual(seen,[(torch.float16,)*3])
        self.assertEqual(out.shape,x.shape)
        self.assertTrue(torch.isfinite(out).all())

    def test_real_hamer_forward_fp16_overflow_and_fp32_recovery(self):
        path=backend.UPSTREAM/'ExMR/exmr/preprocessing/hand_features.py'
        (kind,)=select_classes(path,('HamerHandFeatures',))
        # The real autocast wrapper and its token callback; tiny learned linear
        # deliberately overflows half but remains finite in float32.
        class Backbone(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fc=torch.nn.Linear(1,1,bias=False)
                with torch.no_grad():self.fc.weight.fill_(1000.)
            def forward(self,x):return self.fc(x[:,0,0,0,None]).unsqueeze(1)
        wrapper=kind.__new__(kind)
        wrapper.device='cpu'
        wrapper.model=torch.nn.Module()
        wrapper.model.backbone=Backbone()
        wrapper.model.mano_head=torch.nn.Identity()
        wrapper._token_hook=wrapper.model.mano_head.register_forward_hook(wrapper._store_tokens)
        crop=torch.full((2,3,256,256),100.)
        def extract(half):
            wrapper.fp16=half
            with torch.no_grad():values=wrapper._forward(crop)
            if not torch.isfinite(values).all():raise RuntimeError('Non-finite HaMeR hand features, probably a float16 overflow: fixture')
            return values
        with self.assertRaisesRegex(RuntimeError,'float16 overflow'):extract(True)
        messages=[]
        with patch.object(torch.cuda,'empty_cache'),patch.dict(os.environ,{}):
            result=backend._half_overflow_recovery('HaMeR',lambda:extract(True),lambda:extract(False),
                'Non-finite HaMeR hand features, probably a float16 overflow:',lambda k,**kw:messages.append(kw['message']))
        self.assertTrue(torch.equal(result,torch.full((2,1),100000.)))
        self.assertIn('FP32',messages[-1])
        wrapper.close()

    def test_sam_fp32_helper_upcasts_existing_backbone_and_cleans_failed_transfer(self):
        class Core(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone=torch.nn.Linear(3,3).to(torch.bfloat16)
                self.decoder=torch.nn.Linear(3,3)
                self.backbone_dtype=torch.bfloat16
        old=[]
        def factory(path,**options):
            self.assertEqual(options,dict(fp16=False,batch_size=1,num_workers=0,device='cpu',low_memory=True))
            core=Core()
            item=types.SimpleNamespace(model=core,device='cpu',close=lambda:old.append('closed'))
            old.append(core.backbone.weight.float().clone())
            return item
        result=backend._sam_full_precision(factory,Path('.'),device='cpu')
        self.assertEqual(result.model.backbone_dtype,torch.float32)
        self.assertTrue(torch.equal(result.model.backbone.weight,old[0]))
        self.assertEqual(result.model.decoder.weight.dtype,torch.float32)
        with patch.object(Core,'to',side_effect=torch.cuda.OutOfMemoryError('fixture')):
            with self.assertRaises(torch.cuda.OutOfMemoryError):backend._sam_full_precision(factory,Path('.'),device='cpu')
        self.assertEqual(old[-1],'closed')

    def test_complete_legacy_capture_with_two_real_refiners_and_ground_recovery(self):
        # Actual ExMR forward/BodyNet/HandMR/FootMR/Decoder, real tensor
        # persistence. Only huge image checkpoints and mesh weights are fixture
        # stand-ins; no CUDA operations or commercial model files are needed.
        paths=[str(backend.UPSTREAM/'ExMR'),*sys.path]
        with tempfile.TemporaryDirectory() as tmp,contextlib.ExitStack() as st:
            st.enter_context(patch.object(sys,'path',paths))
            # The GUI test runtime intentionally lacks ExMR's image-decoder
            # package. Execute exactly its two CPU input functions, without
            # importing the unrelated video pipeline and its native deps.
            from exmr.geometry.camera import bbx_xys_from_xyxy,cam_angvel_from_rotations
            from exmr.preprocessing.keypoints import VISIBILITY_THRESHOLD
            from exmr.preprocessing.keypoints.mappings import COCO23,COCO63_LEFT_HAND,COCO63_RIGHT_HAND
            path=backend.UPSTREAM/'ExMR/exmr/pipeline.py'
            tree=ast.parse(path.read_text(encoding='utf-8'),filename=str(path))
            functions=ast.Module(body=[node for node in tree.body if isinstance(node,ast.FunctionDef)
                and node.name in ('hand_boxes','model_inputs')],type_ignores=[])
            P=types.ModuleType('exmr.pipeline')
            P.__dict__.update(torch=torch,bbx_xys_from_xyxy=bbx_xys_from_xyxy,
                cam_angvel_from_rotations=cam_angvel_from_rotations,VISIBILITY_THRESHOLD=VISIBILITY_THRESHOLD,
                COCO23=COCO23,COCO63_LEFT_HAND=COCO63_LEFT_HAND,COCO63_RIGHT_HAND=COCO63_RIGHT_HAND)
            exec(compile(functions,str(path),'exec'),P.__dict__)
            st.enter_context(patch.object(importlib.import_module('exmr'),'pipeline',P,create=True))
            E=importlib.import_module('exmr.model.exmr')
            G=importlib.import_module('exmr.model.global_traj')
            models=importlib.import_module('mocap.models')
            memory=importlib.import_module('mocap.memory_mode')
            worker=importlib.import_module('mocap.worker')
            project=Path(tmp)
            frames=6
            fixture=project/'tiny.safetensors';fixture.write_bytes(b'fixture')
            skeleton=project/'tiny-skeleton.npz'
            parents=np.array([0,0,0,0,1,2,3,4,5,6,7,8,9,9,9,12,13,14,16,17,18,19])
            v=np.zeros((22,3),np.float32)
            offsets=np.array([[0,0,0],[-.1,-.05,0],[.1,-.05,0],[0,.1,0],[0,-.4,.02],[0,-.4,.02],
                [0,.15,0],[0,-.4,0],[0,-.4,0],[0,.16,0],[0,-.08,.12],[0,-.08,.12],[0,.16,0],
                [-.08,.05,0],[.08,.05,0],[0,.12,0],[-.12,.02,0],[.12,.02,0],[-.25,0,0],[.25,0,0],
                [-.2,0,0],[.2,0,0]],np.float32)
            for i in range(1,22):v[i]=v[parents[i]]+offsets[i]
            np.savez(skeleton,shapedirs=np.zeros((22,3,10),np.float32),v_template=v,
                 J_regressor=np.eye(22,dtype=np.float32),kintree_table=np.stack((parents,np.arange(22))))
            keys=set(k for stage in backend.STAGES for k in models.STAGE_REQUIREMENTS[stage])
            st.enter_context(patch.dict(models.BY_KEY,{k:types.SimpleNamespace(path=skeleton if k=='smplx' else fixture) for k in keys}))
            (project/'project.json').write_text(json.dumps(dict(frames=frames,fps=30,pipeline=dict(model='exmr'))))
            (project/'input.mp4').write_bytes(b'fixture')
            np.savez(project/'tracking.npz',boxes=np.tile([0.,0.,128.,128.],(frames,1)),
                K=np.array([[128.,0,64.],[0,128.,64.],[0,0,1.]]))
            calls=[];events=[];mesh_batches=[]
            class Sapiens:
                def __init__(self,path,**options):
                    self.batch_size=4
                    self.model=types.SimpleNamespace(backbone=types.SimpleNamespace(rope_embed=types.SimpleNamespace(dtype=torch.bfloat16)))
                def __call__(self,directory,boxes):
                    self_test.assertEqual(self.model.backbone.rope_embed.dtype,torch.float32)
                    calls.append('pose-fp32-rope')
                    values=torch.ones(frames,63,3);values[...,:2]*=32.
                    return values
            class Standin(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.backbone=torch.nn.Linear(1,1).to(torch.bfloat16)
                    self.backbone_dtype=torch.bfloat16
                def to(self,device):return self  # simulated transfer only
            class Body:
                def __init__(self,path,**options):
                    self.fp16=options['fp16']
                    self.model=Standin()
                def __call__(self,directory,boxes,k):
                    if self.fp16:
                        calls.append('sam-fp16')
                        raise RuntimeError('Non-finite SAM 3D Body features, probably a float16 overflow: fixture')
                    self_test.assertEqual(self.model.backbone_dtype,torch.float32)
                    calls.append('sam-fp32')
                    return torch.linspace(-1.,1.,frames*1024).reshape(frames,1024).clone()
                def close(self):pass
            class Hands:
                def __init__(self,path,**options):self.fp16=options['fp16']
                def __call__(self,directory,boxes):
                    if self.fp16:
                        calls.append('hamer-fp16')
                        raise RuntimeError('Non-finite HaMeR hand features, probably a float16 overflow: fixture')
                    calls.append('hamer-fp32')
                    left=torch.linspace(-1.,1.,frames*1024).reshape(frames,1024)
                    right=torch.cos(left*5)
                    return torch.stack((left,right),dim=1)
            def module(name,**attrs):
                m=types.ModuleType(name);m.__dict__.update(attrs);return m
            registry={
              'exmr.preprocessing.keypoints.sapiens2':module('exmr.preprocessing.keypoints.sapiens2',Sapiens2Keypoints=Sapiens),
              'exmr.preprocessing.body_features':module('exmr.preprocessing.body_features',SamBodyFeatures=Body),
              'exmr.preprocessing.hand_features':module('exmr.preprocessing.hand_features',HamerHandFeatures=Hands,
                    hand_boxes_from_keypoints=lambda points,threshold:torch.tensor([0.,0.,32.,32.]).repeat(frames,1)),
              'smplx':module('smplx',SMPLX=lambda *a,**kw:types.SimpleNamespace(eval=lambda:types.SimpleNamespace(
                    left_hand_mean=torch.arange(45)*.001,right_hand_mean=torch.arange(45)*-.001)))}
            st.enter_context(temporary_modules(registry))
            st.enter_context(patch.dict(os.environ,{'RGB_MOCAP_COMPUTE_MODE':'auto'}))
            self_test=self
            class TinyMesh(torch.nn.Module):
                def forward(self,transl,**kw):
                    mesh_batches.append(len(transl))
                    if len(transl)>2:raise torch.cuda.OutOfMemoryError('fixture mesh batch')
                    local=torch.tensor([[0.,-.5,0.],[.1,0,.2],[0.,.5,0.]])
                    return transl[:,None,:]+local[None]
            def build(*args):
                with torch.random.fork_rng(devices=[]):
                    torch.random.default_generator.manual_seed(21)
                    net=E.ExMR.__new__(E.ExMR);torch.nn.Module.__init__(net)
                    net.body_net=E.BodyNet(latent_dim=32,num_layers=1,num_heads=4,max_len=4,dropout=0.)
                    net.foot_refiner=E.FootRefiner(latent_dim=16,num_layers=1,num_heads=2,max_len=4,dropout=0.)
                    net.hand_refiner=E.HandRefiner(latent_dim=32,num_layers=1,num_heads=4,max_len=4,dropout=0.)
                    net.decoder=E.Decoder(skeleton);net.body_model=TinyMesh()
                    net.register_buffer('cam_angvel_mean',torch.zeros(6));net.register_buffer('cam_angvel_std',torch.ones(6))
                    with torch.no_grad():
                        for layer in (net.body_net.hand_feat_embedder[1],net.hand_refiner.hand_feat_embedder[1]):
                            layer.weight.copy_(torch.randn_like(layer.weight)*.02)
                    return net.eval()
            for obj,name,opts in (
                (models,'missing',dict(return_value=[])),(backend,'activate',dict(return_value=(project,project))),
                (backend,'prepare_mano',dict()),(backend,'frame_dir',dict(return_value=project)),
                (backend,'set_memory_budget',dict()),(memory,'available_vram',dict(return_value=8*memory.GIB)),
                (torch,'manual_seed',dict()),(torch,'set_num_threads',dict()),(np.random,'seed',dict()),(cv2,'setNumThreads',dict()),
                (torch.cuda,'is_available',dict(return_value=True)),(torch.cuda,'is_bf16_supported',dict(return_value=False)),
                (torch.cuda,'is_initialized',dict(return_value=False)),
                (torch.cuda,'max_memory_allocated',dict(return_value=0)),(torch.cuda,'max_memory_reserved',dict(return_value=0)),
                (torch.cuda,'mem_get_info',dict(return_value=(2**33,2**34))),
                (torch.cuda,'reset_peak_memory_stats',dict()),(torch.cuda,'empty_cache',dict()),
                (torch.cuda,'get_per_process_memory_fraction',dict(side_effect=AssertionError('unexpected VRAM query'))),
                (torch.cuda,'_lazy_init',dict(side_effect=AssertionError('unexpected CUDA initialization'))),
                (torch.Tensor,'cuda',dict(new=lambda tensor,*a,**kw:tensor)),
                (E.ExMR,'from_pretrained',dict(side_effect=build))):
                st.enter_context(patch.object(obj,name,**opts))
            original=G.lowest_vertex_height
            from io import StringIO
            def run(stage,force=False):
                out=StringIO();err=StringIO()
                argv=['fusion-worker',stage,'--project',str(project)]+(['--force'] if force else [])
                with patch.object(sys,'argv',argv),contextlib.redirect_stdout(out),contextlib.redirect_stderr(err):
                    code=worker.main()
                self.assertEqual(code,0,out.getvalue()+err.getvalue())
                events.append(out.getvalue())
            for stage in backend.STAGES:run(stage)
            self.assertIs(G.lowest_vertex_height,original)
            self.assertEqual(calls,['pose-fp32-rope','sam-fp16','sam-fp32','hamer-fp16','hamer-fp32'])
            features=json.loads((project/'exmr_features_receipt.json').read_text())
            self.assertEqual(features['feature_precision'],dict(body='fp32',hands='fp32'))
            self.assertEqual(features['feature_batches'],dict(body=1,hands=1))
            self.assertEqual(features['identity']['sam_backbone_precision'],'fp16')
            self.assertFalse(features['native_precision'])
            preprocessing=json.loads((project/'exmr_preprocess_receipt.json').read_text())
            self.assertEqual(preprocessing['identity']['sapiens_rope_precision'],'fp32')
            self.assertEqual(mesh_batches,[6,3,1,1,1,1,1,1])
            self.assertIn('ground height using at most 1 frames',events[-1])
            native=backend.load(project/'exmr_results.pt')
            record=backend.load(project/'hmr4d_results.pt')
            backend.validate_native(native,frames)
            for global_space,source_space in (('smplx_global','smpl_params_global'),('smplx_incam','smpl_params_incam')):
                for side,sign in (('left',1),('right',-1)):
                    name=side+'_hand_pose'
                    self.assertEqual(native[global_space][name].shape,(frames,45))
                    self.assertTrue(torch.any(native[global_space][name]!=0))
                    self.assertTrue(torch.allclose(record[source_space][name]+torch.arange(45)*.001*sign,
                                    native[global_space][name],atol=1e-6))
                self.assertFalse(torch.equal(native[global_space]['left_hand_pose'],native[global_space]['right_hand_pose']))
            left_before=native['smplx_incam']['left_hand_pose'].clone()
            right_before=native['smplx_incam']['right_hand_pose'].clone()
            del native,record
            for stage in backend.STAGES:run(stage)
            self.assertEqual(len(calls),5)
            self.assertTrue(all('"cached": true' in event for event in events[-3:]))
            # Prove both finger networks actually respond to the hand observations,
            # rather than returning valid-shaped placeholders or constant poses.
            swapped=backend.load(project/'exmr_hand_features.pt').flip(1)
            torch.save(swapped,project/'exmr_hand_features.pt')
            run('exmr',force=True)
            after=backend.load(project/'exmr_results.pt')
            self.assertGreater(float((after['smplx_incam']['left_hand_pose']-left_before).abs().max()),1.e-4)
            self.assertGreater(float((after['smplx_incam']['right_hand_pose']-right_before).abs().max()),1.e-4)
            del after,swapped
            # Reject a corrupt/missing-hand input instead of publishing a body-only take.
            torch.save(torch.zeros(frames,1,1024),project/'exmr_hand_features.pt')
            with self.assertRaisesRegex(ValueError,'exmr_hand_features'):
                backend.run_stage(project,'exmr','auto',lambda *a,**kw:None,force=True)
            self.assertTrue((project/'exmr_pending.json').exists())

if __name__=='__main__':unittest.main()
