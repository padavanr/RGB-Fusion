"""FlowHMR's full SMPL-H generator survives constrained VRAM without dropping fingers.

No CUDA context, native weights or external models are needed for these tests.
"""
from contextlib import ExitStack, contextmanager
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from mocap import flow_backend as flow, model_session, memory_mode, gpu_offload


@contextmanager
def fixture():
    with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
        p=Path(temp)
        n=6
        calls=[]; events=[]; closed=[]; flags={'build_oom':False,'generate_oom':False,'low_oom':False,'invalid':False}
        weights=p/'weights.pt'
        torch.save({'model_state_dict':{'weight':torch.ones(1)}},weights)
        config=p/'model.yml';config.write_text('fixture')
        from mocap import models
        stack.enter_context(patch.dict(models.BY_KEY,{'flowhmr':SimpleNamespace(path=weights),
                                                     'flow_config':SimpleNamespace(path=config)}))
        (p/'project.json').write_text(json.dumps(dict(frames=n,fps=30,flow_options={})))
        tokens=torch.zeros(n,3072)
        tokens[:,:1024]=torch.arange(1,n+1).reshape(n,1)
        tokens[:,1024:2048]=torch.arange(10,10+n).reshape(n,1)
        tokens[:,2048:]=torch.arange(100,100+n).reshape(n,1)
        torch.save(tokens,p/'flow_tokens.pt')
        np.savez(p/'flow_camera.npz',camera_RT_yup=np.repeat(np.eye(4,dtype=np.float32)[None],n,axis=0))
        np.savez(p/'tracking.npz',boxes=np.repeat(np.array([[0,0,10,20]])[None],n,axis=0))
        (p/'flow_placement.json').write_text(json.dumps(dict(camera_pelvis=[],intrinsics=np.eye(3).tolist())))

        class FakePipeline(torch.nn.Module):
            def __init__(self,load_device):
                super().__init__()
                self.weight=torch.nn.Parameter(torch.ones(1))
                self.load_device=load_device
            def generate(self,feature,seeds,length,cfg_scale):
                low=self.load_device=='cpu'
                calls.append(('generate',self.load_device,low))
                assert seeds==[0] and length==n and cfg_scale==1.0
                assert tuple(feature['feature'].shape)==(1,n,3072)
                assert feature['feature'].dtype==torch.float32 and feature['device']=='cuda'
                assert low==hasattr(self,'_mocap_offload')
                if flags['invalid']:raise ValueError('fixture corrupt network')
                if (flags['generate_oom'] and not low) or (flags['low_oom'] and low):
                    raise torch.cuda.OutOfMemoryError('synthetic activation pressure')
                values=feature['feature'][0]
                rot=torch.zeros(1,n,52,6)
                rot[0,:,:22,0]=values[:,:1]
                rot[0,:,22:37,0]=values[:,1024:1025]
                rot[0,:,37:52,0]=values[:,2048:2049]
                rot[...,4]=1
                return dict(rot6d=rot,trans=torch.zeros(1,n,3),shapes=torch.zeros(1,1,16))

        class Offload:
            def __init__(self,model,device):
                if str(device)!='cuda':raise AssertionError('inference must remain CUDA')
                self.model=model
                calls.append(('offload',model.load_device,str(device)))
            def close(self):
                closed.append(self.model)
                self.model=None

        def build(cfg,device,ckpt,validation_steps):
            calls.append(('load',device,validation_steps))
            assert ckpt==str(weights)
            assert cfg['train_pipeline_args']['fps']==30.0
            assert cfg['network_module_args']==dict(attention_backend='query_batched',attention_query_chunk_size=256)
            assert validation_steps==20
            if flags['build_oom'] and device=='cuda':
                raise torch.cuda.OutOfMemoryError('synthetic resident weight pressure')
            return FakePipeline(device).eval()

        def feature_dict(values,rt,device):
            assert values.dtype==torch.float32
            assert tuple(rt.shape)==(n,4,4)
            assert str(device)=='cuda'
            return dict(feature=values[None],device=str(device))

        runtime=SimpleNamespace(build_pipeline=build,
            load_yaml=lambda *_:dict(train_pipeline_args={'fps':30.0},network_module_args={}),
            build_feature_dict=feature_dict)
        stack.enter_context(patch.dict(sys.modules,{'flowhmr.pipeline.v2m_inference':runtime,
                                        'flowhmr.core.bodymodels.smpl_skeleton':SimpleNamespace(SMPLSkeleton=None)}))
        stack.enter_context(patch.dict(os.environ,{'RGB_MOCAP_COMPUTE_MODE':'auto','RGB_MOCAP_EFFECTIVE_MODE':'auto'}))
        available=stack.enter_context(patch.object(memory_mode,'available_vram',return_value=8*memory_mode.GIB))
        stack.enter_context(patch.object(gpu_offload,'BlockOffload',Offload))
        stack.enter_context(patch.object(torch.cuda,'empty_cache'))
        stack.enter_context(patch.object(torch.cuda,'is_initialized',return_value=False))
        stack.enter_context(patch.object(torch.cuda,'_lazy_init',side_effect=AssertionError('unexpected CUDA access')))
        emit=lambda kind,**values:events.append((kind,values))
        yield SimpleNamespace(path=p,n=n,tokens=tokens,calls=calls,events=events,closed=closed,flags=flags,
                              available=available,run=lambda:flow.infer(p,emit))


class FlowFullGpuMemory(unittest.TestCase):
    def assert_full(self,f):
        raw=flow.load_tensor(f.path/'flow_prediction.pt')
        placed=flow.load_tensor(f.path/'hmr4d_results.pt')
        for result in (raw,placed):
            self.assertEqual(tuple(result['rot6d'].shape),(1,f.n,52,6))
            self.assertEqual(tuple(result['trans'].shape),(1,f.n,3))
            self.assertEqual(tuple(result['shapes'].shape),(1,1,16))
            self.assertTrue(torch.equal(result['rot6d'][0,:,:22,0],f.tokens[:,:1].expand(-1,22)))
            self.assertTrue(torch.equal(result['rot6d'][0,:,22:37,0],f.tokens[:,1024:1025].expand(-1,15)))
            self.assertTrue(torch.equal(result['rot6d'][0,:,37:52,0],f.tokens[:,2048:2049].expand(-1,15)))
        self.assertTrue(torch.equal(raw['rot6d'],placed['rot6d']))
        return raw['rot6d'].clone()

    def test_auto_oom_loading_full_checkpoint_recovers(self):
        with fixture() as f, model_session.ModelSession().activate():
            f.flags['build_oom']=True
            f.run()
            self.assertEqual(f.calls,[('load','cuda',20),('load','cpu',20),('offload','cpu','cuda'),('generate','cpu',True)])
            self.assert_full(f)
            self.assertTrue(any(event.get('mode')=='low_memory' for kind,event in f.events if kind=='resource_mode'))

    def test_auto_oom_during_generation_recovers_full_output(self):
        with fixture() as f, model_session.ModelSession().activate():
            f.flags['generate_oom']=True
            f.run()
            self.assertEqual(f.calls,[('load','cuda',20),('generate','cuda',False),
                                      ('load','cpu',20),('offload','cpu','cuda'),('generate','cpu',True)])
            self.assert_full(f)

    def test_low_memory_keeps_both_hands_and_same_prediction(self):
        with fixture() as f:
            f.run()
            baseline=self.assert_full(f)
            self.assertEqual(f.calls,[('load','cuda',20),('generate','cuda',False)])
            f.calls.clear();f.available.return_value=memory_mode.GIB
            f.run()
            self.assertEqual(f.calls,[('load','cpu',20),('offload','cpu','cuda'),('generate','cpu',True)])
            self.assertEqual(len(f.closed),1)
            self.assertTrue(torch.equal(baseline,self.assert_full(f)))

    def test_minimum_memory_failure_never_commits_partial_prediction(self):
        with fixture() as f, model_session.ModelSession().activate():
            f.available.return_value=memory_mode.GIB
            f.flags['low_oom']=True
            old=f.path/'flow_prediction.pt';old.write_bytes(b'old stable bytes')
            with self.assertRaises(torch.cuda.OutOfMemoryError):f.run()
            self.assertEqual(old.read_bytes(),b'old stable bytes')
            self.assertFalse((f.path/'hmr4d_results.pt').exists())
            self.assertFalse((f.path/'initial_sources.json').exists())
            self.assertEqual(f.calls,[('load','cpu',20),('offload','cpu','cuda'),('generate','cpu',True)])

    def test_non_memory_errors_are_not_hidden_by_retry(self):
        with fixture() as f:
            f.flags['invalid']=True
            with self.assertRaisesRegex(ValueError,'fixture corrupt network'):f.run()
            self.assertEqual(f.calls,[('load','cuda',20),('generate','cuda',False)])
            self.assertFalse((f.path/'flow_prediction.pt').exists())


if __name__=='__main__':unittest.main()
