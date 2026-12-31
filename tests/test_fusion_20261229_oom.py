"""Exercise CUDA OOM recovery and interrupted ExMR work with real CPU tensors."""
import contextlib
import importlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

try:
    import torch
    import cv2
    import numpy as np
except ModuleNotFoundError:
    torch=None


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
class OOMTests(unittest.TestCase):
    @contextlib.contextmanager
    def fixture(self):
        backend=importlib.import_module('mocap.exmr_backend')
        models=importlib.import_module('mocap.models')
        memory=importlib.import_module('mocap.memory_mode')
        worker=importlib.import_module('mocap.worker')
        sessions=importlib.import_module('mocap.model_session')
        calls=[];closed=[];events=[]
        limits={'body':8,'hands':8,'sapiens':4}
        class Base:
            def __init__(self,name,**options):
                self.name=name
                self.options=options
                self.batch_size=options.get('batch_size',4)
                self.serial=len(calls)
            def close(self):
                closed.append(self)
            def process(self):
                calls.append((self.name,self.batch_size,self.options['low_memory']))
                allowed=limits[self.name]
                if isinstance(allowed,Exception):
                    raise type(allowed)(str(allowed))
                if self.batch_size>allowed:
                    raise torch.cuda.OutOfMemoryError('fixture work-set exhausted')
        class Body(Base):
            def __init__(self,path,**options):super().__init__('body',**options)
            def __call__(self,directory,boxes,k):
                self.process()
                return boxes[:,0:1].repeat(1,1024).contiguous()
        class Hand(Base):
            def __init__(self,path,**options):super().__init__('hands',**options)
            def __call__(self,directory,points):
                self.process()
                return points[:,0:1,None].expand(len(points),2,1024).clone()
        class Sapiens(Base):
            def __init__(self,path,**options):
                super().__init__('sapiens',**options)
                if options['resolution']!='448x336':raise AssertionError('Changed keypoint resolution')
            def __call__(self,directory,boxes):
                self.process()
                return boxes[:,0:1,None].expand(len(boxes),63,3).clone()
        def module(name,**attrs):
            m=types.ModuleType(name)
            m.__dict__.update(attrs)
            return m
        registry={
            'exmr':module('exmr',pipeline=types.SimpleNamespace(hand_boxes=lambda points,kind:points[:,0,:])),
            'exmr.preprocessing.body_features':module('exmr.preprocessing.body_features',SamBodyFeatures=Body),
            'exmr.preprocessing.hand_features':module('exmr.preprocessing.hand_features',HamerHandFeatures=Hand),
            'exmr.preprocessing.keypoints.sapiens2':module('exmr.preprocessing.keypoints.sapiens2',Sapiens2Keypoints=Sapiens)}
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            path=Path(tmp)
            model=path/'weight.fixture';model.write_bytes(b'local fixture')
            keys=set(models.STAGE_REQUIREMENTS['exmr_features'])|set(models.STAGE_REQUIREMENTS['exmr_preprocess'])
            stack.enter_context(patch.dict(models.BY_KEY,{key:types.SimpleNamespace(path=model) for key in keys}))
            stack.enter_context(temporary_modules(registry))
            stack.enter_context(patch.dict(os.environ,{'RGB_MOCAP_COMPUTE_MODE':'auto','RGB_MOCAP_EFFECTIVE_MODE':'auto'}))
            for obj,name,opts in (
                (models,'missing',dict(return_value=[])),
                (backend,'activate',dict(return_value=(path,path))),
                (backend,'prepare_mano',dict()),(backend,'frame_dir',dict(return_value=path)),
                (backend,'set_memory_budget',dict()),(torch,'manual_seed',dict()),
                (torch,'set_num_threads',dict()),(np.random,'seed',dict()),(cv2,'setNumThreads',dict()),
                (torch.cuda,'is_available',dict(return_value=True)),
                (torch.cuda,'is_bf16_supported',dict(return_value=True)),
                (torch.cuda,'is_initialized',dict(return_value=False)),
                (torch.cuda,'max_memory_allocated',dict(return_value=0)),
                (torch.cuda,'max_memory_reserved',dict(return_value=0)),
                (torch.cuda,'mem_get_info',dict(return_value=(2**33,2**34))),
                (torch.cuda,'reset_peak_memory_stats',dict()),(torch.cuda,'empty_cache',dict()),
                (torch.cuda,'get_per_process_memory_fraction',dict(side_effect=AssertionError('unexpected VRAM query'))),
                (torch.cuda,'_lazy_init',dict(side_effect=AssertionError('unexpected CUDA initialization')))):
                stack.enter_context(patch.object(obj,name,**opts))
            available=stack.enter_context(patch.object(memory,'available_vram',return_value=8*memory.GIB))
            def project(name):
                p=path/name;p.mkdir()
                (p/'project.json').write_text(json.dumps(dict(frames=2,fps=30,pipeline=dict(model='exmr'))))
                (p/'input.mp4').write_bytes(b'fixture')
                np.savez(p/'tracking.npz',boxes=np.array([[1,0,9,10],[2,0,9,10]]),K=np.eye(3))
                k=torch.zeros(2,63,3);k[:,0,0]=torch.tensor([1.,2.])
                torch.save(k,p/'exmr_keypoints.pt')
                return p
            def emit(kind,**kwargs):events.append((kind,kwargs))
            def run(p,stage='exmr_features',**kw):return backend.run_stage(p,stage,'auto',emit,**kw)
            def run_worker(p):
                out=io.StringIO(); err=io.StringIO()
                with patch.object(sys,'argv',['fusion-worker','exmr_features','--project',str(p)]),contextlib.redirect_stdout(out),contextlib.redirect_stderr(err):
                    code=worker.main()
                self.assertEqual(code,0,out.getvalue()+err.getvalue())
                return out.getvalue()
            yield types.SimpleNamespace(backend=backend,memory=memory,sessions=sessions,path=path,
                project=project,calls=calls,closed=closed,limits=limits,events=events,available=available,
                emit=emit,run=run,run_worker=run_worker)

    def test_existing_policy_really_stops_at_low_memory(self):
        """Known failing case before the new final one-frame fallback."""
        with self.fixture() as f:
            attempts=[]
            def operation(low):
                attempts.append(low)
                raise torch.cuda.OutOfMemoryError('fixture work-set exhausted')
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                f.memory.run('old policy',operation,5.5,f.emit)
            self.assertEqual(attempts,[False,True])

    def test_activation_tracebacks_are_released_before_smaller_retry(self):
        import weakref
        with self.fixture() as f:
            activation_refs=[]
            def operation(low):
                activation=torch.empty(16,16)
                activation_refs.append(weakref.ref(activation))
                if low:self.assertIsNone(activation_refs[0]())
                raise torch.cuda.OutOfMemoryError('fixture work-set exhausted')
            def single():
                self.assertEqual(len(activation_refs),2)
                self.assertTrue(all(ref() is None for ref in activation_refs))
                return torch.tensor([1.,2.])
            result=f.backend._feature_memory('OOM fixture',operation,single,5.5,f.emit)
            self.assertTrue(torch.equal(result,torch.tensor([1.,2.])))

    def test_real_worker_recovers_both_feature_batches_without_losing_frames(self):
        with self.fixture() as f:
            f.limits.update(body=1,hands=1)
            p=f.project('take')
            self.assertIn('"cached": false',f.run_worker(p))
            self.assertEqual(f.calls,[('body',8,False),('body',8,True),('body',1,True),
                ('hands',8,False),('hands',8,True),('hands',1,True)])
            self.assertEqual(len(f.closed),6)  # all failed and successful scoped models disposed
            receipt=json.loads((p/'exmr_features_receipt.json').read_text())
            self.assertEqual(receipt['feature_batches'],{'body':1,'hands':1})
            self.assertTrue(receipt['native_precision'])
            self.assertEqual(receipt['identity']['sam_backbone_precision'],'bf16')
            self.assertFalse((p/'exmr_features_pending.json').exists())
            for name in ('exmr_body_features.pt','exmr_hand_features.pt'):
                values=f.backend.load(p/name).clone()
                self.assertTrue(torch.equal(values.reshape(2,-1)[:,0],torch.tensor([1.,2.])))
            self.assertIn('"cached": true',f.run_worker(p))
            self.assertEqual(len(f.calls),6)

    def test_low_memory_sapiens_keeps_resolution_and_recovers_from_batch_four(self):
        with self.fixture() as f:
            f.available.return_value=f.memory.GIB
            f.limits['sapiens']=1
            p=f.project('take')
            f.run(p,'exmr_preprocess')
            self.assertEqual(f.calls,[('sapiens',4,True),('sapiens',1,True)])
            receipt=json.loads((p/'exmr_preprocess_receipt.json').read_text())
            self.assertEqual(receipt['feature_batches'],{'sapiens':1})
            value=f.backend.load(p/'exmr_keypoints.pt').clone()
            self.assertEqual(tuple(value.shape),(2,63,3))
            self.assertTrue(torch.equal(value[:,0,0],torch.tensor([1.,2.])))

    def test_minimum_oom_stops_safely_then_regular_resume_reuses_body(self):
        with self.fixture() as f:
            p=f.project('take')
            f.available.return_value=f.memory.GIB
            f.limits['hands']=0
            with self.assertRaisesRegex(torch.cuda.OutOfMemoryError,'fixture work-set'):
                f.run(p)
            self.assertEqual(f.calls,[('body',8,True),('hands',8,True),('hands',1,True)])
            self.assertTrue((p/'exmr_features_pending.json').exists())
            self.assertTrue((p/'exmr_body_partial.json').exists())
            self.assertFalse((p/'exmr_features_receipt.json').exists())
            self.assertFalse((p/'exmr_hand_features.pt').exists())
            stamp=f.backend.file_stat(p/'exmr_body_features.pt')
            f.limits['hands']=8
            f.run(p)
            self.assertEqual(f.calls[-1],('hands',8,True))
            self.assertEqual(len(f.calls),4)  # no duplicated successful SAM inference
            self.assertEqual(f.backend.file_stat(p/'exmr_body_features.pt'),stamp)
            self.assertFalse((p/'exmr_features_pending.json').exists())
            receipt=json.loads((p/'exmr_features_receipt.json').read_text())
            self.assertEqual(receipt['feature_batches'],{'body':8,'hands':8})
            f.run(p,force=True)
            self.assertEqual(f.calls[-2:],[('body',8,True),('hands',8,True)])

    def test_nonmemory_failure_is_never_retried_or_hidden(self):
        with self.fixture() as f:
            p=f.project('take')
            f.limits['body']=ValueError('broken model configuration')
            with self.assertRaisesRegex(ValueError,'broken model configuration'):
                f.run(p)
            self.assertEqual(f.calls,[('body',8,False)])
            self.assertFalse((p/'exmr_body_partial.json').exists())
            self.assertTrue((p/'exmr_features_pending.json').exists())

    def test_grouped_actor_reuses_recovered_single_frame_model(self):
        with self.fixture() as f:
            f.available.return_value=f.memory.GIB
            f.limits['body']=1
            p=f.project('one');q=f.project('two')
            with f.sessions.ModelSession().activate():
                f.run(p,feature_phase='body')
                f.run(q,feature_phase='body')
                self.assertEqual(f.calls,[('body',8,True),('body',1,True),('body',1,True)])
                self.assertEqual(len(f.closed),1)
            self.assertEqual(len(f.closed),2)

if __name__=='__main__':unittest.main()
