"""Offline-only checks: no graphics driver, neural checkpoint, or real clip required."""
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
from unittest.mock import patch, Mock

from mocap import exmr_backend as backend


@contextlib.contextmanager
def _temporary_modules(modules):
    # Restore only our own mock entries. patch.dict(sys.modules, ...) also
    # discards modules imported by a test while leaving the package's cached
    # attributes pointing to those stale module objects.
    missing=object()
    prior={name:sys.modules.get(name,missing) for name in modules}
    sys.modules.update(modules)
    try:yield
    finally:
        for name,old in prior.items():
            if old is missing:sys.modules.pop(name,None)
            else:sys.modules[name]=old


class PrecisionPolicyTests(unittest.TestCase):
    def test_selects_native_bf16_not_software_emulation(self):
        for native,label in ((True,'bf16'),(False,'fp16')):
            cuda=Mock()
            cuda.is_available.return_value=True
            cuda.is_bf16_supported.return_value=native
            self.assertEqual(backend._sam_precision(cuda),label)
            cuda.is_bf16_supported.assert_called_once_with(including_emulation=False)
        cuda=Mock()
        cuda.is_available.return_value=False
        self.assertIsNone(backend._sam_precision(cuda))
        cuda.is_bf16_supported.assert_not_called()

    def test_low_memory_is_not_global_mixed_precision(self):
        for low in (False,True):
            self.assertEqual(backend._sam_load_options('bf16',low),
                      dict(fp16=False,batch_size=8,num_workers=0,low_memory=low))
            self.assertEqual(backend._sam_load_options('fp16',low),
                      dict(fp16=True,batch_size=1,num_workers=0,low_memory=True))
        with self.assertRaises(ValueError):backend._sam_load_options(None,True)

    def test_precision_cannot_alias_across_hardware_or_override_sources(self):
        def signature(precision,source=1):
            return dict(sam_backbone_precision=precision,inputs={'source':source})
        same=backend._feature_cache_identity_matches
        self.assertFalse(same(signature('fp16'),signature('bf16')))
        self.assertFalse(same(signature('bf16'),signature('fp16')))
        for label in ('fp16','bf16'):
            self.assertTrue(same(signature(label),signature(None)))
            self.assertFalse(same(signature(label,2),signature(None)))
        for label in (None,'not_known'):
            self.assertFalse(same(signature(label),signature(None)))
        self.assertFalse(same({'inputs':{'source':1}},signature(None)))


try:
    import torch
    import cv2
except ModuleNotFoundError:
    torch=None


@unittest.skipIf(torch is None,'ExMR torch/OpenCV runtime is not installed')
class ExmrRuntimeTests(unittest.TestCase):
    def test_actual_sam_initializer_converts_backbone_not_decoder(self):
        """Real vendored initializer and hook; only loader is replaced with tiny CPU net."""
        # The GUI has a different Torch/torchvision environment. This unit tests the
        # real model constructor, not the image dataset; don't import compiled
        # torchvision ops from another runtime or pollute sys.modules.
        transforms=types.ModuleType('torchvision.transforms')
        transforms.ToTensor=object
        with patch.object(sys,'path',[str(backend.UPSTREAM/'ExMR'),*sys.path]), \
                _temporary_modules({'torchvision.transforms':transforms}):
            spec=importlib.util.spec_from_file_location('sam_body_constructor_fixture',
                        backend.UPSTREAM/'ExMR/exmr/preprocessing/body_features.py')
            sam=importlib.util.module_from_spec(spec);spec.loader.exec_module(sam)
        cfg=types.SimpleNamespace(MODEL=types.SimpleNamespace(IMAGE_SIZE=(32,32),
                         DECODER=types.SimpleNamespace(DO_HAND_DETECT_TOKENS=True)))
        for precision,wanted in (('fp16',torch.float16),('bf16',torch.bfloat16)):
            model=torch.nn.Module()
            model.backbone=torch.nn.Linear(4,4).to(torch.bfloat16)
            model.backbone.register_buffer('scale',torch.ones(1,dtype=torch.bfloat16))
            model.backbone.register_buffer('indices',torch.arange(2))
            model.backbone_dtype=torch.bfloat16
            model.decoder=torch.nn.Identity()
            model.decoder.register_buffer('fp32',torch.tensor([1.0]))
            model.cfg=cfg
            loader=Mock()
            loader.load_sam_3d_body.return_value=model,cfg
            with patch.object(sam,'_import_sam_3d_body',return_value=(loader,None,None,None,None)):
                wrap=sam.SamBodyFeatures(Path('.'),device='cpu',**backend._sam_load_options(precision,False))
            self.assertEqual(loader.load_sam_3d_body.call_args.kwargs['device'],'cpu')
            self.assertEqual(wrap.model.backbone.weight.dtype,wanted)
            self.assertEqual(wrap.model.backbone.scale.dtype,wanted)
            self.assertEqual(wrap.model.backbone_dtype,wanted)
            self.assertEqual(wrap.model.decoder.fp32.dtype,torch.float32)
            self.assertEqual(wrap.model.backbone.indices.dtype,torch.int64)
            self.assertEqual(len(wrap.model.decoder._forward_hooks),1)
            wrap.close()
            self.assertEqual(len(wrap.model.decoder._forward_hooks),0)

    def test_worker_features_precision_partial_final_and_offline_reuse(self):
        """Use the ordinary ExMR worker entry point and real tensor/receipt persistence."""
        # Resolve the canonical modules from sys.modules, not a possibly
        # orphaned parent-package attribute left by another test.
        worker=importlib.import_module('mocap.worker')
        models=importlib.import_module('mocap.models')
        memory_mode=importlib.import_module('mocap.memory_mode')
        import numpy as np
        body_calls=[]; hand_calls=[]
        class Body:
            def __init__(self,path,**options):body_calls.append(options)
            def __call__(self,directory,boxes,k):
                return boxes[:,0:1].repeat(1,1024).contiguous()
        class Hand:
            def __init__(self,path,**options):hand_calls.append(options)
            def __call__(self,directory,points):return torch.zeros(len(points),2,1024)
        body=types.ModuleType('exmr.preprocessing.body_features')
        hand=types.ModuleType('exmr.preprocessing.hand_features')
        body.SamBodyFeatures=Body;hand.HamerHandFeatures=Hand
        package=types.ModuleType('exmr')
        package.pipeline=types.SimpleNamespace(hand_boxes=lambda points,kind:points)
        kwargs={body.__name__:body,hand.__name__:hand,'exmr':package}
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            path=Path(tmp)
            model_file=path/'weight.fixture'
            model_file.write_bytes(b'fixture')
            fixture_weights={key:types.SimpleNamespace(path=model_file) for key in models.STAGE_REQUIREMENTS['exmr_features']}
            (path/'project.json').write_text(json.dumps(dict(frames=2,fps=30,pipeline=dict(model='exmr'))))
            (path/'input.mp4').write_bytes(b'fixture')
            np.savez(path/'tracking.npz',boxes=np.array([[1,0,9,10],[2,0,9,10]]),K=np.eye(3))
            torch.save(torch.zeros(2,42,3),path/'exmr_keypoints.pt')
            stack.enter_context(_temporary_modules(kwargs))
            stack.enter_context(patch.dict(os.environ,{},clear=False))
            stack.enter_context(patch.dict(models.BY_KEY,fixture_weights))
            for obj,name,opts in (
                (models,'missing',dict(return_value=[])),(backend,'activate',dict(return_value=(path,path))),
                (backend,'prepare_mano',dict()),(backend,'frame_dir',dict(return_value=path)),
                (backend,'set_memory_budget',dict()),(memory_mode,'run',dict(new=lambda s,f,g,e:f(False))),
                (torch.cuda,'reset_peak_memory_stats',dict()),(torch.cuda,'empty_cache',dict()),
                (torch.cuda,'get_per_process_memory_fraction',dict(side_effect=AssertionError('unexpected VRAM query in CPU fixture'))),
                (torch.cuda,'max_memory_allocated',dict(return_value=0)),(torch.cuda,'max_memory_reserved',dict(return_value=0)),
                (torch.cuda,'mem_get_info',dict(return_value=(2**33,2**34))),
                (torch,'manual_seed',dict()),(torch,'set_num_threads',dict()),(np.random,'seed',dict()),(cv2,'setNumThreads',dict())):
                stack.enter_context(patch.object(obj,name,**opts))
            available=stack.enter_context(patch.object(torch.cuda,'is_available',return_value=True))
            native=stack.enter_context(patch.object(torch.cuda,'is_bf16_supported',return_value=False))
            stack.enter_context(patch.object(sys,'argv',['fusion-worker','exmr_features','--project',str(path)]))
            def execute():
                out=io.StringIO()
                with contextlib.redirect_stdout(out):
                    code=worker.main()
                error=path/'exmr_features_error.log'
                self.assertEqual(code,0,out.getvalue()+(error.read_text(encoding='utf-8') if error.exists() else ''))
                return out.getvalue()
            for is_native,prec in ((False,'fp16'),(True,'bf16')):
                native.return_value=is_native
                self.assertIn('"cached": false',execute())
                self.assertEqual(body_calls[-1],backend._sam_load_options(prec,False))
                self.assertEqual(hand_calls[-1]['batch_size'],8)
                for fname in ('exmr_body_partial.json','exmr_features_receipt.json'):
                    receipt=json.loads((path/fname).read_text())
                    self.assertEqual(receipt['identity']['sam_backbone_precision'],prec)
                self.assertEqual(receipt['native_precision'],is_native)
                self.assertTrue(torch.equal(backend.load(path/'exmr_body_features.pt')[:,0],torch.tensor([1.,2.])))
                self.assertIn('"cached": true',execute())
                available.return_value=False
                self.assertIn('"cached": true',execute())
                available.return_value=True
            self.assertEqual((len(body_calls),len(hand_calls)),(2,2))
            # Deliberately corrupt a partial after its file metadata is updated:
            # even a matching receipt must not make a NaN eligible for reuse.
            torch.save(torch.full((2,1024),float('nan')),path/'exmr_body_features.pt')
            partial=json.loads((path/'exmr_body_partial.json').read_text())
            partial['output']=backend.file_stat(path/'exmr_body_features.pt')
            (path/'exmr_body_partial.json').write_text(json.dumps(partial))
            backend.run_stage(path,'exmr_features','auto',lambda *a,**kw:None,feature_phase='body')
            self.assertEqual(len(body_calls),3)
            self.assertTrue(torch.isfinite(backend.load(path/'exmr_body_features.pt')).all())

    def test_features_reject_incomplete_nonfinite_or_wrong_dtype(self):
        valid=backend._feature_valid
        self.assertTrue(valid(torch.zeros(2,1024),2,'exmr_body_features.pt'))
        self.assertTrue(valid(torch.zeros(2,2,1024),2,'exmr_hand_features.pt'))
        for data in (torch.ones(2,1024,dtype=torch.float16),torch.ones(1,1024),torch.ones(2,512),
                     torch.full((2,1024),float('inf')),None):
            self.assertFalse(valid(data,2,'exmr_body_features.pt'))

if __name__=='__main__':unittest.main()
