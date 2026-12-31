"""Native body/fingers must survive memory-pressure retries without GPU in QA."""
import contextlib
import io
import json
import os
import runpy
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from mocap.gemx_result import ASSET,POSE,MESH,JOINT_COUNT,VERTEX_COUNT


class GemxGeometryRetry(unittest.TestCase):
    def geometry(self, folder, max_batch):
        from mocap.gemx_pipeline import evaluate
        n=19
        data={'global_orient':torch.zeros(n,3),'body_pose':torch.zeros(n,228),
              'transl':torch.arange(n,dtype=torch.float32)[:,None].expand(n,3).clone(),
              'identity_coeffs':torch.zeros(n,128),'scale_params':torch.zeros(n,57)}
        data['body_pose'][:,3]=torch.arange(n,dtype=torch.float32)/5
        calls=[]
        rig=SimpleNamespace(public_joint_names=('Root','Hips',*(f'Joint{i}' for i in range(JOINT_COUNT-1))),
                            output_joint_parent_ids=torch.zeros(JOINT_COUNT+1,dtype=torch.int64))
        class Body:
            runtime=rig
            def __call__(self,body_pose,global_orient,transl,identity_coeffs,scale_params,**kw):
                count=len(body_pose);calls.append(count)
                self_check.assertEqual(set(kw),{'pose2rot','apply_correctives','repose_to_bind_pose'})
                self_check.assertTrue(all(kw.values()))
                self_check.assertEqual(body_pose.dtype,torch.float32)
                if count>max_batch:raise torch.cuda.OutOfMemoryError('simulated constrained native geometry')
                world=torch.eye(4).repeat(count,JOINT_COUNT+1,1,1)
                world[:,:,0,3]=transl[:,0,None]+torch.arange(JOINT_COUNT+1)[None]
                # A nontrivial local native finger joint survives every batch.
                theta=body_pose[:,3]
                world[:,-1,0,0]=theta.cos();world[:,-1,1,1]=theta.cos()
                world[:,-1,0,1]=-theta.sin();world[:,-1,1,0]=theta.sin()
                verts=torch.zeros(count,VERTEX_COUNT,3)
                verts[:,:,1]=transl[:,1,None]
                return {'transforms':world,'vertices':verts}
        self_check=self
        original=torch.Tensor.to
        def redirect(tensor,*args,**kwargs):
            if kwargs.get('device')=='cuda':kwargs['device']='cpu'
            return original(tensor,*args,**kwargs)
        engine=SimpleNamespace(body_model=Body(),faces=torch.tensor([[0,1,2]]))
        events=[]
        with (patch.object(torch.Tensor,'to',redirect),patch.object(torch.cuda,'empty_cache'),
              patch('mocap.memory_mode.effective_mode',return_value='low_memory'),
              patch('mocap.gemx_pipeline.emit',side_effect=lambda kind,**values:events.append((kind,values)))):
            offset=evaluate(engine,data,folder,torch,np)
        return offset,calls,events

    def test_native_full_geometry_and_finger_transforms_identical_after_batch_oom(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);normal=root/'normal';low=root/'low';normal.mkdir();low.mkdir()
            expected,baseline,_=self.geometry(normal,16)
            got,calls,events=self.geometry(low,2)
            self.assertEqual(expected,got)
            self.assertEqual(baseline,[1,16,3])
            self.assertEqual(calls[:5],[1,16,8,4,2])
            self.assertTrue(all(size<=2 for size in calls[4:]))
            self.assertEqual([evt[1]['current'] for evt in events if evt[0]=='progress'][-1],19)
            for name in (POSE,MESH):
                np.testing.assert_array_equal(np.load(normal/name),np.load(low/name))
            with np.load(normal/ASSET) as a,np.load(low/ASSET) as b:
                for key in a.files:np.testing.assert_array_equal(a[key],b[key])
            self.assertEqual(np.load(low/POSE).shape,(19,77,4,4))
            self.assertGreater(np.ptp(np.load(low/POSE)[:,-1,0,1]),1.)
    def test_minimum_native_geometry_fails_explicitly_without_fake_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            with self.assertRaisesRegex(RuntimeError,'batch 1'):
                self.geometry(folder,0)
            self.assertFalse((folder/'soma-result.json').exists())
            self.assertFalse((folder/POSE).exists())


class HandFlowCropRetry(unittest.TestCase):
    def encode(self, entries, batch, upload_limit=99, forward_limit=99, malformed=False):
        from mocap.handflow_engine import encode_crops
        captured=[];uploads=[];forward=[];cleanups=[]
        def cuda(tensor,*args,**kwargs):
            uploads.append(len(tensor))
            if len(tensor)>upload_limit:raise torch.cuda.OutOfMemoryError('upload too large')
            return tensor
        def hamer(batch):
            values=batch['img'][:,0,0,0];count=len(values);forward.append(count)
            captured.append(values[:,None,None,None].expand(count,1280,2,2))
            if count>forward_limit:raise torch.cuda.OutOfMemoryError('downstream OOM after hook')
            return {'pred_cam':values[:,None].expand(count,3),
                    'pred_keypoints_3d':values[:,None,None].expand(count,21,3)}
        def compressor(feature):
            v=feature[0,:,0,0]
            count=len(v)-(1 if malformed else 0)
            return v[:count][None,:,None].expand(1,count,512)
        def cleanup():
            self.assertEqual(captured,[],'failed forward left a retained backbone activation')
            cleanups.append(True)
        with (patch.object(torch.Tensor,'cuda',cuda),patch.object(torch.cuda,'empty_cache',side_effect=cleanup),
              patch('mocap.memory_mode.effective_mode',return_value='low_memory')):
            result,limit=encode_crops(entries,hamer,compressor,captured,batch,torch,np)
        self.assertEqual(captured,[])
        return result,limit,uploads,forward,cleanups
    def entries(self,count):
        return [(i,i%2,64,96,{'img':np.full((3,4,4),i,dtype=np.float32)}) for i in range(count)]
    def test_cuda_crop_upload_and_forward_oom_retry_preserves_each_hand(self):
        entries=self.entries(9)
        expected,*_=self.encode(entries,8)
        got,limit,uploads,forward,cleanups=self.encode(entries,8,upload_limit=4,forward_limit=2)
        self.assertEqual(limit,2)
        self.assertEqual(uploads[:3],[8,4,2])
        self.assertEqual(forward[:2],[4,2])
        self.assertEqual(len(cleanups),2)
        self.assertEqual(len(got),len(expected))
        for a,b in zip(got,expected):
            for x,y in zip(a,b):np.testing.assert_array_equal(x,y)
        # Later windows inherit the reduced crop limit.
        got2,limit2,uploads2,_,_=self.encode(entries,limit,upload_limit=4,forward_limit=2)
        self.assertEqual(limit2,2);self.assertLessEqual(max(uploads2),2)
        self.assertEqual(len(got2),9)
    def test_short_crop_result_refused_and_hook_released(self):
        with self.assertRaisesRegex(ValueError,'incomplete or invalid'):
            self.encode(self.entries(3),3,malformed=True)
    def test_single_crop_oom_fails_explicitly(self):
        with self.assertRaisesRegex(RuntimeError,'batch 1'):
            self.encode(self.entries(1),1,upload_limit=0)


class HardwareAcceptancePlan(unittest.TestCase):
    def harness(self):
        return runpy.run_path(str(Path(__file__).resolve().parents[1]/'tools/qa_full_gpu.py'))

    def test_default_plan_never_probes_gpu_or_writes_outputs(self):
        harness=self.harness()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);out=root/'new-results'
            args=['--root',str(root),'--video',str(root/'clip.mp4'),'--out',str(out),
                  '--end','2','--gpu-uuid','GPU-example','--expected-cc','6.1']
            output=io.StringIO()
            # A plan is pure; no subprocess, source clip access or output folder.
            with patch('subprocess.run',side_effect=AssertionError('unexpected process')), \
                 patch('subprocess.Popen',side_effect=AssertionError('unexpected process')), \
                 patch('subprocess.check_output',side_effect=AssertionError('unexpected probe')), \
                 contextlib.redirect_stdout(output):
                harness['main'](args)
            report=json.loads(output.getvalue())
            self.assertEqual(report['status'],'PLAN_ONLY_NO_GPU')
            self.assertTrue(all(x['status']=='UNTESTED' for x in report['matrix']))
            cold,warm=(report['plans'][i]['reconstruct'] for i in ('cold','warm'))
            self.assertNotEqual(cold[cold.index('--project')+1],warm[warm.index('--project')+1])
            self.assertIn('--handflow',cold)
            self.assertNotIn('--run-new-gpu',cold)
            self.assertFalse(out.exists())

    def test_explicit_run_without_dedicated_installation_refuses_before_work(self):
        h=self.harness()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);rootdir=root/'install';rootdir.mkdir()
            out=root/'result';video=root/'clip.mp4';video.write_bytes(b'fixture')
            args=['--root',str(rootdir),'--video',str(video),'--out',str(out),'--end','1','--run-new-gpu']
            with patch('subprocess.check_output',side_effect=AssertionError('unexpected GPU probe')):
                with self.assertRaisesRegex(ValueError,'dedicated-installation'):h['main'](args)
            self.assertFalse(out.exists())


if __name__=='__main__':unittest.main()
