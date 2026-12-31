"""SAM 3.1-to-GEM-X worker contract; all neural inference is CPU-mocked."""
import json
from contextlib import ExitStack
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch, Mock

import numpy as np

from mocap.gemx_models import reconstruction_keys
from mocap.gemx_tracking import actor_boxes, resolve_track, selected_actor
from mocap.people_store import media_receipt
from mocap.storage import sha256


def stub_package(objects):
    modules = {}
    for name, attrs in objects.items():
        module = modules[name] = ModuleType(name)
        module.__path__ = []
        module.__dict__.update(attrs)
        if '.' in name:
            parent, key = name.rsplit('.',1)
            if parent in modules:
                setattr(modules[parent], key, module)
    return modules


class GemXSelectionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.video = self.root / 'source.mp4'
        self.video.write_bytes(b'original video')
        self.folder = self.root / 'flowhmr/clips/example'
        self.folder.mkdir(parents=True)
        self.clip = self.folder / 'input.mp4'
        self.clip.write_bytes(b'prepared by People at exactly 30fps')
        self.state = dict(pipeline=dict(model='flowhmr'), fps=30, frames=30, start=0, end=1,
                          width=100, height=100, source_sha256=sha256(self.video))
        self.save_state()
        fingerprint = 'a'*64
        self.ref = dict(project=str(self.folder), person=2, fingerprint=fingerprint)
        self.people = dict(version=1, method='SAM 3.1', fingerprint=fingerprint,
                           input=media_receipt(self.folder),
                           people=[dict(id=i, color='#808080', preview=f'actor{i}') for i in (1,2)])
        self.save_people()
        self.paths = {}
        for person in (1,2):
            dest = self.folder/f'actor{person}'
            dest.mkdir()
            self.paths[person] = dest/'tracking.npz'
            box = [0.,0.,60.,90.] if person==1 else [70.,15.,88.,70.]
            boxes = np.tile(box,(30,1)).astype(np.float32)
            seen = np.ones(30,dtype=bool)
            if person==2:
                boxes[9:11] = np.nan; seen[9:11] = False
                boxes[11:,0] += 3
            np.savez_compressed(self.paths[person], boxes=boxes, observed=seen, K=np.eye(3))

    def save_state(self):
        (self.folder/'project.json').write_text(json.dumps(self.state), encoding='utf-8')

    def save_people(self):
        (self.folder/'people.json').write_text(json.dumps(self.people), encoding='utf-8')

    def resolve(self, **overrides):
        return resolve_track(**dict(dict(root=self.root, ref=self.ref, video=self.video,
                                         start=0., end=1., interpolation=''), **overrides))

    def test_selects_second_actor_and_exact_clip(self):
        selection = self.resolve()
        self.assertEqual(selection.track, self.paths[2])
        self.assertEqual(selection.origin['person'], 2)
        copied = self.root/'copied.mp4'
        selection.copy_clip(copied)
        self.assertEqual(copied.read_bytes(), self.clip.read_bytes())
        boxes, seen = selection.actor(dict(frames=30,width=100,height=100))
        self.assertEqual(np.count_nonzero(seen),28)
        self.assertGreater(float(boxes[seen,0].min()), 60) # not the bigger actor
        with self.assertRaises(ValueError):
            selection.actor(dict(frames=30,width=99,height=100))
        self.assertEqual(set(reconstruction_keys(False))-set(reconstruction_keys(True)),{'gemx_detector'})

    def test_rejects_stale_or_escaping_reference(self):
        for changes in (dict(start=.1),dict(end=.9),dict(interpolation='rife-else'),
                        dict(ref=dict(self.ref,person=9)),dict(ref=dict(self.ref,person=True)),
                        dict(ref=dict(self.ref,fingerprint='b'*64)),
                        dict(ref=dict(self.ref,project=str(self.root.parent)))):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.resolve(**changes)
        self.state['fps']=60; self.save_state()
        with self.assertRaises(ValueError): self.resolve()
        self.state['fps']=30; self.save_state()
        self.video.write_bytes(b'changed source')
        with self.assertRaises(ValueError): self.resolve()

    def test_rejects_stale_method_and_tampered_track(self):
        self.people['method']='BoT-SORT'; self.save_people()
        with self.assertRaises(ValueError): self.resolve()
        self.people['method']='SAM 3.1'; self.save_people()
        selection = self.resolve()
        self.paths[2].write_bytes(b'tampered')
        with self.assertRaises(ValueError): selection.verify()
        with self.assertRaises(ValueError): selection.actor(dict(frames=30,width=100,height=100))
        with self.assertRaises(ValueError): self.resolve()

    def test_half_second_gap_and_invalid_archive(self):
        boxes = np.tile([5.,10.,30.,70.],(30,1)).astype(np.float32)
        observed = np.ones(30,dtype=bool)
        observed[4:19]=False; boxes[~observed]=np.nan
        file=self.paths[2]
        np.savez(file,boxes=boxes,observed=observed)
        self.assertEqual(actor_boxes(file,30,100,100)[1].sum(),15)
        observed[19]=False; boxes[19]=np.nan
        np.savez(file,boxes=boxes,observed=observed)
        with self.assertRaisesRegex(ValueError, '0.5 s'): actor_boxes(file,30,100,100)
        observed[:]=True
        boxes[:]=[1,2,100.1,50]
        np.savez(file,boxes=boxes,observed=observed)
        with self.assertRaises(ValueError): actor_boxes(file,30,100,100)
        boxes[:]=[1,2,50,80]
        np.savez(file,boxes=boxes,observed=observed.astype(np.uint8))
        with self.assertRaises(ValueError): actor_boxes(file,30,100,100)
        np.savez(file,boxes=boxes[:-1],observed=observed)
        with self.assertRaises(ValueError): actor_boxes(file,30,100,100)

    def test_restore_detector_after_failure_and_none_keeps_default(self):
        original_yolo, original_detect = Mock(), Mock()
        body=SimpleNamespace(YOLOXONNX=original_yolo, detect_track=original_detect)
        modules=stub_package({'gem':{},'gem.common':{},'gem.common.detectors':{},
                              'gem.common.detectors.tracks':dict(smooth_boxes=lambda b:b,
                                                             square_crops=lambda b,e:b)})
        track = self.resolve().actor(dict(frames=30,width=100,height=100))
        with patch.dict(sys.modules,modules):
            with selected_actor(body,None):
                self.assertIs(body.YOLOXONNX, original_yolo)
                self.assertIs(body.detect_track, original_detect)
            with self.assertRaises(RuntimeError):
                with selected_actor(body,track):
                    self.assertIsNone(body.YOLOXONNX('not installed'))
                    got=body.detect_track(range(30),None)
                    self.assertAlmostEqual(got.boxes_xyxy[9,0],71.0)
                    self.assertAlmostEqual(got.boxes_xyxy[10,0],72.0)
                    self.assertFalse(got.observed_primary[9])
                    with self.assertRaises(ValueError): body.detect_track(range(29),None)
                    raise RuntimeError('mock failed feature extraction')
            self.assertIs(body.YOLOXONNX, original_yolo)
            self.assertIs(body.detect_track, original_detect)
            original_yolo.assert_not_called(); original_detect.assert_not_called()

    def test_worker_boundary_and_default_route(self):
        import torch
        from mocap import gemx_pipeline, gemx_result

        models = {}
        for key in reconstruction_keys():
            # Use tiny verified stand-ins; never load actual model weights.
            file=self.root/(key+'.fake'); file.write_bytes(key.encode())
            models[key]=SimpleNamespace(path=file, relative='models/'+file.name,
                                       name=key, expected_sha256=sha256(file))
        actual_calls = []
        class Frames:
            def __init__(self,path):self.path=Path(path)
            def __len__(self):return 30
            def __enter__(self):return self
            def __exit__(self,*args):pass

        default_detector = Mock(return_value=object())
        default_track = Mock(side_effect=lambda *a,**k: SimpleNamespace(
            boxes_xyxy=np.tile([0.,0.,60.,90.],(30,1)).astype(np.float32),
            observed_primary=np.ones(30,dtype=bool)))
        config=lambda *a,**k:{key:{} for key in ('pose','observations','detector','motion','camera')}
        def build(frames, cfg, **kwargs):
            self.assertEqual(cfg['camera']['mode'], 'static')
            detector=body.YOLOXONNX(cfg['detector']['checkpoint'])
            tracks=body.detect_track(frames, detector)
            actual_calls.append((cfg['detector']['checkpoint'],frames.path.read_bytes(),
                                 tracks.boxes_xyxy.copy(),tracks.observed_primary.copy()))
            return None,tracks,None
        def predict(*args,**kwargs):
            return {'pred_soma_params_global':{
                key: torch.zeros((1,30,n),device='cpu') for key,n in
                {'global_orient':3,'body_pose':228,'transl':3,
                 'identity_coeffs':128,'scale_params':57}.items()}}
        modules=stub_package({
            'gem':{}, 'gem.common':{}, 'gem.common.detectors':{},
            'gem.common.detectors.tracks':dict(smooth_boxes=lambda b:b,square_crops=lambda b,e:b),
            'gem.inference':{}, 'gem.inference.body_video':dict(YOLOXONNX=default_detector,
              detect_track=default_track,build_body_conditions=build,load_body_video_config=config),
            'gem.inference.motion':dict(load_predictor=lambda *a,**k:None,run_motion=predict),
            'gem.inference.video':dict(VideoFrames=Frames), 'gem.motion':{},
            'gem.motion.geometry':dict(MotionGeometry=lambda *a,**k:None)})
        body=modules['gem.inference.body_video']
        def evaluate(engine, parameters, project, *args):
            for name in (gemx_result.ASSET,gemx_result.POSE,gemx_result.MESH):
                (project/name).write_bytes(b'synthetic worker result')
            return 0.
        def probe(path, **kwargs):
            return dict(path=str(path), duration=1.,fps=30,frames=30,width=100,height=100,
                        **({'seek_offset':0.} if kwargs.get('include_seek_offset') else {}))
        def fake_ffmpeg(command, **kwargs):
            Path(command[-1]).write_bytes(b'default clip recoded')
            return SimpleNamespace(returncode=0)
        request=self.root/'request.json'
        with ExitStack() as stack:
            for context in (
                    patch.dict(sys.modules,modules),patch.dict('os.environ',{'CUDA_VISIBLE_DEVICES':'-1'}),
                    patch('mocap.paths.HOME',self.root/'home'),patch('mocap.models.BY_KEY',models),
                    patch('mocap.models.ready',return_value=True),patch('mocap.models.missing',return_value=[]),
                    patch('mocap.compute_policy.configure_worker_cpu',return_value=1),
                    patch('mocap.compute_policy.retry_cuda',side_effect=lambda operation,batch,_:operation(batch)),
                    patch('mocap.video.probe',side_effect=probe),patch('mocap.video.executable',return_value='ffmpeg'),
                    patch.object(gemx_pipeline,'evaluate',side_effect=evaluate),
                    patch.object(gemx_pipeline,'emit'),
                    patch.object(gemx_pipeline.shutil,'disk_usage',return_value=SimpleNamespace(free=8*1024**3)),
                    patch.object(gemx_pipeline.subprocess,'run',side_effect=fake_ffmpeg),
                    patch.object(torch,'set_num_threads'),patch.object(torch.cuda,'is_available',return_value=True),
                    patch.object(torch.cuda,'mem_get_info',return_value=(8*1024**3,8*1024**3)),
                    patch.object(torch.cuda,'set_per_process_memory_fraction'),patch.object(torch.cuda,'empty_cache'),
                    patch.object(torch.cuda,'max_memory_allocated',return_value=0)):
                stack.enter_context(context)
            for ref in (self.ref,None):
                request.write_text(json.dumps(dict(version=1,root=str(self.root),video=str(self.video),
                    start=0.,end=1.,sam31=ref)))
                gemx_pipeline.reconstruct(request,dict(torch=torch.__version__,engine=self.root,identity='mock'))
                workspace=json.loads((self.root/'project.json').read_text())
                result=self.root/workspace['reference']
                state=gemx_result.manifest(result)
                receipt=json.loads((result/gemx_result.RECEIPT).read_text())
                self.assertTrue(gemx_result.current(result))
                if ref:
                    self.assertEqual(state['gemx_tracking']['person'],2)
                    self.assertNotIn('gemx_detector',receipt['models'])
                    self.assertIn('tracking',receipt)
                    self.assertIsNone(actual_calls[-1][0])
                    self.assertEqual(actual_calls[-1][1],self.clip.read_bytes())
                    self.assertGreater(float(actual_calls[-1][2][:,0].min()),60.)
                    np.testing.assert_array_equal(actual_calls[-1][3][9:11],[False,False])
                    default_detector.assert_not_called(); default_track.assert_not_called()
                else:
                    self.assertNotIn('gemx_tracking',state)
                    self.assertIn('gemx_detector',receipt['models'])
                    self.assertNotIn('tracking',receipt)
                    self.assertIsNotNone(actual_calls[-1][0])
                    self.assertEqual(actual_calls[-1][1],b'default clip recoded')
                    default_detector.assert_called_once(); default_track.assert_called_once()
                self.assertIs(body.YOLOXONNX,default_detector)
                self.assertIs(body.detect_track,default_track)


if __name__ == '__main__':
    unittest.main()
