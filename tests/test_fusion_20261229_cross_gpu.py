"""Portable landmark output contracts; no model, GPU, network or vendor drivers."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest

import numpy as np
from mocap import device_capabilities as dc


def point(x=.25, vis=.82):
    return NS(x=x, y=.75, z=-.04, visibility=vis, presence=.9)


def detection(n=1):
    return NS(pose_landmarks=[[point() for _ in range(33)] for _ in range(n)],
              pose_world_landmarks=[[point(-.125) for _ in range(33)] for _ in range(n)])


class CpuPoseContract(unittest.TestCase):
    def test_only_exact_existing_cache_is_discovered_without_download(self):
        import hashlib
        with TemporaryDirectory() as d:
            root, home = Path(d)/'source', Path(d)/'data'
            self.assertIsNone(dc.existing_cpu_overlay(root, home))
            self.assertFalse(home.exists())
            lock=root/'installer'/'face-windows.lock'
            lock.parent.mkdir(parents=True)
            lock.write_bytes(b'current lock')
            lock_id=hashlib.sha256(lock.read_bytes()).hexdigest()[:16]
            packages=home/'cache'/'face_runtime'/lock_id/'packages'
            initialization=packages/'mediapipe'/'__init__.py'
            initialization.parent.mkdir(parents=True); initialization.touch()
            self.assertEqual(dc.existing_cpu_overlay(root, home), packages)
            lock.write_bytes(b'new lock')
            self.assertIsNone(dc.existing_cpu_overlay(root, home))

    def test_exact_two_coordinate_systems_and_channel_order(self):
        state, im, world = dc.extract_sample(detection())
        self.assertEqual(state, dc.SINGLE)
        self.assertEqual(im.shape, (33, 5))
        self.assertEqual(world.dtype, np.float32)
        np.testing.assert_allclose(im[0], [.25,.75,-.04,.82,.9])
        np.testing.assert_allclose(world[0], [-.125,.75,-.04,.82,.9])

    def test_visible_is_not_invisible_when_probability_is_zero(self):
        result = detection()
        result.pose_landmarks[0][7].visibility = 0.
        state, im, _ = dc.extract_sample(result)
        self.assertEqual(state, dc.SINGLE)
        self.assertEqual(im[7, 3], 0.)

    def test_gaps_preserve_frames(self):
        for result, expected in ((detection(0),dc.MISSING),(detection(2),dc.AMBIGUOUS)):
            with self.subTest(expected):
                state, im, world = dc.extract_sample(result)
                self.assertEqual(state, expected)
                self.assertTrue(np.isnan(im).all() and np.isnan(world).all())

    def test_no_guess_for_unusable_result(self):
        for edit in (lambda r: r.pose_world_landmarks.clear(),
                     lambda r: r.pose_landmarks[0].pop(),
                     lambda r: setattr(r.pose_landmarks[0][0],'x',float('nan')),
                     lambda r: setattr(r.pose_world_landmarks[0][0],'z',float('inf')),
                     lambda r: setattr(r.pose_world_landmarks[0][0],'presence',1.2)):
            r=detection(); edit(r)
            state, im, world = dc.extract_sample(r)
            self.assertEqual(state,dc.INVALID)
            self.assertTrue(np.isnan(im).all() and np.isnan(world).all())

    def test_source_pts_not_forced_to_cfr(self):
        previous=-1
        for n, ts in enumerate((0., 10., 78., 99.)):
            previous=dc.timestamp_ms(n, ts, 30, previous)
            self.assertEqual(previous, int(ts))

    def test_no_fractional_fps_drift_when_timestamps_unavailable(self):
        for fps in (30., 60., 24000/1001, 120.):
            prev=-1
            for n in range(3600):
                current=dc.timestamp_ms(n,float('nan'),fps,prev)
                self.assertGreater(current,prev); prev=current
            self.assertEqual(prev,round(n*1000/fps))

    def test_repeated_timestamps_and_negative_recover(self):
        self.assertEqual(dc.timestamp_ms(1,0.,30,0),33)
        self.assertEqual(dc.timestamp_ms(2,-1.,30,33),67)
        self.assertEqual(dc.timestamp_ms(4,20.,30,1654),1687)

    def test_bad_fps_refused(self):
        for f in (0,-1,float('nan'),float('inf'),2500):
            with self.assertRaises(ValueError): dc.timestamp_ms(0,0,f,-1)

    def test_rocm_runtime_not_reported_as_nvidia(self):
        modules={'torch': NS(__version__='x',version=NS(hip='7',cuda=None),
                cuda=NS(is_available=lambda:True), xpu=NS(is_available=lambda:False))}
        def load(key):
            if key not in modules: raise ImportError('absent')
            return modules[key]
        report=dc.capabilities(load)
        self.assertIsNone(report['torch']['cuda_build'])
        self.assertEqual(report['torch']['rocm_build'],'7')
        self.assertTrue(report['torch']['cuda_or_hip_device_visible'])
        self.assertFalse(report['full_body_cuda_reconstruction_tested'])

    def test_directml_presence_is_not_pipeline_support(self):
        modules={'onnxruntime': NS(get_available_providers=lambda:['DmlExecutionProvider','CPUExecutionProvider'])}
        def load(key):
            if key not in modules: raise OSError('Missing DLL')
            return modules[key]
        report=dc.capabilities(load)
        self.assertFalse(report['torch']['loaded'])
        self.assertIn('DmlExecutionProvider', report['onnxruntime']['registered_providers'])
        self.assertFalse(report['full_body_cuda_reconstruction_tested'])

    def test_model_mismatch_rejected_before_backend(self):
        with TemporaryDirectory() as d:
            f=Path(d)/'fake.task'; f.write_bytes(b'wrong')
            with self.assertRaises(ValueError): dc.verified_model(f)
            with f.open('wb') as stream: stream.truncate(dc.MODEL_SIZE)
            with self.assertRaises(ValueError): dc.verified_model(f)

    def test_existing_destination_untouched(self):
        with TemporaryDirectory() as d:
            out=Path(d)/'a.npz'; out.write_bytes(b'owner')
            with self.assertRaises(ValueError):
                with dc._publication(out): self.fail()
            self.assertEqual(out.read_bytes(),b'owner')
            self.assertEqual(list(Path(d).iterdir()),[out])

    def test_existing_destination_appearing_mid_capture_not_replaced(self):
        with TemporaryDirectory() as d:
            out=Path(d)/'a.npz'
            with self.assertRaises(ValueError):
                with dc._publication(out) as stream:
                    stream.write(b'ours')
                    out.write_bytes(b'owner')
            self.assertEqual(out.read_bytes(),b'owner')
            self.assertEqual(list(Path(d).iterdir()),[out])

    def test_failed_or_cancelled_job_leaves_no_files(self):
        with TemporaryDirectory() as d:
            out=Path(d)/'a.npz'
            with self.assertRaises(KeyboardInterrupt):
                with dc._publication(out) as stream:
                    stream.write(b'incomplete'); raise KeyboardInterrupt
            self.assertEqual(list(Path(d).iterdir()),[])

    def test_successful_output_loads_without_pickle(self):
        with TemporaryDirectory() as d:
            out=Path(d)/'a.npz'
            with dc._publication(out) as stream:
                np.savez_compressed(stream, state=np.array([dc.SINGLE],np.uint8))
            with np.load(out, allow_pickle=False) as data:
                self.assertEqual(data['state'].tolist(),[dc.SINGLE])
            self.assertEqual(list(Path(d).iterdir()),[out])


if __name__ == '__main__':
    unittest.main()
