"""Original source timing and FlowHMR's learned velocity units are independent."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from mocap import flow_backend as flow, model_session, motion_fps


class PipelineInspected(Exception):
    pass


class FlowTrainingRate(unittest.TestCase):
    def manifest(self, path, numerator, denominator=1, original=True):
        data = dict(frames=4, fps=numerator / denominator)
        if original:
            data.update(fps_mode='original', fps_num=numerator, fps_den=denominator)
        (path / 'project.json').write_text(json.dumps(data), encoding='utf-8')
        return data

    def test_inference_keeps_learned_rate_without_changing_clip_rate(self):
        rates = []
        def inspect_pipeline(config, **_):
            rates.append(config['train_pipeline_args']['fps'])
            raise PipelineInspected()
        runtime = SimpleNamespace(
            build_pipeline=inspect_pipeline,
            load_yaml=lambda _: dict(train_pipeline_args={'fps': 30.0}, network_module_args={}),
            build_feature_dict=None)
        wrappers = {'flowhmr.pipeline.v2m_inference': runtime,
                    'flowhmr.core.bodymodels.smpl_skeleton': SimpleNamespace(SMPLSkeleton=None)}
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, wrappers), \
                patch.object(model_session, 'model_key', return_value='offline-cpu-test'), \
                patch('mocap.memory_mode.available_vram', return_value=8*1024**3):
            project = Path(tmp)
            torch.save(torch.zeros(4, 3072), project / 'flow_tokens.pt')
            np.savez(project / 'flow_camera.npz', camera_RT_yup=np.repeat(np.eye(4)[None],4,axis=0))
            for n, d, original in ((16, 1, True), (24, 1, True), (60000, 1001, True),
                                   (120, 1, True), (30, 1, True), (30, 1, False)):
                with self.subTest(rate=(n, d), original=original):
                    state = self.manifest(project, n, d, original)
                    before = (project / 'project.json').read_bytes()
                    with self.assertRaises(PipelineInspected):
                        flow.infer(project, lambda *_args, **_kw: None)
                    self.assertEqual(rates[-1], 30.0, 'Root velocity expects the training clock')
                    self.assertEqual((project / 'project.json').read_bytes(), before)
                    self.assertEqual(float(motion_fps.saved_rate(state)), n / d)

    def test_cache_compatibility_is_scoped_to_the_unchanged_default(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(flow, 'file_stat', return_value={'size':1}):
            project = Path(tmp)
            self.manifest(project, 30, original=False)
            self.assertEqual(flow.identity(project, 'flowhmr')['code']['adapter'],
                '11164f85046c4548f58bc74298b34e1f01b6b4b33309b314f4307d7a37b72a1b')
            self.manifest(project, 60000, 1001)
            sig = flow.identity(project, 'flowhmr')
            self.assertNotEqual(sig['code']['adapter'],
                '8164ae89a8ee83c9ee81e6e3fc2a64aa69b4df95f44695e2efec69483476174a')
            self.assertEqual(sig['fps_rate'], [60000, 1001])


if __name__ == '__main__':
    unittest.main()
