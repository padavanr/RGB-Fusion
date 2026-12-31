"""A long drifting take may have no measurable full-lock support."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

import numpy as np

from mocap import correction


class ContactDiagnostics(unittest.TestCase):
    def test_long_automatic_handoffs_have_no_full_lock_error(self):
        n = 1200
        probes = np.zeros((n, 4, 3))
        probes[:, (1, 3), 2] = .12
        probes[:, 2:, 0] = .25
        probes[:, :, 0] += .021 * np.arange(n)[:, None]  # 0.63 m/s, 40 second drift
        probabilities = np.ones((n, 4))
        active, anchors, _, _, floor, segments = correction.prepare_contacts(
            probes, probabilities, 30., 0.)
        self.assertEqual(active.sum(), n*2)
        self.assertEqual((correction.contact_strength(segments, n, 30., 'normal') >= .999).sum(), n*2)
        report = correction.sole_metrics(probes, probes, probabilities, active, anchors,
                                         segments, 30., 'normal', floor)
        self.assertEqual(report['full_lock_frames'], 0)
        self.assertEqual(report['automatic_handoff_frames'], n*2)
        self.assertIsNone(report['full_lock_surface_error_max_m'])
        # The diagnostic still reports contact penetration and motion; do
        # not coerce an unmeasured lock into a fictitious 0 mm residual.
        self.assertGreater(report['support_material_speed_before_max_mps'], .6)
        report['warning'] = 'Existing warning.'
        for offset in (0., .05):
            correction.full_lock_warnings(report, offset)
            self.assertEqual(report['warning'], 'Existing warning.')
            self.assertIsNone(report['full_lock_surface_error_max_m'])

    def test_measured_error_is_still_reported(self):
        report = dict(full_lock_surface_error_max_m=.012, warning='')
        correction.full_lock_warnings(report, .05)
        self.assertIn('Some foot locks remain unresolved', report['warning'])
        self.assertIn('1.2 cm', report['warning'])
        report = dict(full_lock_surface_error_max_m=.006, warning='')
        correction.full_lock_warnings(report, .05)
        self.assertEqual(report['warning'], '')


class NativeWorkerRegression(unittest.TestCase):
    def test_full_worker_publishes_all_handoff_take(self):
        # Optional real CPU integration in a candidate build that has access
        # to the installed native solver and licensed SMPL-X model.
        try:
            import smplx
            import torch
            from mocap import paths
            from mocap.models import BY_KEY
        except ImportError as e:
            self.skipTest(f'Optional native CPU environment unavailable: {e}')
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        root = Path(os.environ.get('RGB_MOCAP_TEST_NATIVE_ROOT', paths.ROOT))
        with mock.patch('mocap.paths.ROOT', root):
            try:
                correction.backend()
            except (RuntimeError, ImportError, OSError):
                self.skipTest('No native Motion Correction runtime')
            if not BY_KEY['smplx'].path.is_file():
                self.skipTest('No local licensed SMPL-X body')
            n = 120
            params = {name: torch.zeros(n, size) for name, size in (
                ('body_pose', 63), ('global_orient', 3), ('transl', 3), ('betas', 10))}
            params['transl'][:, 0] = torch.arange(n) * .021
            with TemporaryDirectory() as temporary:
                project = Path(temporary)
                source = project/'hmr4d_results.pt'
                torch.save(dict(smpl_params_global=params, net_outputs={
                    'static_conf_logits': torch.full((1, n, 4), 12.)}), source)
                (project/'project.json').write_text(json.dumps({
                    'pipeline': {'model': 'exmr'}, 'frames': n, 'fps': 30,
                    'correction': {'preset': 'normal', 'pelvis_offset': .02}}), encoding='utf-8')
                original = source.read_bytes()
                # The actual UI uses a separate worker. Mimic that lifetime so
                # PyTorch's memory-mapped input is released on Windows even
                # when the integrated QA suite retains exception tracebacks.
                runner = """
import sys
from pathlib import Path
from unittest.mock import patch
from mocap import correction
with patch('mocap.paths.ROOT', Path(sys.argv[2])):
    correction.run(Path(sys.argv[1]), lambda *a, **k: None, 'corrected_initial')
"""
                result = subprocess.run([sys.executable, '-B', '-c', runner, str(project), str(root)],
                    cwd=Path(__file__).resolve().parents[1], env={**os.environ,
                        'RGB_MOCAP_DATA': str(paths.HOME),'OPENBLAS_NUM_THREADS': '1',
                        'OMP_NUM_THREADS': '1','MKL_NUM_THREADS': '1'},
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace', timeout=120)
                self.assertEqual(result.returncode, 0, result.stdout)
                output = project/'corrected_initial.pt'
                self.assertTrue(output.is_file())
                info = json.loads((project/'corrected_initial_correction.json').read_text(encoding='utf-8'))
                self.assertEqual(info['full_lock_frames'], 0)
                self.assertEqual(info['automatic_handoff_frames'], n*2)
                self.assertIsNone(info['full_lock_surface_error_max_m'])
                self.assertNotIn('maximum full-lock sole error', info['warning'])
                corrected = torch.load(output, map_location='cpu', weights_only=False)['smpl_params_global']
                self.assertEqual(corrected['body_pose'].shape, (n, 63))
                self.assertTrue(all(torch.isfinite(value).all() for value in corrected.values()))
                self.assertEqual(source.read_bytes(), original)
