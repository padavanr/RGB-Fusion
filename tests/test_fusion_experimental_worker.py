"""Stable and experimental character jobs share the same source and base bake."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from mocap.retarget import worker
from mocap.storage import atomic_json


class ExperimentalWorkerTests(unittest.TestCase):
    def retarget(self, *, layers=None, result='initial', **options):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        project, asset, output = root/'source', root/'asset', root/'output'
        atomic_json(project/'rgb_fusion.json', {})
        atomic_json(asset/'import.json', dict(kind='mixamo'))
        for name in ('mixamo-rest.blend', 'mixamo-rig.json', 'mixamo-canonical.npz', 'mixamo-contact-geometry.npz'):
            (asset/name).touch()
        take = dict(project=str(project), start=0., rod=dict(id='test-rod'))
        if layers is not None:
            take['layers'] = layers
        job = dict(mode='retarget', output=str(output), source_name='Test', result=result,
                   asset=str(asset), takes=[take], **options)
        request = root/'request.json'
        atomic_json(request, job)
        receipt = dict(frames=30, fps=30., source_stats={})
        anchors = dict(frames=30, roles=['Root'])
        with (patch('mocap.retarget.source.prepare', return_value=receipt),
              patch('mocap.retarget.pipeline.run', return_value={}) as transfer,
              patch('mocap.retarget.fusion_polish.polish') as polish,
              patch('mocap.retarget.fusion_polish.verify_bake') as verify,
              patch('mocap.retarget.adaptive_retarget.adapt', return_value={}) as adapt,
              patch('mocap.retarget.rod_bake.prepare_handle') as handle,
              patch('mocap.retarget.animation_layers.load_anchors', return_value=anchors) as load,
              patch.object(worker, '_auto_pulse', side_effect=lambda a,p,f: (p, {})) as pulse,
              patch.object(worker, 'invoke') as bake):
            worker.main(['--request', str(request)])
        folder = output/'take-0'
        transfer.assert_called_once_with(folder, 'mixamo')
        polish.assert_called_once_with(project, folder, 'mixamo', receipt, result)
        verify.assert_called_once_with(folder, receipt)
        enabled = options.get('experimental_postprocessing') is True
        args = ('--experimental-postprocessing',) if enabled else ()
        bake.assert_called_once_with('bake', folder, 'mixamo', *args)
        self.assertEqual(handle.call_count, int(enabled))
        self.assertEqual(load.call_count, int(enabled))
        self.assertEqual(adapt.call_count, int(enabled and result == 'initial'))
        self.assertEqual(pulse.call_count, int(enabled and result == 'initial' and layers is None))
        return folder/'animation-layers.json'

    def test_new_stable_take_uses_base_bake_without_a_contact_profile(self):
        for opts in ({}, {'experimental_postprocessing': False}, {'experimental_postprocessing': 'true'}):
            with self.subTest(**opts):
                self.assertFalse(self.retarget(**opts).exists())

    def test_opt_in_retains_existing_eligibility_checks(self):
        for result in ('initial', 'corrected_initial'):
            with self.subTest(result=result):
                path = self.retarget(experimental_postprocessing=True, result=result)
                profile = json.loads(path.read_text(encoding='utf8'))
                self.assertTrue(profile['contacts']['feet'] and profile['contacts']['grip'])

    def test_existing_layers_survive_both_modes_without_a_second_pulse(self):
        profile = dict(version=1, layers=[dict(name='Pose', weight=1., mute=False,
                                              keys=dict(Root=[[0, 0, 2, 0]]))])
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                path = self.retarget(experimental_postprocessing=enabled, layers=profile)
                self.assertEqual(json.loads(path.read_text(encoding='utf8')), profile)

    def test_export_requires_explicit_opt_in_even_if_prop_joint_was_requested(self):
        with TemporaryDirectory() as home:
            for enabled in (None, False, 'true', True):
                job = dict(animation=home, source_name='Test', prop_joint=True)
                if enabled is not None:
                    job['experimental_postprocessing'] = enabled
                with self.subTest(enabled=enabled), patch.object(worker, 'invoke') as invoke:
                    worker.export_take(job, Path(home), dict(folder='take-0'), Path(home)/'result.fbx')
                    options = json.loads(invoke.call_args.args[-1])
                    self.assertIs(options['experimental_postprocessing'], enabled is True)
                    self.assertIs('prop_joint' in options, enabled is True)
