"""Regression checks for the Easy FBX bindings and multi-character export."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
from unittest.mock import patch

import numpy as np

from mocap.retarget import group_export
from mocap.retarget.custom_face import signals
from mocap.retarget.easy import suggest, validate, PARENTS
from mocap.retarget.mapping import VRM


class HumanRigTests(unittest.TestCase):
    def assert_skeleton(self, bones, profile):
        parents = {name: bones[PARENTS[i]] if i else None for i, name in enumerate(bones)}
        for preset in (profile, 'auto'):
            self.assertEqual(validate(parents, suggest(bones, preset)), bones)

    def test_cc(self):
        names = ('Hip L_Thigh R_Thigh Waist L_Calf R_Calf Spine01 L_Foot R_Foot '
                 'Spine02 L_ToeBase R_ToeBase NeckTwist01 L_Clavicle R_Clavicle Head '
                 'L_Upperarm R_Upperarm L_Forearm R_Forearm L_Hand R_Hand').split()
        body = ['ns:CC_Base_' + name for name in names]
        parents = {name: body[PARENTS[i]] if i else None for i, name in enumerate(body)}
        fingers = {}
        for side in ('Left', 'Right'):
            prefix = f'ns:CC_Base_{side[0]}_'
            for digit in ('Thumb', 'Index', 'Middle', 'Ring', 'Pinky'):
                parent = prefix + 'Hand'
                for i in (1, 2, 3):
                    bone = prefix + ('Mid' if digit == 'Middle' else digit) + str(i)
                    parents[bone] = parent
                    fingers[f'{side}Hand{digit}{i}'] = bone
                    parent = bone
            parents[prefix + 'Pinky3_Twist'] = prefix + 'Pinky3'
            parents[prefix + 'MidToe1'] = prefix + 'ToeBase'
        for preset in ('cc', 'auto'):
            with self.subTest(preset=preset):
                chosen = suggest(parents, preset)
                for role, bone in fingers.items():
                    self.assertEqual(chosen.get(role), bone, role)
                self.assertEqual(validate(parents, chosen), body)

    def test_cc_middle_aliases(self):
        bones = ['CC_Base_Hip', 'CC_Base_L_MidToe1', 'CC_Base_R_MidToe1']
        for preset in ('cc', 'auto'):
            with self.subTest(preset=preset):
                self.assertEqual(suggest(bones, preset), {'Hips': bones[0]})
                long_name = 'CC_Base_L_Middle1'
                self.assertEqual(suggest(bones + [long_name], preset)['LeftHandMiddle1'], long_name)
                self.assertNotIn('LeftHandMiddle1', suggest(bones + [long_name, 'CC_Base_L_Mid1'], preset))
        self.assertNotIn('LeftHandMiddle1', suggest(['L_Mid1']))

    def test_unity_godot_vrm(self):
        self.assert_skeleton(VRM, 'humanoid')
        self.assert_skeleton([s[0].upper() + s[1:] for s in VRM], 'humanoid')
        for thumb in ('Metacarpal Proximal Distal', 'Proximal Intermediate Distal'):
            names = ['LeftThumb' + suffix for suffix in thumb.split()]
            for preset in ('auto', 'humanoid'):
                chosen = suggest(names + ['RightLittleDistal'], preset)
                for i, name in enumerate(names, 1):
                    self.assertEqual(chosen[f'LeftHandThumb{i}'], name)
                self.assertEqual(chosen['RightHandPinky3'], 'RightLittleDistal')
        self.assertNotIn('LeftHandThumb2', suggest(['leftThumbProximal']))
        self.assertNotIn('LeftHand', suggest(VRM + ['dup:leftHand']))


class FaceBakeTests(unittest.TestCase):
    def test_combined(self):
        a = dict(channel='jawOpen', target='Jaw', transform='rotation', axis='X', amount=-20)
        profile = dict(bindings=[a, dict(a, channel='mouthClose', amount=8),
                                 dict(channel='jawOpen', target='Jaw', amount=0.5)])
        data = np.array([[0, .5], [1, .25], [0, 0]])
        out = signals(profile, ['jawOpen', 'mouthClose'], data)
        np.testing.assert_allclose(out['Jaw', 'rotation', 'X'], [4, -18, 0])
        np.testing.assert_allclose(out['Jaw', 'morph', None], [0, .5, 0])
        with self.assertRaises(ValueError):
            signals(dict(bindings=[]), ['jawOpen'], data)


class GroupExportTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dest = Path(temp.name) / 'Group'
        self.job = dict(directory=str(self.dest), include_mesh=True, characters=[
            dict(stem='manny', source_name='Manny', actor=i, takes=[dict(start=i, frames=60, fps=30)])
            for i in (0, 1)
        ])

    def export(self, options, out, take, file):
        self.assertTrue(options['include_mesh'])
        file.write_bytes(b'fbx')

    def test_same_preset_two_actors(self):
        with patch.object(group_export, 'export_take', self.export):
            result = group_export.publish_group(self.job, self.dest.parent)
            with self.assertRaises(ValueError):
                group_export.publish_group(self.job, self.dest.parent)
        meta = json.loads((self.dest/'timing.json').read_text(encoding='utf-8'))
        self.assertEqual([r['start_s'] for r in meta], [0, 1])
        self.assertEqual([Path(f).name for f in result['files']], ['01-manny-01.fbx', '02-manny-01.fbx'])

    def test_rollback(self):
        def fail(*args):
            self.export(*args)
            if args[0]['actor']:
                raise RuntimeError('interrupted')
        with patch.object(group_export, 'export_take', fail):
            with self.assertRaises(RuntimeError):
                group_export.publish_group(self.job, self.dest.parent)
        self.assertFalse(list(self.dest.parent.iterdir()))

    def test_reject_bad_filename(self):
        self.job['characters'][0]['stem'] = '../other'
        with self.assertRaises(ValueError):
            group_export.publish_group(self.job, self.dest.parent)
        self.assertFalse(list(self.dest.parent.iterdir()))

