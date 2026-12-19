"""Reallusion morph profiles. Fixtures contain only synthetic name lists."""
import unittest

import numpy as np

from mocap.face_rig import CHANNELS, auto_profile, cc_profile_kind, validate_profile
from mocap.retarget.custom_face import signals


def names(extended):
    shapes = ['Jaw_Open', 'Jaw_Forward', 'Jaw_L', 'Jaw_R', 'Tongue_Out', 'Mouth_Close',
              'Mouth_Shrug_Lower', 'Mouth_Shrug_Upper']
    for side in 'LR':
        shapes += [stem + '_' + side for stem in (
            'Brow_Raise_Inner', 'Brow_Raise_Outer', 'Brow_Drop', 'Eye_Blink', 'Eye_Squint',
            'Eye_Wide', 'Cheek_Puff', 'Cheek_Raise', 'Nose_Sneer', 'Mouth', 'Mouth_Smile',
            'Mouth_Frown', 'Mouth_Press', 'Mouth_Dimple', 'Mouth_Stretch', 'Mouth_Up_Upper',
            'Mouth_Down_Lower')]
        shapes += [f'Eye_{side}_Look_{direction}' for direction in ('Down', 'Up', 'L', 'R')]
    if extended:
        shapes += [f'Mouth_{shape}_{lip}_{side}' for shape in ('Pucker', 'Funnel')
                   for lip in ('Up', 'Down') for side in 'LR']
        shapes += [f'Mouth_Roll_In_{lip}_{side}' for lip in ('Upper', 'Lower') for side in 'LR']
    else:
        shapes += ['Mouth_Pucker', 'Mouth_Funnel', 'Mouth_Roll_In_Lower', 'Mouth_Roll_In_Upper']
    return shapes


class CCFaceTests(unittest.TestCase):
    def test_standard_and_extended_targets_and_coefficients(self):
        for extended, expected in ((False, 54), (True, 62)):
            with self.subTest(extended=extended):
                shapes = names(extended)
                self.assertEqual(cc_profile_kind(shapes), 'extended' if extended else 'standard')
                extras = ['EO Bulge L', 'TL.Jaw_Open', 'Mouth_Smile_Sharp_L', 'V_Tongue_Out', 'Head_Turn_L']
                profile = validate_profile(auto_profile(reversed(shapes + extras)), shapes)
                self.assertEqual(profile, auto_profile(shapes))
                rows = profile['bindings']
                self.assertEqual({b['channel'] for b in rows}, set(CHANNELS))
                self.assertEqual(len(rows), expected)
                self.assertCountEqual([b['target'] for b in rows], shapes)
                curves = signals(profile, CHANNELS, np.eye(len(CHANNELS)))
                for target, channel in {
                    'Eye_L_Look_R': 'eyeLookInLeft', 'Eye_R_Look_L': 'eyeLookInRight',
                    'Eye_L_Look_L': 'eyeLookOutLeft', 'Eye_R_Look_R': 'eyeLookOutRight',
                    'Mouth_Up_Upper_R': 'mouthUpperUpRight', 'Mouth_Down_Lower_L': 'mouthLowerDownLeft',
                    'Brow_Raise_Inner_L': 'browInnerUp', 'Brow_Raise_Inner_R': 'browInnerUp',
                    'Cheek_Puff_L': 'cheekPuff', 'Cheek_Puff_R': 'cheekPuff',
                }.items():
                    np.testing.assert_array_equal(curves[target, 'morph', None],
                                                  np.array(CHANNELS) == channel)
                for stem in ('Funnel', 'Pucker'):
                    targets = [k[0] for k, v in curves.items() if v[CHANNELS.index('mouth' + stem)] == 1]
                    self.assertEqual(len(targets), 4 if extended else 1)
                    self.assertTrue(all(t.startswith('Mouth_' + stem) for t in targets))

    def test_legacy_and_no_guessed_targets(self):
        shapes = ['Brow_Raise_Inner_Left', 'Brow_Raise_Inner_Right', 'Brow_Drop_Right',
                  'Nose_Flank_Raise_R', 'Cheek_Blow_L', 'Cheek_Blow_R', 'Mouth_Open',
                  'Mouth_Snarl_Lower_L', 'Mouth_Snarl_Upper_R', 'Mouth_Pucker_Open',
                  'Mouth_Top_Lip_Under', 'V_Tongue_Out', 'Eyes_Blink', 'Mouth_Smile']
        self.assertEqual(cc_profile_kind(shapes), 'ic7')
        rows = auto_profile(shapes)['bindings']
        self.assertEqual({b['target']: b['channel'] for b in rows}, {
            'Brow_Raise_Inner_Left': 'browInnerUp', 'Brow_Raise_Inner_Right': 'browInnerUp',
            'Brow_Drop_Right': 'browDownRight', 'Nose_Flank_Raise_R': 'noseSneerRight',
            'Cheek_Blow_L': 'cheekPuff', 'Cheek_Blow_R': 'cheekPuff', 'Mouth_Open': 'jawOpen',
            'Mouth_Snarl_Lower_L': 'mouthLowerDownLeft', 'Mouth_Snarl_Upper_R': 'mouthUpperUpRight',
            'Mouth_Pucker_Open': 'mouthFunnel', 'Mouth_Top_Lip_Under': 'mouthRollUpper',
        })
        self.assertIsNone(cc_profile_kind(CHANNELS))
        self.assertEqual(auto_profile(['Mouth_Open', 'Mouth_Widen'])['bindings'], [])

    def test_ambiguity_and_partial_group_require_manual_selection(self):
        shapes = ['face:blendShape1.' + n.replace('_', ' ') for n in names(True)]
        shapes.remove('face:blendShape1.Mouth Funnel Down R')
        shapes += ['other:Brow_Raise_Inner_R', 'other:Eye_Blink_L']
        rows = auto_profile(shapes)['bindings']
        self.assertTrue(all(b['target'].startswith('face:blendShape1.') for b in rows))
        self.assertEqual(set(CHANNELS) - {b['channel'] for b in rows},
                         {'mouthFunnel', 'browInnerUp', 'eyeBlinkLeft'})

    def test_merged_jaw_uses_one_authored_morph_and_keeps_manual_mapping(self):
        shapes = names(True) + ['Merged_Open_Mouth']
        profile = auto_profile(shapes)
        self.assertEqual([b['target'] for b in profile['bindings'] if b['channel']=='jawOpen'],
                         ['Merged_Open_Mouth'])
        direct = auto_profile(shapes+['jawOpen'])
        self.assertEqual([b['target'] for b in direct['bindings'] if b['channel']=='jawOpen'],
                         ['jawOpen'])
        manual = {'version':1, 'bindings':[dict(channel='jawOpen',target='Jaw_Open',kind='morph',amount=.5)]}
        self.assertEqual([b for b in auto_profile(shapes,manual)['bindings'] if b['channel']=='jawOpen'],
                         manual['bindings'])

    def test_manual_and_direct_arkit_precedence(self):
        manual = {'version': 1, 'bindings': [
            dict(channel='jawOpen', target='Jaw', kind='bone', axis='X', transform='rotation', amount=-18),
            dict(channel='mouthSmileLeft', target='Mouth_Dimple_L', kind='morph', amount=0.4)]}
        shapes = names(True) + ['mouthFunnel', 'jawOpen', 'browInnerUp']
        profile = auto_profile(shapes, manual)
        self.assertEqual(profile['bindings'][:2], manual['bindings'])
        self.assertEqual(auto_profile(shapes, profile), profile)
        selected = [(r['channel'], r['target']) for r in profile['bindings'][2:]
                    if r['channel'] in ('jawOpen', 'mouthSmileLeft', 'mouthDimpleLeft', 'mouthFunnel', 'browInnerUp')]
        self.assertEqual(selected, [('browInnerUp', 'browInnerUp'), ('mouthFunnel', 'mouthFunnel')])
