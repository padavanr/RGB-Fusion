import copy
import json
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from mocap import keyframe_motion as motion
from mocap.retarget import animation_layers as layers
from tools.train_keyframe_motion import examples


def source(**keys):
    return dict(name='Poses', keys=keys, weight=1., mute=False)


class KeyframeMotionTest(unittest.TestCase):
    def test_network_matches_unseen_damped_reaches(self):
        x, target = examples(72436, 1024)
        t = np.linspace(0., 1., target.shape[1])
        controls = motion._controls(x, motion._decode(motion._WEIGHTS))
        predicted = controls @ motion._basis(t).T
        error = np.sqrt(np.mean((predicted - target)**2))
        baseline = np.sqrt(np.mean((t*t*(3.-2.*t) - target)**2))
        self.assertLess(error, .015)
        self.assertLess(error, baseline * .2)
        np.testing.assert_array_equal(predicted[:, 0], 0.)
        np.testing.assert_array_equal(predicted[:, -1], 1.)
        self.assertTrue((np.diff(predicted, axis=1) >= 0.).all())
        np.testing.assert_allclose(8.*controls[:, 1], x[:, 4]+1., atol=1e-12)
        np.testing.assert_allclose(8.*(1.-controls[:, -2]), x[:, 5]+1., atol=1e-12)

    def test_composed_local_rotation_and_centimetres_at_partial_weight(self):
        track = [[3, 10., 55., -70.], [17, 100., -15., 30.], [28, 145., -45., -15.]]
        layer = source(LeftArm=track, Root=track, RightHand=[[3, 10., 0., 0.]])
        layer['weight'] = .6
        saved = copy.deepcopy(layer)
        offsets = motion.generate(layer, 30.)
        self.assertEqual(layer, saved)
        self.assertEqual(offsets, motion.generate(layer, 30.))
        self.assertEqual(set(offsets['keys']), {'LeftArm', 'Root'})
        profile = dict(version=1, layers=[layer, offsets])
        layers.validate(json.loads(json.dumps(profile, allow_nan=False)), 40)
        for frame in (0, 3, 17, 28, 39):
            for role in offsets['keys']:
                self.assertEqual(layers.value(offsets, role, frame), [0., 0., 0.])
        # Reconstruct the model target independently of the layer conversion.
        frames = np.asarray(track)[:, 0].astype(int)
        positions = np.asarray(track)[:, 1:] * .6
        actual = layers._deltas(profile, 9)
        for role in offsets['keys']:
            x = motion._features(layer, role, frames, positions, 30.)
            controls = motion._controls(x, motion._decode(motion._WEIGHTS))
            u = controls[:3] @ motion._basis(np.array([(9.-3.)/14.]))[0]
            expected = positions[0] + u * (positions[1] - positions[0])
            if role == 'Root':
                np.testing.assert_allclose(actual[role], expected * .01, atol=1e-12)
            else:
                matrix = Rotation.from_quat(np.roll(actual[role], -1)).as_matrix()
                np.testing.assert_allclose(matrix, Rotation.from_euler(
                    'xyz', expected, degrees=True).as_matrix(), atol=1e-12)

    def test_ordinary_and_neural_rotation_do_not_flip_at_the_euler_seam(self):
        track = [[0,0.,0.,179.], [12,0.,0.,-179.]]
        layer = source(RightHand=track)
        for weight in (1.,.5):
            layer['weight'] = weight
            delta = motion.generate(layer,30.)
            for stack in ([layer], [layer,delta]):
                qs = layers._deltas(dict(layers=stack),np.arange(13))['RightHand']
                rot = Rotation.from_quat(np.roll(qs,-1,axis=-1))
                steps = (rot[:-1].inv()*rot[1:]).magnitude()
                self.assertLess(float(np.degrees(steps.sum())),2.1*weight)
                for f in (0,5,12):
                    np.testing.assert_allclose(qs[f],layers._deltas(dict(layers=stack),f)['RightHand'],atol=1.e-12)
        explicit=source(RightHand=[[0,0.,0.,0.],[12,0.,0.,360.]])
        q=layers._deltas(dict(layers=[explicit]),np.arange(13))['RightHand']
        rot=Rotation.from_quat(np.roll(q,-1,axis=-1))
        self.assertAlmostEqual(float(np.degrees((rot[:-1].inv()*rot[1:]).magnitude().sum())),360.)

    def test_distal_lag_duration_and_parent_conditioning(self):
        track = [[0, 0., 0., 0.], [16, 90., 0., 0.]]
        poses = source(LeftShoulder=track, LeftArm=track, LeftForeArm=track,
                       LeftHand=track, LeftHandIndex1=track)
        offset = motion.generate(poses, 32.)
        self.assertGreater(layers.value(offset, 'LeftShoulder', 8)[0], 5.)
        self.assertLess(layers.value(offset, 'LeftHand', 8)[0], -5.)
        slow = motion.generate(poses, 12.)
        without_parent = motion.generate(source(LeftHand=track), 32.)
        for variant in (slow, without_parent):
            self.assertNotEqual(offset['keys']['LeftHand'], variant['keys']['LeftHand'])
        offset['weight'] = 0.
        base = layers._deltas(dict(layers=[poses]), 8)
        actual = layers._deltas(dict(layers=[poses, offset]), 8)
        for role, value in base.items():
            np.testing.assert_array_equal(actual[role], value)

    def test_direction_change_hold_and_uneven_intervals(self):
        track = [[0, 0., 0., 0.], [14, 15., 0., 0.], [29, 33., 0., 0.],
                 [39, 33., 0., 0.], [46, -5., 0., 0.]]
        poses = source(Root=track)
        offset = motion.generate(poses, 30.)
        values = layers._deltas(dict(layers=[poses, offset]), np.arange(47))['Root'][:, 0] * 100.
        np.testing.assert_allclose(values[[0, 14, 29, 39, 46]], [0., 15., 33., 33., -5.])
        np.testing.assert_allclose(values[29:40], 33.)
        self.assertTrue((np.diff(values[:30]) > 0.).all())
        self.assertTrue((np.diff(values[39:]) < 0.).all())
        self.assertGreater(min(np.diff(values[13:16])), .6)

    def test_empty_or_invalid_requests(self):
        keys = source(Root=[[2, 0., 0., 0.], [6, 20., 0., 0.]])
        for item in (source(), dict(keys, mute=True), dict(keys, weight=0.),
                     source(Hips=[[0, 0., 0., 0.], [1, 25., 0., 0.], [6, 25., 0., 0.]])):
            self.assertFalse(motion.generate(item, 30.)['keys'])
        for fps in (0., -1., float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                motion.generate(keys, fps)
        with self.assertRaises(ValueError):
            motion.generate(source(Head=[[0, 0., 0., 0.], [0, 1., 0., 0.]]), 30.)


if __name__ == '__main__':
    unittest.main()
