"""Dynamics overlays preserve authored poses when resolved with contact IK."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from mocap import keyframe_dynamics as dynamics, keyframe_motion, keyframe_response
from mocap.retarget import animation_layers as layers, contact_lock
from mocap.retarget.mapping import NAMES, PARENTS


def _layer(**tracks):
    return dict(name='Poses', mute=False, weight=1., keys=tracks)


class KeyframeDynamicsTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        folder = Path(temp.name)
        n = 130
        roles = {r: i for i,r in enumerate(NAMES)}
        roles['Root'] = roles['Hips']
        bind = np.tile(np.eye(4), (len(NAMES), 1, 1))
        bind[:, :3, :3] *= .01
        for r, y in [('Hips', 1.), ('Spine', 1.1), ('Spine1', 1.25), ('Spine2', 1.4),
                     ('Neck', 1.58), ('Head', 1.72)]:
            bind[roles[r], 1, 3] = y
        for side, sign in [('Left', 1.), ('Right', -1.)]:
            for name, x, y, z in [('UpLeg', .11, 1., 0.), ('Leg', .11, .55, .02),
                                  ('Foot', .11, .08, 0.), ('ToeBase', .11, .03, .15),
                                  ('Shoulder', .04, 1.5, 0.), ('Arm', .19, 1.5, 0.),
                                  ('ForeArm', .48, 1.5, 0.), ('Hand', .73, 1.5, 0.)]:
                bind[roles[side+name], :3, 3] = [sign*x, y, z]
        self.a = dict(names=NAMES, roles=roles, bind=bind, frames=n, folder=folder,
                      parents=PARENTS, order=layers._order(PARENTS))
        self.frames = np.tile(np.eye(4), (n, len(NAMES)+1, 1, 1))
        np.save(folder/'preview-frames.npy', self.frames)
        self.contacts = contact_lock.settings(30., feet=True, grip=False)

    def generate(self, source, predict=keyframe_response.predict):
        pristine = deepcopy(source)
        result = keyframe_motion.generate(source, 30.)
        requested = []
        frames = self.frames

        class ScalarFrames:
            def __getitem__(self, i):
                if type(i) is not int:
                    raise TypeError('Expected a single frame number.')
                requested.append(i)
                return frames[i].copy()

        actual = dynamics.enhance(source, 30., result, self.a, ScalarFrames(), self.contacts, predict)
        self.assertIs(actual, result)
        self.assertEqual(source, pristine)
        self.assertLessEqual(len(requested), len({key[0] for rows in source['keys'].values() for key in rows}))
        layers.validate(dict(version=1, layers=[source, result]), len(frames), self.a['roles'])
        return result

    def pose(self, frame, *stack):
        profile = dict(layers=list(stack), contacts=self.contacts)
        matrices = layers.preview_frame(self.frames[frame], frame, self.a, profile)
        return matrices[:-1] @ self.a['bind']

    def test_explicit_step_lifts_only_moving_foot_and_loads_support(self):
        source = _layer(LeftFootIK=[[0,0.,0.,0.], [45,0.,0.,32.], [90,0.,0.,0.]])
        result = self.generate(source)
        self.assertNotIn('RightFootIK', result['keys'])
        poses = np.stack([self.pose(f, source, result) for f in range(91)])
        points = poses[:, :, :3, 3]
        dx = lambda r: points[:, self.a['roles'][r]]-points[0, self.a['roles'][r]]
        moving = dx('LeftFoot')
        self.assertGreater(moving[:, 1].max(), .018)
        self.assertGreater(-dx('Hips')[:, 0].min(), .01)
        self.assertGreaterEqual(np.diff(moving[:46, 2]).min(), -1.e-6)
        self.assertLessEqual(np.diff(moving[45:, 2]).max(), 1.e-6)
        np.testing.assert_allclose(moving[:5], 0., atol=1.e-6)
        np.testing.assert_allclose(moving[45], [0., 0., .32], atol=1.e-6)
        np.testing.assert_allclose(dx('RightFoot'), 0., atol=1.e-6)
        for f in (0, 45, 90):
            np.testing.assert_allclose(poses[f], self.pose(f, source), atol=1.e-10)

    def test_support_and_knee_extension_in_both_directions_and_sideways(self):
        for side, planted, sign in [('Left', 'Right', -1.), ('Right', 'Left', 1.)]:
            for stride in ([0.,0.,32.], [0.,0.,-32.], [-32.*sign,0.,0.]):
                with self.subTest(side=side, stride=stride):
                    source = _layer(**{side+'FootIK': [[0,0.,0.,0.], [30,*stride]]})
                    result = self.generate(source)
                    poses = np.stack([self.pose(f, source, result) for f in range(31)])
                    p = {r: poses[:, i, :3, 3] for r,i in self.a['roles'].items()}
                    hips = p['Hips']-p['Hips'][0]
                    self.assertGreater(sign*hips[15, 0], .025)
                    self.assertLess(np.abs(hips[:8, 2]).max(), .012)
                    np.testing.assert_allclose(np.diff(p[planted+'Foot'], axis=0), 0., atol=1.e-6)
                    foot = p[side+'Foot']
                    np.testing.assert_allclose(foot[-1]-foot[0], np.array(stride)*.01, atol=1.e-6)
                    knee = p[side+'Leg']
                    self.assertLess(np.linalg.norm(np.diff(knee, axis=0), axis=1).max(), .035)
                    for joint in (foot, p[side+'UpLeg']):
                        self.assertLess(np.ptp(np.linalg.norm(joint-knee, axis=1)), 1.e-6)
                    for f in (0, 30):
                        np.testing.assert_array_equal(poses[f], self.pose(f, source))

    def test_ankle_support_without_mapped_toes(self):
        for side in ('Left', 'Right'):
            del self.a['roles'][side+'ToeBase']
        roles = self.a['roles'].copy()
        result = self.generate(_layer(RightFootIK=[[0,0.,0.,0.], [30,0.,0.,32.]]))
        self.assertEqual(self.a['roles'], roles)
        self.assertGreater(layers.value(result, 'Root', 15)[0], 2.5)
        self.assertGreater(layers.value(result, 'RightFootIK', 15)[1], 1.8)

    def test_swing_roll_with_shoe_clearance_and_layer_weight(self):
        foot, stance = (self.a['roles'][r] for r in contact_lock.FEET)
        source = _layer(LeftFootIK=[[0,0.,0.,0.], [30,0.,0.,32.]])
        result = self.generate(source)
        result.update(dynamics=True, follows_previous=True)

        def sample(**changes):
            step = dict(result, **changes)
            return np.stack([self.pose(f, source, step) for f in range(31)])

        def pitch(data):
            return np.degrees(np.arctan2(data[:,foot,2,1], data[:,foot,1,1]))

        base, rolled = sample(dynamics=False), sample()
        np.testing.assert_allclose(pitch(base), 0., atol=1.e-6)
        self.assertGreater(pitch(rolled)[12], 3.)
        self.assertLess(pitch(rolled)[18], -3.)
        self.assertLess(np.abs(np.diff(pitch(rolled))).max(), 4.)
        np.testing.assert_allclose(rolled[:,foot,:3,3], base[:,foot,:3,3], atol=1.e-7)
        np.testing.assert_allclose(rolled[:,stance], base[:,stance], atol=1.e-7)
        np.testing.assert_allclose(pitch(sample(weight=.5)), .5*pitch(rolled), atol=.02)
        np.testing.assert_allclose(pitch(sample(weight=0.)), 0., atol=1.e-6)
        # A long shoe goes beyond the fallback toe. Its outermost registered
        # vertices must stay above the floor during both halves of the swing.
        shoe = np.array([[.11, 0., .52, 1.], [.11, 0., -.4, 1.]])
        self.a['_contacts']['floor']['LeftFoot'] = ([foot], shoe, np.zeros(len(self.frames)))
        fitted = sample()
        skin = fitted[:,foot] @ np.linalg.inv(self.a['bind'][foot])
        self.assertGreaterEqual((skin[:,1] @ shoe.T).min(), -1.e-7)
        self.assertLess(pitch(fitted)[12], pitch(rolled)[12])

    def test_swing_roll_reverses_and_respects_overrides(self):
        foot = self.a['roles']['LeftFoot']
        for stride in ([0.,0.,-32.], [32.,0.,0.], [0.,12.,0.], [0.,30.,1.]):
            source = _layer(LeftFootIK=[[0,0.,0.,0.], [30,*stride]])
            result = self.generate(source)
            result.update(dynamics=True, follows_previous=True)
            angle = [self.pose(f, source, result)[foot,2,1] for f in (12,18,24)]
            if stride[2] < 0.:
                self.assertLess(angle[0], -1.e-4)
                self.assertGreater(angle[1], 1.e-4)
            else:
                np.testing.assert_allclose(angle, 0., atol=1.e-9)
        source = _layer(LeftFootIK=[[0,0.,0.,0.], [30,0.,0.,32.]])
        result = self.generate(source)
        result.update(dynamics=True, follows_previous=True)
        for mode in ('pin', 'free'):
            contact_lock.override(self.contacts, 'LeftFoot', 12, 14, mode, self.a['bind'][foot])
            for f in (10,12,16):
                normal = self.pose(f, source, dict(result, dynamics=False))
                np.testing.assert_array_equal(self.pose(f, source, result), normal)

    def test_swing_roll_matches_export_and_honours_staggered_pose_keys(self):
        source = _layer(LeftFootIK=[[0,0.,0.,0.], [30,0.,0.,64.]], Head=[[15,0.,0.,0.]])
        result = self.generate(source)
        result.update(dynamics=True, follows_previous=True)
        profile = dict(layers=[source, result], contacts=self.contacts)
        ids = np.array([0,6,9,15,21,24,30])
        curves = layers._resolved(self.frames, ids, self.a, profile)
        foot = self.a['roles']['LeftFoot']
        for i, f in enumerate(ids):
            pose = self.pose(f, source, result)
            baked = layers._pose(self.frames[f], f, self.a, {r:x[i] for r,x in curves.items()})
            np.testing.assert_allclose(baked[:-1] @ self.a['bind'], pose, atol=1.e-8)
            if f in (0,15,30):
                np.testing.assert_array_equal(pose, self.pose(f, source))
            else:
                self.assertGreater(abs(pose[foot,2,1]), 1.e-4)
        # A manual edit to an unrelated joint detaches the layer. The
        # untouched generated foot path still rolls until explicitly edited.
        result.pop('follows_previous')
        result['keys']['Head'] = [[6, 8., 0., 0.]]
        self.assertGreater(self.pose(6, source, result)[foot,2,1], 1.e-4)
        result['keys']['LeftFoot'] = [[6, 8., 0., 0.]]
        self.assertAlmostEqual(self.pose(6, source, result)[foot,2,1], 0., places=8)

    def test_staggered_keys_preserve_whole_fk_and_ik_pose(self):
        source = _layer(Root=[[2,0.,0.,0.], [42,4.,-7.,3.]],
                        Hips=[[7,0.,0.,0.], [25,0.,15.,0.], [39,5.,9.,0.]],
                        RightHandIK=[[2,0.,0.,0.], [30,-1.,3.,5.]],
                        LeftArm=[[2,8.,0.,0.], [34,2.,12.,18.]])
        result = self.generate(source)
        self.assertIn('LeftForeArm', result['keys'])
        for f in (0, 2, 7, 25, 30, 34, 39, 42, 44):
            for r in result['keys']:
                self.assertEqual(layers.value(result, r, f), [0., 0., 0.])
            np.testing.assert_array_equal(self.pose(f, source), self.pose(f, source, result))
        result['weight'] = 0.
        np.testing.assert_array_equal(self.pose(14, source), self.pose(14, source, result))

    def test_no_invented_steps_or_motion_during_hold(self):
        self.assertFalse(self.generate(_layer())['keys'])
        self.assertFalse(self.generate(_layer(LeftFootIK=[[0,2,0,0], [30,2,0,0]]))['keys'])
        motion = _layer(Root=[[0,0.,0.,0.], [20,10.,-3.,0.], [42,10.,-3.,0.]])
        result = self.generate(motion)
        self.assertFalse(any(r.endswith('FootIK') for r in result['keys']))
        for f in range(20, 43):
            for r in result['keys']:
                self.assertEqual(layers.value(result, r, f), [0., 0., 0.])
        both = [[0,0.,0.,0.], [20,0.,0.,24.]]
        result = self.generate(_layer(LeftFootIK=both, RightFootIK=both))
        for r in ('LeftFootIK', 'RightFootIK'):
            np.testing.assert_allclose(np.asarray(result['keys'][r])[:, 2], 0.)
        vertical = _layer(LeftFootIK=[[0,0.,0.,0.], [30,0.,12.,0.]])
        result = self.generate(vertical)
        self.assertNotIn('RightFootIK', result['keys'])
        np.testing.assert_allclose(layers.value(result, 'Root', 15), 0., atol=1.e-6)
        original = keyframe_motion.generate(vertical, 30.)
        self.assertEqual(result['keys']['LeftFootIK'], original['keys']['LeftFootIK'])

    def locomotion(self, source, mode='auto'):
        from mocap.keyframe_locomotion import apply
        profile = dict(version=1, layers=[source], contacts=self.contacts)
        original = deepcopy(source)
        result = self.generate(source)
        gaits = apply(source, 30., result, self.a, self.frames, profile, mode)
        result.update(gaits=gaits, locomotion=mode, follows_previous=True, dynamics=True)
        self.assertEqual(source, original)
        profile['layers'].append(result)
        layers.validate(profile, len(self.frames), self.a['roles'])
        return result

    def test_walk_and_run_have_distinct_support_and_reach_destination(self):
        for metres, mode in [(2., 'walk'), (6., 'run')]:
            with self.subTest(mode=mode):
                source = _layer(Root=[[0,0.,0.,0.], [60,0.,0.,100.*metres]])
                result = self.locomotion(source)
                self.assertEqual(result['gaits'], [mode])
                ids = [self.a['roles'][r] for r in contact_lock.FEET]
                feet = np.stack([self.pose(f, source, result)[ids,:3,3] for f in range(61)])
                feet -= feet[0].copy()
                np.testing.assert_allclose(feet[-1], [[0.,0.,metres]]*2, atol=1.e-6)
                lifted = feet[:,:,1] > 1.e-6
                self.assertEqual(bool(np.any(lifted.all(1))), mode == 'run')
                self.assertTrue(np.all(feet[:,:,1].max(0) > .05))
                stance = ~(lifted[1:] | lifted[:-1])
                self.assertTrue(np.all(stance.sum(0) > 5))
                np.testing.assert_allclose(np.diff(feet, axis=0)[stance], 0., atol=1.e-5)
                for role in ['LeftArm','RightForeArm','Spine1','Root']:
                    self.assertTrue(np.any(np.abs(np.asarray(result['keys'][role])[:,1:]) > .1))
                    for f in (0,60):
                        np.testing.assert_allclose(layers.value(result, role, f), 0., atol=1.e-6)

    def test_sidestep_never_crosses_ankles_and_does_not_double_translation(self):
        for sign in (-1, 1):
            self.contacts['feet'] = sign == 1
            src = _layer(Root=[[0,0,0,0], [60,140*sign,0,0]])
            result = self.locomotion(src)
            ids = [self.a['roles'][r] for r in contact_lock.FEET]
            x = np.stack([self.pose(f, src, result)[ids,0,3] for f in range(61)])
            self.assertGreater(np.min(x[:,0]-x[:,1]), .19)
            np.testing.assert_allclose(x[-1]-x[0], sign*1.4, atol=1.e-6)

    def test_walk_to_hold_to_run_and_scrub_backwards(self):
        src = _layer(Root=[[0,0,0,0],[45,0,0,150],[60,0,0,150],[105,0,0,620]])
        result = self.locomotion(src)
        self.assertEqual(result['gaits'], ['walk','run'])
        at = lambda f: self.pose(f, src, result)
        dest, hold = at(105), at(45)
        for f in (60, 53, 46):
            np.testing.assert_allclose(at(f), hold, atol=1.e-6)
        for foot in contact_lock.FEET:
            i = self.a['roles'][foot]
            self.assertAlmostEqual(dest[i,2,3], 6.2)
            self.assertAlmostEqual(hold[i,2,3], 1.5)
        np.testing.assert_allclose(at(105), dest)

    def test_small_edits_manual_foot_keys_and_pins_stay_authoritative(self):
        for delta in ([0,40,0],[8,0,0],[0,0,0]):
            self.assertEqual(self.locomotion(_layer(Root=[[0,0,0,0],[30,*delta]]))['gaits'], [])
        root = [[0,0,0,0],[30,0,0,120]]
        src = _layer(Root=root, LeftFootIK=[[0,0,0,0],[15,0,0,31],[30,0,0,0]])
        self.assertFalse(self.locomotion(src)['gaits'])
        self.assertFalse(self.locomotion(_layer(Root=root), 'off')['gaits'])
        contact_lock.override(self.contacts,'RightFoot',10,20,'pin',self.a['bind'][self.a['roles']['RightFoot']])
        self.assertFalse(self.locomotion(_layer(Root=root))['gaits'])

    def test_gait_release_and_weight_never_apply_root_twice(self):
        src = _layer(Root=[[0,0,0,0],[36,0,0,120],[72,0,0,240]])
        contact_lock.override(self.contacts,'LeftFoot',40,54,'free')
        i = self.a['roles']['LeftFoot']
        result = self.locomotion(src)
        path = np.stack([self.pose(f,src,result)[i,:3,3] for f in range(37,57)])
        self.assertLess(np.linalg.norm(np.diff(path,axis=0),axis=1).max(), .21)
        self.contacts = contact_lock.settings(30.,feet=False)
        result = self.locomotion(src)
        for weight in [0., .01, .5, 1.]:
            result['weight'] = weight
            self.assertAlmostEqual(self.pose(36,src,result)[i,2,3], 1.2)
        for enabled in (False,True):
            self.contacts['feet'] = enabled
            v = self.pose(6,src,result)[i]
            r = self.pose(6,src,result,_layer(LeftFoot=[[6,40.,0.,0.]]))[i]
            np.testing.assert_allclose(v[:3,3], r[:3,3], atol=1.e-6)
            self.assertAlmostEqual(np.trace(np.linalg.solve(v[:3,:3],r[:3,:3])), 1+2*np.cos(np.deg2rad(40.)))

    def test_long_gait_fits_portable_clip_limit(self):
        import json
        n = self.a['frames'] = 7200
        self.frames = np.repeat(self.frames[:1], n, axis=0)
        np.save(self.a['folder']/'preview-frames.npy',self.frames)
        src = _layer(Root=[[0,0,0,0],[n-1,0,0,250]])
        result = self.locomotion(src)
        clip = dict(version=1,frames=n,fps=30.,profile=dict(version=1,layers=[src,result],contacts=self.contacts))
        self.assertLess(len(json.dumps(clip, indent=2)), 7*1024**2)

    def test_pinned_foot_does_not_initiate_step(self):
        pose = self.a['bind'][self.a['roles']['LeftFoot']]
        contact_lock.override(self.contacts, 'LeftFoot', 0, 31, 'pin', pose)
        source = _layer(LeftFootIK=[[0,0.,0.,0.], [30,0.,0.,32.]])
        result = self.generate(source)
        self.assertNotIn('Root', result['keys'])
        np.testing.assert_allclose(self.pose(15, source, result), self.pose(15, source), atol=1.e-10)

    def test_conditioning_inertia_and_recoil_on_free_chain(self):
        source = _layer(LeftArm=[[0,0.,0.,0.], [20,0.,0.,72.]])
        inputs = []

        def predict(x):
            inputs.append(x)
            return np.ones((len(x), 4))

        result = self.generate(source, predict)
        self.assertEqual(inputs[0].shape, (1, 6))
        self.assertGreater(inputs[0][0, 4], .8)
        self.assertEqual(inputs[0][0, 1], 0.)
        self.assertIn('LeftForeArm', result['keys'])
        self.assertNotIn('LeftFootIK', result['keys'])
        elbow = np.asarray(result['keys']['LeftForeArm'])
        self.assertLess(elbow[:, 3].min(), -2.)
        self.assertGreater(elbow[:, 3].max(), 1.)
        with self.assertRaises(ValueError):
            self.generate(source, lambda x: np.zeros((len(x), 3)))


if __name__ == '__main__':
    unittest.main()
