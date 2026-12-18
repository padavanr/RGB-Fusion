import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from mocap import handle_grip as grip, rod_contact
from mocap.object_tracks import identity_offset
from mocap.retarget import rod_bake
from mocap.retarget.mapping import A


def fixture(n=96):
    row = dict(id='shaft', fps=24., start=1.5, offset=identity_offset(), kind='Rod', _stale=False)
    track = dict(valid=np.ones(n, dtype=bool), position=np.tile([0., 0., 2.5], (n, 1)),
                 rotation=np.tile([0., 0., 0., 1.], (n, 1)), size=np.array([.032, 1.2, .032]))
    return row, track


class HandleGripTest(unittest.TestCase):
    def test_mask_to_transfer_release_and_reacquisition(self):
        row, track = fixture()
        hands = np.tile([[.70, -.22, 2.5], [-.70, .20, 2.5]], (96, 1, 1))
        hands[8:42, 0, 0] = 0.
        hands[29:64, 1, 0] = 0.
        hands[70:89, 0, 0] = 0.
        mask = np.zeros((280, 280), dtype=bool)
        mask[65:216, 138:143] = True
        k = np.array([[300., 0., 140.], [0., 300., 140.], [0., 0., 1.]])
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            np.savez_compressed(folder/'masks.npz', shape=mask.shape,
                                packed=np.tile(np.packbits(mask.ravel()), (96, 1)))
            obs = rod_contact.grip_observations(track, folder, hands, k, np.eye(4), mask.shape)
            auto = rod_contact.suggest_grips(obs, 24., mask.shape, track=track, intrinsic=k)
            self.assertEqual(auto, [[(8, 42), (70, 89)], [(29, 64)]])
            fitted = rod_contact.fit_grips(track, obs, auto, k, np.eye(4), 24.)
            descriptor = grip.control(row, track, 1, auto)
            take = dict(start=1.5, rod=descriptor)
            receipt = dict(fps=48., frames=192)
            np.save(folder/'fusion-curls.npy', np.zeros((192, 2, 5, 3)))
            path = folder/'fusion-grasp.json'
            path.write_text('{"manual": true}', encoding='utf8')
            rod_bake.prepare_handle(folder, take, receipt)
            self.assertNotIn('rod', receipt)
            path.write_text('{"keep": 7}', encoding='utf8')
            rod_bake.prepare_handle(folder, take, receipt)
            saved = json.loads(path.read_text(encoding='utf8'))
            self.assertEqual(saved['keep'], 7)
            self.assertEqual(receipt['rod']['signature'], descriptor['signature'])
            self.assertEqual(saved['handle_grip']['diameter_mm'], 32.)
            w = np.asarray(saved['handle_grip']['weights'])
            np.testing.assert_array_equal(w[:, [0, 36, 70, 100, 134, 156, 190]],
                                          [[0., 1., 1., 0., 0., 1., 0.],
                                           [0., 0., 1., 1., 0., 0., 0.]])
            self.assertTrue(0. < w[0, 16] < w[0, 17] < w[0, 18] < 1.)
            np.testing.assert_array_equal(fitted['position'][64:70], track['position'][64:70])

    def test_pivot_stays_in_closed_hand_with_a_partial_second_grip(self):
        _, track = fixture(10)
        source = np.tile([[0., -.4, 2.5], [0., .4, 2.5]], (10, 1, 1))
        palms = np.zeros((10, 2, 7))
        palms[:, 0, :3] = [.15, -.4, 2.5]
        palms[:, 1, :3] = [-.10, .45, 2.5]
        palms[:, :, 4] = 1.
        palms[:8, 0, 6] = [1., 1., 1., 1., 1., .7, .3, 0.]
        palms[:8, 1, 6] = [0., .3, .7, .9, 1., 1., 1., 1.]
        # A missing free hand must not disable the other one.
        source[0, 1] = np.nan
        source[7, 0] = np.nan
        result = grip.anchor(track, source, palms)
        axis = Rotation.from_quat(result['rotation']).apply([0., 1., 0.])
        delta = palms[:, :, :3] - result['position'][:, None]
        slide = np.clip(np.sum(delta*axis[:, None], axis=2), -.6, .6)
        residual = delta - slide[..., None]*axis[:, None]
        np.testing.assert_allclose(residual[palms[:, :, 6] == 1.], 0., atol=1e-10)
        for field in ('position', 'rotation'):
            np.testing.assert_array_equal(result[field][8:], track[field][8:])
        np.testing.assert_array_equal(track['position'], fixture(10)[1]['position'])

    def test_diameter_scale_and_manual_intervals_define_signature(self):
        row, track = fixture()
        auto = [[(1, 12)], []]
        row['offset']['scale'] = [2., .75, .5]
        first = grip.control(row, track, 1, auto)
        self.assertEqual(first['diameter_mm'], 32.)
        row['diameter_mm'] = 55.
        second = grip.control(row, track, 1, auto)
        self.assertNotEqual(first['signature'], second['signature'])
        shown = grip.sized(row, track)
        np.testing.assert_allclose(shown['size']*row['offset']['scale'], [.055, .9, .055])
        np.testing.assert_allclose(track['size'], [.032, 1.2, .032])
        row['contacts'] = {'1': [[], [(20, 44)]], '2': [[], []]}
        changed = grip.control(row, track, 1, auto)
        self.assertNotEqual(changed['signature'], second['signature'])
        self.assertEqual(changed['ranges'], row['contacts']['1'])
        self.assertIsNone(grip.control(row, track, 2, auto))

    def test_adjacent_holds_and_take_start(self):
        row, track = fixture()
        data = grip.control(row, track, 1, [[(0, 24), (24, 48)], [(24, 96)]])
        w = rod_bake.weights(data, row['start']+.5, 24., 84)
        np.testing.assert_array_equal(w[0, :32], 1.)
        np.testing.assert_array_equal(w[1, :12], 0.)
        np.testing.assert_array_equal(w[0, 36:], 0.)
        np.testing.assert_array_equal(w[1, 16:], 1.)
        with self.assertRaises(ValueError):
            rod_bake.weights(data, 0., -1., 12)
        with self.assertRaises(ValueError):
            rod_bake.weights(dict(data, ranges=[[(0, 99)], []]), 0., 24., 12)

    def test_assign_only_one_rod_to_the_right_actor(self):
        row, track = fixture()
        with TemporaryDirectory() as tmp:
            project = Path(tmp)
            (project/'rgb_fusion.json').write_text('{}', encoding='utf8')
            take = dict(project=str(project), start=0.)
            owner = SimpleNamespace(
                project=project, object_root=lambda: project, people_root=None,
                object_people=lambda: [(1, 'Actor')], log=[], _object_rows=[row],
                _object_tracks={'shaft': track, 'extra': track},
                rod_contact=lambda *args: dict(auto=[[(0, 24)], []]))
            self.assertEqual(grip.assign(owner, [take])[0]['rod']['id'], 'shaft')
            self.assertNotIn('rod', take)
            owner._object_rows.append(dict(row, id='extra'))
            self.assertNotIn('rod', grip.assign(owner, [take])[0])
            owner._object_rows[1]['fit_rod_to_hand'] = False
            row['rod_contact_person'] = 2
            self.assertNotIn('rod', grip.assign(owner, [take])[0])
            owner.people_root = project
            owner.scene_data = SimpleNamespace(by_project={project.resolve(): SimpleNamespace(ident=2)})
            self.assertEqual(grip.assign(owner, [take])[0]['rod']['id'], 'shaft')

    def test_preview_centers_follow_the_baked_wrist_not_the_finger_rotation(self):
        points = np.array([[0., 0., 0.], [.03, .09, 0.], [.01, .09, 0.],
                           [-.01, .09, 0.], [-.03, .09, 0.]])
        names = ['wrist', 'i', 'm', 'r', 'p']
        bones = {n: SimpleNamespace(head_local=A @ p) for n, p in zip(names, points)}
        arm = SimpleNamespace(data=SimpleNamespace(bones=bones), matrix_world=np.eye(3))
        mapping = dict(zip(['LeftHand'+d+'1' for d in ('Index', 'Middle', 'Ring', 'Pinky')], names[1:]))
        frames = np.tile(np.eye(4), (3, 5, 1, 1))
        frames[1, 0, :3, 3] = [1., .2, .5]
        frames[2, 1:, :3, :3] = Rotation.from_euler('y', 45., degrees=True).as_matrix()
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            np.savez(folder/'mixamo-canonical.npz', names=['']*20+['wrist', 'other'])
            (folder/'mixamo-rig.json').write_text(json.dumps(
                dict(semantic=dict(easy_fingers=mapping))), encoding='utf8')
            (folder/'fusion-grasp.json').write_text(json.dumps(
                dict(handle_grip=dict(weights=[[0., 1., .5], [0., 0., 0.]], diameter_mm=32.))),
                encoding='utf8')
            rod_bake.write_centers(folder, arm, names, frames)
            a = np.load(folder/rod_bake.FILE)
        self.assertEqual(a.dtype, np.float32)
        np.testing.assert_array_equal(a[:, 1], 0.)
        np.testing.assert_array_equal(a[:, 0, 6], [0., 1., .5])
        np.testing.assert_allclose(a[1, 0, :3] - a[0, 0, :3], [1., .2, .5], atol=1e-6)
        np.testing.assert_array_equal(a[2, 0, :6], a[0, 0, :6])
        np.testing.assert_allclose(a[:, 0, 3], 1., atol=1e-6)


if __name__ == '__main__':
    unittest.main()
