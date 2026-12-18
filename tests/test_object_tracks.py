"""Regression coverage for object playback, local edits and contact timing."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from mocap.object_tracks import (commit_track, contact_candidates, frame_at, identity_offset, interpolate_object_gaps,
                                 load_object_camera, load_track, pose_at, pose_points_ready, read_objects, remove_track, surface_point,
                                 track_folder)
from mocap.object_tracking_worker import query_pixels, rigid_rotation, rod_axes, seed_pixels, snap_to_mask, tracking_windows
from mocap.rod_contact import fit_grips, grip_observations, project, suggest_grips


class ObjectTrackTests(unittest.TestCase):
    def setUp(self):
        self.track = dict(position=np.zeros((6, 3)), valid=np.ones(6, bool), size=np.ones(3),
                          rotation=Rotation.from_euler('z', [0, 0, 90, 90, 90, 90], degrees=True).as_quat())
        self.row = dict(start=2., fps=60., kind='Box', offset=identity_offset())

    def test_object_parent_and_scene_alignment_apply_once(self):
        self.row['offset']['position'] = [1, 0, 0]
        self.row['offset']['scale'] = [2, 1, 3]
        alignment = np.eye(4)
        alignment[:3, 3] = [1, 2, 3]
        center, axes, size = pose_at(self.track, 2, self.row['offset'], alignment)
        np.testing.assert_allclose(center, [1, 3, 3])
        np.testing.assert_allclose(axes @ [1, 0, 0], [0, 1, 0], atol=1e-8)
        np.testing.assert_allclose(size, [2, 1, 3])

    def test_interpolate_internal_gap_for_display_without_changing_observations(self):
        self.track['valid'][:] = [False, True, False, False, True, False]
        self.track['position'][4] = [3, 6, 9]
        self.track['rotation'][4] *= -1  # Equivalent orientation in the opposite quaternion hemisphere.
        display = interpolate_object_gaps(self.track)

        self.assertIsNone(frame_at(self.row, display, 2))
        self.assertEqual(frame_at(self.row, display, 2 + 2/60), 2)
        self.assertEqual(frame_at(self.row, display, 2 + 3/60), 3)
        self.assertIsNone(frame_at(self.row, display, 2 + 5/60))
        self.assertIsNone(frame_at(self.row, display, 2 + 6/60))
        np.testing.assert_allclose(display['position'][1:5], [[0, 0, 0], [1, 2, 3], [2, 4, 6], [3, 6, 9]])
        angles = Rotation.from_quat(display['rotation'][1:5]).as_euler('xyz', degrees=True)
        np.testing.assert_allclose(angles[:, 2], [0, 30, 60, 90], atol=1e-7)
        np.testing.assert_array_equal(self.track['valid'], [False, True, False, False, True, False])
        np.testing.assert_array_equal(self.track['position'][2:4], np.zeros((2, 3)))
        np.testing.assert_array_equal(display['rotation'][[1, 4]], self.track['rotation'][[1, 4]])

    def test_single_observation_does_not_fill_gaps(self):
        self.track['valid'][:] = [False, False, True, False, False, False]
        self.assertIs(interpolate_object_gaps(self.track), self.track)

    def test_second_incomplete_object_cannot_replace_first(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)/'project'
            staging = Path(folder)/'staging'
            staging.mkdir()
            np.savez_compressed(staging/'track.npz', **self.track)
            np.savez_compressed(staging/'masks.npz', packed=np.zeros((6, 1), np.uint8), shape=[1, 1])
            first = commit_track(root, staging, self.row)
            (staging/'masks.npz').unlink()
            with self.assertRaises(FileNotFoundError):
                commit_track(root, staging, self.row)
            self.assertEqual([first], read_objects(root))
            np.testing.assert_array_equal(load_track(track_folder(root, first['id']))['valid'], self.track['valid'])

    def test_remove_commits_before_cleanup_and_preserves_other_objects(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)/'project'
            staging = Path(folder)/'staging'
            staging.mkdir()
            np.savez_compressed(staging/'track.npz', **self.track)
            np.savez_compressed(staging/'masks.npz', packed=np.zeros((6, 1), np.uint8), shape=[1, 1])
            first, second = (commit_track(root, staging, self.row) for _ in range(2))
            first_folder = track_folder(root, first['id'])
            second_folder = track_folder(root, second['id'])
            with patch('mocap.object_tracks.write_objects', side_effect=PermissionError):
                with self.assertRaises(PermissionError):
                    remove_track(root, first['id'])
            self.assertEqual(read_objects(root), [first, second])
            self.assertTrue((first_folder/'track.npz').is_file())
            self.assertIsNone(remove_track(root, first['id']))
            self.assertFalse(first_folder.exists())
            self.assertTrue((second_folder/'track.npz').is_file())
            self.assertEqual(read_objects(root), [second])
            third = commit_track(root, staging, self.row)
            self.assertNotEqual(third['name'], second['name'])
            with self.assertRaises(ValueError):
                remove_track(root, first['id'])

    def test_contacts_use_adjusted_surface_and_split_at_missing_frame(self):
        self.row.update(kind='Sphere', fps=30.)
        self.row['offset']['scale'] = [2., 2., 2.]
        self.track['rotation'][:] = [0., 0., 0., 1.]
        self.track['valid'][3] = False
        hands = np.tile([[1.04, 0, 0], [8, 0, 0]], (6, 1, 1))
        self.assertEqual(contact_candidates(self.row, self.track, hands, None), [[(0, 3), (4, 6)], []])
        pose = pose_at(self.track, 0, self.row['offset'])
        np.testing.assert_allclose(surface_point('Sphere', pose, hands[0, 0]), [1, 0, 0])

    def test_box_rotation_preserves_orientation(self):
        points = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., .25]])
        turn = Rotation.from_euler('zyx', [25, -16, 52], degrees=True).as_matrix()
        np.testing.assert_allclose(rigid_rotation(points, points @ turn.T + [1, 2, 3]), turn, atol=1e-8)
        mask = np.zeros((20, 20), dtype=bool)
        mask[4:16, 8:12] = True
        x, y = seed_pixels(mask).T
        self.assertTrue(mask[y, x].all())

    def test_manual_point_requirements_and_mask_snap(self):
        mask = np.zeros((100, 100), dtype=bool)
        mask[48:52, 20:80] = True
        self.assertIsNone(snap_to_mask(mask, [.1, .2]))
        grip = snap_to_mask(mask, [.20, .47])
        tip = snap_to_mask(mask, [.78, .50])
        self.assertTrue(pose_points_ready('Sphere', [grip]))
        self.assertFalse(pose_points_ready('Rod', [grip]))
        self.assertTrue(pose_points_ready('Rod', [grip, tip]))
        self.assertFalse(pose_points_ready('Box', [[.1, .1], [.2, .2], [.3, .3]]))
        self.assertTrue(pose_points_ready('Box', [[.1, .1], [.2, .2], [.1, .3]]))
        middle = snap_to_mask(mask, [.33, .50])
        self.assertTrue(pose_points_ready('Rod', [grip, tip, middle]))
        points = query_pixels('Rod', mask, [grip, tip, middle])
        np.testing.assert_array_equal(points[:2], (np.asarray([grip, tip])*100).astype(int))
        np.testing.assert_array_equal(points[2], (np.asarray(middle)*100).astype(int))
        self.assertGreater(len(points), 2)
        self.assertTrue(mask[points[:, 1], points[:, 0]].all())
        windows = tracking_windows(61, 19, [23, 25, 60])
        self.assertEqual([frame for _, frame in windows if frame is not None], [23, 25, 60])
        self.assertTrue(all(start <= frame < start+19 for start, frame in windows if frame is not None))

    def test_rod_uses_directed_axis_and_cylindrical_surface(self):
        axes = rod_axes(np.array([[-1., 0., 0.], [1., 0., 0.], [-1., 0., 0.]]),
                        [False, True, False], np.array([True, True, True]))
        np.testing.assert_allclose(axes[:, :, 1], [[1., 0., 0.]]*3, atol=1e-8)
        pose = (np.zeros(3), np.eye(3), np.array([2., 6., 2.]))
        np.testing.assert_allclose(surface_point('Rod', pose, [2., 4., 0.]), [1., 3., 0.])
        np.testing.assert_allclose(surface_point('Rod', pose, [.2, 4., 0.]), [.2, 3., 0.])

    def test_rod_contact_uses_image_overlap_and_preserves_free_frames(self):
        count = 30
        positions = np.tile([0., 0., 4.], (count, 1))
        rot = np.tile([0., 0., 0., 1.], (count, 1))
        track = dict(position=positions, rotation=rot, valid=np.ones(count, dtype=bool), size=np.array([.06, .8, .06]))
        hands = np.tile([[[.8, 0., 3.], [-.9, 0., 3.]]], (count, 1, 1))
        hands[:19, 0] = [.01, 0., 3.]
        hands[25, 0] = [.01, 0., 3.]  # One-frame overlap during flight.
        intrinsic = np.array([[220.,0.,50.], [0.,220.,50.], [0.,0.,1.]])
        extrinsic = np.eye(4)
        mask = np.zeros((100,100), dtype=bool)
        mask[20:80,48:52] = True
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            packed = np.tile(np.packbits(mask.ravel()), (count, 1))
            np.savez_compressed(folder/'masks.npz', packed=packed, shape=mask.shape)
            observations = grip_observations(track, folder, hands, intrinsic, extrinsic, (100,100))
        ranges = suggest_grips(observations, 30., (100,100))
        self.assertEqual(ranges, [[(0, 19)], []])
        fitted = fit_grips(track, observations, ranges, intrinsic, extrinsic, 30.)
        # Keep both sides of the release boundary identical to the raw motion.
        np.testing.assert_array_equal(fitted['position'][18:], positions[18:])
        np.testing.assert_array_equal(fitted['rotation'][18:], rot[18:])
        np.testing.assert_array_equal(fitted['size'], track['size'])
        np.testing.assert_array_equal(track['position'], np.tile([0., 0., 4.], (count,1)))
        self.assertLess(np.linalg.norm(fitted['position'][0]-hands[0,0]), .04)
        axis = Rotation.from_quat(fitted['rotation'][0]).apply([0., .4, 0.])
        pixels = project(fitted['position'][0]+np.array([-axis,axis]), intrinsic)
        np.testing.assert_allclose(pixels, observations[0][0], atol=3.)
        self.assertIs(fit_grips(track, observations, [[], []], intrinsic, extrinsic, 30.), track)
        # The same local hand observations stay valid on a moving world-camera path.
        camera = np.tile(extrinsic, (count,1,1))
        shift = np.column_stack((np.linspace(0.,.8,count), np.zeros((count,2))))
        camera[:,:3,3] = -shift
        moved = dict(track, position=positions+shift)
        fitted_moving = fit_grips(moved, observations, ranges, intrinsic, camera, 30.)
        np.testing.assert_allclose(fitted_moving['position']-shift, fitted['position'], atol=1e-7)

    def two_hand_rod(self):
        # A monocular silhouette permits the opposite depth tilt. Only the two
        # palm positions together resolve the direction of the inclined shaft.
        n = 49
        intrinsic = np.array([[520., 0., 320.], [0., 520., 240.], [0., 0., 1.]])
        center = np.tile([0., 0., 3.], (n, 1))
        axis = np.tile([0., .8, .6], (n, 1))
        ends = center[:, None] + axis[:, None]*np.array([-.5, .5])[None, :, None]
        hands = center[:, None] + axis[:, None]*np.array([-.22, .2])[None, :, None]
        raw = Rotation.from_euler('x', np.full(n, -.6))
        track = dict(position=center+[0., 0., .2], rotation=raw.as_quat(), valid=np.ones(n, bool),
                     size=np.array([.04, 1., .04]))
        pixels = project(ends, intrinsic)
        fraction = (project(hands, intrinsic)[:, :, 1]-pixels[:, :1, 1])/(pixels[:, 1:, 1]-pixels[:, :1, 1])
        return (track, (pixels, hands, fraction, np.zeros((n, 2)), np.ones((n, 2), bool)),
                intrinsic, center, axis)

    def test_explicit_pair_recovers_two_contacts_and_directed_axis_on_moving_camera(self):
        from mocap.object_fbx import payload
        track, obs, k, center, axis = self.two_hand_rod()
        n = len(center)
        ranges = [[(0, n)], [(0, n)]]
        camera = np.tile(np.eye(4), (n, 1, 1))
        turn = Rotation.from_euler('y', np.linspace(0., .35, n))
        camera[:, :3, :3] = turn.as_matrix()
        camera[:, 0, 3] = np.linspace(.1, -.2, n)
        track['position'] = turn.inv().apply(track['position']-camera[:, :3, 3])
        track['rotation'] = (turn.inv()*Rotation.from_quat(track['rotation'])).as_quat()
        original = {key: value.copy() for key, value in track.items()}
        for observations in (obs, (obs[0], *(a[:, ::-1] for a in obs[1:]))):
            fit = fit_grips(track, observations, ranges, k, camera, 30.)
            np.testing.assert_allclose(turn.apply(fit['position'])+camera[:, :3, 3], center, atol=1e-8)
            actual = Rotation.from_quat(fit['rotation']).apply([0., 1., 0.])
            np.testing.assert_allclose(turn.apply(actual), axis, atol=1e-8)
            np.testing.assert_array_equal(fit['size'], track['size'])
        row = dict(name='Rod 1', kind='Rod', fps=30., offset=identity_offset())
        data = payload(row, fit, None)
        np.testing.assert_allclose(data['position'], fit['position'])
        np.testing.assert_allclose(Rotation.from_quat(data['rotation']).apply([0., 1., 0.]), actual)
        for key in original:
            np.testing.assert_array_equal(track[key], original[key])

    def test_manual_handoff_retains_supporting_palm_and_free_motion(self):
        track, obs, k, center, axis = self.two_hand_rod()
        # Prefer precisely the wrong hand at both boundaries of the overlap.
        obs[3][:25, 0] = 1.
        obs[3][25:, 1] = 1.
        fit = fit_grips(track, obs, [[(4, 35)], [(14, 45)]], k, np.eye(4), 30.)
        pos = fit['position']
        direction = Rotation.from_quat(fit['rotation']).apply([0., 1., 0.])
        distance = np.linalg.norm(np.cross(obs[1]-pos[:, None], direction[:, None]), axis=2)
        np.testing.assert_allclose(distance[10:30, 0], 0., atol=1e-7)
        np.testing.assert_allclose(distance[19:40, 1], 0., atol=1e-7)
        np.testing.assert_allclose(pos[19:30], center[19:30], atol=1e-7)
        np.testing.assert_allclose(direction[19:30], axis[19:30], atol=1e-7)
        np.testing.assert_allclose(pos[[13, 34]], pos[[14, 35]], atol=1e-7)
        np.testing.assert_allclose(direction[[13, 34]], direction[[14, 35]], atol=1e-7)
        self.assertLess(np.linalg.norm(np.diff(direction[13:36], axis=0), axis=1).max(), .55)
        for key in ('position', 'rotation'):
            np.testing.assert_array_equal(fit[key][:5], track[key][:5])
            np.testing.assert_array_equal(fit[key][44:], track[key][44:])

    def test_auto_handoff_sliding_release_and_reacquisition_at_different_fps(self):
        k = np.array([[520., 0., 320.], [0., 520., 240.], [0., 0., 1.]])
        for fps in (15, 24, 30, 60, 120):
            t = np.arange(fps*4)/fps
            n = len(t)
            rot = Rotation.from_euler('z', .8*np.sin(3*t))
            axis = rot.apply([0., 1., 0.])
            normal = rot.apply([1., 0., 0.])
            center = np.column_stack([.20*np.cos(t*4), .15*np.sin(t*5), 3.+.12*np.sin(t*2)])
            expected = [[((fps+3)//4, 3*fps//2), (5*fps//2, 7*fps//2)],
                        [(fps, 9*fps//4), (3*fps, 15*fps//4)]]
            active = np.zeros((n, 2), bool)
            for side, sections in enumerate(expected):
                for a, b in sections:
                    active[a:b, side] = True
            left = np.interp(t, [.5, 1.5, 2., 2.5], [-.35, -.10, .10, .32])
            right = np.interp(t, [2.2, 2.8], [.25, -.2])
            hands = center[:, None] + axis[:, None]*np.column_stack([left, right])[..., None]
            hands += normal[:, None]*(~active[..., None])*.25
            track = dict(position=center, rotation=rot.as_quat(), valid=np.ones(n, bool), size=np.array([.04, 1., .04]))
            pixels = project(center[:, None]+axis[:, None]*np.array([-.5, .5])[None, :, None], k)
            span = pixels[:, 1]-pixels[:, 0]
            v = project(hands, k)-pixels[:, :1]
            u = (v*span[:, None]).sum(axis=2)/(span**2).sum(axis=1)[:, None]
            gaps = np.linalg.norm(v-u[..., None]*span[:, None], axis=2)
            obs = pixels, hands, u, gaps, np.ones((n, 2), bool)
            ranges = suggest_grips(obs, fps, (640, 480), track=track, intrinsic=k, camera=np.eye(4))
            self.assertEqual(ranges, expected, fps)
            fit = fit_grips(track, obs, ranges, k, np.eye(4), fps)
            np.testing.assert_allclose(fit['position'], center, atol=1e-7)
            np.testing.assert_allclose(Rotation.from_quat(fit['rotation']).apply([0., 1., 0.]), axis, atol=1e-7)

    def test_slide_after_changing_sides_does_not_close_the_hand_at_first_overlap(self):
        for fps in (15, 24, 30, 60, 120):
            n = fps*2
            t = np.arange(n)/fps
            pixels = np.tile([[[120., 150.], [520., 150.]]], (n, 1, 1))
            u = np.column_stack((np.interp(t, [0., .6, 1.1, 2.], [.8, .8, .2, .2]), np.full(n,.5)))
            hands = np.zeros((n, 2, 3))
            hands[:, :, 2] = 2.
            hands[:, :, 0] = u
            gap = np.zeros_like(u)
            gap[(t >= .69) & (t < .97),0] = 80.
            ranges = suggest_grips((pixels, hands, u, gap, np.ones_like(gap,bool)), fps, (640, 480))
            self.assertEqual(ranges[1], [(0,n)])
            self.assertEqual(len(ranges[0]), 2)
            # The first full inter-frame interval at rest ends one sample
            # after the first frame at the final position.
            stationary = int(np.ceil(1.1*fps))
            self.assertIn(ranges[0][1][0], (stationary, stationary+1))
            # A normal slide on the same side of the supporting hand should
            # resume as soon as the contact is detected.
            u[:,1] = hands[:,1,0] = .94
            same_side = suggest_grips((pixels, hands, u, gap, np.ones_like(gap,bool)), fps, (640,480))
            self.assertEqual(same_side[0][1][0], int(np.ceil(.97*fps)))

    def test_auto_depth_rejects_projection_only_and_bridges_short_dropout(self):
        track, obs, k, center, _ = self.two_hand_rod()
        track['position'] = center
        n = len(center)
        def detect():
            return suggest_grips(obs, 30., (640, 480), track=track, intrinsic=k)
        obs[4][24] = False
        self.assertEqual(detect(), [[(0, n)], [(0, n)]])
        obs[4][14:21, 0] = False
        self.assertEqual(detect(), [[(0, 14), (21, n)], [(0, n)]])
        obs[1][:, 1] *= 1.45  # Same image coordinates, wrong depth.
        self.assertEqual(detect(), [[(0, 14), (21, n)], []])

    def test_auto_open_palm_requires_confident_visible_fingers_near_the_contact(self):
        track, obs, k, center, _ = self.two_hand_rod()
        n = len(center)
        def detect(points):
            return suggest_grips(obs, 30., (640, 480), track=track, intrinsic=k, hand_keypoints=points)
        xy = project(obs[1], k)
        points = np.zeros((n, 2, 21, 3))
        points[..., 2] = .9
        points[:, :, 0, :2] = xy-[0., 10.]
        for finger in range(4):
            base = xy+[finger*4.-6., 10.]
            digit = points[:, :, 5+4*finger:9+4*finger, :2]
            digit[:] = base[:, :, None]+[[0, 0], [0, 6], [4, 5], [1, -1]]
            digit[15:32, 0] = base[15:32, 0, None]+[[0, 0], [0, 6], [0, 11], [0, 15]]
        self.assertEqual(detect(points), [[(0, 15), (32, n)], [(0, n)]])
        tiny = points.copy()
        tiny[..., :2] = xy[:, :, None]+.25*(tiny[..., :2]-xy[:, :, None])
        for bad in (points[:-1], points*[1., 1., .1], points+[100., 0., 0.], points*np.nan, tiny):
            self.assertEqual(detect(bad), [[(0, n)], [(0, n)]])

    def test_reject_unreliable_pair_and_honor_manual_single_override(self):
        track, obs, k, center, _ = self.two_hand_rod()
        n = len(center)
        obs[3][:, 1] = 1.
        auto = suggest_grips(obs, 30., (640, 480))
        self.assertEqual(auto, [[(0, n)], [(0, n)]])
        single = fit_grips(track, obs, [[(0, n)], []], k, np.eye(4), 30.)
        self.assertIs(fit_grips(track, obs, [[], []], k, np.eye(4), 30.), track)
        # The third case stays on the correct camera ray, but the implied
        # shaft would be much too foreshortened to match the outline.
        for bad in (obs[1][0, 0], [0., .3, 5.], obs[1][0, 1]*.70, [np.nan]*3):
            changed = tuple(a.copy() for a in obs)
            changed[1][:, 1] = bad
            pair = fit_grips(track, changed, [[(0, n)], [(0, n)]], k, np.eye(4), 30.)
            for key in ('position', 'rotation'):
                np.testing.assert_array_equal(pair[key], single[key])
        obs[0][:, 1] = obs[0][:, 0]
        self.assertIs(fit_grips(track, obs, [[(0, n)], [(0, n)]], k, np.eye(4), 30.), track)

    def test_moving_camera_scale_includes_rotation_and_translation(self):
        from mocap.object_camera_motion import camera_scale_sample, displacement_scale
        intrinsic = np.array([[320.,0.,128.], [0.,320.,128.], [0.,0.,1.]])
        points = np.column_stack((np.linspace(-1,1,30), np.sin(np.arange(30))*.3, np.linspace(3.,5.,30)))
        first = np.eye(4)
        last = np.eye(4)
        last[:3,:3] = Rotation.from_euler('y', .12).as_matrix()
        guess = np.array([.2,.01,.03])
        original_scale = 2.5
        a = project(points, intrinsic)
        b = project((points-guess*original_scale) @ last[:3,:3], intrinsic)
        sample = camera_scale_sample((a,b), points[:,2], first, last, guess, intrinsic)
        self.assertAlmostEqual(sample[3], original_scale)
        scale, fixed_error, moving_error = displacement_scale([sample]*8, intrinsic)
        self.assertAlmostEqual(scale, original_scale, delta=.07)
        self.assertLess(moving_error, fixed_error*.05)

    def test_moving_object_camera_is_saved_and_removed_with_its_track(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)/'project'
            staging = Path(folder)/'staging'
            staging.mkdir()
            np.savez_compressed(staging/'track.npz', **self.track)
            np.savez_compressed(staging/'masks.npz', packed=np.zeros((6, 1), np.uint8), shape=[1, 1])
            moving = np.tile(np.eye(4), (6,1,1))
            moving[:,0,3] = np.linspace(0.,-1.,6)
            np.savez_compressed(staging/'camera.npz', world_to_camera=moving, K=np.eye(3))
            row = commit_track(root, staging, {**self.row, 'camera_stamp':[1,2]})
            path = track_folder(root, row['id'])
            np.testing.assert_array_equal(load_object_camera(path,6)[0], moving)
            self.assertIsNone(remove_track(root, row['id']))
            self.assertFalse(path.exists())

    def test_box_size_prior_preserves_projection_and_ignores_clipped_masks(self):
        from mocap.object_camera_motion import stabilize_rigid_depth
        count = 18
        camera = np.tile(np.eye(4), (count,1,1))
        cursor = np.arange(count)
        position = np.column_stack((.1*np.linspace(4.,7.,count), np.zeros(count),np.linspace(4.,7.,count)))
        mask = np.zeros((80,80), dtype=bool)
        mask[25:55,25:55] = True
        clipped = np.roll(mask, -25, axis=0)
        before = position.copy()
        stabilize_rigid_depth(position, cursor >= 0, camera,
                              ((int(j), mask if j < 14 else clipped) for j in cursor), 0, 30)
        np.testing.assert_allclose(position[:14,0]/position[:14,2], .1)
        np.testing.assert_array_equal(position[14:], before[14:])
        self.assertLess(position[8,2]-4., .3)
