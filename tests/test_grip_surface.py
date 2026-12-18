"""Hand contact at the finite, moving cylinder exported with the take."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from mocap import handle_grip
from mocap.object_tracks import identity_offset
from mocap.retarget import contact_lock, rod_bake
from mocap.retarget.grip_surface import separation


class HandContactTest(unittest.TestCase):
    def test_triangle_crossing_axis_with_all_vertices_outside(self):
        shaft = np.array([0., 0., 0., 0., 1., 0., .6])
        points = np.array([[-.06, 0., -.04], [.06, -.06, -.04], [.0, .05, .06]])
        self.assertTrue((np.linalg.norm(points[:, [0,2]], axis=1) > .016).all())
        shift = separation(points, shaft, .016)
        self.assertIsNotNone(shift)
        self.assertIsNone(separation(points+shift, shaft, .016))
        self.assertIsNone(separation(points+[.1, 0., 0.], shaft, .016))
        self.assertIsNone(separation(points+[0., .4, 0.], shaft, .016))
        for sign in (-1, 1):
            points[:, 1] = sign*.299
            shift = separation(points, shaft, .016)
            np.testing.assert_allclose(shift, [0., sign*.00145, 0.], atol=1e-8)
            self.assertIsNone(separation(points+shift, shaft, .016))

    def test_manual_free_and_pin_suspend_the_grasp_only_in_their_intervals(self):
        config = contact_lock.settings(30.)
        locked = np.array([0., .25, 1., 1., .25, 0.])
        anchors = dict(_contacts=dict(clearance={'RightHand':True}, grip={'RightHand':(None,None,locked)}))
        with patch.object(contact_lock, 'plan'):
            for action in ('free','pin'):
                contact_lock.override(config, 'RightHand', 2, 4, action, np.eye(4))
                self.assertEqual([contact_lock.grip_fingers('RightHandIndex1', i, anchors, config)
                                  for i in range(6)], [False, True, False, False, True, False])
            for role in ('RightHand', 'LeftHandIndex1', 'Spine1'):
                self.assertFalse(contact_lock.grip_fingers(role, 1, anchors, config))
            config['grip'] = False
            self.assertFalse(contact_lock.grip_fingers('RightHandThumb2', 1, anchors, config))

    def test_bake_mixed_fps_offset_and_unobserved_hands(self):
        offset = identity_offset()
        offset.update(position=[0., .1, 0.], scale=[1., .5, 1.],
                      rotation=Rotation.from_euler('z', 90., degrees=True).as_quat().tolist())
        row = dict(id='test', fps=24., start=1., offset=offset)
        track = dict(position=np.array([[0., 0., 3.], [1., 0., 3.], [2., 0., 3.]]),
                     rotation=np.tile([0.,0.,0.,1.], (3,1)), valid=[True,False,True],
                     size=np.array([.032, 1.2, .032]))
        alignment = np.eye(4)
        alignment[:3,:3] = Rotation.from_euler('y', 90., degrees=True).as_matrix()
        alignment[:3,3] = [1., 2., 0.]
        control = handle_grip.control(row, track, 1, [[(0, 3)], []])
        control['trajectory'] = handle_grip.snapshot(track, np.full((3,2,3), np.nan), alignment)
        take = json.loads(json.dumps(dict(start=1.-1./48, rod=control), allow_nan=False))
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self.assertIsNone(rod_bake.load_shaft(folder, 8))
            np.save(folder/rod_bake.FILE, np.ones((8,2,7)))
            handle_grip.bake_shaft(folder, take, dict(fps=48., frames=8))
            shaft = np.array(rod_bake.load_shaft(folder, 8))
            np.testing.assert_array_equal(shaft[[0,3,4,7]], np.zeros((4,7)))
            for f, x in [(1,0.), (2,0.), (5,2.), (6,2.)]:
                np.testing.assert_allclose(shaft[f], [4.,2.1,-x,0.,0.,1.,.6], atol=1e-6)
            for column, value in [(0, np.nan), (5, 2.), (6, -1.)]:
                bad = shaft.copy()
                bad[1, column] = value
                np.save(folder/rod_bake.SHAFT, bad)
                with self.assertRaises(ValueError):
                    rod_bake.load_shaft(folder, 8)
            control['trajectory']['position'].pop()
            with self.assertRaises(ValueError):
                handle_grip.bake_shaft(folder, dict(start=1., rod=control), dict(fps=48., frames=8))
