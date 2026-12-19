"""Native props: use the existing skin palette and authored socket frames."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from mocap import prop_view
from mocap.retarget import easy, native_prop, prop_motion


class NativePropTests(unittest.TestCase):
    def setUp(self):
        socket = np.eye(4)
        socket[:3,3] = [.15,-.025,.30]
        self.anchors = dict(names=['LanternRoot'],bind=np.eye(4)[None],
                            native_prop=dict(index=0,name='LanternRoot',
                                             sockets={'RightHand':socket.tolist()}))
        self.item = native_prop.new_item(self.anchors)

    def test_map_is_optional_but_socket_must_be_on_the_prop_branch(self):
        parents = {'root':None,'wrist':'root','lantern':'wrist','grip':'lantern','finger':'wrist'}
        self.assertEqual(easy.validate_prop_mapping(parents,{}),{})
        mapped = dict(RightHand='wrist',PropRoot='lantern',PropGripRight='grip')
        self.assertEqual(easy.validate_prop_mapping(parents,mapped),dict(PropRoot='lantern',PropGripRight='grip'))
        for wrong in (dict(mapped,PropGripRight='finger'), dict(mapped,PropRoot='root'),
                      dict(mapped,PropGripLeft='unknown')):
            with self.assertRaises(ValueError):
                easy.validate_prop_mapping(parents,wrong)

    def test_saved_joint_socket_and_manual_offset(self):
        prop = json.loads(json.dumps(self.item))
        prop_motion.validate(prop,2)
        original = np.asarray(prop['joint_sockets']['RightHand'])
        np.testing.assert_array_equal(prop_motion.socket_frame(prop,1,1),original)
        correction = dict(angles=[0.,0.,12.],offset_cm=[2.,0.,0.])
        edited = dict(prop,grips={'right':correction})
        np.testing.assert_allclose(prop_motion.socket_frame(edited,1,1)[:3,3],original[:3,3]+[.02,0.,0.])
        with self.assertRaisesRegex(ValueError,'selected hand'):
            prop_motion.validate(dict(prop,keys=[[0,'both_right']]),2)
        with self.assertRaisesRegex(ValueError,'rigid local pose'):
            prop_motion.validate(dict(prop,joint_sockets={'RightHand':np.zeros((4,4)).tolist()}),2)

    def test_preview_poses_existing_skin_bone_without_drawing_another_mesh(self):
        desired = np.eye(4)
        desired[:3,:3] = prop_motion._rotation([25.,10.,70.])
        desired[:3,3] = [.4,1.3,-.25]
        bind = self.anchors['bind'][0]
        bind[:3,:3] *= .01
        bind[:3,3] = [.25,.7,.1]
        matrices = np.broadcast_to(np.eye(4),(2,4,4)).copy()
        with patch.object(prop_motion,'transform',return_value=desired.copy()):
            native_prop.preview(matrices,0,self.anchors,self.item)
            self.assertIsNone(prop_view.place(matrices,0,(self.anchors,self.item)))
            self.assertIsNone(prop_view.place(matrices,0,(self.anchors,self.item),controls=True)[0])
        placed = matrices[0] @ bind
        np.testing.assert_allclose(placed[:3,:3],desired[:3,:3]*.01)
        np.testing.assert_allclose(placed[:3,3],desired[:3,3])
        np.testing.assert_array_equal(matrices[1],np.eye(4))
