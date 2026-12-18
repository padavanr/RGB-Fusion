"""FBX export of the weapon, detached magazine and replacement magazine."""
import unittest
from unittest.mock import Mock, patch

import numpy as np

from mocap.retarget import animation_layers as layers
from mocap.retarget import fbx_check, grip_subframes, magazine, prop_export, prop_mesh, prop_motion
from mocap.retarget.grip_subframes import _matrix


class ReloadExportTests(unittest.TestCase):
    def setUp(self):
        self.item = dict(kind='rifle', length_cm=94., spacing_cm=28., diameter_mm=32.,
                         reload=dict(drop=1, pickup=2, insert=3, seat=4, release=5, hand=0))
        self.main = np.tile(np.eye(4),(6,1,1))
        self.old = self.main.copy()
        self.old[2:,1,3] = [-.1,-.28,-.61,-.94]
        self.new = self.main.copy()
        self.new[:4,0,3] = [.4,.4,.4,.12]
        self.anchors = dict(frames=6,_prop_output=self.main)

    def test_only_reload_adds_tracks_and_checks_duration(self):
        item = self.item.copy()
        item.pop('reload')
        with patch.object(magazine,'baked',return_value=(self.old,self.new)) as baked:
            tracks = prop_export.tracks(self.anchors,dict(prop=item))
            self.assertEqual(list(tracks),['RGB_Prop'])
            baked.assert_not_called()
            tracks = prop_export.tracks(self.anchors,dict(prop=self.item))
            self.assertEqual(list(tracks),['RGB_Prop','RGB_Magazine','RGB_Magazine_New'])
            self.assertIs(tracks['RGB_Magazine'], self.old)
            self.assertIs(tracks['RGB_Magazine_New'], self.new)
            baked.return_value = (self.old[:-1],self.new)
            with self.assertRaises(ValueError):
                prop_export.tracks(self.anchors,dict(prop=self.item))

    def test_both_mesh_modes_use_one_body_and_two_separate_magazines(self):
        motions = dict(RGB_Prop=self.main,RGB_Magazine=self.old,RGB_Magazine_New=self.new)
        arm = object()
        for joints in ((),tuple(motions)):
            with patch.object(prop_export,'_mesh') as build:
                parts = prop_export.add_meshes(arm,self.item,None,motions,joints)
            self.assertEqual(len(parts),3)
            body,old,new = [call.args for call in build.call_args_list]
            self.assertEqual(len(body[1][1])+len(old[1][1]),len(prop_mesh.geometry(self.item)[1]))
            self.assertIs(old[1],new[1])
            self.assertEqual(len({body[0],old[0],new[0]}),3)
            for args,(name,motion) in zip((body,old,new),motions.items()):
                self.assertIs(args[3],motion)
                self.assertEqual(args[-1],(arm,name) if joints else None)

    def test_extra_joints_and_object_keys_have_independent_times(self):
        curves = {k:np.zeros((6,9)) for k in ('weapon','old','new')}
        curves['old'][2:,4] = 62.
        curves['new'][4:,3] = -38.
        self.old[:,:3,:3] = _matrix(layers._rotation(curves['old'][:,3:6]))
        self.new[:,:3,:3] = _matrix(layers._rotation(curves['new'][:,3:6]))
        def grip(data):
            self.assertIs(data[None],curves['weapon'])
            return {None:(np.array([.25]),None),'RightHand':('unchanged',)}
        with patch('mocap.retarget.grip_subframes._euler',side_effect=lambda r,ref:ref):
            sample = prop_export.joint_sampler('weapon',self.main,grip,.01,
                                               [('old',self.old),('new',self.new)])
            result = sample(curves)
            np.testing.assert_array_equal(result['weapon'][0],[.25])
            self.assertEqual(result['RightHand'],('unchanged',))
            objects = prop_export.object_sampler(grip,3)(
                {None:curves['weapon'],1:curves['old'],2:curves['new']})
            for key,idx,interval in [('old',1,1),('new',2,3)]:
                for times in (result[key][0],objects[idx][0]):
                    self.assertIn(interval+.5,times)
                    self.assertTrue(np.all((times>interval)&(times<interval+1)))

    def test_readback_includes_each_unparented_object(self):
        objects = tuple(Mock(matrix_world=mat) for mat in (self.main[2],self.old[2],self.new[2]))
        sample = fbx_check._pose(Mock(),Mock(matrix_world=np.eye(4)),[],3.,objects)
        self.assertEqual(sample.shape,(3,3,4))
        np.testing.assert_allclose(sample[:,:,3],[[0.,0.,0.],[0.,-.1,0.],[.4,0.,0.]])

    def test_loading_wrist_follows_new_magazine_only_during_full_hold(self):
        item = dict(self.item,keys=[[0,'right']])
        names = [s+r for s in ('Left','Right') for r in ('Shoulder','Arm','ForeArm','Hand')]
        anchors = dict(self.anchors, folder=None, names=names, roles={n:i for i,n in enumerate(names)},
                       parents=[-1,0,1,2,-1,4,5,6], order=list(range(8)), _magazine_output=self.new)
        timing = prop_motion.timing(anchors,item,30.)
        with patch('mocap.retarget.grip_surface.prepare', return_value=None):
            baked = prop_export.contacts(anchors,dict(prop=item))
        # A magazine grasp is not a new rifle handoff in the editor.
        np.testing.assert_array_equal(timing[:,0],0.)
        np.testing.assert_array_equal(baked['_contacts']['magazine_hold']['LeftHand'],
                                      [False,False,True,True,True,False])
        rest = [[0.,0.,0.],[0.,.1,0.],[.3,0.,0.],[.24,.15,0.]]
        curves = {n:np.tile([*v,0.,0.,0.,1.,1.,1.],(6,1)) for n,v in zip(names,rest*2)}
        curves[None] = np.tile([0.,0.,0.,0.,0.,0.,1.,1.,1.],(6,1))
        with patch.object(grip_subframes,'_euler',side_effect=lambda r,ref:ref), \
                patch.object(grip_subframes,'_rigid_grip',wraps=grip_subframes._rigid_grip) as grip:
            keys = grip_subframes._solve(baked,{'edits':{}},[np.eye(4)]*8,curves)
        times = keys['LeftHand'][0]
        self.assertIn(2.5,times)
        self.assertIn(3.5,times)
        self.assertTrue(np.all((times>2.)&(times<4.)))
        np.testing.assert_array_equal(grip.call_args_list[0].args[2],self.new[2:4])
