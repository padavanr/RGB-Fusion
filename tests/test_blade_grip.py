import unittest
from unittest.mock import patch

import numpy as np

from mocap.retarget import blade_grip, prop_motion as motion


class BladeGripTests(unittest.TestCase):
    def test_across_body_guard_does_not_imply_reverse(self):
        tile = lambda point: np.tile(point,(12,1))
        h = tile([0.,1.4,.4])
        joints = tile([0.,1.6,0.]),tile([0.,1.,0.]),h,tile([0.,1.1,.4])
        transverse = tile([.9,0.,-.4])
        self.assertTrue(blade_grip._reverse(h,transverse,*joints,2))
        self.assertFalse(blade_grip._reverse(h,transverse,*joints,3))
        self.assertTrue(blade_grip._reverse(h,tile([0.,0.,-1.]),*joints,3))

    def test_vote_is_body_relative_and_resists_an_occluded_wrist(self):
        axes = np.tile([0.,0.,-1.], (24,1))
        axes[4:7] *= -1
        point = lambda p: np.tile(p, (len(axes),1))
        neck,hips = point([0,1.6,0]),point([0,1.,0])
        hand,elbow = point([0,1.45,.4]),point([0,1.2,.36])
        for angle in [0.,1.3,3.14]:
            rot = motion._turn(np.array([.1,angle,.2]))
            move = lambda p: p@rot+[17.,2.,-3.]
            args = [move(p) for p in (neck,hips,hand,elbow)]
            self.assertTrue(blade_grip._reverse(move(hand),axes@rot,*args))
            self.assertFalse(blade_grip._reverse(move(hand),-axes@rot,*args))
            self.assertFalse(blade_grip._reverse(move(hand),point([1,0,0])@rot,*args))

    def test_flip_keeps_the_palm_pose_and_socket(self):
        for lead in (0,1):
            prop = dict(kind='sword',keys=[[0,('left','right')[lead]]],spacing_cm=10.,diameter_mm=30.)
            palm = motion._rotation([20.,50.,-31.])
            axes = []
            for reverse in (False,True):
                p = dict(prop,reverse_grip=reverse)
                base = palm @ motion._grasp(p,lead).T
                socket = motion.socket_frame(p,lead,lead)
                center = -base[:,1]*motion._slot(p,lead)
                np.testing.assert_allclose(base@socket[:3,:3],palm,atol=1.e-7)
                np.testing.assert_allclose(center+base@socket[:3,3],0.,atol=1.e-7)
                self.assertAlmostEqual(np.linalg.det(base),1.)
                axes.append(base[:,1])
            np.testing.assert_allclose(axes[0],-axes[1])

    def test_only_short_custom_blades_expose_reverse(self):
        p = dict(kind='sword',custom={},length_cm=25.,motion='follow')
        self.assertTrue(blade_grip.short_blade(p))
        for patch in (dict(kind='staff'),dict(length_cm=120.),dict(motion='video')):
            self.assertFalse(blade_grip.short_blade(dict(p,**patch)))


class BladeAimTests(unittest.TestCase):
    def setUp(self):
        names = ('Neck','Hips','LeftHand','RightHand','LeftForeArm','RightForeArm')
        self.anchors = dict(folder='sample',roles={s:i for i,s in enumerate(names)},
                            bind=np.tile(np.eye(4),(len(names),1,1)))
        self.frames = np.tile(self.anchors['bind'],(19,1,1,1))
        self.frames[:,:,:3,3] = [[0,1.6,0],[0,1.,0],[.2,1.1,.3],[-.2,1.1,.3],
                                  [.2,1.4,.3],[-.2,1.4,.3]]
        self.frames[:,2:4,:3,:3] = motion._turn(np.array([np.pi/2,0.,0.]))
        socket = np.eye(4)
        socket[:3,3] = [.02,0.,.08]
        self.source = {h:(socket,{}) for h in motion.HANDS}
        self.prop = dict(kind='sword',length_cm=25.,custom={},motion='follow',
                         diameter_mm=32.,spacing_cm=10.,keys=[[0,'right']],grip_solver=3)
        refs = patch('mocap.retarget.contact_lock.frames_for',return_value=self.frames)
        self.refs = refs.start()
        self.addCleanup(refs.stop)

    def solve(self,frame,lead=1,edit=None,**changes):
        prop = dict(self.prop,**changes)
        hand = motion.HANDS[lead]
        wrist = self.frames[frame,self.anchors['roles'][hand]]
        if edit is not None:
            wrist = edit@wrist
        palm = wrist@self.source[hand][0]
        basis = palm[:3,:3]@motion._grasp(prop,lead).T
        origin = palm[:3,3]-basis[:,1]*motion._slot(prop,lead)
        result,center = blade_grip.aim(self.anchors,prop,frame,25.,self.source,basis,
                                       origin,[1.-lead,float(lead)],lead)
        # Reconstruct the wrist from the final contact, as in the actual IK.
        hold = result@motion._grasp(prop,lead)
        position = center+result[:,1]*motion._slot(prop,lead)-hold@self.source[hand][0][:3,3]
        np.testing.assert_allclose(position,wrist[:3,3],atol=1.e-9)
        self.assertAlmostEqual(np.linalg.det(result),1.)
        return result

    def test_low_hand_tilts_down_and_manual_flip_preserves_wrist(self):
        for side,hand in enumerate(('left','right')):
            self.prop['keys'] = [[0,hand]]
            direct = self.solve(8,side)
            flipped = self.solve(8,side,reverse_grip=True)
            self.assertLess(direct[1,1],-.3)
            self.assertGreater(direct[1,1],-.65)
            np.testing.assert_allclose(direct[:,1],-flipped[:,1])
            np.testing.assert_allclose(direct@motion._grasp(self.prop,side),
                flipped@motion._grasp(dict(self.prop,reverse_grip=True),side))

    def test_spike_scrub_and_live_edit_preserve_the_same_motion(self):
        self.frames[9,3,:3,:3] = motion._turn(np.array([np.pi,0.,0.]))@self.frames[9,3,:3,:3]
        expected = self.solve(18)
        for at in (9,0,13,9,8,7,10):
            np.testing.assert_allclose(self.solve(at),expected,atol=1.e-9)
        edit = np.eye(4)
        edit[:3,:3] = motion._turn(np.array([.1,-.4,.5]))
        edit[:3,3] = [3.,2.,-7.]
        np.testing.assert_allclose(self.solve(9,edit=edit),edit[:3,:3]@expected,atol=1.e-9)
        self.refs.assert_called_once()

    def test_handoff_and_drop_cut_off_inactive_samples(self):
        self.frames[5:,3,:3,:3] = motion._turn(np.array([-np.pi/2,0.,0.]))
        with patch.object(motion,'_basic_hands',return_value=self.source):
            self.assertTrue(blade_grip.reverse_grip(self.anchors,self.prop))
            self.assertAlmostEqual(self.solve(3)[1,1],0.)
            for patch_ in (dict(keys=[[0,'right'],[5,'left']]),dict(drop_frame=4)):
                prop = dict(self.prop,**patch_)
                self.assertFalse(blade_grip.reverse_grip(self.anchors,prop))
                self.assertLess(self.solve(4,**patch_)[1,1],-.3)
                self.assertTrue(blade_grip.reverse_grip(self.anchors,dict(prop,grip_solver=2)))

    def test_direct_control_old_solver_and_no_folder_skip_reference(self):
        for prop,weights in ((dict(self.prop,stabilize=False),(0.,1.)),
                             (dict(self.prop,grip_solver=2),(0.,1.)),(self.prop,(1.,1.))):
            basis,center = np.eye(3),np.zeros(3)
            r,t = blade_grip.aim(self.anchors,prop,4,30.,self.source,basis,center,weights,1)
            self.assertIs(r,basis)
            self.assertIs(t,center)
        self.anchors.pop('folder')
        self.assertFalse(blade_grip.reverse_grip(self.anchors,self.prop))
        self.assertAlmostEqual(self.solve(4)[1,1],0.)
        self.refs.assert_not_called()
