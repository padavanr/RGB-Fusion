"""A two-handed imported staff follows both palms in the original pose."""
import unittest
from unittest.mock import patch

import numpy as np

from mocap.retarget import animation_layers as layers, prop_custom, prop_motion as motion
if __package__:
    from .test_full_body_ik import _rig
else:
    from test_full_body_ik import _rig


class StaffTests(unittest.TestCase):
    def setUp(self):
        self.a = dict(_rig(),frames=40)
        custom = prop_custom.pack([[-.02,-.7,0.],[.02,-.7,0.],[.02,.7,0.],[-.02,.7,0.]],
                                  [[0,1,2],[0,2,3]],np.ones((4,3)))
        self.p = dict(kind='staff',custom=custom,motion='follow',diameter_mm=32.,
                      spacing_cm=25.,length_cm=140.,keys=[[0,'both_left']],
                      angles=[0.]*3,offset_cm=[0.]*3)
        self.pose = np.tile(np.eye(4),(len(self.a['names'])+1,1,1))
        self.middle = np.array([-.05,1.3,.25])
        source = motion._basic_hands(self.a,self.p)
        for j,h in enumerate(motion.HANDS):
            point = self.middle+np.array([.18 if not j else -.18,0.,0.])
            socket = source[h][0]
            row = self.pose[self.a['roles'][h]]
            row[:3,:3] = motion._grasp(self.p,j) @ socket[:3,:3].T
            row[:3,3] = point-row[:3,:3]@socket[:3,3]

    def probe(self,prop,i=0):
        return motion.constrain(self.pose,i,self.a,dict(prop=prop,layers=[]),{},probe=True)

    def frames(self):
        self.a['folder'] = 'synthetic'
        return patch('mocap.retarget.contact_lock.frames_for',
                     return_value=np.repeat(self.pose[None],self.a['frames'],axis=0))

    def bent_arms(self):
        from mocap.retarget.full_body_ik import solve
        # Pose the unedited source with real two-bone lengths. A diagonal
        # hold close to the right shoulder leaves little room for that wrist.
        span = np.array([.3,.2,-.8])
        span *= .17/np.linalg.norm(span)
        base = np.tile(np.eye(4),(len(self.a['names'])+1,1,1))
        targets = {}
        for j,h in enumerate(motion.HANDS):
            i = self.a['roles'][h]
            point = [0.,1.3,.3]+(1.-2.*j)*span
            targets[h] = point,(self.pose[i]@self.a['bind'][i])[:3,:3],1.
        self.pose = layers._pose(base,0,self.a,solve(base,self.a,targets))

    def seated(self,version):
        p = dict(self.p,grip_solver=version)
        after = layers.preview_frame(self.pose,20,self.a,dict(prop=p,layers=[]))
        m = motion.transform(after,20,self.a,p)
        bind,roles = self.a['bind'],self.a['roles']
        joints = after[:len(bind)] @ bind
        bends = []
        for j,h in enumerate(motion.HANDS):
            palm = after[roles[h]] @ motion._hands(self.a,p,0)[h][0]
            np.testing.assert_allclose(palm,m @ motion.socket_frame(p,j,0),atol=1.e-7)
            arm = joints[roles[h],:3,3]-joints[roles[h[:-4]+'ForeArm'],:3,3]
            bends.append(np.degrees(np.arccos(arm @ palm[:3,2]/np.linalg.norm(arm))))
        return m,max(bends)

    def test_shared_correction_relaxes_both_wrists_and_preserves_old_take(self):
        self.bent_arms()
        before = self.pose.copy()
        with self.frames():
            old,bend = self.seated(2)
            new,eased = self.seated(3)
            self.assertGreater(bend,80.)
            self.assertLess(eased,65.)
            self.assertGreaterEqual(new[:3,1] @ old[:3,1],np.cos(np.radians(18.))-1.e-8)
            self.assertLess(np.linalg.norm(new[:3,3]-old[:3,3]),.05)
            np.testing.assert_array_equal(self.seated(2)[0],old)
            np.testing.assert_array_equal(self.seated(3)[0],new)
        np.testing.assert_array_equal(before,self.pose)

    def test_shared_correction_fades_through_release_and_random_access(self):
        self.bent_arms()
        p = dict(self.p,grip_solver=3,keys=[[0,'both_left'],[12,'left'],[26,'both_left']])
        with self.frames():
            rows = [self.probe(p,i) for i in range(40)]
            self.assertLess(np.linalg.norm(np.diff([c for _,c in rows],axis=0),axis=1).max(),.02)
            for i in (0,26,13,39,12,17,25,11):
                rot,c = self.probe(p,i)
                np.testing.assert_allclose(rot,rows[0][0],atol=1.e-8)
                np.testing.assert_allclose(c,rows[i][1],atol=1.e-9)

    def test_straight_source_has_no_reliable_elbow_plane(self):
        self.pose[:] = np.eye(4)
        with self.frames():
            old,at = self.probe(dict(self.p,grip_solver=2))
            new,c = self.probe(dict(self.p,grip_solver=3))
            np.testing.assert_allclose(old,new,atol=1.e-9)
            np.testing.assert_allclose(at,c,atol=1.e-9)

    def test_imported_release_and_reseat_preserve_roll_and_contacts(self):
        p = dict(self.p,grip_solver=2,keys=[[0,'both_left'],[10,'left'],[21,'both_left']])
        before = self.pose.copy()
        with self.frames() as read:
            basis,_ = self.probe(p,0)
            np.testing.assert_allclose(basis[:,1],[1.,0.,0.],atol=1.e-9)
            for i in (38,0,20,11,22,10,15,2):
                rot,_ = self.probe(p,i)
                np.testing.assert_allclose(rot,basis,atol=1.e-9)
                end = layers.preview_frame(self.pose,i,self.a,dict(prop=p,layers=[]))
                staff = motion.transform(end,i,self.a,p)
                for j,h in enumerate(motion.HANDS):
                    if motion.timing(self.a,p,30.)[i,j]<1.:
                        continue
                    palm = end[self.a['roles'][h]] @ motion._hands(self.a,p,0)[h][0]
                    target = staff @ motion.socket_frame(p,j,0)
                    np.testing.assert_allclose(palm[:3,3],target[:3,3],atol=1.e-7)
            read.assert_called_once()
        np.testing.assert_array_equal(self.pose,before)

    def test_imported_static_pose_leader_swap_and_reversible_edits(self):
        p = dict(self.p,grip_solver=2,keys=[[0,'both_left'],[20,'both_right']])
        with self.frames():
            basis,_ = self.probe(p)
            for i in (0,22,18,39,20):
                rot,center = self.probe(p,i)
                np.testing.assert_allclose(rot,basis,atol=1.e-9)
                np.testing.assert_allclose(center,self.middle,atol=1.e-9)
            self.pose[self.a['roles']['LeftHand'],1,3] += .15
            rot,_ = self.probe(p,20)
            self.assertGreater(rot[1,1],.3)
            self.pose[self.a['roles']['LeftHand'],1,3] -= .15
            np.testing.assert_allclose(self.probe(p,20)[0],basis,atol=1.e-9)

    def test_imported_direct_exchange_and_collapsing_span(self):
        p = dict(self.p,grip_solver=2,keys=[[0,'left'],[19,'right']])
        with self.frames():
            basis,_ = self.probe(p,18)
            np.testing.assert_allclose(basis[:,1],[1.,0.,0.],atol=1.e-9)
            np.testing.assert_allclose(self.probe(p,19)[0],basis,atol=1.e-9)
            self.pose[self.a['roles']['LeftHand'],0,3] -= .36
            for dx in (-.001,.001,.001):
                self.pose[self.a['roles']['LeftHand'],0,3] += dx
                np.testing.assert_allclose(self.probe(p,19)[0],basis,atol=1.e-9)

    def test_single_hand_and_disabled_stabilization_keep_source_pose(self):
        with self.frames() as read:
            for base in (dict(self.p,keys=[[0,'right']]),dict(self.p,stabilize=False)):
                expected,at = self.probe(base)
                actual,c = self.probe(dict(base,grip_solver=2))
                np.testing.assert_allclose(actual,expected,atol=1.e-9)
                np.testing.assert_allclose(c,at,atol=1.e-9)
            read.assert_not_called()

    def test_swivel_relaxes_wrist_without_moving_the_contact(self):
        from mocap.retarget.full_body_ik import _limb
        shoulder = np.zeros(3)
        elbow = np.array([.18,-.2,0.])
        wrist = np.array([.36,0.,0.])
        target = np.array([.3,0.,0.])
        pole = np.array([0.,-1.,0.])
        forward = np.array([0.,0.,1.])
        cosines = []
        for grip in (None,(forward,0.),(forward,1.)):
            u,v = _limb(shoulder,elbow,wrist,target,pole,grip=grip)
            forearm = v @ (wrist-elbow)
            end = shoulder + u @ (elbow-shoulder) + forearm
            np.testing.assert_allclose(end,target,atol=1.e-9)
            cosines.append(forward @ forearm / np.linalg.norm(forearm))
        self.assertAlmostEqual(cosines[0],cosines[1])
        self.assertGreater(cosines[2],cosines[0])

    def test_strong_separation_releases_only_a_new_staff_import(self):
        from mocap.prop_autogrip import capture_grip
        self.a['frames'] = 90
        with self.frames() as read:
            i = self.a['roles']['LeftHand']
            read.return_value[22:32,i,0,3] += .4
            read.return_value[50:60,i,0,3] += .17  # ambiguous reach
            read.return_value[72:74,i,0,3] += .5   # detection spike
            keys = capture_grip(self.a,dict(self.p,grip_solver=2),30.)
            self.assertEqual(keys,[[0,'both_right'],[19,'right'],[32,'both_right']])
            for other in (self.p,dict(self.p,grip_solver=2,kind='hammer')):
                self.assertEqual(capture_grip(self.a,other,30.),[[0,'both_right']])

    def test_strong_separation_keeps_lead_and_requires_an_initial_hold(self):
        from mocap.retarget.staff_grip import exchanges
        for fps in (24.,30.,60.,120.):
            excess = np.zeros(int(2.*fps))
            start,end = round(.6*fps),round(.9*fps)
            excess[start:end] = .45
            args = (excess<.15,excess>.26,excess,fps)
            self.assertEqual(exchanges([[0,'left']],*args),[[0,'left']])
            keys = exchanges([[0,'both_left']],*args)
            self.assertEqual([k[1] for k in keys],['both_left','left','both_left'])
            self.assertEqual(keys[-1][0],end)
            self.assertAlmostEqual((start-keys[1][0])/fps,.12,delta=1./fps)

    def test_signed_axis_and_center_survive_leader_swap(self):
        for first,second,sign in [('left','right',1.),('right','left',-1.)]:
            p = dict(self.p,keys=[[0,'both_'+first],[20,'both_'+second]])
            for frame in (0,22,18,39,20):
                basis,center = self.probe(p,frame)
                np.testing.assert_allclose(basis[:,1],[sign,0.,0.],atol=1.e-9)
                np.testing.assert_allclose(center,self.middle,atol=1.e-9)

    def test_smooth_transfer_back_to_one_hand(self):
        p = dict(self.p,keys=[[0,'left'],[12,'both_left'],[23,'left']])
        rows = [self.probe(p,i)[0][:,1] for i in range(40)]
        angle = np.degrees(np.arctan2(np.array(rows)[:,0],np.array(rows)[:,1]))
        np.testing.assert_allclose(angle,90.*motion.timing(self.a,p,30.)[:,1],atol=1.e-7)
        self.assertLess(np.abs(np.diff(angle)).max(),20.)

    def test_keep_manual_rotation_and_limit_scope(self):
        basis,center = self.probe(self.p)
        edit = dict(angles=[20.,-5.,30.],offset_cm=[0.,-5.,1.])
        changed,c = self.probe(dict(self.p,angles=edit['angles'],grips={'left':edit}))
        np.testing.assert_allclose(changed,basis@motion._rotation(edit['angles']),atol=1.e-9)
        np.testing.assert_allclose(c,center,atol=1.e-9)
        builtin = self.p.copy()
        del builtin['custom']
        for p in (builtin, dict(self.p,kind='sword'),dict(self.p,track={})):
            np.testing.assert_allclose(self.probe(p)[0],np.eye(3),atol=1.e-9)

    def test_near_opposite_and_coincident_palms(self):
        bases = []
        for angle in np.deg2rad(np.arange(140.,221.,.5)):
            points = [np.array([np.sin(angle),np.cos(angle),0.]),np.zeros(3)]
            rotation,_ = motion._staff_axis(self.p,points,np.eye(3),self.middle,1.)
            np.testing.assert_allclose(rotation[:,1],points[0],atol=1.e-8)
            bases.append(rotation)
        self.assertLess(np.linalg.norm(np.diff(bases,axis=0),axis=(1,2)).max(),.3)
        for weight in (.5,1.):
            bases = []
            for x in (-1.e-4,0.,1.e-4):
                points = [np.array([x,-.3,0.]),np.zeros(3)]
                rotation,_ = motion._staff_axis(self.p,points,np.eye(3),self.middle,weight)
                bases.append(rotation)
                self.assertAlmostEqual(np.linalg.det(rotation),1.)
            np.testing.assert_allclose(bases[0],bases[-1],atol=.001)
        basis,c = motion._staff_axis(self.p,[self.middle]*2,np.eye(3),self.middle,1.)
        np.testing.assert_array_equal(basis,np.eye(3))
        np.testing.assert_array_equal(c,self.middle)
