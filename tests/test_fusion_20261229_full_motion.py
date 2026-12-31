"""Full-motion acceptance tests; static hand channels aren't a hardware pass."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from mocap.full_motion_acceptance import (
    NAMES,PARENTS,validate_world_motion,validate_smplx,validate_smplh,validate_bvh,
    resolve_roles)
from mocap.retarget.easy import FINGERS


def articulated():
    n=7
    r=np.tile(np.eye(3),(n,52,1,1))
    for joint in range(52):
        r[:,joint]=Rotation.from_euler('y',np.arange(n)*(joint+1)*.025).as_matrix()
    return r


def world(local,parents=PARENTS):
    result=np.tile(np.eye(4),(len(local),local.shape[1],1,1))
    for j,p in enumerate(parents):
        result[:,j,:3,:3]=local[:,j] if p<0 else result[:,p,:3,:3]@local[:,j]
    return result


class FullMotionAcceptance(unittest.TestCase):
    def test_motion_not_merely_bone_or_channel_count(self):
        local=articulated()
        source=validate_world_motion(NAMES,PARENTS,world(local),30.,require_all_fingers_moving=True)
        self.assertEqual(source['moving_fingers'],30)
        self.assertEqual(source['mapped_bones'],52)
        self.assertAlmostEqual(source['duration_s'],.2)
        # A global body or wrist movement alone cannot pass as finger motion.
        bad=local.copy();bad[:,22:]=np.eye(3)
        self.assertEqual(validate_world_motion(NAMES,PARENTS,world(bad),30.)['moving_fingers'],0)
        with self.assertRaisesRegex(ValueError,'Animated finger tracks lost'):
            validate_world_motion(NAMES,PARENTS,world(bad),30.,source_motion=source)
        local[:,38]=local[0,38]
        with self.assertRaisesRegex(ValueError,'RightHandThumb2'):
            validate_world_motion(NAMES,PARENTS,world(local),30.,source_motion=source)

    def test_invalid_tree_timing_or_transform_cannot_pass(self):
        data=world(articulated())
        with self.assertRaises(ValueError):
            validate_world_motion(NAMES[:-1],PARENTS[:-1],data[:,:-1],30.)
        wrong=list(PARENTS);wrong[24]=20
        with self.assertRaises(ValueError):
            validate_world_motion(NAMES,wrong,data,30.)
        for kwargs in ({'expected_frames':8},{'expected_fps':24.}):
            with self.assertRaises(ValueError):
                validate_world_motion(NAMES,PARENTS,data,30.,**kwargs)
        for replacement in (np.nan,np.inf,-1.):
            broken=data.copy()
            if replacement==-1.:broken[3,45,:3,0]*=-1.
            else:broken[3,45,2,2]=replacement
            with self.assertRaises(ValueError):
                validate_world_motion(NAMES,PARENTS,broken,30.)
        broken=data.copy();broken[1,51,3,3]=0.
        with self.assertRaises(ValueError):
            validate_world_motion(NAMES,PARENTS,broken,30.)

    def test_smplx_full_pose_and_native_finger_order(self):
        n=7
        params=dict(body_pose=np.zeros((n,63)),global_orient=np.zeros((n,3)),
                    left_hand_pose=np.zeros((n,45)),right_hand_pose=np.zeros((n,45)),
                    transl=np.zeros((n,3)),betas=np.zeros((n,10)))
        # The last native chain begins with Thumb1, not Pinky1.
        params['left_hand_pose'][:,36]=np.arange(n)*.1
        report=validate_smplx(params,30.)
        self.assertEqual(report['moving_fingers'],1)
        self.assertGreater(report['finger_motion_deg']['LeftHandThumb1'],30.)
        self.assertEqual(report['finger_motion_deg']['LeftHandPinky1'],0.)
        with self.assertRaisesRegex(ValueError,'Animated finger tracks lost'):
            validate_smplx(params,30.,require_all_fingers_moving=True)
        params['right_hand_pose']=np.zeros((n,12))
        with self.assertRaisesRegex(ValueError,'right_hand_pose'):validate_smplx(params,30.)

    def test_smplh_6d_order_and_invalid_columns(self):
        n=7;local=articulated()
        source=dict(rot6d=local[None,:,:,:,:2].reshape(1,n,52,6),
                    trans=np.zeros((1,n,3)),shapes=np.zeros((1,1,16)))
        self.assertEqual(validate_smplh(source,30.,require_all_fingers_moving=True)['moving_fingers'],30)
        source['rot6d'][0,4,43]=0.
        with self.assertRaisesRegex(ValueError,'Degenerate'):
            validate_smplh(source,30.)
        source['rot6d'][0,4,43]=[1.,2.,0.,0.,0.,0.]
        with self.assertRaisesRegex(ValueError,'Collinear'):
            validate_smplh(source,30.)

    def test_bvh_roundtrip_keeps_all_fingers_duration_and_real_motion(self):
        from mocap.source_bvh import write_channels
        n=7;fps=29.97;local=articulated()
        roots=np.zeros((n,3));roots[:,0]=np.arange(n)*.1
        mapped=world(local);mapped[...,:3,3]=roots[:,None]
        source=validate_world_motion(NAMES,PARENTS,mapped,fps,require_all_fingers_moving=True)
        rest=np.zeros((52,3));ends=np.tile([0.,.05,0.],(52,1))
        for j,parent in enumerate(PARENTS):
            if parent>=0:rest[j]=rest[parent]+ends[j]
        orders=['ZYX' if j%2 else 'XYZ' for j in range(52)]
        angle=np.stack([Rotation.from_matrix(local[:,j]).as_euler(order,degrees=True)
                        for j,order in enumerate(orders)],axis=1)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'full.bvh'
            write_channels(path,NAMES,np.asarray(PARENTS),rest,ends,roots,angle,orders,fps)
            readback=validate_bvh(path,source_motion=source,require_all_fingers_moving=True)
            self.assertEqual(readback['moving_fingers'],30)
            self.assertAlmostEqual(readback['duration_s'],source['duration_s'],places=6)
            for role in FINGERS:
                self.assertAlmostEqual(readback['finger_motion_deg'][role],source['finger_motion_deg'][role],places=6)
            self.assertAlmostEqual(readback['root_translation_excursion'],.6)
            self.assertAlmostEqual(readback['root_path_length'],.6)
            write_channels(path,NAMES,np.asarray(PARENTS),rest,ends,np.zeros((n,3)),angle,orders,fps)
            with self.assertRaisesRegex(ValueError,'Moving root translation was lost'):
                validate_bvh(path,source_motion=source)
            angle[:,51]=angle[0,51]
            write_channels(path,NAMES,np.asarray(PARENTS),rest,ends,roots,angle,orders,fps)
            with self.assertRaisesRegex(ValueError,'RightHandPinky3'):
                validate_bvh(path,source_motion=source)

    def test_equivalent_euler_wrap_is_not_articulation(self):
        local=np.tile(np.eye(3),(2,52,1,1))
        local[:,22]=Rotation.from_euler('x',[180.,-180.],degrees=True).as_matrix()
        report=validate_world_motion(NAMES,PARENTS,world(local),30.)
        self.assertEqual(report['moving_fingers'],0)
        self.assertNotIn('LeftHandThumb1',report['identity_only_fingers'])

    def test_soma_maps_phalanges_not_metacarpals(self):
        from mocap.gemx_retarget import BODY
        names=list(BODY)
        for side in ('Left','Right'):
            for digit in ('Thumb','Index','Middle','Ring','Pinky'):
                for j in range(1,4 if digit=='Thumb' else 5):
                    names.append(f'{side}Hand{digit}{j}')
        resolved=resolve_roles(names,'soma')
        self.assertEqual(resolved['LeftHandIndex1'],'LeftHandIndex2')
        self.assertEqual(resolved['RightHandThumb3'],'RightHandThumb3')
        self.assertEqual(resolved['RightHandPinky3'],'RightHandPinky4')
