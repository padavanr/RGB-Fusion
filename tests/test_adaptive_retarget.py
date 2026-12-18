"""Free-arm retargeting on a rig with different proportions and contact states."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from mocap.retarget import adaptive_retarget as arms
from mocap.retarget.mapping import PARENTS


def rig(width, upper, lower, count=90):
    rest = np.zeros((22,3))
    for j, sign in ((16,1.),(17,-1.)):
        rest[j] = [sign*width,1.48,0.]
        rest[j+2] = rest[j]+[0.,-upper,0.]
        rest[j+4] = rest[j+2]+[0.,0.,lower]
    points = np.broadcast_to(rest,(count,22,3)).copy()
    world = np.tile(np.eye(3),(count,22,1,1))
    world[:,20] = Rotation.from_euler('y',np.arange(count),degrees=True).as_matrix()
    return dict(points=points,rest=rest,world=world,local=world.copy())


class AdaptiveRetargetTests(unittest.TestCase):
    def setUp(self):
        self.src = rig(.20,.24,.26)
        self.body = rig(.19,.26,.24)
        self.locked = np.zeros((90,2),bool)

    def test_improves_both_landmarks_without_changing_limb_lengths_or_wrist_rotation(self):
        initial = deepcopy(self.body)
        self.locked[:,1] = True
        out,info = arms.refine(self.src,self.body,self.locked,30.)
        self.assertTrue(info['applied'])
        self.assertEqual(info['sides']['Right']['reason'],'protected')
        left = info['sides']['Left']
        for key in ('elbow_rms_mm','wrist_rms_mm','elbow_p95_mm','wrist_p95_mm'):
            self.assertLess(left['after'][key],left['before'][key])
        for k in initial:
            np.testing.assert_array_equal(initial[k],self.body[k])
        for j in (16,18,20):
            parent = PARENTS[j]
            np.testing.assert_allclose(out['world'][:,parent] @ out['local'][:,j],
                                       out['world'][:,j],atol=1.e-12)
            actual = out['points'][:,j]-out['points'][:,parent]
            expected = out['world'][:,parent] @ (out['rest'][j]-out['rest'][parent])
            np.testing.assert_allclose(actual,expected,atol=1.e-12)
        np.testing.assert_array_equal(out['world'][:,20:],initial['world'][:,20:])
        np.testing.assert_array_equal(out['points'][:,:18],initial['points'][:,:18])

    def test_aligned_proportions_and_placement_do_not_trigger_edits(self):
        source = rig(.19,.21,.29)
        transform = np.eye(4)
        transform[:3,:3] = Rotation.from_euler('y',45.,degrees=True).as_matrix()
        source['points'] = source['points'] @ transform[:3,:3].T+[3.,0.,1.]
        source['contact_world'] = transform
        out,info = arms.refine(source,self.body,self.locked,30.)
        self.assertIs(out,self.body)
        self.assertFalse(info['applied'])
        self.assertEqual(info['sides']['Left']['reason'],'already_aligned')

    def test_rod_and_planned_contact_keep_the_original_staging_file(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            path = folder/'motion-mixamo-stance.npz'
            active = np.zeros((90,4),bool)
            active[:,3] = True
            np.savez(path,**self.body)
            np.savez(folder/'motion-source.npz',**self.src)
            np.savez(folder/'motion-source-contacts.npz',active=np.zeros_like(active))
            np.savez(folder/'motion-mixamo-contact-plan.npz',active=active)
            old = path.read_bytes()
            take = dict(start=0.,rod=dict(start=0.,frames=90,fps=30.,ranges=[[[0,90]],[]]))
            info = arms.adapt(folder,take,dict(fps=30.,frames=90))
            self.assertFalse(info['applied'])
            self.assertEqual(path.read_bytes(),old)

    def test_rejects_jitter_even_if_the_candidate_is_closer(self):
        x = self.body['points'][:,[18,20]]
        y = x.copy()
        y[::2,:,0] += .00001
        self.assertFalse(arms._smooth_enough(x,y,30.))
