"""Verify additional FBX gait keys with a two-segment leg, without Blender."""
import unittest
from unittest.mock import patch

import numpy as np

from mocap.retarget import gait_export as gait, grip_subframes as sub


def _setup():
    names = ['Hips','LeftUpLeg','LeftLeg','LeftFoot']
    anchors = dict(names=names, roles={r:i for i,r in enumerate(names)},
                   parents=[-1,0,1,2], frames=2)
    pre = [np.eye(4)]*4
    phase = np.array([3., 25.])
    curves = {r:np.tile([0.,0.,0.,0.,0.,0.,1.,1.,1.],(2,1)) for r in names}
    curves['Hips'][:,1] = np.cos(np.radians(phase))
    for r, multiplier in zip(names[1:], (1.,-2.,1.)):
        curves[r][:,3] = multiplier*phase
    for r in names[2:]:
        curves[r][:,1] = -.5
    layer = dict(keys={'LeftFootIK':[[0,0.,0.,0.],[1,0.,0.,0.]]},
                 weight=1., mute=False, gaits=['run'])
    return anchors, dict(layers=[layer]), pre, curves


class GaitExportTests(unittest.TestCase):
    def test_midpoint_planted_while_pelvis_moves_and_grip_keys_survive(self):
        anchors, profile, pre, curves = _setup()
        original = {k:v.copy() for k,v in curves.items()}
        grip = {'RightHand':(np.array([.5]),np.array([[10.,0.,0.]]))}
        with patch.object(sub,'rest_transforms',return_value=pre), \
                patch.object(sub,'_euler',side_effect=lambda m,ref:m):
            refine = gait.prepare(None, anchors, profile, lambda x:grip.copy())
            keys = refine(curves)
        self.assertIs(keys.pop('RightHand'),grip['RightHand'])
        self.assertEqual(set(keys),{'LeftUpLeg','LeftLeg','LeftFoot'})
        corrected = {}
        for r,(times,rotations) in keys.items():
            self.assertTrue(np.all(np.diff(times)>0.))
            self.assertTrue(np.all((times>0.) & (times<1.)))
            corrected[anchors['roles'][r]] = rotations[times==.5]
        for r,values in curves.items():
            np.testing.assert_array_equal(values,original[r])
        pose = sub._kinematics(dict(enumerate(curves.values())),pre,list(range(4)),anchors['parents'])
        args = np.array([0]), np.array([.5])
        self.assertLess(pose(*args)[0][3][0,1,3],-.01)
        ankle = pose(*args,corrections=corrected)[0][3][0]
        np.testing.assert_allclose(ankle,np.eye(4),atol=1.e-9)

    def test_legacy_muted_free_or_airborne_segments_do_not_get_keys(self):
        anchors, profile, pre, curves = _setup()
        layer = profile['layers'][0]
        for flags in ({'gaits':[]},{'mute':True},{'weight':0.}):
            previous = object()
            self.assertIs(gait.prepare(None,anchors,dict(layers=[dict(layer,**flags)]),previous),previous)
        for edit in ([0,1,None],[1,2,[0.]*12]):
            profile['contacts'] = dict(edits={'LeftFoot':[edit]})
            self.assertFalse(gait._solve(anchors,profile,pre,curves))
        del profile['contacts']
        curves['Hips'][1,0] = .12
        self.assertFalse(gait._solve(anchors,profile,pre,curves))
        curves['Hips'][1,0] = 0.
        layer['keys']['LeftFootIK'] = [[0,0.,8.,0.],[1,0.,7.,0.]]
        self.assertFalse(gait._solve(anchors,profile,pre,curves))
