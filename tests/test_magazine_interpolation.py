"""Maya interpolates sibling curves independently, including while seated."""
import unittest
from unittest.mock import patch

import numpy as np

from mocap.retarget import animation_layers as layers, prop_export
from mocap.retarget.grip_subframes import _matrix


def _yaw(matrix,reference):
    # These synthetic curves only rotate around Y. No mathutils outside Blender.
    angles = np.zeros_like(reference)
    angles[:,1] = np.degrees(np.arctan2(matrix[:,0,2],matrix[:,2,2]))
    return angles


def _frames(values,units):
    result = np.tile(np.eye(4),(len(values),1,1))
    result[:,:3,3] = units*values[:,:3]
    result[:,:3,:3] = _matrix(layers._rotation(values[:,3:6]))
    return result


class MagazineInterpolationTests(unittest.TestCase):
    def setUp(self):
        body = np.zeros((5,9))
        body[:,:3] = np.arange(5)[:,None]*[.02,.04,-.03]
        body[:,4] = [-10.,9.,26.,41.,29.]
        self.offset = np.array([.008,-.064,.197])
        seated = body.copy()
        seated[:,:3] += _frames(body,1.)[:,:3,:3] @ self.offset
        seated[:,4] += 12.
        old,new = seated.copy(),seated.copy()
        # The free trajectory crosses the socket again. It remains free.
        old[2:4,1] -= [.08,.32]
        new[1:3,2] -= [.31,.20]
        self.body,self.old,self.new = body,old,new

    def check_seats(self,keys,frame,units,main=None):
        times,angles,position = keys
        self.assertTrue(np.all(np.diff(times)>0.))
        for t in (.25,.5,.75):
            i = np.flatnonzero(times==frame+t)[0]
            body = (1.-t)*self.body[frame]+t*self.body[frame+1]
            if main is not None:
                # The actual body may already have quaternion arc keys.
                times0,angles0,pos0 = main
                exists = np.flatnonzero(times0==frame+t)
                if len(exists):
                    body[:3] = pos0[exists[0]]*units
                    body[3:6] = angles0[exists[0]]
            rotated = _matrix(layers._rotation(body[None,3:6]))[0]
            np.testing.assert_allclose(position[i]*units,body[:3]+rotated @ self.offset,atol=1.e-10)
            self.assertAlmostEqual(angles[i,1],body[4]+12.,places=7)

    def test_joints_retain_free_samples_and_work_without_a_spare(self):
        for units in (1.,.01):
            for spare in (False,True):
                curves = dict(RGB_Prop=self.body.copy(),RGB_Magazine=self.old.copy())
                if spare:
                    curves['RGB_Magazine_New'] = self.new.copy()
                for values in curves.values():
                    values[:,:3] /= units
                parts = [(k,_frames(v,units)) for k,v in curves.items() if k!='RGB_Prop']
                with patch('mocap.retarget.grip_subframes._euler',side_effect=_yaw):
                    sample = prop_export.joint_sampler('RGB_Prop',_frames(self.body,1.),None,units,parts)
                    actual = sample(curves)
                    with patch.object(prop_export,'_seat_keys'):
                        baseline = sample(curves)
                self.assertEqual('RGB_Magazine_New' in actual,spare)
                for k,_ in parts:
                    old = k=='RGB_Magazine'
                    self.check_seats(actual[k],0 if old else 3,units,actual.get('RGB_Prop'))
                    def free(keys):
                        mask = keys[0]>1. if old else keys[0]<3.
                        return [x[mask] for x in keys]
                    for x,y in zip(free(actual[k]),free(baseline[k])):
                        np.testing.assert_array_equal(x,y)

    def test_mesh_only_follows_refined_body_without_altering_other_intervals(self):
        custom = np.array([.37])
        angles = np.array([[0.,7.,0.]])
        curves = {None:self.body,1:self.old,2:self.new}
        sample = prop_export.object_sampler(lambda c:{None:(custom,angles)},3)
        with patch('mocap.retarget.grip_subframes._euler',side_effect=_yaw):
            result = sample(curves)
        np.testing.assert_array_equal(result[None][0],custom)
        np.testing.assert_array_equal(result[None][1],angles)
        times,turn,p = result[1]
        k = np.flatnonzero(times==custom[0])[0]
        expected = self.body[1,:3]*custom[0]+_matrix(layers._rotation(angles))[0] @ self.offset
        np.testing.assert_allclose(p[k],expected,atol=1.e-10)
        self.assertAlmostEqual(turn[k,1],19.)
        self.assertNotIn(custom[0],result[2][0])
        self.check_seats(result[2],3,1.)
        for index,frame in ((1,1),(2,2)):
            times,_,p = result[index]
            i = np.flatnonzero(times==frame+.5)[0]
            np.testing.assert_allclose(p[i],curves[index][frame:frame+2,:3].mean(0))
