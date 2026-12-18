import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from mocap import motion_library as library
from mocap.retarget import animation_layers as layers


class MotionLibraryTest(unittest.TestCase):
    def test_find_best_endpoint_pair(self):
        q = Rotation.from_euler('x',np.arange(12)*10.,degrees=True).as_quat()
        target = -q[[3,9]]
        score,a,b = library.match(dict(Hips=q),12,30,dict(Hips=target),.2)
        self.assertEqual((a,b),(3,9))
        self.assertLess(score,1e-4)

    def test_additive_arc_preserves_endpoints_and_prior_keys(self):
        keys = dict(Root=[[0,1,1,1],[9,4,9,5],[18,7,5,9]],LeftHandIK=[[0,0,0,0],[9,10,7,0],[18,0,0,0]],
                    Hips=[[0,0,0,0],[9,15,0,0],[18,0,0,0]])
        p = dict(version=1,layers=[dict(name='Source',keys=keys,mute=False,weight=.5),
                                   dict(name='Ignored',keys=keys,mute=True,weight=1.)])
        rows = library.channels(p,np.arange(19))
        layer = library.arc(rows,0,18,4,26,'Motion',.6)
        layers.validate(dict(version=1,layers=[layer]),38)
        for f in [0,4,26,37]:
            for role in keys:
                np.testing.assert_array_equal(layers.value(layer,role,f),0.)
        np.testing.assert_allclose(layers.value(layer,'Root',15),[0.,3.,0.])
        np.testing.assert_allclose(layers.value(layer,'Hips',15),[7.5,0.,0.])
        np.testing.assert_allclose(layers.value(layer,'LeftHandIK',15),[5.,3.5,0.])

    def test_shortest_arc_across_half_turn(self):
        q = Rotation.from_euler('y',[170.,180.,-170.],degrees=True).as_quat()
        self.assertFalse(library.arc(dict(Hips=q),0,2,0,4,'Motion',.6)['keys'])
        with self.assertRaises(ValueError):
            library.arc(dict(Hips=q),0,2,0,1,'Motion',.6)
