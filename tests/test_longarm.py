"""Paired lower components must work regardless of density, units or file names."""
import unittest

import numpy as np

from mocap.retarget import magazine, prop_custom, prop_longarm, prop_mesh, prop_motion


def box(center, span):
    v=np.array([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])*np.asarray(span)*.5+center
    f=np.array([[0,1,3],[0,3,2],[4,6,7],[4,7,5],[0,4,5],[0,5,1],
                [2,3,7],[2,7,6],[0,2,6],[0,6,4],[1,5,7],[1,7,3]])
    return v, f


def fixture(mag=True):
    parts=[box([0.,.084,-.195],[.05,.13,.255]), box([0.,.100,.280],[.038,.038,.752]),
           box([0.,-.013,0.],[.033,.141,.048]), box([0.,.075,.325],[.046,.058,.176])]
    if mag:
        parts.extend([box([0.,-.084,.158],[.04,.224,.098]),
                      box([0.,-.200,.165],[.05,.02,.106]),
                      box([-.020,-.056,.158],[.004,.145,.076])])
    return np.vstack([v for v,f in parts]), np.vstack([f+i*8 for i,(v,f) in enumerate(parts)])


class LongarmTest(unittest.TestCase):
    def test_sparse_receiver_and_extended_floor_plate(self):
        v,f = fixture()
        for angle,scale in [(0.,1.), (37.,100.), (90.,1000.), (180.,1.)]:
            with self.subTest(angle=angle, scale=scale):
                m = prop_motion._rotation([0.,angle,0.])
                points = (v @ m.T+[.05,.022,-.36])*scale
                data = prop_custom.pack(points,f,np.ones_like(points))
                opts = prop_custom.suggest(data)
                self.assertEqual(opts['kind'],'rifle')
                self.assertAlmostEqual(opts['length_cm'],97.85,delta=.03)
                self.assertAlmostEqual(opts['diameter_mm'],33.,delta=.15)
                prop = dict(custom=data,keys=[[0,'both_right']],surface_fit=True,**opts)
                q,tri,_ = prop_mesh.geometry(prop)
                self.assertTrue(magazine.available(prop))
                mask,local = magazine._split(q,tri,False)
                # Body, rear handle and fore-end stay put. Core, toe and
                # narrow side plate move together, down to the last face.
                np.testing.assert_array_equal(mask,np.arange(len(f))>=48)
                mv,mf,_ = magazine.geometry(prop)
                np.testing.assert_allclose((mv @ local[:3,:3].T+local[:3,3])[mf],
                                           q[tri[mask]],atol=1.e-6)
                for lead in (0,1):
                    main,_ = prop_motion.grip_contact(prop,lead,lead)
                    support,_ = prop_motion.grip_contact(prop,1-lead,lead)
                    np.testing.assert_allclose(main[:3,1],[0.,1.,0.],atol=.01)
                    np.testing.assert_allclose(support[:3,1],[0.,0.,1.],atol=.01)
                    self.assertLess(abs(main[2,3]),.005)
                    self.assertGreater(support[2,3],.28)
                    self.assertGreater(support[1,3],.06)

    def test_lower_plate_must_not_steal_a_hand_even_with_short_spacing(self):
        v,f = fixture()
        # A decorative horizontal foot wider than a main handhold.
        v[40:48,1] = -.186 + (v[40:48,1]+.200)*2.
        data = prop_custom.pack(v,f,np.ones_like(v))
        prop = dict(custom=data,keys=[[0,'both_right']],surface_fit=True,**prop_custom.suggest(data))
        prop['spacing_cm'] = 22.
        self.assertTrue(magazine.available(prop))
        front,_ = prop_motion.grip_contact(prop,0,1)
        self.assertGreater(front[1,3],.05)
        self.assertGreater(front[2,3],.26)

    def test_no_pair_and_no_stock_do_not_override_the_general_classifier(self):
        v,f = fixture(False)
        self.assertIsNone(prop_longarm.detect(v,f))
        v,f = fixture()
        self.assertIsNone(prop_longarm.detect(v))
        self.assertIsNone(prop_longarm.detect(v,f[:2]))
        # Neither an object without a rear grip nor two protrusions
        # under an otherwise featureless bar establish this category.
        self.assertIsNone(prop_longarm.detect(v,np.delete(f,np.s_[24:36],axis=0)))
        v[:8,1] = .10 + (v[:8,1]-.084)*.25
        self.assertIsNone(prop_longarm.detect(v,f))

    def test_topology_welds_attribute_seams_and_ignores_face_order(self):
        v,f = fixture()
        order = np.random.default_rng(42).permutation(len(f))
        split = v[f[order]].reshape(-1,3)
        tris = np.arange(len(split)).reshape(-1,3)
        p,length,center,_ = prop_longarm.detect(split,tris)
        self.assertGreater(length,.9)
        selected,_ = magazine._split(p-center,tris,False)
        np.testing.assert_array_equal(selected,order>=48)
