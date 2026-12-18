"""Physical dimensions and geometry-driven grip selection for imported props."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from mocap.retarget import bow, prop_custom, prop_mesh, prop_motion


def rings(profile, scale=1., reverse=False):
    mesh = prop_mesh._Mesh()
    mesh.part(profile,'Rubber')
    vertices,faces,colors = mesh.arrays()
    if reverse:
        vertices[:,[0,1]] *= -1.
    return prop_custom.pack(vertices*scale,faces,colors)


def trainer(length=.303417, scale=1.):
    return rings([(0.,.015),(.035,.015),(.09,.015),(.12,.015),
                  (.125,.016,.042),(.135,.016,.042),(.14,.006,.017),
                  (length-.02,.006,.014),(length,.004,.006)],scale)


def model(custom,kind=None):
    return dict(custom=custom,**prop_custom.suggest(custom,kind),motion='follow',
                keys=[[0,'right']],angles=[0.]*3,offset_cm=[0.]*3,surface_fit=True)


class PhysicalSizeTests(unittest.TestCase):
    def test_short_trainer_keeps_scale_grip_and_precision_after_reload(self):
        for units in (1.,100.,1000.):
            with self.subTest(units=units):
                prop = json.loads(json.dumps(model(trainer(scale=units))))
                prop_motion.validate(prop,1)
                self.assertEqual(prop['kind'],'sword')
                self.assertAlmostEqual(prop['length_cm'],30.3417,places=4)
                self.assertEqual(prop['spacing_cm'],10.)
                vertices = prop_mesh.geometry(prop)[0]
                self.assertAlmostEqual(np.ptp(vertices[:,1]),.303417,places=6)
                palm,diameter = prop_motion.grip_contact(prop,1,1)
                self.assertAlmostEqual(palm[1,3]-vertices[:,1].min(),.065,delta=.01)
                self.assertAlmostEqual(diameter,30.,delta=1.)

    def test_guard_height_and_a_single_spike_do_not_choose_the_blade_hand(self):
        from mocap.prop_autogrip import _blade_hand
        pos = np.zeros((90,2,3))
        pos[:,0,1] = .25
        pos[14,0,0] = 4.
        self.assertEqual(_blade_hand(pos,30.,1),1)
        pos[:,1,0] = .19*np.sin(np.arange(len(pos))*.47)
        self.assertEqual(_blade_hand(pos,30.,0),1)
        self.assertEqual(_blade_hand(pos[:,::-1],30.,1),0)
        self.assertEqual(_blade_hand(pos[:1],30.,0),0)

    def test_only_imported_models_allow_the_short_length(self):
        p = model(trainer())
        for length in (10.,16.,37.999,38.):
            prop_motion.validate(dict(p,length_cm=length),1)
        for bad in (dict(p,length_cm=9.999),dict(p,length_cm=300.01),
                    dict(p,spacing_cm=11.),dict(p,spacing_cm=9.9),
                    {k:v for k,v in p.items() if k!='custom'}):
            with self.assertRaises(ValueError):
                prop_motion.validate(bad,1)
        for length in (9.99,300.01):
            with self.assertRaises(ValueError):
                prop_custom.aligned(dict(p,length_cm=length))

    def test_foam_sleeve_at_either_end_grips_the_narrow_section(self):
        for reverse in (False,True):
            mesh = rings([(0.,.015),(.20,.015),(.24,.0215),(.96,.0215)],reverse=reverse)
            p = model(mesh)
            self.assertEqual((p['kind'],p['spacing_cm']),('sword',10.))
            self.assertAlmostEqual(p['diameter_mm'],30.,delta=.1)
            v = prop_custom.aligned(p)[0]
            for j in (0,1):
                palm,_ = prop_motion.grip_contact(p,j,1)
                self.assertTrue(.04 < palm[1,3]-v[:,1].min() < .16)
            self.assertAlmostEqual(np.ptp(v[v[:,1]<0.,0]),.03,places=5)
            self.assertEqual(model(mesh,'staff')['kind'],'staff')

    def test_ordinary_tapered_and_double_ended_poles_remain_staff(self):
        for profile in ([(0.,.015),(.96,.015)],
                        [(0.,.015),(.96,.0215)],
                        [(0.,.015),(.2,.015),(.25,.017),(.96,.017)],
                        [(0.,.0215),(.2,.0215),(.25,.015),(.71,.015),(.76,.0215),(.96,.0215)]):
            with self.subTest(profile=profile):
                self.assertEqual(model(rings(profile))['kind'],'staff')

    def test_scaled_edits_share_analysis_but_do_not_rescale_the_cached_vertices(self):
        custom = trainer(.31371)
        with patch.object(bow,'detect',wraps=bow.detect) as detect:
            p = model(custom)
            original = prop_custom.aligned(p)[0]
            for value in (25.,45.,67.):
                v = prop_custom.aligned(dict(p,length_cm=value))[0]
                self.assertAlmostEqual(np.ptp(v[:,1]),value*.01,places=6)
            np.testing.assert_array_equal(prop_custom.aligned(p)[0],original)
            self.assertEqual(detect.call_count,1)
