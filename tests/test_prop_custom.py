"""Pathless static model data, rough initial fitting and preview transform parity."""
import base64
import json
import unittest
from unittest.mock import patch
import zlib

import numpy as np

from mocap import prop_view
from mocap.retarget import prop_custom as custom, prop_mesh, prop_export, prop_motion


class CustomPropTests(unittest.TestCase):
    def setUp(self):
        self.v = np.array([[-.02,0.,0.],[.02,0.,0.],[.02,1.2,0.],[-.02,1.2,0.]])
        self.f = np.array([[0,1,2],[0,2,3]])
        self.c = np.array([[.25,.25,.5],[1.,0.,0.],[0.,.5,.9],[.3,.7,.2]])
        self.data = custom.pack(self.v,self.f,self.c)
        self.prop = dict(custom=self.data,kind='staff',diameter_mm=40.,spacing_cm=20.,length_cm=120.)

    def test_roundtrip_in_json_and_centering(self):
        restored = json.loads(json.dumps(self.prop))
        self.assertTrue(custom.validate(restored['custom']))
        self.assertEqual(set(self.data),{'version','vertices','triangles','data'})
        v,f,c = custom.aligned(restored)
        self.assertEqual(v.dtype,np.float32)
        self.assertEqual(f.dtype,np.uint32)
        np.testing.assert_array_equal(f,self.f)
        np.testing.assert_array_equal(c,self.c.astype(np.float32))
        np.testing.assert_allclose(v,self.v-[0.,.6,0.],atol=1.e-6)
        c[:] = 1.
        np.testing.assert_array_equal(custom.aligned(restored)[2],self.c.astype(np.float32))

    def test_size_indices_colors_and_finiteness(self):
        for v,f,c in [(self.v,self.f-1,self.c),(self.v,self.f+1,self.c),
                      (self.v,self.f.astype(float),self.c),(self.v,self.f,self.c[:-1]),
                      (self.v,self.f,self.c-.1),(self.v,self.f,self.c+.1),
                      (self.v*np.nan,self.f,self.c),(self.v,self.f,self.c*np.nan),
                      (self.v*0.,self.f,self.c),(self.v,np.tile(self.f,(45_001,1)),self.c),
                      (np.zeros((60_001,3)),self.f,np.zeros((60_001,3)))]:
            with self.assertRaises(ValueError):
                custom.pack(v,f,c)

    def test_rejects_malformed_and_oversized_compressed_data(self):
        def damaged(blob):
            return dict(self.data,data=base64.b64encode(blob).decode('ascii'))

        compressed = base64.b64decode(self.data['data'])
        raw = zlib.decompress(compressed)
        for obj in [None,dict(self.data,path='file.obj'),dict(self.data,version=True),
                    dict(self.data,vertices=60_001),dict(self.data,triangles=90_001),
                    dict(self.data,data='x'*3_000_001),dict(self.data,data='!'+self.data['data']),
                    damaged(compressed[:-1]),damaged(compressed+compressed),
                    damaged(zlib.compress(bytes(2_000_000))),
                    damaged(zlib.compress(raw[:48]+b'\xff\xff'+raw[50:])),
                    damaged(zlib.compress(np.float32(np.nan).tobytes()+raw[4:]))]:
            with self.assertRaises(ValueError):
                custom.validate(obj)

    def test_preset_estimation_across_units_and_axes(self):
        for kind,length,spacing in [('sword',120.,16.),('pistol',22.,0.),('rifle',96.,26.),
                                    ('torch',66.,14.),('staff',170.,14.),('hammer',65.,14.)]:
            with self.subTest(kind=kind):
                item = dict(kind=kind,length_cm=length,diameter_mm=32.,spacing_cm=spacing)
                v,f,c = prop_mesh.geometry(item)
                rotated = v @ prop_motion._rotation([0.,90.,0.]).T
                data = custom.pack(100.*rotated+[50.,60.,20.],f,c)
                estimate = custom.suggest(data)
                self.assertEqual(estimate['kind'],kind)
                self.assertAlmostEqual(estimate['length_cm'],length,places=1)
                self.assertEqual(custom.suggest(data,'staff')['kind'],'staff')
                if kind in ('pistol','rifle','sword'):
                    self.assertAlmostEqual(estimate['spacing_cm'],spacing,delta=.6)
                    self.assertAlmostEqual(estimate['diameter_mm'],32.,delta=.6)
                if kind in ('pistol','rifle'):
                    got = custom.aligned(dict(item,custom=data))[0]
                    np.testing.assert_allclose(got,v,atol=.001)

    def test_placement_matches_rotation_and_invalidates_both_caches(self):
        edit = dict(scale=1.5,angles=[60.,-15.,42.],offset_cm=[3.,5.,-7.])
        prop = dict(self.prop,placement=edit)
        expected = custom.aligned(prop)[0] @ prop_motion._rotation(edit['angles']).T*1.5+[.03,.05,-.07]
        np.testing.assert_allclose(prop_mesh.geometry(prop)[0],expected,atol=1.e-6)
        with patch.object(prop_motion,'transform',return_value=np.eye(4)):
            first = prop_view.place(None,0,({},prop))
            self.assertIs(first[0],prop_view.place(None,1,({},prop))[0])
            np.testing.assert_allclose(prop_view.mesh(first)[0],expected,atol=1.e-6)
            edit['offset_cm'][0] += 1.
            second = prop_view.place(None,2,({},prop))
            self.assertNotEqual(first[0]['key'],second[0]['key'])
            np.testing.assert_allclose(prop_view.mesh(second)[0],expected+[.01,0.,0.],atol=1.e-6)
            prop['custom'] = custom.pack(self.v,self.f,1.-self.c)
            third = prop_view.place(None,3,({},prop))
            self.assertNotEqual(second[0]['key'],third[0]['key'])
            np.testing.assert_allclose(third[0]['colors'],1.-self.c,atol=1.e-6)
        for change in [dict(angles=[1.,2.,181.]),dict(offset_cm=[0.,0.,501.]),dict(scale=0.)]:
            with self.assertRaises(ValueError):
                prop_mesh.geometry(dict(prop,placement=dict(edit,**change)))

    def test_independent_rotation_keeps_sockets_and_matches_export(self):
        placement = dict(scale=1.2,angles=[12.,25.,-9.],offset_cm=[3.,5.,-7.])
        base = dict(self.prop,placement=placement,keys=[[0,'right']],motion='follow',
                    angles=[0.]*3,offset_cm=[0.]*3,surface_fit=True)
        angles = [0.,0.,90.]
        edited = json.loads(json.dumps(dict(base,model_angles=angles)))
        prop_motion.validate(edited,1)
        for hand in (0,1):
            np.testing.assert_array_equal(prop_motion.socket_frame(base,hand,1),
                                          prop_motion.socket_frame(edited,hand,1))
        v = prop_mesh.geometry(base)[0]
        np.testing.assert_array_equal(prop_mesh.geometry(edited)[0],v)
        pivot = np.asarray(placement['offset_cm'])*.01
        expected = (v-pivot) @ prop_motion._rotation(angles).T+pivot
        with patch.object(prop_motion,'transform',return_value=np.eye(4)):
            before = prop_view.place(None,0,({},base))
            after = prop_view.place(None,0,({},edited))
            self.assertNotEqual(before[0]['key'],after[0]['key'])
            np.testing.assert_array_equal(before[1],after[1])
            np.testing.assert_allclose(prop_view.mesh(after)[0],expected,atol=1.e-6)
        with patch.object(prop_export,'_mesh',side_effect=lambda name,data,*args:data):
            baked, = prop_export.add_meshes(None,edited,None,{'RGB_Prop':None},[])
        np.testing.assert_allclose(baked[0],expected,atol=1.e-6)
        for invalid in ([0.,float('nan'),0.],[0.,0.,181.],[0.,10.]):
            with self.assertRaisesRegex(ValueError,'independent model rotation'):
                prop_motion.validate(dict(edited,model_angles=invalid),1)

    def test_material_count_bounded_on_gradient(self):
        rng = np.random.default_rng(42)
        faces = np.arange(600).reshape(-1,3)
        palette,slots = prop_export._palette(faces,rng.uniform(0.,1.,(600,3)))
        self.assertLessEqual(len(palette),32)
        self.assertEqual(len(slots),len(faces))
        self.assertEqual(slots.dtype,np.int32)
        self.assertLess(slots.max(),len(palette))
        simple,indices = prop_export._palette(self.f,self.c)
        np.testing.assert_allclose(simple[indices],self.c[self.f].mean(1))
