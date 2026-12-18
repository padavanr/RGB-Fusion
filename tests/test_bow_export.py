"""Agreement between the real-time strand, exported skin and shape curves."""
import unittest
from unittest.mock import patch

import numpy as np

from mocap import prop_view
from mocap.retarget import bow, prop_export, prop_motion


class BowExportTests(unittest.TestCase):
    def setUp(self):
        self.vertices = np.array([[0.,0.,.1],[0.,.7,-.11],[0.,-.7,-.11],
                                  [.005,0.,-.11],[0.,.35,-.11],[0.,-.25,-.11]],np.float32)
        self.faces = np.array([[0,1,4],[0,2,5],[0,4,3],[0,3,5]],np.uint32)
        self.weights = np.array([[1,0,0,0],[0,1,0,0],[0,0,1,0],
                                 [0,0,0,1],[0,.5,0,.5],[0,0,.25,.75]],np.float32)
        n = 27
        t = np.linspace(-1.,1.,n)
        main = np.tile(np.eye(4),(n,1,1))
        main[:,0,3] = 2.+t
        main[:,1,3] = 1.75
        main[:,:3,:3] = [[0.,0.,1.],[0.,1.,0.],[-1.,0.,0.]]
        local = np.tile(np.eye(4),(n,3,1,1))
        local[:,0,1,3] = -.12*(1.-t*t)
        local[:,1,1,3] = .12*(1.-t*t)
        local[:,2,2,3] = -.51*(1.-t*t)
        local[:,2,0,3] = .04*np.sin(7.*t)
        self.anchors = dict(frames=n,_prop_output=main,_bow_output=main[:,None] @ local)
        self.item = dict(kind='staff',diameter_mm=30.,length_cm=154.,spacing_cm=36.,bow={})
        self.profile = dict(prop=self.item)

    def test_require_the_whole_draw_and_keep_joint_order(self):
        motions = prop_export.tracks(self.anchors,self.profile)
        self.assertEqual(list(motions),['RGB_Prop','RGB_Bow_Upper','RGB_Bow_Lower','RGB_Bow_Nock'])
        parts = self.anchors.pop('_bow_output')
        for wrong in (None,parts[:-1],parts[:,:2],parts*np.nan):
            with self.assertRaises(ValueError):
                prop_export.tracks(dict(self.anchors,_bow_output=wrong),self.profile)

    def test_signed_blend_modes_match_four_joint_skin_in_world_space(self):
        motions = prop_export.tracks(self.anchors,self.profile)
        main = motions['RGB_Prop']
        xyz = np.broadcast_to(self.vertices,(len(main),*self.vertices.shape)).astype(float)
        for block,curve in prop_export._bow_shapes(self.vertices,self.weights,motions):
            self.assertTrue(np.all((0.<=curve)&(curve<=1.)))
            xyz += curve[:,None,None]*(block-self.vertices)
        world = xyz @ main[:,:3,:3].swapaxes(1,2)+main[:,None,:3,3]
        transforms = np.einsum('vi,fijk->fvjk',self.weights,np.stack(list(motions.values()),axis=1))
        expected = np.einsum('fvij,vj->fvi',transforms[:,:,:3,:3],self.vertices)+transforms[:,:,:3,3]
        np.testing.assert_allclose(world,expected,atol=1.e-7)

    def test_scene_transform_is_applied_once_to_sparse_cpu_and_gpu_weights(self):
        skin = self.vertices,self.faces,np.ones_like(self.vertices),self.weights
        ids = np.array([1,3,2],np.uint32)
        scene = np.eye(4)
        scene[:3,3] = [3.,-.5,1.3]
        mat = np.stack(list(prop_export.tracks(self.anchors,self.profile).values()),axis=1)[14]
        prop_view._asset.cache_clear()
        self.addCleanup(prop_view._asset.cache_clear)
        with patch.object(bow,'skin',return_value=skin),patch.object(bow,'string_indices',return_value=ids), \
                patch.object(prop_motion,'transform',return_value=mat[0]),patch.object(bow,'palette',return_value=mat):
            placed = prop_view.place(None,14,(self.anchors,self.item),scene)
        np.testing.assert_array_equal(placed[0]['strand'],ids)
        np.testing.assert_allclose(placed[2],scene@mat)
        moved = prop_view.mesh(placed)[0]
        expected = np.einsum('vi,ijk,vk->vj',self.weights,(scene@mat)[:,:3],
                             np.column_stack((self.vertices,np.ones(len(self.vertices)))))
        np.testing.assert_allclose(moved,expected,atol=1.e-7)


if __name__=='__main__':
    unittest.main()
