import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation

from mocap import handle_grip as grip, object_tracks as objects
from mocap.object_fbx import payload


class ProfileTest(unittest.TestCase):
    def setUp(self):
        self.row = dict(kind='Rod',name='Rod',id='rod',fps=30.,start=0.,offset=objects.identity_offset(),
                        visible=True,diameters_mm=[42.,24.,56.])
        self.track = dict(position=np.zeros((4,3)), rotation=np.tile([0.,0.,0.,1.],(4,1)),
                          valid=np.ones(4,bool),size=np.array([.032,1.,.032]))

    def test_asymmetric_waist_in_mesh_and_contact(self):
        track = grip.sized(self.row,self.track)
        data = payload(self.row,track,None)
        points = np.array(data['vertices'])
        self.assertEqual(len(data['faces']),2*len(points)-4)
        for t,d in zip([-.5,0.,.5],self.row['diameters_mm']):
            ring = points[points[:,1]==t][:,[0,2]]
            np.testing.assert_allclose(np.linalg.norm(ring,axis=1),d*.0005)
            p = objects.surface_point('Rod',objects.pose_at(track,0,self.row['offset']),
                                      np.array([.1,t,0.]),self.row['diameters_mm'])
            np.testing.assert_allclose(p,[d*.0005,t,0.])
        a,b,c = np.moveaxis(points[np.asarray(data['faces'])],1,0)
        self.assertTrue(np.all(np.sum(np.cross(b-a,c-a)*a,axis=-1)>0.))

    def test_opposite_slides_and_offset(self):
        hands = np.zeros((4,2,3))
        hands[:,0,1] = [-.5,-.2,.2,.5]
        hands[:,1,1] = -hands[:,0,1]
        control = grip.control(self.row,self.track,1,[[[0,4]],[]])
        flat = grip.control(dict(self.row,diameters_mm=None,diameter_mm=24.),self.track,1,[[[0,4]],[]])
        self.assertNotEqual(control['signature'],flat['signature'])
        control['trajectory'] = grip.snapshot(self.track,hands,None)
        def widths():
            return np.array(grip.initial_widths(dict(rod=control,start=0.),dict(frames=8,fps=60.)))
        widths1 = widths()
        np.testing.assert_allclose(widths1[0],widths1[1,::-1])
        np.testing.assert_allclose(widths1[0,[0,1,6,7]],[42.,42.,56.,56.])
        control['offset'] = dict(rotation=[1.,0.,0.,0.])
        np.testing.assert_allclose(widths(),widths1[::-1])

    def test_no_flip_and_no_bridge_across_missing_track(self):
        rotation = Rotation.from_euler('x',[0.,177.,177.,177.],degrees=True)
        fixed = grip._continuous_axis(rotation.as_quat(),np.array([True,True,False,True]))
        y = Rotation.from_quat(fixed).apply([0.,1.,0.])[:,1]
        self.assertTrue(y[1]>.99 and y[-1]<-.99)
        p = np.zeros((15,3))
        p[1:,0] = .65
        observed = np.ones(15,bool)
        observed[9] = False
        grip._free_edges(p,observed,np.arange(len(p))==0,60.)
        self.assertTrue(0<p[1,0]<.05)
        np.testing.assert_array_equal(p[9:,0],.65)

    def test_saved_settings_validation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            objects.write_objects(root,[self.row])
            self.assertEqual(objects.read_objects(root)[0],self.row)
            for invalid in ([40.,12.],[24.,71.,40.],[24.,True,40.],'bad'):
                objects.write_objects(root,[dict(self.row,diameters_mm=invalid)])
                with self.assertRaises(ValueError):
                    objects.read_objects(root)
