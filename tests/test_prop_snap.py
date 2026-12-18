"""Geometric palm sockets for imported props. All fixtures are synthetic."""
import unittest
from unittest.mock import patch

import numpy as np

from mocap.retarget import grip_subframes, prop_custom, prop_export, prop_mesh, prop_motion, prop_snap
from mocap.retarget.prop_motion import _rotation


def tube(a, b, diameter, n=32):
    a, b = np.asarray(a), np.asarray(b)
    axis = (b-a)/np.linalg.norm(b-a)
    u = np.cross([1., 0., 0.], axis)
    v = np.cross(axis, u)
    angles = np.arange(n)[:, None]*(2.*np.pi/n)
    ring = (np.cos(angles)*u+np.sin(angles)*v)*diameter*.5
    points = np.vstack((a+ring, b+ring))
    triangles = []
    for i in range(n):
        j = (i+1) % n
        triangles.extend(((i,j,j+n), (i,j+n,i+n)))
    return points, np.asarray(triangles)


def mesh(*parts):
    vertices, faces = [], []
    for v, f in parts:
        faces.extend(f+len(vertices))
        vertices.extend(v)
    return prop_custom.pack(vertices, faces, np.ones_like(vertices))


def rifle(foregrip=True):
    # The receiver sits directly above the nominal forward grip. A slab
    # between both handles should not be mistaken for a second grip.
    rear = tube([0.,-.12,-.04], [0.,.05,.02], .042)
    upper = tube([0.,.07,-.30], [0.,.07,.60], .046)
    magazine, triangles = tube([0.,-.14,.22], [0.,.06,.22], .034)
    magazine[:,2] = .22+2.1*(magazine[:,2]-.22)
    parts = [rear, upper, (magazine, triangles)]
    if foregrip:
        parts.append(tube([0.,-.05,.36], [0.,.06,.36], .031))
    prop = dict(kind='rifle', length_cm=90., diameter_mm=29., spacing_cm=28.,
                custom=mesh(*parts))
    vertices = prop_mesh.geometry(prop)[0]
    return prop, vertices[0]-rear[0][0]


def support(j=0):
    m = np.eye(4)
    side = 1.-2.*j
    m[:3, :3] = [[0.,0.,-side], [-side,0.,0.], [0.,1.,0.]]
    m[:3, 3] = [0.,.07,.28]
    return m


class SnapTests(unittest.TestCase):
    def test_sloping_rear_and_upright_support_on_both_sides(self):
        p, offset = rifle()
        for lead in (0, 1):
            rear = np.eye(4)
            rear[:3, 3] = offset + [.008,-.02,0.]
            hand, diameter = prop_snap.snap(p, lead, lead, rear)
            axis = np.array([0.,.17,.06])
            axis /= np.linalg.norm(axis)
            np.testing.assert_allclose(hand[:3,1], axis, atol=.012)
            error = np.cross(hand[:3,3]-offset-[0.,-.12,-.04], axis)
            self.assertLess(np.linalg.norm(error), .001)
            self.assertAlmostEqual(diameter, 42., delta=.4)
            front = support(1-lead)
            front[:3, 3] += offset
            hand, diameter = prop_snap.snap(p, 1-lead, lead, front)
            np.testing.assert_allclose(hand[:3,:3], np.eye(3), atol=1e-5)
            np.testing.assert_allclose((hand[:3,3]-offset)[[0,2]], [0.,.36], atol=.001)
            self.assertAlmostEqual(diameter, 31., delta=.2)

    def test_no_vertical_handle_keeps_horizontal_forearm_grip(self):
        p, offset = rifle(False)
        m = support()
        m[:3,3] += offset+[.01,-.015,.03]
        hand, diameter = prop_snap.snap(p, 0, 1, m)
        np.testing.assert_allclose(hand[:3,1], [0.,0.,1.], atol=.01)
        np.testing.assert_allclose(hand[:3,3]-offset, [0.,.07,.31], atol=.002)
        self.assertAlmostEqual(diameter, 46., delta=.3)

    def test_placement_twist_axial_adjustment_and_cache(self):
        p = dict(kind='staff', length_cm=120., diameter_mm=25., spacing_cm=19.,
                 custom=mesh(tube([0.,-.6,0.], [0.,.6,0.], .032)))
        edit = dict(angles=[37.,-15.,62.], offset_cm=[12.,2.,-3.], scale=1.25)
        p['placement'] = edit
        rotation = _rotation(edit['angles'])
        center = np.array(edit['offset_cm'])*.01
        with patch.object(prop_mesh, 'geometry', wraps=prop_mesh.geometry) as geometry:
            for angle, y in ((-110., .15), (150., -.1), (12., .05)):
                m = np.eye(4)
                m[:3,:3] = rotation @ _rotation([0.,angle,0.])
                m[:3,3] = center+rotation @ [.009,y,-.012]
                hand, mm = prop_snap.snap(p, 0, 1, m, manual=True)
                np.testing.assert_allclose(hand[:3,:3], m[:3,:3], atol=1e-6)
                np.testing.assert_allclose(hand[:3,3], center+rotation[:,1]*y, atol=1e-6)
                self.assertAlmostEqual(mm, 40., delta=.2)
                hand[:] = 0.
                self.assertEqual(prop_snap.snap(p,0,1,m,manual=True)[0][3,3], 1.)
            edit['scale'] = 1.5
            self.assertAlmostEqual(prop_snap.snap(p,0,1,m,manual=True)[1], 48., delta=.2)
            self.assertEqual(geometry.call_count, 1)
            p['custom'] = mesh(tube([0.,-.6,0.], [0.,.6,0.], .025))
            self.assertAlmostEqual(prop_snap.snap(p,0,1,m,manual=True)[1], 37.5, delta=.2)

    def test_manual_offsets_use_the_adjusted_centerline(self):
        p, offset = rifle()
        m = support()
        m[:3,3] += offset
        fitted, _ = prop_snap.snap(p, 0, 1, m)
        moved = fitted.copy()
        moved[:3, :3] = fitted[:3,:3] @ _rotation([0.,76.,0.])
        moved[:3, 3] += fitted[:3,:3] @ [.010,.015,.003]
        result, _ = prop_snap.snap(p,0,1,moved,manual=True)
        np.testing.assert_allclose(result[:3,:3], moved[:3,:3], atol=1.e-6)
        np.testing.assert_allclose(result[:3,3], fitted[:3,3]+fitted[:3,1]*.015, atol=1.e-6)
        moved[0,3] += .1
        result, _ = prop_snap.snap(p,0,1,moved,manual=True)
        np.testing.assert_array_equal(result, moved)

    def test_planar_import_and_pistol_support_are_untouched(self):
        plane = np.array([[-.02,0.,0.], [.02,0.,0.], [.02,1.2,0.], [-.02,1.2,0.]])
        p = dict(kind='staff', length_cm=120., diameter_mm=27., spacing_cm=15.,
                 custom=mesh((plane, np.array([[0,1,2], [0,2,3]]))))
        m = np.eye(4)
        m[:3,3] = [.012,.02,-.01]
        a, size = prop_snap.snap(p,0,1,m)
        np.testing.assert_array_equal(a,m)
        self.assertEqual(size, 27.)
        a, size = prop_snap.snap(dict(p,kind='pistol'),0,1,m)
        np.testing.assert_array_equal(a,m)
        self.assertEqual(size, 62.)


class FittedExportTests(unittest.TestCase):
    def test_radius_and_axis_follow_real_handles_on_handoff(self):
        p, offset = rifle()
        p.update(surface_fit=True, keys=[[0,'both_right'],[2,'both_left']],
                 placement=dict(angles=[20.,37.,-42.], scale=1.1, offset_cm=[12.,8.,-6.]))
        a = dict(frames=4, folder=None, _prop_output=np.tile(np.eye(4),(4,1,1)))
        with patch('mocap.retarget.grip_surface.prepare', return_value=None):
            cache = prop_export.contacts(a,dict(prop=p))['_contacts']
        radius = cache['surface'][1]
        for i,lead in enumerate((1,1,0,0)):
            for j,hand in enumerate(prop_motion.HANDS):
                local,diameter = prop_motion.grip_contact(p,j,lead)
                self.assertAlmostEqual(diameter, 1.1*(42. if j==lead else 31.), delta=.5)
                self.assertAlmostEqual(radius[i,j], diameter*.0005)
                line = cache['prop_lines'][hand][i]
                np.testing.assert_allclose(line[:3],local[:3,3])
                np.testing.assert_allclose(line[3:6],local[:3,1])

    def test_ellipse_clearance_overrides_virtual_cylinder(self):
        v,f = tube([0.,-.6,0.], [0.,.6,0.], .032)
        v[:,2] *= 1.9
        p = dict(kind='staff', length_cm=120., diameter_mm=32., spacing_cm=15.,
                 custom=mesh((v,f)), surface_fit=True, keys=[[0,'left']])
        a = dict(frames=2, folder=None, bind=np.eye(4)[None],
                 _prop_output=np.tile(np.eye(4),(2,1,1)))
        with patch('mocap.retarget.grip_surface.prepare', return_value=None):
            baked = prop_export.contacts(a,dict(prop=p))
        cache = baked['_contacts']
        cache['surface'][2]['LeftHand'] = np.array([0]), np.array([[0.,0.,0.,1.]])
        axis = cache['prop_lines']['LeftHand'][0]
        radius = cache['surface'][1][0,0]
        self.assertGreater(radius,.020)
        def detour(x):
            pose = np.tile(np.eye(4),(3,1,1))
            pose[:,:3,3] = axis[:3]
            pose[:,0,3] += [.036,x,.036]
            return grip_subframes._passage(baked,'LeftHand',{0:pose},np.zeros(3,int),
                                            np.array([.25,.5,.75]),np.tile(axis,(3,1)),
                                            np.full(3,radius))
        # Clear of the real 16 mm wall while inside the inferred round grip.
        np.testing.assert_array_equal(detour(.019), 0.)
        self.assertGreater(detour(.006)[1,0],.010)
        self.assertEqual(len(cache['prop_fields']),1)
