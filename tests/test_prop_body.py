import itertools
import unittest
import numpy as np
from mocap.prop_ui import release_at
from mocap.retarget import prop_floor,prop_motion,prop_mesh
from mocap.retarget.prop_custom import pack

def fixtures():
    regular=[('sword',86.,16.),('rifle',95.,28.),('pistol',22.,0.),('torch',46.,14.)]
    for k,l,s in regular:
        yield k,dict(kind=k,length_cm=l,spacing_cm=s,diameter_mm=30.,motion='follow',
                     keys=[[0,'right']],angles=[0.]*3,offset_cm=[0.]*3)
    # A bent, static stage bow mesh, not a string/arrow setup.
    m=prop_mesh._Mesh()
    for i in range(-4,4):
        a,b=i*.12,(i+1)*.12
        m.part([(a,.018,.018,a*a,0),(b,.018,.018,b*b,0)],'Wood',section=8)
    base=dict(kind='staff',length_cm=102.,spacing_cm=10.,diameter_mm=26.,motion='follow',
            keys=[[0,'left']],angles=[0.]*3,offset_cm=[0.]*3)
    yield 'bow',dict(base,rigid_bow=True,custom=pack(*m.arrays()))
    m=prop_mesh._Mesh()
    m.part([(-.09,.11,.08),(.09,.11,.08)],'Enamel',section=prop_mesh._BOX)
    yield 'box',dict(base,length_cm=25.,custom=pack(*m.arrays()))

def tube(frames,x,z=0.,r=.18):
    xx=np.broadcast_to(x,(frames,))
    track=np.zeros((frames,1,2,3))
    track[:,0,:,0]=xx[:,None]
    track[:,0,0,1]=.12;track[:,0,1,1]=1.20
    track[:,0,:,2]=z
    return track,np.array([r]),np.array([0])

class BodyContactTests(unittest.TestCase):
    def test_inert_prop_shapes_diverge_when_capsule_intercepts_path(self):
        for name,prop in fixtures():
            with self.subTest(name=name):
                prop=release_at(prop,10,80,resting=False,physical=True)
                self.assertTrue(prop_motion.physical_release_available(prop))
                v,f,_=prop_mesh.display_geometry(prop)
                start=np.eye(4);start[:3,3]=[-.68,.78,0.]
                free=prop_floor.simulate(start,v,0.,[2.2,0.,0.],[0.,0.,0.],24.,40)
                body=prop_floor.simulate(start,v,0.,[2.2,0.,0.],[0.,0.,0.],24.,40,
                                        body=tube(40,0.),faces=f)
                self.assertGreater(free[18][0,3],.12)
                self.assertLess(body[18][0,3],-.03)
                self.assertTrue(np.all(np.isfinite(body)))
                self.assertGreaterEqual(min(float(np.min(v@p[1,:3]+p[1,3])) for p in body),-.0001)
                np.testing.assert_array_equal(body[0],start)

    def test_moving_leg_can_bump_a_prop_after_it_has_resting_contact(self):
        v=np.array(list(itertools.product([-.04,.04],repeat=3)),dtype=float)
        start=np.eye(4);start[1,3]=.04
        path=np.interp(np.arange(32),[0,16,30],[.65,.65,-.10])
        body=prop_floor.simulate(start,v,0.,[0.,0.,0.],[0.,0.,0.],24.,32,body=tube(32,path,r=.12))
        self.assertAlmostEqual(body[13][0,3],0.,delta=.001)
        self.assertLess(body[-1][0,3],-.16)

    def test_capsule_outside_path_does_not_change_flight(self):
        v=np.array(list(itertools.product([-.04,.04],repeat=3)),dtype=float)
        start=np.eye(4);start[1,3]=.8
        a=prop_floor.simulate(start,v,0.,[1.,0.,0.],[0.,0.,0.],24.,18)
        b=prop_floor.simulate(start,v,0.,[1.,0.,0.],[0.,0.,0.],24.,18,body=tube(18,0.,3.))
        np.testing.assert_array_equal(a,b)
