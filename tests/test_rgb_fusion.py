import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from mocap.rgb_fusion import fuse


def identity(n):
    return np.tile(np.array([1.,0.,0.,1.,0.,0.],dtype=np.float32),(n,52,1))


class FusionTest(unittest.TestCase):
    def test_support_untouched(self):
        raw=identity(65)
        before=raw.copy()
        pose=np.full((65,51,3),.15)
        result=fuse(raw,pose,60)
        lower=[0,1,2,4,5,7,8,10,11]
        np.testing.assert_array_equal(raw,before)
        np.testing.assert_array_equal(result[:,lower],raw[:,lower])
        expected=Rotation.from_rotvec(pose[0,0]).as_matrix()[:,:2].ravel()
        for j in (16,20,21,22,36,37,51):
            np.testing.assert_allclose(result[0,j],expected,atol=1e-6)

    def test_spine_and_side(self):
        pose=np.zeros((10,51,3))
        pose[:,[2,5,8,21],2]=1.
        result=fuse(identity(10),pose,30)
        np.testing.assert_allclose(result[3,[3,6,9,22,37],0],np.cos([.25,.5,.8,1.,0.]),atol=1e-6)

    def test_wrap_and_chunk_boundary(self):
        pose=np.zeros((1026,51,3))
        pose[:,19,0]=np.pi-.01
        pose[512:,19,0]=-np.pi+.01
        data=fuse(identity(len(pose)),pose,60)
        np.testing.assert_allclose(data[508:516,20,3],-1.,atol=.0001)
        local=fuse(identity(10),pose[507:517],60)
        np.testing.assert_allclose(local[1:-1],data[508:516])

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):fuse(identity(5),np.zeros((4,51,3)),60)
        with self.assertRaises(ValueError):fuse(identity(5),np.zeros((5,51,3)),0)
        with self.assertRaises(ValueError):fuse(identity(5),np.full((5,51,3),np.nan),30)

    def test_controls(self):
        from mocap.rgb_fusion import coefficients
        raw=identity(5)
        pose=np.full((5,51,3),.2)
        np.testing.assert_array_equal(fuse(raw,pose,60,coefficients([0]*4)),raw)
        mixed=fuse(raw,pose,60,coefficients([100,100,100,0]))
        np.testing.assert_array_equal(mixed[:,20:],raw[:,20:])
        self.assertFalse(np.array_equal(mixed[:,16:20],raw[:,16:20]))
        with self.assertRaises(ValueError):coefficients([100,101,0,50])


class ArmStabilizationTest(unittest.TestCase):
    def setUp(self):
        from mocap.rgb_fusion import stabilize_arms,BLEND
        self.apply=stabilize_arms
        self.weights=BLEND
        self.rest=np.zeros((22,3))
        for side,sign in enumerate((1,-1)):
            self.rest[[13+side,16+side,18+side,20+side],0]=np.array([.05,.2,.5,.75])*sign

    def test_world_jitter_and_protected_channels(self):
        n=180
        raw=identity(n)
        t=np.arange(n)
        raw[:,0]=Rotation.from_euler('z',.01*(-1.)**t).as_matrix()[:,:,:2].reshape(n,6)
        trans=np.zeros((n,3))
        trans[:,1]=.003*(-1.)**t
        before=raw.copy()
        for fps in (30,60,120):
            result=self.apply(raw,trans,self.rest,fps,self.weights)
            protected=[*range(13),15,*range(22,52)]
            np.testing.assert_array_equal(raw,before)
            np.testing.assert_array_equal(result[:,protected],before[:,protected])
            np.testing.assert_array_equal(result[[0,-1]],raw[[0,-1]])
            a,b=result.reshape(n,52,3,2).transpose(3,0,1,2)
            mat=np.stack([a,b,np.cross(a,b)],axis=-1)
            np.testing.assert_allclose(np.linalg.det(mat),1,atol=2e-6)
            world=mat[:,0]
            p=trans+world@self.rest[13]
            for j,k in ((13,16),(16,18),(18,20)):
                world=world@mat[:,j]
                p+=world@(self.rest[k]-self.rest[j])
            self.assertLess(np.std(p[20:-20,1]),.004)

    def test_seams_and_zero_weight(self):
        from mocap.rgb_fusion import coefficients
        n=1050
        data=identity(n)
        t=np.arange(n)
        trans=np.zeros((n,3))
        trans[:,1]=.05*np.sin(.13*t)
        data[:,16]=Rotation.from_euler('y',.5*np.sin(t*.2)).as_matrix()[:,:,:2].reshape(n,6)
        weights=coefficients([100,100,100,0])
        full=self.apply(data,trans,self.rest,60,weights)
        np.testing.assert_array_equal(full[:,20:],data[:,20:])
        section=self.apply(data[480:550],trans[480:550],self.rest,60,weights)
        np.testing.assert_allclose(full[500:530],section[20:50],atol=1e-6)
        np.testing.assert_array_equal(data,self.apply(data,trans,self.rest,60,coefficients([0]*4)))

    def test_fast_arm_recovers_speed_without_sharpening_idle_side(self):
        for fps in (30,60,120):
            n=2*fps+1
            t=np.arange(n)/fps-1
            data=identity(n)
            for joint,angle in [(16,.65*np.exp(-.5*(t/.075)**2)),(17,.008*np.sin(10*t))]:
                data[:,joint]=Rotation.from_euler('z',angle).as_matrix()[:,:,:2].reshape(n,6)
            args=(data,np.zeros((n,3)),self.rest,fps,self.weights)
            old=self.apply(*args,adaptive=False)
            new=self.apply(*args)
            def peak(track):
                return np.max(np.abs(np.gradient(np.arctan2(track[:,16,2],track[:,16,0]))))
            self.assertLess(abs(peak(new)-peak(data)),abs(peak(old)-peak(data)))
            idle=[14,17,19,21]
            np.testing.assert_array_equal(new[:,idle],old[:,idle])
            np.testing.assert_array_equal(new[:fps//3],old[:fps//3])

    def test_synchronized_sweeps_use_baseline_smoothing(self):
        for fps in (30,60,120):
            n=3*fps
            data=identity(n)
            angle=.75*np.sin(10*np.arange(n)/fps)
            for joint in (16,17):
                data[:,joint]=Rotation.from_euler('z',angle).as_matrix()[:,:,:2].reshape(n,6)
            args=(data,np.zeros((n,3)),self.rest,fps,self.weights)
            baseline=self.apply(*args,adaptive=False)
            np.testing.assert_array_equal(self.apply(*args),baseline)
            self.assertGreater(np.max(abs(self.apply(*args,selective=False)-baseline)),.001)

    def test_selective_filter_block_overlap(self):
        n=700
        data=identity(n)
        t=(np.arange(n)-512)/120
        for joint,scale in ((16,.45),(17,.2)):
            angle=scale*np.sin(8*t)
            data[:,joint]=Rotation.from_euler('y',angle).as_matrix()[:,:,:2].reshape(n,6)
        trans=np.zeros((n,3))
        full=self.apply(data,trans,self.rest,120,self.weights)
        crop=self.apply(data[400:620],trans[400:620],self.rest,120,self.weights)
        np.testing.assert_array_equal(full[500:530],crop[100:130])

    def test_short_clips(self):
        for n in (1,2,3,4):
            raw=identity(n)
            result=self.apply(raw,np.zeros((n,3)),self.rest,120,self.weights)
            np.testing.assert_allclose(result,raw,atol=1e-6)

class FusionSupportTest(unittest.TestCase):
    def setup_clip(self,fps):
        from mocap.fusion_support import support
        self.solve=support
        n=2*fps
        self.rest=np.zeros((22,3))
        for side,sign in enumerate([1,-1]):
            self.rest[[1+side,4+side,7+side,10+side]]=np.array([
                [.09*sign,0,0],[.09*sign,-.39,.08],
                [.09*sign,-.78,0],[.09*sign,-.84,.12]])
        self.pose=identity(n)
        self.root=np.zeros((n,3),dtype='f')
        self.contacts=np.ones((n,4))
        self.visible=np.ones(n,dtype=bool)
        self.ex=np.zeros_like(self.root)
        self.args=(self.pose,self.root,self.rest,fps,self.contacts,self.ex,
                   np.zeros_like(self.root),self.visible)

    def test_double_support_preserves_rotation_and_stops_slide(self):
        for fps in [30,60,120]:
            self.setup_clip(fps)
            self.root[:,0]=np.linspace(0,.1,len(self.pose))
            out,root=self.solve(*self.args)
            self.assertLess(np.ptp(root[:,0]),1e-5)
            np.testing.assert_array_equal(self.pose,out)
            self.assertAlmostEqual(self.root[-1,0],.1,places=6)

    def test_flight_and_cutoff(self):
        for fps in [30,60,120]:
            self.setup_clip(fps)
            a,b=fps,round(fps*1.4)
            self.contacts[a:b]=0
            self.root[:,0]=np.clip((np.arange(2*fps)-a)/(b-a),0,1)*.5
            self.ex[:]=self.root
            # A contact gap during horizontal travel is not evidence of lift.
            _,flat=self.solve(*self.args,camera_x=-self.root[:,0]*1.4)
            np.testing.assert_allclose(flat[:,1],self.root[:,1],atol=1e-6)
            # Both predictions now show a weak but sustained 4 cm jump.
            self.root[a:b,1]=.04*np.sin(np.linspace(0,np.pi,b-a+2)[1:-1])
            self.ex[:]=self.root
            out,root=self.solve(*self.args,camera_x=-self.root[:,0]*1.4)
            _,moving=self.solve(*self.args)
            self.assertGreater(root[-1,0],moving[-1,0]+.1)
            self.assertGreater(root[(a+b)//2,1],.05)
            np.testing.assert_array_equal(out[a:b],self.pose[a:b])
            self.visible[:]=False
            np.testing.assert_array_equal(self.solve(*self.args)[1],self.root)

    def test_pivot_ik_preserves_foot_and_protected_channels(self):
        from mocap.fusion_support import _legs
        self.setup_clip(60)
        self.pose[:,7]=Rotation.from_euler('y',np.linspace(0,1,120)).as_matrix()[:,:,:2].reshape(-1,6)
        self.contacts[:,0]=0
        out,root=self.solve(*self.args)
        protected=[0,3,6,*range(9,52)]
        np.testing.assert_array_equal(out[:,protected],self.pose[:,protected])
        prev,w0=_legs(self.pose,self.root,self.rest)
        curr,w1=_legs(out,root,self.rest)
        np.testing.assert_allclose(w1[:,7:9],w0[:,7:9],atol=2e-6)
        self.assertLess(np.ptp(curr[:,10,0]),np.ptp(prev[:,10,0]))
        self.assertTrue(np.isfinite(out).all())

    def test_missing_and_invalid_contacts(self):
        self.setup_clip(30)
        self.contacts[:]=0
        np.testing.assert_array_equal(self.solve(*self.args)[0],self.pose)
        self.contacts[1,2]=np.nan
        with self.assertRaises(ValueError):self.solve(*self.args)
