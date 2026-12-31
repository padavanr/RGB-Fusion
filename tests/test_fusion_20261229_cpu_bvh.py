"""CPU proxy BVH tests: independent token parser/FK; no GPU or model weights."""
from pathlib import Path
from tempfile import TemporaryDirectory
import re
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from mocap import cpu_landmark_bvh as bvh
from mocap.device_capabilities import FORMAT, SINGLE, MISSING, AMBIGUOUS, INVALID


def parse_bvh(path):
    """Parse hierarchy/channels and evaluate independent FK in file order."""
    header,motion=Path(path).read_text('ascii').split('MOTION\n')
    tokens=iter(re.findall(r'[^\s{}]+|[{}]',header))
    def expect(word):
        assert next(tokens)==word
    names=[]; parents=[]; offsets=[]; channels=[]; ends={}
    def visit(kind,parent):
        assert kind==('ROOT' if parent<0 else 'JOINT')
        name=next(tokens); j=len(names)
        assert name not in names
        names.append(name); parents.append(parent)
        expect('{'); expect('OFFSET')
        offsets.append([float(next(tokens)) for _ in range(3)])
        expect('CHANNELS'); count=int(next(tokens))
        c=[next(tokens) for _ in range(count)]; channels.append(c)
        assert count==(6 if parent<0 else 3)
        if parent<0: assert c[:3]==['Xposition','Yposition','Zposition']
        assert sorted(c[-3:])==['Xrotation','Yrotation','Zrotation']
        while True:
            t=next(tokens)
            if t=='}': break
            if t=='End':
                expect('Site'); expect('{'); expect('OFFSET')
                assert j not in ends
                ends[j]=np.array([float(next(tokens)) for _ in range(3)])
                expect('}')
            else: visit(t,j)
    expect('HIERARCHY'); visit(next(tokens),-1)
    assert next(tokens,None) is None
    lines=motion.splitlines()
    assert lines[0].startswith('Frames: ') and lines[1].startswith('Frame Time: ')
    frames=int(lines[0].split(':')[1]); step=float(lines[1].split(':')[1])
    assert frames>0 and step>0
    values=np.asarray([[float(v) for v in line.split()] for line in lines[2:]])
    assert values.shape==(frames,sum(map(len,channels))) and np.isfinite(values).all()
    offsets=np.asarray(offsets)
    assert np.isfinite(offsets).all() and np.all(np.linalg.norm(offsets[1:],axis=-1)>0.)
    assert set(ends)==set(range(len(names)))-set(parents)
    assert all(np.isfinite(v).all() and np.linalg.norm(v)>0 for v in ends.values())
    xyz=np.zeros((frames,len(names),3)); mat=np.zeros((frames,len(names),3,3))
    local=np.zeros_like(mat)
    def axis(name,degrees):
        a=np.deg2rad(degrees); c=np.cos(a); s=np.sin(a)
        if name=='X': return np.array([[1,0,0],[0,c,-s],[0,s,c]])
        if name=='Y': return np.array([[c,0,s],[0,1,0],[-s,0,c]])
        if name=='Z': return np.array([[c,-s,0],[s,c,0],[0,0,1]])
        raise ValueError(name)
    for t,row in enumerate(values):
        cursor=0
        for j,parent in enumerate(parents):
            trans=offsets[j].copy()
            r=np.eye(3)
            for name in channels[j]:
                a=row[cursor]; cursor+=1
                if name.endswith('position'): trans['XYZ'.index(name[0])]+=a
                else: r=r@axis(name[0],a)
            local[t,j]=r
            mat[t,j]=r if parent<0 else mat[t,parent]@r
            xyz[t,j]=trans if parent<0 else xyz[t,parent]+mat[t,parent]@trans
    tips={names[j]:xyz[:,j]+np.einsum('tij,j->ti',mat[:,j],delta) for j,delta in ends.items()}
    return dict(names=names,parents=parents,offsets=offsets,values=values,step=step,positions=xyz,
                tips=tips,local=local,global_rotations=mat)


def neutral():
    # Exact metres, Y up / Z toward camera. Measured hips/shoulders are
    # symmetrical, actual limb segments and all observed tips nondegenerate.
    p=np.zeros((33,3))
    p[23]=(.13,0,0); p[24]=(-.13,0,0)
    p[25]=(.13,-.45,0); p[26]=(-.13,-.45,0)
    p[27]=(.13,-.85,0); p[28]=(-.13,-.85,0)
    p[31]=(.13,-.89,.16); p[32]=(-.13,-.89,.16)
    p[11]=(.19,.48,0); p[12]=(-.19,.48,0)
    p[13]=(.48,.48,0); p[14]=(-.48,.48,0)
    p[15]=(.72,.48,0); p[16]=(-.72,.48,0)
    p[17]=(.84,.48,.015); p[19]=(.84,.48,-.015)
    p[18]=(-.84,.48,.015); p[20]=(-.84,.48,-.015)
    p[7]=(.065,.71,0); p[8]=(-.065,.71,0); p[0]=(0,.71,.09)
    return p


def store(path,poses,*,fps=30.,states=None,stamps=None,metadata=None,world_edit=None):
    poses=np.asarray(poses,float)
    n=len(poses)
    world=np.concatenate((poses*np.array([1,-1,-1]),np.full((n,33,2),.99)),axis=-1)
    if world_edit: world_edit(world)
    if states is None: states=np.full(n,SINGLE,np.uint8)
    if stamps is None: stamps=np.round(np.arange(n)*1000/fps).astype(np.int64)
    contents=dict(format=FORMAT,backend='mediapipe_cpu',
                  world_coordinate_system='hip_centered_meters_not_global',
                  columns=['x','y','z','visibility','presence'],state=states,
                  timestamp_ms=stamps,nominal_fps=fps,world_landmarks=world)
    contents.update(metadata or {})
    np.savez_compressed(path,**contents)


class CpuBvhTests(unittest.TestCase):
    def paths(self):
        temp=TemporaryDirectory(); self.addCleanup(temp.cleanup)
        return Path(temp.name)/'pose.npz',Path(temp.name)/'proxy.bvh'

    def check_fk(self,parsed,poses):
        targets,ends,_,_=bvh.proxy_skeleton(np.asarray(poses))
        np.testing.assert_allclose(parsed['positions'],targets,atol=2e-8,rtol=0)
        for j,v in ends.items():
            np.testing.assert_allclose(parsed['tips'][parsed['names'][j]],v,atol=2e-8,rtol=0)
        np.testing.assert_allclose(parsed['global_rotations'].swapaxes(-1,-2)@parsed['global_rotations'],
                                   np.broadcast_to(np.eye(3),parsed['global_rotations'].shape),atol=1e-10)

    def test_metric_t_pose_exact_geometry_neutral_rotations(self):
        src,out=self.paths(); poses=np.stack([neutral()]*2)
        store(src,poses); report=bvh.export_bvh(src,out)
        parsed=parse_bvh(out)
        self.assertEqual(len(parsed['names']),15)
        self.assertEqual(len(parsed['tips']),5)
        self.assertEqual(report['proxy_joint_max_error_m'],0.)
        self.assertEqual(parsed['values'].shape,(2,48))
        np.testing.assert_allclose(parsed['values'],0,atol=1e-7)
        self.check_fk(parsed,poses)

    def test_noncommuting_rotation_retains_anatomical_sides_no_root_translation(self):
        src,out=self.paths()
        orientation=Rotation.from_euler('XYZ',[[25,40,13],[40,20,55],[35,-26,47]],degrees=True).as_matrix()
        poses=np.einsum('tij,kj->tki',orientation,neutral())
        translated=poses+np.array([[2,1,-3],[4,-9,6],[1,1,1]])[:,None,:]
        store(src,translated); bvh.export_bvh(src,out)
        parsed=parse_bvh(out); self.check_fk(parsed,poses)
        np.testing.assert_allclose(parsed['global_rotations'][:,0],orientation,atol=1e-8)
        np.testing.assert_allclose(parsed['values'][:,:3],0)

    def test_bent_forearm_local_key_and_tip_directions(self):
        src,out=self.paths(); base=neutral(); folded=base.copy()
        arm_rot=Rotation.from_euler('Z',70,degrees=True)
        elbow=base[13].copy()
        folded[[15,17,19]]=elbow+arm_rot.apply(base[[15,17,19]]-elbow)
        poses=np.stack([base,folded]); store(src,poses); bvh.export_bvh(src,out)
        parsed=parse_bvh(out); self.check_fk(parsed,poses)
        self.assertAlmostEqual(np.degrees(Rotation.from_matrix(parsed['local'][1,10]).magnitude()),70.,places=7)
        np.testing.assert_allclose(parsed['local'][1,11],np.eye(3),atol=1e-8)

    def test_bad_confidence_and_all_missing_states_refuse_without_output(self):
        for state in (MISSING,AMBIGUOUS,INVALID):
            with self.subTest(state=state):
                src,out=self.paths()
                store(src,[neutral()]*3,states=np.array([SINGLE,state,SINGLE]))
                with self.assertRaises(ValueError): bvh.export_bvh(src,out)
                self.assertFalse(out.exists())
        src,out=self.paths()
        store(src,[neutral()]*3,world_edit=lambda x:x.__setitem__((1,15,3),.49))
        with self.assertRaisesRegex(ValueError,'confidence'): bvh.export_bvh(src,out)
        self.assertFalse(out.exists())

    def test_explicit_slice_preserves_frame_count_and_timing(self):
        src,out=self.paths(); poses=np.stack([neutral()]*4)
        store(src,poses,states=np.array([MISSING,SINGLE,SINGLE,AMBIGUOUS]),fps=24000/1001)
        report=bvh.export_bvh(src,out,start=1,frames=2)
        parsed=parse_bvh(out)
        self.assertEqual(report['source_frame_range_zero_based'],[1,2])
        self.assertEqual(report['source_timestamp_range_ms'],[42.,83.])
        self.assertEqual(len(parsed['positions']),2)
        self.assertAlmostEqual(parsed['step'],1001/24000,places=11)

    def test_vfr_and_nonmonotonic_timestamps_refused(self):
        for times in ([0,40,67],[0,0,67]):
            src,out=self.paths()
            store(src,[neutral()]*3,stamps=np.array(times,dtype=np.int64))
            with self.assertRaisesRegex(ValueError,'frame rate'): bvh.export_bvh(src,out)
            self.assertFalse(out.exists())

    def test_invalid_anatomy_or_format_refused(self):
        src,out=self.paths(); bad=neutral(); bad[27]=bad[25]
        store(src,[bad])
        with self.assertRaises(ValueError): bvh.export_bvh(src,out)
        self.assertFalse(out.exists())
        store(src,[neutral()],metadata={'world_coordinate_system':'image_pixels'})
        with self.assertRaises(ValueError): bvh.export_bvh(src,out)
        self.assertFalse(out.exists())

    def test_fixed_lengths_not_reestimated_each_frame(self):
        src,out=self.paths(); p=neutral(); q=p.copy()
        q[[15,17,19],0]+=.06
        poses=np.stack([p,q,p]); store(src,poses)
        report=bvh.export_bvh(src,out); parsed=parse_bvh(out)
        length=np.linalg.norm(parsed['positions'][:,11]-parsed['positions'][:,10],axis=-1)
        np.testing.assert_allclose(length,length[0],atol=1e-10)
        self.assertAlmostEqual(length[0],.24,places=8)
        self.assertGreater(report['proxy_joint_max_error_m'],.05)

    def test_existing_bvh_never_overwritten(self):
        src,out=self.paths(); store(src,[neutral()])
        out.write_bytes(b'owner')
        with self.assertRaises(ValueError): bvh.export_bvh(src,out)
        self.assertEqual(out.read_bytes(),b'owner')

    def test_equivalent_euler_keys_continuous_across_180_degrees(self):
        matrices=Rotation.from_euler('ZXY',[[175,20,-40],[180,20,-40],[185,20,-40]],degrees=True).as_matrix()
        local=matrices[:,None]
        euler=bvh._euler(local)[:,0]
        self.assertLess(float(np.max(abs(np.diff(euler,axis=0)))),6.)
        np.testing.assert_allclose(Rotation.from_euler('ZXY',euler,degrees=True).as_matrix(),matrices,atol=1e-8)


if __name__=='__main__':
    unittest.main()
