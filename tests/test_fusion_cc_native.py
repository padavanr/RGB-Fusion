"""CPU/offscreen regression of explicitly opt-in CC native metadata, pose and preview.
Synthetic fixtures only, no proprietary assets, browser, or Blender/GPU launches.
"""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from mocap.face_rig import auto_profile
from mocap.retarget import cc_native as native


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                              separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()


def synthetic_metadata(extended=False):
    """Independent synthetic valid standard/extended CC vocabulary and authored transforms."""
    bone_names=['CC_Base_JawRoot','CC_Base_L_Eye','CC_Base_R_Eye']
    rows={}
    def add(channel,target,bone,axis,angle,location=(0,0,0),parent_cm=(0,0,0)):
        a=math.radians(angle)
        q=[math.cos(a/2),*[math.sin(a/2)*r for r in axis]]
        rows[channel]={'target':target,'bone':bone,'location':list(location),'quaternion_wxyz':q,
              'rotation_vector':[a*r for r in axis],'source_parent_cm':list(parent_cm)}
    jaw=bone_names[0]
    add('jawOpen','Jaw_Open',jaw,(0,0,1),30)
    add('jawForward','Jaw_Forward',jaw,(0,0,1),0,(0,.4,0),(0,.4,0))
    add('jawLeft','Jaw_L',jaw,(0,0,1),0,(.6,0,0),(0,0,.6))
    add('jawRight','Jaw_R',jaw,(0,0,1),0,(-.6,0,0),(0,0,-.6))
    for side,mark,other,bone in [('Left','L','R',bone_names[1]),('Right','R','L',bone_names[2])]:
        for direct,target,axis,ang in [('Up','Up',(1,0,0),20),('Down','Down',(-1,0,0),22),
              ('In',other,(0,0,1 if side=='Left' else -1),30),
              ('Out',mark,(0,0,-1 if side=='Left' else 1),40)]:
            add('eyeLook'+direct+side,'Eye_'+mark+'_Look_'+target,bone,axis,ang)
    targets=[r['target'] for r in rows.values()]+['Eye_Blink_L','Eye_Blink_R','Brow_Raise_Inner_L','Brow_Raise_Inner_R','Mouth_Smile_L','Mouth_Smile_R']
    if extended:targets += ['Mouth_Funnel_'+lip+'_'+s for lip in ('Up','Down') for s in ('L','R')]
    plan={'schema':'cc-authored-raw-correctives+log-rotation-v1','bones':sorted(bone_names),
          'profile':auto_profile(targets),'source_kind':'extended' if extended else 'standard','offsets':rows}
    return dict(schema=1, mode='authored-native', plan=plan, rig_key='a'*64, plan_sha256=digest(plan))


class MetadataAndNativePoseTests(unittest.TestCase):
    def test_validate_normalizes_both_real_profile_vocabularies_without_mutating_fixture(self):
        for profile in (False,True):
            with self.subTest(extended=profile):
                metadata=synthetic_metadata(profile);before=deepcopy(metadata)
                valid=native.validate_native_metadata(metadata)
                self.assertEqual(metadata,before)
                self.assertEqual(len(valid['offsets']),12)
                self.assertEqual(valid['source_kind'],'extended' if profile else 'standard')
                self.assertEqual(valid['profile'],metadata['plan']['profile'])
                for name,row in valid['offsets'].items():
                    self.assertAlmostEqual(sum(v*v for v in row['quaternion_wxyz']),1.)

    def test_invalid_or_tampered_metadata_fails_closed_even_with_recomputed_hash(self):
        def mutate(meta,case):
            p=meta['plan'];r=p['offsets']['jawOpen']
            if case=='checksum':meta['plan_sha256']='b'*64;return
            if case=='mode':meta['mode']='legacy'
            elif case=='schema_bool':meta['schema']=True
            elif case=='extra_field':meta['path']='not-supported'
            elif case=='rig_key':meta['rig_key']='wrong'
            elif case=='profile':p['source_kind']='extended'
            elif case=='body_bone':p['bones'][0]='CC_Base_Head';r['bone']='CC_Base_Head'
            elif case=='wrong_target':r['target']='Mouth_Smile_L'
            elif case=='wrong_bone':r['bone']='CC_Base_L_Eye'
            elif case=='missing_channel':p['offsets'].pop('eyeLookOutRight')
            elif case=='extra_channel':p['offsets']['other']=deepcopy(r)
            elif case=='quaternion':r['quaternion_wxyz']=[0,0,0,0]
            elif case=='redundant_log':r['rotation_vector']=[0,0,.9]
            elif case=='sign':r['quaternion_wxyz']=[-v for v in r['quaternion_wxyz']]
            elif case=='translation':p['offsets']['jawForward']['source_parent_cm']=[0,-.5,0]
            elif case=='custom_profile':p['profile']['bindings'][0]['amount']=.5
            elif case=='extra_plan_field':p['path']='not-supported'
            meta['plan_sha256']=digest(p)
        for case in ('checksum','mode','schema_bool','extra_field','rig_key','profile','body_bone','wrong_target','wrong_bone',
             'missing_channel','extra_channel','quaternion','redundant_log','sign','translation','custom_profile','extra_plan_field'):
            metadata=synthetic_metadata();mutate(metadata,case)
            with self.subTest(case=case),self.assertRaises(ValueError):native.validate_native_metadata(metadata)
        for field in ('location','source_parent_cm','rotation_vector','quaternion_wxyz'):
            metadata=synthetic_metadata();metadata['plan']['offsets']['jawOpen'][field][0]=float('nan')
            with self.subTest(field=field),self.assertRaises(ValueError):native.validate_native_metadata(metadata)

    def test_sample_fractional_native_rotations_mixed_order_and_neutral(self):
        p=native.validate_native_metadata(synthetic_metadata());jaw='CC_Base_JawRoot';left='CC_Base_L_Eye';right='CC_Base_R_Eye'
        for w in (0.,.1,.25,.5,.75,1.):
            result=native.sample_native(p,dict(jawOpen=w))
            self.assertEqual(set(result),{jaw,left,right})
            q=result[jaw]['rotation'];angle=2*math.degrees(math.atan2(q[3],q[0]))
            self.assertAlmostEqual(angle,30*w,places=10)
            self.assertEqual(result[left]['rotation'],[1.,0.,0.,0.])
            self.assertEqual(result[right]['location'],[0.,0.,0.])
        values=dict(eyeLookInLeft=.5,eyeLookUpLeft=.75,eyeLookDownRight=.3,jawOpen=.4,jawForward=.2,jawLeft=.5,jawRight=.5)
        out=native.sample_native(p,values)
        self.assertEqual(out,native.sample_native(p,dict(reversed(list(values.items())))))
        self.assertAlmostEqual(out[jaw]['location'][0],0.,places=12)
        self.assertAlmostEqual(out[jaw]['location'][1],.08,places=12)
        q=out[left]['rotation'];ang=math.sqrt((30*.5)**2+(20*.75)**2)
        self.assertAlmostEqual(2*math.degrees(math.acos(q[0])),ang,places=9)
        self.assertEqual(native.sample_native(p,{}),{n:dict(rotation=[1.,0.,0.,0.],location=[0.,0.,0.])for n in (jaw,left,right)})
        for invalid in (-.001,1.001,float('nan'),float('inf')):
            with self.subTest(weight=invalid),self.assertRaises(ValueError):native.sample_native(p,{'jawOpen':invalid})

    def test_apply_pose_atomic_preflight_and_unchanged_unrelated_bones(self):
        names=sorted(['CC_Base_JawRoot','CC_Base_L_Eye','CC_Base_R_Eye'])
        bones={n:SimpleNamespace(rotation_mode='XYZ',rotation_quaternion=[1,0,0,0],location=[0,0,0])for n in names+['CC_Base_Head','CC_Base_Teeth01']}
        arm=SimpleNamespace(pose=SimpleNamespace(bones=bones));p=native.validate_native_metadata(synthetic_metadata())
        out=native.sample_native(p,{'jawOpen':.5,'eyeLookUpLeft':.75})
        broken=deepcopy(out);broken[names[-1]]['location']=[0,0,float('nan')]
        baseline={n:deepcopy(b.__dict__)for n,b in bones.items()}
        with self.assertRaises(ValueError):native.apply_native(arm,broken)
        self.assertEqual({n:b.__dict__ for n,b in bones.items()},baseline)
        native.apply_native(arm,out)
        self.assertEqual(bones['CC_Base_Head'].__dict__,baseline['CC_Base_Head'])
        self.assertEqual(bones['CC_Base_Teeth01'].__dict__,baseline['CC_Base_Teeth01'])
        for n in names:
            self.assertEqual(bones[n].rotation_mode,'QUATERNION')
            self.assertEqual(bones[n].rotation_quaternion,out[n]['rotation'])
        native.apply_native(arm,native.sample_native(p,{}))
        for n in names:
            self.assertEqual(bones[n].rotation_quaternion,[1.,0.,0.,0.]);self.assertEqual(bones[n].location,[0.,0.,0.])



class NativeImportAndTrackTests(unittest.TestCase):
    def test_worker_native_import_is_explicit_bool_only_and_default_unchanged(self):
        from mocap.retarget import worker
        from io import StringIO
        from contextlib import redirect_stdout, redirect_stderr
        with TemporaryDirectory() as text:
            root=Path(text);calls=[]
            def invoke(mode,out,*args):
                calls.append((mode,args));(out/'import.json').write_text('{}',encoding='utf8')
            for i,flag in enumerate((None,False,True,'true',1,[],{})):
                request=root/f'request-{i}.json';out=root/f'out-{i}'
                job=dict(mode='import',file='synthetic.fbx',output=str(out))
                if flag is not None:job['cc_native_face']=flag
                request.write_text(json.dumps(job),encoding='utf8');calls.clear()
                with self.subTest(flag=flag),patch.object(worker,'invoke',side_effect=invoke),redirect_stdout(StringIO()),redirect_stderr(StringIO()):
                    if flag is not None and type(flag)is not bool:
                        with self.assertRaises(ValueError):worker.main(['--request',str(request)])
                        self.assertEqual(calls,[])
                        self.assertFalse((out/'complete.json').exists())
                    else:
                        worker.main(['--request',str(request)])
                        self.assertEqual(calls,[('import',('synthetic.fbx','--cc-native-face') if flag is True else ('synthetic.fbx',))])
                        self.assertTrue((out/'complete.json').is_file())

    def test_native_track_malformed_full_channels_and_range_fail_without_legacy_change(self):
        from mocap.retarget.blender_cc_native import read_native_track
        from mocap.retarget.blender_face import read_face_track
        from mocap.face_rig import CHANNELS
        base=np.linspace(0,1,3*len(CHANNELS),dtype=np.float32).reshape(3,len(CHANNELS))
        ch=np.asarray(CHANNELS)[::-1]
        with TemporaryDirectory() as text:
            p=Path(text)/'track.npz'
            np.savez(p,channels=ch,weights=base)
            names,valid=read_native_track(p,3)
            self.assertEqual(names,list(ch));np.testing.assert_array_equal(valid,base)
            for case in ('missing','duplicate','wrong-name','string-weight','nan','overflow','negative','bad-frames','object-channel','object-weight','wrong-rank'):
                channels=ch.copy();weights=base.copy()
                if case=='missing':channels=channels[:-1];weights=weights[:,:-1]
                elif case=='duplicate':channels[-1]=channels[0]
                elif case=='wrong-name':channels[-1]='not-a-channel'
                elif case=='string-weight':weights=weights.astype(str)
                elif case=='nan':weights[0,0]=float('nan')
                elif case=='overflow':weights[0,0]=1.01
                elif case=='negative':weights[0,0]=-.01
                elif case=='bad-frames':weights=weights[:-1]
                elif case=='object-channel':channels=channels.astype(object)
                elif case=='object-weight':weights=weights.astype(object)
                elif case=='wrong-rank':channels=channels[None,:]
                np.savez(p,channels=channels,weights=weights)
                with self.subTest(case=case),self.assertRaises(ValueError):read_native_track(p,3)
                if case in ('overflow','negative'):
                    _,old=read_face_track(p,3);np.testing.assert_array_equal(old,np.clip(weights,0,1))


class NativePreviewCacheTests(unittest.TestCase):
    def fixture(self,root):
        from mocap.retarget.face_preview import FILE, NATIVE_FILE
        from mocap.face_data import CHANNELS
        metadata=synthetic_metadata();summary=native.metadata_summary(metadata)
        (root/'mixamo-rig.json').write_text(json.dumps({'cc_native_face':metadata}),encoding='utf8')
        (root/'import.json').write_text(json.dumps({'kind':'mixamo','cc_native_face':summary}),encoding='utf8')
        for n in ('preview.npz', FILE, 'preview-frames.npy'):(root/n).write_bytes(('synthetic '+n).encode())
        plan=metadata['plan'];faces=plan['bones'];palette=['CC_Base_Head',*faces,'CC_Base_Hip']
        binding=np.repeat(np.eye(4)[None],3,axis=0);binding[:,0,3]=[.03,-.05,.05]
        ch=np.asarray(CHANNELS);raw=np.zeros((4,len(ch)),np.float32)
        raw[:,list(ch).index('jawOpen')]=[0.,.5,.9,0.]
        raw[:,list(ch).index('eyeLookInLeft')]=[0.,.6,0.,0.]
        mapping=[row['channel']for row in plan['profile']['bindings']]
        asset={'face_source_channels':np.asarray(mapping),'face_weights':raw[:,[list(ch).index(n)for n in mapping]].copy()}
        p=root/NATIVE_FILE
        h=lambda n:hashlib.sha256((root/n).read_bytes()).hexdigest()
        arrays=dict(schema=np.asarray(1),mode=np.asarray(metadata['mode']),rig_key=np.asarray(metadata['rig_key']),
          plan_sha256=np.asarray(metadata['plan_sha256']),palette_names=np.asarray(palette),face_bones=np.asarray(faces),
          face_ancestor=np.asarray(['','','']),bind_world=binding,face_native_values=raw,face_native_channels=ch,
          preview_sha256=np.asarray(h('preview.npz')),face_sha256=np.asarray(h(FILE)),frames_sha256=np.asarray(h('preview-frames.npy')))
        np.savez(p,**arrays)
        return metadata,p,arrays,asset,palette

    def test_native_preview_cache_matches_raw_rows_and_only_three_palette_rows_change(self):
        from mocap.retarget.face_preview import read_native_preview,patch_native_palette
        with TemporaryDirectory() as text:
            root=Path(text);meta,p,file,asset,palette=self.fixture(root)
            result=read_native_preview(root,4,len(palette)+1,asset)
            self.assertEqual(result['face_native_channels'],tuple(file['face_native_channels']))
            np.testing.assert_array_equal(result['face_native_values'],file['face_native_values'])
            d=result['cc_native_preview']['descriptor'];plan=result['cc_native_preview']['plan']
            base=np.repeat(np.eye(4,dtype=np.float32)[None],len(palette)+1,axis=0);base[:,1,3]=np.arange(len(base),dtype=np.float32)*.1
            before=base.copy();vals=dict(zip(result['face_native_channels'],result['face_native_values'][1]))
            samples=native.sample_native(plan,vals)
            out=patch_native_palette(base,d,samples)
            np.testing.assert_array_equal(base,before)
            fixed=[i for i in range(len(base)) if i not in d['rows'].values()]
            np.testing.assert_array_equal(out[fixed],base[fixed]);self.assertFalse(np.array_equal(out,base))
            # Independently expected rotation about jaw bind pivot; application basis applied exactly.
            q=samples['CC_Base_JawRoot']['rotation'];theta=math.radians(15.)
            self.assertAlmostEqual(q[0],math.cos(theta/2),places=7)
            R=np.array([[math.cos(theta),-math.sin(theta),0],[math.sin(theta),math.cos(theta),0],[0,0,1.]])
            C=d['C'];B=d['bind']['CC_Base_JawRoot'];i=d['rows']['CC_Base_JawRoot']
            D=np.eye(4);D[:3,:3]=R
            expected=base[i]@C@B@D@np.linalg.inv(B)@C.T
            np.testing.assert_allclose(out[i],expected,atol=2e-6)
            # Reset/off behavior is exact body, not an accumulating palette.
            np.testing.assert_array_equal(patch_native_palette(base,d,native.sample_native(plan,{})),base)
            np.testing.assert_array_equal(patch_native_palette(base,d,samples,enabled=False),base)
            broken=deepcopy(samples);broken['CC_Base_JawRoot']['location']=[0,float('nan'),0]
            with self.assertRaises(ValueError):patch_native_palette(base,d,broken)
            np.testing.assert_array_equal(base,before)

    def test_native_preview_bad_markers_bindings_shapes_and_track_fail_closed(self):
        from mocap.retarget.face_preview import read_native_preview,FILE
        for case in ('null_markers','missing_rig','missing_import','orphan','missing_cache','wrong_kind','rig_key','plan_hash','wrong_schema',
                     'wrong_palette','parent_cycle','singular_bind','nonaffine_bind','bad_channel_order','nan_weight','out_of_range',
                     'wrong_rows','extra_field','checksum','legacy_binding','different_mapping','different_shape_weights'):
            with self.subTest(case=case),TemporaryDirectory() as text:
                root=Path(text);meta,p,arrays,asset,palette=self.fixture(root)
                if case=='null_markers':
                    (root/'mixamo-rig.json').write_text('{"cc_native_face":null}',encoding='utf8')
                    (root/'import.json').write_text('{"kind":"mixamo","cc_native_face":null}',encoding='utf8')
                elif case=='missing_rig':(root/'mixamo-rig.json').write_text('{}',encoding='utf8')
                elif case=='missing_import':(root/'import.json').write_text('{"kind":"mixamo"}',encoding='utf8')
                elif case=='orphan':
                    (root/'mixamo-rig.json').write_text('{}',encoding='utf8');(root/'import.json').write_text('{}',encoding='utf8')
                elif case=='missing_cache':p.unlink()
                elif case=='wrong_kind':(root/'import.json').write_text(json.dumps({'kind':'pmx','cc_native_face':native.metadata_summary(meta)}),encoding='utf8')
                elif case=='rig_key':arrays['rig_key']=np.asarray('b'*64)
                elif case=='plan_hash':arrays['plan_sha256']=np.asarray('b'*64)
                elif case=='wrong_schema':arrays['schema']=np.asarray(2)
                elif case=='wrong_palette':arrays['palette_names'][1]='wrong'
                elif case=='parent_cycle':arrays['face_ancestor']=arrays['face_bones'].copy()
                elif case=='singular_bind':arrays['bind_world'][0,0,:]=0
                elif case=='nonaffine_bind':arrays['bind_world'][0,3,3]=2
                elif case=='bad_channel_order':arrays['face_native_channels']=arrays['face_native_channels'][::-1]
                elif case=='nan_weight':arrays['face_native_values'][0,0]=float('nan')
                elif case=='out_of_range':arrays['face_native_values'][0,0]=1.01
                elif case=='wrong_rows':arrays['face_native_values']=arrays['face_native_values'][:-1]
                elif case=='extra_field':arrays['extra']=np.zeros(1)
                elif case=='checksum':(root/FILE).write_bytes(b'tampered face asset')
                elif case=='legacy_binding':asset['face_binding_legacy']=True
                elif case=='different_mapping':asset['face_source_channels']=asset['face_source_channels'][::-1]
                elif case=='different_shape_weights':asset['face_weights'][0,0]=.8
                if case!='missing_cache':np.savez(p,**arrays)
                with self.assertRaises(ValueError):read_native_preview(root,4,len(palette)+1,asset)

    def test_ordinary_legacy_shape_preview_stays_ordinary_without_native_markers(self):
        from mocap.retarget.face_preview import read_native_preview
        with TemporaryDirectory() as text:
            root=Path(text);(root/'mixamo-rig.json').write_text('{"face_morphs":["jawOpen"]}',encoding='utf8')
            (root/'import.json').write_text('{"kind":"mixamo"}',encoding='utf8')
            self.assertEqual(read_native_preview(root,4,0,{}),{})

if __name__=='__main__':unittest.main()


