"""CPU/offscreen regression checks for portrait capture, CC sidecars and live morph playback."""
from copy import deepcopy
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from mocap import face_capture as capture
from mocap.face_data import CHANNELS, FILE, POINTS, FaceArchive, fingerprint, write


class PortraitTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((720, 1280, 3), np.uint8)
        az = np.linspace(0, 2*np.pi, 478, endpoint=False)
        self.raw = np.stack((640+220*np.cos(az),360+245*np.sin(az),0*az),axis=1)
        self.raw[1,:2] = (640,360)
        self.raw[33,:2] = (520,300)
        self.raw[263,:2] = (760,300)
        self.box = np.array([350,80,930,660],dtype=float)

    def test_portrait_requires_large_complete_single_actor_geometry(self):
        self.assertTrue(capture.portrait_geometry(self.raw,self.image,self.box,None,np))
        center=np.array([640,360,0])
        small=(self.raw-center)*.3+center
        self.assertFalse(capture.portrait_geometry(small,self.image,self.box,None,np))
        outside=self.raw+np.array([-580,0,0])
        self.assertFalse(capture.portrait_geometry(outside,self.image,self.box,None,np))
        self.assertFalse(capture.portrait_geometry(self.raw,self.image,
                         np.array([0,0,460,720],dtype=float),None,np))
        self.assertFalse(capture.portrait_geometry(self.raw,self.image,None,
                         (np.array([0,0]),100),np))
        invalid=self.raw.copy();invalid[33,:2]=invalid[263,:2]
        self.assertFalse(capture.portrait_geometry(invalid,self.image,self.box,None,np))
        self.assertFalse(capture.portrait_geometry(self.raw,self.image,
                         np.array([350,80,350,660],dtype=float),None,np))

    def test_read_face_strict_scout_rejects_multiple_and_malformed_detections(self):
        mp=SimpleNamespace(Image=Mock(),ImageFormat=SimpleNamespace(SRGB=1))
        cv=SimpleNamespace(resize=Mock(return_value=self.image),cvtColor=Mock(return_value=self.image),
                           COLOR_BGR2RGB=1)
        raw=(self.raw/np.array([1280,720,1280]))
        landmarks=[SimpleNamespace(x=x,y=y,z=z) for x,y,z in raw]
        score=[SimpleNamespace(category_name='jawOpen',score=.5)]
        detect=Mock(return_value=SimpleNamespace(face_landmarks=[landmarks],face_blendshapes=[score]))
        row=capture.read_face(self.image,(0,0,1280,720),detect,mp,cv,np,single=True)
        self.assertIsNotNone(row)
        np.testing.assert_allclose(row[0],self.raw,atol=.0002)
        detect.return_value.face_landmarks=[landmarks,landmarks]
        detect.return_value.face_blendshapes=[score,score]
        self.assertIsNone(capture.read_face(self.image,(0,0,1280,720),detect,mp,cv,np,single=True))
        # The existing deliberately non-portrait detection retains its behavior.
        self.assertIsNotNone(capture.read_face(self.image,(0,0,1280,720),detect,mp,cv,np))
        detect.return_value.face_landmarks=[landmarks[:-1]]
        detect.return_value.face_blendshapes=[score]
        self.assertIsNone(capture.read_face(self.image,(0,0,1280,720),detect,mp,cv,np,single=True))
        detect.return_value.face_landmarks=[landmarks]
        detect.return_value.face_blendshapes=[score,score]
        self.assertIsNone(capture.read_face(self.image,(0,0,1280,720),detect,mp,cv,np,single=True))

    def test_portrait_requires_scout_confirmation_and_independent_video_timestamp(self):
        stream,scout=Mock(),Mock()
        tracker=capture.PortraitTracker(stream,scout)
        payload=(self.raw,'expression')
        def read(patch,place,detect,mp,cv,np,*,single=False):
            self.assertTrue(single)
            detect('rgb')
            return payload
        with patch.object(capture,'read_face',side_effect=read) as mock:
            self.assertIsNone(tracker.read(self.image,self.box,None,1,25,None,None,np))
            mock.assert_not_called()
            self.assertIsNotNone(tracker.read(self.image,self.box,None,12,25,None,None,np))
            self.assertTrue(tracker.active)
            stream.detect_for_video.assert_called_once_with('rgb',480)
            scout.detect.assert_called_once_with('rgb')
        with patch.object(capture,'read_face',return_value=None):
            self.assertIsNone(tracker.read(self.image,self.box,None,13,25,None,None,np))
            self.assertFalse(tracker.active)
            self.assertEqual(stream.detect_for_video.call_count,1)
        # Scout and stream shifted to different faces but within the broad box.
        tracker.active=True
        shifted=self.raw+np.array([130,0,0])
        with patch.object(capture,'read_face',side_effect=[payload,(shifted,'wrong actor')]):
            self.assertIsNone(tracker.read(self.image,None,None,14,25,None,None,np))
            self.assertFalse(tracker.active)

    def test_capture_recipe_only_affects_explicit_retrack_not_legacy_archive_read(self):
        with TemporaryDirectory() as text:
            root=Path(text);info=dict(frames=4,fps=25.,start=0.)
            media=root/'input.mp4';media.write_bytes(b'test-only-video')
            (root/'project.json').write_text(json.dumps(info),encoding='utf8')
            arrays=dict(identity=fingerprint(root,media,info,{1:None}),
                        ids=np.array([1]),channels=np.asarray(CHANNELS),valid=np.ones((1,4),bool),
                        values=np.zeros((1,4,len(CHANNELS)),dtype=np.float32),
                        offsets=np.zeros((1,4,len(POINTS),2),dtype=np.float32),
                        indices=np.zeros((len(POINTS),3),np.int32),weights=np.zeros((len(POINTS),3)),
                        binding_type='test',capture_options=np.array([],dtype=str))
            write(root,**arrays)
            before=(root/FILE).read_bytes()
            self.assertEqual(FaceArchive(root).ids,[1])
            with patch('mocap.face_runtime.setup',side_effect=RuntimeError('test stop')) as setup:
                with self.assertRaisesRegex(RuntimeError,'test stop'):
                    capture.capture(root,{1},Mock())
                setup.assert_called_once()
            self.assertEqual((root/FILE).read_bytes(),before)
            write(root,**arrays,capture_recipe=np.asarray(capture.CAPTURE_RECIPE))
            with patch('mocap.face_runtime.setup') as setup:
                self.assertEqual(capture.capture(root,{1},Mock()),(1,True))
                setup.assert_not_called()


class LivePreviewTests(unittest.TestCase):
    def test_saved_channel_binding_selects_timestamp_and_refreshes_same_frame_without_body_mutation(self):
        from mocap.face_ui import FaceWorkspace
        with TemporaryDirectory() as text:
            folder=Path(text);source=folder/'take';source.mkdir()
            rig=folder/'rig';rig.mkdir()
            (rig/'import.json').write_text('{"kind":"mixamo"}',encoding='utf8')
            (rig/'mixamo-rig.json').write_text('{"face_morphs":["jawOpen","eyeBlinkLeft"]}',encoding='utf8')
            values=np.array([[[.0,.1],[.2,.3],[.4,.5],[.6,.7],[.8,.9]]],dtype=np.float32)
            baked=np.zeros((3,3),dtype=np.float32)
            body=np.eye(4,dtype=np.float32)
            asset=dict(key=str(rig),face_weights=baked,face_source_channels=np.array(['jawOpen','eyeBlinkLeft','jawOpen']),vertices=body)
            data={'asset':asset,'body_palette':body}
            archive=SimpleNamespace(root=source.resolve(),info={'start':0.,'fps':25.},index={1:0},
                                    channels=['eyeBlinkLeft','jawOpen'],held=np.array([[0,1,1,3,4]]),
                                    values=values)
            cache=SimpleNamespace(archive=archive,closed=False,generation=1)
            owner=SimpleNamespace(track_face=Mock(),_face_playback=cache,log=Mock())
            owner.track_face.isChecked.return_value=True
            take={'source':str(source)}
            info=dict(frames=3,fps=25.,start=.04,person_id=1)
            with patch('mocap.face_ui.manifest',return_value=info) as manifest,patch('mocap.face_ui.root_for',return_value=source):
                current=FaceWorkspace.character_face_draw(owner,None,take,data,2)
                np.testing.assert_array_equal(current['asset']['face_weights'][2],values[0,3,[1,0,1]])
                self.assertEqual(current['asset']['face_weights'].strides[0],0)
                self.assertIs(current['body_palette'],body)
                self.assertIs(current['asset']['vertices'],body)
                other=FaceWorkspace.character_face_draw(owner,None,take,data,0)
                np.testing.assert_array_equal(other['asset']['face_weights'][0],values[0,1,[1,0,1]])
                manifest.assert_called_once()
                archive.values=1-values;cache.generation+=1
                refresh=FaceWorkspace.character_face_draw(owner,None,take,data,2)
                np.testing.assert_array_equal(refresh['asset']['face_weights'][2],archive.values[0,3,[1,0,1]])
                self.assertEqual(manifest.call_count,2)
                owner.track_face.isChecked.return_value=False
                muted=FaceWorkspace.character_face_draw(owner,None,take,data,2)
                np.testing.assert_array_equal(muted['asset']['face_weights'],baked)
                self.assertIs(asset['face_weights'],baked)
                np.testing.assert_array_equal(asset['face_weights'],np.zeros_like(baked))

    def test_legacy_binding_requires_exact_baked_capture_and_mismatch_preserves_it(self):
        from mocap.face_ui import FaceWorkspace
        with TemporaryDirectory() as text:
            root=Path(text)
            (root/'import.json').write_text('{"kind":"mixamo"}',encoding='utf8')
            (root/'mixamo-rig.json').write_text('{"face_morphs":["jawOpen","eyeBlinkLeft"]}',encoding='utf8')
            values=np.array([[[.1,.2],[.4,.6],[.8,.3]]],dtype=np.float32)
            archive=SimpleNamespace(root=root.resolve(),info={'start':0.,'fps':25.},index={1:0},
                                    channels=['eyeBlinkLeft','jawOpen'],held=np.array([[0,1,2]]),values=values)
            cache=SimpleNamespace(archive=archive,closed=False,generation=1)
            owner=SimpleNamespace(track_face=Mock(),_face_playback=cache,log=Mock())
            owner.track_face.isChecked.return_value=True
            take={'source':str(root)}
            info=dict(frames=3,fps=25.,start=0.,person_id=1)
            data=dict(asset=dict(key=str(root),face_weights=values[0].copy()))
            with patch('mocap.face_ui.manifest',return_value=info),patch('mocap.face_ui.root_for',return_value=root):
                first=FaceWorkspace.character_face_draw(owner,None,take,data,1)
                self.assertIsNot(first,data)
                np.testing.assert_array_equal(first['asset']['face_weights'][1],values[0,1])
                wrong=dict(asset=dict(key=str(root),face_weights=np.zeros_like(values[0])))
                result=FaceWorkspace.character_face_draw(owner,None,take,wrong,1)
                self.assertIs(result,wrong)
                again=FaceWorkspace.character_face_draw(owner,None,take,wrong,2)
                self.assertIs(again,wrong)
                owner.log.append.assert_called_once()
                # Once exact original mapping was established, edits use the
                # same mapping even though capture weights no longer match.
                archive.values=1-values;cache.generation+=1
                changed=FaceWorkspace.character_face_draw(owner,None,take,data,1)
                np.testing.assert_array_equal(changed['asset']['face_weights'][1],archive.values[0,1])

    def test_gl_same_asset_key_updates_face_pointer_without_releasing_buffers(self):
        from mocap.character_gl import CharacterRenderer
        old=np.zeros((3,2),dtype=np.float32)
        new=np.ones((3,2),dtype=np.float32)
        owner=SimpleNamespace(asset_key='stable mesh',face_weights=old,release_buffers=Mock())
        CharacterRenderer.load(owner,{'key':'stable mesh','face_weights':new},5)
        self.assertIs(owner.face_weights,new)
        owner.release_buffers.assert_not_called()

    def test_early_retarget_allocates_neutral_face_preview_only_for_mapped_morph_rig(self):
        from mocap.retarget.worker import preview_face_weights
        with TemporaryDirectory() as text:
            root=Path(text); project=root/'project';project.mkdir()
            (project/'project.json').write_text('{"frames":7}',encoding='utf8')
            rig=root/'rig';rig.mkdir()
            (rig/'import.json').write_text('{"kind":"mixamo"}',encoding='utf8')
            (rig/'mixamo-rig.json').write_text('{"face_morphs":["jawOpen","eyeBlinkLeft"]}',encoding='utf8')
            with patch('mocap.face_data.root_for',return_value=project):
                result=preview_face_weights(project,rig)
                self.assertEqual(len(result),1)
                with np.load(result[0],allow_pickle=False) as data:
                    self.assertEqual(data['weights'].shape,(7,52))
                    np.testing.assert_array_equal(data['weights'],0)
                (rig/'mixamo-rig.json').write_text('{"face_morphs":["unmapped"]}',encoding='utf8')
                self.assertEqual(preview_face_weights(project,rig),())
                (rig/'import.json').write_text('{"kind":"pmx"}',encoding='utf8')
                self.assertEqual(preview_face_weights(project,rig),())


class SidecarValidationTests(unittest.TestCase):
    def test_exact_schema_has_12_controls_and_rejects_bad_metadata(self):
        from mocap.retarget.cc_jaw_morphs import read_expressions
        with TemporaryDirectory() as text:
            obj=Path(text)/'Synthetic_CC4.fbx'
            path=obj.with_suffix('.json')
            names=['CC_Base_Body','CC_Base_Eye','CC_Base_Teeth','CC_Base_Tongue']
            rows=[];controls={}
            def add(channel,target,bone,delta,quat):
                rows.append(dict(channel=channel,target=target,kind='morph',amount=1.))
                controls[target]={'Bones':{bone:dict(Translate=delta,Rotation=quat)}}
            a=math.radians(30)/2
            add('jawOpen','Jaw_Open','CC_Base_JawRoot',[0,0,0],[0,0,math.sin(a),math.cos(a)])
            for channel,target,delta in [('jawForward','Jaw_Forward',[0,.4,0]),
                       ('jawLeft','Jaw_L',[0,0,.4]),('jawRight','Jaw_R',[0,0,-.4])]:
                add(channel,target,'CC_Base_JawRoot',delta,[0,0,0,1])
            for side,bone in [('Left','CC_Base_L_Eye'),('Right','CC_Base_R_Eye')]:
                for direct in ('Up','Down','In','Out'):
                    add('eyeLook'+direct+side,'Eye_'+side+'_'+direct,bone,[0,0,0],[math.sin(a),0,0,math.cos(a)])
            valid={obj.stem:{'Object':{obj.stem:dict(Generation='RL_CC3_Plus',ExpressionSet='4',
                                                   Meshes={name:{} for name in names},Expression=controls)}}}
            self.assertIsNone(read_expressions(obj,'standard',names,rows))
            path.write_text(json.dumps(valid),encoding='utf8')
            self.assertEqual(len(read_expressions(obj,'standard',names,rows)),12)
            for mutation in ('profile','bone','quaternion','non_finite','duplicate'):
                bad=deepcopy(valid); entry=bad[obj.stem]['Object'][obj.stem]
                jaw=entry['Expression']['Jaw_Open']['Bones']['CC_Base_JawRoot']
                if mutation=='profile':entry['ExpressionSet']='3'
                if mutation=='bone':entry['Expression']['Jaw_Open']['Bones']['CC_Base_Head']=deepcopy(jaw)
                if mutation=='quaternion':jaw['Rotation']=[0,0,0,0]
                if mutation=='non_finite':jaw['Translate']=[float('nan'),0,0]
                raw=json.dumps(bad) if mutation!='duplicate' else '{"duplicate":1,"duplicate":2}'
                path.write_text(raw,encoding='utf8')
                with self.subTest(mutation=mutation),self.assertRaises((ValueError,KeyError)):
                    read_expressions(obj,'standard',names,rows)


if __name__=='__main__':
    unittest.main()
