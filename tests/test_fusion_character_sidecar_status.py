"""Regression for character sidecar reporting and unavailable face take guard.
The actual Blender export/readback is covered separately by real-workflow evidence.
"""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch, Mock

from mocap import face_export
from mocap.retarget import worker


class CharacterSidecarStatus(unittest.TestCase):
    def test_worker_accepts_face_output_and_face_error_metadata(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            destination=root/'done'
            request=root/'request.json'
            request.write_text(json.dumps(dict(mode='export',output=str(destination),
                takes=[dict(source=str(root/'take'))], files=[str(root/'motion.fbx')],
                source_name='Manny',export_face=True,face_format='livelink_csv')),encoding='utf-8')
            def deliver(_rows,emit):
                emit('info',message='Exported face CSV',face_output='motion_face.csv')
                emit('info',message='Face export unavailable',face_error='unavailable')
                emit('info',face_error='Exported motion file is missing')
            with patch.object(worker,'export_takes'), patch.object(worker,'report') as report, \
                    patch.object(face_export,'publish',side_effect=deliver):
                worker.main(['--request',str(request)])
            self.assertTrue((destination/'complete.json').is_file())
            self.assertEqual(json.loads((destination/'complete.json').read_text())['files'],[str(root/'motion.fbx')])
            messages=[c.args[0] for c in report.call_args_list]
            for text in ('Exported face CSV','Face export unavailable','Exported motion file is missing','Complete'):
                self.assertIn(text,messages)


class FaceSidecarAvailability(unittest.TestCase):
    def test_empty_interval_warns_without_publishing_but_partial_remains_allowed(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);target=root/'motion.fbx'
            target.write_bytes(b'body remains')
            state={'frames':3,'fps':25.,'start':0.,'person_id':1}
            archive=SimpleNamespace(index={1:0},resolve=Mock(side_effect=lambda project, frame, **kw: (0,-1,frame)))
            row=dict(project=str(root),target=str(target),rig_name='Manny',face_format='livelink_csv')
            emitted=[]
            def emit(event,**fields):emitted.append((event,fields))
            with patch.object(face_export,'manifest',return_value=state), \
                    patch.object(face_export,'root_for',return_value=root), \
                    patch.object(face_export,'FaceArchive',return_value=archive), \
                    patch.object(face_export,'neutral_frames',return_value={}), \
                    patch.object(face_export,'regional_frames',return_value={}), \
                    patch.object(face_export,'write_sidecar',return_value=root/'face.csv') as write:
                face_export.publish([(row,None,False)],emit)
                self.assertFalse(write.called)
                self.assertIn('No face was tracked',emitted[-1][1]['face_error'])
                # Valid initial frame held through a missing interval remains
                # an explicit supported sample and the export path is unchanged.
                archive.resolve.side_effect=lambda project, frame, **kw: (0,0,frame)
                face_export.publish([(row,None,False)],emit)
                self.assertEqual(write.call_count,1)
                self.assertIn('face_output',emitted[-1][1])
            self.assertEqual(target.read_bytes(),b'body remains')


if __name__=='__main__':
    unittest.main()