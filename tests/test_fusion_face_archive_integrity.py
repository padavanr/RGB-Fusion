"""Archive boundary regressions: reject damaged expression data before cache/export."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
from mocap import face_capture
from mocap.face_data import CHANNELS, FILE, POINTS, FaceArchive, fingerprint, write
from mocap.face_export import character_weights, publish
from mocap.face_smoothing import prepare_archive


class FaceArchiveIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        media = self.root/'input.mp4'
        media.write_bytes(b'fixture only')
        info = dict(frames=5, fps=30., start=0.)
        (self.root/'project.json').write_text(json.dumps(info),encoding='utf8')
        self.arrays = dict(identity=fingerprint(self.root,media,info,{1:None}),
                           ids=np.array([1],np.int32), channels=np.array(CHANNELS),
                           values=np.full((1,5,52),.2,np.float32),
                           valid=np.array([[False,True,False,True,True]]),
                           offsets=np.zeros((1,5,len(POINTS),2),np.float32),
                           indices=np.zeros((len(POINTS),3),np.int32),
                           weights=np.tile(np.array([[.25,.25,.5]],np.float32),(len(POINTS),1)),
                           binding_type='smplh', capture_recipe=face_capture.CAPTURE_RECIPE)
        self.target = self.root/'proof.fbx'
        self.target.write_bytes(b'body fixture only')

    def test_valid_archive_and_legacy_integer_mask(self):
        for dtype in (bool,np.uint8):
            with self.subTest(dtype=dtype):
                write(self.root,**{**self.arrays,'valid':self.arrays['valid'].astype(dtype)})
                original=(self.root/FILE).read_bytes()
                archive=FaceArchive(self.root)
                np.testing.assert_array_equal(archive.valid,self.arrays['valid'])
                self.assertEqual(archive.valid.dtype,np.dtype(bool))
                _,weights=character_weights(self.root,False)
                np.testing.assert_array_equal(weights[0],0)
                np.testing.assert_array_equal(weights[2],weights[1])
                np.testing.assert_array_equal(weights[1],self.arrays['values'][0,1])
                with patch('mocap.face_runtime.setup') as setup:
                    self.assertEqual(face_capture.capture(self.root,{1},Mock()),(1,True))
                    setup.assert_not_called()
                self.assertEqual((self.root/FILE).read_bytes(),original)

    def test_corrupt_data_never_exports_or_uses_cached_success(self):
        edits={
            'NaN tracked coefficient':lambda a:a['values'].__setitem__((0,1,24),np.nan),
            'infinite coefficient':lambda a:a['values'].__setitem__((0,1,24),-np.inf),
            'out of range coefficient':lambda a:a['values'].__setitem__((0,1,24),20.),
            'NaN invalid coefficient':lambda a:a['values'].__setitem__((0,0,24),np.nan),
            'NaN offset':lambda a:a['offsets'].__setitem__((0,1,0,0),np.nan),
            'NaN barycentric':lambda a:a['weights'].__setitem__((0,0),np.nan),
            'negative mesh index':lambda a:a['indices'].__setitem__((0,0),-1),
            'floating mesh index':lambda a:a.update(indices=a['indices'].astype(float)+.5),
            'NaN mask':lambda a:a.update(valid=a['valid'].astype(float)*np.nan),
            'nonbinary integer mask':lambda a:a.update(valid=np.full(a['valid'].shape,2,np.uint8)),
            'string coefficient':lambda a:a.update(values=a['values'].astype('U20')),
            'string offset':lambda a:a.update(offsets=a['offsets'].astype('U20')),
            'nested person ID':lambda a:a.update(ids=a['ids'][:,None]),
            'scalar person ID':lambda a:a.update(ids=np.asarray(1)),
            'string person ID':lambda a:a.update(ids=np.asarray(['1'])),
        }
        for name,edit in edits.items():
            with self.subTest(name=name):
                arrays={k:v.copy() if isinstance(v,np.ndarray) else v for k,v in self.arrays.items()}
                edit(arrays);write(self.root,**arrays)
                prior=(self.root/FILE).read_bytes()
                with self.assertRaises(ValueError):FaceArchive(self.root)
                with self.assertRaises(ValueError):prepare_archive(self.root)
                with self.assertRaises(ValueError):character_weights(self.root,False)
                emit=Mock()
                publish([(dict(project=str(self.root),target=str(self.target),export_face=True,
                               face_format='livelink_csv'),None,False)],emit)
                self.assertFalse(any(self.root.glob('*_face*.csv')))
                self.assertTrue(any('face_error' in call.kwargs for call in emit.call_args_list))
                with patch('mocap.face_runtime.setup',side_effect=RuntimeError('test stop before detector')) as setup:
                    with self.assertRaisesRegex(RuntimeError,'test stop'):
                        face_capture.capture(self.root,{1},Mock())
                    setup.assert_called_once()
                self.assertEqual((self.root/FILE).read_bytes(),prior)


if __name__ == '__main__':
    unittest.main()
