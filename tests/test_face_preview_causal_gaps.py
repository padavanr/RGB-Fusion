"""Regression: CC native and ordinary live preview must match causal face export."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch, Mock

import numpy as np
from mocap.face_ui import FaceWorkspace, _causal_face_samples
from mocap.face_export import hold_missing


class CausalCharacterFacePreviewTest(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory();self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name).resolve()
        (self.root/'import.json').write_text('{"kind":"mixamo"}',encoding='utf8')
        (self.root/'mixamo-rig.json').write_text('{"face_morphs":["jawOpen","eyeBlinkLeft"]}',encoding='utf8')
        self.channels=['eyeBlinkLeft','jawOpen']
        self.values=np.array([[[.9,.8],[.8,.7],[.2,.7],[.1,.1],[.6,.3],[.9,.4]]],dtype=np.float32)
        # Source valid 2 and 4; take begins one frame before archive and extends
        # two after it: pre-capture + leading missing + gap + trailing missing.
        self.archive=SimpleNamespace(root=self.root,info=dict(start=0.,fps=25.),index={1:0},
            channels=self.channels,held=np.array([[-1,-1,2,2,4,4]]),values=self.values)
        self.cache=SimpleNamespace(archive=self.archive,closed=False,generation=1,key=(self.root,))
        self.owner=SimpleNamespace(track_face=Mock(),_face_playback=self.cache,log=Mock())
        self.owner.track_face.isChecked.return_value=True
        self.owner._native_character_face_draw=lambda *a:FaceWorkspace._native_character_face_draw(self.owner,*a)
        self.take=dict(source=str(self.root));self.state=dict(frames=9,start=-.04,fps=25.,person_id=1)
        self.map=[1,0,1]
        self.raw=[None,None,None,self.values[0,2],self.values[0,2],self.values[0,4],self.values[0,4],None,None]
        self.expected=hold_missing(self.raw,2)
        self.manifest=patch('mocap.face_ui.manifest',return_value=self.state)
        self.root_for=patch('mocap.face_ui.root_for',return_value=self.root)
        for obj in (self.manifest,self.root_for):
            obj.start();self.addCleanup(obj.stop)

    def packet(self,data,frame):
        return FaceWorkspace.character_face_draw(self.owner,None,self.take,data,frame)

    def ordinary(self,baked=None,explicit=True):
        weights=self.expected[:,self.map].copy() if baked is None else baked.copy()
        asset=dict(key=str(self.root),face_weights=weights)
        if explicit:asset['face_source_channels']=np.array([self.channels[i] for i in self.map])
        return dict(asset=asset,body=object())

    def test_causal_indices_never_use_negative_as_last_or_borrow_future(self):
        x=np.array([-1,-1,2,2,-1,4,-1])
        np.testing.assert_array_equal(_causal_face_samples(x),[-1,-1,2,2,2,4,4])
        np.testing.assert_array_equal(x,[-1,-1,2,2,-1,4,-1])
        np.testing.assert_array_equal(_causal_face_samples(np.array([-1,-1])),[-1,-1])

    def test_native_and_ordinary_live_rows_match_export_all_gaps(self):
        ordinary=self.ordinary()
        native=dict(asset=dict(key=str(self.root),face_native_values=self.expected.copy(),
            face_native_channels=tuple(self.channels),cc_native_preview=dict(morph_ids=self.map),
            face_weights=self.expected[:,self.map].copy()),body=object())
        for data in (ordinary,native):
            old=data['asset']['face_weights'].copy()
            for frame in range(9):
                out=self.packet(data,frame)
                np.testing.assert_array_equal(out['asset']['face_weights'][frame],self.expected[frame,self.map])
                self.assertIs(out['body'],data['body'])
                if data is native:np.testing.assert_array_equal(out['native_face_row'],self.expected[frame])
            np.testing.assert_array_equal(data['asset']['face_weights'],old)
            self.owner.track_face.isChecked.return_value=False
            out=self.packet(data,5);self.assertFalse(out['asset']['face_weights'].any())
            if data is native:self.assertFalse(out['native_face_row'].any())
            self.owner.track_face.isChecked.return_value=True

    def test_legacy_exact_neutral_or_historical_prefix_binds_but_live_is_causal(self):
        old=self.expected.copy();old[:3]=old[3]
        for saved in (self.expected,old):
            data=self.ordinary(baked=saved,explicit=False)
            with patch('mocap.retarget.face_preview.save_legacy_binding',return_value=True) as persist:
                first=self.packet(data,0);np.testing.assert_array_equal(first['asset']['face_weights'][0],0.)
                np.testing.assert_array_equal(self.packet(data,5)['asset']['face_weights'][5],self.expected[5])
                persist.assert_called_once_with(self.root,tuple(self.channels))
            np.testing.assert_array_equal(data['asset']['face_weights'],saved)
        # Arbitrary wrong missing prefix or changed observed row must not prove
        # a legacy mapping. Reopen logic preserves the old saved cache.
        for corrupt in ('prefix','observed'):
            saved=old.copy()
            saved[0 if corrupt=='prefix' else 5]=[.45,.84]
            data=self.ordinary(baked=saved,explicit=False)
            with patch('mocap.retarget.face_preview.save_legacy_binding') as persist:
                self.assertIs(self.packet(data,0),data)
                self.assertIs(self.packet(data,4),data)
                persist.assert_not_called()

    def test_matching_all_missing_live_is_neutral_but_portable_cache_preserved(self):
        data=self.ordinary(baked=np.full((9,3),.8,np.float32))
        self.archive.held[:]=-1
        self.cache.generation+=1
        for frame in (0,3,7):
            self.assertFalse(self.packet(data,frame)['asset']['face_weights'][frame].any())
        self.cache.archive=None;self.cache.generation+=1
        self.assertIs(self.packet(data,4),data)
        np.testing.assert_array_equal(data['asset']['face_weights'],np.full((9,3),.8,np.float32))
