
"""Read-only support-height preflight. Synthetic arrays and temporary metadata only."""
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

from mocap.result_artifacts import file_stat
from mocap.support_height_preflight import inspect_edges, review


class SupportHeightPreflightTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.project = Path(tmp.name)
        self.archive = self.project/'corrected_initial_contacts.npz'
        self.receipt = self.project/'corrected_initial_correction.json'
        self.source = self.project/'corrected_initial_sources.json'
        self.state = self.project/'footlock_initial_state.json'
        self.indices = np.arange(12, dtype=np.int64)
        self.targets = np.zeros((12,2,3))
        self.segments = np.array([[0,0,12,0,0,0],[1,0,12,0,0,0]], dtype=float)
        self.sources = {'motion.pt':[1,1]}
        self.source.write_text(json.dumps(self.sources), encoding='utf-8')
        self.report = dict(version=9,frames=12,fps=25.,contact_revision=None,
                           mode='multi_level',options={'foot_lock':True})
        self.info = dict(mode='multi_level',revision=None,applied_revision=None,
                         context=dict(frames=12,fps=25.,sources=self.sources),
                         levels=[[[0,12,0.]],[[0,12,0.]]])
        self.save_archive()
        # A current motion result is tested by its own suite; this test targets
        # only preflight's review and independent receipt/archive validation.
        current = patch('mocap.motion_tools.result_is_current', return_value=True)
        self.addCleanup(current.stop)
        self.current = current.start()

    def save_receipt(self, value=None):
        self.report['contacts_stat'] = file_stat(self.archive)
        self.receipt.write_text(json.dumps(self.report if value is None else value),encoding='utf-8')

    def save_archive(self, **kw):
        arrays = dict(anchor_frames=self.indices,anchor_trajectory=self.targets,segments=self.segments)
        np.savez_compressed(self.archive,**{**arrays,**kw})
        self.save_receipt()

    def inspect(self, first=3, end=8, h=.46, sides=(0,1), indices=None, targets=None, segments=None):
        return inspect_edges(self.indices if indices is None else indices,
                             self.targets if targets is None else targets,
                             self.segments if segments is None else segments,
                             12,25.,sides,first,end,h)

    def call(self, *, info=None, base='initial', height=.46):
        return review(self.project,base,self.info if info is None else info,
                      (0,1),3,8,height,lambda english,_:english)

    def snapshot(self):
        return {p.name:(p.read_bytes(),p.stat().st_mtime_ns) for p in self.project.iterdir()}

    def unavailable(self, text):
        self.assertTrue('No current' in text or 'Exact applied targets unavailable' in text,
                        text)
        self.assertNotIn('No new large target step',text)

    def test_adjacent_edges_are_one_based_signed_and_exact(self):
        found,missing = self.inspect()
        self.assertFalse(missing)
        self.assertEqual([x[:3] for x in found],[(0,3,4),(1,3,4),(0,8,9),(1,8,9)])
        np.testing.assert_allclose([x[4] for x in found],[.46,.46,-.46,-.46])

    def test_adjacent_separate_locks_supported_but_overlap_invalid(self):
        segments = np.array([[0,0,3,0,0,0],[0,3,12,0,0,0]],dtype=float)
        self.assertEqual([x[:3] for x in self.inspect(segments=segments)[0]],
                         [(0,3,4),(0,8,9)])
        segments[0,2]=4
        with self.assertRaises(ValueError):
            self.inspect(segments=segments)

    def test_sparse_locked_boundary_retains_unknown(self):
        indices=np.delete(self.indices,7)
        found,missing=self.inspect(indices=indices,targets=self.targets[indices])
        self.assertEqual([x[:3] for x in found],[(0,3,4),(1,3,4)])
        self.assertEqual(missing,[(0,8,9),(1,8,9)])

    def test_edit_in_flight_creates_no_contact(self):
        seg=np.array([[0,3,8,0,0,0]],dtype=float)
        self.assertEqual(self.inspect(segments=seg),([],[]))

    def test_inner_edit_preserves_authored_height_outside(self):
        old=self.targets.copy()
        old[1:10,:,1]=.46
        found,_=self.inspect(h=.86,targets=old)
        self.assertEqual(len(found),4)
        np.testing.assert_allclose([x[-1] for x in found],[.4,.4,-.4,-.4])

    def test_already_applied_height_is_not_a_new_step(self):
        old=self.targets.copy()
        old[3:8,:,1]=.46
        self.assertEqual(self.inspect(targets=old),([],[]))

    def test_invalid_inputs_rejected(self):
        for kwargs in (dict(h=True),dict(h=21),dict(h=float('inf')),dict(first=-1),dict(sides=(2,)),
                       dict(indices=self.indices[::-1]),dict(targets=self.targets.astype(str)),
                       dict(targets=np.full_like(self.targets,np.nan))):
            with self.subTest(kwargs=list(kwargs)),self.assertRaises(ValueError):
                self.inspect(**kwargs)

    def test_review_is_read_only(self):
        before=self.snapshot()
        self.assertIn('Left: 3\u21924',self.call())
        self.assertIn('Right: 8\u21929',self.call())
        self.assertIn('Nothing saved',self.call())
        self.assertIn('cannot be predicted',self.call(height=None))
        self.assertIn('supports only',self.call(base='footmr_initial'))
        self.assertEqual(self.snapshot(),before)

    def test_stale_context_fails_even_without_manual_revision(self):
        for kw in (dict(frames=13),dict(fps=60.),dict(sources={'motion.pt':[1,2]})):
            with self.subTest(kw=kw):
                self.unavailable(self.call(info={**self.info,'context':{**self.info['context'],**kw}}))
        self.unavailable(self.call(info={k:v for k,v in self.info.items() if k!='revision'}))

    def test_malformed_receipt_and_options_fail_closed(self):
        for malformed in ([],None,True,'invalid',{'options':[]}):
            with self.subTest(malformed=malformed):
                self.receipt.write_text(json.dumps(malformed),encoding='utf-8')
                self.unavailable(self.call())

    def test_malformed_contact_state_fails_closed(self):
        for malformed in ([],None,True,'invalid'):
            with self.subTest(malformed=malformed):
                self.state.write_text(json.dumps(malformed),encoding='utf-8')
                self.unavailable(self.call())

    def test_stale_stat_and_current_result(self):
        self.archive.write_bytes(self.archive.read_bytes()+b'x')
        self.unavailable(self.call())
        self.save_archive()
        self.current.return_value=False
        self.unavailable(self.call())

    def test_receipt_replaced_mid_review(self):
        def replace(*_):
            self.receipt.write_bytes(self.receipt.read_bytes()+b' ')
            return True
        self.current.side_effect=replace
        self.unavailable(self.call())

    def test_corrupt_archive_stamped_current(self):
        self.archive.write_bytes(b'not a zip')
        self.save_receipt()
        self.unavailable(self.call())

    def test_deflate_corruption_with_valid_stamp(self):
        with zipfile.ZipFile(self.archive) as z:
            item=z.getinfo('anchor_trajectory.npy')
        raw=bytearray(self.archive.read_bytes())
        # Local ZIP header length (fixed 30 bytes + filename + local extra).
        # Deflate block type 3 (bits 1-2 == 11) is explicitly invalid.
        offset=item.header_offset
        name_size=int.from_bytes(raw[offset+26:offset+28],'little')
        extra_size=int.from_bytes(raw[offset+28:offset+30],'little')
        first=offset+30+name_size+extra_size
        raw[first]=7
        self.archive.write_bytes(raw)
        self.save_receipt()
        self.unavailable(self.call())

    def test_unsupported_archive_compression_refused(self):
        with zipfile.ZipFile(self.archive) as z:
            contents={n:z.read(n) for n in z.namelist()}
        with zipfile.ZipFile(self.archive,'w',compression=zipfile.ZIP_BZIP2) as z:
            for n,payload in contents.items():z.writestr(n,payload)
        self.save_receipt()
        self.unavailable(self.call())


    def test_npy_header_cannot_claim_unbacked_large_allocation(self):
        header=io.BytesIO()
        np.lib.format.write_array_header_1_0(header,dict(shape=(1_000_000_000,2,3),
                                                        fortran_order=False,descr='<f4'))
        with zipfile.ZipFile(self.archive) as z:
            contents={n:z.read(n) for n in z.namelist()}
        with zipfile.ZipFile(self.archive,'w') as z:
            for n,payload in contents.items():
                z.writestr(n,header.getvalue() if n=='anchor_trajectory.npy' else payload)
        self.save_receipt()
        self.unavailable(self.call())

    def test_current_same_revision_with_different_levels_is_stale(self):
        segments=self.segments.copy()
        segments[0,4]+=.2
        self.save_archive(segments=segments)
        self.unavailable(self.call())

    def test_missing_exact_sample_is_reported_not_guessed(self):
        idx=np.delete(self.indices,7)
        self.save_archive(anchor_frames=idx,anchor_trajectory=self.targets[idx])
        self.assertIn('archive missing an exact sample; not checked',self.call())


if __name__ == '__main__':
    unittest.main()
