"""Regression contracts for portable caches, workspace preflight and batch export rollback."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from mocap import cache_compat,paths,project_workspace as workspace,workflow_jobs as jobs
from mocap.result_artifacts import file_stat


class ExactCacheTests(unittest.TestCase):
    def test_equal_source_digest_with_different_timestamp(self):
        with tempfile.TemporaryDirectory() as text:
            root=Path(text);code=root/'mocap';code.mkdir();file=code/'math.py';file.write_bytes(b'editor math')
            old=file_stat(file);sha=hashlib.sha256(file.read_bytes()).hexdigest()
            record={'code_stats':{'math.py':[old[0],old[1]-1000000000]},'code':{'math.py':sha}}
            with patch.object(paths,'ROOT',root):
                self.assertTrue(cache_compat.code_stats_current(record))
                self.assertFalse(cache_compat.code_stats_current({**record,'code':{}}))
                file.write_bytes(b'changed math')
                self.assertFalse(cache_compat.code_stats_current(record))

    def test_reviewed_pair_only_when_content_matches(self):
        with tempfile.TemporaryDirectory() as text:
            root=Path(text);code=root/'mocap';code.mkdir();file=code/'math.py';file.write_bytes(b'updated')
            sha=hashlib.sha256(file.read_bytes()).hexdigest()
            record={'code_stats':{'math.py':[0,0]},'code':{'math.py':'old'}}
            with patch.object(paths,'ROOT',root),patch.dict(cache_compat.COMPATIBLE_CODE,{'math.py':{'old':sha}}):
                self.assertTrue(cache_compat.code_stats_current(record))
                record['code']['math.py']='different'
                self.assertFalse(cache_compat.code_stats_current(record))


class WorkspaceViewTests(unittest.TestCase):
    def test_invalid_workspace_views_fail_before_lookup(self):
        for view in ({'camera':{'pan':[1,2]}},{'camera':{'distance':'bad'}},{'camera':{'distance':0}},
                     {'source_time':10**400},{'source_time':'bad'},{'trim_time':[1]},{'trim_time':[2,1]},[],False):
            with self.subTest(view=view),tempfile.TemporaryDirectory() as text:
                p=Path(text);value={'workspace_version':2,'active_model':'flowhmr','models':{'flowhmr':{'view':view}}}
                data=json.dumps(value).encode();(p/'project.json').write_bytes(data)
                with self.assertRaises(ValueError):workspace.read(p)
                self.assertEqual((p/'project.json').read_bytes(),data)

    def test_camera_fields_are_limited_and_validated_as_group(self):
        result=workspace.validated_camera({'update':0,'unrecognized':[1,2],'pan':[1,2,3],'distance':2})
        self.assertEqual(result,{'pan':[1.,2.,3.],'distance':2.})
        for bad in ([1,2],[[1],2,3],[True,0,0],[float('inf'),0,0]):
            with self.assertRaises(ValueError):workspace.validated_camera({'pan':bad})


class SourceBatchTransactionTests(unittest.TestCase):
    def fixture(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup);p=Path(tmp.name)
        rows=[(p/'new-a',p/'old-a',True),(p/'new-b',p/'old-b',True)]
        for source,target,_ in rows:source.write_bytes(b'new');target.write_bytes(target.name.encode())
        return p,rows

    def snapshot(self,p):return {f.name:(f.read_bytes(),f.stat().st_mtime_ns) for f in p.iterdir() if f.is_file() and f.name.startswith('old')}

    def test_second_failure_rolls_back_first_old_destination(self):
        p,rows=self.fixture();before=self.snapshot(p);publish=jobs.publish_output
        def fail(source,target,**kw):
            if target==rows[1][1]:raise PermissionError('replacement refused')
            return publish(source,target,**kw)
        with patch.object(jobs,'publish_output',side_effect=fail),self.assertRaises(PermissionError):jobs.publish_output_batch(rows)
        self.assertEqual(before,self.snapshot(p));self.assertEqual(list(p.glob('*.backup')),[])

    def test_new_target_rolls_back_and_concurrent_writer_is_preserved(self):
        p,rows=self.fixture();a=rows[0][1];b=rows[1][1];a.unlink();b.unlink()
        rows[1]=(rows[1][0],b,False);publish=jobs.publish_output
        def race(source,target,**kw):
            if target==b:b.write_bytes(b'other writer')
            return publish(source,target,**kw)
        with patch.object(jobs,'publish_output',side_effect=race),self.assertRaises(FileExistsError):jobs.publish_output_batch(rows)
        self.assertFalse(a.exists());self.assertEqual(b.read_bytes(),b'other writer')

    def test_backup_creation_failure_does_not_modify_targets(self):
        p,rows=self.fixture();before=self.snapshot(p)
        orig=Path.open
        def no_space(path,*args,**kwargs):
            if path.name.endswith('.backup'):raise OSError('simulated disk full')
            return orig(path,*args,**kwargs)
        with patch.object(os,'link',side_effect=OSError('no hardlinks')),patch.object(Path,'open',no_space),self.assertRaises(OSError):jobs.publish_output_batch(rows)
        self.assertEqual(before,self.snapshot(p));self.assertEqual(list(p.glob('*.backup')),[])

    def test_copy_fallback_preserves_old_mtime_and_contents(self):
        p,rows=self.fixture();before=self.snapshot(p);publish=jobs.publish_output
        def fail(source,target,**kwargs):
            if target==rows[1][1]:raise OSError('destination locked')
            return publish(source,target,**kwargs)
        with patch.object(os,'link',side_effect=OSError('hardlinks unavailable')),patch.object(jobs,'publish_output',side_effect=fail),self.assertRaises(OSError):jobs.publish_output_batch(rows)
        self.assertEqual(before,self.snapshot(p));self.assertEqual(list(p.glob('*.backup')),[])

    def test_refused_restore_retains_recovery_backup(self):
        p,rows=self.fixture();original=rows[0][1].read_bytes();publish=jobs.publish_output;replace=os.replace
        def fail_publish(src,dst,**kw):
            if dst==rows[1][1]:raise OSError('second destination locked')
            return publish(src,dst,**kw)
        def fail_rollback(src,dst,*args,**kw):
            if Path(src).name.endswith('.backup') and Path(dst)==rows[0][1]:
                raise PermissionError('rollback also blocked')
            return replace(src,dst,*args,**kw)
        with patch.object(jobs,'publish_output',side_effect=fail_publish),patch.object(os,'replace',side_effect=fail_rollback):
            with self.assertRaisesRegex(OSError,'Recovery files or affected paths'):jobs.publish_output_batch(rows)
        backups=list(p.glob('*.backup'));self.assertEqual(len(backups),1)
        self.assertEqual(backups[0].read_bytes(),original)

    def test_batch_rollback_does_not_replace_later_external_writer(self):
        p,rows=self.fixture();original=rows[0][1].read_bytes();publish=jobs.publish_output
        def concurrent_edit(src,dst,**kw):
            if dst==rows[1][1]:
                rows[0][1].write_bytes(b'unknown external state')
                raise OSError('second destination locked')
            return publish(src,dst,**kw)
        with patch.object(jobs,'publish_output',side_effect=concurrent_edit):
            with self.assertRaisesRegex(OSError,'Recovery files or affected paths'):jobs.publish_output_batch(rows)
        self.assertEqual(rows[0][1].read_bytes(),b'unknown external state')
        backups=list(p.glob('*.backup'));self.assertEqual(len(backups),1)
        self.assertEqual(backups[0].read_bytes(),original)
