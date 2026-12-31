"""Disk-full, malformed workspace and cancelled Fusion recovery regressions."""
import errno
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from mocap import project_workspace as ws
from mocap.storage import atomic_json


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / 'clip.mp4'
        self.info = dict(path=str(self.source), frames=60, fps=30, duration=2., width=96, height=64)

    def workspace(self, name):
        root = ws.create(self.root/name, self.source, self.info, 'flowhmr')
        take = root/'flowhmr'
        take.mkdir()
        state = dict(source=self.info, frames=60, fps=30, start=0., end=2., width=96, height=64,
                     pipeline={'model':'flowhmr','result':'initial'}, workspace_root='..')
        atomic_json(take/'project.json', state)
        ws.set_active(root, 'flowhmr', take)
        return root, take, state

    def snapshot(self):
        return {p.relative_to(self.root).as_posix():(p.read_bytes(),p.stat().st_mtime_ns)
                for p in self.root.rglob('*') if p.is_file()}

    def test_disk_full_during_workspace_publish_rolls_back_take_and_retry_saves_both(self):
        from mocap.project_workspace_ui import ModelWorkspace
        root, take, _ = self.workspace('work')
        # Exercise the editor's exact persistence method (no native GPU/UI required).
        settings = {'result':'corrected_initial', 'correction':{'foot_lock':True},
                    'flow_options':{'camera_interval':-1}, 'exmr_options':{}, 'prompthmr_options':{}}
        view = {'source_time':1.,'trim_time':[0.,2.]}
        editor = SimpleNamespace(workspace_root=root, project=take, active_result=settings['result'],
                                 mamma_inputs=[], workspace_settings=lambda:settings, workspace_view=lambda:view)
        before = self.snapshot()
        replace = os.replace
        def fail(src, dst, *args, **kwargs):
            if Path(dst) == root/'project.json':
                raise OSError(errno.ENOSPC, 'simulated disk full during workspace publication')
            return replace(src, dst, *args, **kwargs)
        with patch.object(os,'replace',side_effect=fail):
            with self.assertRaisesRegex(OSError,'simulated disk full'):
                ModelWorkspace.remember_workspace_model(editor)
        self.assertEqual(self.snapshot(), before, 'failed save must not alter either manifest or leave staging files')
        # Retrying after space is restored must publish both sets of settings.
        ModelWorkspace.remember_workspace_model(editor)
        saved = ws.read(root)
        state = json.loads((take/'project.json').read_text(encoding='utf8'))
        self.assertEqual(saved['models']['flowhmr']['settings'], settings)
        self.assertEqual(saved['view'], view)
        self.assertEqual(state['pipeline']['result'], settings['result'])
        self.assertEqual(state['correction'],settings['correction'])
        self.assertEqual({p.relative_to(self.root).as_posix() for p in self.root.rglob('*') if p.is_file()},set(before))

    def test_corrupt_target_refused_before_replacing_current_ui_workspace(self):
        from PySide6.QtWidgets import QApplication
        from mocap.gui import MainWindow
        app = QApplication.instance() or QApplication([])
        healthy, good_take, _ = self.workspace('healthy')
        corrupt, bad_take, base = self.workspace('corrupt')
        root_state = ws.read(corrupt)
        with patch('mocap.fusion_updates.attach'),patch('mocap.recent_projects.record'):
            window = MainWindow()
            try:
                self.assertTrue(window.open_workspace(healthy), window.status.text())
                for root_change,take_change in (
                    ({'models':{'flowhmr':{'active':None}}},{}),
                    ({'models':{'flowhmr':{'active':['flowhmr']}}},{}),
                    ({},{'pipeline':[]}),
                    ({},{'pipeline':{'model':'flowhmr','result':123}}),
                    ({},{'fps_mode':['default']}),
                    ({},{'source':{**self.info,'fps':'invalid'}}),
                ):
                    with self.subTest(root_change=root_change,take_change=take_change):
                        atomic_json(corrupt/'project.json',{**root_state,**root_change})
                        atomic_json(bad_take/'project.json',{**base,**take_change})
                        before=self.snapshot()
                        self.assertFalse(window.open_workspace(corrupt))
                        self.assertEqual(window.workspace_root,healthy)
                        self.assertEqual(window.project,good_take)
                        self.assertEqual(window.model_choice.currentData(),'flowhmr')
                        self.assertEqual(self.snapshot(),before)
                        self.assertFalse(window.load_project(bad_take))
                        self.assertEqual(window.workspace_root,healthy)
                        self.assertEqual(window.project,good_take)
                        self.assertEqual(self.snapshot(),before)
                bad_manifest=bad_take/'project.json'
                bad_manifest.write_bytes(b'{')
                before=self.snapshot()
                self.assertFalse(window.load_project(bad_take))
                self.assertEqual(window.project,good_take)
                self.assertEqual(self.snapshot(),before)
            finally:
                window.project=window.workspace_root=None
                window.close()
                app.processEvents()

    @unittest.skipUnless(os.name=='nt' and shutil.which('ffmpeg'),'Windows GUI + ffmpeg required')
    def test_model_combo_recovers_from_failed_save_before_and_after_loading(self):
        from PySide6.QtWidgets import QApplication
        from mocap.gui import MainWindow
        app=QApplication.instance() or QApplication([])
        root,old_take,base=self.workspace('models')
        target=root/'exmr'
        target.mkdir()
        atomic_json(target/'project.json',{**base,'pipeline':{'model':'exmr','result':'initial'}})
        ws.set_active(root,'exmr',target)
        ws.set_active(root,'flowhmr',old_take)
        subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','color=s=96x64:r=30',
                        '-t','2','-c:v','libx264','-threads','1','-pix_fmt','yuv420p',
                        str(self.source)],check=True,capture_output=True)
        for take in (old_take,target):
            shutil.copyfile(self.source,take/'input.mp4')
        with patch('mocap.fusion_updates.attach'),patch('mocap.recent_projects.record'):
            window=MainWindow()
            try:
                self.assertTrue(window.open_workspace(root),window.status.text())
                from PySide6.QtTest import QTest
                for _ in range(40):
                    if window.video_readable:break
                    QTest.qWait(50)
                self.assertTrue(window.video_readable,window.status.text())
                before=self.snapshot()
                replace=os.replace
                count=0
                fail_at=1
                def fail(src,dst,*args,**kwargs):
                    nonlocal count
                    if Path(dst)==root/'project.json':
                        count+=1
                        if count==fail_at:
                            raise OSError(errno.ENOSPC,'simulated disk full')
                    return replace(src,dst,*args,**kwargs)
                with patch.object(os,'replace',side_effect=fail):
                    window.model_choice.setCurrentIndex(window.model_choice.findData('exmr'))
                    app.processEvents()
                self.assertEqual(window.project,old_take)
                self.assertEqual(window.model_choice.currentData(),'flowhmr')
                self.assertIn('simulated disk full',window.status.text())
                self.assertEqual(self.snapshot(),before)
                # The old selection can now be saved; fail only on persisting
                # the new selection after its complete preview has loaded.
                count=0;fail_at=2
                with patch.object(os,'replace',side_effect=fail):
                    window.model_choice.setCurrentIndex(window.model_choice.findData('exmr'))
                    app.processEvents()
                self.assertEqual(count,2,'no mid-load selection write')
                self.assertEqual(window.project,target)
                self.assertEqual(window.model_choice.currentData(),'exmr')
                self.assertEqual(window.info['frames'],60)
                self.assertIn('could not save workspace selection',window.status.text())
                self.assertEqual(ws.read(root)['active_model'],'flowhmr')
                window.remember_workspace_model()
                self.assertEqual(ws.read(root)['active_model'],'exmr')
                self.assertEqual(ws.model_project(root,'exmr'),target)
                self.assertFalse(list(root.rglob('*.tmp')))
                self.assertFalse(list(root.rglob('*.backup')))
            finally:
                window.project=window.workspace_root=None
                window.close()
                app.processEvents()

    def test_fusion_manifest_failure_with_preserved_outputs_and_fresh_retry(self):
        from mocap import fusion_worker
        for fail in ('cancel','disk-full',None):
            folder=self.root/('fusion-'+str(fail))
            ex=folder/'ExMR'/'clip'
            flow=folder/'RGB Fusion'/'clip'
            before=self.snapshot()
            calls=[]; events=[]
            def jobs(plan,project,env,report):
                calls.append(project)
                if len(calls)==3:
                    self.assertEqual(project,flow)
                    if fail=='cancel':raise KeyboardInterrupt('cancelled')
                    (flow/'result.dat').write_bytes(b'complete flow')
                    return flow
                result=ex if len(calls)==1 else flow
                result.mkdir(parents=True)
                (result/'project.json').write_text('{}',encoding='utf8')
                return result
            real=os.replace
            def replace(src,dst,*args,**kwargs):
                if fail=='disk-full' and Path(dst)==folder/'fusion.json':
                    raise OSError(errno.ENOSPC,'simulated disk full')
                return real(src,dst,*args,**kwargs)
            with (patch('mocap.cli_workflows.missing_models',return_value=[]),
                  patch('mocap.workflow_jobs.video_jobs',return_value=['prepare','infer']),
                  patch('mocap.cli_workflows.run_jobs',side_effect=jobs),
                  patch('mocap.rgb_fusion.stage_source'),
                  patch.object(fusion_worker,'event',side_effect=lambda name,**kw:events.append(name)),
                  patch.object(os,'replace',side_effect=replace)):
                args=(self.source,folder,0,2,'default','static',False)
                if fail:
                    with self.assertRaises(KeyboardInterrupt if fail=='cancel' else OSError):
                        fusion_worker.run(*args)
                    self.assertNotIn('fusion_ready', events)
                    self.assertFalse((folder/'fusion.json').exists())
                else:
                    fusion_worker.run(*args)
                    self.assertEqual(events.count('fusion_ready'),1)
                    self.assertTrue((folder/'fusion.json').is_file())
                with self.assertRaises(FileExistsError):
                    fusion_worker.run(*args)
                self.assertEqual(len(calls),3)
            self.assertTrue((ex/'project.json').is_file())
            self.assertFalse(list(folder.rglob('*.tmp')))
            after=self.snapshot()
            self.assertEqual({k:after[k] for k in before},before)


if __name__=='__main__':
    unittest.main()
