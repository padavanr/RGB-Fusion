"""Changing the timing mode should find a healthy take past an incomplete cache entry."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from mocap import project_workspace as ws


class CachedTimingTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.source=self.root/'source.mp4'
        self.info={'path':str(self.source),'frames':60,'fps':30,'duration':2.,'width':96,'height':64}
        self.good=dict(frames=60,fps=30,start=0,end=2.,width=96,height=64,
                       source=self.info,pipeline={'model':'flowhmr'})
        ws.create(self.root,self.source,self.info,'flowhmr')

    def make(self,where,data):
        place=self.root/where
        place.mkdir(parents=True,exist_ok=True)
        (place/'project.json').write_text(json.dumps(data),encoding='utf8')
        return place

    def test_damaged_neighbour_does_not_hide_cached_take_or_modify_files(self):
        healthy=self.make('flowhmr/clips/z-good',self.good)
        bad_rows=[[],dict(start=0),dict(self.good,fps=0),dict(self.good,start='0'),
                  dict(self.good,fps=10**400),dict(self.good,frames=-1),
                  dict(self.good,fps=True),dict(self.good,start=float('inf')),
                  dict(self.good,pipeline={'model':'exmr'})]
        for bad in bad_rows:
            with self.subTest(bad=bad):
                damaged=self.make('flowhmr/clips/a-bad',bad)/'project.json'
                before=damaged.read_bytes(),damaged.stat().st_mtime_ns
                self.assertEqual(ws.matching_timing_project(self.root,'flowhmr','default',(0,2)),healthy)
                self.assertEqual((damaged.read_bytes(),damaged.stat().st_mtime_ns),before)

    def test_dangling_active_actor_and_malformed_people_are_not_selected(self):
        healthy=self.make('flowhmr/clips/z-good',self.good)
        first=self.make('flowhmr/clips/a-group',self.good)
        (first/'input.mp4').write_bytes(b'fixture')
        from mocap.people_store import media_receipt
        person={'id':1,'preview':'preview.mp4','color':'#ffffff','takes':[{'project':'actor'}]}
        group={'version':1,'input':media_receipt(first),'active':1,'people':[person]}
        for data in (group,[1],dict(group,people=[{}])):
            (first/'people.json').write_text(json.dumps(data),encoding='utf8')
            self.assertEqual(ws.matching_timing_project(self.root,'flowhmr','default',(0,2)),healthy)
        self.make('flowhmr/clips/a-group/actor',self.good)
        (first/'people.json').write_text(json.dumps(group),encoding='utf8')
        self.assertEqual(ws.matching_timing_project(self.root,'flowhmr','default',(0,2)),first/'actor')

    def test_half_frame_tolerance_and_mode(self):
        a=self.make('flowhmr/clips/a',self.good)
        self.assertEqual(ws.matching_timing_project(self.root,'flowhmr','default',(.016,2.016)),a)
        self.assertEqual(ws.matching_timing_project(self.root,'flowhmr','default',(.017,2.017)),a.parent)
        self.assertEqual(ws.matching_timing_project(self.root,'flowhmr','original',(0,2)),
                         self.root/'flowhmr'/'original')

    @unittest.skipUnless(os.name=='nt' and shutil.which('ffmpeg'),'Windows GUI + ffmpeg required')
    def test_actual_fps_combo_recovers_healthy_cached_clip(self):
        from PySide6.QtWidgets import QApplication
        from mocap.gui import MainWindow
        app=QApplication.instance() or QApplication([])
        subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','color=s=96x64:r=30',
                        '-t','2','-c:v','libx264','-threads','1','-pix_fmt','yuv420p',
                        str(self.source)],check=True,capture_output=True)
        active=self.make('flowhmr/original/clip',dict(self.good,fps_mode='original',fps_num=30,fps_den=1))
        healthy=self.make('flowhmr/clips/z-good',self.good)
        bad=self.make('flowhmr',dict(self.good,fps=0))/'project.json'
        old=bad.read_bytes(),bad.stat().st_mtime_ns
        for p in (active,healthy):
            d=json.loads((p/'project.json').read_text(encoding='utf8')); d['workspace_root']=os.path.relpath(self.root,p)
            (p/'project.json').write_text(json.dumps(d),encoding='utf8')
            shutil.copyfile(self.source,p/'input.mp4')
        ws.set_active(self.root,'flowhmr',active)
        with patch('mocap.fusion_updates.attach'),patch('mocap.recent_projects.record'):
            w=MainWindow()
            try:
                self.assertTrue(w.open_workspace(self.root))
                self.assertEqual(w.project,active)
                self.assertEqual(w.motion_fps.currentData(),'original')
                w.motion_fps.setCurrentIndex(w.motion_fps.findData('default'))
                app.processEvents()
                self.assertEqual(w.project,healthy,(w.status.text(),w.workspace_view()['trim_time'],w.motion_fps.currentData(), w.log.toPlainText()[-1500:]))
                self.assertEqual(w.motion_fps.currentData(),'default')
                self.assertEqual(ws.model_project(self.root,'flowhmr'),healthy)
                self.assertEqual((bad.read_bytes(),bad.stat().st_mtime_ns),old)
            finally:
                w.project=w.workspace_root=None
                w.close()
                app.processEvents()


class SequentialJobTests(unittest.TestCase):
    def test_partial_run_never_reports_ready_or_overwrites_existing_folder(self):
        # Exercise the actual coordinator and on-disk publication; model inference is substituted.
        from mocap import fusion_worker
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for fail in (True,False):
                folder=root/('interrupted' if fail else 'complete')
                ex=folder/'ExMR'/'clip'; flow=folder/'RGB Fusion'/'clip'
                calls=[]; events=[]
                def jobs(plan,project,env,report):
                    calls.append(project)
                    if len(calls)==3:
                        self.assertEqual(project,flow)
                        self.assertFalse((folder/'fusion.json').exists())
                        if fail:raise RuntimeError('interrupted inference')
                        return flow
                    output=ex if len(calls)==1 else flow
                    output.mkdir(parents=True)
                    (output/'project.json').write_text('{}',encoding='utf8')
                    return output
                with (patch('mocap.cli_workflows.missing_models',return_value=[]),
                      patch('mocap.workflow_jobs.video_jobs',return_value=['prepare','infer']),
                      patch('mocap.cli_workflows.run_jobs',side_effect=jobs),
                      patch('mocap.rgb_fusion.stage_source'),
                      patch.object(fusion_worker,'event',side_effect=lambda name,**kw:events.append(name))):
                    args=(root/'video.mp4',folder,0,2,'default','static',False)
                    if fail:
                        with self.assertRaisesRegex(RuntimeError,'interrupted inference'):
                            fusion_worker.run(*args)
                    else:fusion_worker.run(*args)
                    self.assertEqual(len(calls),3)
                    self.assertEqual(events.count('fusion_ready'),int(not fail))
                    self.assertEqual((folder/'fusion.json').exists(),not fail)
                    self.assertEqual((ex/'project.json').read_text(encoding='utf8'),'{}')
                    if not fail:
                        receipt=json.loads((folder/'fusion.json').read_text(encoding='utf8'))
                        self.assertEqual(folder/receipt['result'],flow)
                    with self.assertRaises(FileExistsError):fusion_worker.run(*args)
                    self.assertEqual(len(calls),3)

if __name__=='__main__':
    unittest.main()

