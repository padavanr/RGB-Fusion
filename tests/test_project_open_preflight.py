"""Interrupted publication and malformed required metadata: pure read-only preflight."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from mocap.project_workspace import take_open_error, create, set_active, read


class ProjectOpenPreflightTests(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder=Path(tmp.name)
        self.media=self.folder/'recording.mp4'  # May be missing: prepared clip can recover it.
        self.state=dict(source={'path':str(self.media)},frames=12,fps=30,start=0,end=.4,
                        width=640,height=360,pipeline={'model':'exmr'})

    def take(self, model='exmr', *, nested=False):
        root=self.folder/model
        create(root,self.media,{'path':str(self.media),'duration':.4,'fps':30,'frames':12},model)
        group=root/model
        p=group/'person' if nested else group
        p.mkdir(parents=True)
        s=deepcopy(self.state)
        s['pipeline']['model']=model;s['workspace_root']='../..' if nested else '..'
        if nested:s['people_root']='..'
        self.write(p,s);set_active(root,model,p)
        return root,p,group,s

    @staticmethod
    def write(p,s):
        (p/'project.json').write_text(json.dumps(s),encoding='utf8')

    def inventory(self):
        return {p.relative_to(self.folder).as_posix():(p.read_bytes(),p.stat().st_mtime_ns)
                for p in self.folder.rglob('*') if p.is_file()}

    def readonly(self,p):
        before=self.inventory();out=take_open_error(p);self.assertEqual(self.inventory(),before)
        return out

    def test_blank_target_and_valid_existing_clip(self):
        self.assertIsNone(self.readonly(self.folder/'unused'))
        root,p,group,s=self.take()
        self.assertIsNone(self.readonly(p))
        # Optional original rate fields must still follow the existing contract.
        s.update(fps_mode='original',fps_num=30000,fps_den=1001)
        self.write(p,s);self.assertIsNone(self.readonly(p))

    def test_prompt_pending_at_group_then_recovered(self):
        _,p,group,s=self.take('prompthmr',nested=True)
        pending=group/'prompthmr_pending.json'
        pending.write_text('{}',encoding='utf8')
        self.assertIn('publication is incomplete',self.readonly(p))
        pending.unlink();self.assertIsNone(self.readonly(p))

    def test_mamma_pending_and_camera_input_validation(self):
        root,p,_,s=self.take('mamma')
        pending=p/'mamma_pending.json';pending.write_text('{}',encoding='utf8')
        self.assertIn('publication is incomplete',self.readonly(p))
        pending.unlink()
        self.assertIn('Choose at least one video',self.readonly(p))
        saved=read(root);saved['mamma_inputs']=[{'id':'camera','path':str(self.media)}]
        self.write(root,saved)
        s['people_root']=None # An absent/None group means this take itself.
        self.write(p,s);self.assertIsNone(self.readonly(p))

    def test_invalid_person_group_fails_without_reading_unrelated_sibling(self):
        root,p,_,s=self.take('prompthmr')
        for path in ([], '.', '../unrelated', ''):
            with self.subTest(path=path):
                self.write(p,dict(s,people_root=path))
                self.assertIn('Invalid saved take',self.readonly(p))

    def test_malformed_required_fields_and_invalid_original_rate(self):
        root,p,_,s=self.take()
        for bad in (dict(frames=0),dict(width=-1),dict(height=True),dict(fps=0),
                    dict(start=1,end=.4),dict(fps_mode='original',fps_num=30,fps_den=0)):
            with self.subTest(bad=bad):
                self.write(p,{**s,**bad})
                self.assertIn('Invalid saved take',self.readonly(p))
        t=deepcopy(s);del t['frames'];self.write(p,t)
        self.assertIn('Invalid saved take',self.readonly(p))
        self.write(p,s);self.assertIsNone(self.readonly(p))


if __name__=='__main__':
    unittest.main()
