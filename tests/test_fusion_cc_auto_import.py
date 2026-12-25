"""Automatic native CC selection: one normal picker; intentional fallback/explicit routes."""
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from mocap import character_ui
from mocap.retarget import worker


class AutoNativeImportTest(unittest.TestCase):
    def test_worker_auto_requires_exact_boolean_or_ordinary_direct_fbx(self):
        cases=[
            ({},('synthetic.fbx',)),
            ({'cc_auto_native':False},('synthetic.fbx',)),
            ({'cc_auto_native':True},('synthetic.fbx','--cc-auto-native-face')),
            ({'cc_auto_native':False,'cc_native_face':True},('synthetic.fbx','--cc-native-face')),
            ({'cc_auto_native':True,'cc_native_face':False},('synthetic.fbx','--cc-auto-native-face')),
            ({'cc_auto_native':True,'cc_native_face':True},None),
            ({'cc_auto_native':True,'mapping':{}},None),
            ({'cc_auto_native':True,'preset':'ue4'},None),
            *[({'cc_auto_native':x},None) for x in ('true',1,[],{},None)],
            ({'cc_native_face':'true','cc_auto_native':True},None),
        ]
        with TemporaryDirectory() as text:
            root=Path(text);calls=[]
            def invoke(mode,out,*args):
                calls.append((mode,args));(out/'import.json').write_text('{}',encoding='utf8')
            for i,(options,expected) in enumerate(cases):
                with self.subTest(options=options):
                    request=root/f'request-{i}.json';out=root/f'out-{i}'
                    request.write_text(json.dumps(dict(mode='import',file='synthetic.fbx',output=str(out),**options)),encoding='utf8')
                    calls.clear()
                    with patch.object(worker,'invoke',side_effect=invoke),redirect_stdout(StringIO()),redirect_stderr(StringIO()):
                        if expected is None:
                            with self.assertRaises(ValueError):worker.main(['--request',str(request)])
                            self.assertEqual(calls,[]);self.assertFalse((out/'complete.json').exists())
                        else:
                            worker.main(['--request',str(request)])
                            self.assertEqual(calls,[('import',expected)])
                            self.assertTrue((out/'complete.json').is_file())

    def test_one_picker_preserves_explicit_compatibility_and_existing_unknown(self):
        def fake():
            f=SimpleNamespace(busy=False,contact_saving=False,sync_characters=Mock(),
                              characters=[],status=Mock(),start_character_job=Mock(),
                              character_path=lambda x:Path(x))
            f._choose_character=lambda **kw:character_ui.CharacterWorkspace._choose_character(f,**kw)
            return f
        for method,candidate,want in (
            ('choose_character',True,{'cc_auto_native':True}),
            ('choose_character',False,{}),
            ('choose_native_character',True,{'cc_native_face':True}),
            ('choose_native_character',False,None),
            ('choose_shape_character',True,{}),
            ('choose_shape_character',False,{})):
            with self.subTest(method=method,candidate=candidate):
                f=fake()
                with patch.object(character_ui,'native_cc_candidate',return_value=candidate),patch.object(character_ui.QFileDialog,'getOpenFileName',return_value=('synthetic.fbx','')) as picker,patch.object(character_ui.QMessageBox,'question',side_effect=AssertionError('unexpected modal')),patch.object(character_ui.QMessageBox,'information',side_effect=AssertionError('unexpected modal')):
                    getattr(character_ui.CharacterWorkspace,method)(f)
                self.assertEqual(picker.call_count,1)
                if want is None:
                    f.start_character_job.assert_not_called();f.status.setText.assert_called_once()
                else:
                    f.start_character_job.assert_called_once()
                    job=f.start_character_job.call_args.args[0]
                    self.assertEqual({k:v for k,v in job.items() if k.startswith('cc_')},want)
        f=fake();f.busy=True
        with patch.object(character_ui.QFileDialog,'getOpenFileName') as picker:
            character_ui.CharacterWorkspace.choose_character(f);picker.assert_not_called()
        f=fake()
        with patch.object(character_ui.QFileDialog,'getOpenFileName',return_value=('','')):
            character_ui.CharacterWorkspace.choose_character(f)
        f.start_character_job.assert_not_called()

    def test_hint_is_only_structural_and_rejects_bad_json(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/'Actor.fbx';p.touch();side=p.with_suffix('.json')
            self.assertFalse(character_ui.native_cc_candidate(p))
            entry=dict(Generation='RL_CC3_Plus',ExpressionSet='4',Expression={},Meshes={})
            side.write_text(json.dumps({'Actor':{'Object':{'Actor':entry}}}),encoding='utf8')
            self.assertTrue(character_ui.native_cc_candidate(p))
            # The structural hint is never authority; actual Blender validation
            # rejects empty/malformed binding and falls back before committing.
            entry['ExpressionSet']='unsupported'
            side.write_text(json.dumps({'Actor':{'Object':{'Actor':entry}}}),encoding='utf8')
            self.assertFalse(character_ui.native_cc_candidate(p))
            side.write_text('{"Actor":{},"Actor":{}}',encoding='utf8')
            self.assertFalse(character_ui.native_cc_candidate(p))
