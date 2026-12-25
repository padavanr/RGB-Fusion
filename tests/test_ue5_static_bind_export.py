"""CPU isolated UE5 FBX static rest adapter contract; actual Blender proof is separate."""
import importlib.util
from pathlib import Path
import sys
from types import ModuleType,SimpleNamespace
import unittest
from unittest.mock import patch

import numpy  # preload before patch.dict(sys.modules) to avoid reimporting runtime modules


# Shape of the real upstream Blender writer marker; this fixture lets inspect
# and exec exercise the exact scoped adapter without requiring Blender installed.
def fbx_data_object_elements(ob_obj, scene_data):
    loc, rot, scale, matrix, matrix_rot = ob_obj.fbx_object_tx(scene_data)
    return loc, rot, scale, matrix, matrix_rot


def writer_incompatible(ob_obj, scene_data):
    return ob_obj.fbx_object_tx(scene_data)


class StaticBindAdapterTests(unittest.TestCase):
    def fixture(self):
        bpy=ModuleType('bpy');mathutils=ModuleType('mathutils');mathutils.Matrix=object
        exporter=ModuleType('io_scene_fbx.export_fbx_bin');exporter.fbx_data_object_elements=fbx_data_object_elements
        sampler=object();exporter.fbx_animations=sampler
        package=ModuleType('io_scene_fbx');package.export_fbx_bin=exporter
        return {'bpy':bpy,'mathutils':mathutils,'io_scene_fbx':package,'io_scene_fbx.export_fbx_bin':exporter},exporter,sampler

    def load(self):
        file=Path(__file__).resolve().parents[1]/'mocap'/'ue5_fbx_scene.py'
        spec=importlib.util.spec_from_file_location('ue5_static_bind_test_isolated',file)
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

    def test_scoped_rest_defaults_only_for_bones_and_no_sampler_mutation(self):
        modules,exporter,sampler=self.fixture();calls=[]
        def tx(data,rest=False):
            calls.append((data,rest));return ('bind' if rest else 'animated', 0,1,2,3)
        bone=SimpleNamespace(is_bone=True,fbx_object_tx=tx)
        obj=SimpleNamespace(is_bone=False,fbx_object_tx=tx)
        with patch.dict(sys.modules,modules):
            mod=self.load()
            self.assertEqual(exporter.fbx_data_object_elements(bone,123)[0],'animated')
            with mod.rest_bone_model_defaults():
                self.assertIsNot(exporter.fbx_data_object_elements,fbx_data_object_elements)
                self.assertEqual(exporter.fbx_data_object_elements(bone,123)[0],'bind')
                self.assertEqual(exporter.fbx_data_object_elements(obj,123)[0],'animated')
                self.assertIs(exporter.fbx_animations,sampler)
            self.assertIs(exporter.fbx_data_object_elements,fbx_data_object_elements)
            self.assertEqual(exporter.fbx_data_object_elements(bone,123)[0],'animated')
        self.assertEqual(calls,[(123,False),(123,True),(123,False),(123,False)])

    def test_restores_exporter_even_if_fbx_write_raises(self):
        modules,exporter,sampler=self.fixture()
        with patch.dict(sys.modules,modules):
            mod=self.load()
            with self.assertRaisesRegex(RuntimeError,'synthetic write failure'):
                with mod.rest_bone_model_defaults():raise RuntimeError('synthetic write failure')
            self.assertIs(exporter.fbx_data_object_elements,fbx_data_object_elements)
            self.assertIs(exporter.fbx_animations,sampler)

    def test_unsupported_upstream_writer_refuses_without_global_patch(self):
        modules,exporter,sampler=self.fixture();exporter.fbx_data_object_elements=writer_incompatible
        with patch.dict(sys.modules,modules):
            mod=self.load()
            with self.assertRaisesRegex(RuntimeError,'Unsupported Blender FBX object writer'):
                with mod.rest_bone_model_defaults():pass
            self.assertIs(exporter.fbx_data_object_elements,writer_incompatible)
            self.assertIs(exporter.fbx_animations,sampler)


if __name__=='__main__':unittest.main()

