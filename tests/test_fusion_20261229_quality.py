"""Temporal independence and safety of post-bake knee clearance."""
import unittest

import numpy as np

from mocap.retarget.fusion_knee import _envelope


class TestIndependentContacts(unittest.TestCase):
    def test_bad_contact_in_long_take_cannot_erase_an_earlier_safe_contact(self):
        for fps in (24., 30., 60.):
            with self.subTest(fps=fps):
                requests = np.zeros(1200)
                requests[30] = np.deg2rad(10.)
                expected = _envelope(requests, fps)
                requests[-30:-28] = np.deg2rad([10., -10.])
                got = _envelope(requests, fps)
                self.assertEqual(expected[30], requests[30])
                np.testing.assert_array_equal(got, expected)
                self.assertLessEqual(np.rad2deg(np.abs(np.diff(got))).max()*fps, 76.)

    def test_boundary_contacts_and_safe_fallback_from_extended_solve(self):
        for extended, cc, degrees in ((False, False, 10), (True, False, 21), (True, True, 34)):
            with self.subTest(extended=extended, cc=cc):
                requests = np.zeros(221)
                requests[[0, -1]] = np.deg2rad([degrees, -degrees])
                expected = _envelope(requests, 30, extended, cc=cc)
                requests[109:111] = np.deg2rad([degrees, -degrees])
                got = _envelope(requests, 30, extended, cc=cc)
                self.assertTrue(expected[0] and expected[-1])
                if extended:
                    # Preserve the production fallback to the smaller solve;
                    # accepting a partially dropped extended solve skips it.
                    self.assertFalse(got.any())
                else:
                    np.testing.assert_array_equal(got, expected)
                self.assertFalse(got[90:131].any())


try:
    import bpy
except ImportError:
    bpy = None


@unittest.skipUnless(bpy and bpy.app.background, 'run in a disposable background Blender process')
class TestBlenderKneeBake(unittest.TestCase):
    def test_real_baked_curves_and_skinned_geometry(self):
        from mocap.retarget.fusion_clearance import _coordinates
        from mocap.retarget.fusion_knee import apply

        # Build a small rig in memory, never load or change a user's scene.
        scene = bpy.context.scene
        previous_frame, previous_end = scene.frame_current, scene.frame_end
        n = 120
        scene.frame_end = n
        bones = bpy.data.armatures.new('QA knee skeleton')
        arm = bpy.data.objects.new('QA knee armature', bones)
        scene.collection.objects.link(arm)
        meshdata = bpy.data.meshes.new('QA skin points')
        skin = bpy.data.objects.new('QA knee mesh', meshdata)
        scene.collection.objects.link(skin)
        try:
            bpy.context.view_layer.objects.active = arm
            arm.select_set(True)
            bpy.ops.object.mode_set(mode='EDIT')
            endpoints = [(0., 0., .20), (.35, 0., .055), (.70, 0., .20), (.80, 0., .20)]
            names = [f'qa_unused_{i}' for i in range(22)]
            parent = None
            for i, index in enumerate((1, 4, 7)):
                names[index] = ('QA Thigh', 'QA Calf', 'QA Foot')[i]
                bone = bones.edit_bones.new(names[index])
                bone.head, bone.tail = endpoints[i:i+2]
                if parent is not None:
                    bone.parent = parent
                    bone.use_connect = True
                parent = bone
            bpy.ops.object.mode_set(mode='OBJECT')
            for bone in arm.pose.bones:
                for frame in range(1, n+1):
                    bone.keyframe_insert('rotation_quaternion', frame=frame, group=bone.name)
            meshdata.from_pydata([(.35, 0., .07), (.70, 0., 0.)], [], [])
            meshdata.update()
            skin.vertex_groups.new(name=names[1]).add([0], 1., 'REPLACE')
            skin.vertex_groups.new(name=names[7]).add([1], 1., 'REPLACE')
            mod = skin.modifiers.new('QA skinning', 'ARMATURE')
            mod.object = arm
            skin.shape_key_add(name='Basis')
            for sign, keyed in ((1, [31, 98]), (-1, [99])):
                shape = skin.shape_key_add(name=f'QA collision {sign}')
                shape.data[0].co = (.35, sign*.10, -.012)
                for frame in sorted({v+d for v in keyed for d in (-1, 0, 1)} | {1,n}):
                    shape.value = float(frame in keyed)
                    shape.keyframe_insert('value', frame=frame)
            dg = bpy.context.evaluated_depsgraph_get()
            def positions(frame):
                scene.frame_set(frame)
                return _coordinates([skin], [np.empty(6, dtype='f')], dg).copy()
            observed = [31, 98, 99]
            before = {f: positions(f) for f in observed}
            low = np.ones((2, n))
            low[0] = .055
            report = apply(scene, arm, [skin], names, 30., low)
            after = {f: positions(f) for f in observed}
            self.assertIn('left', report)
            self.assertLess(before[31][0, 2], -.011)
            self.assertGreater(after[31][0, 2], .001)
            for f in (98, 99):
                np.testing.assert_allclose(after[f], before[f], atol=1e-6)
            for f in observed:
                np.testing.assert_allclose(after[f][1], before[f][1], atol=1e-6)
            print('QA independent contacts:', 'early knee (mm)', before[31][0,2]*1000.,
                  '->', after[31][0,2]*1000., 'late (mm)', [after[f][0,2]*1000. for f in (98,99)],
                  'report', report['left'])
        finally:
            if arm.mode != 'OBJECT':
                bpy.ops.object.mode_set(mode='OBJECT')
            bpy.data.objects.remove(skin, do_unlink=True)
            bpy.data.objects.remove(arm, do_unlink=True)
            bpy.data.meshes.remove(meshdata)
            bpy.data.armatures.remove(bones)
            scene.frame_end = previous_end
            scene.frame_set(previous_frame)
