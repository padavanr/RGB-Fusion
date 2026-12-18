"""Verify that cached textures and facial preview use the same CC data as export."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Record
import unittest

import numpy as np

from mocap.character_textures import CACHE, CC_EYE_CACHE, cache_name
from mocap.retarget.blender_face import face_track
from mocap.retarget.blender_textures import _opacity, _resize_uv
from mocap.retarget.face_preview import FILE, read_preview, write_preview


class CCPreviewTests(unittest.TestCase):
    def test_only_rebuild_cc_cache_when_source_available(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / CACHE).mkdir()
            old = root / CACHE / 'manifest.json'
            old.write_bytes(b'old')
            rig = root / 'mixamo-rig.json'
            rig.write_text(json.dumps({'meshes': [{'name': 'CC_Base_Eye'}]}))
            self.assertEqual(cache_name(root), CACHE)
            (root / 'mixamo-rest.blend').touch()
            for mesh in ('CC_Base_Eye', 'CC_Base_Body', 'ns:CC_Base_R_Eye.001', 'CC_Base_TearLine'):
                rig.write_text(json.dumps({'meshes': [{'name': mesh}]}))
                self.assertEqual(cache_name(root), CC_EYE_CACHE)
            for value in (None, {}, {'meshes': [None, {'name': 'CC_Base_Eyebrow'}]}):
                rig.write_text(json.dumps(value))
                self.assertEqual(cache_name(root), CACHE)
            self.assertEqual(old.read_bytes(), b'old')

    def test_only_use_linked_grayscale_opacity_map(self):
        base = Record(name='Lashes_Diffuse.png')
        mask = Record(name='Lashes_Opacity.jpg', size=(8, 8))
        link = Record(from_node=Record(type='TEX_IMAGE', image=mask), from_socket=Record(name='Color'))
        shader = Record(inputs={'Alpha': Record(is_linked=True, links=[link])})
        self.assertIs(_opacity(shader, base), mask)
        link.from_socket.name = 'Alpha'
        self.assertIsNone(_opacity(shader, base))
        link.from_socket.name = 'Color'
        mask.size = (16384, 16384)
        self.assertIsNone(_opacity(shader, base))
        data = np.arange(8).reshape(2, 4)
        np.testing.assert_array_equal(_resize_uv(data, 2, 4), [[1, 3], [1, 3], [5, 7], [5, 7]])

    def test_extended_split_morphs_in_default_bake_and_preview(self):
        def coords(x):
            return Record(foreach_get=lambda prop, dest: np.copyto(dest, [float(x), 0., 0.], casting='unsafe'))

        basis = Record(data=coords(0))
        names = [f'Mouth_Pucker_{lip}_{side}' for lip in ('Up', 'Down') for side in 'LR']
        blocks = [Record(name=name, relative_key=basis, data=coords(i + 1), vertex_group='')
                  for i, name in enumerate(names + ['Eye_Blink_L', 'Eye_Blink_R'])]
        keys = Record(use_relative=True, key_blocks=[basis, *blocks])
        obj = Record(type='MESH', data=Record(shape_keys=keys, vertices=[None]), matrix_world=np.eye(4))
        with TemporaryDirectory() as folder:
            root = Path(folder)
            track = root / 'weights.npz'
            np.savez(track, channels=['mouthPucker', 'eyeBlinkLeft'], weights=[[0., 1.], [.5, 0.]])
            mapped, weights, match = face_track([obj], track, 2)
            self.assertCountEqual(mapped, names + ['Eye_Blink_L'])
            self.assertEqual(match('Eye_Blink_L'), 'Eye_Blink_L')
            self.assertEqual(write_preview(root / FILE, [obj], np.eye(3), track, 2), 5)
            preview = read_preview(root, 1, 2)
            np.testing.assert_array_equal(preview['face_weights'], weights)
            deltas = preview['face_deltas']
            np.testing.assert_array_equal(weights[:, deltas[:, 3].astype(int)] @ deltas[:, 0], [5., 5.])
