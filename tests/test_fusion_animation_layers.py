"""Editable Easy poses share one local-rotation convention with Blender export."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from mocap.retarget import animation_layers as layers
from mocap.retarget.easy import FINGERS, ROLES
from mocap.retarget.mapping import NAMES, PARENTS


def layer(weight=1., mute=False, **keys):
    return dict(name='Поправка', weight=weight, mute=mute, keys=keys)


def profile(*edits):
    return dict(version=1, layers=list(edits))


def transform(angles, translation=(0., 0., 0.)):
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_euler('xyz', angles, degrees=True).as_matrix()
    matrix[:3, 3] = translation
    return matrix


def anchor_data():
    # Alphabetic palette differs from FK order. Hips is also the trajectory root.
    palette = sorted(ROLES)
    roles = {r: palette.index(r) for r in ROLES}
    roles['Root'] = roles['Hips']
    parents = [-1]*len(palette)
    for role, parent in zip(NAMES[1:], PARENTS[1:]):
        parents[roles[role]] = roles[NAMES[parent]]
    for role in FINGERS:
        parent = role.split('Hand')[0]+'Hand' if role[-1] == '1' else role[:-1]+str(int(role[-1])-1)
        parents[roles[role]] = roles[parent]
    bind = []
    for i in range(len(palette)):
        matrix = transform([45., 33.-i, 40.+i], [i*.02, 1.+i*.03, .4])
        matrix[:3, :3] *= .01  # Centimetre FBX rig with native roll.
        bind.append(matrix.tolist())
    return dict(version=1, names=palette, roles=roles, bind=bind, parents=parents, frames=30)


def load(data):
    with TemporaryDirectory() as folder:
        (Path(folder)/'animation-anchors.json').write_text(json.dumps(data), encoding='utf8')
        return layers.load_anchors(folder)


class AnimationLayerTests(unittest.TestCase):
    def test_follow_marker_is_boolean_and_requires_a_preceding_layer(self):
        linked = dict(layer(), follows_previous=True)
        layers.validate(profile(layer(), linked), 30)
        layers.validate(profile(dict(layer(), follows_previous=False)), 30)
        with self.assertRaises(ValueError):
            layers.validate(profile(linked), 30)
        for bad in (0, 1, None, 'false'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                layers.validate(profile(layer(), dict(layer(), follows_previous=bad)), 30)

    def test_legacy_take_reads_solved_mapping_and_checks_preview_palette(self):
        names = ['rig:'+name for name in NAMES]
        keyed = sorted(names+['root', 'rig:LeftHandIndex1'])
        with TemporaryDirectory() as home:
            path = Path(home)
            np.save(path/'preview-frames.npy', np.tile(np.eye(4), (30, len(keyed)+1, 1, 1)))
            np.savez(path/'motion-mixamo-stance.npz', names=names)
            self.assertEqual(layers.existing_names(path, keyed, 30), names)
            with self.assertRaises(ValueError):
                layers.existing_names(path, keyed, 29)
            with self.assertRaises(ValueError):
                layers.existing_names(path, keyed[:-1], 30)
            # A different rig with the same bone count must not take over.
            np.savez(path/'mixamo-canonical.npz', names=NAMES)
            with self.assertRaises(ValueError):
                layers.existing_names(path, keyed, 30)

    def test_soma_worker_preserves_layers_after_native_bake(self):
        from mocap import gemx_result
        from mocap.retarget import worker
        from mocap.result_artifacts import file_stat
        with TemporaryDirectory() as home:
            project = Path(home)/'source'
            asset = Path(home)/'character'
            asset.mkdir()
            project.mkdir()
            for name in ('mixamo-rest.blend', 'mixamo-rig.json', 'mixamo-canonical.npz', 'mixamo-contact-geometry.npz'):
                (asset/name).touch()
            (asset/'import.json').write_text(json.dumps(dict(kind='mixamo')), encoding='utf8')
            for name in gemx_result.FILES:
                (project/name).touch()
            state = dict(frames=30, fps=30, pipeline=dict(model='gemx', result='initial'))
            (project/'project.json').write_text(json.dumps(state), encoding='utf8')
            receipt = dict(version=1, skeleton='soma-native77', frames=30, fps=30,
                           outputs={name: file_stat(project/name) for name in gemx_result.FILES})
            (project/gemx_result.RECEIPT).write_text(json.dumps(receipt), encoding='utf8')
            edits = profile(layer(LeftHandIndex1=[[1, 0, 5, 0]], Root=[[0, 0, 3, 0]]))
            result = Path(home)/'retarget'
            job = dict(mode='retarget', output=str(result), source_name='Test', result='initial', asset=str(asset),
                       takes=[dict(project=str(project), start=0., layers=edits)])
            request = Path(home)/'job.json'
            request.write_text(json.dumps(job), encoding='utf8')

            def bake(mode, folder, kind, source, motion):
                self.assertEqual((mode, kind, source, motion), ('bake_soma', 'mixamo', project, project))
                (folder/'animation-anchors.json').write_text(json.dumps(anchor_data()), encoding='utf8')

            with patch.object(worker, 'invoke', side_effect=bake):
                worker.main(['--request', str(request)])
            saved = result/'take-0'/'animation-layers.json'
            self.assertEqual(json.loads(saved.read_text(encoding='utf8')), edits)
            self.assertFalse((project/'animation-layers.json').exists())

    def test_interpolation_holds_outside_keys_and_preserves_full_turns(self):
        edit = layer(.5, Root=[[1, 13., -20., 7.]], Head=[[4, 0, 0, 0], [12, 1440, -32, 64]])
        self.assertEqual(layers.value(edit, 'Hips', 0), [0., 0., 0.])
        self.assertEqual(layers.value(edit, 'Root', 24), [13., -20., 7.])
        self.assertEqual(layers.value(edit, 'Head', 0), [0, 0, 0])
        self.assertEqual(layers.value(edit, 'Head', 6), [225., -5., 10.])
        self.assertEqual(layers.value(edit, 'Head', 26), [1440, -32, 64])
        edits = profile(edit, layer(mute=True, Head=[[0, 30, 40, 50]]), layer(0., Root=[[0, 5, 6, 7]]))
        baked = layers._deltas(edits, np.arange(30))
        for frame in range(30):
            preview = layers._deltas(edits, frame)
            expected = Rotation.from_euler('xyz', np.array(layers.value(edit, 'Head', frame))*.5, degrees=True)
            np.testing.assert_allclose(baked['Root'][frame], [.065, -.1, .035])
            np.testing.assert_allclose(baked['Head'][frame], np.roll(expected.as_quat(), 1), atol=1e-12)
            np.testing.assert_allclose(preview.get('Head', [1., 0., 0., 0.]), baked['Head'][frame], atol=1e-12)

    def test_preview_matches_independent_local_fk_on_all_channels(self):
        a = load(anchor_data())
        np.testing.assert_array_equal(a['rest'], a['bind'][:, :3, 3])
        edits = profile(layer(.5, Root=[[0, 20, -8, 6]], Hips=[[0, -5, 7, 11]],
                              LeftArm=[[0, 70, 40, -60]], LeftHandMiddle1=[[0, -16, 10, 30]]),
                        layer(Root=[[0, -3, 4, 10]], LeftArm=[[0, -15, 20, 54]], LeftHandMiddle2=[[0, 37, 1, 0]]))
        self.assertIs(layers.validate(edits, 30, a['roles']), edits)
        # Construct independent posed local matrices first. Forward-compose
        # once without edits and once with the layers in their authoring order.
        def fk(edited):
            matrices = np.tile(np.eye(4), (len(ROLES)+1, 1, 1))
            for role in ROLES:
                i = a['roles'][role]
                parent = a['parents'][i]
                local = transform([i*.5, 25., -12.])
                if edited:
                    for part in edits['layers']:
                        if role in part['keys']:
                            angles = np.array(part['keys'][role][0][1:])*part['weight']
                            local = local @ transform(angles)
                matrices[i] = matrices[parent] @ a['bind'][i] @ local @ np.linalg.inv(a['bind'][i])
                if edited and role == 'Hips':
                    matrices[i, :3, 3] += [.07, 0., .13]
            return matrices
        original = fk(False)
        original.flags.writeable = False
        result = layers.preview_frame(original, 7, a, edits)
        np.testing.assert_allclose(result, fk(True), atol=1e-11)
        np.testing.assert_array_equal(result[-1], np.eye(4))
        np.testing.assert_array_equal(layers.preview_frame(original, 7, a, profile()), original)
        np.testing.assert_array_equal(layers.preview_frame(original, 7, a, edits), result)
        with self.assertRaises(ValueError):
            layers.preview_frame(original[:-1], 7, a, edits)

    def test_invalid_profiles_are_not_retimed_or_silently_dropped(self):
        bad = [profile(layer(weight=2)), profile(layer(mute='false')), profile(layer(mute=0)),
               profile(layer(Bogus=[])), dict(version=2, layers=[]), {}, None]
        for rows in ([[0, 1, 2]], [[-1, 0, 0, 0]], [[30, 0, 0, 0]], [[1., 0, 0, 0]],
                     [[0, 1, np.nan, 3]], [[0, False, 2, 3]], [[0, 1, 2, float('inf')]],
                     [[4, 1, 2, 3], [4, 3, 2, 1]], [[3, 1, 2, 3], [0, 0, 0, 0]]):
            bad.append(profile(layer(Head=rows)))
        for data in bad:
            with self.subTest(data=data), self.assertRaises(ValueError):
                layers.validate(data, 30)
        with self.assertRaises(ValueError):
            layers.validate(profile(layer(LeftHandThumb1=[[0, 0, 0, 0]])), 30, NAMES)

    def test_handle_follows_both_edited_wrists_at_resampled_frames(self):
        a = load(anchor_data())
        edits = profile(layer(.5, Root=[[0, 2, 0, 5], [29, 0, 15, 0]], Spine=[[4, 28, 0, 15]],
                              RightArm=[[0, 47, 10, 4], [6, 8, 24, 21]], LeftHand=[[1, 25, 4, 2]]),
                        layer(LeftHand=[[0, 10, 2, 4]], LeftHandIndex1=[[1, 45, 50, 0]]))
        frames = np.array([0, 2, 2, 5, 6, 11, 29])
        matrices = np.tile(np.eye(4), (30, len(ROLES)+1, 1, 1))
        for i in range(30):
            matrices[i, :-1] = transform([0., i, -3.], [i*.03, .25, -i*.01])
        samples = np.tile([.05, .24, .33, .0, .0, 1., .87], (len(frames), 2, 1))
        samples[4, :, 6] = 0.
        original = samples.copy()
        with TemporaryDirectory() as folder:
            np.save(Path(folder)/'preview-frames.npy', matrices)
            moved = layers.wrist_samples(folder, frames, samples, a, edits)
        expected = samples.copy()
        for j, frame in enumerate(frames):
            if not samples[j, :, 6].any():
                continue
            pose = layers.preview_frame(matrices[frame], frame, a, edits)
            for side, role in enumerate(('LeftHand', 'RightHand')):
                wrist = a['roles'][role]
                motion = pose[wrist] @ np.linalg.inv(matrices[frame, wrist])
                expected[j, side, :3] = motion[:3, :3] @ samples[j, side, :3] + motion[:3, 3]
                expected[j, side, 3:6] = motion[:3, :3] @ samples[j, side, 3:6]
        np.testing.assert_array_equal(samples, original)
        np.testing.assert_allclose(moved, expected, atol=1e-12)

    def test_invalid_anchors_reject_bad_indices_cycles_and_singular_bind(self):
        data = anchor_data()
        data['roles']['LeftArm'] = len(ROLES)
        with self.assertRaises(ValueError):
            load(data)
        data = anchor_data()
        data['parents'][data['roles']['LeftArm']] = data['roles']['LeftHand']
        with self.assertRaises(ValueError):
            load(data)
        data = anchor_data()
        data['bind'][0][0] = [0.]*4
        with self.assertRaises(ValueError):
            load(data)
