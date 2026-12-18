"""Vary the diameter beneath one hand independently of the other."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from mocap.retarget import fusion_fingers, grip_surface, rod_bake
from mocap.retarget.fusion_handle import hand_diameter, handle_frame
from mocap.retarget.mapping import A

if __package__:
    from . import test_fusion_fingers as fixtures
else:
    import test_fusion_fingers as fixtures


class GripProfileTests(unittest.TestCase):
    def test_smooth_full_range_slide_uses_the_measured_pads(self):
        params, points, w = fixtures.PadFitTest.skinned()
        sizes = np.linspace(12.,70.,len(w))
        widths = np.stack((sizes, sizes[::-1]))
        grip = dict(diameter_mm=32., hand_diameters_mm=widths, weights=[np.ones_like(w),w*0.], fps=60.)
        free, result = {}, {}
        fusion_fingers.apply(**params, extra=free)
        fusion_fingers.apply(**params, extra=result, handle_grip=grip)
        gaps = np.minimum.reduce(list(fixtures.PadFitTest.distances(params, points, result, sizes)))
        self.assertGreater(gaps.min(), 0.)
        self.assertLess(gaps.max(), 3.)
        for role, name in params['rig']['semantic']['easy_fingers'].items():
            if role.startswith('Right'):
                np.testing.assert_array_equal(result[name], free[name])
            else:
                matrix = result[name]
                cosine = .5*((matrix[1:]*matrix[:-1]).sum((1,2))-1.)
                self.assertGreater(cosine.min(), np.cos(np.deg2rad(7.)))

    def test_uniform_track_reuses_the_original_scalar_calibration(self):
        params, _, weights = fixtures.PadFitTest.skinned()
        handle = dict(diameter_mm=32., weights=[weights,weights], fps=60.)
        expected, actual = {}, {}
        fusion_fingers.apply(**params, extra=expected, handle_grip=handle)
        handle.update(hand_diameters_mm=np.full((2,len(weights)),32.))
        fusion_fingers.apply(**params, extra=actual, handle_grip=handle)
        for name in expected:
            np.testing.assert_array_equal(actual[name], expected[name])

    def test_partial_grips_and_regrips_follow_their_own_sections(self):
        params, points, w = fixtures.PadFitTest.skinned()
        d = np.linspace(22., 60., len(w))
        profile = dict(diameter_mm=32., hand_diameters_mm=[d,d[::-1]], weights=[w,w], fps=60.)
        result, free = {}, {}
        fusion_fingers.apply(**params, extra=result, handle_grip=profile)
        fusion_fingers.apply(**params, extra=free)
        gap = np.minimum.reduce(list(fixtures.PadFitTest.distances(params, points, result, d)))
        self.assertGreater(gap[:,w>0.].min(), 0.)
        for name in free:
            np.testing.assert_array_equal(result[name][[0,25,-1]], free[name][[0,25,-1]])

    def test_baked_wrist_and_safety_surface_use_the_same_hand_sizes(self):
        params = fixtures.sample()
        mapping = params['rig']['semantic']['easy_fingers']
        bones = {n: SimpleNamespace(head_local=A @ params['rest'][i]) for n,i in params['indices'].items()}
        arm = SimpleNamespace(data=SimpleNamespace(bones=bones), matrix_world=np.eye(3))
        palette = list(bones)
        frames = np.tile(np.eye(4), (3,len(palette)+1,1,1))
        frames[:,0,:3,3] = [.15,-.04,.02]
        widths = np.array([[12.,32.,55.], [70.,44.,18.]])
        handle = dict(diameter_mm=32., hand_diameters_mm=widths.tolist(), weights=np.ones((2,3)).tolist())
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            np.savez(folder/'mixamo-canonical.npz', names=params['data']['names'])
            (folder/'mixamo-rig.json').write_text(json.dumps(params['rig']), encoding='utf8')
            (folder/'fusion-grasp.json').write_text(json.dumps(dict(handle_grip=handle)), encoding='utf8')
            rod_bake.write_centers(folder, arm, palette, frames)
            preview = np.load(folder/rod_bake.FILE)
            for j,side in enumerate(('LeftHand','RightHand')):
                roots = [params['rest'][params['indices'][mapping[side+d+'1']]]
                         for d in ('Index','Middle','Ring','Pinky')]
                for i,width in enumerate(widths[j]):
                    center, axis = handle_frame(np.zeros(3), roots, 1-2*j, width)
                    np.testing.assert_allclose(preview[i,j,:3], center+frames[i,j,:3,3], atol=1.e-7)
                    np.testing.assert_allclose(preview[i,j,3:6], axis, atol=1.e-7)
            np.savez(folder/'preview.npz', vertices=np.zeros((1,3)), rows=[[0,1]], weights=[[0,1]])
            a = dict(bind=[None], roles={'LeftHandIndex1':0})
            _, radius, _ = grip_surface.prepare(folder, a, np.zeros((3,7)), {'LeftHand':True})
            np.testing.assert_allclose(radius, widths.T*.0005)

    def test_reject_stale_or_invalid_tracks(self):
        for track in ([[32.]], [[31.],[71.]], [[12.],[np.nan]]):
            with self.assertRaises(ValueError):
                hand_diameter(dict(diameter_mm=32., hand_diameters_mm=track), 0, 1)
