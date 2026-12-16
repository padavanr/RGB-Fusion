import unittest

import numpy as np

from mocap.retarget.fusion_grasp import refine_grasp


def sample(fps=60):
    n = 4 * fps
    curls = np.tile([43., 58., 33.], (n, 2, 5, 1))
    curls[:, :, 0] = [35., 29., 25.]
    boxes = np.tile([0., 0., 640., 480.], (n, 1))
    hands = np.full((n, 2, 21, 3), .85)
    hands[..., :2] = np.array([[[170., 300.]], [[430., 300.]]])
    hands[:, :, 1:5, :2] += [[-17., -10.], [-21., -27.], [-14., -33.], [-3., -36.]]
    for i, x in enumerate([-12., -4., 4., 12.]):
        finger = slice(5 + i * 4, 9 + i * 4)
        hands[:, 0, finger, :2] += [[x, -55.], [x, -70.], [x + 9., -55.], [x + 4., -38.]]
        hands[:, 1, finger, :2] += [[x, -55.], [x, -74.], [x, -90.], [x, -105.]]
    return curls, dict(hands=hands, boxes=boxes, edits={})


class GraspTest(unittest.TestCase):
    def test_only_confirmed_side_and_no_input_mutation(self):
        for fps in (24, 30, 60):
            q, params = sample(fps)
            original = q.copy()
            updated, report = refine_grasp(q, fps, **params)
            np.testing.assert_array_equal(q, original)
            self.assertTrue(np.all(updated[fps, 0] > q[fps, 0]))
            np.testing.assert_array_equal(updated[:, 1], q[:, 1])
            self.assertGreater(report['affected_frames'], 0)
            self.assertEqual(report['hands'][1]['frames'], 0)

    def test_thumb_on_all_rigs_only_moves_with_confirmed_grasp(self):
        q, params = sample()
        adjusted, report = refine_grasp(q, 60, profile='ue4', **params)
        np.testing.assert_allclose(adjusted[60, 0, 0], [42., 55., 40.])
        self.assertAlmostEqual(report["thumb_spread"][0][60], 40.)
        np.testing.assert_array_equal(report["thumb_spread"][1], 0.)
        for profile in ("mixamo", "ue5", None):
            out, info = refine_grasp(q, 60, profile=profile, **params)
            np.testing.assert_array_equal(out, adjusted)
            np.testing.assert_array_equal(info["thumb_spread"], report["thumb_spread"])

    def test_motion_blur_at_reentry_needs_confirmation(self):
        q, params = sample()
        hand = params["hands"]
        hand[90:98, 0, :, 2] = .05
        hand[98:103, 0, 5:, :2] = hand[98:103, 1, 5:, :2] - [260., 0.]
        hand[98:103, 0, :, 1] += 25.*np.arange(1, 6)[:, None]
        out, _ = refine_grasp(q, 60, **params)
        self.assertGreater(out[99, 0, 2, 1], 90.)
        hand[103:, 0, 5:, :2] = hand[103:, 1, 5:, :2] - [260., 0.]
        out, _ = refine_grasp(q, 60, **params)
        np.testing.assert_array_equal(out[110:, 0], q[110:, 0])

    def test_manual_control_missing_and_invalid_data(self):
        q, params = sample()
        for override in (dict(edits={'hands': {}}), dict(hands=None), dict(boxes=None),
                         dict(hands=params['hands'][:-1]), dict(boxes=params['boxes'] * np.nan)):
            updated, report = refine_grasp(q, 60, **{**params, **override})
            np.testing.assert_array_equal(updated, q)
            self.assertEqual(report['affected_frames'], 0)

    def test_uncertain_or_crossed_hands(self):
        for state in ('low', 'crossed', 'small', 'swap', 'unflexed', 'brief'):
            q, params = sample()
            hands = params['hands']
            if state == 'low':
                hands[:, 0, :, 2] = .15
            elif state == 'crossed':
                hands[:, 1, 0] = hands[:, 0, 0]
            elif state == 'small':
                hands[..., :2] *= .25
            elif state == 'swap':
                hands[:, 0, 12] = hands[:, 1, 12]
            elif state == 'unflexed':
                q[:] = 10.
            else:
                hands[5:, 0, :, 2] = 0.
            with self.subTest(state=state):
                updated, _ = refine_grasp(q, 60, **params)
                np.testing.assert_array_equal(updated, q)

    def test_trailing_loss_does_not_open_a_confirmed_fist(self):
        q, params = sample()
        params['hands'][-18:, 0, :, 2] = 0.
        updated, _ = refine_grasp(q, 60, **params)
        np.testing.assert_allclose(updated[-1, 0], updated[60, 0])
        params['hands'][-25:-18, 0, 5:, :2] = params['hands'][-25:-18, 1, 5:, :2] - [260., 0.]
        released, _ = refine_grasp(q, 60, **params)
        np.testing.assert_array_equal(released[-1, 0], q[-1, 0])

    def test_short_gap_and_release(self):
        for duration in (8, 60):
            q, params = sample()
            start = 80
            params['hands'][start:start + duration, 0, :, 2] = 0.
            updated, _ = refine_grasp(q, 60, **params)
            middle = start + duration // 2
            if duration == 8:
                np.testing.assert_allclose(updated[middle, 0], updated[40, 0])
            else:
                np.testing.assert_array_equal(updated[middle, 0], q[middle, 0])
        q, params = sample()
        hands = params['hands']
        hands[120:, 0, 5:, :2] = hands[120:, 1, 5:, :2] - [260., 0.]
        updated, _ = refine_grasp(q, 60, **params)
        self.assertTrue(np.all(updated[60, 0] > q[60, 0]))
        np.testing.assert_array_equal(updated[120:], q[120:])


if __name__ == '__main__':
    unittest.main()
