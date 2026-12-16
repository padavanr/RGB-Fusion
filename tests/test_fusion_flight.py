import unittest

import numpy as np

from mocap.fusion_flight import correct_flight, _MASS


def jump(fps=60, count=1):
    """Fixed camera, 1.8 m actor, flat predicted root and visible 0.6 s jumps."""
    n = round(fps*1.5*count)
    time = np.arange(n)/fps
    t = np.clip(time % 1.5 - .4, 0., .6)
    y = 4.905*t*(.6-t)
    x = -.45*(np.floor(time/1.5) + t/.6)
    rest = np.zeros((22, 3))
    rest[:, 1] = 1.
    rest[[16, 17], 1] = 1.5
    rest[[7, 8, 10, 11], 1] = .05
    pose = np.broadcast_to(np.eye(3)[:, :2].reshape(6), (n, 52, 6)).copy()
    travel = np.zeros((n, 3), np.float32)
    boxes = np.tile([300., 160., 550., 700.], (n, 1))
    boxes[:, [1, 3]] -= 300*y[:, None]
    boxes[:, [0, 2]] -= 300*x[:, None]
    body = np.ones((n, 12, 3))
    body[:, :, 0] = 425 - 300*x[:, None]
    body[:, :, 1] = 400 - 300*y[:, None]
    body[:, :2, 1] -= 150.
    body[:, -2:, 1] += 285.
    camera = np.tile([0., 0., 4.], (n, 1))
    k = np.array([[1200., 0., 640.], [0., 1200., 360.], [0., 0., 1.]])
    contacts = np.repeat((y < .01)[:, None], 4, axis=1).astype(float)
    return dict(pose=pose, travel=travel, rest=rest, fps=fps, fixed=True, body=body,
                boxes=boxes, visible=np.ones(n, bool), contacts=contacts, camera=camera,
                k=k, size=(1280, 720)), y


def hop(fps):
    data, high = jump(fps)
    t = np.clip(np.arange(len(high))/fps - .4, 0., .3)
    y = 4.905*t*(.3-t)
    data['boxes'][:, [1, 3]] += 300*(high-y)[:, None]
    data['boxes'][:, [0, 2]] = [300., 550.]
    data['body'][:, :, 0] = 425.
    data['body'][:, :, 1] += 300*(high-y)[:, None]
    data['contacts'][:] = (y < .01)[:, None]
    return data, y


class FlightTest(unittest.TestCase):
    def test_com_and_timing(self):
        self.assertAlmostEqual(float(_MASS.sum()), 1.)
        for fps in (24, 30, 60, 120):
            with self.subTest(fps=fps):
                data, y = jump(fps)
                previous = {k: v.copy() for k, v in data.items() if isinstance(v, np.ndarray)}
                track, report = correct_flight(**data)
                self.assertEqual(len(report['intervals']), 1)
                self.assertLess(float(np.max(np.abs(track[:, 1]-y))), .13)
                self.assertEqual(track.dtype, data['travel'].dtype)
                for k, v in previous.items():
                    np.testing.assert_array_equal(data[k], v)

    def test_two_jumps_and_no_slip_between_landings(self):
        data, _ = jump(count=2)
        track, info = correct_flight(**data)
        self.assertEqual(len(info['intervals']), 2)
        for t, target in [(0, 0.), (72, -.45), (-1, -.9)]:
            self.assertAlmostEqual(float(track[t, 0]), target, delta=.055)
        self.assertEqual(float(np.ptp(track[70:100, 0])), 0.)
        np.testing.assert_array_equal(track[70:100, 1:], 0.)

    def test_precision_keeps_horizontal_calibration(self):
        data, _ = jump()
        track, info = correct_flight(precision=True, **data)
        self.assertEqual(len(info["intervals"]), 1)
        np.testing.assert_array_equal(track[:, ::2], data["travel"][:, ::2])

    def test_partial_arc_retains_lateral_jump_at_both_frame_rates(self):
        samples = []
        for fps in (30, 60):
            data, y = jump(fps)
            # A reasonable vertical estimate used to suppress all lateral travel.
            data['travel'][:, 1] = .90*y
            track, info = correct_flight(**data)
            self.assertEqual(len(info['intervals']), 1)
            self.assertEqual(info['intervals'][0]['lift_m'], 0.)
            np.testing.assert_array_equal(track[:, 1:], data['travel'][:, 1:])
            self.assertAlmostEqual(float(track[-1, 0]), -.45, places=5)
            self.assertLess(float(np.max(abs(np.diff(track[:, 0])))*fps), .8)
            self.assertTrue(np.all(track[fps:, 0] == track[-1, 0]))
            samples.append(track[::fps//30])
            precision, info = correct_flight(precision=True, **data)
            self.assertFalse(info['intervals'])
            np.testing.assert_array_equal(precision, data['travel'])
        np.testing.assert_allclose(samples[0], samples[1], atol=1e-6)

    def test_recover_partial_and_collapsed_arcs_without_moving_contacts(self):
        samples = []
        for fps, gain in ((30, .65), (60, -.20)):
            data, y = jump(fps)
            data['travel'][:, 1] = gain*y
            # Move the world origin. Ground estimation must remain relative.
            data['travel'] += np.array([3., 1.7, -2.])
            track, info = correct_flight(**data)
            self.assertEqual(len(info['intervals']), 1)
            np.testing.assert_allclose(track[:, 1]-1.7, y, atol=.01)
            np.testing.assert_array_equal(track[y == 0., 1:], data['travel'][y == 0., 1:])
            samples.append(track[::fps//30])
        np.testing.assert_allclose(samples[0], samples[1], atol=1e-5)

    def test_no_lift_on_steps_or_hand_support(self):
        for fault in ('step', 'hidden_foot', 'hand_near_floor', 'both_hands_lost',
                      'early_hand', 'weak_com', 'late_foot'):
            with self.subTest(fault=fault):
                data, y = jump()
                body = data['body']
                if fault == 'step':
                    body[:, -1, 1] = 685.
                elif fault == 'hidden_foot':
                    body[31:53, -1, 2] = .05
                elif fault == 'hand_near_floor':
                    body[33:46, 4, 1] = 650.
                elif fault == 'both_hands_lost':
                    body[31:53, 4:6, 2] = .05
                elif fault == 'early_hand':
                    body[28:31, 5, 1] = 690.
                elif fault == 'late_foot':
                    body[54:57, -1, 1] = 685.
                elif fault == 'weak_com':
                    body[:, :8, 1] += 200*y[:, None]
                track, info = correct_flight(**data)
                self.assertFalse(info['intervals'])
                np.testing.assert_array_equal(track, data['travel'])

    def test_short_hop_with_false_one_foot_contact(self):
        for fps in (30, 60):
            data, y = hop(fps)
            middle = round(.55 * fps)
            data['contacts'][middle:middle+round(.05*fps), :2] = 1.
            track, info = correct_flight(**data)
            self.assertEqual(len(info['intervals']), 1)
            np.testing.assert_allclose(track[:, 1], y, atol=.005)
            np.testing.assert_array_equal(track[:, ::2], data['travel'][:, ::2])
            np.testing.assert_array_equal(track[y == 0.], data['travel'][y == 0.])

    def test_weak_hop_evidence_preserves_the_original(self):
        for fault in ('double_support', 'one_low', 'occluded', 'hand', 'flat_box',
                      'flat_torso', 'moving', 'already_correct', 'crop', 'step'):
            with self.subTest(fault=fault):
                data, y = hop(60)
                if fault == 'double_support':
                    data['contacts'][32:35] = 1.
                elif fault == 'one_low':
                    data['body'][:, -1, 1] = 685.
                elif fault == 'occluded':
                    data['body'][30:34, -1, 2] = 0.
                elif fault == 'hand':
                    data['body'][30:34, 4, 1] = 675.
                elif fault == 'flat_box':
                    data['boxes'][:, 3] = 700.
                elif fault == 'flat_torso':
                    data['body'][:, :8, 1] += 300*y[:, None]
                elif fault == 'moving':
                    data['fixed'] = False
                elif fault == 'already_correct':
                    data['travel'][:, 1] = y
                elif fault == 'crop':
                    data['boxes'][34, 0] = 0.
                elif fault == 'step':
                    data['body'][:, -1, 1] -= 40*np.sin(np.arange(len(y))*.25)
                track, info = correct_flight(**data)
                self.assertFalse(info['intervals'])
                np.testing.assert_array_equal(track, data['travel'])

    def test_noisy_silhouette_has_no_second_liftoff(self):
        for fps in (30, 60):
            data, y = jump(fps)
            high = y > .24
            data['boxes'][high, 3] += 12*np.sin(np.arange(high.sum()) * 1.6)
            track, info = correct_flight(**data)
            self.assertEqual(len(info['intervals']), 1)
            speed = np.diff(track[y > .01, 1]) * fps
            self.assertLess(float(np.max(np.diff(speed))), 0.)

    def test_reject_weak_evidence(self):
        for fault in ("moving", "ankles", "wrist_support", "crop", "lost", "torso",
                      "cut", "contact", "no_contact", "static_torso", "correct", "missing", "nan"):
            with self.subTest(fault=fault):
                data, y = jump()
                if fault == "moving":
                    data["fixed"] = False
                elif fault == "ankles":
                    data["body"][:, -2:, 2] = 0.
                elif fault == "wrist_support":
                    data["body"][:, 4, 1] = 690.
                elif fault == "crop":
                    data["boxes"][:, 3] += 20.
                elif fault == "lost":
                    data["visible"][41] = False
                elif fault == "torso":
                    data["body"][30:55, :8, 2] = .05
                elif fault == "cut":
                    data["boxes"][40:, 0] -= 260.
                elif fault == "contact":
                    data["contacts"][:] = 1.
                elif fault == "no_contact":
                    data["contacts"][:] = 0.
                elif fault == "static_torso":
                    data["body"][:, :8, 1] += 300*y[:, None]
                elif fault == "correct":
                    data["travel"][:, 1] = y
                elif fault == "missing":
                    data["body"] = None
                elif fault == "nan":
                    data["body"][50, 0, 1] = np.nan
                track, report = correct_flight(**data)
                self.assertFalse(report["intervals"])
                np.testing.assert_array_equal(data["travel"], track)
