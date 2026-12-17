import unittest
from types import SimpleNamespace

import numpy as np

from bypass import arrival_time, bypass_count, forecast, goal_distance
from run import observe, predict_menu


class BypassGeometry(unittest.TestCase):
    def test_mirrored_tracking_with_identity_pairing(self):
        start, end = np.array([0., 0.]), np.array([20., 0.])
        before = np.array([[10., 0.], [-10., 0.], [40., 0.]])
        after = np.array([[15., 0.], [2., 0.], [40., 0.]])
        for sign in (-1., 1.):
            raw = [sign * a for a in (start, end, before, after)]
            normalized = [a * sign for a in raw]
            self.assertEqual(bypass_count(*normalized, 105.), 1)
            # Same set of positions, different opponent identities.
            self.assertEqual(bypass_count(*normalized[:3], normalized[3][[2, 1, 0]], 105.), 1)
            self.assertEqual(bypass_count(*normalized[:3], normalized[3][[0, 2, 1]], 105.), 2)

    def test_backward_ties_and_missing(self):
        a, b = np.array([0., 0.]), np.array([10., 0.])
        tied = np.array([[0., 0.], [5., 0.]])
        end = np.array([[1., 0.], [10., 0.]])
        self.assertEqual(bypass_count(a, b, tied, end, 105.), 0)
        self.assertEqual(bypass_count(b, a, end, tied, 105.), 0)
        end[0] = np.nan
        with self.assertRaises(ValueError):
            bypass_count(a, b, tied, end, 105.)
        with self.assertRaises(ValueError):
            bypass_count(a, b, tied[1:], end, 105.)

    def test_uses_goal_mouth_and_both_endpoints(self):
        self.assertEqual(goal_distance(np.array([52.5, 3.66]), 105), 0)
        self.assertAlmostEqual(goal_distance(np.array([52.5, 13.66]), 105), 10)
        # A player further up the pitch can still be farther from goal.
        self.assertEqual(bypass_count([25., 0.], [40., 0.], [[26., 31.]], [[27., 31.]], 105), 0)

    def test_causal_speed_scenarios_and_pitch_boundary(self):
        origin, target = np.array([0., 0.]), np.array([14., 0.])
        zero = np.zeros(2)
        self.assertAlmostEqual(arrival_time(origin, target, zero, 14.), 1.)
        self.assertAlmostEqual(arrival_time(origin, target, np.array([2., 0.]), 14.), 14/12)
        defenders = np.array([[5., 0.]])
        self.assertEqual(forecast(origin, target, zero, defenders, np.zeros_like(defenders), 105., 68.), (1., 0.))
        self.assertEqual(forecast(origin, np.array([53., 0.]), zero, defenders, np.zeros_like(defenders), 105., 68.), (0., 1.))


class Boundary(unittest.TestCase):
    def test_future_and_undetected_positions_cannot_change_scores(self):
        frames = 165
        meta = SimpleNamespace(team_ids=np.array([1,1,1,2,2]), is_gk=np.zeros(5, bool),
                               attack_sign={1: {1: 1., 2: -1.}}, pitch_length=105., pitch_width=68.)
        xy = np.zeros((5, frames, 2), dtype=np.float32)
        xy[:, :, 0] = np.array([0, 10, 25, 15, -8])[:, None]
        tracked = np.ones((5, frames), bool)
        tracked[3, 145:] = False
        ball = np.zeros((frames, 3), dtype=np.float32)
        ball[:, 0] = -30
        pt = SimpleNamespace(period=1, xy=xy, ball_xyz=ball, ball_detected=np.ones(frames, bool), is_detected=tracked)
        snap = observe(meta, pt, 0, 155)
        self.assertFalse(snap["ball_known"])
        self.assertFalse(snap["known_now"][4])
        self.assertAlmostEqual(snap["age_s_now"][3], 1.1)
        baseline = predict_menu(meta, 0, snap)
        pt.xy[3, 145:] = 500
        pt.xy[:, 156:] = -500
        pt.ball_xyz[156:] = 500
        replay = predict_menu(meta, 0, observe(meta, pt, 0, 155))
        np.testing.assert_array_equal(replay["features"], baseline["features"])
        np.testing.assert_array_equal(replay["bypass"], baseline["bypass"])
        np.testing.assert_array_equal(replay["ids"], [1,2])


if __name__ == "__main__":
    unittest.main()
