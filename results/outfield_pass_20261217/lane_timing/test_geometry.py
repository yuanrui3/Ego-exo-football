"""Checks for continuous timing geometry independent of football tracking files."""
import unittest

import numpy as np

from geometry import potential_reach, tracked_proximity


class TimingGeometryTests(unittest.TestCase):
    def test_fast_ball_passes_defender_before_arrival(self):
        result = potential_reach([0, 1], [[0, 0], [10, 0]], [[1, 3]], ["marker"], speed_mps=6.5)
        self.assertEqual(result["defender_id"], "marker")
        self.assertGreater(result["margin_s"], 0)
        self.assertAlmostEqual(result["time_s"], (1 + 3 * 6.5 / np.sqrt(100 - 6.5**2)) / 10)

    def test_hit_and_contact_disk_exit_between_frames(self):
        ball = [[0, 0], [10, 0]]
        defenders = [[60, 60], [5, 0]]
        hit = potential_reach([0, 1], ball, defenders, speed_mps=2)
        arm = potential_reach([0, 1], ball, defenders, speed_mps=2, radius_m=1)
        self.assertEqual(hit["defender_index"], 1)
        self.assertAlmostEqual(hit["time_s"], 0.5)
        self.assertAlmostEqual(hit["margin_s"], -0.5)
        self.assertAlmostEqual(arm["time_s"], 0.6)
        self.assertAlmostEqual(arm["margin_s"], -0.6)

    def test_ball_slower_than_defender_and_delayed_start(self):
        result = potential_reach([0.2, 0.7], [[2, 0], [2.5, 0]], [[0, 0]], speed_mps=2)
        self.assertAlmostEqual(result["time_s"], 0.7)
        self.assertAlmostEqual(result["margin_s"], 2.5 / 2 - 0.7)

    def test_synchronized_positions_do_not_credit_arriving_late(self):
        ball = [[0, 0], [10, 0]]
        later = tracked_proximity([0, 1], ball, [[[5, 3]], [[5, 0]]])
        expected_t = 59 / 109
        self.assertAlmostEqual(later["time_s"], expected_t)
        self.assertGreater(later["gap_m"], 1.4)
        hit = tracked_proximity([0, 1], ball, [[[5, -2]], [[5, 2]]])
        self.assertAlmostEqual(hit["time_s"], 0.5)
        self.assertAlmostEqual(hit["gap_m"], 0)
        np.testing.assert_allclose(hit["defender_xy"], hit["ball_xy"])

    def test_missing_coordinate_does_not_bridge_frames(self):
        ball = [[0, 0], [np.nan, np.nan], [10, 0]]
        defenders = [[[5, 0]]] * 3
        self.assertAlmostEqual(tracked_proximity([0, 1, 2], ball, defenders)["gap_m"], 5)
        hit = potential_reach([0, 1, 2], ball, [[5, 0]], speed_mps=1)
        self.assertAlmostEqual(hit["margin_s"], 3)
        self.assertIsNone(potential_reach([0], [[np.nan, np.nan]], [[1, 1]]))
        self.assertIsNone(tracked_proximity([0], [[1, 1]], [[[np.nan, np.nan]]]))

    def test_exact_solution_against_densely_sampled_oracle(self):
        rng = np.random.default_rng(3719)
        times = np.array([0, .13, .58, .92])
        ball = rng.normal(size=(4, 2)) * 4
        defenders = rng.normal(size=(6, 2)) * 5
        tracked = rng.normal(size=(4, 6, 2)) * 4
        dense_times = np.linspace(0, times[-1], 25001)
        dense_ball = np.stack([np.interp(dense_times, times, axis) for axis in ball.T], axis=1)
        for radius in (0, .8, 1.8):
            d = np.linalg.norm(dense_ball[:, None] - defenders, axis=2)
            dense_margin = (np.maximum(d - radius, 0) / 6.5 - dense_times[:, None]).min()
            exact = potential_reach(times, ball, defenders, speed_mps=6.5, radius_m=radius)
            self.assertLessEqual(exact["margin_s"], dense_margin + 1e-12)
            self.assertAlmostEqual(exact["margin_s"], dense_margin, delta=2e-4)
        dense_gap = np.inf
        for player in np.moveaxis(tracked, 1, 0):
            dense_player = np.stack([np.interp(dense_times, times, axis) for axis in player.T], axis=1)
            dense_gap = min(dense_gap, np.linalg.norm(dense_player - dense_ball, axis=1).min())
        exact = tracked_proximity(times, ball, tracked)
        self.assertLessEqual(exact["gap_m"], dense_gap + 1e-12)
        self.assertAlmostEqual(exact["gap_m"], dense_gap, delta=1e-3)


if __name__ == "__main__":
    unittest.main()
