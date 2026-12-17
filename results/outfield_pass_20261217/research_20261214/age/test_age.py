from types import SimpleNamespace
import unittest

import numpy as np

from run import anchors, estimates, hidden_duration, snapshot


class MemoryAgeTests(unittest.TestCase):
    def test_reference_and_last_sighting_have_different_meanings(self):
        last = np.array([0., 0.])
        velocity = np.array([2., 0.])
        truth = np.array([2., 0.])
        self.assertEqual(estimates(last, velocity, truth, 10), [2., 0., 2., 2., 0.])
        self.assertEqual(estimates(last, velocity, truth, 10, np.array([0., 1.]))[-1], 1.)

    def test_first_gap_or_reacquisition_ends_spell(self):
        self.assertEqual(hidden_duration([False, True, False], [True] * 3), (1, "reacquired"))
        self.assertEqual(hidden_duration([False] * 4, [True, True, False, True]), (2, "camera_gap"))
        self.assertEqual(hidden_duration([False] * 5, [True] * 5), (5, "period_end"))

    def test_cone_exit_is_deduplicated_and_forecast_snapshot_ignores_future(self):
        meta = SimpleNamespace(team_ids=np.array([1, 2, 2]), is_gk=np.zeros(3, dtype=bool),
                               attack_sign={1: {1: 1., 2: -1.}})
        xy = np.zeros((3, 100, 2), dtype=np.float32)
        xy[1, :, 0] = 5
        xy[1, 71:, 0] = -5
        # An undetected opponent has no coordinate in the observation packet.
        xy[2, :, :] = np.nan
        pt = SimpleNamespace(xy=xy, period=1, ball_xyz=np.full((100, 3), np.nan, dtype=np.float32),
                             ball_detected=np.zeros(100, dtype=bool))
        events = [dict(period=1, passer_idx=0, fi=t) for t in (75, 78)]
        found, counts = anchors(meta, {1: pt}, events)
        self.assertEqual(found, [(1, 0, 70, 1)])
        self.assertEqual(counts["transition_observations_before_dedup"], 2)
        before = snapshot(meta, pt, 0, 70, "movement_causal")
        pt.xy[:, 71:] = 999.
        after = snapshot(meta, pt, 0, 70, "movement_causal")
        for field in ("last_xy", "last_vel", "opp_order", "seq_feat"):
            np.testing.assert_equal(before[field], after[field])
        self.assertFalse(before["known_now"][2])
        self.assertFalse(before["ball_known"])


if __name__ == "__main__":
    unittest.main()
