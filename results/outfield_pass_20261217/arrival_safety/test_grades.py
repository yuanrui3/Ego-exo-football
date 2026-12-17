"""Synthetic lineups and trajectories only."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pass_research"))
from grades import grade, NAMES, _path_gap
from horizon_check import grade as arrival_grade


def clock(d):
    return np.full(np.shape(d), 4, dtype=int)


class ArrivalGradesTest(unittest.TestCase):
    def setUp(self):
        self.meta = SimpleNamespace(team_ids=np.repeat([1, 2], [11, 12]),
                                    attack_sign={1: {1: 1., 2: -1.}},
                                    pitch_length=105, pitch_width=68)
        xy = np.zeros((23, 20, 2))
        xy[1] = [10, 0]
        xy[2] = [30, 0]
        xy[3:11] = [-30, -10]
        xy[11:22] = [-5, -20]
        xy[22] = np.nan  # inactive substitute
        self.pt = SimpleNamespace(xy=xy, n_frames=xy.shape[1], period=1)

    def results(self, tick=clock, fi=0):
        values = grade(self.meta, self.pt, 0, fi, 1, 10., tick)
        return dict(zip(NAMES, values, strict=True))

    def test_shift_each_leg_and_preserve_nominal_parity(self):
        # Durations of 2, 4 and 6 frames imply endpoints at 4, 8 and 12.
        self.pt.xy[2, 4] = [40, 0]
        self.pt.xy[2, 12] = [48, 0]
        got = self.results()
        expected = arrival_grade(self.meta, self.pt, 0, 0, 1, 10., clock)
        np.testing.assert_array_equal([got[k] for k in NAMES[:3]], expected)
        self.assertEqual((got["chain25"], got["chain35"]), (1, 1))
        self.assertEqual((got["chain25_early"], got["chain35_early"]), (0, 1))
        self.assertEqual((got["chain25_late"], got["chain35_late"]), (0, 0))

    def test_interpolated_crossing_by_last_defender(self):
        # No sampled point is close. At 0.05 s the defender and ball meet.
        self.pt.xy[21, :2] = [[1.25, 2], [1.25, -2]]
        got = self.results()
        self.assertEqual((got["clear"], got["path07"], got["path18"]), (1, 0, 0))

    def test_defender_enters_lane_after_ball(self):
        self.pt.xy[11, 4] = [1, 0]
        got = self.results()
        self.assertEqual((got["clear"], got["path07"], got["path18"]), (0, 1, 1))

    def test_inclusive_times_and_strict_thresholds(self):
        for x, y, expected in [(0, .7, (0, 0)), (5, 1.8, (1, 0)), (10, 1.81, (1, 1)),
                               (10, .2, (0, 0))]:
            self.pt.xy[15] = [x, y]
            got = self.results()
            self.assertEqual((got["path07"], got["path18"]), expected)

    def test_constant_relative_displacement(self):
        tracks = np.array([[[0., 2.], [5., 2.], [10., 2.]]])
        self.assertEqual(_path_gap([0., 0.], [10., 0.], tracks), 2.)

    def test_mid_path_replacement_is_unknown(self):
        self.pt.xy[22, 3] = self.pt.xy[11, 3]
        self.pt.xy[11, 3] = np.nan
        got = self.results()
        self.assertTrue(all(np.isnan(got[k]) for k in ("clear", "path07", "path18", "chain25")))
        self.assertEqual(got["clear_early"], 1)

    def test_period_end_and_minimum_one_frame(self):
        got = self.results(fi=15)
        self.assertEqual((got["clear"], got["path18"]), (1, 1))
        self.assertTrue(np.isnan(got["clear_late"]) and np.isnan(got["chain25"]))
        tiny = self.results(lambda d: np.ones(np.shape(d), dtype=np.uint8), fi=18)
        self.assertEqual(tiny["clear_early"], 1)
        self.assertTrue(np.isnan(tiny["chain25_early"]))

    def test_grade_uses_actual_arrival_position_and_nonzero_release(self):
        self.pt.xy[1, 9] = [0, 10]
        self.pt.xy[11, 7] = [0, 5]
        self.assertEqual(self.results(fi=5)["path07"], 0)


if __name__ == "__main__":
    unittest.main()
