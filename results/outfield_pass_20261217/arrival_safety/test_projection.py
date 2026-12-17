"""Synthetic checks for release-only arrival and synchronized path geometry."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pass_research"))
import dataset
import numpy as np
from projection import _gaps, features


FI = 15


def scene():
    meta = SimpleNamespace(team_ids=np.array([1, 1, 1, 2, 2]), is_gk=np.zeros(5, bool),
                           attack_sign={1: {1: 1., 2: -1.}}, pitch_length=105., pitch_width=68.)
    points = np.array([[0, 0], [10, 0], [16, 2], [5, 3], [8, -3]], dtype=np.float32)
    pt = SimpleNamespace(period=1, xy=np.repeat(points[:, None, :], FI + 6, axis=1),
                         is_detected=np.ones((5, FI + 6), bool), ball_detected=np.ones(FI + 6, bool),
                         ball_xyz=np.zeros((FI + 6, 3), np.float32))
    return meta, pt


def clock(distance):
    return np.rint(distance).astype(int)


class PathTests(unittest.TestCase):
    def test_timing_matters_for_crossing(self):
        def gaps(speed):
            return _gaps(np.zeros(2), np.array([10., 0.]), np.array([[5., 3.]]),
                         np.array([[0., speed]]), np.array(1.))
        # Same point on the pitch at half time versus after the ball has passed.
        np.testing.assert_allclose(gaps(-6), [3., 0.])
        np.testing.assert_allclose(gaps(-3), [0., 15. / np.sqrt(109)])

    def test_equal_velocity_endpoints_and_zero_length(self):
        d = np.array([[2., 1.]])
        paths = _gaps(np.zeros(2), np.array([[10., 0.], [1., 0.], [0., 0.], [20., 0.]]),
                      d, np.array([[10., 0.]]), np.ones(4))[1]
        np.testing.assert_allclose(paths, [np.sqrt(5), np.sqrt(5), np.sqrt(5), 1.])
        np.testing.assert_allclose(_gaps(np.zeros(2), np.zeros(2), d, np.zeros_like(d),
                                        np.array(.5)), [np.sqrt(5), np.sqrt(5)])

    def test_random_paths_against_independent_time_grid(self):
        rng = np.random.default_rng(166)
        origin = rng.normal(size=2)
        ends = rng.normal(size=(12, 2)) * 15
        d = rng.normal(size=(4, 2)) * 8
        v = rng.normal(size=(4, 2)) * 6
        times = rng.uniform(.1, 3., size=len(ends))
        arrival, path = _gaps(origin, ends, d, v, times)
        for t, end, gap, snapshot in zip(times, ends, path, arrival):
            expected = dataset.point_to_segment_dist(d + t*v, origin, end)[0].min()
            self.assertAlmostEqual(expected, snapshot, places=12)
            ticks = np.linspace(0., t, 10001)[:, None, None]
            player = d + ticks * v
            ball = origin + ticks/t * (end - origin)
            sampled = np.linalg.norm(player - ball, axis=-1).min()
            speed = np.linalg.norm(v - (end - origin)/t, axis=-1).max()
            self.assertLessEqual(gap, sampled + 1e-12)
            self.assertLessEqual(sampled - gap, speed * t / 20000 + 1e-12)


class MenuTests(unittest.TestCase):
    def test_menu_alignment_and_original_lane(self):
        meta, pt = scene()
        pt.xy[1, :, 1] += .2 * (np.arange(FI + 6) - FI)
        pt.xy[3, :, 1] -= .1 * (np.arange(FI + 6) - FI)
        pt.is_detected[2, FI-2:FI+1] = False
        pt.is_detected[4, FI] = False
        old, _ = dataset.candidates(meta, pt, 0, FI)
        ids = [2, 1]
        result = features(meta, pt, 0, FI, ids, clock)
        for key in ("lane", "distance"):
            np.testing.assert_allclose(result[key], [old[j][key] for j in ids], atol=1e-12, rtol=0.)
        np.testing.assert_array_equal(result["frames"], [16, 10])
        np.testing.assert_allclose(result["age_s"], [.3, 0.])
        np.testing.assert_allclose(result["opponent_age_s"], .05)
        np.testing.assert_allclose(result["arrival_early"][1], result["lane"][1])
        self.assertTrue(all(v.shape == (2,) and np.isfinite(v).all() for v in result.values()))
        empty = features(meta, pt, 0, FI, [], clock)
        self.assertEqual(list(result), list(empty))
        self.assertTrue(all(v.shape == (0,) for v in empty.values()))

    def test_prefix_detection_and_visibility(self):
        meta, pt = scene()
        pt.is_detected[3, FI] = False
        pt.is_detected[1, FI] = False
        pt.xy[4, :, 0] = -2.  # behind the actor
        pt.ball_detected[FI] = False
        before = features(meta, pt, 0, FI, [1], clock)
        pt.xy[4, :, 0] = -45.
        pt.xy[~pt.is_detected] = 300.
        pt.xy[:, FI+1:] = -100.
        pt.ball_xyz[FI:] = -100.
        after = features(meta, pt, 0, FI, [1], clock)
        self.assertEqual(after["opponents"][0], 1.)
        for key in before:
            np.testing.assert_array_equal(before[key], after[key])

    def test_clock_offsets_and_unclipped_bounds(self):
        meta, pt = scene()
        pt.xy[1, :, 0] = 43.5 + np.arange(FI + 6) - FI
        result = features(meta, pt, 0, FI, [1, 2], lambda _: np.array([9, 1], dtype=np.uint8))
        np.testing.assert_array_equal(result["inside_early"], [1., 1.])
        np.testing.assert_array_equal(result["inside"], [1., 1.])
        np.testing.assert_array_equal(result["inside_late"], [0., 1.])
        self.assertEqual(result["path_early"][1], result["path"][1])
        pt.xy[1, :, 0] += 2.
        with self.assertRaises(ValueError):
            features(meta, pt, 0, FI, [1], clock)

    def test_rejects_unsupported_inputs(self):
        meta, pt = scene()
        for bad in ([0], [-1], [3], [1.2]):
            with self.assertRaises(ValueError):
                features(meta, pt, 0, FI, bad, clock)
        for bad in ([0], [1.2], [np.nan], [9, 9]):
            with self.assertRaises(ValueError):
                features(meta, pt, 0, FI, [1], lambda _: bad)
        pt.is_detected[1, FI-9:FI+1] = False
        self.assertEqual(features(meta, pt, 0, FI, [1], clock)["age_s"][0], 1.)
        pt.is_detected[1, FI-10] = False
        with self.assertRaises(ValueError):
            features(meta, pt, 0, FI, [1], clock)
        pt.is_detected[3:] = False
        with self.assertRaises(ValueError):
            features(meta, pt, 0, FI, [2], clock)


if __name__ == "__main__":
    unittest.main()
