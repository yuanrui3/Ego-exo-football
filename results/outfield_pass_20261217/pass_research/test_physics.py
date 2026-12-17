"""Synthetic tests only. No event files or stored match predictions."""
import unittest
import numpy as np

import physics as ph


def evaluate(length=28., defender=(14., 3.), vel=(0., 0.), receiver_vel=(0., 0.)):
    return ph.features([0, 0], [length, 0], receiver_vel, [defender], [vel])


class FlightTests(unittest.TestCase):
    def test_distance_velocity_and_aim(self):
        for xy, velocity in [((6, 2), (2, -1)), ((7, 0), (-6.5, 0)), ((35, 12), (1, 5)),
                             ((1, 0), (6.5, 0)), ((61, -40), (-2, -3))]:
            xy, velocity = np.array(xy), np.array(velocity)
            times, aim, ok = ph._flights(xy, velocity)
            self.assertTrue(ok.any())
            np.testing.assert_allclose(aim, xy + velocity * np.minimum(times[:, None], ph.LEAD))
            travel = times * (ph._SPEED - ph._DRAG * times / 2)
            np.testing.assert_allclose(np.linalg.norm(aim[ok], axis=1), travel[ok], atol=1e-9)
            self.assertTrue(np.all(times[~ok] == 0))
        approaching = evaluate(18, receiver_vel=(-3, 0))
        leaving = evaluate(18, receiver_vel=(3, 0))
        self.assertLess(approaching["ground_flight_s"], leaving["ground_flight_s"])
        self.assertGreater(leaving["motion_radial_mps"], 0.)

    def test_range_and_no_artificial_25m_boundary(self):
        for d in (24.9, 25.1, 28):
            self.assertEqual(evaluate(d, defender=(12, 25))["ground_safe_share"], 1.)
        self.assertEqual(evaluate(36.)["ground_reachable_share"], 1.)
        self.assertEqual(evaluate(36.01)["ground_reachable_share"], .75)
        for d in (0., 160.):
            result = evaluate(d)
            for kind in ("ground_", "air_"):
                self.assertEqual(result[kind + "reachable_share"], 0.)
                self.assertEqual(result[kind + "safe_share"], 0.)
            self.assertTrue(all(type(v) is float and np.isfinite(v) for v in result.values()))
            self.assertEqual(list(result), list(evaluate()))

    def test_faster_kick_can_beat_crossing_defender(self):
        t, aim, feasible = ph._flights(np.array([28., 0.]), np.zeros(2))
        gap, when, arrival = ph._clearance(t, aim, np.array([[14., 2.]]), np.zeros((1, 2)))
        self.assertTrue(feasible.all())
        self.assertLess(gap[0], 0.)
        self.assertGreater(gap[3], 0.)
        self.assertLess(when[3], when[0])
        self.assertTrue((gap <= arrival + 1e-9).all())
        self.assertTrue(((when >= 0.) & (when <= t + 1e-12)).all())

    def test_momentum_pressure_and_air(self):
        closing, retreating = evaluate(vel=(0, -3)), evaluate(vel=(0, 3))
        self.assertLess(closing["ground_safe_share"], retreating["ground_safe_share"])
        self.assertLess(closing["ground_margin_m"], retreating["ground_margin_m"])
        midfield = evaluate(defender=(14, 0))
        target = evaluate(defender=(28, 0))
        self.assertEqual(midfield["ground_safe_share"], 0.)
        self.assertGreater(midfield["air_safe_share"], 0.)
        self.assertEqual(target["air_safe_share"], 0.)
        self.assertLess(target["ground_arrival_margin_m"], midfield["ground_arrival_margin_m"])
        self.assertEqual(target["ground_receive_space_m"], 0.)

    def test_translate_reflect_reverse_defender_order(self):
        p, r, v = np.array([2., -5.]), np.array([20., 9.]), np.array([4., 1.])
        d = np.array([[17., 13.], [22., -2.]])
        u = np.array([[-1., 4.], [3., -2.]])
        base = ph.features(p, r, v, d, u)
        sign = np.array([-1., 1.])
        mirror = ph.features(p*sign + 20., r*sign + 20., v*sign, d[::-1]*sign + 20., u[::-1]*sign)
        np.testing.assert_allclose(list(base.values()), list(mirror.values()), atol=1e-9)

    def test_dense_reference_at_intermediate_times(self):
        # Compute exact position and reach independently on a much finer time
        # grid. Explicitly include the instants where aerial eligibility changes.
        xy, velocity = np.array([27., -4.]), np.array([1., 2.])
        defenders, velocities = np.array([[7., 3.], [24., -6.]]), np.array([[-3., -4.], [0., 1.]])
        times, aims, ok = ph._flights(xy, velocity)
        margins, _, _ = ph._clearance(times, aims, defenders, velocities)
        for i in np.flatnonzero(ok):
            end = times[i]
            t = np.linspace(0., end, 40001)
            if i >= 4:
                height = 9.81 * t * (end - t) / 2
                t = t[height <= 2.]
                if end*end > 16 / 9.81:
                    t = np.r_[t, (end + np.array([-1., 1.])*np.sqrt(end*end - 16/9.81))/2]
            speed = ph.SPEEDS[i % 4]
            position = speed * t - (t*t if i < 4 else 0.)
            ball = np.outer(position, aims[i] / np.linalg.norm(aims[i]))
            minimum = float("inf")
            for d, u in zip(defenders, velocities, strict=True):
                tau = (6.5 + np.linalg.norm(u)) / 4
                s = np.maximum(t - .2, 0.)
                integral = np.where(s < tau, .5*s*s/tau, s - tau/2)
                midpoint = d + np.outer(t - integral, u)
                gap = np.linalg.norm(ball - midpoint, axis=1) - .7 - 6.5*integral
                minimum = min(minimum, gap.min())
            self.assertLessEqual(abs(margins[i] - minimum), .011)

    def test_bad_data_rejected(self):
        for d, v in [([], []), ([[1, 2]], []), ([[np.nan, 2]], [[0, 1]])]:
            with self.assertRaises(ValueError):
                ph.features([0, 0], [1, 0], [0, 0], d, v)


if __name__ == "__main__":
    unittest.main()
