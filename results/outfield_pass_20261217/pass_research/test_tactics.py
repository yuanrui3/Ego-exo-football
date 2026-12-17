"""Synthetic, release-only geometry checks. No match data are required."""
import math
import unittest

import numpy as np

from tactics import features


def example(mate=(28., 0.), opponent=(19., 8.), **kwargs):
    defaults = dict(origin=(0., 0.), receiver=(8., 0.), velocity=(0., 0.),
                    teammates=[mate], teammate_velocities=[[0., 0.]],
                    defenders=[opponent], defender_velocities=[[0., 0.]], half=(52.5, 34.))
    return features(**{**defaults, **kwargs})


class TacticalFeatureTests(unittest.TestCase):
    def test_open_long_route_beats_short_screened_route(self):
        # An illustrative 26.1 m wide-open switch versus a near-screened 15 m pass.
        open_route = example((34.1, 0.), (19., 8.))
        screened = example((23., 0.), (19., 1.9))
        self.assertEqual((open_route["old_advanced"], screened["old_advanced"]), (0., 1.))
        self.assertGreater(open_route["soft_advanced"], screened["soft_advanced"])
        self.assertLess(open_route["soft_advanced"], example()["soft_advanced"])
        self.assertGreater(open_route["soft_advanced"], example((34.1, 0.), (19., 4.))["soft_advanced"])

    def test_threshold_and_pitch_boundaries(self):
        at_limit = example((33., 0.))
        over = example((33.001, 0.))
        self.assertEqual(at_limit["old_advanced"], 1.)
        self.assertEqual(over["old_advanced"], 0.)
        self.assertAlmostEqual(at_limit["soft_advanced"], over["soft_advanced"], places=4)
        self.assertEqual(example(opponent=(10., 1.8))["old_advanced"], 0.)
        self.assertEqual(example(mate=(13., 0.))["old_advanced"], 1.)
        self.assertEqual(example(mate=(13., 0.), origin=(3., 0.))["old_advanced"], 1.)
        self.assertEqual(example(mate=(13., 0.), origin=(3.1, 0.))["old_advanced"], 0.)
        for data in [example(mate=(53., 0.)), example(receiver=(8., 35.)), example(mate=(30., 30.),
                                teammate_velocities=[(0., 4.)])]:
            self.assertEqual((data["soft_advanced"], data["old_advanced"]), (0., 0.))

    def test_zero_support_degenerate_segment_and_shapes(self):
        empty = example(teammates=[], teammate_velocities=[])
        coincident = example(mate=(8., 0.), opponent=(8., 0.))
        self.assertEqual(list(empty), list(coincident))
        self.assertTrue(all(type(v) is float and math.isfinite(v) for v in coincident.values()))
        self.assertTrue(all(v == 0 for k, v in empty.items() if k.startswith(("soft_", "old_"))))
        self.assertEqual(coincident["old_advanced"], 0.)
        with self.assertRaises(ValueError):
            example(teammates=[])
        with self.assertRaises(ValueError):
            example(defenders=[], defender_velocities=[])
        with self.assertRaises(ValueError):
            example(mate=(np.nan, 0.))

    def test_symmetry_and_moving_players(self):
        def side(s):
            return example(origin=(2., -13.*s), receiver=(8., 12.*s), velocity=(1., 2.*s),
                           mate=(22., 21.*s), opponent=(19., 17.*s),
                           teammate_velocities=[(0., -3.*s)], defender_velocities=[(-3., 1.*s)])
        scores = side(1)
        np.testing.assert_allclose(list(scores.values()), list(side(-1).values()))
        self.assertAlmostEqual(scores["context_switch_m"], 26.)
        self.assertAlmostEqual(scores["context_progress_m"], 6.8)
        self.assertGreater(scores["context_closing_mps"], 0.)
        self.assertGreater(scores["context_support_change"], 0.)
        self.assertEqual(example(opponent=(17., 5.), defender_velocities=[[0., -3.]])["old_advanced"], 0.)
        self.assertEqual(example(opponent=(17., 5.))["old_advanced"], 1.)

    def test_bypass_reset_and_support(self):
        scores = example(opponent=(4., 0.), mate=(-6., 0.))
        self.assertEqual(scores["context_bypassed"], 1.)
        self.assertEqual(scores["context_local_balance"], 0.)
        self.assertEqual(scores["old_outlets"], 0.)
        self.assertGreater(scores["context_reset"], scores["soft_advanced"])
        self.assertGreater(example(opponent=(10., 0.), receiver=(7., 10.))["context_indirect"],
                           example(opponent=(10., -9.), receiver=(7., 10.))["context_indirect"])

    def test_hard_rule_against_independent_segment_calculation(self):
        random = np.random.default_rng(20261216)
        for _ in range(100):
            p, r = random.uniform(-18, 18, (2, 2))
            v = random.normal(0, 2, 2)
            tm, df = random.uniform(-30, 30, (2, 8, 2))
            tv, dv = random.normal(0, 4, (2, 8, 2))
            got = features(p, r, v, tm, tv, df, dv, (52.5, 34.))
            start = r + v*.8
            gains = []
            for dest in tm + tv*1.6:
                ab = dest - start
                if (abs(dest[0]) > 52.5 or abs(dest[1]) > 34 or ab[0] < 5 or math.hypot(*ab) > 25):
                    continue
                def clearance(d):
                    t = min(1., max(0., (d-start) @ ab / (ab @ ab)))
                    return math.dist(d, start + t*ab)
                if min(clearance(d) for d in df + dv*1.6) > 1.8:
                    gains.append(dest[0] - p[0])
            self.assertEqual(got["old_outlets"], len(gains))
            self.assertEqual(got["old_best_net_gain"], max([0., *gains]))
            self.assertEqual(got["old_advanced"], sum(g >= 10 for g in gains))


if __name__ == "__main__":
    unittest.main()
