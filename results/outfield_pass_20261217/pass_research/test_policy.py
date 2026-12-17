"""Synthetic menu tests. No match files or fitted models required."""
import json
import unittest
import numpy as np
from policy import choose, evaluate


def game(switches, stays=0):
    """Every switch initially gains an outlet without a clearance change."""
    n = switches + stays
    order = np.repeat(np.arange(n), 2)
    higher = np.tile([0., 1.], n)
    full = higher.copy()
    full[2 * switches:] = 0.
    choices = choose(order, .10 + .02 * higher, 2. + higher, higher, -higher, full)
    grades = np.tile(np.array([[1., 0., 0.], [1., 1., 1.]]), (n, 1))
    return choices, grades


class PolicyTest(unittest.TestCase):
    def test_original_first_and_ordered_ties(self):
        out = choose([0, 3, 3, 3, 9, 9], [.1, .12, .12, .1, .1, .1],
                     [2.] * 6, [0, 1, 5, 2, 4, 0], [0, 2, 2, 2, 0, 0],
                     [0, 1, 1, 0, 1, 4])
        self.assertEqual({k: v.tolist() for k, v in out.items()},
                         dict(first=[3, 4], full=[1, 5], hard=[3, 4],
                              advanced=[2, 4], size=[3, 2]))

    def test_exact_safety_constraints_and_reference_exemption(self):
        # Gap, ceiling and clearance are each binding on a separate menu.
        scores = [0, 1] * 6
        out = choose(np.repeat(np.arange(6), 2),
                     [.10, .15, .10, .1501, .15, .20, .18, .201, .08, .09, .21, .22],
                     [0., 2.] * 4 + [1., 1.8, 1., 5.], scores, scores, scores)
        self.assertEqual(out["size"].tolist(), [2, 1, 2, 1, 1, 1])
        self.assertEqual(out["full"].tolist(), [1, 2, 5, 6, 8, 10])
        counts = evaluate([(out, np.zeros((12, 3)))])["eligibility"]
        self.assertEqual(counts["fallback"], 4)
        self.assertEqual(counts["with_alternative"], 2)

    def test_pairwise_missing_and_gains_losses(self):
        c, t = game(4, 1)
        t[1, :] = 0
        t[2, :] = 0
        t[5, 0] = t[6, 0] = np.nan
        result = evaluate([(c, t)])["full"]
        self.assertEqual(result["switched"]["n"], 4)
        self.assertEqual(result["all"]["clear"]["graded"], 3)
        self.assertEqual(result["switched"]["clear"],
                         dict(graded=2, missing=2, reference=1, selected=1, gained=1, lost=1,
                              reference_rate=.5, selected_rate=.5, delta_pp=0., ci95_pp=[0., 0.]))
        self.assertEqual(result["switched"]["chain25"]["graded"], 4)
        self.assertEqual(result["switched"]["chain25"]["delta_pp"], 75.)
        self.assertEqual(result["all"]["chain25"]["delta_pp"], 60.)

    def test_gate_uses_every_game_and_both_chains(self):
        passing = evaluate([game(10), game(12)])
        self.assertTrue(passing["full"]["advance"])
        self.assertTrue(passing["advanced"]["advance"])
        self.assertFalse(passing["hard"]["advance"])
        self.assertFalse(evaluate([game(9), game(13)])["full"]["advance"])
        c, t = game(12)
        t[::2, 2] = 1.
        result = evaluate([(c, t)])["full"]
        self.assertFalse(result["advance"])
        self.assertTrue(result["checks"]["chain25"])
        self.assertFalse(result["checks"]["chain35"])

    def test_no_dilution_by_stays_or_large_games(self):
        c, t = game(10, 100)
        t[1, :] = 0.
        result = evaluate([(c, t), game(90)])["full"]
        self.assertEqual(result["switches_per_game"], [10, 90])
        self.assertEqual(result["switch_rate"], .5)
        self.assertEqual(result["switched"]["clear"]["delta_pp"], -1.)
        self.assertEqual(result["switched"]["clear"]["ci95_pp"], [-10., 0.])
        self.assertFalse(result["advance"])
        c, t = game(20)
        t[1, :] = 0.
        self.assertTrue(evaluate([(c, t), game(90)])["full"]["advance"])

    def test_empty_menus_and_absent_grades_are_json_safe(self):
        empty = evaluate([game(0)])
        self.assertEqual(empty["eligibility"]["menus"], 0)
        self.assertIsNone(empty["full"]["switch_rate"])
        c, t = game(10)
        t[::2, 0] = np.nan
        result = evaluate([(c, t)])
        self.assertEqual(result["full"]["switched"]["clear"]["ci95_pp"], [None, None])
        self.assertFalse(result["full"]["advance"])
        json.dumps([empty, result], allow_nan=False)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            choose([0, 1, 0], *([[1.] * 3] * 5))
        with self.assertRaises(ValueError):
            choose([0, 0], [.1, np.nan], *([[1.] * 2] * 4))


if __name__ == "__main__":
    unittest.main()
