"""Synthetic inference tests. These do not open tracking or train a model."""
import itertools
import unittest
from dataset import np, SPEC, files
from inference import draws, ratio_ci, equal_games
from study import summarize, select_top
from models import factual, PHYS, RISK, VALUE


class StudyTests(unittest.TestCase):
    def test_exact_distribution(self):
        num = np.array([-3., 0., 6., -2.])
        den = np.array([6., 1., 9., 3.])
        brute = [num[list(draw)].sum()/den[list(draw)].sum()
                 for draw in itertools.product(range(4), repeat=4)]
        expect = np.quantile(brute, [.025, .975], method="inverted_cdf")
        np.testing.assert_allclose(ratio_ci(num, den), expect)
        self.assertEqual(draws(7)[1].sum(), 823543)
        self.assertEqual(draws(3)[1].sum(), 27)
        self.assertEqual(ratio_ci([0,0], [0,0]), [None,None])
        self.assertEqual(ratio_ci([0,1], [0,2]), [.5,.5])
        self.assertAlmostEqual(equal_games([.1, None, -.3])["delta"], -.1)

    def test_probabilities(self):
        v = summarize(np.array([1,0,1,0]), np.array([.8,.2,1,0]), True)
        self.assertEqual(v["ap"], 1.)
        self.assertAlmostEqual(v["brier"], .02)
        self.assertAlmostEqual(v["ece"], .1)
        self.assertEqual(sum(x["n"] for x in v["bins"]), 4)
        self.assertIsNone(summarize(np.zeros(2),np.ones(2))["ap"])

    def test_shortlists(self):
        games = np.repeat([1,2],[7,10])
        ok = np.arange(len(games)) != 0
        score = np.repeat([3.,9.],[7,10])
        # Exactly one from the first game and two from the second, stable ties.
        np.testing.assert_array_equal(np.flatnonzero(select_top(games, ok, score)), [1,7,8])

    def test_observed_choice(self):
        d = dict(ix=np.array([0,0,1,3]), receivers=np.array([1,2,4,3]), target_idx=np.array([2,1,0,3]))
        rows, ev = factual(d)
        np.testing.assert_array_equal(rows, [1,3])
        np.testing.assert_array_equal(ev, [0,3])
        d["receivers"][0] = 2
        with self.assertRaises(ValueError):
            factual(d)

    def test_inputs(self):
        self.assertEqual(RISK["full"], PHYS)
        self.assertEqual(VALUE["hard"], ("cv_", "old_"))
        self.assertEqual(VALUE["soft"], ("cv_", "soft_"))
        self.assertNotIn("old_", VALUE["full"])
        for prefixes in [*RISK.values(), *VALUE.values()]:
            for col in ("high_pass","target_idx","reward","truth","productive","incomplete"):
                self.assertFalse(col.startswith(prefixes))

    def test_split_guard(self):
        for mid in SPEC["closed"] + [42]:
            with self.assertRaises(ValueError):
                files(mid)


if __name__ == "__main__":
    unittest.main()
