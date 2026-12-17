import unittest

import numpy as np

from run_preferences import add_stage, distribution, encode, fit_stage, score


class ConditionalChoices(unittest.TestCase):
    def test_shrinkage_and_cold_start(self):
        rows = [dict(player=1, features=np.array([[1.], [-1.]]), target=0,
                     ties=np.array([0, 1])) for _ in range(6)]
        data = encode(rows)
        base = np.zeros(len(data[0]))
        weak = fit_stage(rows, "player", 1., base, data)
        strong = fit_stage(rows, "player", 50., base, data)
        self.assertGreater(weak[1][0], strong[1][0])
        self.assertGreater(strong[1][0], 0.)
        cold = [dict(r, player=2) for r in rows]
        np.testing.assert_array_equal(add_stage(cold, "player", strong, data), base)

    def test_normalization_and_tie_order(self):
        rows = [dict(features=np.zeros((3, 1)), ties=np.array([2, 1, 0]), target=2),
                dict(features=np.zeros((2, 1)), ties=np.array([0, 1]), target=1)]
        data = encode(rows)
        logits = np.array([1., 1., 1., 50., 49.])
        prob = distribution(logits, data[1], data[2])
        np.testing.assert_allclose(np.add.reduceat(prob, data[2]), [1., 1.])
        np.testing.assert_array_equal(score(rows, data, logits)[:, :2], [[1., 1.], [0., .5]])


if __name__ == "__main__":
    unittest.main()
