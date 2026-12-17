"""Synthetic checks of factual failure warnings and supported recorded choices."""
from itertools import product
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pass_research"))
from factual import evaluate


def game(labels, **columns):
    y = np.asarray(labels, float)
    x = {k: np.full(y.shape, v, float) for k, v in
         dict(distance=15, lane=3, arrival=3, inside=1, path=2).items()}
    x.update({k: np.asarray(v, float) for k, v in columns.items()})
    return dict(x=x, played=np.isfinite(y), failure=y)


def decisions():
    y = np.full(21, np.nan)
    y[[1, 3, 7, 9, 14, 18]] = [1, 0, 0, 1, 1, 1]
    rows = np.arange(0, 21, 3)
    g = game(y)
    g["ix"] = np.repeat([12, 3, 10, 2, 9, 6, 1], 3)
    g["decisions"] = dict(first=rows, soft=rows + [1, 1, 1, 1, 1, 1, 0],
                          primary=rows + [1, 1, 0, 0, 0, 1, 0])
    return g


class FactualTest(unittest.TestCase):
    def test_common_attempts_and_boundaries(self):
        g = game([1, 0, 1, 0, 0, np.nan], distance=[25, 25.01, 28, 15, 8, 50],
                 lane=[1.8, 1.8, 2, 2, 3, 0], arrival=[1.8, 2, 2, 2, 2, 0],
                 inside=[1, 1, 1, 0, 1, 0], path=[1, 1, .7, 1, 1, 0])
        report = evaluate([g])
        json.dumps(report, allow_nan=False)
        self.assertNotIn("switches", report)
        for group, n, failures in (("all", 5, 2), ("long", 2, 1), ("short", 3, 1)):
            self.assertEqual(report[group]["attempts"], n)
            self.assertEqual(report[group]["failures"], failures)
        expected = dict(lane=(1, 1, 2, 1), arrival=(1, 1, 2, 1),
                        path=(1, 0, 3, 1), joint=(2, 1, 2, 0))
        for name, counts in expected.items():
            result = report["all"][name]
            self.assertEqual(tuple(result[k] for k in ("tp", "fp", "tn", "fn")), counts)
            self.assertEqual(result["warned"], sum(counts[:2]))
        self.assertAlmostEqual(report["all"]["joint"]["balanced_accuracy"], 5 / 6)
        self.assertAlmostEqual(report["all"]["joint"]["delta"], .25)
        self.assertEqual(report["long"]["lane"]["balanced_accuracy"], 0)

    def test_paired_match_resampling(self):
        games = [game([0, 0, 0], lane=[1, 3, 3]), game([1], arrival=[1]),
                 game([1, 0, 1, 0], lane=[1, 3, 1, 3], arrival=[1, 1, 3, 3])]
        report = evaluate(games)["all"]

        def accuracy(members, key):
            failed = np.concatenate([g["failure"] for g in members])
            warn = np.concatenate([g["x"][key] for g in members]) <= 1.8
            if len(np.unique(failed)) < 2:
                return None
            return (warn[failed == 1].mean() + (~warn[failed == 0]).mean()) / 2

        self.assertAlmostEqual(report["arrival"]["balanced_accuracy"], accuracy(games, "arrival"))
        pairs = [(accuracy(sample, "arrival"), accuracy(sample, "lane"))
                 for sample in product(games, repeat=len(games))]
        valid = [(a, b) for a, b in pairs if a is not None]
        self.assertEqual(report["draws"], 27)
        self.assertEqual(report["valid_draws"], len(valid))
        np.testing.assert_allclose(report["arrival"]["delta_ci"],
                                   np.quantile([a - b for a, b in valid], [.025, .975], method="inverted_cdf"))
        self.assertEqual(report["lane"]["delta_ci"], [0., 0.])

    def test_undefined_without_both_classes(self):
        report = evaluate([game([1]), game([np.nan])])
        json.dumps(report, allow_nan=False)
        self.assertIsNone(report["all"]["lane"]["balanced_accuracy"])
        self.assertIsNone(report["all"]["arrival"]["delta"])
        self.assertEqual(report["long"]["attempts"], 0)
        self.assertEqual(report["long"]["path"]["ci"], [None, None])

    def test_switch_receivers_and_missing_targets(self):
        report = evaluate([decisions()])
        json.dumps(report, allow_nan=False)
        switches = report["switches"]
        self.assertEqual(switches["all"]["switches"], 6)
        self.assertEqual(switches["kept"]["missing"], 1)
        self.assertEqual(switches["kept"]["proposal"], dict(attempts=1, failures=1))
        self.assertEqual(switches["kept"]["reference"], dict(attempts=1, failures=0))
        self.assertEqual(switches["vetoed"]["proposal"], dict(attempts=1, failures=0))
        self.assertEqual(switches["vetoed"]["reference"], dict(attempts=1, failures=1))
        self.assertEqual(switches["vetoed"]["other"], dict(attempts=1, failures=1))
        self.assertEqual(report["all"]["attempts"], 6)

    def test_reject_misaligned_decisions_and_nonfactual_labels(self):
        g = decisions()
        g["decisions"]["soft"][0] = 4
        with self.assertRaises(ValueError):
            evaluate([g])
        g = decisions()
        g["failure"][0] = 1
        with self.assertRaises(ValueError):
            evaluate([g])


if __name__ == "__main__":
    unittest.main()
