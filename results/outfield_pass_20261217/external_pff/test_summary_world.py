"""Synthetic frozen menu comparisons. No provider data is read."""
import json
import unittest

import numpy as np

from summary_world import summarize
from grades import NAMES


def game(mid, events):
    ids = np.repeat(np.asarray(events, dtype=int), 2)
    first = np.arange(0, len(ids), 2, dtype=int)
    soft = first + 1
    simple = np.where(ids[first] % 2, soft, first)
    selected = soft.copy()
    played = np.zeros(len(ids), dtype=bool)
    played[soft] = True
    y = np.tile([0., 1.], len(first))
    x = dict(distance=ids + 20., lane=y * 2., arrival=y * 3., path=y, inside=np.ones_like(y),
             frames=np.full(len(ids), 9))
    return dict(mid=mid, ix=ids, x=x, risk=y * .01, value=y,
                grades={k: y.copy() for k in (*NAMES, "fixed", "fixed25", "fixed35")},
                decisions=dict(first=first, soft=soft, primary=selected, old_relative=simple),
                size=np.full(len(first), 2), played=played, failure=np.where(played, ids % 2, np.nan),
                status=dict(events=np.int64(len(first))))


class TestSummary(unittest.TestCase):
    def test_direct_common_screen_and_switched_counts(self):
        pairs = [dict(marker=game(i, range(12)), early=game(i, range(14, 2, -1))) for i in range(7)]
        pairs[0]["marker"]["grades"]["chain35"][1:6:2] = np.nan
        pairs[0]["marker"]["grades"]["path07"][1] = np.nan
        pairs[0]["early"]["grades"]["chain25"][1::2] = 0.
        out = summarize(pairs)
        json.dumps(out, allow_nan=False)
        marker, early = out["marker"], out["early"]
        self.assertEqual(marker["menus"], 84)
        self.assertEqual(marker["policies"]["primary"]["status"], "inconclusive")
        self.assertEqual(marker["policies"]["primary"]["graded_by_match"]["chain35"][0], 9)
        self.assertTrue(marker["policies"]["primary"]["early_screen"])
        self.assertTrue(early["policies"]["primary"]["screen"])
        self.assertEqual(marker["direct"]["changed"]["n"], 42)
        self.assertEqual(marker["direct"]["changed"]["clear"]["delta_pp"], 100.)
        self.assertEqual(marker["direct"]["all"]["clear"]["delta_pp"], 50.)
        self.assertEqual(marker["joint"]["old_relative"]["path07"]["graded"], 83)
        self.assertEqual(marker["policies"]["old_relative"]["all"]["path07"]["graded"], 84)
        self.assertEqual(marker["factual"]["switches"]["vetoed"]["switches"], 0)
        self.assertEqual(marker["old_relative_switches"]["vetoed"]["switches"], 42)
        self.assertEqual(out["common"]["early"]["menus"], 63)
        self.assertEqual(out["common"]["marker"]["factual"]["all"]["attempts"], 63)
        shift = out["common"]["early_minus_marker_pp"]["primary"]["chain25"]
        self.assertEqual(shift["graded"], 63)
        self.assertAlmostEqual(shift["delta_pp"], -100 / 7)

    def test_no_switch_missing_attempt_or_grade(self):
        pair = dict(marker=game(1, [5, 7]), early=game(1, []))
        g = pair["marker"]
        for values in g["grades"].values():
            values[:] = np.nan
        g["played"][:] = False
        g["failure"][:] = np.nan
        report = summarize([pair])
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["marker"]["direct"]["changed"]["n"], 0)
        self.assertEqual(report["marker"]["direct"]["all"]["clear"]["graded"], 0)
        self.assertEqual(report["marker"]["factual"]["switches"]["all"]["missing"], 2)
        self.assertEqual(report["common"]["marker"]["menus"], 0)
        self.assertEqual(report["common"]["early_minus_marker_pp"]["direct"]["clear"]["ci95_pp"],
                         [None, None])

    def test_common_factual_support_independent_of_menus(self):
        pair = dict(marker=game(1, [5, 7]), early=game(1, [7, 5]))
        g = pair["early"]
        g["played"][1] = False
        g["failure"][1] = np.nan
        out = summarize([pair])
        self.assertEqual(out["common"]["early"]["menus"], 2)
        self.assertEqual(out["common"]["marker"]["factual"]["all"]["attempts"], 1)
        self.assertEqual(out["marker"]["factual"]["all"]["attempts"], 2)


if __name__ == "__main__":
    unittest.main()
