from collections import Counter
from itertools import product
import unittest

from pairs import FIELDS, LANE, ONWARD, Option, np, select
from pair_stats import interval, summarize, uncertainty


def feature(outlets, lane=2.):
    x = np.zeros(len(FIELDS))
    x[ONWARD] = outlets
    x[LANE] = lane
    return x


class PairChecks(unittest.TestCase):
    def test_risk_band_includes_unsupported_original_minimum(self):
        menu = [Option(7, .04, 2.), Option(3, .10, 3.), Option(4, .11, 2.)]
        x = {3: feature(1), 4: feature(0)}
        self.assertEqual(select(menu, x), ("outside_risk_band", None))
        self.assertEqual(select(menu[1:], x)[1], tuple(menu[1:]))

    def test_both_clear_and_both_low(self):
        menu = [Option(1, .15, 2.), Option(2, .20, 2.)]
        x = {1: feature(1), 2: feature(0)}
        self.assertEqual(select(menu, x)[1], tuple(menu))
        self.assertEqual(select([menu[0], Option(2, .201, 2.)], x)[0], "over_ceiling")
        self.assertEqual(select([menu[0], Option(2, .20, 1.8)], x)[0], "insufficient_clearance")
        x[1][LANE] = 1.8
        self.assertEqual(select(menu, x)[0], "insufficient_clearance")

    def test_minimax_then_closest_risk_then_archived_order(self):
        menu = [Option(i, r, 2.) for i, r in [(7, .11), (6, .12), (4, .12), (1, .10), (3, .11)]]
        x = {o.player: feature(int(o.player in (6, 4))) for o in menu}
        self.assertEqual(select(menu, x)[1], (menu[1], menu[0]))
        x[6] = x[4] = feature(0)
        self.assertEqual(select(menu, x), ("none_project_outlet", None))
        self.assertEqual(select(menu, {o.player: feature(2) for o in menu}), ("all_project_outlet", None))

    def test_keep_blocked_pairs_and_report_missing(self):
        def row(a, b, x, y):
            g = dict(clear_a=a, clear_b=b, outlet_a=x, outlet_b=y, external_a=False, external_b=False,
                     matched_a=False, matched_external_a=False, depth_gap_m=0, space_gap_m=0)
            return dict(grade=g, first="other", risk_a=.10, risk_b=.12)
        s = summarize([row(True, True, True, False), row(False, True, True, True),
                       row(True, True, False, True), {"grade": None}])
        self.assertEqual((s["flags"], s["n"], s["missing"]), (4, 3, 1))
        self.assertEqual((s["chain_a"], s["chain_b"]), (1, 2))
        self.assertEqual(s["both_clear_outlet"]["gap_pp"], 0.)
        self.assertEqual(s["confirmed_pct_all_flags"], 25.)

    def test_resamples_against_ordered_enumeration(self):
        rows = [dict(n=n, clear_a=a, clear_b=b, chain_a=c, chain_b=0)
                for n, a, b, c in ((3, 2, 3, 2), (7, 6, 6, 3), (4, 4, 3, 1))]
        u = uncertainty(rows)
        draws = Counter(100 * sum(v["clear_a"] - v["clear_b"] for v in sample) /
                        sum(v["n"] for v in sample) for sample in product(rows, repeat=3))
        self.assertEqual(u["clear_90_pp"], interval(draws, 5))
        self.assertEqual(u["usable_draws"], 27)
        self.assertEqual(u["two_sided_p"], .25)
        self.assertEqual(uncertainty([rows[0]] * 7)["two_sided_p"], 2 / 128)


if __name__ == "__main__":
    unittest.main()
