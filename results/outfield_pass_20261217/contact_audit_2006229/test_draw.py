"""Check blinding, clock interpretation and stable, equal allocation."""
import csv
import hashlib
import json
import unittest
from collections import Counter
from pathlib import Path

import draw

ROOT = Path(__file__).resolve().parent


class BlindedSelectionTests(unittest.TestCase):
    def test_clock_including_stoppage_and_half_two(self):
        self.assertEqual(draw.coarse_clock(draw.tick_clock("45:02.2")), "45:00")
        self.assertEqual(draw.coarse_clock(draw.tick_clock("45:02.2") - 45 * 600), "00:00")
        self.assertEqual(draw.coarse_clock(draw.tick_clock("96:17.7")), "96:15")

    def test_sampling_is_within_half_and_order_invariant(self):
        fake = [dict(period=half, event_id=f"e{half}_{i}", fi=i)
                for half in (1, 2) for i in range(35)]
        first = draw.draw(fake, 1)
        self.assertEqual(first, draw.draw(list(reversed(fake)), 1))
        self.assertEqual(len(first), 12)
        self.assertEqual({r["period"] for r in first}, {1})
        self.assertEqual([r["fi"] for r in first], sorted(r["fi"] for r in first))

    def test_lock_and_review_sheet_contract(self):
        manifest = json.loads((ROOT / "draw_manifest.json").read_text(encoding="utf8"))
        source = ROOT / "blind_samples.csv"
        self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), manifest["blind_samples_sha256"])
        with source.open(encoding="utf8", newline="") as stream:
            reader = csv.DictReader(stream)
            self.assertEqual(reader.fieldnames, list(draw.FIELDS))
            sample = list(reader)
        self.assertEqual(Counter(r["period"] for r in sample), {"1": 12, "2": 12})
        self.assertEqual(len({r["event_id"] for r in sample}), 24)
        self.assertEqual({r["match_id"] for r in sample}, {"2006229"})
        for r in sample:
            self.assertEqual(draw.tick_clock(r["scoreboard_clock_approx"]) % 50, 0)
            self.assertEqual(draw.tick_clock(r["scoreboard_clock_approx"]) - draw.tick_clock(r["period_elapsed_clock"]),
                             (int(r["period"]) - 1) * 45 * 600)


if __name__ == "__main__":
    unittest.main()
