import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from outcomes import continuation, possession_links


def possession(i):
    return dict(event_type="player_possession", event_id=str(i), index=str(i), period="1",
                team_id="9", player_id=str(i), player_targeted_id=str(i + 1),
                start_type="pass_reception", end_type="pass", pass_outcome="successful",
                frame_start=str(100 * i), frame_end=str(100 * i + 50),
                game_interruption_before="", game_interruption_after="")


class ContinuationTests(unittest.TestCase):
    def setUp(self):
        self.meta = SimpleNamespace(player_ids=[1, 2, 3], attack_sign={1: {9: -1}})
        self.pt = SimpleNamespace(start_frame=100, period=1, n_frames=201, xy=np.zeros((3, 201, 2)))
        self.pt.xy[0, 50, 0] = 3
        self.pt.xy[2, 200, 0] = -7
        self.a, self.b, self.c = map(possession, (1, 2, 3))

    def label(self):
        return continuation((self.a, self.b, self.c), self.meta, self.pt)

    def test_inclusive_time_and_distance_with_reversed_attack(self):
        self.assertEqual(self.label(), (1, "progressive_continuation"))
        self.pt.xy[2, 200, 0] = -6.99
        self.assertEqual(self.label(), (0, "short_of_progress"))
        self.pt.xy[2, 200, 0] = np.nan
        self.assertIsNone(self.label()[0])

    def test_distinguish_unknown_and_failed_actions(self):
        for row, key, value in [(self.c, "game_interruption_before", "throw_in"),
                                (self.c, "player_id", "4"), (self.b, "pass_outcome", "unknown"),
                                (self.b, "end_type", "direct_disruption"),
                                (self.a, "game_interruption_after", "foul"),
                                (self.b, "frame_start", "201")]:
            original = row[key]
            row[key] = value
            self.assertIsNone(self.label()[0], (key, value))
            row[key] = original
        self.b["player_targeted_id"] = self.c["player_id"] = "1"
        self.assertEqual(self.label(), (0, "return_pass"))
        self.b["pass_outcome"] = "unsuccessful"
        self.assertEqual(self.label(), (0, "second_incomplete"))
        self.a["pass_outcome"] = "unsuccessful"
        self.assertEqual(self.label(), (0, "first_incomplete"))

    def test_shot_and_slow_control(self):
        self.b["end_type"] = "shot"
        self.assertEqual(self.label(), (1, "shot"))
        self.b["frame_end"] = "251"
        self.assertEqual(self.label(), (0, "slow_control"))

    def test_sort_filter_and_stop_at_halftime(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "actions.csv"
            with path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=self.a)
                writer.writeheader()
                writer.writerows([self.c, self.b, dict(self.b, event_type="passing_option"),
                                  self.a, dict(possession(4), period="2")])
            links = possession_links(path)
        self.assertEqual(links["1"], (self.a, self.b, self.c))
        self.assertEqual(links["3"], (self.c, None, None))
