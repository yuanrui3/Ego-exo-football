"""Synthetic tests. No historical matches are read here."""
import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from value_labels import LOSS_REASONS, REASONS, _label, make_labels
from receiver_value.outcomes import continuation


def event(pid, start, end, target, team=1):
    return dict(event_id=str(pid), index=str(pid), team_id=str(team), player_id=str(pid),
                event_type="player_possession", player_targeted_id=str(target), period="1",
                frame_start=str(start), frame_end=str(end), pass_outcome="successful",
                end_type="pass", start_type="pass_reception",
                game_interruption_before="", game_interruption_after="")


class ValueTests(unittest.TestCase):
    def setUp(self):
        self.meta = SimpleNamespace(player_ids=np.arange(1, 23), team_ids=np.repeat([1, 2], 11),
                                    pitch_length=105., pitch_width=68., attack_sign={1: {1: 1, 2: -1}})
        self.ids = {str(pid): i for i, pid in enumerate(self.meta.player_ids)}
        xy = np.zeros((22, 201, 2))
        xy[:11] = (40, 0)
        xy[11:] = (38, 20)
        xy[0, 10] = (-10, 12)
        xy[1, 20] = (5, -12)
        xy[2, 20] = (5, -2)
        xy[3, 20] = (5, -10)
        xy[2, 120] = (0, 0)
        xy[11, 10] = (-8, 12)
        xy[11, 20] = (-2, -12)
        xy[11, 120] = (-18, 0)
        ball = np.zeros((201, 3))
        ball[10, :2], ball[20, :2] = xy[0, 10], xy[1, 20]
        self.pt = SimpleNamespace(xy=xy, start_frame=100, n_frames=201, period=1, ball_xyz=ball)
        self.a = event(1, 100, 110, 2)
        self.b = event(2, 120, 170, 3)
        self.c = event(3, 220, 230, 4)

    def label(self):
        link = self.a, self.b, self.c
        result = _label(link, self.meta, self.pt, self.ids)
        self.assertEqual(result["productive"], continuation(link, self.meta, self.pt)[0])
        self.assertTrue(all(x is None or type(x) in (int, float) for x in result.values()))
        json.dumps(result, allow_nan=False)
        return result

    def test_exact_windows_distance_and_spatial_endpoints(self):
        v = self.label()
        for key in ("third_player", "progressive", "retained", "reception", "switch", "bypassed",
                    "numerical_margin", "numerical_advantage", "reward", "reward_attack", "reward_safety"):
            self.assertEqual(v[key], 1, key)
        self.assertEqual(v["pressure_relief"], 5)
        self.assertEqual(v["support"], 2)
        self.assertEqual(v["first_gain_m"], 15)
        self.assertEqual(v["shot"], 0)
        self.pt.xy *= -1
        self.pt.ball_xyz *= -1
        self.meta.attack_sign[1] = {1: -1, 2: 1}
        self.assertEqual(self.label(), v)

    def test_shot_return_and_slow_control(self):
        self.b["end_type"] = "shot"
        self.c = None
        v = self.label()
        self.assertEqual((v["reward"], v["shot"], v["third_player"], v["progressive"]), (1, 1, 0, 0))
        self.b["end_type"] = "pass"
        self.b["frame_end"] = "171"
        self.assertEqual(self.label()["reward"], .4)
        self.b["frame_end"] = "170"
        self.b["player_targeted_id"] = "1"
        self.c = event(1, 220, 230, 4)
        v = self.label()
        self.assertEqual((v["reward"], v["return_pass"], v["third_player"]), (.4, 1, 0))
        self.assertEqual((v["reward_attack"], v["reward_safety"]), (.2, .6))

    def test_first_loss_recovery_late_and_unknown(self):
        self.a["pass_outcome"] = "unsuccessful"
        self.b = event(12, 160, 165, 13, team=2)
        self.b["start_type"] = "pass_interception"
        self.pt.xy[11, 60] = (-17.5, 0)
        v = self.label()
        self.assertEqual((v["first_complete"], v["reception"], v["reward"], v["danger_loss"]), (0, 0, -1, 1))
        self.assertEqual((v["reward_attack"], v["reward_safety"]), (-.5, -1.5))
        self.assertIsNone(v["support"])
        self.b["frame_start"] = "161"
        self.assertEqual(self.label()["loss_reason"], LOSS_REASONS["late_control"])
        self.b = event(2, 130, 132, 4)
        self.assertEqual(self.label()["loss_reason"], LOSS_REASONS["recovered"])
        self.b = None
        self.assertIsNone(self.label()["reward"])
        self.a["game_interruption_after"] = "throw_in_against"
        v = self.label()
        self.assertEqual((v["stoppage"], v["prompt_loss"], v["reward"]), (1, 0, 0))

    def test_receiver_loss_missing_tracking_unlinked_half(self):
        self.c = event(12, 220, 240, 14, team=2)
        self.c["start_type"] = "recovery"
        self.b["pass_outcome"] = "unsuccessful"
        v = self.label()
        self.assertEqual((v["prompt_loss"], v["danger_loss"], v["reward"]), (1, 1, -1))
        self.b["end_type"] = "possession_loss"
        self.pt.xy[11, 120] = np.nan
        v = self.label()
        self.assertIsNone(v["danger_loss"])
        self.assertEqual(v["reward"], -1)
        self.c["game_interruption_before"] = "throw_in_for"
        self.assertEqual(self.label()["stoppage"], 1)
        self.c["period"] = "2"
        self.assertIsNone(self.label()["prompt_loss"])
        self.c["period"] = "1"
        self.c["frame_start"] = "160"
        self.assertIsNone(self.label()["prompt_loss"])

    def test_missing_links_and_incomplete_geometry_are_not_zero(self):
        self.pt.ball_xyz[20, 0] += 3
        self.assertIsNone(self.label()["bypassed"])
        self.pt.xy[6, 20] = np.nan
        v = self.label()
        self.assertIsNone(v["support"])
        self.assertEqual(v["pressure_relief"], 5)
        self.pt.xy[11, 20] = np.nan
        self.assertIsNone(self.label()["pressure_relief"])
        self.pt.xy[2, 120] = np.nan
        v = self.label()
        self.assertEqual(v["retained"], 1)
        self.assertIsNone(v["reward"])
        self.c["player_id"] = "4"
        self.assertIsNone(self.label()["retained"])
        self.b["end_type"] = "unknown"
        self.assertIsNone(self.label()["prompt_loss"])
        self.b["game_interruption_before"] = "throw_in_for"
        v = self.label()
        self.assertIsNone(v["reception"])
        self.assertIsNone(v["first_gain_m"])
        self.assertEqual(v["reason"], REASONS["unlinked_first_reception"])

    def test_csv_join_checks_order_and_ignores_non_possessions(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "events.csv")
            with path.open("w", encoding="utf8", newline="") as fp:
                writer = csv.DictWriter(fp, fieldnames=self.a.keys())
                writer.writeheader()
                writer.writerows([self.c, dict(self.a, event_type="off_ball_run"), self.b, self.a])
            v = make_labels(path, self.meta, {1: self.pt})
        self.assertEqual(v["1"], self.label())
        self.assertEqual(list(v), ["1", "2", "3"])


if __name__ == "__main__":
    unittest.main()
