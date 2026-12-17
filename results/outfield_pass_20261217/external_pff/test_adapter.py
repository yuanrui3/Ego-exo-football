"""Synthetic PFF format and alignment tests, with no downloads or scoring."""
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

import adapter


def fixture():
    source, records = [], []
    for half in (1, 2):
        sign = 1 if half == 1 else -1
        players = {side: [dict(playerId=team*10+i, jerseyNum=i, x=x * sign * mult, y=0.,
                               positionGroupType=role, visibility="VISIBLE")
                          for i, role, x in ((1, "GK", -47.), (2, "CB", 0.), (3, "CF", 10.))]
                   for side, team, mult in (("homePlayers", 1, 1), ("awayPlayers", 2, -1))}
        for frame in range(45):
            time = frame * adapter.TICK_MS + 5000 * half
            row = dict(gameRefId=1, frameNum=frame, period=half, videoTimeMs=time,
                       balls=[dict(x=1., y=0., visibility="VISIBLE")], **players)
            if frame in (30, 31, 32):
                home = frame != 31
                team = 1 if home else 2
                left = (sign < 0) == home
                eid = 100*half + frame
                game = dict(period=half, homeTeam=home, teamId=team, teamName=str(team))
                poss = dict(possessionEventType="PA", nonEvent=False, passerPlayerId=10*team+2,
                            targetPlayerId=10*team+3, passOutcomeType="C" if home else "B")
                stadium = dict(teamAttackingDirection="L" if left else "R", pitchLength=105, pitchWidth=68)
                source.append(dict(gameId=1, eventTime=time/1000, possessionEventId=eid, gameEventId=eid+1,
                                   gameEvents=game, possessionEvents=poss, stadiumMetadata=stadium,
                                   ball=row["balls"], **players))
                row.update(possession_event_id=eid, possession_event=dict(
                    game_id=1, game_event_id=eid+1, start_frame=frame, possession_event_type="PA"))
            records.append(json.loads(json.dumps(row)))
    return source, records


def read(events, rows):
    stream = io.BytesIO(b"".join(json.dumps(r).encode() + b"\n" for r in rows))
    with (patch.object(Path, "read_bytes", return_value=json.dumps(events).encode()),
          patch.object(adapter.bz2, "open", return_value=stream),
          patch.object(adapter, "sha256", return_value="synthetic")):
        return adapter.load(1, "events", "tracking")


class AdapterTests(unittest.TestCase):
    def test_phase_anchor_raw_visibility_and_prefix(self):
        e, rows = fixture()
        rows[27]["homePlayers"][1].update(x=6., visibility="ESTIMATED")
        rows[27]["homePlayersSmoothed"] = [dict(jerseyNum=2, x=99., y=99.)]
        rows[30]["balls"][0]["visibility"] = "ESTIMATED"
        rows.insert(31, rows[30])
        meta, tracks, events, receipt = read(e, rows)
        self.assertEqual(set(tracks), set(range(1, 7)))
        self.assertEqual(receipt["timeline"][1]["repeated_rows"], 1)
        self.assertEqual(receipt["coverage"]["incomplete"]["mapped_target"], 2)
        j = events[0]["passer_idx"]
        for event in events:
            self.assertEqual(event["fi"], 10)
            self.assertEqual(meta.attack_sign[event["period"]][1], 1. if event["source_period"] == 1 else -1.)
        self.assertEqual(tracks[1].xy[j, 9, 0], 6.)
        self.assertFalse(tracks[1].is_detected[j, 9])
        self.assertFalse(tracks[1].ball_detected[10])
        self.assertEqual(tracks[1].ball_xyz[10, 0], 1.)
        rows[34]["homePlayers"][1].update(x=-10.)
        _, changed, _, _ = read(e, rows)
        np.testing.assert_array_equal(changed[1].xy[:, :11], tracks[1].xy[:, :11])

    def test_bad_factual_labels_do_not_remove_menus(self):
        e, rows = fixture()
        e[0]["possessionEvents"].update(targetPlayerId=None, passOutcomeType=None)
        e[1]["possessionEvents"]["targetPlayerId"] = 13
        e[2]["possessionEvents"]["targetPlayerId"] = 12
        _, _, events, receipt = read(e, rows)
        self.assertEqual(len(events), 6)
        self.assertTrue(np.isnan(events[0]["incomplete"]))
        self.assertEqual([x["target_idx"] for x in events[:3]], [-1]*3)
        self.assertEqual(receipt["coverage"]["incomplete"]["invalid_target"], 1)

    def test_filters_and_bad_markers(self):
        e, rows = fixture()
        e[0]["possessionEvents"]["nonEvent"] = True
        e[1]["possessionEvents"]["passerPlayerId"] = 21
        e[2]["eventTime"] += .0011
        rows[75]["possession_event"]["start_frame"] = 31
        rows[76]["possession_event"]["game_event_id"] = 0
        del rows[77]["possession_event"]
        _, _, events, r = read(e, rows)
        self.assertFalse(events)
        self.assertEqual(len(r["exclusions"]), 6)

    def test_rejects_conflicts(self):
        e, rows = fixture()
        rows[20]["gameRefId"] = 2
        with self.assertRaises(ValueError):
            read(e, rows)
        e, rows = fixture()
        e[0]["stadiumMetadata"]["teamAttackingDirection"] = "L"
        with self.assertRaises(ValueError):
            read(e, rows)
        e, rows = fixture()
        e[0]["homePlayers"][2]["playerId"] = 21
        with self.assertRaises(ValueError):
            read(e, rows)


if __name__ == "__main__":
    unittest.main()
