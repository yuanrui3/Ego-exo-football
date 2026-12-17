import unittest
from types import SimpleNamespace

import numpy as np
import run
from matched_readout import grade


class RoutingTests(unittest.TestCase):
    def test_current_packet_excludes_stale_history_and_refills_nearest_slots(self):
        xy = np.array([[0, 0], [2, 0], [4, 0], [8, 0]], dtype=np.float32)
        meta = SimpleNamespace(team_ids=np.array([1, 2, 2, 1]), is_gk=np.zeros(4, bool))
        state = dict(last_xy=xy, ego_pos=xy[0], last_vel=np.zeros_like(xy),
                     vis_now=np.array([True, False, True, True]),
                     seq_feat=np.ones((30, 88), dtype=np.float32))
        packet = run.current_packet(state, meta, 0)
        self.assertEqual(packet["opp_order"].tolist(), [2])
        self.assertEqual(packet["tm_order"].tolist(), [3])
        self.assertFalse(packet["known_now"][1])
        self.assertFalse(packet["seq_feat"][:-1].any())
        state["last_xy"][1] = [-100, -100]
        state["seq_feat"][:-1] += 100
        new = run.current_packet(state, meta, 0)
        np.testing.assert_array_equal(packet["seq_feat"], new["seq_feat"])

    def test_known_target_is_evaluator_only_and_ties_keep_menu_order(self):
        d = dict(true=np.array([1., 3.]), sizes=[2], receiver=[1])
        inputs = np.array([5., 5.])
        self.assertEqual(grade(inputs, d), [(True, False, 2., 2)])
        d["receiver"] = [-1]
        self.assertEqual(grade(inputs, d), [(True, False, 2., 0)])

    def test_observation_inputs_ignore_future_undetected_players_and_ball(self):
        meta = SimpleNamespace(team_ids=np.array([1, 1, 1] + [2]*11),
                               is_gk=np.zeros(14, bool), attack_sign={1: {1: 1.0}})
        from src.skillcorner_io import PeriodTrack
        xy = np.zeros((14, 36, 2), np.float32)
        xy[1:, :, 0] = np.arange(1, 14)[:, None]
        pt = PeriodTrack(0, 1, 0, xy, np.ones((14, 36), bool), np.zeros((36, 3), np.float32),
                         np.ones(36, bool), np.zeros(36))
        pt.is_detected[3, :] = False
        event = dict(passer_idx=0, fi=20, period=1, target_idx=1)
        first = run.observe(meta, {1: pt}, [event])[0][0]
        pt.xy[3] = -100
        pt.xy[:, 21:, :] += 15
        pt.ball_xyz[:] = 1000
        second = run.observe(meta, {1: pt}, [dict(event, target_idx=2)])[0][0]
        for arm in ("present", "memory"):
            for key in first[arm]:
                np.testing.assert_array_equal(first[arm][key], second[arm][key])
        self.assertNotEqual(first["receiver"], second["receiver"])
        self.assertFalse(np.array_equal(first["truth"], second["truth"]))


if __name__ == "__main__":
    unittest.main()
