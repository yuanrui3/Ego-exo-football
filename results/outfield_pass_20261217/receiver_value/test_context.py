import unittest
from types import SimpleNamespace

from context_features import FIELDS, forecast, grade, np, outlets
from experiment import choose


def scene(sign=1):
    meta = SimpleNamespace(team_ids=np.repeat([1, 2], 11), is_gk=np.zeros(22, bool),
                           attack_sign={1: {1: sign}}, pitch_length=105, pitch_width=68)
    xy = np.zeros((22, 190, 2), dtype=np.float32)
    xy[:3, :, 0] = np.array([0, 8, 18])[:, None]
    xy[3:11, :, 0] = -15
    xy[11:] = (14, 8)
    track = SimpleNamespace(period=1, xy=xy * sign, n_frames=190, is_detected=np.ones((22, 190), bool),
                            ball_xyz=np.zeros((190, 3), dtype=np.float32), ball_detected=np.ones(190, bool))
    return meta, track


class ContextChecks(unittest.TestCase):
    def test_mirroring_and_no_future_or_hidden_input(self):
        meta, pt = scene()
        pt.is_detected[11, 140:] = False
        x = forecast(meta, pt, 0, 155, [1])[1]
        self.assertEqual(x[FIELDS.index("advanced_outlets")], 1)
        pt.xy[:, 156:] = -777
        pt.ball_xyz[156:] = 555
        pt.xy[11, 140:] = 999
        np.testing.assert_array_equal(x, forecast(meta, pt, 0, 155, [1])[1])
        reverse, mirrored = scene(-1)
        mirrored.is_detected[11, 140:] = False
        np.testing.assert_array_equal(x, forecast(reverse, mirrored, 0, 155, [1])[1])

    def test_two_distinct_lanes_and_missing_opponent(self):
        meta, pt = scene()
        self.assertTrue(grade(meta, pt, 0, 155, 1)["opportunity"])
        pt.xy[11, 171] = (15, 0)
        g = grade(meta, pt, 0, 155, 1)
        self.assertTrue(g["clear"])
        self.assertFalse(g["opportunity"])
        pt.xy[11, 171] = (14, 8)
        pt.xy[11, 163] = (5, 0)
        g = grade(meta, pt, 0, 155, 1)
        self.assertTrue(g["outlet"])
        self.assertFalse(g["opportunity"])
        pt.xy[11, 163] = np.nan
        self.assertIsNone(grade(meta, pt, 0, 155, 1))

    def test_outlet_boundaries(self):
        teammates = np.array([[45, 0], [44, 0], [54, 0], [50, 30]], float)
        args = (np.array([30., 0]), np.array([40., 0]), teammates)
        half = np.array([52.5, 34])
        self.assertEqual(outlets(*args, np.array([[43., 1.8]]), half), [])
        self.assertEqual(outlets(*args, np.array([[43., 1.81]]), half), [15.])

    def test_safety_filters_and_tie(self):
        x = {i: np.ones(len(FIELDS)) for i in (3, 4)}
        risk = {3: .1, 4: .15}
        projected = {3: 4., 4: 1.8}
        self.assertEqual(choose(x, 3, risk, projected, {})[1], "no_clear_alternative")
        projected[4] = 2.
        self.assertEqual(choose(x, 3, {3: .1, 4: .151}, projected, {})[1], "risk_gap")
        tied = SimpleNamespace(predict_proba=lambda x: np.full((len(x), 2), .5))
        result, status = choose(x, 3, risk, projected, {"full": tied})
        self.assertEqual(status, "comparable")
        self.assertEqual(result["full"], 3)
