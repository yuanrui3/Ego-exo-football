"""Synthetic checks of direct, indirect and identity-matched outlet grades."""
from types import SimpleNamespace
import unittest

from verify_geometry import _clear, np, verify


def _scene(sign=1):
    meta = SimpleNamespace(team_ids=np.repeat([1, 2], 11), is_gk=np.zeros(22, bool),
                           attack_sign={1: {1: sign}}, pitch_length=105, pitch_width=68)
    xy = np.zeros((22, 190, 2), dtype=np.float32)
    xy[:3, :, 0] = np.array([0, 8, 18])[:, None]
    xy[3:11, :, 0] = -15
    xy[11:] = (14, 8)
    return meta, SimpleNamespace(period=1, xy=xy * sign, n_frames=190,
                                 is_detected=np.ones((22, 190), bool),
                                 ball_xyz=np.zeros((190, 3), dtype=np.float32),
                                 ball_detected=np.ones(190, bool))


class GeometryChecks(unittest.TestCase):
    def test_other_candidate_is_only_outlet_in_either_direction_of_attack(self):
        for sign in (1, -1):
            result = verify(*_scene(sign), 0, 155, 1, 2)
            self.assertEqual(result, dict(clear_a=True, clear_b=True, outlet_a=True, outlet_b=False,
                                          external_a=False, external_b=False, matched_a=True,
                                          matched_external_a=False))
            self.assertTrue(all(type(v) is bool for v in result.values()))

    def test_replacement_outlet_is_not_identity_match(self):
        meta, pt = _scene()
        # Player 3 becomes viable after release while projected player 2 disappears.
        pt.xy[2, 171] = (-20, 0)
        pt.xy[3, 171] = (17, 0)
        g = verify(meta, pt, 0, 155, 1, 2)
        self.assertTrue(g["external_a"])
        self.assertFalse(g["matched_a"])
        self.assertFalse(g["matched_external_a"])
        pt.xy[3, :156] = (17, 0)
        self.assertTrue(verify(meta, pt, 0, 155, 1, 2)["matched_external_a"])

    def test_reject_incomplete_or_reversed_pair(self):
        meta, pt = _scene()
        with self.assertRaises(AssertionError):
            verify(meta, pt, 0, 155, 2, 1)
        pt.xy[11, 163] = np.nan
        with self.assertRaises(ValueError):
            verify(meta, pt, 0, 155, 1, 2)

    def test_clearance_clamps_to_segment(self):
        start = np.array([0., 0.])
        end = np.array([5., 0.])
        self.assertFalse(_clear(start, end, np.array([[3., 1.8]])))
        self.assertTrue(_clear(start, end, np.array([[7., 0.]])))
        self.assertFalse(_clear(start, start, np.array([[1., 0.]])))


if __name__ == "__main__":
    unittest.main()
