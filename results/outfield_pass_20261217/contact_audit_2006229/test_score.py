import unittest

from score import classify, evaluate_interval, frames_for_interval


class TimingComparison(unittest.TestCase):
    def test_grid_is_causal_and_contains_both_ends(self):
        self.assertEqual(list(frames_for_interval(5999, 6000)), [59, 60])
        self.assertEqual(list(frames_for_interval(6051, 6088)), [60])
        with self.assertRaises(ValueError):
            frames_for_interval(6001, 6000)

    def test_quiz_categories(self):
        self.assertEqual(classify(None, None), "same_advice")
        self.assertEqual(classify(42, 42), "same_advice")
        self.assertEqual(classify(42, 17), "different_named_target")
        self.assertEqual(classify(None, 17), "issue_quiet_switch")
        self.assertEqual(classify(42, None), "issue_quiet_switch")

    def test_interval_and_support(self):
        self.assertEqual(evaluate_interval(42, [(True, 17), (True, 23)]), "different_named_target")
        self.assertEqual(evaluate_interval(42, [(True, 17), (True, 42)]), "uncertain_verdict")
        self.assertEqual(evaluate_interval(42, [(False, None), (True, None)]), "uncertain_support")
        self.assertEqual(evaluate_interval(42, [(False, None)]), "menu_or_tracking_unavailable")


if __name__ == "__main__":
    unittest.main()
