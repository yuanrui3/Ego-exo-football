"""Synthetic tests for the post hoc grading clock. Choices are never recomputed here."""
from types import SimpleNamespace
import unittest
from dataset import np
from horizon_check import grade


class HorizonTests(unittest.TestCase):
    def setUp(self):
        self.meta = SimpleNamespace(team_ids=np.repeat([1,2],11), player_ids=np.arange(22),
            pitch_length=105.,pitch_width=68.,attack_sign={1:{1:1,2:-1}})
        xy = np.zeros((22,51,2))
        xy[1,:,0] = 10
        xy[2,:,0] = 37
        xy[11:] = [5.,20.]
        self.pt = SimpleNamespace(period=1,xy=xy,n_frames=xy.shape[1])
        self.fixed = lambda d: np.full(np.shape(d),8)

    def evaluate(self,frames):
        return grade(self.meta,self.pt,0,0,1,10.,frames)

    def test_clearance_at_the_chosen_arrival(self):
        np.testing.assert_array_equal(self.evaluate(self.fixed),[1,0,1])
        self.pt.xy[11,11] = [5.,1.]
        np.testing.assert_array_equal(self.evaluate(self.fixed),[1,0,1])
        later = lambda d: np.full(np.shape(d),11)
        np.testing.assert_array_equal(self.evaluate(later),[0,0,0])

    def test_variable_second_arrival_and_return_exclusion(self):
        # Onward length is measured to the teammate at their own arrival.
        self.pt.xy[2,24,0] = 33
        self.pt.xy[0,16:,0] = 20  # return to passer would otherwise count
        variable = lambda d: np.where(np.asarray(d)>20,16,8)
        np.testing.assert_array_equal(self.evaluate(self.fixed),[1,0,1])
        np.testing.assert_array_equal(self.evaluate(variable),[1,1,1])

    def test_missing_grades(self):
        self.pt.xy[3,12] = np.nan
        np.testing.assert_array_equal(self.evaluate(self.fixed),[1,np.nan,np.nan])
        self.pt.xy[3,4] = np.nan
        self.assertTrue(np.isnan(self.evaluate(self.fixed)).all())


if __name__ == "__main__":
    unittest.main()
