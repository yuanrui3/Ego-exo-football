"""Synthetic tests for within-menu filtering and paired evaluation."""
import unittest
from inputs import np, inputs, SPEC
from filters import decide, fit, MATCHED
from study_arrival import paired, screen
from isolate import alternatives


def example():
    # First menu's top-value option is unsafe. The third has lower value but
    # passes safety. The second menu has a valid switch and the last is tied.
    ix = np.repeat([3,4,8],[3,2,2])
    risk = np.array([.05,.06,.07,.08,.1,.04,.04])
    value = np.array([.2,.6,.5,.3,.7,.5,.5])
    x = dict(distance=np.array([13,14,10,11,17,18,19.]),lane=np.array([2.,4.,3.,5.,2.,3.,3.]))
    for suffix in ("","_early","_late"):
        x["arrival"+suffix]=np.array([4,3,4,2,3,5,4.])
        x["path"+suffix]=np.ones(7)
        x["inside"+suffix]=np.ones(7)
    p = {k: np.full(7,.8) for k in ("static_model","timed_model")}
    return ix,risk,value,x,p


class Tests(unittest.TestCase):
    def test_primary_veto_distinct_from_prefilter(self):
        data = example()
        c,size = decide(*data)
        np.testing.assert_array_equal(size,[3,2,2])
        np.testing.assert_array_equal(c["first"],[0,3,5])
        np.testing.assert_array_equal(c["soft"],[1,4,5])
        np.testing.assert_array_equal(c["primary"],[0,4,5])
        np.testing.assert_array_equal(c["screen_first"],[2,4,5])
        for k in MATCHED:
            self.assertEqual((c[k]!=c["first"]).sum(),1)
        alternatives(data[3],c)
        np.testing.assert_array_equal(c["old_relative_matched"],[1,3,5])
        np.testing.assert_array_equal(c["timed_relative_matched"],c["primary"])

    def test_boundaries(self):
        for k,v in (("path",.7),("inside",0.),("arrival",1.8),("lane",1.8)):
            data = example()
            data[3][k][4] = v
            c,_ = decide(*data)
            self.assertEqual(c["primary"][1],3)
        d = example()
        d[3]["arrival"][4] = 2.
        d[3]["path_late"][4] = .6
        c,_ = decide(*d)
        self.assertEqual(c["primary"][1],4)
        self.assertEqual(c["robust"][1],3)
        d[1][4] = .131
        c,_ = decide(*d)
        self.assertEqual(c["soft"][1],3)

    def test_missing_pair_and_thresholds(self):
        x = paired([(np.array([1.,1.,0.]),np.array([np.nan,1.,1.]))])
        self.assertEqual((x["missing"],x["graded"],x["delta_pp"]),(1,2,50))
        self.assertEqual(paired([(np.array([]),np.array([]))])["ci95_pp"],[None,None])
        test = dict(by_match=[10,10],clear=dict(ci95_pp=[-5.,2.]),chain25=x,chain35=x)
        self.assertTrue(screen(test))
        test["by_match"][0] = 9
        self.assertFalse(screen(test))

    def test_exclusions(self):
        for mid in SPEC["closed"]:
            with self.assertRaises(ValueError):
                inputs(mid)
        with self.assertRaises(ValueError):
            fit([dict(mid=k) for k in SPEC["replay"]])


if __name__=="__main__":
    unittest.main()
