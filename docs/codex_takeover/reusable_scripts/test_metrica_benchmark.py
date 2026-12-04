import numpy as np

from src import goalkeeper_real_geometry as rg
from src import shot_stop_physics as physics
from metrica_benchmark import _shot_outcome, _subtype_names, _xy, build_stream, causal_2d, infer_standard_keepers


def _section(n=100, strike=20):
    frame = np.arange(n)
    ball = np.column_stack((np.full(n, -30.0), np.zeros(n)))
    ball[strike:] = np.column_stack((-30.0 - 15.0*(frame[strike:]-strike)/25, np.zeros(n-strike)))
    keeper = np.column_stack((np.full(n,-50.0), np.zeros(n)))
    players = np.stack((keeper, np.column_stack((np.full(n,30.0),np.full(n,20.0)))))
    return rg.DenseSection("p1",1,ball.astype(np.float32),np.zeros(n,np.float32),
                           np.ones(n,np.int8),["GK","opponent"],["A","B"],players.astype(np.float32))


def test_normalized_coordinates_are_centered_meters():
    np.testing.assert_array_equal(_xy([[0.5,0.5]]),[[0,0]])
    np.testing.assert_allclose(_xy([[0,0],[1,1]]),[[-52.5,34],[52.5,-34]])


def test_event_taxonomy_maps_save_goal_and_non_primary():
    assert _shot_outcome("HEAD-ON TARGET-GOAL")=="goal"
    assert _shot_outcome("ON TARGET-SAVED")=="save"
    assert _shot_outcome([{"name":"ON TARGET"},{"name":"SAVED"}])=="save"
    assert _shot_outcome({"name":"BLOCKED"})=="blocked"
    assert _shot_outcome(["OFF TARGET","OUT"])=="other"
    assert _subtype_names({"name":"KICK OFF"})==["KICK OFF"]
    assert _subtype_names([{"name":"ON TARGET"},{"name":"SAVED"}])==["ON TARGET","SAVED"]


def test_keeper_inference_requires_opposite_unique_goal_edges():
    d=rg.DenseSection("p1",1,np.zeros((1,2),np.float32),np.zeros(1,np.float32),
                      np.ones(1,np.int8),["home-gk","home-field","away-gk","away-field"],
                      ["Home","Home","Away","Away"],
                      np.array([[[-51.,0]], [[-30.,2]], [[42.,0]], [[30.,-2]]],np.float32))
    assert infer_standard_keepers(d,d.teams)=={"Away":["away-gk"],"Home":["home-gk"]}


def test_online_alert_and_recommendation_are_prefix_invariant():
    d=_section()
    stream=build_stream(d,"A",{"keepers":{"A":["GK"],"B":["opponent"]}})
    frame=next(f for f,status in stream["alerts"].items() if status=="unmatched")
    mutated=_section()
    mutated.ball[frame+1:]=np.array([np.nan,np.nan])
    mutated.xy[:,frame+1:]=np.nan
    gates, arrays=causal_2d(mutated,0,1.0)
    state={"ball":[*arrays["ball"][frame],0.0],
           "velocity":[*arrays["velocity"][frame],0.0],
           "keeper":arrays["keeper"][frame].tolist(),
           "keeper_velocity":arrays["keeper_velocity"][frame].tolist()}
    expected={"ball":[float(stream["arrays"]["ball"][frame,0]),
                      float(stream["arrays"]["ball"][frame,1]),0.0],
              "velocity":[float(stream["arrays"]["velocity"][frame,0]),
                          float(stream["arrays"]["velocity"][frame,1]),0.0],
              "keeper":stream["arrays"]["keeper"][frame].tolist(),
              "keeper_velocity":stream["arrays"]["keeper_velocity"][frame].tolist()}
    assert np.array_equal(np.logical_and.reduce(list(gates.values()))[:frame+1],
                          np.logical_and.reduce(list(stream["gates"].values()))[:frame+1])
    assert state==expected
    assert physics.recommend(state)==physics.recommend(expected)
