import math

import numpy as np
import pytest

from src import goalkeeper_real_geometry as rg
from src import goalkeeper_replay_calibration as rc
from src import goalkeeper_tracking_pilot as gk
from src.goalkeeper_counterfactual import Config, Draws


def _start(sid="x", others=None, labels=(), keeper=(3.0, 0.0)):
    t = np.arange(rg.HIST_POINTS) * gk.OBS_DT
    hist = np.column_stack((25 + 5 * (t[-1] - t), np.full(rg.HIST_POINTS, 4.0)))
    future = hist[-1] + np.column_stack((-5 * np.arange(101) / rg.FPS, np.zeros(101)))
    return rg.Start(sid, (30.0, 0.0), (-14.0, 0.5), keeper, rg.KEEPER_SPEED, hist,
                    np.ones(rg.HIST_POINTS, bool), future, 5.0, others, labels)


def _blocker():
    return np.tile(np.array([[22.0, 0.3]]), (101, 1))[None], ("defender",)


def test_v2_variant_reproduces_v2_simulation_censoring_replay_and_rule():
    others, labels = _blocker()
    s = _start(others=others, labels=labels)
    config = Config(dt=0.005, contact_radius=gk.CONTACT_RADIUS)
    velocities, _ = rg.action_menu(s.ball_pos, s.ball_vel, s.keeper_pos, s.keeper_speed)
    draws = rg.eval_draws(s, 3)
    for v in velocities.values():
        for d in draws:
            a = rg.simulate_branch(s.ball_pos, s.ball_vel, s.keeper_pos, s.keeper_speed, s.true_path(),
                                   s.pursuit_true, gk.NOMINAL_ATTACKER, config, v, d)
            b = rc.simulate_branch(s.ball_pos, s.ball_vel, s.keeper_pos, s.keeper_speed, s.true_path(),
                                   s.pursuit_true, gk.NOMINAL_ATTACKER, config, v, d, 0.0)
            assert a == b
    assert [rg.censor_time(s, d) for d in draws] == [rc.censor_time(s, d, 0.0) for d in draws]
    assert rg.truth_outcomes(s, velocities, gk.NOMINAL_ATTACKER, 0.005, draws) == \
        rc.truth_outcomes(s, velocities, gk.NOMINAL_ATTACKER, 0.005, draws, rc.V2)
    for disp in ((0.0, 0.0), (0.4, -0.2), (-0.3, 0.1)):
        assert rg.factual_replay(s, disp, 0.5, 0.005) == rc.factual_replay(s, disp, 0.5, rc.V2, 0.005)
    assert rg.tti_baseline(s) == rc.tti_baseline(s, 0.0)
    assert rg.tti_baseline(_start()) == rc.tti_baseline(_start(), 0.0)


def test_drag_ball_follows_closed_form_and_slows_down():
    path = gk.Path2D(np.column_stack((np.full(21, 60.0), np.full(21, 20.0))), gk.OBS_DT)
    config = Config(dt=0.01, contact_radius=0.6, horizon=2.0)
    k = 0.65
    samples = rc.simulate_branch((50.0, 0.0), (-10.0, 2.0), (3.0, 0.0), rg.KEEPER_SPEED, path, 5.0,
                                 gk.NOMINAL_ATTACKER, config, (0.0, 0.0), Draws(), k)
    for smp in samples[::25]:
        expected = rc.ball_path((50.0, 0.0), (-10.0, 2.0), [smp.time], k)[0]
        assert smp.ball == pytest.approx(tuple(expected), abs=1e-9)
    steps = np.hypot(*np.diff(np.array([s.ball for s in samples]), axis=0).T)
    assert steps[-1] < steps[0] * math.exp(-k * 1.9)
    assert rc.travel([1e6], k)[0] == pytest.approx(1 / k)
    cv = rc.simulate_branch((50.0, 0.0), (-10.0, 2.0), (3.0, 0.0), rg.KEEPER_SPEED, path, 5.0,
                            gk.NOMINAL_ATTACKER, config, (0.0, 0.0), Draws(), 0.0)
    assert cv[-1].ball[0] < samples[-1].ball[0]


def test_drag_delays_censoring_and_rule_reach():
    others, labels = _blocker()
    s = _start(others=others, labels=labels)
    t0, _ = rc.censor_time(s, Draws(), 0.0)
    t1, label = rc.censor_time(s, Draws(), 0.65)
    assert label == "defender" and t1 > t0
    reach0 = rc.ball_path_reach(s.ball_pos, s.ball_vel, (5.0, 0.0), 7.0, 0.6, 4.0, 0.02, 0.0)
    reach1 = rc.ball_path_reach(s.ball_pos, s.ball_vel, (5.0, 0.0), 7.0, 0.6, 4.0, 0.02, 0.65)
    assert reach1 >= reach0


def test_fit_drag_recovers_the_generating_constant():
    rng = np.random.default_rng(3)
    segs = {}
    for m in ("MA", "MB"):
        rows = []
        for _ in range(40):
            p0 = rng.uniform(-30, 30, 2)
            v0 = rng.uniform(-15, 15, 2)
            t = np.arange(30) / rg.FPS
            path = rc.ball_path(p0, v0, t, 0.65) + rng.normal(0, 0.05, (30, 2))
            path[0] = p0
            rows.append((p0, v0, path))
        segs[m] = rows
    fit = rc.fit_drag(segs)
    assert fit["drag_per_s"] == pytest.approx(0.65, abs=0.051)
    assert fit["rmse_drag_m"] < fit["rmse_cv_m"]
    assert set(fit["per_match"]) == {"MA", "MB"}


def test_free_ball_segments_find_the_kick_with_the_release_velocity():
    from tests.test_goalkeeper_release_decision import KICK, _match
    sections, _ = _match()
    d = rg.densify(sections)["firstHalf"]
    segs = rc.free_ball_segments(d)
    assert len(segs) >= 1
    p0, v0, path = segs[0]
    assert v0 == pytest.approx((-15.0, 0.0), abs=1e-3)
    assert len(path) <= 51
    assert np.allclose(path[0], p0)


def test_calibrated_scene_policy_inputs_ignore_the_future_and_share_draws():
    others, labels = _blocker()
    s = _start(others=others, labels=labels)
    variant = rc.Variant("drag_radius_1m", 0.65, 1.0)
    a = rc.calibrated_scene(s, variant, stress=True, sentinel=False, fast=True, n_draws=2)
    altered = rg.Start(s.sid, s.ball_pos, s.ball_vel, s.keeper_pos, s.keeper_speed, s.hist, s.mask,
                       s.future + 3.0, 9.0, others + 2.0, labels)
    b = rc.calibrated_scene(altered, variant, stress=False, sentinel=False, fast=False, n_draws=2)
    assert a["feasible"] == b["feasible"] and a["ttb"] == b["ttb"] and a["velocities"] == b["velocities"]
    assert set(a["truth"]) == {"nominal", "stress", "fast"}
    n = {len(rows) for table in a["truth"].values() for rows in table.values()}
    assert n == {2}


def test_positioning_zero_offset_matches_scene_truth():
    others, labels = _blocker()
    s = _start(others=others, labels=labels)
    variant = rc.Variant("drag", 0.65, 0.6)
    pos = rc.positioning_scene(s, variant, n_draws=2)
    scene = rc.calibrated_scene(s, variant, stress=False, sentinel=False, fast=False, n_draws=2)
    assert pos["positions"][0]["offset"] == [0.0, 0.0]
    assert pos["positions"][0]["truth"] == scene["truth"]["nominal"]
    assert len(pos["positions"]) == len(rc.POSITION["offsets_m"])
    assert all(0.0 <= p["keeper_pos"][0] <= 105.0 for p in pos["positions"])
    assert rc.shifted_keeper((1.0, 33.5), (-2.0, 2.0)) == (0.0, 34.0)


def test_variant_grid_order_and_negative_drag_rejected():
    grid = rc.variant_grid(0.65)
    assert [v.name for v in grid] == ["v2_baseline", "drag", "radius_1m", "drag_radius_1m"]
    assert grid[0] == rc.V2 and rc.V2.drag == 0.0 and rc.V2.contact_radius == gk.CONTACT_RADIUS
    path = gk.Path2D(np.column_stack((np.full(21, 60.0), np.full(21, 20.0))), gk.OBS_DT)
    with pytest.raises(ValueError):
        rc.simulate_branch((50.0, 0.0), (-10.0, 0.0), (3.0, 0.0), 6.5, path, 5.0, gk.NOMINAL_ATTACKER,
                           Config(), (0.0, 0.0), Draws(), -0.1)
