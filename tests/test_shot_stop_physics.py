"""Synthetic diagnostics only: all positions are metres in the defended-line frame."""

import json

import numpy as np
import pytest

from src import shot_stop_physics as sp


def state(ball=(4, 0, 0), velocity=(-10, 0, 0), keeper=(1, 0), kv=(0, 0)):
    return dict(ball=list(ball), velocity=list(velocity), keeper=list(keeper), keeper_velocity=list(kv))


def stationary(xy, frames=51):
    return np.tile(xy, (frames, 1)).astype(float)


@pytest.mark.parametrize("ky,label", [(0, "save"), (5, "goal")])
def test_straight_ground_shot(ky, label):
    s = state(keeper=(1, ky))
    result = sp.evaluate(s, stationary(s["keeper"]), drag=0)
    assert result["flight"] == dict(outcome="goal", crossing_time=0.4, crossing_y=0.0, crossing_z=0.0)
    assert result["actions"]["hold"] == result["replay"] == label
    assert result["hindsight_goal"] == int(label == "goal")


@pytest.mark.parametrize("y,z,vz,outcome", [
    (3.66, 0, 0, "goal"), (-3.661, 0, 0, "off_target"),
    (0, 2, 0, "goal"), (0, 2, 4, "off_target"), (0, 4, -10, "goal"),
])
def test_mouth_uses_y_and_ballistic_z_at_first_crossing(y, z, vz, outcome):
    # x=0 at t=.2, within a single coarse step. y continues past the post.
    s = state(ball=(2, y - 1, z), velocity=(-10, 5, vz), keeper=(1, -8))
    result = sp.evaluate(s, stationary(s["keeper"]), dt=0.5, drag=0)
    assert result["flight"]["crossing_y"] == pytest.approx(y)
    assert result["flight"]["crossing_z"] == pytest.approx(max(0, z + 0.2 * vz - 0.5 * 9.81 * 0.2**2))
    assert result["actions"]["hold"] == result["replay"] == outcome


def test_over_keeper_reach_but_under_bar():
    s = state(ball=(1, 0, 2.42), velocity=(-20, 0, 0), keeper=(0.5, 0))
    r = sp.evaluate(s, stationary(s["keeper"]), drag=0)
    assert r["actions"]["hold"] == r["replay"] == "goal"


def test_contact_order_inside_a_single_step_and_frame():
    s = state(ball=(0.4, 0, 0), keeper=(0.22, 0))
    r = sp.evaluate(s, stationary(s["keeper"], 2), dt=0.2, drag=0, radius=0.01)
    assert r["actions"]["hold"] == r["replay"] == "save"  # neither endpoint within reach

    s = state(ball=(0.15, 0, 0), keeper=(0, 0.22))
    replay = np.array([[0, 0.22], [0, -0.08]])  # comes within reach only AFTER x=0
    assert sp.evaluate(s, replay, dt=0.2, drag=0, radius=0.03)["replay"] == "goal"

    s = state(ball=(0.15, 0, 0), keeper=(0, 0.1))
    r = sp.evaluate(s, stationary(s["keeper"], 2), dt=0.2, drag=0, radius=0.1)
    assert r["actions"]["hold"] == r["replay"] == "goal"  # tangent at exactly x=0


@pytest.mark.parametrize("kv,expected", [((0, -5), "save"), ((0, 0), "goal")])
def test_every_action_starts_from_measured_position_and_coasts_through_latency(kv, expected):
    s = state(ball=(1, 0, 0), keeper=(0.1, 0.45), kv=kv)
    # Crossing at 0.1 s precedes reaction: choosing a different action cannot help.
    r = sp.evaluate(s, None, dt=0.035, drag=0, radius=0.1)
    assert set(r["actions"].values()) == {expected}


def test_motion_limits_and_common_recovery_after_half_second():
    times = np.array([0, 0.12, 0.17, 0.5, 0.75, 1, 1.5, 2])
    ball = stationary((0, 16, 0), len(times))
    path = sp._keeper_path(times, ball, (0, 0), (0, 0), (0, -2), 0.12)
    assert path[1, 1] == 0
    assert path[2, 1] == pytest.approx(-0.5 * 8 * 0.05**2)
    assert path[3, 1] == pytest.approx(-0.51)
    assert path[4, 1] == pytest.approx(-0.76)  # chasing the ball brakes at 8 m/s²
    assert path[-1, 1] > 0
    assert np.all(np.linalg.norm(np.diff(path, axis=0), axis=1) <= 6.5 * np.diff(times) + 1e-10)

    s = state(ball=(5, 0, 0), velocity=(0, 0, 0))
    assert set(sp.evaluate(s, None, latency=0.5)["actions"].values()) == {"save"}
    assert set(sp.evaluate(s, None, latency=2)["actions"].values()) == {"unresolved"}


def test_mirror_exchanges_laterals_and_preserves_policy_outcomes():
    def run(sign):
        return sp.evaluate(state(ball=(5, sign * 0.72, 0), keeper=(0.4, 0)), None, drag=0, radius=0.34)

    a, b = run(1), run(-1)
    swaps = {"lateral_left": "lateral_right", "lateral_right": "lateral_left"}
    assert a["actions"] == {k: b["actions"][swaps.get(k, k)] for k in a["actions"]}
    assert a["actions"]["lateral_left"] == "save"
    assert a["actions"]["lateral_right"] == a["actions"]["hold"] == "goal"
    assert a["policies"] == b["policies"]
    assert a["hindsight_goal"] == b["hindsight_goal"] == 0


@pytest.mark.parametrize("ball,keeper,label", [
    ((16.6, 0, 0), (16.4, 0), "unresolved"), ((16.4, 0, 0), (16.6, 0), "unresolved"),
    ((3, 20.3, 0), (3, 20), "unresolved"), ((16.5, 20.16, 0), (16.5, 20.16), "save"),
])
def test_only_in_box_contacts_count_for_simulation_and_replay(ball, keeper, label):
    s = state(ball=ball, velocity=(0, 0, 0), keeper=keeper)
    r = sp.evaluate(s, stationary(keeper), latency=2)
    assert set(r["actions"].values()) == {label}
    assert r["replay"] == label


def test_measured_replay_is_prefix_only_and_cannot_change_decisions_or_actions():
    s = state(keeper=(1, 5))
    on_ray, away = stationary((1, 0)), stationary(s["keeper"])
    gap = on_ray.copy()
    gap[5, 1] = np.nan
    baseline = sp.evaluate(s, None, drag=0, radius=0.1)
    for path, expected in [(None, "missing_keeper"), (on_ray[:0], "missing_keeper"),
                           (on_ray[:5], "missing_keeper"), (gap, "missing_keeper"),
                           (on_ray[:9], "save"), (on_ray, "save"), (away[:11], "goal")]:
        r = sp.evaluate(s, path, drag=0, radius=0.1)
        assert r["replay"] == expected
        assert {k: v for k, v in r.items() if k != "replay"} == {
            k: v for k, v in baseline.items() if k != "replay"}
    assert sp.evaluate(state(ball=(1, 0, 0)), on_ray[:1])["replay"] == "save"


def test_baseline_mapping_and_bounded_aim_at_keeper_not_goal_plane():
    s = state(ball=(5, 2.5, 0), velocity=(-10, -6, 0), keeper=(3, 0))
    commands, _ = sp._decision(*(np.array(s[k]) for k in ("ball", "velocity", "keeper")))
    assert set(commands) == {"hold", "forward", "retreat", "intercept", "line", "lateral_left", "lateral_right"}
    assert commands["line"] == (0, 2)  # y=+1.3 at keeper, -0.5 at goal
    feasible, info = sp.rg.action_menu([5, 2.5], [-10, -6], [3, 0], sp.rg.KEEPER_SPEED)
    assert info["intercept_target"] is not None
    assert commands["intercept"] == feasible["intercept"]
    assert list(sp.recommend(s).items()) == [("hold", "hold"), ("time_to_ball", "intercept"), ("shot_line", "line")]
    assert sp.recommend(state(ball=(0.4, 12, 0))) == dict(hold="hold", time_to_ball="hold", shot_line="hold")


def test_separate_solver_and_stress_calls_keep_recorded_state_and_policies():
    s = state(ball=(2, 0.5, 0), velocity=(-1.6, 0, 0), keeper=(1, 15))
    before = json.dumps(s)
    base = sp.evaluate(s, None)
    fine = sp.evaluate(s, None, dt=0.005)
    stress = sp.evaluate(s, None, drag=0, latency=0.2, radius=0.7)
    assert base == fine == sp.evaluate(s, None)
    assert base["policies"] == stress["policies"] == sp.recommend(s)
    assert base["flight"]["outcome"] == "unresolved"  # dragged crossing is after 2 seconds
    assert stress["flight"]["crossing_time"] == 1.25
    assert set(stress["actions"].values()) == {"goal"}
    assert json.dumps(s) == before
    json.dumps(base, allow_nan=False)


def test_dragged_first_crossing_and_save_survive_step_refinement():
    s = state(ball=(5, 0.72, 0), keeper=(0.4, 0))
    coarse = sp.evaluate(s, None, dt=0.02, radius=0.34)
    fine = sp.evaluate(s, None, dt=0.005, radius=0.34)
    assert coarse == fine
    assert fine["flight"]["crossing_time"] == pytest.approx(-np.log1p(-0.65 * 0.5) / 0.65)
    assert fine["actions"]["lateral_left"] == "save"
    assert fine["actions"]["hold"] == "goal"
