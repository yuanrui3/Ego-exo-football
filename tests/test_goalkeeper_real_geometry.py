import math

import numpy as np
import pytest

from src import goalkeeper_real_geometry as rg
from src import goalkeeper_tracking_pilot as gk
from src.goalkeeper_counterfactual import Config

FRAMES = 500
START = 10000


def _match(seed: int = 0, ball_kick: int = 200):
    """One synthetic half: team TA defends x=-52.5 (keeper KA), TB attacks with B1 running at goal."""
    rng = np.random.default_rng(seed)
    n = np.arange(START, START + FRAMES)
    t = np.arange(FRAMES) / rg.FPS
    ball = np.zeros((FRAMES, 2))
    moving = np.arange(FRAMES) >= ball_kick
    ball[moving, 0] = -15.0 * (t[moving] - t[ball_kick])
    z = np.full(FRAMES, 0.1)
    status = np.ones(FRAMES, np.int8)

    def still(x, y):
        return np.column_stack((np.full(FRAMES, x), np.full(FRAMES, y))) + rng.normal(0, 0.02, (FRAMES, 2))

    b1 = np.column_stack((-5.0 - 5.0 * t, np.full(FRAMES, 5.0)))
    players = [("KA", "TA", n, still(-50.0, 0.0)), ("A2", "TA", n, still(-30.0, 20.0)),
               ("KB", "TB", n, still(50.0, 0.0)), ("B1", "TB", n, b1),
               ("B2", "TB", n, still(-10.0, -25.0))]
    section = {"ball_n": n, "ball_xy": ball.astype(np.float32), "ball_z": z.astype(np.float32),
               "ball_status": status, "players": [(p, c, pn, xy.astype(np.float32)) for p, c, pn, xy in players]}
    sheet = {"teams": {}, "keepers": {"TA": ["KA"], "TB": ["KB"]}}
    return {"firstHalf": section}, sheet


def _episodes(sections, sheet):
    d = rg.densify(sections)["firstHalf"]
    return d, rg.detect_episodes(d, "MX", sheet)


def _mutate_after(sections, f: int, seed: int = 5):
    rng = np.random.default_rng(seed)
    out = {}
    for name, sec in sections.items():
        sec = dict(sec)
        cut = slice(f + 1, None)
        ball = sec["ball_xy"].copy()
        ball[cut] += rng.normal(0, 3.0, ball[cut].shape).astype(np.float32)
        sec["ball_xy"] = ball
        players = []
        for p, c, pn, xy in sec["players"]:
            xy = xy.copy()
            xy[cut] += rng.normal(0, 3.0, xy[cut].shape).astype(np.float32)
            players.append((p, c, pn, xy))
        sec["players"] = players
        out[name] = sec
    return out


def _truncate(sections, f: int):
    out = {}
    for name, sec in sections.items():
        keep = slice(0, f + 1)
        out[name] = {"ball_n": sec["ball_n"][keep], "ball_xy": sec["ball_xy"][keep], "ball_z": sec["ball_z"][keep],
                     "ball_status": sec["ball_status"][keep],
                     "players": [(p, c, pn[keep], xy[keep]) for p, c, pn, xy in sec["players"]]}
    return out


def _eligible():
    sections, sheet = _match()
    d, eps = _episodes(sections, sheet)
    eligible = [e for e in eps if e.status == "eligible"]
    assert eligible, [e.status for e in eps]
    return sections, sheet, d, eligible[0]


def _descriptor(ep):
    out = ep.descriptor()
    out.pop("future_ok")
    out["hist"] = np.nan_to_num(ep.hist, nan=-999.0).round(9).tolist()
    return out


def test_detector_actor_and_masks_ignore_the_future():
    sections, sheet, d, ep = _eligible()
    assert ep.actor == rg._short("B1") and ep.future_ok
    mutated = _episodes(_mutate_after(sections, ep.frame), sheet)[1]
    same = [e for e in mutated if e.frame == ep.frame]
    assert same and _descriptor(same[0]) == _descriptor(ep)
    truncated = _episodes(_truncate(sections, ep.frame), sheet)[1]
    first = [e for e in truncated if e.frame == ep.frame]
    assert first and _descriptor(first[0]) == _descriptor(ep)
    assert not first[0].future_ok


def test_planner_inputs_and_actions_ignore_the_future():
    sections, sheet, d, ep = _eligible()
    ctx = {rg._short(t): c for t, c in rg.team_contexts(d, sheet).items()}[ep.team]
    start = rg.episode_start(d, ep, ctx, "")
    d2 = rg.densify(_mutate_after(sections, ep.frame))["firstHalf"]
    ep2 = [e for e in rg.detect_episodes(d2, "MX", sheet) if e.frame == ep.frame][0]
    start2 = rg.episode_start(d2, ep2, ctx, "")
    assert not np.allclose(start.future, start2.future)
    masks = rg.condition_masks(start.mask, np.isfinite(start.hist).all(axis=1), start.sid)
    masks2 = rg.condition_masks(start2.mask, np.isfinite(start2.hist).all(axis=1), start2.sid)
    assert all((a is None and b is None) or np.array_equal(a, b) for a, b in zip(masks.values(), masks2.values()))
    menu = rg.action_menu(start.ball_pos, start.ball_vel, start.keeper_pos, start.keeper_speed)
    assert menu == rg.action_menu(start2.ball_pos, start2.ball_vel, start2.keeper_pos, start2.keeper_speed)
    r1 = rg.evaluate_scene(start, None, masks, stress=False, oracle=False, n_draws=2)
    r2 = rg.evaluate_scene(start2, None, masks2, stress=False, oracle=False, n_draws=2)
    assert {k: v["action"] for k, v in r1["plans"].items()} == {k: v["action"] for k, v in r2["plans"].items()}
    assert r1["plans"] == r2["plans"] and r1["ttb"] == r2["ttb"]
    assert rg.tti_baseline(start) == rg.tti_baseline(start2)


def test_semi_synthetic_generator_is_future_blind():
    rng = np.random.default_rng(3)
    t = np.arange(rg.HIST_POINTS) * gk.OBS_DT
    hist = np.column_stack((10 + 4 * t, 3 + 0.5 * t))
    future = hist[-1] + np.column_stack((np.arange(101) * 0.16, np.zeros(101)))
    pool = [{"ball_pos": [30.0, 2.0], "ball_vel": [-12.0, 0.0], "keeper_pos": [3.0, 0.0],
             "actor_pos": [20.0, 6.0], "actor_heading": math.pi}]
    a = rg.semi_synthetic_start(hist, future, pool, np.random.default_rng(11), "s")
    b = rg.semi_synthetic_start(hist, future + rng.normal(0, 4, future.shape), pool, np.random.default_rng(11), "s")
    assert a is not None and b is not None
    assert (a.ball_pos, a.ball_vel, a.keeper_pos, a.true_speed) == (b.ball_pos, b.ball_vel, b.keeper_pos, b.true_speed)
    assert np.array_equal(a.hist, b.hist) and np.array_equal(a.mask, b.mask)
    assert np.allclose(a.hist[-1], a.future[0], atol=1e-9)
    heading = a.hist[-1] - a.hist[-3]
    delta = math.atan2(heading[1], heading[0]) - math.pi
    assert abs(math.atan2(math.sin(delta), math.cos(delta))) < math.radians(45)


def test_simulate_branch_matches_v1_for_shared_actions():
    path = gk.Path2D(np.column_stack((20 - 5 * np.arange(21) * 0.2, np.full(21, 4.0))), gk.OBS_DT)
    config = Config(dt=0.005, contact_radius=gk.CONTACT_RADIUS)
    velocities, _ = rg.action_menu((30.0, 0.0), (-14.0, 1.0), (3.0, 0.0), rg.KEEPER_SPEED)
    for action in ("hold", "forward", "retreat"):
        if action not in velocities:
            continue
        v1 = gk.simulate_run((30.0, 0.0), (-14.0, 1.0), (3.0, 0.0), rg.KEEPER_SPEED, path, 6.0,
                             gk.NOMINAL_ATTACKER, config, action)
        v2 = rg.simulate_branch((30.0, 0.0), (-14.0, 1.0), (3.0, 0.0), rg.KEEPER_SPEED, path, 6.0,
                                gk.NOMINAL_ATTACKER, config, velocities[action])
        assert v1 == v2


def _start(sid="x", others=None, labels=()):
    t = np.arange(rg.HIST_POINTS) * gk.OBS_DT
    hist = np.column_stack((25 - 5 * t[::-1] * 0 + 5 * (t[-1] - t), np.full(rg.HIST_POINTS, 4.0)))
    future = hist[-1] + np.column_stack((-5 * np.arange(101) / rg.FPS, np.zeros(101)))
    return rg.Start(sid, (30.0, 0.0), (-14.0, 0.5), (3.0, 0.0), rg.KEEPER_SPEED, hist,
                    np.ones(rg.HIST_POINTS, bool), future, 5.0, others, labels)


def test_eval_draws_are_shared_across_actions_and_independent_of_planner_draws():
    s = _start()
    draws = rg.eval_draws(s, 4)
    assert draws == rg.eval_draws(s, 4)
    planner = gk.planner_draws(s.sid, 4)
    assert all(a != b for a, b in zip(draws, planner))


def test_intercept_falls_back_to_hold_when_no_reachable_box_point():
    velocities, info = rg.action_menu((60.0, 0.0), (8.0, 0.0), (3.0, 0.0), rg.KEEPER_SPEED)
    assert info["intercept_fallback"] and velocities["intercept"] == (0.0, 0.0)
    velocities, info = rg.action_menu((30.0, 0.0), (-14.0, 0.0), (3.0, 0.0), rg.KEEPER_SPEED)
    assert not info["intercept_fallback"] and velocities["intercept"][0] > 0
    assert all(math.hypot(*v) <= min(rg.KEEPER_SPEED, 2.0, 1.0 / rg.T1) + 1e-9 for v in velocities.values())


def test_censoring_is_common_to_every_action():
    blocker = np.tile(np.array([[22.0, 0.3]]), (101, 1))[None]
    s = _start(others=blocker, labels=("defender",))
    draws = rg.eval_draws(s, 3)
    censors = [rg.censor_time(s, d) for d in draws]
    assert all(label == "defender" and 0 < t < 1.0 for t, label in censors)
    velocities, _ = rg.action_menu(s.ball_pos, s.ball_vel, s.keeper_pos, s.keeper_speed)
    table = rg.truth_outcomes(s, velocities, gk.NOMINAL_ATTACKER, 0.005, draws)
    for rows in table.values():
        for (kind, t), (t_c, _) in zip(rows, censors):
            assert t <= round(t_c, 6) + 1e-9
            if kind.startswith("censored"):
                assert t == round(t_c, 6)


def test_detect_cutoffs_rearm_rule():
    flags = np.zeros(300, bool)
    flags[10:21] = True
    flags[70:81] = True
    flags[150:160] = True
    assert rg.detect_cutoffs(flags) == [10, 150]


def test_block_bootstrap_weights_matches_equally():
    values = [1.0] * 30 + [0.0] * 10
    matches = ["A"] * 30 + ["B"] * 10
    blocks = [f"A{i % 5}" for i in range(30)] + [f"B{i % 5}" for i in range(10)]
    out = rg.block_bootstrap(values, matches, blocks, n_boot=200)
    assert out["estimate_per_100"] == pytest.approx(50.0)
    assert out["ci95_per_100"] == pytest.approx([50.0, 50.0])
    assert out["per_match"]["A"]["blocks"] == 5


def test_policy_action_and_hindsight():
    table = {"hold": [["attacker_touch", 1.0], ["keeper_interception", 1.0]],
             "forward": [["keeper_interception", 0.5], ["goal", 2.0]],
             "retreat": [["keeper_interception", 0.7], ["keeper_interception", 0.7]],
             "intercept": [["contested", 0.9], ["keeper_interception", 0.4]]}
    record = {"feasible": list(table), "keeper_pos": [3.0, 0.0], "ttb": {"margin": -0.5, "claim_x": 9.0},
              "plans": {"cv:primary": {"action": "forward"}, "learned:primary": {"action": "retreat"}},
              "truth": {"nominal": table}}
    assert rg.policy_action(record, "always_intercept") == "intercept"
    assert rg.policy_action(record, "cv_planner") == "forward"
    assert rg.policy_action(record, "learned") == "retreat"
    assert rg.policy_action(record, "ttb_long", {"long": 0.0, "intercept": 0.0}) == "forward"
    assert rg.policy_action(record, "ttb_long", {"long": -1.0, "intercept": 0.0}) == "hold"
    assert rg.table_score(table, "intercept") == 0.25
    assert rg.table_score(table, "intercept", "pessimistic") == 0.5
    episode, draw, action = rg.hindsight(table)
    assert (episode, action) == (0.0, "retreat") and draw == 0.0
    assert rg.policy_action(record, "hindsight_episode") == "retreat"


def test_condition_masks_only_remove_points():
    primary = np.ones(rg.HIST_POINTS, bool)
    primary[:5] = False
    masks = rg.condition_masks(primary, None, "sid")
    assert masks["clean"] is None
    for name in ("dropout_30", "tail_0p4"):
        assert not np.any(masks[name] & ~primary)
    assert not masks["tail_0p4"][-2:].any()
    assert rg.condition_masks(np.zeros(rg.HIST_POINTS, bool), None, "sid")["primary"] is None
