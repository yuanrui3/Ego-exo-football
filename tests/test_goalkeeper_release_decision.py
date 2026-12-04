import math

import numpy as np
import pytest

from src import goalkeeper_real_geometry as rg
from src import goalkeeper_release_decision as rd

FRAMES = 500
START = 10000
KICK = 200


def _match(passer_team: str = "TB", seed: int = 0):
    """TA defends x=-52.5 (keeper KA). Passer B3 stands on the ball at X=-15 until a 15 m/s kick at KICK."""
    rng = np.random.default_rng(seed)
    n = np.arange(START, START + FRAMES)
    t = np.arange(FRAMES) / rg.FPS
    ball = np.zeros((FRAMES, 2))
    ball[:, 0] = -15.0
    moving = np.arange(FRAMES) >= KICK
    ball[moving, 0] = -15.0 - 15.0 * (t[moving] - t[KICK])
    z = np.full(FRAMES, 0.1)
    status = np.ones(FRAMES, np.int8)

    def still(x, y):
        return np.column_stack((np.full(FRAMES, x), np.full(FRAMES, y))) + rng.normal(0, 0.02, (FRAMES, 2))

    b1 = np.column_stack((-5.0 - 5.0 * t, np.full(FRAMES, 5.0)))
    players = [("KA", "TA", n, still(-50.0, 0.0)), ("A2", "TA", n, still(-30.0, 20.0)),
               ("KB", "TB", n, still(50.0, 0.0)), ("B1", "TB", n, b1),
               ("B2", "TB", n, still(-10.0, -25.0)), ("B3", passer_team, n, still(-14.5, 0.0))]
    section = {"ball_n": n, "ball_xy": ball.astype(np.float32), "ball_z": z.astype(np.float32),
               "ball_status": status, "players": [(p, c, pn, xy.astype(np.float32)) for p, c, pn, xy in players]}
    sheet = {"teams": {}, "keepers": {"TA": ["KA"], "TB": ["KB"]}}
    return {"firstHalf": section}, sheet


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


def _cutoffs(sections, sheet, team="TA"):
    d = rg.densify(sections)["firstHalf"]
    ctx = rg.team_contexts(d, sheet)[team]
    near_any, nearest = rd.contact_state(d)
    return d, ctx, rd.detect_release_cutoffs(rd.release_flags(d, ctx["sign"], team, near_any, nearest))


def _release_item(sections, sheet):
    items, _ = rd.release_items(sections, sheet, "MX")
    return [it for it in items if it["episode"].team == rg._short("TA")]


def _descriptor(ep):
    out = ep.descriptor()
    out.pop("future_ok")
    out["hist"] = np.nan_to_num(ep.hist, nan=-999.0).round(9).tolist()
    return out


def test_release_fires_free_frames_after_last_attacking_contact():
    sections, sheet = _match()
    d, ctx, cutoffs = _cutoffs(sections, sheet)
    assert cutoffs == [KICK + rd.RELEASE["free_frames"]]
    assert _cutoffs(sections, sheet, "TB")[2] == []
    items = _release_item(sections, sheet)
    assert len(items) == 1
    ep = items[0]["episode"]
    assert ep.status == "eligible" and ep.future_ok and ep.actor == rg._short("B1")
    assert ep.ball_vel[0] == pytest.approx(-15.0, abs=1e-3) and ep.ball_vel[1] == pytest.approx(0.0, abs=1e-6)
    assert items[0]["evaluator"]["passer_index"] == d.persons.index("B3")
    assert items[0]["evaluator"]["v2_cutoff_lag_s"] is None or items[0]["evaluator"]["v2_cutoff_lag_s"] >= 0
    assert items[0]["late_status"] == "late" and items[0]["late"]["episode"].frame == ep.frame + rd.LATE["lag_frames"]


def test_defender_contact_is_not_a_release():
    sections, sheet = _match(passer_team="TA")
    assert _cutoffs(sections, sheet)[2] == []


def test_release_episode_and_planner_inputs_ignore_the_future():
    sections, sheet = _match()
    item = _release_item(sections, sheet)[0]
    ep = item["episode"]
    mutated = _release_item(_mutate_after(sections, ep.frame), sheet)
    same = [it for it in mutated if it["episode"].frame == ep.frame]
    assert same and _descriptor(same[0]["episode"]) == _descriptor(ep)
    truncated = _release_item(_truncate(sections, ep.frame), sheet)
    first = [it for it in truncated if it["episode"].frame == ep.frame]
    assert first and _descriptor(first[0]["episode"]) == _descriptor(ep) and not first[0]["episode"].future_ok
    s1, s2 = item["start"], same[0]["start"]
    assert not np.allclose(s1.future, s2.future)
    assert rd.action_menu_fast(s1.ball_pos, s1.ball_vel, s1.keeper_pos, s1.keeper_speed) == \
        rd.action_menu_fast(s2.ball_pos, s2.ball_vel, s2.keeper_pos, s2.keeper_speed)
    r1 = rg.evaluate_scene(s1, None, {"primary": s1.mask}, stress=False, oracle=False, n_draws=2)
    r2 = rg.evaluate_scene(s2, None, {"primary": s2.mask}, stress=False, oracle=False, n_draws=2)
    assert r1["plans"] == r2["plans"] and r1["ttb"] == r2["ttb"]


def test_late_frame_rules():
    d = rg.densify(_match()[0])["firstHalf"]
    near = np.zeros(d.frames, bool)
    assert rd.late_frame(d, near, 100) == (100 + rd.LATE["lag_frames"], "late")
    near[105] = True
    assert rd.late_frame(d, near, 100) == (None, "resolved_before_late")
    assert rd.late_frame(d, np.zeros(d.frames, bool), d.frames - 5) == (None, "section_end")
    d.status[103] = 0
    assert rd.late_frame(d, np.zeros(d.frames, bool), 100) == (None, "dead_before_late")
    assert rd.first_contact_after(near, 100, 100) == 105 and rd.first_contact_after(near, 105, 100) is None


def test_fast_menu_uses_full_keeper_speed_and_stays_on_pitch():
    menu = rd.action_menu_fast((30.0, 0.0), (-10.0, 0.0), (6.0, 0.0), 6.5)
    assert menu["hold"] == (0.0, 0.0)
    assert menu["forward"] == (6.5, 0.0) and menu["retreat"] == (-6.5, 0.0)
    assert math.hypot(*menu["intercept"]) <= 6.5 + 1e-9
    near_line = rd.action_menu_fast((30.0, 0.0), (-10.0, 0.0), (1.0, 0.0), 6.5)
    assert "retreat" not in near_line and "hold" in near_line
    standard, _ = rg.action_menu((30.0, 0.0), (-10.0, 0.0), (6.0, 0.0), 6.5)
    assert standard["forward"] == (2.0, 0.0)


def test_divergence_counts_draws_where_actions_differ():
    table = {"hold": [["attacker_touch", 0.3], ["keeper_interception", 1.0]],
             "forward": [["attacker_touch", 0.3], ["attacker_touch", 1.2]],
             "retreat": [["censored_defender", 0.3], ["keeper_interception", 1.1]]}
    out = rd.divergence(table)
    assert out == {"draws_class_differs": 2, "draws_score_differs": 2, "draws": 2}
    same = {"hold": [["goal", 1.0]], "forward": [["attacker_touch", 1.0]]}
    assert rd.divergence(same) == {"draws_class_differs": 1, "draws_score_differs": 0, "draws": 1}


def test_evaluate_release_scene_adds_fast_menu_with_shared_draws():
    sections, sheet = _match()
    s = _release_item(sections, sheet)[0]["start"]
    rec = rd.evaluate_release_scene(s, stress=False, sentinel=False, fast=True, n_draws=2)
    assert set(rec["truth"]) == {"nominal", "fast"}
    assert rec["truth"]["fast"]["hold"] == rec["truth"]["nominal"]["hold"]
    assert set(rec["divergence"]) == {"nominal", "fast"}
    assert "oracle_path" in rec["plans"] and "cv:primary" in rec["plans"]
