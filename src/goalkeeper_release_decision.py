"""Release-time goalkeeper decision episodes (v3, development-only headroom study).

The v2 study advised the keeper once the ball was already free and inside a
40 m / 2 s approach window; the first attacker touch followed about 0.35 s
later and no action changed any simulated outcome. This module moves the
decision moment to ball-flight onset: the first frame at which the ball has
been away from every tracked player for ``free_frames`` frames after a contact
by an attacking player. Everything else (goal frame, synthetic keeper view,
actor choice, action menu, simulator, censoring, scoring and planner) is
reused unchanged from ``goalkeeper_real_geometry``.

Causality: the release flag at frame f, the actor choice and every planner
input use frames <= f only. Realized futures enter only the evaluator side
(attacker path, competing-player censoring, factual involvement) and the
bookkeeping fields marked ``evaluator`` (late paired cutoff, v2 cutoff lag).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import goalkeeper_real_geometry as rg
from . import goalkeeper_tracking_pilot as gk

FPS = rg.FPS

# Frozen a priori (before any outcome of this study was computed).
RELEASE = {
    "contact_radius_m": 1.0,          # a tracked player within 1 m (2D) of the ball is in contact
    "free_frames": 3,                 # free of every player for 3 frames (0.12 s) after the last contact
    "velocity_frames": 3,             # backward-only 0.12 s ball/keeper finite difference (post-contact only)
    "live_frames": 25,                # ball status live over the last 1 s
    "low_ball_z_m": 1.0,              # ball height <= 1 m over the free window and the contact frame
    "min_ball_speed": 4.0, "max_ball_speed": 40.0,
    "max_ball_x": 45.0,               # within 45 m of the defended goal line, outside the box
    "box_entry_horizon_s": 2.5,       # constant-velocity path enters the box within 2.5 s
    "passer_team": "attacking",       # nearest player at the last contact frame is an opponent
    "rearm_frames": 50,               # at most one release cutoff per team per 2 s
    "history_frames": rg.HIST_FRAMES,
    "keeper_pitch_tolerance_m": 0.5,
}
LATE = {"lag_frames": 10,             # paired later decision 0.4 s after the release cutoff
        "rule": "ball still free of every player over (f, f+lag] and live; same episode builder"}
FAST_MENU = {"step_speed": "keeper speed (6.5 m/s) instead of min(keeper speed, 2 m/s, 1 m / T1)",
             "status": "secondary diagnostic: changes the advised decision, not part of the gate"}


# ---------------------------------------------------------------- contact

def contact_state(d: rg.DenseSection) -> Tuple[np.ndarray, np.ndarray]:
    """Per-frame any-player-in-contact flag and nearest player index (-1 when nobody is tracked)."""
    delta = d.xy.astype(np.float64) - d.ball[None].astype(np.float64)
    with np.errstate(invalid="ignore"):
        dist = np.hypot(delta[..., 0], delta[..., 1])
    finite = np.isfinite(dist)
    near_any = np.any(finite & (dist <= RELEASE["contact_radius_m"]), axis=0)
    filled = np.where(finite, dist, np.inf)
    nearest = np.argmin(filled, axis=0) if len(filled) else np.full(d.frames, -1)
    nearest = np.where(np.isfinite(filled.min(axis=0)) if len(filled) else False, nearest, -1)
    return near_any, nearest.astype(np.int64)


def release_flags(d: rg.DenseSection, sign: float, team: str, near_any: np.ndarray,
                  nearest: np.ndarray) -> np.ndarray:
    """Causal per-frame ball-flight-onset condition for ``team`` defending the goal at x=0."""
    cfg = RELEASE
    k = cfg["free_frames"]
    kv = cfg["velocity_frames"]
    frames = d.frames
    ball = rg.to_goal_frame(d.ball.astype(np.float64), sign)
    vel = np.full_like(ball, np.nan)
    vel[kv:] = (ball[kv:] - ball[:-kv]) / (kv / FPS)
    speed = np.hypot(vel[:, 0], vel[:, 1])
    free = rg._window_all(~near_any, k)
    contact_before = np.zeros(frames, dtype=bool)
    contact_before[k:] = near_any[:-k]
    passer = np.full(frames, -1, dtype=np.int64)
    passer[k:] = nearest[:-k]
    teams = np.asarray(d.teams)
    opponent = np.zeros(frames, dtype=bool)
    ok = passer >= 0
    opponent[ok] = teams[passer[ok]] != team
    live = rg._window_all(d.status == 1, cfg["live_frames"])
    with np.errstate(invalid="ignore"):
        low = rg._window_all(d.ball_z <= cfg["low_ball_z_m"], k + 1)
        back = (vel[:, 0] < 0) & (speed >= cfg["min_ball_speed"]) & (speed <= cfg["max_ball_speed"])
        x, y = ball[:, 0], ball[:, 1]
        on_pitch = (x >= 0) & (x <= 105) & (np.abs(y) <= 34)
        in_box = (x <= rg.BOX_X) & (np.abs(y) <= rg.BOX_Y)
        pos = on_pitch & ~in_box & (x <= cfg["max_ball_x"])
        entry = rg._box_entry(ball, vel, cfg["box_entry_horizon_s"])
    history = np.arange(frames) >= cfg["history_frames"]
    return free & contact_before & opponent & live & low & back & pos & entry & history


def detect_release_cutoffs(flags: np.ndarray) -> List[int]:
    cutoffs: List[int] = []
    last = -10 ** 9
    for f in np.flatnonzero(np.asarray(flags, dtype=bool)):
        if f - last >= RELEASE["rearm_frames"]:
            cutoffs.append(int(f))
            last = int(f)
    return cutoffs


# --------------------------------------------------------------- episodes

def build_episode_k(d: rg.DenseSection, match: str, team: str, ctx: dict, f: int,
                    attacking_keepers: Sequence[str], k: int, tag: str) -> rg.Episode:
    """``rg.build_episode`` with a ``k``-frame velocity window (frames <= f only, except ``future_ok``)."""
    eid = f"{match}-{d.name}-{rg._short(team)}-{tag}{d.start + f}"
    block = f // (rg.BLOCK_SECONDS * FPS)
    ep = rg.Episode(eid, match, d.name, rg._short(team), int(f), int(block), "eligible")
    if not ctx["verified"]:
        ep.status = f"keeper_unverified:{ctx['reason']}"
        return ep
    keeper_index, sign = ctx["keeper_index"], ctx["sign"]
    if f < rg.HIST_FRAMES or not np.isfinite(d.xy[keeper_index, f - rg.HIST_FRAMES:f + 1, 0]).all():
        ep.status = "keeper_unverified:not_tracked_over_history"
        return ep
    ball = rg.to_goal_frame(d.ball[[f - k, f]].astype(np.float64), sign)
    if not np.isfinite(ball).all():
        ep.status = "ball_untracked"
        return ep
    vel = (ball[1] - ball[0]) / (k / FPS)
    keeper = rg.to_goal_frame(d.xy[keeper_index, [f - k, f]].astype(np.float64), sign)
    ep.ball_pos, ep.ball_vel = tuple(map(float, ball[1])), tuple(map(float, vel))
    ep.ball_z = float(d.ball_z[f])
    kp = keeper[1]
    tol = RELEASE["keeper_pitch_tolerance_m"]
    if not (-tol <= kp[0] <= 105 + tol and abs(kp[1]) <= 34 + tol):
        ep.status = "keeper_off_pitch"
        return ep
    if not (0.0 <= ep.ball_pos[0] <= 105.0 and abs(ep.ball_pos[1]) <= 34.0):
        ep.status = "ball_off_pitch"
        return ep
    ep.keeper_pos = (min(105.0, max(0.0, float(kp[0]))), min(34.0, max(-34.0, float(kp[1]))))
    ep.keeper_vel = tuple(map(float, (keeper[1] - keeper[0]) / (k / FPS)))
    masks = rg.keeper_view_masks(d, f, keeper_index, sign)
    frames = f + rg.HIST_OFFSETS
    best, defenders = None, []
    for p, (person, club) in enumerate(zip(d.persons, d.teams)):
        if p == keeper_index or not masks[:, p].any():
            continue
        hist = rg.to_goal_frame(d.xy[p, frames].astype(np.float64), sign)
        mask = masks[:, p] & np.isfinite(hist[:, 0])
        if not mask.any():
            continue
        position, gap, count = rg.memorized_position(np.nan_to_num(hist), mask)
        tti = rg.ball_path_reach(ep.ball_pos, ep.ball_vel, position, rg.ACTOR["v_max"], rg.ACTOR["reach_radius_m"],
                                 rg.ACTOR["horizon_s"], rg.ACTOR["grid_dt"])
        if club == team:
            defenders.append(tti)
            continue
        if person in attacking_keepers:
            continue
        ep.observed_opponents += 1
        key = (tti, float(np.hypot(*(position - np.asarray(ep.ball_pos)))), rg._short(person))
        if best is None or key < best[0]:
            best = (key, p, person, hist, mask, gap, count)
    if best is None:
        ep.status = "no_observed_opponent"
        return ep
    key, p, person, hist, mask, gap, count = best
    if not math.isfinite(key[0]):
        ep.status = "no_reachable_opponent"
        return ep
    ep.actor, ep.actor_index = rg._short(person), int(p)
    ep.actor_tti_s, ep.actor_distance_m = float(key[0]), float(key[1])
    ep.actor_gap_s, ep.actor_observations = float(gap), int(count)
    ep.intervening_defenders = int(sum(t < key[0] for t in defenders))
    ep.hist, ep.mask = hist, mask
    future = slice(f, f + rg.FUT_FRAMES + 1)
    ep.future_ok = bool(f + rg.FUT_FRAMES < d.frames
                        and np.isfinite(d.xy[p, future]).all()
                        and np.isfinite(d.ball[future]).all())
    return ep


def late_frame(d: rg.DenseSection, near_any: np.ndarray, f: int) -> Tuple[Optional[int], str]:
    """Evaluator bookkeeping: the paired later cutoff, or why the play has no later decision."""
    g = f + LATE["lag_frames"]
    if g >= d.frames:
        return None, "section_end"
    if near_any[f + 1:g + 1].any():
        return None, "resolved_before_late"
    if not (d.status[f + 1:g + 1] == 1).all():
        return None, "dead_before_late"
    return g, "late"


def first_contact_after(near_any: np.ndarray, f: int, limit: int) -> Optional[int]:
    hits = np.flatnonzero(near_any[f + 1:min(len(near_any), f + limit + 1)])
    return None if not len(hits) else int(f + 1 + hits[0])


def _item(d, ep: rg.Episode, ctx: dict, label: str) -> dict:
    item = {"episode": ep, "start": None, "factual": None, "label": label}
    if ep.status != "eligible":
        return item
    observed = rg.observed_involvement(d, ep, ctx)
    factual = {"observed": observed}
    if ep.future_ok:
        start = rg.episode_start(d, ep, ctx, "")
        item["start"] = start
        factual["replay"] = rg.factual_replay(start, observed["keeper_displacement"],
                                              observed["keeper_displacement_s"])
        factual["tti_baseline"] = rg.tti_baseline(start)
        factual["keeper_reach_s"] = rg.jnum(rg.ball_path_reach(
            start.ball_pos, start.ball_vel, start.keeper_pos, start.keeper_speed, gk.CONTACT_RADIUS,
            gk.HORIZON, 0.02))
    else:
        factual["replay"] = {"class": "not_representable", "time": None, "reason": "missing_future"}
        factual["tti_baseline"] = None
        factual["keeper_reach_s"] = None
    item["factual"] = factual
    return item


def release_items(sections: dict, sheet: dict, match: str, late: bool = True):
    """(release items, keeper-context verification) for one match; each item may carry a paired late item."""
    dense = rg.densify(sections)
    items, verification = [], {}
    k = RELEASE["velocity_frames"]
    for name in rg.SECTIONS:
        if name not in dense:
            continue
        d = dense[name]
        contexts = rg.team_contexts(d, sheet)
        verification[name] = {rg._short(t): {"verified": bool(c["verified"]), "reason": c.get("reason"),
                                             "defended_end_known": c.get("sign") is not None,
                                             "median_side_agrees": c.get("median_agrees")}
                              for t, c in sorted(contexts.items())}
        verification[name]["ball_z_finite_fraction"] = float(np.isfinite(d.ball_z).mean())
        near_any, nearest = contact_state(d)
        for team, ctx in contexts.items():
            sign = ctx["sign"]
            if sign is None:
                continue
            attacking = [p for t, ks in sheet["keepers"].items() if t != team for p in ks]
            v2_cutoffs = np.asarray(rg.detect_cutoffs(rg.approach_flags(d, sign)), dtype=np.int64)
            for f in detect_release_cutoffs(release_flags(d, sign, team, near_any, nearest)):
                ep = build_episode_k(d, match, team, ctx, f, attacking, k, "R")
                ep.origin = "attacking"
                label = f"{match}|{name}|{ep.block:02d}"
                item = _item(d, ep, ctx, label)
                touch = first_contact_after(near_any, f, rg.FUT_FRAMES)
                later = v2_cutoffs[(v2_cutoffs >= f) & (v2_cutoffs <= (touch if touch is not None else f + rg.FUT_FRAMES))]
                item["evaluator"] = {
                    "passer_index": int(nearest[f - RELEASE["free_frames"]]),
                    "first_contact_s": None if touch is None else (touch - f) / FPS,
                    "v2_cutoff_lag_s": None if not len(later) else float(later[0] - f) / FPS,
                }
                if late:
                    g, why = late_frame(d, near_any, f)
                    item["late_status"] = why
                    item["late"] = None
                    if g is not None:
                        lep = build_episode_k(d, match, team, ctx, g, attacking, k, "L")
                        lep.origin = "attacking"
                        item["late"] = _item(d, lep, ctx, label)
                items.append(item)
    items.sort(key=lambda it: (it["episode"].section, it["episode"].frame, it["episode"].team))
    return items, verification


# ------------------------------------------------------------- evaluation

def action_menu_fast(ball_pos, ball_vel, keeper_pos, keeper_speed: float) -> Dict[str, Tuple[float, float]]:
    """Diagnostic menu: the v2 directions at full keeper speed during the first interval."""
    step_speed = keeper_speed
    velocities = {"hold": (0.0, 0.0), "forward": (step_speed, 0.0), "retreat": (-step_speed, 0.0)}
    target = rg.intercept_target(ball_pos, ball_vel, keeper_pos, keeper_speed)
    if target is None:
        velocities["intercept"] = (0.0, 0.0)
    else:
        dx, dy = target[0] - keeper_pos[0], target[1] - keeper_pos[1]
        dist = math.hypot(dx, dy)
        speed = min(step_speed, dist / rg.T1) if dist else 0.0
        velocities["intercept"] = (dx / dist * speed, dy / dist * speed) if dist else (0.0, 0.0)
    return {a: v for a, v in ((a, velocities[a]) for a in rg.MENU)
            if gk._inside((keeper_pos[0] + v[0] * rg.T1, keeper_pos[1] + v[1] * rg.T1))}


def divergence(table: dict) -> dict:
    """How often the feasible actions disagree on the outcome class (draw level)."""
    actions = [a for a in rg.MENU if a in table]
    n = len(table[actions[0]])
    kinds = [{table[a][j][0] for a in actions} for j in range(n)]
    scores = [{rg.score(table[a][j][0]) for a in actions} for j in range(n)]
    return {"draws_class_differs": int(sum(len(s) > 1 for s in kinds)),
            "draws_score_differs": int(sum(len(s) > 1 for s in scores)), "draws": int(n)}


def evaluate_release_scene(start: rg.Start, *, stress: bool, sentinel: bool, fast: bool,
                           n_draws: int = rg.EVAL_DRAWS) -> dict:
    """v2 scene evaluation (CV planner, oracle path, TTB inputs, truth) plus the fast-menu diagnostic."""
    record = rg.evaluate_scene(start, None, {"primary": np.asarray(start.mask, bool)}, stress=stress,
                               sentinel=sentinel, oracle=True, n_draws=n_draws)
    record["divergence"] = {"nominal": divergence(record["truth"]["nominal"])}
    if fast:
        import time
        t0 = time.perf_counter()
        velocities = action_menu_fast(start.ball_pos, start.ball_vel, start.keeper_pos, start.keeper_speed)
        draws = rg.eval_draws(start, n_draws)
        table = rg.truth_outcomes(start, velocities, gk.NOMINAL_ATTACKER, rg.PRIMARY_DT, draws)
        record["truth"]["fast"] = {a: [[kind, t] for kind, t in rows] for a, rows in table.items()}
        record["fast_velocities"] = {a: [float(v[0]), float(v[1])] for a, v in velocities.items()}
        record["divergence"]["fast"] = divergence(record["truth"]["fast"])
        record["seconds"]["fast"] = round(time.perf_counter() - t0, 3)
        record["seconds"]["total"] = round(record["seconds"]["total"] + record["seconds"]["fast"], 3)
    return record
