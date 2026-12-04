"""Real-geometry goalkeeper decision episodes (v2, exploratory).

Everything is in metres and seconds. Native DFL tracking is 25 Hz with a
centre-origin frame (X along the pitch length in [-52.5, 52.5], Y in
[-34, 34], ball height Z in metres). Each defending team gets a proper
rotation into the ``goalkeeper_counterfactual`` frame: the defended goal line
is x=0, the pitch spans x in [0, 105] and y in [-34, 34]:

    x = 52.5 + s * X,  y = s * Y,  s = +1 if the team defends X=-52.5 else -1.

The defended end of each half is read from the verified keeper's position on
the first tracked frame of that half (a pre-episode prefix); the half median is
recorded only as a verification.

Observer contract (declared, idealized where labelled):
* ball state: full tracking position/height/status up to the cutoff frame
  (idealized, labelled ``full_ball_state``);
* keeper state: the verified keeper's own tracked position (``full_keeper_state``);
* other players: a synthetic keeper-centred view. At each 5 Hz history point the
  keeper looks at the ball (bearing keeper->ball at that time) with a fixed
  field of view and range and no occlusion (``player_centric_visibility``).
  Players outside the view are not delivered; the observer remembers the last
  delivered positions. This visibility is synthetic and claims are scoped to it.

No quantity after the cutoff frame enters the detector, the actor choice, the
masked inputs or the deployable actions. Realized futures are used only on the
evaluator side (attacker path, competing-player censoring, factual replay).
"""

from __future__ import annotations

import hashlib
import json
import math
import time
import xml.etree.ElementTree as ET
from array import array
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .goalkeeper_counterfactual import Config, Draws, Outcome, Sample, evaluate
from . import goalkeeper_tracking_pilot as gk
from .player_centric_visibility import visible_players

FPS = 25
SECTIONS = ("firstHalf", "secondHalf")
HALF_LENGTH = 52.5
BOX_X, BOX_Y = 16.5, 20.16
GOAL_Y = 3.66
HIST_FRAMES = gk.HIST_FRAMES          # 150 frames = 6 s
OBS_STRIDE = gk.OBS_STRIDE            # 5 frames = 0.2 s
HIST_POINTS = gk.HIST_POINTS          # 31
FUT_FRAMES = gk.FUT_FRAMES            # 100 frames = 4 s
BLOCK_SECONDS = 120


# ------------------------------------------------------------------ parsing

def parse_positions(path) -> Dict[str, dict]:
    """Stream a DFL positions XML keeping ball X/Y/Z/status and club players X/Y."""
    sections: Dict[str, dict] = {}
    current = None
    for event, element in ET.iterparse(str(path), events=("start", "end")):
        tag = element.tag.rsplit("}", 1)[-1]
        if event == "start" and tag == "FrameSet":
            team = element.attrib.get("TeamId", "")
            current = {"section": element.attrib.get("GameSection", ""), "team": team,
                       "person": element.attrib.get("PersonId", ""),
                       "n": array("i"), "x": array("f"), "y": array("f"), "z": array("f"),
                       "status": array("b"), "ball": team.upper() == "BALL"}
        elif event == "end" and tag == "Frame":
            if current is not None:
                a = element.attrib
                current["n"].append(int(a["N"]))
                current["x"].append(float(a["X"]))
                current["y"].append(float(a["Y"]))
                if "BallStatus" in a:
                    current["ball"] = True
                    current["status"].append(int(a["BallStatus"]))
                    current["z"].append(float(a.get("Z", "nan")))
            element.clear()
        elif event == "end" and tag == "FrameSet":
            if current is not None and current["section"] in SECTIONS and len(current["n"]):
                sec = sections.setdefault(current["section"], {"players": []})
                n = np.frombuffer(current["n"], dtype=np.int32).copy()
                order = np.argsort(n, kind="stable")
                n = n[order]
                if np.any(np.diff(n) <= 0):
                    raise ValueError(f"duplicate frame numbers in {current['person']}")
                xy = np.column_stack((np.frombuffer(current["x"], dtype=np.float32),
                                      np.frombuffer(current["y"], dtype=np.float32)))[order]
                if current["ball"]:
                    z = np.frombuffer(current["z"], dtype=np.float32)[order]
                    st = np.frombuffer(current["status"], dtype=np.int8)[order]
                    sec["ball_n"], sec["ball_xy"], sec["ball_z"], sec["ball_status"] = n, xy, z.copy(), st.copy()
                elif current["team"].startswith("DFL-CLU"):
                    sec["players"].append((current["person"], current["team"], n, xy))
            current = None
            element.clear()
    for name, sec in sections.items():
        if "ball_n" not in sec:
            raise ValueError(f"section {name} has no ball frames")
    return sections


def save_cache(sections: Dict[str, dict], path) -> None:
    arrays = {}
    for name, sec in sections.items():
        for key in ("ball_n", "ball_xy", "ball_z", "ball_status"):
            arrays[f"{name}__{key}"] = sec[key]
        players = sec["players"]
        arrays[f"{name}__person"] = np.array([p[0] for p in players])
        arrays[f"{name}__team"] = np.array([p[1] for p in players])
        arrays[f"{name}__offsets"] = np.cumsum([0] + [len(p[2]) for p in players]).astype(np.int64)
        arrays[f"{name}__n"] = np.concatenate([p[2] for p in players]).astype(np.int32)
        arrays[f"{name}__xy"] = np.concatenate([p[3] for p in players]).astype(np.float32)
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)


def load_cache(path) -> Dict[str, dict]:
    data = np.load(path, allow_pickle=False)
    sections: Dict[str, dict] = {}
    for name in SECTIONS:
        if f"{name}__ball_n" not in data.files:
            continue
        offsets = data[f"{name}__offsets"]
        n_all, xy_all = data[f"{name}__n"], data[f"{name}__xy"]
        players = [(str(p), str(t), n_all[offsets[k]:offsets[k + 1]], xy_all[offsets[k]:offsets[k + 1]])
                   for k, (p, t) in enumerate(zip(data[f"{name}__person"], data[f"{name}__team"]))]
        sections[name] = {"ball_n": data[f"{name}__ball_n"], "ball_xy": data[f"{name}__ball_xy"],
                          "ball_z": data[f"{name}__ball_z"], "ball_status": data[f"{name}__ball_status"],
                          "players": players}
    return sections


def parse_team_sheet(path) -> dict:
    """Team and player roster from a DFL matchinformation XML.

    Only Team and Player attributes are read; match-level attributes such as
    the provider result are never accessed.
    """
    teams: Dict[str, dict] = {}
    for _, element in ET.iterparse(str(path), events=("end",)):
        tag = element.tag.rsplit("}", 1)[-1]
        if tag == "Team":
            players = {}
            for player in element.iter():
                if player.tag.rsplit("}", 1)[-1] != "Player":
                    continue
                a = player.attrib
                players[a["PersonId"]] = {"shirt": a.get("ShirtNumber"),
                                          "starting": a.get("Starting") == "true",
                                          "position": a.get("PlayingPosition")}
            teams[element.attrib["TeamId"]] = {"role": element.attrib.get("Role"), "players": players}
    keepers = {team: sorted(p for p, info in t["players"].items() if info["position"] == "TW")
               for team, t in teams.items()}
    return {"teams": teams, "keepers": keepers}


# ------------------------------------------------------------- dense sections

@dataclass
class DenseSection:
    name: str
    start: int                      # first ball frame number
    ball: np.ndarray                # [F, 2] DFL X/Y
    ball_z: np.ndarray              # [F]
    status: np.ndarray              # [F] int8, 1 = live; -1 = no ball frame
    persons: List[str]
    teams: List[str]
    xy: np.ndarray                  # [P, F, 2], NaN when not tracked

    @property
    def frames(self) -> int:
        return len(self.status)


def densify(sections: Dict[str, dict]) -> Dict[str, DenseSection]:
    out = {}
    for name, sec in sections.items():
        n = sec["ball_n"].astype(np.int64)
        start, stop = int(n[0]), int(n[-1]) + 1
        count = stop - start
        ball = np.full((count, 2), np.nan, np.float32)
        z = np.full(count, np.nan, np.float32)
        status = np.full(count, -1, np.int8)
        ball[n - start], z[n - start], status[n - start] = sec["ball_xy"], sec["ball_z"], sec["ball_status"]
        persons, teams, xy = [], [], np.full((len(sec["players"]), count, 2), np.nan, np.float32)
        for k, (person, team, pn, pxy) in enumerate(sec["players"]):
            pn = pn.astype(np.int64) - start
            ok = (pn >= 0) & (pn < count)
            xy[k, pn[ok]] = pxy[ok]
            persons.append(person)
            teams.append(team)
        out[name] = DenseSection(name, start, ball, z, status, persons, teams, xy)
    return out


def data_audit(sections: Dict[str, dict], sheet: dict) -> dict:
    """Units, clock continuity, keeper identity/substitution and defended ends."""
    dense = densify(sections)
    report = {"sections": {}}
    for name, d in dense.items():
        raw_n = sections[name]["ball_n"]
        z = d.ball_z[np.isfinite(d.ball_z)]
        live = d.status == 1
        info = {
            "frames": int(d.frames), "first_frame": int(d.start),
            "ball_frame_gaps": int(np.sum(np.diff(raw_n) != 1)),
            "ball_x_range": [float(np.nanmin(d.ball[:, 0])), float(np.nanmax(d.ball[:, 0]))],
            "ball_y_range": [float(np.nanmin(d.ball[:, 1])), float(np.nanmax(d.ball[:, 1]))],
            "ball_z_quantiles": [float(q) for q in np.quantile(z, [0.01, 0.1, 0.5, 0.9, 0.99])] if len(z) else None,
            "ball_z_missing": int(np.sum(~np.isfinite(d.ball_z))),
            "live_fraction": float(live.mean()),
            "keepers": {},
        }
        for team, keepers in sheet["keepers"].items():
            rows = []
            for k, (person, t) in enumerate(zip(d.persons, d.teams)):
                if t != team:
                    continue
                tracked = np.isfinite(d.xy[k, :, 0])
                if person in keepers or not tracked.any():
                    pass
                rows.append((person, tracked))
            kinfo = []
            for person in keepers:
                if person not in d.persons:
                    kinfo.append({"person_hash": _short(person), "tracked_frames": 0})
                    continue
                k = d.persons.index(person)
                tracked = np.isfinite(d.xy[k, :, 0])
                first = int(np.argmax(tracked)) if tracked.any() else None
                kinfo.append({"person_hash": _short(person), "tracked_frames": int(tracked.sum()),
                              "first_tracked": first,
                              "last_tracked": int(len(tracked) - 1 - np.argmax(tracked[::-1])) if tracked.any() else None,
                              "first_x": float(d.xy[k, first, 0]) if first is not None else None,
                              "median_x": float(np.nanmedian(d.xy[k, :, 0])) if tracked.any() else None})
            # Players never coded TW who spend most tracked time within 8 m of a goal line.
            suspects = 0
            for person, tracked in rows:
                if person in keepers or tracked.sum() < FPS * 60:
                    continue
                k = d.persons.index(person)
                near = np.abs(np.abs(d.xy[k, tracked, 0]) - HALF_LENGTH) < 8.0
                if near.mean() > 0.8:
                    suspects += 1
            info["keepers"][_short(team)] = {"coded_keepers": kinfo, "uncoded_goal_line_players": suspects}
        report["sections"][name] = info
    return report


def _short(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:10]


# --------------------------------------------------------------- detector

# Frozen before any held access. Chosen a priori and checked on fit/dev with
# policy-agnostic counts only (no outcome, touch or policy information).
DETECTOR = {
    "history_frames": HIST_FRAMES,          # 6 s of section history before the cutoff
    "live_frames": 25,                      # ball status live over the last 1 s
    "low_ball_z_m": 1.0, "low_frames": 10,  # ball height <= 1 m over the last 0.4 s
    "velocity_frames": 5,                   # backward-only 0.2 s finite difference
    "min_ball_speed": 4.0, "max_ball_speed": 40.0,
    "max_ball_x": 40.0,                     # within 40 m of the defended goal line
    "box_entry_horizon_s": 2.0,             # constant-velocity path enters the box within 2 s
    "free_ball_radius_m": 1.0, "free_ball_frames": 6,  # nobody within 1 m over the velocity window
    "rearm_false_frames": 25, "rearm_gap_frames": 100,
    "keeper_pitch_tolerance_m": 0.5,
}
OBSERVER = {
    "ball_state": "full_ball_state (idealized, tracking ball position/height/status up to the cutoff)",
    "keeper_state": "full_keeper_state (idealized, keeper's own tracked position)",
    "players": "synthetic keeper view: heading = bearing keeper->ball at each 5 Hz history point",
    "fov_deg": 120.0, "range_m": 60.0, "occlusion": False, "memory": "last delivered position",
}
ACTOR = {"v_max": 7.0, "reach_radius_m": gk.CONTACT_RADIUS, "grid_dt": 0.04, "horizon_s": 4.0,
         "max_extrapolation_s": 1.0, "ties": "time-to-intercept, then cutoff distance, then person hash"}
KEEPER_SPEED = 6.5


def to_goal_frame(xy: np.ndarray, sign: float) -> np.ndarray:
    out = np.empty_like(xy, dtype=np.float64)
    out[..., 0] = HALF_LENGTH + sign * xy[..., 0]
    out[..., 1] = sign * xy[..., 1]
    return out


def _window_all(flag: np.ndarray, width: int) -> np.ndarray:
    """out[f] = all(flag[f-width+1 .. f]); False when the window starts before frame 0."""
    flag = np.asarray(flag, dtype=bool)
    csum = np.concatenate(([0], np.cumsum(~flag)))
    out = np.zeros(len(flag), dtype=bool)
    if len(flag) >= width:
        out[width - 1:] = (csum[width:] - csum[:-width]) == 0
    return out


def team_contexts(d: DenseSection, sheet: dict) -> Dict[str, dict]:
    """Defended end and verified keeper index for each club in one section."""
    contexts = {}
    for team, keepers in sheet["keepers"].items():
        info = {"team": team, "keeper_index": None, "sign": None, "verified": False, "reason": None}
        present = [p for p in keepers if p in d.persons]
        if len(keepers) != 1 or len(present) != 1:
            info["reason"] = "coded_keeper_count"
        else:
            k = d.persons.index(present[0])
            tracked = np.isfinite(d.xy[k, :, 0])
            if not tracked[0]:
                info["reason"] = "keeper_untracked_at_section_start"
            else:
                sign = 1.0 if d.xy[k, 0, 0] < 0 else -1.0
                median_sign = 1.0 if np.nanmedian(d.xy[k, :, 0]) < 0 else -1.0
                info.update(keeper_index=k, sign=sign, verified=True,
                            median_agrees=bool(sign == median_sign))
        contexts[team] = info
    return contexts


def approach_flags(d: DenseSection, sign: float) -> np.ndarray:
    """Causal per-frame approach condition for the team defending the goal at x=0."""
    cfg = DETECTOR
    ball = to_goal_frame(d.ball.astype(np.float64), sign)
    k = cfg["velocity_frames"]
    vel = np.full_like(ball, np.nan)
    vel[k:] = (ball[k:] - ball[:-k]) / (k / FPS)
    speed = np.hypot(vel[:, 0], vel[:, 1])
    live = _window_all(d.status == 1, cfg["live_frames"])
    with np.errstate(invalid="ignore"):
        low = _window_all(d.ball_z <= cfg["low_ball_z_m"], cfg["low_frames"])
        back = (vel[:, 0] < 0) & (speed >= cfg["min_ball_speed"]) & (speed <= cfg["max_ball_speed"])
        x, y = ball[:, 0], ball[:, 1]
        on_pitch = (x >= 0) & (x <= 105) & (np.abs(y) <= 34)
        in_box = (x <= BOX_X) & (np.abs(y) <= BOX_Y)
        pos = on_pitch & ~in_box & (x <= cfg["max_ball_x"])
        entry = _box_entry(ball, vel, cfg["box_entry_horizon_s"])
        delta = d.xy.astype(np.float64) - d.ball[None].astype(np.float64)
        dist = np.hypot(delta[..., 0], delta[..., 1])
        near = np.any(dist <= cfg["free_ball_radius_m"], axis=0)
    free = _window_all(~near, cfg["free_ball_frames"])
    history = np.arange(d.frames) >= cfg["history_frames"]
    return live & low & back & pos & entry & free & history


def _box_entry(ball: np.ndarray, vel: np.ndarray, horizon: float) -> np.ndarray:
    """Whether the constant-velocity path is inside the box for some t in [0, horizon]."""
    lo = np.zeros(len(ball))
    hi = np.full(len(ball), horizon)
    with np.errstate(divide="ignore", invalid="ignore"):
        for axis, lower, upper in ((0, 0.0, BOX_X), (1, -BOX_Y, BOX_Y)):
            p, v = ball[:, axis], vel[:, axis]
            a, b = (lower - p) / v, (upper - p) / v
            moving = v != 0
            lo = np.where(moving, np.maximum(lo, np.minimum(a, b)), lo)
            hi = np.where(moving, np.minimum(hi, np.maximum(a, b)), hi)
            static_bad = (~moving) & ((p < lower) | (p > upper))
            hi = np.where(static_bad, -1.0, hi)
    out = lo <= hi
    out[~np.isfinite(vel).all(axis=1)] = False
    return out


def detect_cutoffs(flags: np.ndarray) -> List[int]:
    """Streaming re-arm: first approach frame after >=1 s false and >=4 s since the last cutoff."""
    cutoffs: List[int] = []
    armed, last, false_run = True, -10 ** 9, 10 ** 9
    for f, on in enumerate(np.asarray(flags, dtype=bool)):
        if on:
            if armed:
                cutoffs.append(f)
                armed, last = False, f
            false_run = 0
        else:
            false_run += 1
            if (not armed and false_run >= DETECTOR["rearm_false_frames"]
                    and f - last >= DETECTOR["rearm_gap_frames"]):
                armed = True
    return cutoffs


# --------------------------------------------------------------- observer

HIST_OFFSETS = np.arange(-HIST_FRAMES, 1, OBS_STRIDE)


def keeper_view_masks(d: DenseSection, f: int, keeper: int, sign: float) -> np.ndarray:
    """[HIST_POINTS, P] delivered mask from the keeper's synthetic ball-centred view."""
    frames = f + HIST_OFFSETS
    masks = np.zeros((len(frames), len(d.persons)), dtype=bool)
    for h, frame in enumerate(frames):
        xy = to_goal_frame(d.xy[:, frame].astype(np.float64), sign)
        tracked = np.isfinite(xy[:, 0])
        ball = to_goal_frame(d.ball[frame].astype(np.float64), sign)
        if not tracked[keeper] or not np.isfinite(ball).all():
            continue
        heading = math.atan2(ball[1] - xy[keeper, 1], ball[0] - xy[keeper, 0])
        filled = np.where(tracked[:, None], xy, 0.0)
        masks[h] = visible_players(filled, tracked, keeper, heading,
                                   OBSERVER["fov_deg"], OBSERVER["range_m"])
    return masks


def ball_path_reach(ball0, vel, start, speed, radius, horizon, grid_dt) -> float:
    times = np.arange(0.0, horizon + 1e-9, grid_dt)
    path = np.asarray(ball0, float) + np.outer(times, vel)
    on_pitch = (path[:, 0] >= 0) & (path[:, 0] <= 105) & (np.abs(path[:, 1]) <= 34)
    ok = (np.hypot(*(path - np.asarray(start, float)).T) - radius <= speed * times) & on_pitch
    return float(times[int(np.argmax(ok))]) if ok.any() else math.inf


def memorized_position(hist: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, float, int]:
    j, gap, velocity = gk.observed_kinematics(hist, mask)
    return hist[j] + velocity * min(gap, ACTOR["max_extrapolation_s"]), gap, int(mask.sum())


@dataclass
class Episode:
    episode_id: str
    match: str
    section: str
    team: str
    frame: int
    block: int
    status: str
    ball_pos: Tuple[float, float] = (0.0, 0.0)
    ball_vel: Tuple[float, float] = (0.0, 0.0)
    ball_z: float = 0.0
    keeper_pos: Tuple[float, float] = (0.0, 0.0)
    keeper_vel: Tuple[float, float] = (0.0, 0.0)
    actor: str = ""
    actor_index: int = -1
    actor_gap_s: float = math.nan
    actor_observations: int = 0
    actor_tti_s: float = math.nan
    actor_distance_m: float = math.nan
    observed_opponents: int = 0
    intervening_defenders: int = 0
    origin: str = "unknown"
    hist: Optional[np.ndarray] = None        # [31, 2] actor positions (goal frame), NaN if untracked
    mask: Optional[np.ndarray] = None        # [31] delivered by the synthetic keeper view
    future_ok: bool = False

    def descriptor(self) -> dict:
        out = {k: v for k, v in asdict(self).items() if k not in ("hist", "mask")}
        out["mask"] = self.mask.astype(int).tolist() if self.mask is not None else None
        return out


def build_episode(d: DenseSection, match: str, team: str, ctx: dict, f: int,
                  attacking_keepers: Sequence[str]) -> Episode:
    """Everything here uses frames <= f only, except ``future_ok`` (evaluator bookkeeping)."""
    eid = f"{match}-{d.name}-{_short(team)}-{d.start + f}"
    block = f // (BLOCK_SECONDS * FPS)
    ep = Episode(eid, match, d.name, _short(team), int(f), int(block), "eligible")
    if not ctx["verified"]:
        ep.status = f"keeper_unverified:{ctx['reason']}"
        return ep
    k, sign = ctx["keeper_index"], ctx["sign"]
    keeper_hist = d.xy[k, f - HIST_FRAMES:f + 1, 0]
    if not np.isfinite(keeper_hist).all():
        ep.status = "keeper_unverified:not_tracked_over_history"
        return ep
    ball = to_goal_frame(d.ball[[f - DETECTOR["velocity_frames"], f]].astype(np.float64), sign)
    vel = (ball[1] - ball[0]) / (DETECTOR["velocity_frames"] / FPS)
    keeper = to_goal_frame(d.xy[k, [f - DETECTOR["velocity_frames"], f]].astype(np.float64), sign)
    ep.ball_pos, ep.ball_vel = tuple(map(float, ball[1])), tuple(map(float, vel))
    ep.ball_z = float(d.ball_z[f])
    kp = keeper[1]
    tol = DETECTOR["keeper_pitch_tolerance_m"]
    if not (-tol <= kp[0] <= 105 + tol and abs(kp[1]) <= 34 + tol):
        ep.status = "keeper_off_pitch"
        return ep
    ep.keeper_pos = (min(105.0, max(0.0, float(kp[0]))), min(34.0, max(-34.0, float(kp[1]))))
    ep.keeper_vel = tuple(map(float, (keeper[1] - keeper[0]) / (DETECTOR["velocity_frames"] / FPS)))
    ep.origin = _origin(d, f, team)
    masks = keeper_view_masks(d, f, k, sign)
    frames = f + HIST_OFFSETS
    best, defenders = None, []
    for p, (person, club) in enumerate(zip(d.persons, d.teams)):
        if p == k or not masks[:, p].any():
            continue
        hist = to_goal_frame(d.xy[p, frames].astype(np.float64), sign)
        mask = masks[:, p] & np.isfinite(hist[:, 0])
        if not mask.any():
            continue
        position, gap, count = memorized_position(np.nan_to_num(hist), mask)
        tti = ball_path_reach(ep.ball_pos, ep.ball_vel, position, ACTOR["v_max"], ACTOR["reach_radius_m"],
                              ACTOR["horizon_s"], ACTOR["grid_dt"])
        if club == team:
            defenders.append(tti)
            continue
        if person in attacking_keepers:
            continue
        ep.observed_opponents += 1
        key = (tti, float(np.hypot(*(position - np.asarray(ep.ball_pos)))), _short(person))
        if best is None or key < best[0]:
            best = (key, p, person, hist, mask, gap, count)
    if best is None:
        ep.status = "no_observed_opponent"
        return ep
    key, p, person, hist, mask, gap, count = best
    if not math.isfinite(key[0]):
        ep.status = "no_reachable_opponent"
        return ep
    ep.actor, ep.actor_index = _short(person), int(p)
    ep.actor_tti_s, ep.actor_distance_m = float(key[0]), float(key[1])
    ep.actor_gap_s, ep.actor_observations = float(gap), int(count)
    ep.intervening_defenders = int(sum(t < key[0] for t in defenders))
    ep.hist, ep.mask = hist, mask
    future = slice(f, f + FUT_FRAMES + 1)
    ep.future_ok = bool(f + FUT_FRAMES < d.frames
                        and np.isfinite(d.xy[p, future]).all()
                        and np.isfinite(d.ball[future]).all())
    return ep


def _origin(d: DenseSection, f: int, team: str) -> str:
    """Team of the last player within 1 m of the ball in the 2 s before the velocity window."""
    lo = max(0, f - 2 * FPS)
    hi = f - DETECTOR["free_ball_frames"] + 1
    if hi <= lo:
        return "unknown"
    delta = d.xy[:, lo:hi].astype(np.float64) - d.ball[None, lo:hi].astype(np.float64)
    with np.errstate(invalid="ignore"):
        dist = np.hypot(delta[..., 0], delta[..., 1])
        near = dist <= DETECTOR["free_ball_radius_m"]
    frames = np.flatnonzero(near.any(axis=0))
    if not len(frames):
        return "unknown"
    last = frames[-1]
    players = np.flatnonzero(near[:, last])
    nearest = players[int(np.argmin(dist[players, last]))]
    return "defending" if d.teams[nearest] == team else "attacking"


def detect_episodes(d: DenseSection, match: str, sheet: dict) -> List[Episode]:
    contexts = team_contexts(d, sheet)
    episodes = []
    for team, ctx in contexts.items():
        attacking = [p for t, ks in sheet["keepers"].items() if t != team for p in ks]
        sign = ctx["sign"]
        if sign is None:
            # Without a verified end the approach direction is unknown; count frames only.
            continue
        for f in detect_cutoffs(approach_flags(d, sign)):
            episodes.append(build_episode(d, match, team, ctx, f, attacking))
    episodes.sort(key=lambda e: (e.frame, e.team))
    return episodes


# ------------------------------------------------------------- simulation

from .goalkeeper_counterfactual import Ball, Player, State, sample_draws  # noqa: E402

T1 = 0.5
MENU = ("hold", "forward", "retreat", "intercept")
PRIMARY_DT = 0.00125
SENTINEL_DT = 0.000625
PLANNER_DT = 0.02
PLANNER_CHECK_DT = 0.01
CENSOR_RADIUS = 1.0
CENSOR_GRID_DT = 0.01
INTERCEPT_GRID_DT = 0.02


@dataclass
class Start:
    """Cutoff state of one scene (goal frame, metres and seconds).

    Planner side: ball_pos, ball_vel, keeper_pos, keeper_speed, hist[mask].
    Evaluator side only: future (true 25 Hz attacker path), true_speed,
    others/other_labels (real competing players for censoring).
    """
    sid: str
    ball_pos: Tuple[float, float]
    ball_vel: Tuple[float, float]
    keeper_pos: Tuple[float, float]
    keeper_speed: float
    hist: np.ndarray
    mask: np.ndarray
    future: np.ndarray
    true_speed: float
    others: Optional[np.ndarray] = None
    other_labels: Tuple[str, ...] = ()

    @property
    def pursuit_true(self) -> float:
        return min(12.0, max(self.true_speed, gk.PURSUIT_SPEED_FLOOR))

    def true_path(self) -> gk.Path2D:
        return gk.Path2D(self.future, 1.0 / FPS)


def simulate_branch(ball_pos, ball_vel, keeper_pos, keeper_speed: float, path: gk.Path2D,
                    pursuit_speed: float, model: gk.AttackerModel, config: Config,
                    first_velocity: Tuple[float, float], draws: Draws = Draws()) -> Tuple[Sample, ...]:
    """``gk.simulate_run`` with a general first-interval keeper velocity.

    During the first interval the keeper moves at ``first_velocity`` (m/s);
    afterwards it pursues the ball exactly as in v1. With velocities
    (d * min(speed, 2, 1/T1), 0) for d in (0, 1, -1) this reproduces v1 hold,
    forward and retreat sample-for-sample.
    """
    if not (gk._inside(ball_pos) and gk._inside(keeper_pos) and gk._inside(path.at(0.0))):
        raise ValueError("ball, keeper and attacker must start on the pitch")
    if not 0.0 <= keeper_speed <= 12.0:
        raise ValueError("keeper speed must be between 0 and 12 m/s")
    for name in ("first_interval", "horizon", "dt"):
        if not getattr(config, name) > 0:
            raise ValueError(f"invalid {name}")
    fvx, fvy = float(first_velocity[0]), float(first_velocity[1])
    end = (keeper_pos[0] + fvx * config.first_interval, keeper_pos[1] + fvy * config.first_interval)
    if not gk._inside(end):
        raise ValueError("first-interval action would leave the pitch")
    vx = float(ball_vel[0]) + float(draws.ball_velocity[0])
    vy = float(ball_vel[1]) + float(draws.ball_velocity[1])
    if math.hypot(vx, vy) > 50 + 1e-9:
        raise ValueError("ball speed exceeds 50 m/s")
    pursuit = min(12.0, max(0.0, pursuit_speed + draws.attacker_speed))
    bx, by = float(ball_pos[0]), float(ball_pos[1])
    ax, ay = path.at(0.0)
    kx, ky = float(keeper_pos[0]), float(keeper_pos[1])
    triggered = False
    radius2 = model.reaction_radius * model.reaction_radius
    time = 0.0
    samples = [Sample(time, (bx, by), (ax, ay), (kx, ky))]
    while time < config.horizon:
        if len(samples) > 200_000:
            raise ValueError("simulation exceeds the 200000-step limit")
        boundary = config.first_interval if time < config.first_interval else config.horizon
        step = min(config.dt, boundary - time, config.horizon - time)
        if step <= 0 or time + step == time:
            raise ValueError("dt is too small to advance simulation time")
        if not triggered and (bx - ax) ** 2 + (by - ay) ** 2 <= radius2:
            triggered = True
        if triggered:
            tx, ty = bx, by
            awx, awy = ax - kx, ay - ky
            distance = math.hypot(awx, awy)
            if distance:
                tx += model.avoidance * awx / distance
                ty += model.avoidance * awy / distance
            nax, nay = gk._advance(ax, ay, tx, ty, pursuit, step)
        else:
            nax, nay = path.at(time + step)
        if time < config.first_interval:
            elapsed = min(time + step, config.first_interval)
            x = keeper_pos[0] + fvx * elapsed
            y = keeper_pos[1] + fvy * elapsed if fvy else ky
            nkx, nky = min(105.0, max(0.0, x)), min(34.0, max(-34.0, y))
        else:
            nkx, nky = gk._advance(kx, ky, bx, by, keeper_speed, step)
        bx, by = bx + vx * step, by + vy * step
        ax, ay, kx, ky = nax, nay, nkx, nky
        time = min(boundary, time + step)
        samples.append(Sample(time, (bx, by), (ax, ay), (kx, ky)))
    return tuple(samples)


def intercept_target(ball_pos, ball_vel, keeper_pos, keeper_speed: float) -> Optional[Tuple[float, float]]:
    """Earliest keeper-reachable point inside the box on the pre-cutoff constant-velocity ball path."""
    times = np.arange(0.0, gk.HORIZON + 1e-9, INTERCEPT_GRID_DT)
    path = np.asarray(ball_pos, float) + np.outer(times, ball_vel)
    in_box = (path[:, 0] >= 0) & (path[:, 0] <= BOX_X) & (np.abs(path[:, 1]) <= BOX_Y)
    reach = np.hypot(*(path - np.asarray(keeper_pos, float)).T) - gk.CONTACT_RADIUS <= keeper_speed * times
    ok = in_box & reach
    if not ok.any():
        return None
    k = int(np.argmax(ok))
    return float(path[k, 0]), float(path[k, 1])


def action_menu(ball_pos, ball_vel, keeper_pos, keeper_speed: float) -> Tuple[Dict[str, Tuple[float, float]], dict]:
    """Feasible first-interval velocities in MENU order plus bookkeeping.

    Every action is capped at min(keeper speed, 2 m/s, 1 m / T1) and must end
    on the pitch. Intercept: step toward ``intercept_target``; it falls back to
    hold when no reachable in-box point exists.
    """
    step_speed = min(keeper_speed, 2.0, 1.0 / T1)
    velocities = {"hold": (0.0 * step_speed, 0.0), "forward": (1.0 * step_speed, 0.0),
                  "retreat": (-1.0 * step_speed, 0.0)}
    target = intercept_target(ball_pos, ball_vel, keeper_pos, keeper_speed)
    info = {"intercept_fallback": target is None, "intercept_target": target}
    if target is None:
        velocities["intercept"] = (0.0, 0.0)
    else:
        dx, dy = target[0] - keeper_pos[0], target[1] - keeper_pos[1]
        dist = math.hypot(dx, dy)
        if dist == 0:
            velocities["intercept"] = (0.0, 0.0)
        else:
            speed = min(step_speed, dist / T1)
            velocities["intercept"] = (dx / dist * speed, dy / dist * speed)
    feasible = {}
    for action in MENU:
        v = velocities[action]
        if gk._inside((keeper_pos[0] + v[0] * T1, keeper_pos[1] + v[1] * T1)):
            feasible[action] = v
    info["infeasible"] = [a for a in MENU if a not in feasible]
    return feasible, info


def eval_draws(start: Start, n: int, stream: str = "eval") -> Tuple[Draws, ...]:
    state = State(Ball(start.ball_pos, start.ball_vel),
                  Player(gk._clip_pitch(*start.future[0]), start.pursuit_true),
                  Player(start.keeper_pos, start.keeper_speed))
    return tuple(sample_draws(state, gk.SCENE_NOISE, gk.stable_seed(stream, start.sid, d)) for d in range(n))


def censor_time(start: Start, draw: Draws) -> Tuple[float, str]:
    """First time a real competing player is within 1 m of the simulated ball (action-independent)."""
    if start.others is None or not len(start.others):
        return math.inf, ""
    times = np.arange(0.0, gk.HORIZON + 1e-9, CENSOR_GRID_DT)
    v = np.asarray(start.ball_vel, float) + np.asarray(draw.ball_velocity, float)
    ball = np.asarray(start.ball_pos, float) + np.outer(times, v)
    on_pitch = (ball[:, 0] >= 0) & (ball[:, 0] <= 105) & (np.abs(ball[:, 1]) <= 34)
    alive = np.cumprod(on_pitch).astype(bool)
    u = times * FPS
    i = np.minimum(u.astype(int), start.others.shape[1] - 2)
    frac = (u - i)[None, :, None]
    pos = start.others[:, i] + frac * (start.others[:, i + 1] - start.others[:, i])
    with np.errstate(invalid="ignore"):
        dist = np.hypot(pos[..., 0] - ball[None, :, 0], pos[..., 1] - ball[None, :, 1])
        hit = (dist <= CENSOR_RADIUS) & alive[None]
    cols = np.flatnonzero(hit.any(axis=0))
    if not len(cols):
        return math.inf, ""
    c = int(cols[0])
    who = np.flatnonzero(hit[:, c])
    nearest = who[int(np.argmin(dist[who, c]))]
    return float(times[c]), start.other_labels[nearest]


def truth_outcomes(start: Start, velocities: Dict[str, Tuple[float, float]], model: gk.AttackerModel,
                   dt: float, draws: Sequence[Draws]) -> Dict[str, List[Tuple[str, float]]]:
    """All feasible branches with identical start, draws, integration, scoring and censoring."""
    config = Config(dt=dt, contact_radius=gk.CONTACT_RADIUS)
    path = start.true_path()
    censors = [censor_time(start, draw) for draw in draws]
    out = {}
    for action, velocity in velocities.items():
        rows = []
        for draw, (t_c, label) in zip(draws, censors):
            outcome = evaluate(simulate_branch(start.ball_pos, start.ball_vel, start.keeper_pos, start.keeper_speed,
                                               path, start.pursuit_true, model, config, velocity, draw), config)
            if outcome.time > t_c:
                rows.append(("censored_" + label, round(t_c, 6)))
            else:
                rows.append((outcome.kind, round(outcome.time, 6)))
        out[action] = rows
    return out


PRIMARY_SCORE = {"attacker_touch": 1.0, "goal": 1.0, "contested": 0.5}
PESSIMISTIC_SCORE = {"attacker_touch": 1.0, "goal": 1.0, "contested": 1.0, "unresolved": 1.0,
                     "censored_attacker": 1.0}


def score(kind: str, coding: str = "primary") -> float:
    return (PRIMARY_SCORE if coding == "primary" else PESSIMISTIC_SCORE).get(kind, 0.0)


def observer_kinematics(hist: np.ndarray, mask: np.ndarray):
    filled = np.where(np.isfinite(hist), hist, 0.0)
    j, gap, velocity = gk.observed_kinematics(filled, mask)
    current = filled[j] + velocity * gap
    speed = float(np.hypot(*velocity))
    return current, velocity, speed, min(12.0, max(speed, gk.PURSUIT_SPEED_FLOOR))


def plan(start: Start, velocities: Dict[str, Tuple[float, float]], path: gk.Path2D, pursuit: float,
         draws: Sequence[Draws], dt: float = PLANNER_DT) -> Tuple[str, Dict[str, float]]:
    """Shared Monte Carlo planner over the feasible menu (v1 tie rule, MENU order)."""
    config = Config(dt=dt, contact_radius=gk.CONTACT_RADIUS)
    scored = []
    cache: Dict[Tuple[float, float], Tuple[float, float]] = {}
    for order, action in enumerate(MENU):
        if action not in velocities:
            continue
        velocity = velocities[action]
        if velocity not in cache:
            total, claims = 0.0, 0.0
            for draw in draws:
                outcome = evaluate(simulate_branch(start.ball_pos, start.ball_vel, start.keeper_pos,
                                                   start.keeper_speed, path, pursuit, gk.NOMINAL_ATTACKER,
                                                   config, velocity, draw), config)
                total += gk.adverse_score(outcome)
                claims += outcome.time if outcome.kind == "keeper_interception" else gk.HORIZON + 1.0
            cache[velocity] = (total / len(draws), claims)
        expected, claims = cache[velocity]
        scored.append((round(expected, 9), 0 if action == "hold" else 1, claims, order, action))
    best = min(scored)
    return best[4], {item[4]: item[0] for item in scored}


def ttb_margin(start: Start, mask: np.ndarray, grid_dt: float = 0.02) -> Tuple[float, Optional[float]]:
    current, _, _, attacker_speed = observer_kinematics(start.hist, mask)
    times = np.arange(0.0, gk.HORIZON + 1e-9, grid_dt)
    ball = np.asarray(start.ball_pos) + np.outer(times, start.ball_vel)
    on_pitch = (ball[:, 0] >= 0) & (ball[:, 0] <= 105) & (np.abs(ball[:, 1]) <= 34)
    in_box = (ball[:, 0] >= 0) & (ball[:, 0] <= BOX_X) & (np.abs(ball[:, 1]) <= BOX_Y)
    keeper_ok = (np.linalg.norm(ball - start.keeper_pos, axis=1) - gk.CONTACT_RADIUS
                 <= start.keeper_speed * times) & in_box
    attacker_ok = (np.linalg.norm(ball - current, axis=1) - gk.CONTACT_RADIUS
                   <= attacker_speed * times) & on_pitch
    if not keeper_ok.any():
        return (math.inf if not attacker_ok.any() else -math.inf), None
    k = int(np.argmax(keeper_ok))
    a = times[int(np.argmax(attacker_ok))] if attacker_ok.any() else math.inf
    return float(a - times[k]), float(ball[k, 0])


TTB_GRID = (-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 2.0, math.inf)


def ttb_policy(margin: float, claim_x: Optional[float], keeper_x: float, threshold: float, variant: str,
               feasible: Sequence[str]) -> str:
    if claim_x is None or not margin <= threshold:
        return "hold"
    if variant == "intercept":
        action = "intercept"
    else:
        action = "forward" if claim_x > keeper_x else "retreat"
    return action if action in feasible else "hold"


def fixed_policy(action: str, feasible: Sequence[str]) -> str:
    return action if action in feasible else "hold"


# --------------------------------------------------------------- episodes

def episode_start(d: DenseSection, ep: Episode, ctx: dict, attacking_team: str) -> Start:
    """Planner inputs from the prefix plus evaluator-side futures (real episodes)."""
    sign = ctx["sign"]
    f, p = ep.frame, ep.actor_index
    future = to_goal_frame(d.xy[p, f:f + FUT_FRAMES + 1].astype(np.float64), sign)
    hist = ep.hist
    clean = hist[-1] - hist[-3]
    true_speed = float(np.hypot(*clean)) / (2 * OBS_STRIDE / FPS) if np.isfinite(clean).all() \
        else float(np.hypot(*(future[OBS_STRIDE * 2] - future[0]))) / (2 * OBS_STRIDE / FPS)
    others, labels = [], []
    for q, club in enumerate(d.teams):
        if q in (p, ctx["keeper_index"]):
            continue
        track = d.xy[q, f:f + FUT_FRAMES + 1]
        if not np.isfinite(track[0]).all():
            continue
        others.append(to_goal_frame(track.astype(np.float64), sign))
        labels.append("defender" if club == ctx["team"] else "attacker")
    return Start(ep.episode_id, ep.ball_pos, ep.ball_vel, ep.keeper_pos, KEEPER_SPEED, hist, ep.mask.copy(),
                 future, true_speed, np.array(others) if others else None, tuple(labels))


FACTUAL = {"proximity_m": 1.0, "max_touch_z_m": 2.0, "ambiguity_frames": 2, "goal_height_m": 2.44,
           "deflection_mps": 3.0, "deflection_frames": 3, "horizon_frames": FUT_FRAMES}
FACTUAL_CLASSES = ("keeper", "chosen_attacker", "other_attacker", "defender", "goal", "ball_exit",
                   "ball_dead", "unresolved", "ambiguous", "missing_future")


def observed_involvement(d: DenseSection, ep: Episode, ctx: dict) -> dict:
    """First tracking-proximity involvement after the cutoff (proxy, not provider events)."""
    sign, f = ctx["sign"], ep.frame
    last = min(d.frames - 1, f + FACTUAL["horizon_frames"])
    ball = to_goal_frame(d.ball[f:last + 1].astype(np.float64), sign)
    z = d.ball_z[f:last + 1]
    status = d.status[f:last + 1]
    xy = to_goal_frame(d.xy[:, f:last + 1].astype(np.float64), sign)
    classes = []
    for q, club in enumerate(d.teams):
        if q == ctx["keeper_index"]:
            classes.append("keeper")
        elif q == ep.actor_index:
            classes.append("chosen_attacker")
        else:
            classes.append("defender" if club == ctx["team"] else "other_attacker")
    with np.errstate(invalid="ignore"):
        dist = np.hypot(xy[..., 0] - ball[None, :, 0], xy[..., 1] - ball[None, :, 1])
        near = (dist <= FACTUAL["proximity_m"]) & (z[None, :] <= FACTUAL["max_touch_z_m"])
    result = {"class": "unresolved", "time": None, "touch_evidence": None, "complete": last == f + FUT_FRAMES}
    for t in range(1, len(ball)):
        x, y = ball[t]
        if not np.isfinite(ball[t]).all():
            result.update({"class": "missing_future", "time": t / FPS})
            break
        if x <= 0 and abs(y) <= GOAL_Y and z[t] <= FACTUAL["goal_height_m"]:
            result.update({"class": "goal", "time": t / FPS})
            break
        if not (0 <= x <= 105 and abs(y) <= 34):
            result.update({"class": "ball_exit", "time": t / FPS})
            break
        if status[t] != 1:
            result.update({"class": "ball_dead", "time": t / FPS})
            break
        if near[:, t].any():
            window = near[:, t:t + FACTUAL["ambiguity_frames"] + 1].any(axis=1)
            kinds = {classes[q] for q in np.flatnonzero(window)}
            cls = kinds.pop() if len(kinds) == 1 else "ambiguous"
            k = FACTUAL["deflection_frames"]
            evidence = None
            if t - k >= 0 and t + k < len(ball):
                before = (ball[t] - ball[t - k]) * FPS / k
                after = (ball[t + k] - ball[t]) * FPS / k
                evidence = bool(np.hypot(*(after - before)) >= FACTUAL["deflection_mps"])
            result.update({"class": cls, "time": t / FPS, "touch_evidence": evidence})
            break
    if result["class"] == "unresolved" and not result["complete"]:
        result["class"] = "missing_future"
    k_end = min(f + int(round(T1 * FPS)), d.frames - 1)
    keeper = to_goal_frame(d.xy[ctx["keeper_index"], [f, k_end]].astype(np.float64), sign)
    result["keeper_displacement"] = (float(keeper[1, 0] - keeper[0, 0]), float(keeper[1, 1] - keeper[0, 1]))
    result["keeper_displacement_s"] = (k_end - f) / FPS
    return result


def replay_class(kind: str, time: float) -> str:
    return {"keeper_interception": "keeper", "attacker_touch": "chosen_attacker", "goal": "goal",
            "contested": "ambiguous", "censored_defender": "defender",
            "censored_attacker": "other_attacker"}.get(kind, "ball_exit" if time < gk.HORIZON - 1e-9 else "unresolved")


def factual_replay(start: Start, displacement: Tuple[float, float], seconds: float, dt: float = PRIMARY_DT) -> dict:
    """Drive only the keeper's first interval by its measured displacement (uncapped)."""
    if seconds <= 0:
        return {"class": "not_representable", "time": None}
    vx, vy = displacement[0] / seconds, displacement[1] / seconds
    end = (start.keeper_pos[0] + vx * T1, start.keeper_pos[1] + vy * T1)
    if not gk._inside(end):
        return {"class": "not_representable", "time": None}
    config = Config(dt=dt, contact_radius=gk.CONTACT_RADIUS)
    outcome = evaluate(simulate_branch(start.ball_pos, start.ball_vel, start.keeper_pos, start.keeper_speed,
                                       start.true_path(), start.pursuit_true, gk.NOMINAL_ATTACKER, config,
                                       (vx, vy)), config)
    t_c, label = censor_time(start, Draws())
    kind, time = (("censored_" + label, t_c) if outcome.time > t_c else (outcome.kind, outcome.time))
    return {"class": replay_class(kind, time), "time": float(time), "kind": kind}


def tti_baseline(start: Start) -> str:
    """Factual baseline: class of the earliest constant-velocity reacher at the cutoff (no future)."""
    best = (ball_path_reach(start.ball_pos, start.ball_vel, start.keeper_pos, start.keeper_speed,
                            gk.CONTACT_RADIUS, gk.HORIZON, 0.02), "keeper")
    current = observer_kinematics(start.hist, start.mask)[0]
    best = min(best, (ball_path_reach(start.ball_pos, start.ball_vel, current, ACTOR["v_max"],
                                      gk.CONTACT_RADIUS, gk.HORIZON, 0.02), "chosen_attacker"))
    if start.others is not None:
        for track, label in zip(start.others, start.other_labels):
            if np.isfinite(track[0]).all():
                best = min(best, (ball_path_reach(start.ball_pos, start.ball_vel, track[0], ACTOR["v_max"],
                                                  gk.CONTACT_RADIUS, gk.HORIZON, 0.02),
                                  "defender" if label == "defender" else "other_attacker"))
    return best[1] if math.isfinite(best[0]) else "ball_exit"


# ------------------------------------------------------------- statistics

def block_bootstrap(values: Sequence[float], matches: Sequence[str], blocks: Sequence[str],
                    n_boot: int = 10_000, seed: int = 20261129) -> dict:
    """Equal-weight mean of per-match means; 120 s blocks resampled within match."""
    values = np.asarray(values, float)
    matches = np.asarray(matches)
    blocks = np.asarray(blocks)
    rng = np.random.default_rng(seed)
    per_match, boots = {}, []
    for m in sorted(set(matches.tolist())):
        sel = matches == m
        labels, inverse = np.unique(blocks[sel], return_inverse=True)
        sums = np.bincount(inverse, weights=values[sel], minlength=len(labels))
        counts = np.bincount(inverse, minlength=len(labels)).astype(float)
        draw = rng.integers(0, len(labels), size=(n_boot, len(labels)))
        boot = sums[draw].sum(axis=1) / counts[draw].sum(axis=1)
        boots.append(boot)
        per_match[m] = {"estimate_per_100": 100 * float(values[sel].mean()),
                        "ci95_per_100": [100 * float(np.quantile(boot, 0.025)), 100 * float(np.quantile(boot, 0.975))],
                        "episodes": int(sel.sum()), "blocks": int(len(labels))}
    if not boots:
        return {"estimate_per_100": math.nan, "ci95_per_100": [math.nan, math.nan], "per_match": {}}
    combined = np.mean(boots, axis=0)
    return {"estimate_per_100": float(np.mean([v["estimate_per_100"] for v in per_match.values()])),
            "ci95_per_100": [100 * float(np.quantile(combined, 0.025)), 100 * float(np.quantile(combined, 0.975))],
            "per_match": per_match, "n_boot": int(n_boot)}


# ------------------------------------------------------- scene evaluation

MIN_LEARNED_OBS = 3                   # fewer delivered points: the learned arm uses the CV path
EVAL_DRAWS = 16
FIXED_POLICIES = {"always_hold": "hold", "always_forward": "forward", "always_retreat": "retreat",
                  "always_intercept": "intercept"}
COMPARATOR_POOL = ("always_hold", "always_forward", "always_retreat", "always_intercept",
                   "ttb_long", "ttb_intercept", "cv_planner")
CV_MODEL = gk.ConstantVelocity()


def jnum(x):
    """JSON-safe float: NaN -> None, +/-inf -> strings."""
    if x is None:
        return None
    x = float(x)
    if math.isnan(x):
        return None
    if math.isinf(x):
        return "inf" if x > 0 else "-inf"
    return x


def unnum(x) -> float:
    return math.nan if x is None else float(x)


def condition_masks(primary: np.ndarray, clean: Optional[np.ndarray], sid: str) -> Dict[str, Optional[np.ndarray]]:
    """Registered observation conditions derived from the primary (and clean) masks.

    dropout_30 and tail_0p4 remove points from the primary mask only (never add
    any). A condition that leaves no delivered point is reported as missing.
    """
    primary = np.asarray(primary, bool)
    rng = np.random.default_rng(gk.stable_seed("dropout", sid))
    out = {"primary": primary.copy(),
           "clean": None if clean is None else np.asarray(clean, bool).copy(),
           "dropout_30": primary & gk.condition_mask("dropout_30", rng),
           "tail_0p4": primary & gk.condition_mask("tail_0p4")}
    return {k: (m if m is not None and m.any() else None) for k, m in out.items()}


def forecast_path(model, hist: np.ndarray, mask: np.ndarray) -> np.ndarray:
    filled = np.where(np.isfinite(hist), hist, 0.0)
    return gk.forecast_paths(model, filled[None], np.asarray(mask, bool)[None])[0]


def _arm_plan(start: Start, velocities, mask, model, pdraws, dt=PLANNER_DT):
    pursuit = observer_kinematics(start.hist, mask)[3]
    points = forecast_path(model, start.hist, mask)
    action, expected = plan(start, velocities, gk.Path2D(points, gk.OBS_DT), pursuit, pdraws, dt)
    return action, expected, points


def evaluate_scene(start: Start, learned, masks: Dict[str, Optional[np.ndarray]], *, stress: bool = True,
                   sentinel: bool = False, oracle: bool = True, n_draws: int = EVAL_DRAWS) -> dict:
    """Shared planner arms, TTB inputs and evaluator truth for every feasible branch of one scene.

    Planner-side quantities use only the cutoff state and masked history.
    ``start.future``/``start.others`` enter only the evaluator (truth, ADE,
    oracle reference).
    """
    t0 = time.perf_counter()
    velocities, menu_info = action_menu(start.ball_pos, start.ball_vel, start.keeper_pos, start.keeper_speed)
    pdraws = gk.planner_draws(start.sid)
    truth_taus = np.asarray(start.future, float)[::OBS_STRIDE][:len(gk.TAUS)]
    plans, ade = {}, {}
    for cond, mask in masks.items():
        if mask is None:
            continue
        action, expected, points = _arm_plan(start, velocities, mask, CV_MODEL, pdraws)
        plans[f"cv:{cond}"] = {"action": action, "expected": expected, "fallback": False}
        ade[f"cv:{cond}"] = float(np.mean(np.hypot(*(points - truth_taus).T)))
        if learned is None:
            continue
        if mask.sum() < MIN_LEARNED_OBS:
            plans[f"learned:{cond}"] = dict(plans[f"cv:{cond}"], fallback=True)
            ade[f"learned:{cond}"] = ade[f"cv:{cond}"]
        else:
            action, expected, points = _arm_plan(start, velocities, mask, learned, pdraws)
            plans[f"learned:{cond}"] = {"action": action, "expected": expected, "fallback": False}
            ade[f"learned:{cond}"] = float(np.mean(np.hypot(*(points - truth_taus).T)))
    if oracle:
        action, expected = plan(start, velocities, start.true_path(), start.pursuit_true, pdraws)
        plans["oracle_path"] = {"action": action, "expected": expected, "fallback": False}
    t_plan = time.perf_counter() - t0
    margin, claim_x = ttb_margin(start, masks["primary"])
    draws = eval_draws(start, n_draws)
    truth = {"nominal": truth_outcomes(start, velocities, gk.NOMINAL_ATTACKER, PRIMARY_DT, draws)}
    if stress:
        truth["stress"] = truth_outcomes(start, velocities, gk.STRESS_ATTACKER, PRIMARY_DT, draws)
    t_truth = time.perf_counter() - t0 - t_plan
    primary = masks["primary"]
    _, gap, _ = gk.observed_kinematics(np.where(np.isfinite(start.hist), start.hist, 0.0), primary)
    record = {"sid": start.sid, "feasible": list(velocities),
              "velocities": {a: [float(v[0]), float(v[1])] for a, v in velocities.items()},
              "menu": {"intercept_fallback": menu_info["intercept_fallback"],
                       "intercept_target": menu_info["intercept_target"], "infeasible": menu_info["infeasible"]},
              "keeper_pos": [float(start.keeper_pos[0]), float(start.keeper_pos[1])],
              "observations": int(primary.sum()), "gap_s": float(gap),
              "conditions": {k: (None if m is None else int(m.sum())) for k, m in masks.items()},
              "plans": plans, "ade": ade, "ttb": {"margin": jnum(margin), "claim_x": claim_x},
              "truth": {model: {a: [[k, t] for k, t in rows] for a, rows in table.items()}
                        for model, table in truth.items()}}
    if sentinel:
        fine = truth_outcomes(start, velocities, gk.NOMINAL_ATTACKER, SENTINEL_DT, draws)
        replans = {}
        for arm in ("cv", "learned"):
            key = f"{arm}:primary"
            if key not in plans:
                continue
            model = CV_MODEL if arm == "cv" or plans[key]["fallback"] else learned
            replans[key] = _arm_plan(start, velocities, primary, model, pdraws, PLANNER_CHECK_DT)[0]
        record["sentinel"] = {"truth_fine": {a: [[k, t] for k, t in rows] for a, rows in fine.items()},
                              "plans_check_dt": replans}
    record["seconds"] = {"plan": round(t_plan, 3), "truth": round(t_truth, 3),
                         "total": round(time.perf_counter() - t0, 3)}
    return record


def policy_action(record: dict, policy: str, ttb_threshold: Optional[dict] = None) -> Optional[str]:
    feasible = record["feasible"]
    if policy in FIXED_POLICIES:
        return fixed_policy(FIXED_POLICIES[policy], feasible)
    if policy in ("ttb_long", "ttb_intercept"):
        variant = policy.split("_", 1)[1]
        return ttb_policy(unnum(record["ttb"]["margin"]), record["ttb"]["claim_x"], record["keeper_pos"][0],
                          unnum(ttb_threshold[variant]), variant, feasible)
    if policy == "hindsight_episode":
        return hindsight(record["truth"]["nominal"])[2]
    key = {"cv_planner": "cv:primary", "learned": "learned:primary"}.get(policy, policy)
    entry = record["plans"].get(key)
    return None if entry is None else entry["action"]


def table_score(table: dict, action: str, coding: str = "primary") -> float:
    rows = table[action]
    return sum(score(kind, coding) for kind, _ in rows) / len(rows)


def hindsight(table: dict, coding: str = "primary") -> Tuple[float, float, str]:
    """(episode-level best branch, draw-level best branch, episode-level action) after seeing outcomes.

    Episode level picks one action per scene; ties follow MENU order. Draw
    level picks the best action separately for every evaluation draw.
    """
    actions = [a for a in MENU if a in table]
    scores = [(table_score(table, a, coding), i, a) for i, a in enumerate(actions)]
    best = min(scores)
    n = len(table[actions[0]])
    draw = sum(min(score(table[a][d][0], coding) for a in actions) for d in range(n)) / n
    return best[0], draw, best[2]


# ------------------------------------------------- semi-synthetic generator

SEMI = {"window_min_speed_mps": gk.MIN_RUN_SPEED, "window_stride_frames": 10,
        "ball_pos_sd_m": 1.0, "ball_vel_sd_mps": 0.5, "keeper_pos_sd_m": 0.5,
        "actor_pos_sd_m": 1.0, "heading_sd_deg": 10.0, "max_tries": 40,
        "geometry_source": "fit-match eligible real episodes (ball pos/vel, keeper pos, actor cutoff pos/heading)",
        "observation": "clean full 6 s history is the primary mask (no synthetic visibility), plus dropout_30/tail_0p4",
        "censoring": "none (no competing players are simulated)"}


def geometry_entry(ep_hist: np.ndarray, ball_pos, ball_vel, keeper_pos) -> Optional[dict]:
    """Fit-only geometry tuple from a real episode prefix (None when the actor is untracked at the cutoff)."""
    hist = np.asarray(ep_hist, float)
    if not (np.isfinite(hist[-1]).all() and np.isfinite(hist[-3]).all()):
        return None
    v = (hist[-1] - hist[-3]) / (2 * gk.OBS_DT)
    return {"ball_pos": [float(b) for b in ball_pos], "ball_vel": [float(b) for b in ball_vel],
            "keeper_pos": [float(k) for k in keeper_pos], "actor_pos": hist[-1].tolist(),
            "actor_heading": float(math.atan2(v[1], v[0]))}


def _semi_prefix_ok(hist: np.ndarray, ball: np.ndarray, vel: np.ndarray, keeper: np.ndarray) -> bool:
    if not (np.all(hist[:, 0] >= 0) and np.all(hist[:, 0] <= 105) and np.all(np.abs(hist[:, 1]) <= 34)):
        return False
    if not (0 <= keeper[0] <= 105 and abs(keeper[1]) <= 34):
        return False
    x, y = ball
    if not (0 <= x <= 105 and abs(y) <= 34) or (x <= BOX_X and abs(y) <= BOX_Y) or x > DETECTOR["max_ball_x"]:
        return False
    speed = float(np.hypot(*vel))
    if not (vel[0] < 0 and DETECTOR["min_ball_speed"] <= speed <= DETECTOR["max_ball_speed"]):
        return False
    return bool(_box_entry(ball[None], vel[None], DETECTOR["box_entry_horizon_s"])[0])


def semi_synthetic_start(hist_raw: np.ndarray, future_raw: np.ndarray, pool: Sequence[dict],
                         rng: np.random.Generator, sid: str) -> Optional[Start]:
    """Place a real attacker window into a jittered fit-episode geometry using only its prefix.

    The rigid transform maps the window's cutoff position and 0.4 s prefix
    heading onto the sampled actor position/heading. Acceptance tests use the
    cutoff state and history only, so the RNG path never depends on the future.
    """
    hist_raw = np.asarray(hist_raw, float)
    future_raw = np.asarray(future_raw, float)
    p0 = hist_raw[-1]
    v0 = (hist_raw[-1] - hist_raw[-3]) / (2 * gk.OBS_DT)
    heading0 = math.atan2(v0[1], v0[0])
    for _ in range(SEMI["max_tries"]):
        g = pool[int(rng.integers(len(pool)))]
        ball = np.asarray(g["ball_pos"]) + rng.normal(0.0, SEMI["ball_pos_sd_m"], 2)
        vel = np.asarray(g["ball_vel"]) + rng.normal(0.0, SEMI["ball_vel_sd_mps"], 2)
        keeper = np.asarray(g["keeper_pos"]) + rng.normal(0.0, SEMI["keeper_pos_sd_m"], 2)
        actor = np.asarray(g["actor_pos"]) + rng.normal(0.0, SEMI["actor_pos_sd_m"], 2)
        heading = g["actor_heading"] + float(rng.normal(0.0, math.radians(SEMI["heading_sd_deg"])))
        rotation = gk._rot(heading - heading0)
        hist = actor + (hist_raw - p0) @ rotation.T
        if not _semi_prefix_ok(hist, ball, vel, keeper):
            continue
        future = actor + (future_raw - p0) @ rotation.T
        return Start(sid, (float(ball[0]), float(ball[1])), (float(vel[0]), float(vel[1])),
                     (float(keeper[0]), float(keeper[1])), KEEPER_SPEED, hist, np.ones(HIST_POINTS, bool),
                     future, float(np.hypot(*v0)))
    return None
