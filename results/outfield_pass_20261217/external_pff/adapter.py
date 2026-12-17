"""Read-only PFF PA adapter. No future observations select a receiver menu.

Three interleaved phases in each half preserve the native release exactly.
Each 10 Hz step is 3 native frames (100.1 ms). The match roster is static
metadata. Positions and VISIBLE masks come only from unsmoothed tracking.
An event may be usable for a menu but have no usable factual target or label.
"""
import bz2
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pff_match_check_3812"))
from frozen_adapter import MatchMeta, PeriodTrack, empty_buffer, sha256, virtual_period
from release_timing import stats, xy


SIDES = ("homePlayers", "awayPlayers")
HALVES = (1, 2)
TICK_MS = 1001 / 30


def _metadata(mid, source):
    teams, names, signs, dimensions = {}, {}, {}, set()
    shirts, roles = {}, {}
    for e in source:
        if e["gameId"] != mid:
            raise ValueError("Event match mismatch")
        g, stadium = e["gameEvents"], e["stadiumMetadata"]
        h = g["period"]
        if h not in HALVES:
            continue
        dimensions.add(tuple(float(stadium[k]) for k in (
            ("pitchLength", "pitchWidth") if "pitchLength" in stadium else ("pitch_length", "pitch_width"))))
        if g["homeTeam"] is not None:
            side = SIDES[0] if g["homeTeam"] else SIDES[1]
            team = int(g["teamId"])
            sign = {"L": -1., "R": 1.}[stadium["teamAttackingDirection"]]
            if (teams.setdefault(side, team) != team or signs.setdefault((h, team), sign) != sign
                    or names.setdefault(side, g["teamName"]) != g["teamName"]):
                raise ValueError("Inconsistent team or attack direction")
        for side in SIDES:
            for player in e[side] or []:
                pid = player.get("playerId")
                if pid is None or player.get("jerseyNum") is None:
                    continue
                key = (side, str(player["jerseyNum"]))
                role = player.get("positionGroupType")
                if shirts.setdefault(key, pid) != pid:
                    raise ValueError("Conflicting shirt identity")
                if role and (roles.setdefault(pid, role) == "GK") != (role == "GK"):
                    raise ValueError("Conflicting goalkeeper role")
    if (len(dimensions) != 1 or len(set(teams.values())) != 2
            or any({signs.get((h, t)) for t in teams.values()} != {-1., 1.} for h in HALVES)):
        raise ValueError("Invalid pitch, teams or direction")
    roster = sorted((teams[side], pid) for (side, _), pid in shirts.items())
    idx = {pid: i for i, (_, pid) in enumerate(roster)}
    if len(idx) != len(roster) or any(not isinstance(pid, int) for pid in idx):
        raise ValueError("Ambiguous roster identity")
    lookup = {side: {shirt: idx[pid] for (s, shirt), pid in shirts.items() if s == side} for side in SIDES}
    return teams, names, signs, dimensions.pop(), roster, idx, lookup, roles


def _read(mid, tracking, lookup, count):
    native, first, last, last_row = {}, {}, {}, {}
    markers, bad, repeats, unknown = {}, set(), Counter(), Counter()
    with bz2.open(tracking, "rb") as stream:
        for line in stream:
            f = json.loads(line)
            h = f["period"]
            if h not in HALVES:
                continue
            if f["gameRefId"] not in (None, mid):
                raise ValueError("Tracking match mismatch")
            frame, time = int(f["frameNum"]), float(f["videoTimeMs"])
            if not math.isfinite(time):
                raise ValueError("Nonfinite tracking clock")
            if h not in first:
                first[h] = frame
                native[h] = empty_buffer(count, 100000)
            b = native[h]
            i = frame - first[h]
            p = f.get("possession_event") or {}
            if p.get("possession_event_type") == "PA" and f.get("possession_event_id") is not None:
                eid = int(f["possession_event_id"])
                mark = (h, frame, time, p.get("game_event_id"))
                if p.get("game_id") != mid or p.get("start_frame") != frame or markers.setdefault(eid, mark) != mark:
                    bad.add(eid)
            if h in last and frame == last[h]:
                if time != b["times"][i] or any(f[k] != last_row[h][k] for k in (*SIDES, "balls")):
                    raise ValueError("Conflicting repeated geometry or clock")
                repeats[h] += 1
                continue
            if h in last and (frame < last[h] or time <= last_row[h]["videoTimeMs"]):
                raise ValueError("Nonmonotonic native frame or time")
            if i >= len(b["times"]):
                if i >= 180000:
                    raise ValueError("Unexpected half length")
                grown = empty_buffer(count, 180000)
                for k, arr in b.items():
                    grown[k][tuple(map(slice, arr.shape))] = arr
                b = native[h] = grown
            b["times"][i] = time
            last[h], last_row[h] = frame, f
            for side, by_shirt in lookup.items():
                seen = set()
                for player in f[side] or []:
                    j = by_shirt.get(str(player["jerseyNum"]))
                    if j is None:
                        unknown[side] += 1
                        continue
                    if j in seen:
                        raise ValueError("Duplicate tracking jersey")
                    seen.add(j)
                    if player["x"] is not None and player["y"] is not None:
                        b["xy"][j, i] = player["x"], player["y"]
                        b["detected"][j, i] = player["visibility"] == "VISIBLE"
            balls = f["balls"] or []
            if len(balls) > 1:
                raise ValueError("Ambiguous ball")
            if balls and xy(balls[0]) is not None:
                ball = balls[0]
                b["ball"][i] = ball["x"], ball["y"], ball.get("z") or 0.
                b["ball_detected"][i] = ball["visibility"] == "VISIBLE"
    periods, starts, clocks, timeline = {}, {}, {}, {}
    for h in HALVES:
        b = native[h]
        n = last[h] - first[h] + 1
        ticks = np.flatnonzero(np.isfinite(b["times"][:n]))
        spans = np.diff(b["times"][ticks]) / np.diff(ticks)
        if not len(spans) or abs(np.median(spans) - TICK_MS) > .02:
            raise ValueError("Native tracking cadence disagrees with 30000/1001 Hz")
        timeline[h] = dict(unique_frames=int(len(ticks)), missing_frames=int(n-len(ticks)),
                           repeated_rows=repeats[h], native_step_ms=stats(spans),
                           step_errors_over_1ms=int((np.abs(spans-TICK_MS) > 1).sum()))
        for offset in range(3):
            phase = virtual_period(h, first[h] + offset)
            sl = slice(offset, n, 3)
            starts[phase], clocks[phase] = first[h] + offset, b["times"][sl]
            periods[phase] = PeriodTrack(mid, phase, 0, b["xy"][:, sl], b["detected"][:, sl],
                                         b["ball"][sl], b["ball_detected"][sl], np.zeros(len(clocks[phase]), int))
    return periods, starts, clocks, markers, bad, timeline, dict(unknown)


def _aligned(mid, source, meta, idx, roles, periods, starts, clocks, markers, bad):
    events, exclusions, labels = [], Counter(), Counter()
    source_pa = [e for e in source if e["possessionEvents"].get("possessionEventType") == "PA"]
    counts = Counter(e["possessionEventId"] for e in source_pa)
    coverage = defaultdict(Counter)
    errors, offsets, ball_errors, distances = [], [], [], []
    outfield = 0
    for e in source_pa:
        g, p = e["gameEvents"], e["possessionEvents"]
        pid = p.get("passerPlayerId")
        if g["period"] not in HALVES:
            exclusions["other_half"] += 1
            continue
        if p.get("nonEvent") is not False:
            exclusions["non_event_or_missing_status"] += 1
            continue
        if not roles.get(pid) or pid not in idx or meta.team_ids[idx[pid]] != g["teamId"]:
            exclusions["unverified_passer"] += 1
            continue
        if roles[pid] == "GK":
            exclusions["goalkeeper"] += 1
            continue
        outfield += 1
        eid = e["possessionEventId"]
        if eid is None or counts[eid] != 1:
            exclusions["missing_or_duplicate_id"] += 1
            continue
        if eid in bad or eid not in markers:
            exclusions["bad_marker" if eid in bad else "missing_marker"] += 1
            continue
        h, frame, time, parent = markers[eid]
        phase = virtual_period(h, frame)
        fi = (frame - starts[phase]) // 3
        if (parent is None or parent != e["gameEventId"] or h != g["period"] or fi < 0
                or starts[phase] + 3 * fi != frame or clocks[phase][fi] != time):
            exclusions["parent_half_or_frame_mismatch"] += 1
            continue
        t = e.get("eventTime")
        if t is None or not math.isfinite(t) or abs(time - 1000*t) >= 1.:
            exclusions["time_mismatch"] += 1
            continue
        errors.append(abs(time - 1000*t))
        pt = periods[phase]
        if fi >= 2 and np.isfinite(clocks[phase][fi-2]):
            offsets.append(float(time - clocks[phase][fi-2]))
        actor, q = idx[pid], idx.get(p.get("targetPlayerId"), -1)
        reason = None
        if q < 0:
            reason = "missing_target" if p.get("targetPlayerId") is None else "unmapped_target"
        elif q == actor or meta.team_ids[q] != g["teamId"]:
            q, reason = -1, "invalid_target"
        outcome = p.get("passOutcomeType")
        missing = not outcome or str(outcome).strip().lower() in ("nan", "null", "none", "unknown")
        labels["missing" if missing else outcome] += 1
        incomplete = np.nan if missing else int(outcome != "C")
        group = "missing_label" if missing else "incomplete" if incomplete else "complete"
        available = np.isfinite(pt.xy[actor, fi]).all()
        target_xy = q >= 0 and np.isfinite(pt.xy[q, fi]).all()
        ball = pt.ball_xyz[fi, :2]
        if np.isfinite(ball).all():
            if available:
                distances.append(math.dist(ball, pt.xy[actor, fi]))
            snap = e.get("ball") or []
            if len(snap) == 1 and xy(snap[0]) is not None:
                ball_errors.append(math.dist(ball, xy(snap[0])))
        for key in ("all", group):
            c = coverage[key]
            c.update(passes=1, mapped_target=int(q >= 0), target_xy=int(target_xy),
                     visible_target=int(q >= 0 and pt.is_detected[q, fi]), passer_xy=int(available),
                     visible_passer=int(pt.is_detected[actor, fi]), visible_ball=int(pt.ball_detected[fi]),
                     ball_passer_target_at_release=int(available and target_xy and np.isfinite(ball).all()),
                     prefix_10=int(fi >= 10), video_missing=int(bool(g.get("videoMissing"))))
            if reason:
                c[reason] += 1
        events.append(dict(match_id=mid, event_id=str(eid), period=phase, source_period=h, native_frame=frame,
                           native_time_ms=time, fi=fi, passer_idx=actor, target_idx=q, incomplete=incomplete,
                           team_id=g["teamId"], open_play=g.get("setpieceType") == "O"))
    if sum(exclusions.values()) + len(events) != len(source_pa):
        raise ValueError("Unbalanced PA attrition")
    receipt = dict(source_pa=len(source_pa), source_outfield_passes=outfield, exclusions=dict(exclusions),
                   matched_native_markers=len(events), coverage={k: dict(v) for k, v in coverage.items()},
                   outcome_codes=dict(labels), marker_clock_error_ms=stats(errors), two_frame_shift_ms=stats(offsets),
                   event_tracking_ball_error_m=stats(ball_errors), ball_passer_gap_m=stats(distances))
    return events, receipt


def load(mid, event_path, tracking_path):
    """Return static metadata, phase tracks, synchronized outfield attempts and counts.

    A missing or invalid intended teammate is -1. Never index an array with
    this sentinel. Missing outcomes are NaN. Both rows stay in the menu cohort.
    """
    event_path, tracking_path = Path(event_path), Path(tracking_path)
    source = json.loads(event_path.read_bytes())
    teams, names, signs, dims, roster, idx, lookup, roles = _metadata(mid, source)
    periods, starts, clocks, markers, bad, timeline, unknown = _read(mid, tracking_path, lookup, len(roster))
    direction = {p: {t: signs[1 + (p-1)//3, t] for t in teams.values()} for p in periods}
    meta = MatchMeta(mid, teams[SIDES[0]], teams[SIDES[1]], *dims, direction,
                     {p: (0, pt.n_frames-1) for p, pt in periods.items()},
                     np.array([pid for _, pid in roster]), np.array([team for team, _ in roster]),
                     np.array([roles.get(pid) == "GK" for _, pid in roster]), [roles.get(pid, "") for _, pid in roster])
    for phase, pt in periods.items():
        for team in teams.values():
            keepers = meta.is_gk & (meta.team_ids == team)
            xs = pt.xy[keepers, :200, 0]
            if not np.isfinite(xs).any() or np.nanmedian(xs) * direction[phase][team] >= -5:
                raise ValueError("Goalkeeper positions do not confirm direction")
    events, receipt = _aligned(mid, source, meta, idx, roles, periods, starts, clocks, markers, bad)
    receipt.update(match_id=mid, home=names[SIDES[0]], away=names[SIDES[1]], timeline=timeline,
                   unknown_tracking_player_rows=unknown, event_sha256=sha256(event_path),
                   tracking_sha256=sha256(tracking_path))
    return meta, periods, events, receipt
