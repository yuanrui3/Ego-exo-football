"""Expose PFF match 3812 as causal, pass-anchored inputs to the frozen 10 Hz scorer."""
from collections import Counter
from pathlib import Path
import bz2
import hashlib
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "ego_pose_pass_ssl_20261203T051528Z"))
from src.skillcorner_io import MatchMeta, PeriodTrack
from check_tracking_history import identities


def virtual_period(half, native_frame):
    return 1 + (half - 1) * 3 + native_frame % 3


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def describe(events):
    shirts, roles = identities(events)
    teams, directions, dimensions = {}, {}, set()
    for e in events:
        g, stadium = e["gameEvents"], e["stadiumMetadata"]
        dimensions.add((stadium["pitch_length"], stadium["pitch_width"])
                       if "pitch_length" in stadium else (stadium["pitchLength"], stadium["pitchWidth"]))
        if g["homeTeam"] is None:
            continue
        side = "homePlayers" if g["homeTeam"] else "awayPlayers"
        team = g["teamId"]
        sign = {"L": -1., "R": 1.}[stadium["teamAttackingDirection"]]
        if teams.setdefault(side, team) != team or directions.setdefault((g["period"], team), sign) != sign:
            raise ValueError("Inconsistent team or attack direction")
    if len(dimensions) != 1 or len(teams) != 2:
        raise ValueError("Inconsistent pitch or teams")
    roster = sorted((teams[side], pid) for (side, _), pid in shirts.items())
    if len({pid for _, pid in roster}) != len(roster):
        raise ValueError("Duplicate roster identity")
    idx = {pid:i for i, (_,pid) in enumerate(roster)}
    lookup = {side:{shirt:idx[pid] for (s,shirt),pid in shirts.items() if s==side} for side in teams}
    return roster, roles, lookup, idx, teams, directions, dimensions.pop()


def empty_buffer(players, frames):
    return dict(xy=np.full((players,frames,2), np.nan, dtype=np.float32),
                detected=np.zeros((players,frames), dtype=bool),
                ball=np.full((frames,3), np.nan, dtype=np.float32),
                ball_detected=np.zeros(frames, dtype=bool), times=np.full(frames,np.nan))


def read_periods(tracking, lookup, player_count, events):
    # PFF native frame numbers follow the video clock. Allocate using the last event
    # in each half; the stream determines the actual first/last frame and every sample.
    upper = {h: int(max(e["eventTime"] for e in events if e["eventTime"] is not None and
                        e["gameEvents"]["period"] == h) * 30000/1001) + 32 for h in (1,2)}
    native, first, last, marker, repeated = {}, {}, {}, {}, Counter()
    prev_geometry = {}
    with bz2.open(tracking, "rb") as stream:
        for line in stream:
            f = json.loads(line)
            h = f["period"]
            if h not in (1,2):
                continue
            if f["gameRefId"] is not None and f["gameRefId"] != 3812:
                raise ValueError("Tracking match mismatch")
            frame, time = int(f["frameNum"]), float(f["videoTimeMs"])
            if h not in native:
                first[h] = frame
                native[h] = empty_buffer(player_count, upper[h]-frame+1)
            p = f["possession_event"]
            if p and p["possession_event_type"] == "PA":
                mark = (h, frame, time, int(p["game_event_id"]))
                if p["game_id"] != 3812 or p["start_frame"] != frame or marker.setdefault(int(f["possession_event_id"]), mark) != mark:
                    raise ValueError("Inconsistent PA marker")
            b = native[h]
            i = frame-first[h]
            if h in last and frame == last[h]:
                repeated[h] += 1
                if time != b["times"][i] or any(f[key]!=prev_geometry[h][key] for key in ("homePlayers","awayPlayers","balls")):
                    raise ValueError("Conflicting geometry at repeated tracking frame")
                continue
            if (h in last and (frame < last[h] or time <= b["times"][last[h]-first[h]])) or i >= len(b["times"]):
                raise ValueError("Inconsistent native frame/time bounds")
            last[h] = frame
            prev_geometry[h] = f
            b["times"][i] = time
            for side, by_shirt in lookup.items():
                for player in f[side] or []:
                    j = by_shirt[str(player["jerseyNum"])]
                    if player["x"] is not None and player["y"] is not None:
                        b["xy"][j,i] = (player["x"],player["y"])
                        b["detected"][j,i] = player["visibility"]=="VISIBLE"
            balls = f["balls"] or []
            if len(balls)>1:
                raise ValueError("Ambiguous ball")
            if balls and balls[0]["x"] is not None and balls[0]["y"] is not None:
                ball = balls[0]
                b["ball"][i] = (ball["x"], ball["y"], ball["z"] if ball.get("z") is not None else 0.)
                b["ball_detected"][i] = ball["visibility"]=="VISIBLE"
    periods, frames, clocks = {}, {}, {}
    for h, b in native.items():
        n = last[h]-first[h]+1
        for offset in range(3):
            phase = virtual_period(h, first[h]+offset)
            sl = slice(offset,n,3)
            frames[phase] = np.arange(first[h]+offset,last[h]+1,3)
            clocks[phase] = b["times"][sl]
            periods[phase] = PeriodTrack(3812, phase, 0, b["xy"][:,sl], b["detected"][:,sl],
                                         b["ball"][sl], b["ball_detected"][sl], np.zeros(len(frames[phase]),dtype=np.int64))
    return periods, frames, clocks, marker, repeated


def load_match(events_path, tracking_path):
    events_path, tracking_path = Path(events_path), Path(tracking_path)
    archive = json.loads((ROOT/"tracking_history.json").read_text())
    if sha256(events_path) != archive["event_file_sha256"] or sha256(tracking_path) != archive["tracking_file_sha256"]:
        raise ValueError("Match inputs differ from the prior audit")
    source = json.loads(events_path.read_bytes())
    roster, roles, lookup, player_idx, teams, direction, dims = describe(source)
    periods, frame_ids, clocks, markers, repeats = read_periods(tracking_path, lookup, len(roster), source)
    signs = {p:{team:direction[(1+(p-1)//3,team)] for team in teams.values()} for p in periods}
    meta = MatchMeta(3812, teams["homePlayers"], teams["awayPlayers"], *dims, signs,
                     {p:(0, pt.n_frames-1) for p,pt in periods.items()},
                     np.array([pid for _,pid in roster]), np.array([team for team,_ in roster]),
                     np.array([roles[pid]=="GK" for _,pid in roster]), [roles[pid] for _,pid in roster])
    # Confirm coordinate orientation against each goalkeeper in each resampling phase.
    for p,pt in periods.items():
        for team in teams.values():
            keeper = meta.is_gk & (meta.team_ids==team)
            if np.nanmedian(pt.xy[keeper,:200,0]) * signs[p][team] >= -5:
                raise ValueError("PFF goalkeeper coordinates contradict attack direction")
    events, ids, early_lags = [], set(), []
    excluded = Counter()
    time_deltas = []
    for e in source:
        g, poss = e["gameEvents"], e["possessionEvents"]
        if poss["possessionEventType"]!="PA" or poss["nonEvent"] or roles[poss["passerPlayerId"]]=="GK":
            continue
        eid = int(e["possessionEventId"])
        if eid in ids:
            raise ValueError("Duplicate pass in event data")
        ids.add(eid)
        h, frame, time, parent = markers[eid]
        p = virtual_period(h,frame)
        fi = (frame-int(frame_ids[p][0]))//3
        if (parent != e["gameEventId"] or g["period"] != h or frame_ids[p][fi] != frame
                or clocks[p][fi] != time or abs(time - 1000*e["eventTime"])>=1):
            raise ValueError("Event and tracking release annotations disagree")
        time_deltas.append(abs(time - 1000*e["eventTime"]))
        if fi >= 2:
            delay = time - clocks[p][fi-2]
            if not 200 <= delay < 201:
                raise ValueError("Earlier cutoff does not align with two causal samples")
            early_lags.append(float(delay))
        if poss["targetPlayerId"] not in player_idx:
            excluded["untracked_target"] += 1
            continue
        a, t = player_idx[poss["passerPlayerId"]], player_idx[poss["targetPlayerId"]]
        if a == t or meta.team_ids[a]!=meta.team_ids[t] or meta.team_ids[a]!=g["teamId"]:
            raise ValueError("Passer and target identity mismatch")
        # Keep original annotated half/time for temporal uncertainty, also for the earlier cutoff.
        half_start = min(v[0] for phase,v in clocks.items() if 1+(phase-1)//3==h)
        block = int((time-half_start)//60000)
        events.append(dict(match_id=3812, event_id=str(eid), period=p, source_period=h,
                           fi=fi, frame_end=fi, native_frame=frame, native_time_ms=time,
                           block_60s=f"3812:P{h}:{block:03d}", passer_idx=a, target_idx=t,
                           team_id=g["teamId"], incomplete=int(poss["passOutcomeType"]!="C"),
                           outcome_code=poss["passOutcomeType"], open_play=g["setpieceType"]=="O",
                           video_missing=g["videoMissing"], candidate_options=[]))
    if len(ids) != archive["coverage"]["all"]["passes"]:
        raise ValueError("Outfield cohort differs from the prior PFF audit")
    audit = dict(source_outfield_passes=len(ids), matched_native_markers=len(time_deltas),
                 max_marker_clock_error_ms=max(time_deltas), early_source_shift_ms_range=[min(early_lags),max(early_lags)],
                 mapped=len(events), exclusions=dict(excluded), repeated_frame_rows_by_half=dict(repeats),
                 phase_method="3 native phases per half; each period's coordinates use raw unsmoothed player and ball tracks. Release uses its exact native annotation; each 10 Hz step uses the third previous native frame (about 100.1 ms).")
    return meta, periods, events, audit
