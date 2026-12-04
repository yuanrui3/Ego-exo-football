"""Frozen, height-blind external replication on the three Metrica sample games."""
from __future__ import annotations

import argparse
import csv
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np

from src import goalkeeper_real_geometry as rg
from src import shot_stop_extraction as ext
from src import shot_stop_physics as physics


ROOT = Path(__file__).resolve().parents[1]
COMMIT = "e706dd506b360d69d9d123d5b8026e7294b13996"
LINK_FRAMES = 15
CONTACT_M = 1.5
POST_CONTACT_FRAMES = 3
REARM = 20
FPS = 25
DRAG = 0.65
SOURCE_BLOBS = {
    "events/Sample_Game_1_RawEventsData.csv": "3c426dd4f442dd433bccf89e3634f91aa310cd8f",
    "events/Sample_Game_2_RawEventsData.csv": "decccd47c1d53960d290cb6679337eec83a8a97f",
    "events/Sample_Game_3_events.json": "992b4cb502f0b0bc1244174f014f3f7ecb6d38ef",
    "tracking/Sample_Game_1_RawTrackingData_Home_Team.csv": "ce2e91c0e633426cec1146f4e728b72417454e3d",
    "tracking/Sample_Game_1_RawTrackingData_Away_Team.csv": "ff409a5680fd75acc7cebcf786827214c687478b",
    "tracking/Sample_Game_2_RawTrackingData_Home_Team.csv": "8b4d3648888cc8b033e7142919ebaea04f6328e0",
    "tracking/Sample_Game_2_RawTrackingData_Away_Team.csv": "e7334d8d762954a215c49e55f211855000243fdc",
    "tracking/Sample_Game_3_metadata.xml": "74b55a80f6aeeb8f8df7fd26e4b3a94e2cc1738d",
    "tracking/Sample_Game_3_tracking.txt": "7062b7ceaa44d53345a4625b8f447efc74895b1d",
}


def _norm(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]", "", name)


def _xy(norm_xy):
    a = np.asarray(norm_xy, dtype=np.float64)
    out = np.empty_like(a)
    out[..., 0] = (a[..., 0] - 0.5) * 105.0
    out[..., 1] = (0.5 - a[..., 1]) * 68.0
    return out.astype(np.float32)


def _status(ball):
    x, y = ball.T
    return (np.isfinite(ball).all(axis=1) & (x >= 0) & (x <= 105) & (np.abs(y) <= 34)).astype(np.int8)


def _shot_outcome(value):
    if isinstance(value, str):
        names = value.upper().split("-")
    else:
        items = [value] if isinstance(value, dict) else value or []
        names = [str(x.get("name", "") if isinstance(x, dict) else x).upper() for x in items]
    if "GOAL" in names:
        return "goal"
    if "SAVED" in names:
        return "save"
    if "BLOCKED" in names:
        return "blocked"
    return "other"


def _subtype_names(value):
    items = [value] if isinstance(value, dict) else value or []
    return [str(x.get("name", "") if isinstance(x, dict) else x) for x in items]


def read_standard_events(path: Path, match: str):
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        for i, row in enumerate(csv.DictReader(f)):
            if row["Type"].strip().upper() != "SHOT":
                continue
            rows.append({"id": f"{match}:{i}", "match": match,
                         "period": int(row["Period"]), "frame": int(row["Start Frame"]),
                         "team": row["Team"].strip(), "shooter": _norm(row["From"]),
                         "outcome": _shot_outcome(row["Subtype"]),
                         "subtype": row["Subtype"].strip(),
                         "event_xy_norm": [float(row["Start X"]), float(row["Start Y"])]})
    return rows


def read_epts_events(path: Path, match: str):
    obj = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for event in obj["data"]:
        if event["type"]["name"] != "SHOT":
            continue
        start = event["start"]
        rows.append({"id": f"{match}:{event['index']}", "match": match,
                     "period": int(event["period"]), "frame": int(start["frame"]),
                     "team": event["team"]["id"],
                     "shooter": (event.get("from") or {}).get("id"),
                     "outcome": _shot_outcome(event.get("subtypes")),
                     "subtype": "|".join(_subtype_names(event.get("subtypes"))),
                     "event_xy_norm": [start.get("x"), start.get("y")]})
    return rows


def _read_standard_team(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        team_row, shirt_row, header = next(reader), next(reader), next(reader)
        team = next((v.strip() for v in team_row if v.strip()), "")
        if team not in ("Home", "Away"):
            raise ValueError(f"{path.name}: unknown team header {team!r}")
        pairs = [(i, _norm(header[i].strip() or f"Player{shirt_row[i].strip()}"))
                 for i in range(3, len(header) - 2, 2)]
        if len({n for _, n in pairs}) != len(pairs):
            raise ValueError(f"{path.name}: duplicate player identifiers")
        periods = {}
        for line, row in enumerate(reader, 4):
            try:
                period, frame = int(row[0]), int(row[1])
                time = float(row[2])
                data = np.asarray([float(x) for x in row[3:]], dtype=np.float64)
            except (ValueError, IndexError) as error:
                raise ValueError(f"{path.name}:{line}: malformed tracking row") from error
            expected = 2 * len(pairs) + 2
            if len(data) != expected:
                raise ValueError(f"{path.name}:{line}: expected {expected} XY values, got {len(data)}")
            periods.setdefault(period, {})[frame] = (time, data[:-2].reshape(-1, 2), data[-2:])
    return team, pairs, periods


def _make_section(name, frames, person_names, teams, xy_norm, ball_norm):
    first, last = min(frames), max(frames)
    if last - first + 1 != len(frames):
        raise ValueError(f"{name}: tracking has missing or duplicate frame numbers")
    n = len(frames)
    ball = _xy(ball_norm)
    dense = rg.DenseSection(name, first, ball, np.zeros(n, np.float32), _status(ball),
                            list(person_names), list(teams), _xy(xy_norm))
    return dense


def read_standard_match(root: Path, match: str):
    tdata = {}
    for team in ("Home", "Away"):
        path = root / "tracking" / f"{match}_RawTrackingData_{team}_Team.csv"
        got_team, pairs, periods = _read_standard_team(path)
        if got_team != team:
            raise ValueError(f"{path.name}: team header mismatch")
        tdata[team] = (pairs, periods)
    events_path = root / "events" / f"{match}_RawEventsData.csv"
    events = read_standard_events(events_path, match)
    kickoff = {}
    with events_path.open(encoding="utf-8-sig", newline="") as f:
        for e in csv.DictReader(f):
            if e["Type"].strip().upper() == "SET PIECE" and "KICK OFF" in e["Subtype"].upper():
                kickoff.setdefault(int(e["Period"]), int(e["Start Frame"]))
    teams = ("Home", "Away")
    person_names, player_teams = [], []
    for team in teams:
        for _, person in tdata[team][0]:
            person_names.append(person)
            player_teams.append(team)
    if len(person_names) != len(set(person_names)):
        raise ValueError(f"{match}: player names collide across teams")
    first_frame = min(tdata["Home"][1][1])
    if first_frame not in tdata["Away"][1][1]:
        raise ValueError(f"{match}: team frames do not align at first observed frame")
    initial_xy = np.full((len(person_names), 1, 2), np.nan, np.float32)
    for team in teams:
        pairs, _ = tdata[team]
        data = tdata[team][1][1][first_frame][1]
        for i, (_, person) in enumerate(pairs):
            initial_xy[person_names.index(person), 0] = data[i]
    initial = _make_section("first_frame", [first_frame], person_names, player_teams,
                            initial_xy, tdata["Home"][1][1][first_frame][2][None, :])
    roster = infer_standard_keepers(initial, player_teams)
    sections = {}
    for period in (1, 2):
        home, away = (tdata[t][1].get(period, {}) for t in teams)
        if not home or not away or set(home) != set(away):
            raise ValueError(f"{match} period {period}: team tracking frames do not align")
        frames = sorted(home)
        if period not in kickoff or kickoff[period] not in home:
            raise ValueError(f"{match} period {period}: no tracked kickoff frame")
        frames = [f for f in frames if f >= kickoff[period]]
        xy_norm = np.full((len(person_names), len(frames), 2), np.nan, np.float32)
        ball_norm = np.full((len(frames), 2), np.nan, np.float32)
        for ti, team in enumerate(teams):
            pairs, data = tdata[team]
            row_ix = {name: person_names.index(name) for _, name in pairs}
            for fi, frame in enumerate(frames):
                time, player_xy, ball_xy = data[period][frame]
                other_time, _, other_ball = tdata[teams[1-ti]][1][period][frame]
                if abs(time - other_time) > 1e-6:
                    raise ValueError(f"{match} period {period} frame {frame}: times disagree")
                if np.isfinite(ball_xy).all() and np.isfinite(other_ball).all() and \
                        np.max(np.abs(ball_xy-other_ball)) > 1e-5:
                    raise ValueError(f"{match} period {period} frame {frame}: duplicate ball tracks disagree")
                if ti == 0:
                    ball_norm[fi] = ball_xy
                for (col, person), pos in zip(pairs, player_xy):
                    xy_norm[row_ix[person], fi] = pos
        sections[period] = _make_section(str(period), frames, person_names, player_teams, xy_norm, ball_norm)
    sheet = {"keepers": roster}
    for team in teams:
        keeper = roster[team][0]
        k = sections[1].persons.index(keeper)
        x0 = sections[1].xy[k, 0, 0]
        x1 = sections[2].xy[k, 0, 0]
        if not np.isfinite((x0, x1)).all() or x0 * x1 >= 0:
            raise ValueError(f"{match}: inferred keeper failed half-switch check for {team}")
    return sections, sheet, events, {"period_kickoff_frames": kickoff, "keeper_source": "first-frame edge inference"}


def infer_standard_keepers(d, teams):
    result, signs = {}, {}
    first_x = d.xy[:, 0, 0]
    for team in sorted(set(teams)):
        candidates = []
        for i, (name, club) in enumerate(zip(d.persons, teams)):
            if club != team or not np.isfinite(first_x[i]):
                continue
            x = float(first_x[i])
            distance = min(abs(x + 52.5), abs(x - 52.5))
            candidates.append((distance, name, 1 if x < 0 else -1))
        candidates.sort()
        if not candidates or candidates[0][0] > 12.0:
            raise ValueError(f"no starting keeper near either goal for {team}")
        if len(candidates) > 1 and candidates[1][0] - candidates[0][0] < 2.0:
            raise ValueError(f"ambiguous starting goalkeeper for {team}: {candidates[:2]}")
        result[team], signs[team] = [candidates[0][1]], candidates[0][2]
    if len(set(signs.values())) != 2:
        raise ValueError(f"the two starting keepers do not defend opposite ends: {signs}")
    return result


def read_epts_match(root: Path, match: str):
    metadata = ET.parse(root / "tracking" / f"{match}_metadata.xml").getroot()
    tags = lambda e: e.tag.rsplit("}", 1)[-1]
    roster, teams, keeper_ids, directions = {}, [], {}, {}
    for e in metadata.iter():
        if tags(e) == "Team":
            tid = e.get("id")
            direction = {p.findtext("Name"): p.findtext("Value") for p in e.iter()
                         if tags(p) == "ProviderParameter"}
            directions[tid] = direction.get("attack_direction_first_half")
            teams.append(tid)
        elif tags(e) == "Player":
            params = {p.findtext("Name"): p.findtext("Value") for p in e.iter()
                      if tags(p) == "ProviderParameter"}
            pid = e.get("id")
            team = e.get("teamId")
            roster[pid] = team
            if params.get("position_type") == "Goalkeeper":
                keeper_ids.setdefault(team, []).append(pid)
    if set(roster.values()) != set(teams) or any(len(keeper_ids.get(t, [])) != 1 for t in teams):
        raise ValueError(f"{match}: metadata lacks one roster goalkeeper per team")
    for team, direction in directions.items():
        if direction not in ("left_to_right", "right_to_left"):
            raise ValueError(f"{match}: invalid first-half attack direction for {team}")
    player_channel = {e.get("id"): e.get("playerId") for e in metadata.iter()
                      if tags(e) == "PlayerChannel"}
    formats = []
    for spec in (e for e in metadata.iter() if tags(e) == "DataFormatSpecification"):
        splits = [c for c in spec if tags(c) == "SplitRegister"]
        slots = []
        for slot in list(splits[0]):
            refs = [r.get("playerChannelId") for r in slot if tags(r) == "PlayerChannelRef"]
            ids = {player_channel.get(ref, "").rsplit("_", 1)[0] for ref in refs}
            if len(ids) != 1 or "" in ids:
                raise ValueError(f"{match}: malformed player slot")
            slots.append(ids.pop())
        if len(slots) != 22:
            raise ValueError(f"{match}: expected 22 tracked player slots, got {len(slots)}")
        formats.append((int(spec.get("startFrame")), int(spec.get("endFrame")), slots))
    formats.sort()
    if not formats:
        raise ValueError(f"{match}: no tracking channel formats")

    event_path = root / "events" / f"{match}_events.json"
    obj = json.loads(event_path.read_text(encoding="utf-8"))
    all_events = obj["data"]
    events = read_epts_events(event_path, match)
    kickoff = {}
    for e in all_events:
        if e.get("type", {}).get("name") == "SET PIECE" and \
                "KICK OFF" in [n.upper() for n in _subtype_names(e.get("subtypes"))]:
            kickoff.setdefault(int(e["period"]), int(e["start"]["frame"]))
    if set(kickoff) != {1, 2}:
        raise ValueError(f"{match}: expected a kickoff in each period")
    first_spec_end = max(end for start, end, _ in formats if end < kickoff[2])
    start = min(kickoff.values())
    end = max(int(spec.get("endFrame")) for spec in metadata.iter() if tags(spec) == "DataFormatSpecification")
    all_persons = list(roster)
    lookup = {p: i for i, p in enumerate(all_persons)}
    frames = np.arange(start, end + 1, dtype=np.int64)
    xy_norm = np.full((len(all_persons), len(frames), 2), np.nan, np.float32)
    ball_norm = np.full((len(frames), 2), np.nan, np.float32)
    formats_i, spec_i = 0, formats[0]
    with (root / "tracking" / f"{match}_tracking.txt").open(encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            chunks = line.rstrip("\r\n").split(":", 2)
            if len(chunks) != 3:
                raise ValueError(f"{match} tracking line {line_no}: expected frame, players, ball")
            frame = int(chunks[0])
            if frame < start or frame > end:
                continue
            while frame > spec_i[1] and formats_i + 1 < len(formats):
                formats_i += 1
                spec_i = formats[formats_i]
            if not spec_i[0] <= frame <= spec_i[1]:
                raise ValueError(f"{match} frame {frame}: no applicable channel specification")
            slots = chunks[1].split(";")
            if len(slots) != len(spec_i[2]):
                raise ValueError(f"{match} frame {frame}: player slot count mismatch")
            fi = frame - start
            for pid, pair in zip(spec_i[2], slots):
                x, y = map(float, pair.split(","))
                if pid in lookup:
                    xy_norm[lookup[pid], fi] = (x, y)
            ball_norm[fi] = tuple(map(float, chunks[2].split(",")))
    sections = {}
    player_teams = [roster[p] for p in all_persons]
    for period, pstart, pend in ((1, kickoff[1], first_spec_end), (2, kickoff[2], end)):
        if pend < pstart:
            raise ValueError(f"{match} period {period}: invalid tracking range")
        lo, hi = pstart - start, pend - start + 1
        sections[period] = _make_section(str(period), list(range(pstart, pend+1)),
                                         all_persons, player_teams, xy_norm[:, lo:hi], ball_norm[lo:hi])
    # Check metadata orientation against the measured keeper at the first period frame.
    for team, pid in ((team, keeper_ids[team][0]) for team in teams):
        i = sections[1].persons.index(pid)
        x = float(sections[1].xy[i, 0, 0])
        sign = -1 if directions[team] == "right_to_left" else 1
        if not np.isfinite(x) or (1 if x < 0 else -1) != sign:
            raise ValueError(f"{match}: roster keeper disagrees with official attack direction")
    sheet = {"keepers": {team: keeper_ids[team] for team in teams}}
    return sections, sheet, events, {"period_kickoff_frames": kickoff, "keeper_source": "roster metadata",
                                    "first_half_attack_direction": directions,
                                    "period1_track_end": first_spec_end}


def validate_source(root: Path):
    result = {}
    for rel, expected in SOURCE_BLOBS.items():
        p = root / rel
        data = p.read_bytes()
        got = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        if got != expected:
            raise ValueError(f"source blob mismatch: {rel}: {got}")
        result[rel] = {"bytes": len(data), "git_blob_sha1": got,
                       "sha256": hashlib.sha256(data).hexdigest()}
    return result


def _past(a, n, fill=np.nan):
    out = np.full_like(a, fill, dtype=np.float64)
    out[n:] = a[:-n]
    return out


def causal_2d(d, keeper, sign):
    ball = rg.to_goal_frame(d.ball.astype(np.float64), sign)
    kp = rg.to_goal_frame(d.xy[keeper].astype(np.float64), sign)
    vel = (ball - _past(ball, 3)) * (FPS / 3)
    kv = (kp - _past(kp, 3)) * (FPS / 3)
    speed = np.linalg.norm(vel, axis=1)
    impulse = np.linalg.norm(vel - _past(vel, 3), axis=1)
    dx = ball[:, 0] - _past(ball[:, 0], 1)
    recent_goalward = rg._window_all(dx < -0.02, 3)
    with np.errstate(divide="ignore", invalid="ignore"):
        projected_y = ball[:, 1] - ball[:, 0] * vel[:, 1] / vel[:, 0]
    gates = {
        "ball_prefix_missing_or_out": rg._window_all((d.status == 1) & np.isfinite(ball).all(axis=1), 7),
        "outside_engagement_area": (ball[:, 0] > 0) & (ball[:, 0] <= 40) & (np.abs(ball[:, 1]) <= 34),
        "no_goalward_strike_impulse": recent_goalward & (vel[:, 0] <= -3) & (speed >= 6) &
                                      (speed <= 45) & (impulse >= 3),
        "line_outside_engagement_corridor": np.abs(projected_y) <= 10,
        "keeper_prefix_missing_or_implausible": (
            rg._window_all(np.isfinite(kp).all(axis=1), 4) & (np.linalg.norm(kv, axis=1) <= 12) &
            (kp[:, 0] >= -0.5) & (kp[:, 0] <= 52.5) & (np.abs(kp[:, 1]) <= 34.5)),
    }
    return gates, {"ball": ball, "velocity": vel, "keeper": kp, "keeper_velocity": kv}


def build_stream(d, team, sheet):
    names = sheet["keepers"][team]
    if len(names) != 1 or names[0] not in d.persons:
        return None
    keeper = d.persons.index(names[0])
    start_x = float(d.xy[keeper, 0, 0])
    if not math.isfinite(start_x) or abs(start_x) < 16.5:
        return None
    sign = 1.0 if start_x < 0 else -1.0
    gates, arrays = causal_2d(d, keeper, sign)
    flags = np.logical_and.reduce(list(gates.values()))
    alerts, last = {}, -10**9
    for f in map(int, np.flatnonzero(flags)):
        if f - last >= REARM:
            alerts[f] = "unmatched"
            last = f
        else:
            alerts[f] = "rearm"
    return {"keeper": keeper, "sign": sign, "arrays": arrays, "gates": gates, "alerts": alerts}


def _events_for_match(root, match):
    if match in ("Sample_Game_1", "Sample_Game_2"):
        return read_standard_events(root / "events" / f"{match}_RawEventsData.csv", match)
    return read_epts_events(root / "events" / f"{match}_events.json", match)


def link_events(sections, sheet, events, streams):
    rows, alert_edges = [], Counter()
    for event in events:
        row = dict(event)
        rows.append(row)
        d = sections.get(row["period"])
        if d is None or not d.start <= row["frame"] < d.start + d.frames:
            row["reason"] = "event_outside_period_tracking"
            continue
        if row["team"] not in sheet["keepers"] or len(sheet["keepers"]) != 2:
            row["reason"] = "event_team_unknown"
            continue
        defence, = set(sheet["keepers"]) - {row["team"]}
        st = streams[row["period"], defence]
        row["defending_team"] = defence
        if st is None:
            row["reason"] = "keeper_missing"
            continue
        dfi = row["frame"] - d.start
        if not row["shooter"] or row["shooter"] not in d.persons:
            row["reason"] = "shooter_untracked"
            continue
        p = d.persons.index(row["shooter"])
        if d.teams[p] != row["team"]:
            row["reason"] = "shooter_team_mismatch"
            continue
        lo, hi = max(0, dfi-LINK_FRAMES), min(d.frames, dfi+LINK_FRAMES+1)
        idx = np.arange(lo, hi)
        dist = np.linalg.norm(d.xy[p, idx] - d.ball[idx], axis=1)
        contacts = idx[np.isfinite(dist) & (dist <= CONTACT_M)]
        if not len(contacts):
            row["reason"] = "no_shooter_ball_contact"
            continue
        edges = [(row["period"], defence, f) for f in st["alerts"]
                 if st["alerts"][f] == "unmatched" and
                 abs(d.start+f-row["frame"]) <= LINK_FRAMES and
                 np.any((f >= contacts) & (f <= contacts+POST_CONTACT_FRAMES))]
        row["edges"] = edges
        row["reason"] = "candidate_link" if edges else "no_causal_alert_near_contact"
        for edge in edges:
            alert_edges[edge] += 1
    shot_edges = Counter(edge for row in rows for edge in row.get("edges", []))
    linked_alerts = set()
    for row in rows:
        edges = row.pop("edges", [])
        if not edges:
            continue
        if len(edges) != 1 or shot_edges[edges[0]] != 1:
            row["reason"] = "ambiguous_link"
            for edge in edges:
                streams[edge[0], edge[1]]["alerts"][edge[2]] = "ambiguous_link"
            continue
        period, team, f = edges[0]
        row["reason"] = "linked"
        row["cutoff"] = f
        row["cutoff_frame"] = sections[period].start + f
        row["block"] = f"{row['match']}:P{period}:{(row['cutoff_frame']-sections[period].start)//(120*FPS):03d}"
        row["start_offset_frames"] = row["cutoff_frame"] - row["frame"]
        row["reciprocal_alert_count"] = alert_edges[edges[0]]
        streams[period, team]["alerts"][f] = "provider_linked"
        linked_alerts.add(edges[0])
    return rows, linked_alerts


def _state(arrays, f):
    return {"ball": [float(arrays["ball"][f, 0]), float(arrays["ball"][f, 1]), 0.0],
            "velocity": [float(arrays["velocity"][f, 0]), float(arrays["velocity"][f, 1]), 0.0],
            "keeper": arrays["keeper"][f].astype(float).tolist(),
            "keeper_velocity": arrays["keeper_velocity"][f].astype(float).tolist()}


def _trajectory_error(d, st, f):
    result = {}
    point = st["arrays"]["ball"][f]
    velocity = st["arrays"]["velocity"][f]
    for horizon in (0.4, 1.0, 2.0):
        j = f + int(round(horizon*FPS))
        if j >= d.frames or not np.isfinite(d.ball[j]).all():
            result[str(horizon)] = None
            continue
        travel = -math.expm1(-DRAG*horizon)/DRAG
        pred = point + travel*velocity
        obs = rg.to_goal_frame(d.ball[j], st["sign"])
        result[str(horizon)] = float(np.linalg.norm(pred-obs))
    return result


def _adverse(label, unresolved=True):
    return int(label == "goal" or (unresolved and label == "unresolved"))


def evaluate_linked(rows, sections, streams):
    scored = []
    for row in rows:
        if row["reason"] != "linked" or row["outcome"] not in ("save", "goal"):
            continue
        d = sections[row["period"]]
        st = streams[row["period"], row["defending_team"]]
        f = row["cutoff"]
        state = _state(st["arrays"], f)
        path = st["arrays"]["keeper"][f:min(len(d.status), f+51)].copy()
        test = rg.DenseSection(d.name, d.start, d.ball[:f+1], d.ball_z[:f+1], d.status[:f+1],
                               d.persons, d.teams, d.xy[:, :f+1])
        gates, prefix_arrays = causal_2d(test, st["keeper"], st["sign"])
        prefix_flags = np.logical_and.reduce(list(gates.values()))
        if f not in np.flatnonzero(prefix_flags):
            raise AssertionError("linked alert not reproduced by truncated-prefix rebuild")
        prefix_state = _state(prefix_arrays, f)
        if prefix_state != state or physics.recommend(prefix_state) != physics.recommend(state):
            raise AssertionError("recommendation used post-cutoff tracking")
        row["prefix_invariance"] = True
        row["recommendation"] = physics.recommend(state)
        row["two_dimensional_ball_error_m"] = _trajectory_error(d, st, f)
        row["simulation_ground_plane_only"] = physics.evaluate(
            state, path, dt=0.01, drag=DRAG, radius=1.0, latency=0.12)
        scored.append(row)
    return scored


def _block_interval(values, seed=20261202, draws=2000):
    groups = {}
    for block, delta in values:
        total, count = groups.get(block, (0.0, 0))
        groups[block] = (total+delta, count+1)
    if len(groups) < 2:
        return None
    g = np.asarray(list(groups.values()), dtype=float)
    ix = np.random.default_rng(seed).integers(len(g), size=(draws, len(g)))
    gain = 100*g[ix, 0].sum(axis=1) / g[ix, 1].sum(axis=1)
    return np.quantile(gain, [0.025, 0.975]).tolist()


def summarize_match(match, rows, alerts, scores):
    all_shots = Counter(r["outcome"] for r in rows)
    reasons = Counter(r["reason"] for r in rows)
    primary = [r for r in scores if r["match"] == match]
    policies = ("hold", "time_to_ball", "shot_line")
    policy_counts, pairs = {}, []
    correct = 0
    errors = {str(h): [] for h in (0.4, 1.0, 2.0)}
    for r in primary:
        s = r["simulation_ground_plane_only"]
        for p in policies:
            label = s["actions"][s["policies"][p]]
            policy_counts.setdefault(p, Counter())[label] += 1
        ref = _adverse(s["actions"][s["policies"]["shot_line"]])
        best = min(_adverse(v) for v in s["actions"].values())
        pairs.append((r["block"], ref-best))
        correct += int((r["outcome"] == "save" and s["replay"] == "save") or
                       (r["outcome"] == "goal" and s["replay"] == "goal"))
        for h, val in r["two_dimensional_ball_error_m"].items():
            if val is not None:
                errors[h].append(val)
    diag = {}
    for p in policies:
        c = policy_counts.get(p, Counter())
        diag[p] = {"n": len(primary), "simulated_goals": c["goal"], "simulated_saves": c["save"],
                   "simulated_off_target": c["off_target"], "unresolved": c["unresolved"],
                   "adverse_unresolved_counted": c["goal"]+c["unresolved"],
                   "adverse_unresolved_benign": c["goal"]}
    simple = diag["shot_line"]["adverse_unresolved_counted"]
    hindsight = sum(min(_adverse(r["simulation_ground_plane_only"]["actions"][a])
                        for a in r["simulation_ground_plane_only"]["actions"]) for r in primary)
    return {"match": match, "shots": len(rows), "shot_outcomes": all_shots, "link_reasons": reasons,
            "emitted_alerts": len(alerts), "linked_shots": reasons["linked"],
            "linked_on_target": len(primary), "ground_plane_exact_event_agreement": f"{correct}/{len(primary)}",
            "mean_trajectory_position_errors_m": {
                h: (float(np.mean(v)) if v else None) for h,v in errors.items()},
            "simulated_policies_ground_plane_only": diag,
            "hindsight_menu_adverse_count": hindsight, "frozen_rule_adverse_count": simple,
            "hindsight_gain_per_100": 100*(simple-hindsight)/len(primary) if primary else None,
            "block_interval_per_100": _block_interval(pairs),
            "unresolved_nonadverse_gain_per_100": (
                100*(diag["shot_line"]["adverse_unresolved_benign"]-
                     sum(min(_adverse(r["simulation_ground_plane_only"]["actions"][a], False)
                             for a in r["simulation_ground_plane_only"]["actions"]) for r in primary))/len(primary)
                if primary else None)}


def _jsonable(obj):
    if isinstance(obj, Counter):
        return dict(obj)
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k,v in obj.items()}
    if isinstance(obj, (tuple,list)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def run(data_root: Path, output: Path, clone: Path):
    if output.exists():
        raise FileExistsError(f"refusing existing run directory {output}")
    output.mkdir(parents=True)
    raw_hashes = validate_source(data_root)
    source_code = {f: hashlib.sha256((clone / "src" / f).read_bytes()).hexdigest()
                   for f in ("shot_stop_extraction.py", "shot_stop_physics.py", "goalkeeper_real_geometry.py")}
    source_code["analysis/metrica_benchmark.py"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    receipt = {"source_commit": COMMIT, "source_files": raw_hashes, "code_sha256": source_code,
               "protocol_sha256": hashlib.sha256((ROOT / "protocol.json").read_bytes()).hexdigest(),
               "no_training": True, "matches": {}}
    all_results, all_rows = {}, []
    for i in (1,2,3):
        match = f"Sample_Game_{i}"
        if i < 3:
            sections, sheet, events, meta = read_standard_match(data_root, match)
        else:
            sections, sheet, events, meta = read_epts_match(data_root, match)
        streams = {}
        alerts = []
        for period, d in sections.items():
            for team in sheet["keepers"]:
                st = build_stream(d, team, sheet)
                streams[period,team] = st
                if st:
                    alerts.extend({"period":period, "team":team, "frame":f, "status":v}
                                  for f,v in st["alerts"].items())
        rows, linked = link_events(sections, sheet, events, streams)
        scores = evaluate_linked(rows, sections, streams)
        result = summarize_match(match, rows, alerts, scores)
        result["tracking"] = meta
        result["keeper_identity_by_team"] = {t: names for t,names in sheet["keepers"].items()}
        result["causal_prefix_checks"] = sum(bool(r.get("prefix_invariance")) for r in scores)
        all_results[match] = _jsonable(result)
        all_rows.extend(_jsonable(r) for r in rows)
        receipt["matches"][match] = {
            "periods": {p: {"first_frame": d.start, "last_frame": d.start+d.frames-1,
                            "rows": d.frames} for p,d in sections.items()},
            "shots": len(rows), "alerts": len(alerts), "linked_alerts": len(linked),
            "evaluated_primary": len(scores)}
        print(match, "shots",len(rows),"alerts",len(alerts),"linked",len(linked),
              "primary",len(scores),flush=True)
    aggregate_rows = [r for r in all_rows if r["outcome"] in ("save","goal")]
    # The per-match slices are independent; never pool shot rows across source matches for inference.
    aggregate = {"matches": all_results, "linked_on_target_total_descriptive_only": len(aggregate_rows),
                 "primary_outcomes_descriptive_only": dict(Counter(r["outcome"] for r in aggregate_rows)),
                 "no_match_level_ci": True}
    (output/"reproducibility.json").write_text(json.dumps(_jsonable(receipt),indent=2,sort_keys=True))
    (output/"private_results.json").write_text(json.dumps(_jsonable(all_rows),indent=2,sort_keys=True))
    (output/"aggregate.json").write_text(json.dumps(_jsonable(aggregate),indent=2,sort_keys=True))
    (output/"protocol.json").write_bytes((ROOT/"protocol.json").read_bytes())
    return aggregate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clone", type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.output, args.clone)


if __name__ == "__main__":
    main()
