"""Load the frozen ranker's actually attempted recommendations and their observed flight prefixes.

Times are relative to the provider's pass release at 10 Hz. Positions use attack-right metres.
No post-contact, off-pitch or nonfinite ball sample enters the returned flight path. Player-control
annotations bound the path but do not identify physical foot contact to sub-frame precision.
"""
from collections import defaultdict
import csv
from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np

WORK = Path(__file__).resolve().parents[1]
STUDY = WORK / "raw_margin_external"
SEPARATE = 2006363
FPS = 10
sys.path.insert(0, str(STUDY))
from extract import build_causal_memory_snapshot, load_or_build_match_cache, load_pass_events, paths, project
from summarize import digest, read_lock, score_row


def read(path):
    return json.loads(path.read_bytes())


def verified_inputs(mid):
    lock, mids = read_lock()
    if mid == SEPARATE:
        run = WORK / "raw_margin_match_2006363"
        source = WORK / "outfield_fresh_match_20261208T044550Z"
        result = read(run / "results.json")
        source_file = source / "source_receipt.json"
        raw = source / "private/raw"
        cache = source / "private/cache" / result["source_sha256"]
        wanted = {k: v["sha256"] for k, v in read(source_file)["files"].items()}
        if (digest(source_file) != result["source_sha256"]
                or digest(run / "results.json") != read(run / "verification.json")["results_sha256"]
                or result["rules"]["original_margin_at_least_m"] != lock["cutoff_m"]):
            raise ValueError("Separate fixture freeze mismatch")
        menu_hash = result["menu_sha256"]
        attempted = read(run / "observed_passes.json")["counts"]["attempted"]
    elif mid in mids:
        run = STUDY
        raw, cache = paths(mid)
        receipt = read(run / "receipts" / f"{mid}.json")
        result = read(run / "results.json")
        wanted = receipt["input_sha256"]
        menu_hash = result["evaluation_file_sha256"][str(mid)]
        if (digest(cache / "matches" / f"{mid}.npz") != receipt["cache_sha256"]
                or receipt["output_sha256"] != menu_hash or digest(run / "cutoff.json") != result["cutoff_sha256"]):
            raise ValueError("Seven-match freeze mismatch")
        attempted = read(run / "attempted_picks.json")["by_match"][str(mid)]["attempted"]
    else:
        raise ValueError(f"Unknown evaluation fixture {mid}")
    menu = run / "private" / f"{mid}.jsonl"
    directory = raw / "matches" / str(mid)
    if not (cache / "matches" / f"{mid}.npz").is_file() or digest(menu) != menu_hash:
        raise ValueError(f"Missing cache or changed menu for {mid}")
    if any(digest(directory / name) != expected for name, expected in wanted.items()):
        raise ValueError(f"Raw event, tracking or roster file changed for {mid}")
    return raw, cache, directory, menu, lock["cutoff_m"], attempted


def possession_boundaries(mid, directory, tracks):
    by_period = defaultdict(list)
    with (directory / f"{mid}_dynamic_events.csv").open(encoding="utf8", newline="") as stream:
        for r in csv.DictReader(stream):
            if r["event_type"] == "player_possession":
                by_period[int(r["period"])].append((int(r["frame_start"]),int(r["index"]),
                                                    r["event_id"],r["game_interruption_after"]))
    bounds = {}
    for items in by_period.values():
        items.sort()
        for i, (_, _, eid, interruption) in enumerate(items):
            bounds[eid] = (items[i+1][0] if i+1 < len(items) else None, interruption)
    # The historical dense cache retains team possession but omits the raw per-frame controller.
    controllers = {period: np.zeros(track.n_frames, dtype=np.int64) for period, track in tracks.items()}
    with (directory / f"{mid}_tracking_extrapolated.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            raw = json.loads(line)
            period = raw.get("period")
            if period not in tracks:
                continue
            index = int(raw["frame"]) - tracks[period].start_frame
            if 0 <= index < len(controllers[period]):
                controllers[period][index] = (raw.get("possession") or {}).get("player_id") or 0
    return bounds, controllers


def flight_window(track, fi, ctrl, passer_id, next_csv, pitch, cap):
    remaining = track.n_frames - fi
    csv_offset = None if next_csv is None else next_csv - (track.start_frame + fi)
    stop = min(cap+1, remaining)
    reason = "period_end" if remaining <= cap else "horizon"
    if csv_offset is not None and csv_offset <= stop:
        stop, reason = max(0, csv_offset), "next_csv_possession"
    # An uninterrupted release-player assignment is not a *new* control; reassignment after
    # a free frame or to another player ends the window. A different controller at launch is ambiguous.
    free_seen = False
    raw_contact = None
    for offset in range(min(remaining, cap+1)):
        pid = int(ctrl[fi+offset])
        if pid and (pid != passer_id or free_seen):
            raw_contact = offset
            break
        if not pid:
            free_seen = True
    if raw_contact is not None and raw_contact <= stop:
        stop, reason = raw_contact, "new_tracking_controller"
    for offset in range(stop):
        xy = track.ball_xyz[fi+offset, :2]
        if not np.isfinite(xy).all():
            stop, reason = offset, "missing_ball"
            break
        if np.any(np.abs(xy) > pitch / 2):
            stop, reason = offset, "ball_outside_pitch"
            break
    contacts = [v for v in (csv_offset, raw_contact) if v is not None]
    return stop, reason, (max(0,min(contacts))/FPS if contacts else None)


def make_flight(mid, meta, track, event, row, names, control, boundary, cap):
    fi, pi, ti = event["fi"], event["passer_idx"], event["target_idx"]
    passer_id, target_id = int(meta.player_ids[pi]), int(meta.player_ids[ti])
    team = event["team_id"]
    sign = meta.attack_sign[event["period"]][team]
    pitch = np.asarray([meta.pitch_length, meta.pitch_width], dtype=float)
    opp_mask = meta.team_ids != team
    defenders = np.flatnonzero(opp_mask & np.isfinite(track.xy[:, fi]).all(axis=1))
    next_csv, interruption = boundary
    count, reason, contact = flight_window(track, fi, control, passer_id, next_csv, pitch, cap)
    interval = slice(fi,fi+count)
    origin = track.xy[pi, fi].astype(float) * sign
    release_ball = track.ball_xyz[fi, :2].astype(float) * sign
    gap = float(np.linalg.norm(origin-release_ball)) if np.isfinite(release_ball).all() else None
    exclusions = []
    if gap is None:
        exclusions.append("release_ball_missing")
    elif gap > 2.5:
        exclusions.append("release_ball_far")
    if len(defenders) != 11:
        exclusions.append("defender_count")
    if count < 2:
        exclusions.append("no_ball_segment")
    snap = build_causal_memory_snapshot(meta, track, pi, fi, mode="movement_causal")
    if not snap["known_now"][ti]:
        raise ValueError(f"Unknown target on issued release {mid}/{event['event_id']}")
    known = np.flatnonzero(opp_mask & snap["known_now"])
    known_xy = np.clip(snap["last_xy"][known] + snap["last_vel"][known]*snap["age_s_now"][known,None],
                       [-54.,-35.],[54.,35.])
    projected_target = project(snap["last_xy"][[ti]],snap["last_vel"][[ti]],snap["age_s_now"][[ti]])[0]
    if not np.allclose(origin,snap["ego_pos"]):
        raise ValueError("Causal and measured coordinate systems differ")
    return dict(match_id=mid,event_id=event["event_id"],period=event["period"],release_frame=event["frame_end"],
                passer_id=passer_id,target_id=target_id,passer_name=names[passer_id],target_name=names[target_id],
                role_group=row["role_group"],high_pass=bool(event["high_pass"]),incomplete=bool(event["incomplete"]),
                static_clearance_m=float(row["chosen_true_clearance_m"]),static_blocked=bool(row["blocked"]),
                times_s=np.arange(count,dtype=float)/FPS, ball_xy=track.ball_xyz[interval,:2].astype(float)*sign,
                ball_z=track.ball_xyz[interval,2].astype(float), ball_detected=track.ball_detected[interval].copy(),
                release_defender_xy=track.xy[defenders,fi].astype(float)*sign,
                defender_ids=meta.player_ids[defenders].copy(),
                defender_names=[names[int(pid)] for pid in meta.player_ids[defenders]],
                defender_xy=track.xy[defenders,interval].transpose(1,0,2).astype(float)*sign,
                defender_detected=track.is_detected[defenders,interval].T.copy(),
                static_target_xy=track.xy[ti,fi+8].astype(float)*sign,
                static_defender_xy=track.xy[defenders,fi+8].astype(float)*sign,
                passer_xy=origin,target_xy=track.xy[ti,fi].astype(float)*sign,release_ball_xy=release_ball,
                known_defender_xy=known_xy,known_defender_ids=meta.player_ids[known].copy(),
                projected_target_xy=projected_target, pitch_size_m=pitch,launch_ball_gap_m=gap,
                quality_exclusions=exclusions,stop_reason=reason,next_contact_s=contact,
                stop_time_s=(cap/FPS if reason=="horizon" else count/FPS),
                interruption_after=interruption)


@lru_cache(maxsize=8)
def load_flights(match_id, max_seconds=2.2):
    """Every attempted frozen recommendation, including excluded rows. Arrays include release, t=0."""
    mid = int(match_id)
    cap = round(max_seconds*FPS)
    if cap <= 0 or not np.isclose(cap/FPS,max_seconds):
        raise ValueError("Flight horizon must be a positive multiple of 0.1 seconds")
    raw, cache, directory, menu, cutoff, expected = verified_inputs(mid)
    meta, tracks = load_or_build_match_cache(mid,raw_dir=raw,cache_dir=cache)
    events, _ = load_pass_events(mid,meta,tracks,raw_dir=raw)
    bounds, controls = possession_boundaries(mid,directory,tracks)
    names = {p["id"]:p["short_name"] for p in read(directory/f"{mid}_match.json")["players"]}
    flights = []
    with menu.open(encoding="utf8") as stream:
        for row, event in zip(map(json.loads,stream),events,strict=True):
            identity = (mid,event["event_id"],event["period"],event["frame_end"],int(meta.player_ids[event["passer_idx"]]))
            if identity != (row["match_id"],row["event_id"],row["period"],row["frame"],row["passer_id"]):
                raise ValueError("Archived release identity differs from source possession")
            choice = score_row(row,cutoff)
            if choice["issued"] and choice["issued_player_id"] == int(meta.player_ids[event["target_idx"]]):
                if row["blocked"] is None:
                    raise ValueError("An attempted recommendation has no saved static grade")
                period = event["period"]
                flights.append(make_flight(mid,meta,tracks[period],event,row,names,controls[period],
                                           bounds[event["event_id"]],cap))
    if len(flights) != expected:
        raise ValueError(f"Expected {expected} frozen picks actually attempted in {mid}, found {len(flights)}")
    return flights
