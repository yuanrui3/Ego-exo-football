"""Audit PFF PA release markers, event snapshots and ball proximity for match 3812."""
import argparse
import bz2
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import numpy as np


def xy(record):
    if record and all(isinstance(record.get(k), (int, float)) and math.isfinite(record[k]) for k in ("x", "y")):
        return record["x"], record["y"]


def distance(p, q):
    return math.dist(p, q) if p is not None and q is not None else None


def stats(values):
    data = [v for v in values if v is not None]
    if not data:
        return {"n": 0}
    return {"n": len(data), **{k: round(float(v), 4) for k, v in
                              zip(("min", "p25", "median", "p75", "p90", "max"),
                                  np.quantile(data, (0, .25, .5, .75, .9, 1)))}}


def summarize(rows):
    marked = [r for r in rows if r.get("marker")]
    return {
        "passes": len(rows), "with_pass_marker": len(marked),
        "with_exact_marker_frame_period_and_parent_id": sum(r["marker_ok"] for r in marked),
        "repeated_rows_for_matched_marker": sum(r.get("duplicate_marker",0) for r in marked),
        "nearest_clock_frame_error": stats(r["frame_error"] for r in marked),
        "video_missing": sum(r["video_missing"] for r in rows),
        "marker_video_time_abs_error_ms": stats(r["time_error_ms"] for r in marked),
        "possession_start_to_pass_s": stats(r["possession_duration"] for r in rows),
        "event_time_equals_top_level_end_time": sum(r["event_at_end"] for r in rows),
        "ball_xy_difference_between_event_and_marker_m": stats(r["snap_ball_error"] for r in marked),
        "passer_xy_difference_between_event_and_marker_m": stats(r["snap_passer_error"] for r in marked),
        "ball_to_passer_at_marker_m": stats(r["release_distance"] for r in marked),
        "ball_to_passer_by_tracking_visibility_m": {
            label: stats(r["release_distance"] for r in marked if r["visibility"] == label)
            for label in sorted({r["visibility"] for r in marked})
        },
        "ball_to_passer_by_frame_offset_m": {
            str(off): stats(r["near"].get(off) for r in marked) for off in (-9, -6, -3, 0, 3, 6, 9)
        },
        "unmatched_pass_ids": [r["id"] for r in rows if not r.get("marker")],
    }


def audit(events_path, tracking_path):
    events = json.loads(events_path.read_bytes())
    rows = {}
    windows = defaultdict(list)
    for e in events:
        p, g = e["possessionEvents"], e["gameEvents"]
        if p["possessionEventType"] != "PA":
            continue
        side = "homePlayers" if g["homeTeam"] else "awayPlayers"
        passer = next(v for v in e[side] if v["playerId"] == p["passerPlayerId"])
        if p["nonEvent"] or passer["positionGroupType"] == "GK":
            continue
        key = e["possessionEventId"]
        assert key not in rows and e["gameId"] == 3812
        rows[key] = dict(id=key, period=g["period"], parent=e["gameEventId"],
                         incomplete=p["passOutcomeType"] != "C", open_play=g["setpieceType"] == "O",
                         side=side, shirt=str(passer["jerseyNum"]), xy=xy(passer),
                         ball=xy(next(iter(e["ball"] or []), None)), time=e["eventTime"],
                         video_missing=g["videoMissing"], possession_duration=e["eventTime"]-e["startTime"],
                         event_at_end=e["endTime"] == e["eventTime"], near={})
        center = round(e["eventTime"] * 30000 / 1001)
        for offset in (-9,-6,-3,0,3,6,9):
            windows[center+offset].append((key, offset))
    periods, unique_frames = Counter(), set()
    with bz2.open(tracking_path, "rb") as stream:
        for line in stream:
            f = json.loads(line)
            fn, period = f["frameNum"], f["period"]
            periods[period] += 1
            unique_frames.add((period,fn))
            key = f.get("possession_event_id")
            marked = rows.get(key)
            near = windows.get(fn, [])
            if not near and marked is None:
                continue
            ball = next(iter(f["balls"] or []), {})
            coords = xy(ball)
            targets = [(rows[k], off) for k, off in near if rows[k]["period"] == period]
            if marked is not None:
                targets.append((marked, None))
            for r, off in targets:
                player = next((v for v in f[r["side"]] or [] if str(v["jerseyNum"]) == r["shirt"]), {})
                player_xy = xy(player)
                d = distance(coords, player_xy)
                if off is not None:
                    r["near"][off] = d
                    continue
                if r.get("marker") is not None:
                    if r["marker"] != fn or r["release_distance"] != d:
                        raise ValueError(f"Conflicting duplicate marker for {key}: {fn}")
                    r["duplicate_marker"] = r.get("duplicate_marker",0) + 1
                    continue
                p = f["possession_event"]
                r.update(marker=fn, marker_ok=(period==r["period"] and p["game_id"]==3812
                         and p["possession_event_type"]=="PA" and p["game_event_id"]==r["parent"]
                         and p["start_frame"]==fn), time_error_ms=abs(f["videoTimeMs"]-r["time"]*1000),
                         snap_ball_error=distance(coords,r["ball"]),snap_passer_error=distance(player_xy,r["xy"]),
                         release_distance=d,visibility=f"{player.get('visibility')} player / {ball.get('visibility')} ball")
                r["frame_error"] = abs(round(r["time"] * 30000 / 1001)-fn)
    return {
        "method": "PA; nonEvent false; outfield passer per event snapshot. O marks the open-play subset. Distances use raw XY. Near-marker offsets use nearest 29.97 Hz event-time frame. Embedded marker frame, video time, period and parent game event ID are checked separately.",
        "tracking_rows_by_period": dict(periods),
        "distinct_frame_numbers_by_period": dict(Counter(p for p,_ in unique_frames)),
        "all_outfield": summarize(list(rows.values())),
        "open_play_by_half": {str(p): summarize([r for r in rows.values() if r["open_play"] and r["period"]==p]) for p in (1,2)},
        "failed_open_play": summarize([r for r in rows.values() if r["open_play"] and r["incomplete"]]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events", type=Path)
    parser.add_argument("tracking", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = audit(args.events, args.tracking)
    args.output.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
