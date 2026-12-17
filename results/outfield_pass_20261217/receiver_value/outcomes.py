"""Retrospective labels for the first receiver's next action on a recorded pass."""
from collections import defaultdict
import csv
import math


WINDOW = 50  # five seconds at 10 Hz


def possession_links(path):
    periods = defaultdict(list)
    with open(path, encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["event_type"] == "player_possession":
                periods[row["period"]].append(row)
    links = {}
    for rows in periods.values():
        rows.sort(key=lambda r: (int(r["frame_start"]), int(r["index"])))
        padded = rows + [None, None]
        for i, row in enumerate(rows):
            if row["event_id"] in links:
                raise ValueError("Duplicate player possession event ID")
            links[row["event_id"]] = (row, padded[i + 1], padded[i + 2])
    return links


def reception(passer, receiver):
    return (receiver is not None and receiver["period"] == passer["period"]
            and receiver["team_id"] == passer["team_id"]
            and receiver["start_type"] == "pass_reception"
            and bool(passer["player_targeted_id"])
            and passer["player_targeted_id"] == receiver["player_id"]
            and receiver["player_id"] != passer["player_id"]
            and not passer["game_interruption_after"] and not receiver["game_interruption_before"]
            and 0 <= int(receiver["frame_start"]) - int(passer["frame_end"]) <= WINDOW)


def continuation(link, meta, pt):
    """Return a binary factual outcome, or None when the sequence cannot be verified."""
    first, receiver, third = link
    if first["end_type"] != "pass" or first["pass_outcome"] not in ("successful", "unsuccessful"):
        return None, "unknown_first_pass"
    if first["pass_outcome"] == "unsuccessful":
        return 0, "first_incomplete"
    if not reception(first, receiver):
        return None, "unlinked_first_reception"
    held = int(receiver["frame_end"]) - int(receiver["frame_start"])
    if held < 0:
        return None, "invalid_control_interval"
    if held > WINDOW:
        return 0, "slow_control"
    action = receiver["end_type"]
    if action == "shot":
        return 1, "shot"
    if action in {"possession_loss", "clearance", "foul_suffered", "foul_committed"}:
        return 0, "other_action"
    if action != "pass" or receiver["pass_outcome"] not in ("successful", "unsuccessful"):
        return None, "unknown_second_action"
    if receiver["pass_outcome"] == "unsuccessful":
        return 0, "second_incomplete"
    if not reception(receiver, third):
        return None, "unlinked_second_reception"
    if third["player_id"] == first["player_id"]:
        return 0, "return_pass"

    start = int(first["frame_end"]) - pt.start_frame
    end = int(third["frame_start"]) - pt.start_frame
    if int(first["period"]) != pt.period or not 0 <= start <= end < pt.n_frames:
        return None, "outside_half"
    indices = {str(pid): i for i, pid in enumerate(meta.player_ids)}
    if first["player_id"] not in indices or third["player_id"] not in indices:
        return None, "unmapped_player"
    x0 = float(pt.xy[indices[first["player_id"]], start, 0])
    x1 = float(pt.xy[indices[third["player_id"]], end, 0])
    if not (math.isfinite(x0) and math.isfinite(x1)):
        return None, "missing_position"
    sign = meta.attack_sign[pt.period][int(first["team_id"])]
    if sign * (x1 - x0) >= 10:
        return 1, "progressive_continuation"
    return 0, "short_of_progress"
