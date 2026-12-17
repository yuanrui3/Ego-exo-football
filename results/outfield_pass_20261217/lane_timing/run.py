"""Apply the locked arrival-time rules to the observed passes; write paired results."""
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from lane_timing.geometry import potential_reach, tracked_proximity
from lane_timing.metrics import compare, summarize
from lane_timing.flight_data import load_flights

PROTOCOL = json.loads((HERE / "protocol.json").read_bytes())
SPEED = 6.5
BALL_SPEED = 14.0
LIMIT = 1.8


def encoded(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(type(obj).__name__)


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=encoded, allow_nan=False) + "\n", encoding="utf8")


def straight_estimate(flight):
    start = np.asarray(flight["passer_xy"])
    end = np.asarray(flight["projected_target_xy"])
    delta = end - start
    distance = np.linalg.norm(delta)
    if not np.isfinite(distance) or distance <= 0 or len(flight["known_defender_xy"]) == 0:
        return None
    dt = min(distance / BALL_SPEED, PROTOCOL["primary_window_s"])
    path = np.stack((start, start + dt * BALL_SPEED * delta / distance))
    return potential_reach(np.array([0.0, dt]), path, flight["known_defender_xy"],
                           flight["known_defender_ids"], speed_mps=SPEED)


def score(flight):
    row = {key: flight[key] for key in (
        "match_id", "event_id", "period", "release_frame", "passer_id", "target_id",
        "role_group", "high_pass", "incomplete", "static_clearance_m",
        "launch_ball_gap_m", "stop_reason", "stop_time_s", "next_contact_s", "interruption_after"
    )}
    row["exclusions"] = "|".join(flight["quality_exclusions"])
    row["launch_opponents"] = len(flight["release_defender_xy"])
    if row["exclusions"]:
        return row, None
    times = np.asarray(flight["times_s"])
    primary = times <= PROTOCOL["primary_window_s"] + 1e-9
    t, xy = times[primary], flight["ball_xy"][primary]
    defenders, ids = flight["release_defender_xy"], flight["defender_ids"]
    reach = potential_reach(t, xy, defenders, ids, speed_mps=SPEED)
    allowance = potential_reach(t, xy, defenders, ids, speed_mps=SPEED, radius_m=LIMIT)
    full = potential_reach(times, flight["ball_xy"], defenders, ids, speed_mps=SPEED)
    actual = tracked_proximity(t, xy, flight["defender_xy"][primary], ids)
    straight = straight_estimate(flight)
    if not all((reach, allowance, full, actual)):
        raise ValueError(f"Unexpected empty timing window for {row['match_id']}/{row['event_id']}")
    row.update(primary_duration_s=float(t[-1]), flight_duration_s=float(times[-1]),
               primary_samples=len(t), all_ball_samples_detected=bool(np.all(flight["ball_detected"][primary])),
               reach_margin_s=reach["margin_s"], threat_time_s=reach["time_s"], threat_player_id=reach["defender_id"],
               radius_margin_s=allowance["margin_s"], full_margin_s=full["margin_s"],
               synchronized_gap_m=actual["gap_m"], synchronized_time_s=actual["time_s"],
               release_only_margin_s=straight["margin_s"] if straight else None)
    return row, dict(reach=reach,allowance=allowance,full=full,tracked=actual,release_only=straight)


def paull_case(f, results):
    origin = np.asarray(f["passer_xy"])
    endpoint = np.asarray(f["static_target_xy"])
    heading = endpoint - origin
    length = np.linalg.norm(heading)
    heading /= length
    opponents = np.asarray(f["static_defender_xy"])
    along = np.clip((opponents - origin) @ heading, 0, length)
    feet = origin + along[:,None] * heading
    distances = np.linalg.norm(opponents - feet, axis=1)
    nearest = int(np.nanargmin(distances))
    if abs(distances[nearest]-f["static_clearance_m"]) > 1e-4:
        raise ValueError("Landmark does not match the static grade")
    times, path = np.asarray(f["times_s"]), np.asarray(f["ball_xy"])
    progress = (path-origin) @ heading
    passing = np.flatnonzero(progress >= along[nearest])
    if not len(passing):
        raise ValueError("Ball did not pass the Paull landmark in the observed window")
    j = int(passing[0])
    if j == 0:
        crossed, ball_at_point = float(times[0]), path[0]
    else:
        frac = (along[nearest]-progress[j-1]) / (progress[j]-progress[j-1])
        crossed = float(times[j-1] + frac*(times[j]-times[j-1]))
        ball_at_point = path[j-1] + frac*(path[j]-path[j-1])
    start = f["release_defender_xy"][nearest]
    distance = float(np.linalg.norm(start-feet[nearest]))
    arrival = distance/SPEED
    labels = dict(zip(map(int,f["defender_ids"]),f["defender_names"]))
    return dict(method_results=results,defender_names=labels,landmark_defender_id=int(f["defender_ids"][nearest]),
                landmark_defender_name=labels[int(f["defender_ids"][nearest])],
                landmark_xy_m=feet[nearest],landmark_along_m=along[nearest],static_defender_gap_m=distances[nearest],
                ball_passage_s=crossed,ball_already_past_at_release=j==0,ball_at_passage_xy=ball_at_point,
                ball_distance_to_landmark_at_passage_m=float(np.linalg.norm(ball_at_point-feet[nearest])),
                release_defender_to_landmark_m=distance,defender_arrival_s=arrival,arrival_minus_passage_s=arrival-crossed,
                release_defender_xy_m=start,ball_path_xy_m=path,times_s=times,ball_detected=f["ball_detected"],
                release_all_defenders_xy_m=f["release_defender_xy"],defender_ids=f["defender_ids"],
                tracked_landmark_defender_path_xy_m=f["defender_xy"][:,nearest],passer_xy=origin,
                target_at_check_xy=endpoint,stop_reason=f["stop_reason"])


def quality(rows):
    non_high = [r for r in rows if not r["high_pass"]]
    good = [r for r in non_high if not r["exclusions"]]
    return {"attempted":len(rows), "high":len(rows)-len(non_high), "non_high":len(non_high), "paired":len(good),
            "exclusion_reasons_may_overlap":dict(Counter(reason for r in non_high for reason in r["exclusions"].split("|") if reason)),
            "eligible_stop_reasons":dict(Counter(r["stop_reason"] for r in good)),
            "primary_at_least_0_8_s":sum(r["primary_duration_s"] >= 0.8-1e-9 for r in good),
            "primary_all_ball_detected":sum(r["all_ball_samples_detected"] for r in good)}


def main():
    seven, separate = PROTOCOL["seven"], PROTOCOL["separate"]
    all_rows, case = [], None
    for mid in [*seven, separate]:
        flights = load_flights(mid)
        for flight in flights:
            row, info = score(flight)
            all_rows.append(row)
            if (mid, flight["event_id"]) == (2007721, "8_24"):
                if info is None:
                    raise ValueError(f"Paull failed timing QC: {row['exclusions']}")
                case = paull_case(flight, info)
        print(f"{mid}: {len(flights)} attempted recommendations", flush=True)
    groups = {"seven": [r for r in all_rows if r["match_id"] in seven],
              "separate": [r for r in all_rows if r["match_id"] == separate]}
    if [len(group) for group in groups.values()] != [930,138] or case is None:
        raise ValueError("Original samples did not reproduce")
    columns = list(dict.fromkeys(k for r in all_rows for k in r))
    with (HERE / "per_pass.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream,fieldnames=columns)
        writer.writeheader()
        writer.writerows(all_rows)
    dump(HERE / "paull.json",case)
    result = compare(all_rows,seven,separate)
    result["quality"] = {name:quality(group) for name, group in groups.items()}
    sensitivity = {}
    for name, group in groups.items():
        same_group = [r for r in group if not r["exclusions"]]
        checks = [("with_1_8_m_allowance","radius_margin_s",0,same_group),
                  ("through_2_2_s","full_margin_s",0,same_group),
                  ("synchronized_actual_gap","synchronized_gap_m",LIMIT,same_group),
                  ("release_only","release_only_margin_s",0,same_group),
                  ("all_ball_samples_detected","reach_margin_s",0,[r for r in same_group if r["all_ball_samples_detected"]]),
                  ("complete_0_8_s_window","reach_margin_s",0,[r for r in same_group if r["primary_duration_s"]>=.8-1e-9])]
        sensitivity[name]={label:summarize(subset,field,threshold,False) for label,field,threshold,subset in checks}
    result["sensitivity"] = sensitivity
    result["protocol_sha256"] = hashlib.sha256((HERE/"protocol.json").read_bytes()).hexdigest()
    dump(HERE / "results.json",result)
    print(json.dumps({"pooled":result["pooled"],"gate":result["gate"]},default=encoded),flush=True)


if __name__=="__main__":
    main()
