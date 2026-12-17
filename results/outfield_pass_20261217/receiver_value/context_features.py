"""New release-only features and a separate measured-trajectory evaluator."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "protocol.json").read_bytes())
sys.path.insert(0, str(HERE.parent / "research_20261214/p2"))
from run import np, observe, point_to_segment_dist


# Each arm adds just one group of columns to its predecessor.
GROUPS = {
    "position": ("passer_x", "receiver_x", "width", "depth_gain", "lateral", "length",
                 "age", "lane", "known_opponents", "known_teammates"),
    "space": ("nearest", "within_five"),
    "pressure": ("gap_lost", "closing_speed"),
    "full": ("outlets", "best_net_gain", "advanced_outlets"),
}
FIELDS = sum(GROUPS.values(), ())
ENDS = {key: FIELDS.index(names[-1]) + 1 for key, names in GROUPS.items()}


def outlets(origin, receiver, teammates, defenders, half):
    """Return net forward gains for feasible second segments, in attack coordinates."""
    delta = teammates - receiver
    valid = (np.all(np.abs(teammates) <= half, axis=1)
             & (delta[:, 0] >= SPEC["outlet_min_forward_m"])
             & (np.linalg.norm(delta, axis=1) <= SPEC["outlet_max_m"]))
    gains = []
    for endpoint in teammates[valid]:
        distances, _ = point_to_segment_dist(defenders, receiver, endpoint)
        if distances.min() > SPEC["radius_m"]:
            gains.append(float(endpoint[0] - origin[0]))
    return gains


def forecast(meta, track, actor, frame, candidates):
    """One feature vector per recently observed candidate. Candidate IDs only index positions."""
    if not track.is_detected[actor, frame] or not np.isfinite(track.xy[actor, frame]).all():
        return {}
    state = observe(meta, track, actor, frame)
    age, vel = state["age_s_now"], state["last_vel"].astype(float)
    current = state["last_xy"] + vel * age[:, None]
    origin = state["ego_pos"].astype(float)
    team = meta.team_ids == meta.team_ids[actor]
    recent = state["known_now"] & (age <= SPEC["max_age_s"])
    opponents = recent & ~team
    if not opponents.any():
        return {}
    friends = recent & team
    friends[actor] = False
    half = np.array([meta.pitch_length, meta.pitch_width]) / 2
    arrival = current + 0.8 * vel
    after = current + 1.2 * vel
    next_ball = current + 1.6 * vel
    result = {}
    for j in candidates:
        if not friends[j] or np.any(np.abs(current[j]) > half) or np.any(np.abs(arrival[j]) > half):
            continue
        endpoint = arrival[j]
        travel = endpoint - origin
        lane, _ = point_to_segment_dist(arrival[opponents], origin, endpoint)
        radial = arrival[opponents] - endpoint
        gaps = np.linalg.norm(radial, axis=1)
        later = np.linalg.norm(after[opponents] - after[j], axis=1)
        closing = -np.sum(radial * (vel[opponents] - vel[j]), axis=1) / np.maximum(gaps, 1e-6)
        local_speed = max(0., float(closing[gaps <= 10].max(initial=0)))
        other = friends.copy()
        other[j] = False
        gains = outlets(origin, endpoint, next_ball[other], next_ball[opponents], half)
        result[j] = np.array([
            origin[0], endpoint[0], abs(endpoint[1]), travel[0], abs(travel[1]),
            np.linalg.norm(travel), age[j], lane.min(), opponents.sum(), friends.sum(),
            gaps.min(), (gaps <= 5).sum(), gaps.min() - later.min(), local_speed,
            len(gains), max([0., *gains]), sum(g >= SPEC["net_gain_m"] for g in gains)
        ], dtype=float)
    return result


def grade(meta, track, actor, frame, target):
    """Evaluation only. Never pass any part of this result to the rankers."""
    if frame + 16 >= track.n_frames:
        return None
    team = meta.team_ids == meta.team_ids[actor]
    sign = meta.attack_sign[track.period][int(meta.team_ids[actor])]
    origin = track.xy[actor, frame].astype(float) * sign
    arrival, after, later = (track.xy[:, frame + dt].astype(float) * sign for dt in (8, 12, 16))
    opponents = [xy[~team & np.isfinite(xy).all(axis=1)] for xy in (arrival, after, later)]
    friends = team & np.isfinite(later).all(axis=1)
    if (not all(len(group) == 11 for group in opponents) or friends.sum() != 11
            or not friends[actor] or not friends[target]
            or not np.isfinite([origin, arrival[target], after[target]]).all()):
        return None
    friends[[actor, target]] = False
    endpoint = arrival[target]
    half = np.array([meta.pitch_length, meta.pitch_width]) / 2
    lane, _ = point_to_segment_dist(opponents[0], origin, endpoint)
    clear = bool(lane.min() > SPEC["radius_m"])
    gap = float(np.linalg.norm(opponents[0] - endpoint, axis=1).min())
    gap_after = float(np.linalg.norm(opponents[1] - after[target], axis=1).min())
    gains = outlets(origin, endpoint, later[friends], opponents[2], half) if np.all(np.abs(endpoint) <= half) else []
    forward = any(g >= SPEC["net_gain_m"] for g in gains)
    return dict(clear=clear, opportunity=clear and forward, outlet=forward,
                space_m=gap, gap_lost_m=gap - gap_after, depth_m=float(endpoint[0] - origin[0]))
