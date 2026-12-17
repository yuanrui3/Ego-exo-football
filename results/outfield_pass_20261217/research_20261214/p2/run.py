"""Development-only comparison on decision-time reconstructed teammate menus."""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "2"

import numpy as np
import joblib

from bypass import bypass_count, forecast

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1]
ARCHIVE = WORK / "ego_pose_pass_ssl_20261203T051528Z"
PROBE = WORK / "ego_scan_prior_20261208T040349Z"
sys.path[:0] = [str(PROBE), str(ARCHIVE)]
from freeze_run import verify_freeze
from snapshot import movement_headings, snapshot
from src.downstream_pipeline import _lane_kinematic_features, apply_temperature
from src.skillcorner_io import load_or_build_match_cache
from src.visibility_and_pose import point_to_segment_dist

PROTOCOL = json.loads((HERE / "protocol.json").read_text(encoding="utf8"))
ARMS = ("risk", "clearance", "bypass", "combined")
ROLE_GROUPS = {"Central Defender", "Full Back", "Midfield", "Wide Attacker", "Center Forward"}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def observe(meta, pt, actor, fi):
    """Restrict input arrays before computing heading, remembered players or lane features."""
    sl = slice(max(0, fi - 150), fi + 1)
    xy = np.where(pt.is_detected[:, sl, None], pt.xy[:, sl], np.nan)
    ball = np.where(pt.ball_detected[sl, None], pt.ball_xyz[sl], np.nan)
    sign = meta.attack_sign[pt.period][int(meta.team_ids[actor])]
    offset = ball[:, :2] - xy[actor]
    distance = np.linalg.norm(offset, axis=1)
    near = distance <= 2.5
    at_foot = np.where(near[:, None], ball, np.nan)
    heading = movement_headings(xy[actor], at_foot, sign)
    angle = np.arctan2(offset[:, 1], offset[:, 0]) - heading
    seen_ball = near | ((distance <= 50) & (np.abs(np.arctan2(np.sin(angle), np.cos(angle))) <= np.pi / 3))
    restricted = SimpleNamespace(period=pt.period, xy=xy, ball_xyz=at_foot, ball_detected=near)
    state = snapshot(meta, restricted, actor, xy.shape[1] - 1, "movement_causal")
    ticks = np.flatnonzero(seen_ball)
    recent = ticks[ticks >= len(ball) - 15]
    state["ball_known"] = bool(len(recent))
    state["ball_now"] = np.zeros(3, dtype=np.float32)
    state["ball_vel"] = np.zeros(3, dtype=np.float32)
    if len(recent):
        k = recent[-1]
        rotation = np.array([sign, sign, 1], dtype=np.float32)
        state["ball_now"] = ball[k] * rotation
        prev = ticks[(ticks < k) & (ticks >= k - 3)]
        if len(prev):
            p = prev[0]
            state["ball_vel"] = (ball[k] - ball[p]) * rotation / ((k - p) / 10)
    return state


def predict_menu(meta, actor, snap):
    team = meta.team_ids == meta.team_ids[actor]
    ids = np.flatnonzero(team & snap["known_now"] & (np.arange(len(team)) != actor))
    defenders = np.flatnonzero(~team & snap["known_now"])
    if len(ids) < 2 or not len(defenders):
        return None
    origin, xy, velocity, ages = (snap[k] for k in ("ego_pos", "last_xy", "last_vel", "age_s_now"))
    now = xy + ages[:, None] * velocity
    future = np.clip(now + 0.8 * velocity, [-54, -35], [54, 35])
    features, clearance, bypass, outside, offside = [], [], [], [], []
    for j in ids:
        features.append(_lane_kinematic_features(
            origin, snap["ego_vel"], snap["ball_now"], snap["ball_vel"], snap["ball_known"],
            xy[j], velocity[j], bool(snap["vis_now"][j]), float(ages[j]),
            xy[defenders], velocity[defenders], snap["vis_now"][defenders], ages[defenders]
        )[2])
        clearance.append(point_to_segment_dist(future[defenders], origin, future[j])[0].min())
        count, oob = forecast(origin, now[j], velocity[j], now[defenders], velocity[defenders],
                              meta.pitch_length, meta.pitch_width)
        bypass.append(count)
        outside.append(oob)
        offside.append(float(now[j, 0] > max(0, origin[0], np.sort(now[defenders, 0])[-2]) + 1e-6)
                       if len(defenders) == 11 else np.nan)
    return dict(ids=ids, features=features, clearance=np.array(clearance), bypass=np.array(bypass),
                outside=np.array(outside), offside=np.array(offside), n_defenders=len(defenders))


def grade_menu(meta, pt, actor, fi, ids):
    if fi + 8 >= pt.n_frames:
        return None
    sign = meta.attack_sign[pt.period][int(meta.team_ids[actor])]
    a, b = pt.xy[:, fi] * sign, pt.xy[:, fi + 8] * sign
    opp = (meta.team_ids != meta.team_ids[actor]) & np.isfinite(a).all(axis=1) & np.isfinite(b).all(axis=1)
    if opp.sum() != 11 or not np.isfinite(b[ids]).all():
        return None
    clearances = [float(point_to_segment_dist(b[opp], a[actor], b[j])[0].min()) for j in ids]
    counts = [bypass_count(a[actor], b[j], a[opp], b[opp], meta.pitch_length) for j in ids]
    return np.array(clearances) <= 1.8, np.array(counts)


def actual_endpoints(meta, pt, actor, target, fi, next_row):
    if not next_row or next_row["player_id"] != str(meta.player_ids[target]) or next_row["start_type"] != "pass_reception":
        return None, "no_adjacent_target_reception"
    end = int(next_row["frame_start"]) - pt.start_frame
    if not fi < end < pt.n_frames:
        return None, "out_of_bounds_or_same_frame"
    sign = meta.attack_sign[pt.period][int(meta.team_ids[actor])]
    a, b = pt.xy[:, fi] * sign, pt.xy[:, end] * sign
    balls = pt.ball_xyz[[fi, end], :2] * sign
    if (not np.isfinite(balls).all() or not np.isfinite(a[actor]).all() or not np.isfinite(b[target]).all()
            or np.linalg.norm(balls[0] - a[actor]) > 2.5 or np.linalg.norm(balls[1] - b[target]) > 2.5):
        return None, "unverified_ball_endpoint"
    opp = (meta.team_ids != meta.team_ids[actor]) & np.isfinite(a).all(axis=1) & np.isfinite(b).all(axis=1)
    if opp.sum() != 11:
        return None, "opponent_pair_count_other_than_11"
    return bypass_count(balls[0], balls[1], a[opp], b[opp], meta.pitch_length), "graded"


def run_match(mid, model, temperature):
    root = ARCHIVE / "private/raw/matches" / str(mid)
    data = root / f"{mid}_dynamic_events.csv"
    meta_file = root / f"{mid}_match.json"
    cache = ARCHIVE / f"private/cache/matches/{mid}.npz"
    receipt = json.loads((WORK / f"raw_margin_external/receipts/{mid}.json").read_text())
    for path, digest in ((data, receipt["input_sha256"][data.name]), (meta_file, receipt["input_sha256"][meta_file.name]),
                         (cache, receipt["cache_sha256"])):
        if sha(path) != digest:
            raise ValueError(f"Input checksum mismatch: {path}")
    meta, periods = load_or_build_match_cache(mid)
    roles = {p["id"]: p["player_role"] or {} for p in json.loads(meta_file.read_text(encoding="utf8"))["players"]}
    lookup = {str(pid): j for j, pid in enumerate(meta.player_ids)}
    with data.open(encoding="utf8", newline="") as f:
        possessions = [row for row in csv.DictReader(f) if row["event_type"] == "player_possession"]
    possessions.sort(key=lambda r: (int(r["period"]), int(r["frame_start"]), int(r["index"])))
    menus, completed, attr, link_status = [], [], Counter(), Counter()
    for k, row in enumerate(possessions):
        if row["end_type"] != "pass" or row["player_id"] not in lookup:
            continue
        role = roles[int(row["player_id"])]
        if role.get("position_group") not in ROLE_GROUPS or role.get("acronym") in ("GK", "SUB", "", None):
            continue
        attr["outfield_pass_releases"] += 1
        if row["pass_outcome"] not in ("successful", "unsuccessful"):
            attr["offside_or_other_outcome"] += 1
            continue
        p = int(row["period"])
        actor, target = lookup[row["player_id"]], lookup.get(row["player_targeted_id"])
        if target is None or actor == target or meta.team_ids[actor] != meta.team_ids[target] or p not in periods:
            attr["unmapped_target_or_period"] += 1
            continue
        pt = periods[p]
        fi = int(row["frame_end"]) - pt.start_frame
        if not 10 <= fi < pt.n_frames:
            attr["insufficient_prefix_or_bounds"] += 1
            continue
        # Everything concerning next possession or actual target is evaluator-only.
        next_row = possessions[k + 1] if k + 1 < len(possessions) and possessions[k+1]["period"] == row["period"] else None
        if next_row and int(next_row["frame_start"]) <= int(row["frame_end"]):
            next_row = None
        complete = row["pass_outcome"] == "successful"
        actual = None
        if complete:
            actual, reason = actual_endpoints(meta, pt, actor, target, fi, next_row)
            link_status[reason] += 1
            if actual is not None:
                completed.append(actual)
        attr["eligible_labeled_outfield"] += 1
        if not pt.is_detected[actor, fi] or not np.isfinite(pt.xy[actor, fi]).all():
            attr["unobserved_passer"] += 1
            continue
        menu = predict_menu(meta, actor, observe(meta, pt, actor, fi))
        if menu is None:
            attr["insufficient_menu_or_opponent"] += 1
            continue
        intercepted = None
        if next_row and int(next_row["frame_start"]) - int(row["frame_end"]) <= 50:
            intercepted = (next_row["team_id"] != row["team_id"] and next_row["start_type"] == "pass_interception")
        ties = [hashlib.sha256(f"20261214/{mid}/{p}/{fi}/{meta.player_ids[j]}".encode()).digest() for j in menu["ids"]]
        tie_order = np.argsort(np.array(ties, dtype="S32"), kind="stable")
        menus.append(dict(**menu, tie_order=tie_order, target=target, complete=complete, intercepted=intercepted,
                          actual=actual, grades=grade_menu(meta, pt, actor, fi, menu["ids"])))
    risk = apply_temperature(model.predict_proba(np.vstack([m["features"] for m in menus]))[:, 1], temperature)
    i = 0
    records = {arm: [] for arm in ARMS}
    for m in menus:
        n = len(m["ids"])
        success = 1 - risk[i:i + n]
        i += n
        scores = dict(risk=success, clearance=m["clearance"], bypass=m["bypass"], combined=success * m["bypass"])
        target = np.flatnonzero(m["ids"] == m["target"])
        for arm in ARMS:
            order = m["tie_order"][np.argsort(-scores[arm][m["tie_order"]], kind="stable")]
            j = order[0]
            picked = m["ids"][j] == m["target"]
            grade = m["grades"]
            row = dict(agreement_all=int(picked), outside_scenario_rate=m["outside"][j],
                       positional_offside=m["offside"][j], projected_bypass=m["bypass"][j])
            if len(target):
                row.update(receiver_top1=int(picked), receiver_rr=1/(1 + np.flatnonzero(order == target[0])[0]))
            if grade is not None:
                blocked, counts = grade
                row.update(blocked=int(blocked[j]), proxy_bypass=float(counts[j]),
                           clear_bypass_yield=float(counts[j] * (not blocked[j])),
                           discordant_blocked=int(blocked[j]) if blocked.any() and not blocked.all() else np.nan)
            if picked:
                row["observed_incomplete"] = int(not m["complete"])
                if m["intercepted"] is not None:
                    row["observed_interception"] = int(m["intercepted"])
            records[arm].append(row)
    if i != len(risk):
        raise AssertionError("risk/menu alignment")
    linked = [m for m in menus if m["actual"] is not None and m["target"] in m["ids"]]
    errors = [m["bypass"][np.flatnonzero(m["ids"] == m["target"])[0]] - m["actual"] for m in linked]
    summary = dict(attrition=dict(attr), issued=len(menus), menu_options=sum(len(m["ids"]) for m in menus),
                   retrospective_link=dict(link_status), completed_bypass_histogram=dict(Counter(completed)),
                   forecast_vs_completed=dict(n=len(errors), zero_baseline_absolute_error_sum=sum(m["actual"] for m in linked),
                                              absolute_error_sum=float(np.sum(np.abs(errors))),
                                              signed_error_sum=float(np.sum(errors))),
                   arms={arm: totals(rows) for arm, rows in records.items()})
    return summary


def totals(rows):
    counts = defaultdict(lambda: [0., 0])
    for row in rows:
        for key, v in row.items():
            if np.isfinite(v):
                counts[key][0] += float(v)
                counts[key][1] += 1
    return {k: dict(sum=s, n=n, mean=s/n) for k, (s, n) in sorted(counts.items())}


def aggregate(games):
    pooled = {}
    for arm in ARMS:
        pooled[arm] = {}
        for key in games[0]["arms"][arm]:
            vals = [g["arms"][arm][key] for g in games]
            s, n = sum(v["sum"] for v in vals), sum(v["n"] for v in vals)
            pooled[arm][key] = dict(mean=s/n, n=n, sum=s)
    return pooled


def main():
    start = time.perf_counter()
    original_dev = json.loads((ARCHIVE / "protocol.json").read_text())["cohort_split"]["development"]
    if PROTOCOL["development"] != original_dev or original_dev != [1986691, 1996436, 2006229]:
        raise ValueError("Expected exactly the original development cohort")
    verify_freeze()
    path = PROBE / "private/downstream/probes.joblib"
    model, temperature = joblib.load(path)["cv_physics_hgb"]
    games = {}
    for mid in original_dev:
        games[mid] = run_match(mid, model, temperature)
        print(f"{mid}: {games[mid]['issued']} decisions", flush=True)
    groups = list(games.values())
    pooled = aggregate(groups)
    intervals = {}
    for key in ("agreement_all", "receiver_top1", "receiver_rr", "blocked", "clear_bypass_yield"):
        values = []
        for sample in itertools.product(groups, repeat=len(groups)):
            summary = aggregate(sample)
            values.append(summary["combined"][key]["mean"] - summary["risk"][key]["mean"])
        intervals[key] = dict(delta=pooled["combined"][key]["mean"]-pooled["risk"][key]["mean"],
                              match_bootstrap_95_percentile=np.quantile(values, [.025, .975]).tolist())
    output = dict(development=original_dev, seed=20261214, input_model_sha256=sha(path),
                  protocol_sha256=sha(HERE / "protocol.json"), seconds=time.perf_counter()-start,
                  per_match=games, pooled=pooled, combined_minus_risk=intervals)
    (HERE / "metrics.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
