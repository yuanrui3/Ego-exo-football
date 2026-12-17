"""Immutable source checks and separate causal inputs and retrospective grades."""
from __future__ import annotations
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
WORK = HERE.parent
PRIVATE = HERE / "private"
sys.path[:0] = [str(WORK / "research_20261214/p2"), str(WORK / "raw_margin_external")]
from run import (np, observe, sha, verify_freeze, ARCHIVE, PROBE, ROLE_GROUPS,
                 _lane_kinematic_features, point_to_segment_dist, load_or_build_match_cache)
from extract import load_pass_events, build_causal_memory_snapshot, paths
import physics
import tactics
from value_labels import make_labels

PROTOCOL = HERE / "protocol.json"
SPEC = json.loads(PROTOCOL.read_bytes())
LOCK = json.loads((WORK / "research_20261214/p0/baseline_lock.json").read_bytes())["sha256_inventory"]
SPLITS = ("fit", "development", "replay")
CV = tuple(f"cv_{i:02d}" for i in range(36))


def check(p):
    key = p.relative_to(WORK).as_posix()
    if sha(p) != LOCK[key]["sha256"]:
        raise ValueError(f"Archive input changed: {key}")


def validate():
    if sha(PROTOCOL) != "94a76878669bf6a7ff0927b77ee06e46dffe30ef8a62a92c52469a74bfa89a2d":
        raise ValueError("Original experiment specification changed")
    for path in (ARCHIVE / "protocol.json", PROBE / "freeze.json", PROBE / "private/downstream/probes.joblib",
                 WORK / "raw_margin_external/protocol.json"):
        check(path)
    verify_freeze()
    original = json.loads((ARCHIVE / "protocol.json").read_bytes())["cohort_split"]
    extra = json.loads((WORK / "raw_margin_external/protocol.json").read_bytes())
    if (any(SPEC[k] != original[k] for k in SPLITS[:2]) or SPEC["replay"] != extra["evaluation_matches"]
            or SPEC["closed"] != original["sealed_test"] + [extra["previous_single_external_match_excluded"]]
            or len(set(sum((SPEC[k] for k in (*SPLITS, "closed")), []))) != 20):
        raise ValueError("Split mismatch")


def files(mid):
    if not any(mid in SPEC[g] for g in SPLITS):
        raise ValueError("Match is outside study")
    if mid in SPEC["fit"]:
        raw, cache = ARCHIVE / "private/raw", ARCHIVE / "private/cache"
    else:
        raw, cache = paths(mid)
    folder = raw / f"matches/{mid}"
    return raw, cache, [folder / f"{mid}_match.json", folder / f"{mid}_dynamic_events.csv",
                        cache / f"matches/{mid}.npz"]


def fingerprint():
    deps = [PROTOCOL, Path(__file__), HERE / "physics.py", HERE / "tactics.py", HERE / "value_labels.py",
            WORK / "receiver_value/outcomes.py", WORK / "research_20261214/p2/run.py",
            WORK / "research_20261214/p2/bypass.py", PROBE / "snapshot.py",
            ARCHIVE / "src/skillcorner_io.py", ARCHIVE / "src/downstream_pipeline.py",
            ARCHIVE / "src/visibility_and_pose.py", WORK / "raw_margin_external/extract.py"]
    return {p.relative_to(WORK).as_posix(): sha(p) for p in deps}


def cv_row(s, j, opponent):
    known = s["known_now"][j]
    return _lane_kinematic_features(
        s["ego_pos"], s["ego_vel"], s["ball_now"], s["ball_vel"], s["ball_known"],
        s["last_xy"][j] if known else s["ego_pos"] + np.array([12., 0.], np.float32),
        s["last_vel"][j] if known else np.zeros(2, np.float32),
        bool(s["vis_now"][j]) if known else False, float(s["age_s_now"][j]) if known else 15.,
        s["last_xy"][opponent], s["last_vel"][opponent], s["vis_now"][opponent],
        s["age_s_now"][opponent])[2]


def candidates(meta, pt, actor, fi, query=None):
    """No event object, outcome, forecast grade or future array is passed to the models."""
    if fi < 0 or not pt.is_detected[actor, fi] or not np.isfinite(pt.xy[actor, fi]).all():
        return {}, "actor"
    s = observe(meta, pt, actor, fi)
    own = meta.team_ids == meta.team_ids[actor]
    recent = s["known_now"] & (s["age_s_now"] <= 1.)
    defenders = recent & ~own
    if not defenders.any():
        return {}, "opponents"
    teammates = recent & own
    teammates[actor] = False
    v = s["last_vel"].astype(float)
    now = s["last_xy"] + v * s["age_s_now"][:, None]
    start = s["ego_pos"].astype(float)
    d, dv = now[defenders], v[defenders]
    half = np.array([meta.pitch_length, meta.pitch_width]) / 2
    result = {}
    for j in np.flatnonzero(teammates):
        if query is not None and j != query:
            continue
        end = now[j] + .8 * v[j]
        if np.any(np.abs(now[j]) > half) or np.any(np.abs(end) > half):
            continue
        others = teammates.copy()
        others[j] = False
        cv = cv_row(s, j, s["known_now"] & ~own)
        lane = float(point_to_segment_dist(d + .8 * dv, start, end)[0].min())
        row = dict(zip(CV, cv.tolist(), strict=True))
        row.update(distance=float(np.linalg.norm(now[j] - start)), lane=lane)
        row.update(physics.features(start, now[j], v[j], d, dv))
        row.update(tactics.features(start, now[j], v[j], now[others], v[others], d, dv, half))
        if not np.isfinite(list(row.values())).all():
            raise ValueError("Invalid release features")
        result[int(j)] = row
    return result, "available" if result else "receivers"


def retrospective(meta, pt, actor, fi, ids):
    """Grade both distances on identical paths, leaving missing data missing."""
    result = np.full((len(ids), 3), np.nan)
    if fi + 8 >= pt.n_frames:
        return result
    own = meta.team_ids == meta.team_ids[actor]
    direction = meta.attack_sign[pt.period][int(meta.team_ids[actor])]
    p = pt.xy[actor, fi].astype(float) * direction
    first = pt.xy[:, fi+8].astype(float) * direction
    opponents = first[~own & np.isfinite(first).all(axis=1)]
    if len(opponents) != 11:
        return result
    for i, j in enumerate(ids):
        if np.isfinite(first[j]).all():
            result[i, 0] = point_to_segment_dist(opponents, p, first[j])[0].min() > 1.8
    if fi + 16 >= pt.n_frames:
        return result
    last = pt.xy[:, fi+16].astype(float) * direction
    active = np.isfinite(last).all(axis=1)
    allies = active & own
    defenders = last[active & ~own]
    if allies.sum() != 11 or len(defenders) != 11 or not allies[actor]:
        return result
    half = np.array([meta.pitch_length, meta.pitch_width]) / 2
    for i, j in enumerate(ids):
        if not np.isfinite(result[i, 0]) or not allies[j]:
            continue
        result[i, 1:] = 0
        if not result[i, 0] or (np.abs(first[j]) > half).any():
            continue
        other = allies.copy()
        other[[actor, j]] = False
        for endpoint in last[other]:
            if ((np.abs(endpoint) > half).any() or endpoint[0] - p[0] < 10
                    or endpoint[0] - first[j, 0] < 5):
                continue
            length = np.linalg.norm(endpoint - first[j])
            if length <= 35 and point_to_segment_dist(defenders, first[j], endpoint)[0].min() > 1.8:
                result[i, 2] = 1
                if length <= 25:
                    result[i, 1] = 1
                    break
    return result


def verify_prefix(meta, pt, actor, fi, original):
    crop = SimpleNamespace(period=pt.period, xy=pt.xy[:, :fi+1].copy(),
        ball_xyz=pt.ball_xyz[:fi+1].copy(), is_detected=pt.is_detected[:, :fi+1],
        ball_detected=pt.ball_detected[:fi+1])
    crop.xy[~crop.is_detected] = 7777
    crop.ball_xyz[~crop.ball_detected] = 3333
    masked, _ = candidates(meta, crop, actor, fi)
    if original != masked:
        raise ValueError("Feature depends on censored positions or future frames")


def prepare(mid):
    start = time.perf_counter()
    raw, cache, required = files(mid)
    for path in required:
        check(path)
    receipt = dict(code=fingerprint(), inputs={p.relative_to(WORK).as_posix(): sha(p) for p in required})
    target_file = PRIVATE / f"{mid}.npz"
    summary = PRIVATE / f"{mid}.json"
    if target_file.exists() and summary.exists():
        previous = json.loads(summary.read_bytes())
        if previous["receipt"] == receipt and previous["sha256"] == sha(target_file):
            return f"{mid} verified cached features"
    meta, periods = load_or_build_match_cache(mid, raw_dir=raw, cache_dir=cache)
    events, _ = load_pass_events(mid, meta, periods, raw_dir=raw)
    roles = {p["id"]: p["player_role"] or {} for p in json.loads(required[0].read_bytes())["players"]}
    mid_fit = mid in SPEC["fit"]
    flow = Counter(retained=len(events))
    x, ix, receivers, truth, historical, metadata, early = [], [], [], [], [], [], []
    columns = None
    for event in events:
        actor, fi = event["passer_idx"], event["fi"]
        role = roles[int(meta.player_ids[actor])]
        if role.get("position_group") not in ROLE_GROUPS or role.get("acronym") in ("GK", "SUB", "", None):
            continue
        pt = periods[event["period"]]
        q = event["target_idx"]
        row_id = len(metadata)
        metadata.append(event)
        flow["outfield"] += 1
        # Fit evaluates only recorded actions. Evaluation generates every supported lane blind.
        rows, status = candidates(meta, pt, actor, fi, q if mid_fit else None)
        if not mid_fit and rows and flow["prefix_checks"] < 12:
            verify_prefix(meta, pt, actor, fi, rows)
            flow["prefix_checks"] += 1
        if not mid_fit:
            hist = build_causal_memory_snapshot(meta, pt, actor, fi, mode="movement_causal")
            historical.append(cv_row(hist, q, hist["known_now"] & (meta.team_ids != meta.team_ids[actor])))
            truth.extend(retrospective(meta, pt, actor, fi, list(rows)))
            flow["menus"] += int(len(rows) >= 2)
        if q not in rows:
            flow["missing_" + ("receivers" if status == "available" else status)] += 1
        else:
            flow["attempts"] += 1
        earlier = candidates(meta, pt, actor, fi-2, q)[0].get(q) if q in rows and not mid_fit else None
        for j, features in rows.items():
            if columns is None:
                columns = tuple(features)
            if tuple(features) != columns:
                raise ValueError("Inconsistent feature order")
            ix.append(row_id)
            receivers.append(j)
            x.append(list(features.values()))
            if not mid_fit:
                early.append(list(earlier.values()) if j == q and earlier else [np.nan]*len(columns))
    # Never copy labels into the candidate feature matrix.
    labels = make_labels(required[1], meta, periods)
    event_data = {k: np.asarray([e[k] for e in metadata]) for k in
                  ("event_id","target_idx","incomplete","high_pass","period","fi","passer_idx")}
    for k in next(iter(labels.values())):
        event_data[k] = np.array([labels[e["event_id"]][k] for e in metadata], dtype=float)
    if not np.array_equal(1-event_data["first_complete"], event_data["incomplete"]):
        raise ValueError("Event label mismatch")
    if len(set(event_data["event_id"])) != len(metadata):
        raise ValueError("Duplicate pass")
    tmp = target_file.with_suffix(".tmp.npz")
    np.savez(tmp, columns=columns, x=np.asarray(x), ix=ix, receivers=receivers, truth=truth,
             historical=historical, early=early, **event_data)
    tmp.replace(target_file)
    summary.write_text(json.dumps(dict(receipt=receipt, flow=flow, sha256=sha(target_file),
        seconds=round(time.perf_counter()-start, 2)),indent=2)+"\n",encoding="utf8")
    return f"{mid}: {dict(flow)} in {time.perf_counter()-start:.1f} s"


def read(mid):
    _, _, required = files(mid)
    summary = json.loads((PRIVATE / f"{mid}.json").read_bytes())
    path = PRIVATE / f"{mid}.npz"
    if summary["sha256"] != sha(path) or summary["receipt"]["code"] != fingerprint():
        raise ValueError(f"Stale or unverified features for {mid}")
    for f in required:
        check(f)
    with np.load(path, allow_pickle=False) as f:
        data = dict(f)
    return data, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("groups", choices=SPLITS, nargs="+")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    validate()
    PRIVATE.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for group in dict.fromkeys(args.groups):
            for msg in pool.map(prepare, SPEC[group]):
                print(msg, flush=True)


if __name__ == "__main__":
    main()
