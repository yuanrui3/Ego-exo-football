"""Replay the frozen option ranker on release-time menus; grade each lane separately."""
import argparse
from collections import Counter
import csv
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent
EXTERNAL = WORK / "outfield_remaining_20261208T045439Z"
sys.path.insert(0, str(WORK / "stale_lane_replay"))
from recover import (FROZEN, ORIGINAL, _lane_kinematic_features, apply_temperature,
                     build_causal_memory_snapshot, joblib, load_or_build_match_cache,
                     load_pass_events, np, point_to_segment_dist, project, sha, verify_freeze)

DEV = json.loads((ORIGINAL / "protocol.json").read_text())["cohort_split"]["development"]
TEST = json.loads((EXTERNAL / "protocol.json").read_text())["match_ids"]
OUTFIELD = {"Central Defender", "Full Back", "Midfield", "Wide Attacker", "Center Forward"}


def paths(mid):
    if mid in DEV:
        raw = ORIGINAL / "private/raw"
        cache = ORIGINAL / "private/cache"
    else:
        raw = EXTERNAL / "private/raw"
        matches = list((EXTERNAL / "private/cache").glob(f"*/matches/{mid}.npz"))
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one cached tracking file for {mid}")
        cache = matches[0].parents[1]
    if not (cache / f"matches/{mid}.npz").is_file():
        raise FileNotFoundError(f"Missing read-only match cache for {mid}")
    return raw, cache


def candidate_indices(meta, event, snap):
    # The parser retains validated, release-time, same-team option IDs in source order.
    candidates = [o for o in event["candidate_options"] if snap["known_now"][o["player_idx"]]]
    ids = [int(meta.player_ids[o["player_idx"]]) for o in candidates]
    if len(ids) != len(set(ids)):
        # Two simultaneous records for the same receiver are one actionable option.
        seen = set()
        unique = []
        for o in candidates:
            if o["player_idx"] not in seen:
                unique.append(o)
                seen.add(o["player_idx"])
        candidates = unique
    return candidates


def predict_menu(meta, e, snap, candidates, features):
    origin = snap["ego_pos"]
    known = np.flatnonzero((meta.team_ids != e["team_id"]) & snap["known_now"])
    defenders = project(snap["last_xy"][known], snap["last_vel"][known], snap["age_s_now"][known])
    menu = []
    for o in candidates:
        j = o["player_idx"]
        candidate = project(snap["last_xy"][[j]], snap["last_vel"][[j]], snap["age_s_now"][[j]])[0]
        distances, _ = point_to_segment_dist(defenders, origin, candidate)
        features.append(_lane_kinematic_features(
            origin, snap["ego_vel"], snap["ball_now"], snap["ball_vel"], snap["ball_known"],
            snap["last_xy"][j], snap["last_vel"][j], bool(snap["vis_now"][j]), float(snap["age_s_now"][j]),
            snap["last_xy"][known], snap["last_vel"][known], snap["vis_now"][known], snap["age_s_now"][known],
        )[2])
        menu.append({"option_id": str(o["option_event_id"]), "player_id": int(meta.player_ids[j]),
                     "clearance_cv_m": float(distances.min()) if len(distances) else 25.0})
    return menu


def grade_menu(meta, pt, e, candidates, options):
    # Called only after prediction inputs and menu membership have been fixed.
    future_index = e["fi"] + 8
    sign = float(meta.attack_sign[pt.period][e["team_id"]])
    origin = pt.xy[e["passer_idx"], e["fi"]] * sign
    future = pt.xy[:, future_index] * sign if future_index < pt.n_frames else None
    defenders = (future[(meta.team_ids != e["team_id"]) & np.isfinite(future).all(axis=1)]
                 if future is not None else [])
    for c, o in zip(candidates, options, strict=True):
        j = c["player_idx"]
        clearance = None
        if len(defenders) and np.isfinite(future[j]).all():
            clearance = float(point_to_segment_dist(defenders, origin, future[j])[0].min())
        o.update(clearance_true_m=clearance, blocked=None if clearance is None else clearance <= 1.8)
    return len(defenders)


def run_match(mid, model, temperature):
    raw, cache = paths(mid)
    meta, periods = load_or_build_match_cache(mid, raw_dir=raw, cache_dir=cache)
    events, _ = load_pass_events(mid, meta, periods, raw_dir=raw)
    roster = json.loads((raw / f"matches/{mid}/{mid}_match.json").read_text(encoding="utf8"))["players"]
    roles = {p["id"]: p["player_role"] or {} for p in roster}
    records, features = [], []
    for e in events:
        pt = periods[e["period"]]
        pid = int(meta.player_ids[e["passer_idx"]])
        role = roles[pid]
        group = "unspecified"
        if role.get("acronym") == "GK":
            group = "goalkeeper"
        elif role.get("position_group") in OUTFIELD and role.get("acronym") not in (None, "", "SUB"):
            group = "outfield"
        base = dict(match_id=mid, event_id=str(e["event_id"]), frame=e["frame_end"], period=e["period"],
                    block=e["block_60s"], passer_id=pid, role_group=group, is_goalkeeper=bool(meta.is_gk[e["passer_idx"]]),
                    n_options=0, options=[], chosen_index=None, chosen_player_id=None, raw_margin_m=None,
                    chosen_true_clearance_m=None, blocked=None, discordant=None, reference_defender_count=None)
        records.append(base)
        if not e["candidate_options"]:
            continue
        snap = build_causal_memory_snapshot(meta, pt, e["passer_idx"], e["fi"], mode="movement_causal")
        candidates = candidate_indices(meta, e, snap)
        base["n_options"] = len(candidates)
        if len(candidates) < 2:
            continue
        base["options"] = predict_menu(meta, e, snap, candidates, features)
        base["reference_defender_count"] = grade_menu(meta, pt, e, candidates, base["options"])
    if features:
        risks = apply_temperature(model.predict_proba(np.asarray(features))[:, 1], temperature)
    else:
        risks = []
    offset = 0
    for r in records:
        menu = r["options"]
        if not menu:
            continue
        menu_risks = risks[offset:offset + len(menu)]
        offset += len(menu)
        for o, risk in zip(menu, menu_risks, strict=True):
            o["risk"] = float(risk)
        chosen = int(np.argmin(menu_risks))
        pick = menu[chosen]
        best_other = max(o["clearance_cv_m"] for i, o in enumerate(menu) if i != chosen)
        labels = [o["blocked"] for o in menu]
        discordant = None if None in labels else any(labels) and not all(labels)
        r.update(chosen_index=chosen, chosen_player_id=pick["player_id"],
                 raw_margin_m=pick["clearance_cv_m"] - best_other,
                 chosen_true_clearance_m=pick["clearance_true_m"], blocked=pick["blocked"], discordant=discordant)
    if offset != len(risks) or len({r["event_id"] for r in records}) != len(records):
        raise ValueError("Risk alignment or pass identity mismatch")
    destination = ROOT / "private" / f"{mid}.jsonl"
    destination.parent.mkdir(exist_ok=True)
    temp = destination.with_name(f".{mid}-{os.getpid()}.tmp")
    with temp.open("w", encoding="utf8", newline="\n") as stream:
        for row in records:
            stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
    os.replace(temp, destination)
    print(f"{mid}: {len(records)} pass releases, {sum(r['n_options'] >= 2 for r in records)} eligible menus", flush=True)


def receipt(mid):
    raw, cache = paths(mid)
    directory = raw / "matches" / str(mid)
    files = {p.name: sha(p) for p in (directory / f"{mid}_match.json", directory / f"{mid}_dynamic_events.csv",
                                      directory / f"{mid}_tracking_extrapolated.jsonl")}
    if mid in DEV:
        historical = json.loads((ORIGINAL / "results/source_checksums.json").read_bytes())
        expected = {f"{mid}_dynamic_events.csv": historical["match_events_sha256"][str(mid)],
                    f"{mid}_tracking_extrapolated.jsonl": historical["match_tracking_sha256"][str(mid)]}
    else:
        old = json.loads((EXTERNAL / "source_receipt.json").read_bytes())["files"][str(mid)]
        expected = {k:v["sha256"] for k,v in old.items()}
    if any(files[k] != digest for k,digest in expected.items()):
        raise ValueError(f"Historical source hash mismatch for {mid}")
    data_path = ROOT / "private" / f"{mid}.jsonl"
    rows = [json.loads(line) for line in data_path.read_text(encoding="utf8").splitlines()]
    population = {r["event_id"] for r in rows}
    # Count repeated simultaneous option annotations among retained possessions before model filtering.
    option_keys = Counter()
    with (directory / f"{mid}_dynamic_events.csv").open(encoding="utf8") as f:
        for v in csv.DictReader(f):
            if v["event_type"] == "passing_option" and v["passing_option_at_pass_moment"] == "True":
                k = v["associated_player_possession_event_id"], v["player_id"]
                if k[0] in population and k[1]:
                    option_keys[k] += 1
    counts = dict(releases=len(rows), eligible=sum(r["n_options"] >= 2 for r in rows),
                  duplicate_release_option_player_rows=sum(n-1 for n in option_keys.values()))
    output = dict(match_id=mid, counts=counts, input_sha256=files, output_sha256=sha(data_path),
                  cache_sha256=sha(cache / f"matches/{mid}.npz"), frozen_probe_sha256=sha(FROZEN / "private/downstream/probes.joblib"),
                  historical_freeze_sha256=sha(FROZEN / "freeze.json"), extractor_sha256=sha(Path(__file__)),
                  replay_sha256=sha(WORK / "stale_lane_replay/recover.py"))
    folder = ROOT / "receipts"
    folder.mkdir(exist_ok=True)
    (folder / f"{mid}.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["development", "external"])
    parser.add_argument("--receipts-only", action="store_true")
    args = parser.parse_args()
    verify_freeze()
    scorer, temp = joblib.load(FROZEN / "private/downstream/probes.joblib")["cv_physics_hgb"]
    for mid in (DEV if args.split == "development" else TEST):
        if not args.receipts_only:
            run_match(mid, scorer, temp)
        receipt(mid)
