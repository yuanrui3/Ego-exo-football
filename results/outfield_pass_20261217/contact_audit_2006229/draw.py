"""Freeze a half-stratified, blinded sample of open-play passes for film review."""
import csv
from collections import Counter
from decimal import Decimal
import hashlib
import io
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(WORK / "raw_margin_external"))
from extract import DEV, OUTFIELD, ORIGINAL, candidate_indices, load_or_build_match_cache, load_pass_events, paths, sha
from snapshot import snapshot

MATCH = 2006229
SEED = "physical-contact-2006229-v1"
N_PER_HALF = 12
ORDINARY_START = {"pass_reception", "pass_interception", "keep_possession", "recovery"}
FIELDS = ("sample_id", "match_id", "period", "event_id", "period_elapsed_clock",
          "scoreboard_clock_approx", "passer_id", "passer", "team")


def tick_clock(time_str):
    minutes, seconds = time_str.split(":")
    ticks = (Decimal(minutes) * 60 + Decimal(seconds)) * 10
    if ticks != int(ticks):
        raise ValueError(f"Event time off the 10 Hz grid: {time_str}")
    return int(ticks)


def coarse_clock(ticks):
    seconds = (ticks // 50) * 5
    return f"{seconds // 60:02}:{seconds % 60:02}"


def ordinary(row):
    return (row["start_type"] in ORDINARY_START
            and not row["game_interruption_before"]
            and row["team_in_possession_phase_type"] not in ("", "set_play")
            and row["is_header"] == "False" and row["hand_pass"] == "False")


def draw(rows, period):
    def lottery(row):
        token = f"{SEED}|{period}|{row['event_id']}".encode("utf-8")
        return hashlib.sha256(token).digest()
    candidates = [r for r in rows if r["period"] == period]
    if len(candidates) < N_PER_HALF:
        raise ValueError(f"Only {len(candidates)} candidates in half {period}")
    selected = sorted(candidates, key=lottery)[:N_PER_HALF]
    return sorted(selected, key=lambda r: (r["fi"], r["event_id"]))


def write_locked(path, value):
    if path.exists():
        if path.read_bytes() != value:
            raise ValueError(f"Refusing to change locked draw: {path.name}")
    else:
        with path.open("xb") as stream:
            stream.write(value)


def main():
    if MATCH not in DEV:
        raise ValueError("Fixture is outside the historical development split")
    raw, cache = paths(MATCH)
    directory = raw / "matches" / str(MATCH)
    match_path = directory / f"{MATCH}_match.json"
    events_path = directory / f"{MATCH}_dynamic_events.csv"
    receipt = json.loads((WORK / f"raw_margin_external/receipts/{MATCH}.json").read_bytes())
    source_hashes = {path.name: sha(path) for path in (match_path, events_path)}
    if source_hashes != {k: receipt["input_sha256"][k] for k in source_hashes}:
        raise ValueError("Source match/events disagree with the frozen receipt")
    cached = cache / "matches" / f"{MATCH}.npz"
    source_hashes[cached.name] = sha(cached)
    if source_hashes[cached.name] != receipt["cache_sha256"]:
        raise ValueError("Tracking cache disagrees with the frozen receipt")
    match = json.loads(match_path.read_bytes())
    roster = {p["id"]: p for p in match["players"]}
    teams = {match[k]["id"]: match[k]["name"] for k in ("home_team", "away_team")}
    with events_path.open(encoding="utf8", newline="") as stream:
        annotations = {r["event_id"]: r for r in csv.DictReader(stream)
                       if r["event_type"] == "player_possession" and r["end_type"] == "pass"}
    meta, periods = load_or_build_match_cache(MATCH, raw_dir=raw, cache_dir=cache)
    events, _ = load_pass_events(MATCH, meta, periods, raw_dir=raw)
    counts = {1: Counter(), 2: Counter()}
    pool = []
    for event in events:
        period = event["period"]
        pt = periods[period]
        row = annotations[event["event_id"]]
        if tick_clock(row["time_end"]) != event["fi"] + (period - 1) * 45 * 600:
            raise ValueError(f"Independent clock fields disagree: {row['event_id']}")
        count = counts[period]
        count["retained_passes"] += 1
        if len(event["candidate_options"]) < 2:
            continue
        state = snapshot(meta, pt, event["passer_idx"], event["fi"], "movement_causal")
        if len(candidate_indices(meta, event, state)) < 2:
            continue
        count["two_observable_release_options"] += 1
        pid = int(meta.player_ids[event["passer_idx"]])
        player = roster[pid]
        role = player["player_role"] or {}
        if role.get("position_group") not in OUTFIELD or role.get("acronym") in ("GK", "SUB", "", None):
            continue
        count["outfield_with_two_options"] += 1
        if not ordinary(row):
            continue
        count["ordinary_eligible"] += 1
        pool.append(dict(match_id=MATCH, period=period, event_id=event["event_id"], fi=event["fi"],
                         period_elapsed_clock=coarse_clock(event["fi"]),
                         scoreboard_clock_approx=coarse_clock(tick_clock(row["time_end"])),
                         passer_id=pid, passer=player["short_name"], team=teams[event["team_id"]]))
    if (sum(c["retained_passes"] for c in counts.values()) != receipt["counts"]["releases"]
            or sum(c["two_observable_release_options"] for c in counts.values()) != receipt["counts"]["eligible"]):
        raise ValueError("Reconstructed eligible population differs from the locked reference")
    sample = []
    for period in (1, 2):
        for i, record in enumerate(draw(pool, period), 1):
            row = {k: record[k] for k in FIELDS if k != "sample_id"}
            sample.append(dict(sample_id=f"P{period}-{i:02d}", **row))
    if len({row["event_id"] for row in sample}) != N_PER_HALF * 2:
        raise ValueError("Duplicate sampled event")
    csv_io = io.StringIO(newline="")
    writer = csv.DictWriter(csv_io, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(sample)
    encoded = csv_io.getvalue().encode("utf8")
    manifest = dict(
        match_id=MATCH, date=match["date_time"], role="original A-League development",
        method="Within each half, take the 12 lowest SHA-256 hashes of seed|period|event_id. "
               "Display those 12 chronologically. No replacement for an obscured contact or ungradeable verdict.",
        seed=SEED, per_half=N_PER_HALF, by_half_counts=counts,
        scope="Historical retained pass population with two unique provider release options seen within "
              "the archived movement-view memory, including stale sightings. Outfield roster group required. "
              "Pass outcomes are only upstream retention criteria in the original pass loader, never draw weights. "
              "No score, margin, recommendation, pass result or post-release grade was consulted to select rows.",
        ordinary_pass_filter=dict(start_type=sorted(ORDINARY_START), game_interruption_before="blank",
                                  team_in_possession_phase_type="known, other than set_play",
                                  is_header="False", hand_pass="False"),
        timebase=dict(fps=10, period_start_frames={k: p.start_frame for k, p in periods.items()},
                      scoreboard_time="Verified CSV time_end equals frame index within the half divided by 10, "
                                      "plus 45:00 for period 2. Reviewer clocks are floored to 5 s for navigation, "
                                      "not contact observations or broadcast-video timecodes."),
        source_sha256=source_hashes,
        eligibility_source="raw_margin_external/extract.py:candidate_indices and frozen roster groups; "
                           "ego_pose_pass_ssl_20261203T051528Z/src/skillcorner_io.py:load_pass_events; "
                           "ego_scan_prior_20261208T040349Z/snapshot.py:snapshot",
        blind_samples_sha256=hashlib.sha256(encoded).hexdigest())
    write_locked(HERE / "blind_samples.csv", encoded)
    write_locked(HERE / "draw_manifest.json", (json.dumps(manifest, indent=2) + "\n").encode("utf8"))
    print(f"Locked {len(sample)} passes. Eligible by period: {dict((p, c['ordinary_eligible']) for p, c in counts.items())}.")


if __name__ == "__main__":
    main()
