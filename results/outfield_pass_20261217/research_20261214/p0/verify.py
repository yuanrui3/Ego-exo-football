"""Read-only integrity and numerical replay of the frozen A-League study.

Run from the workspace using its existing Python environment. The only output
is JSON on stdout. Input paths are resolved against this study's siblings.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
from time import perf_counter

sys.dont_write_bytecode = True
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "2"

BASE = Path(__file__).resolve().parents[2]
REPO = BASE / "football_tactical_llm_starter_v2"
ORIGINAL = BASE / "ego_pose_pass_ssl_20261203T051528Z"
FROZEN = BASE / "ego_scan_prior_20261208T040349Z"
MARGIN = BASE / "raw_margin_external"
EXTERNAL = BASE / "outfield_remaining_20261208T045439Z"
PUBLIC = "23176a1626399934769db68029c2f87430c6ac73"
FIT = [1874553, 1886347, 1899585, 1925299, 1927964, 1959846]
DEV = [1986691, 1996436, 2006229]
SEALED = [1996435, 2016236, 2017461]
SEVEN = [1953632, 2007448, 2007721, 2010085, 2011166, 2013725, 2015213]


def read(path):
    return json.loads(path.read_bytes())


def require(ok, detail):
    if not ok:
        raise ValueError(f"Baseline verification failed: {detail}")


def git(*args):
    return subprocess.check_output(["git", "--no-optional-locks", "-C", str(REPO), *args])


def lock_sources():
    files = {}

    def verify(path, expected=None):
        key = path.relative_to(BASE).as_posix()
        if key not in files:
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            files[key] = {"sha256": digest, "bytes": path.stat().st_size}
        if expected is not None:
            require(files[key]["sha256"] == expected, key)

    for name in ("protocol.json", "freeze_manifest.json", "source_checksums.json",
                 "all_results_summary.json", "gate1_data_audit.json", "mission_state.json"):
        path = ORIGINAL / name
        if not path.exists():
            path = ORIGINAL / "results" / name
        public_data = git("show", f"{PUBLIC}:results/pose_pass_ssl_20261203/{name}")
        require(read(path) == json.loads(public_data), f"published {name}")
        verify(path)

    verify(FROZEN / "freeze.json", "c10307f2bb0321271591fc6bdf1d4c703a5ac6849835e3c92605013968176fb2")
    frozen = read(FROZEN / "freeze.json")
    for root, field in [(FROZEN, "sha256"), (ORIGINAL, "parent_sha256")]:
        for name, expected in frozen[field].items():
            verify(root / name, expected)
    recipe = read(ORIGINAL / "results/freeze_manifest.json")
    for name, expected in recipe["full_ssl_checkpoint_sha256"].items():
        verify(ORIGINAL / f"private/checkpoints/ssl/full_{name}.pt", expected)
    raw = read(ORIGINAL / "results/source_checksums.json")
    for mid in FIT + DEV + SEALED:
        match = ORIGINAL / f"private/raw/matches/{mid}"
        verify(match / f"{mid}_dynamic_events.csv", raw["match_events_sha256"][str(mid)])
        verify(match / f"{mid}_tracking_extrapolated.jsonl", raw["match_tracking_sha256"][str(mid)])
        verify(match / f"{mid}_match.json")
        verify(ORIGINAL / f"private/cache/matches/{mid}.npz")
        verify(FROZEN / f"private/downstream/{mid}_movement_causal.joblib")
    for name, expected in raw["bodypose_sha256"].items():
        verify(ORIGINAL / "private/raw/bodypose" / name, expected)
    cutoff_path = MARGIN / "cutoff.json"
    verify(cutoff_path, "40e92bcb4fcdf6ba35327e51370279f38242d452d2c688fa463b148d16bffe69")
    cutoff = read(cutoff_path)
    require(read(MARGIN / "protocol.json")["evaluation_matches"] == SEVEN, "external split")
    verify(MARGIN / "protocol.json", cutoff["protocol_sha256"])
    verify(MARGIN / "extract.py", cutoff["extractor_sha256"])
    verify(MARGIN / "set_cutoff.py", cutoff["calibrator_sha256"])
    external_sources = read(EXTERNAL / "source_receipt.json")
    for mid in DEV + SEVEN:
        receipt = read(MARGIN / f"receipts/{mid}.json")
        if mid in DEV:
            root = ORIGINAL
            cache = ORIGINAL / f"private/cache/matches/{mid}.npz"
            verify(MARGIN / f"private/{mid}.jsonl", cutoff["development_file_sha256"][str(mid)])
        else:
            root = EXTERNAL
            matches = list((root / "private/cache").glob(f"*/matches/{mid}.npz"))
            require(len(matches) == 1, f"external cache identity {mid}")
            cache = matches[0]
            for name, info in external_sources["files"][str(mid)].items():
                require(info["sha256"] == receipt["input_sha256"][name], f"external provenance {mid}")
        verify(cache, receipt["cache_sha256"])
        verify(MARGIN / f"private/{mid}.jsonl", receipt["output_sha256"])
        for name, expected in receipt["input_sha256"].items():
            verify(root / f"private/raw/matches/{mid}/{name}", expected)
    verify(MARGIN / "per_release.csv")
    return files


def scores():
    import joblib
    import numpy as np
    sys.path.insert(0, str(FROZEN))
    from downstream import score, summarize

    probes = joblib.load(FROZEN / "private/downstream/probes.joblib")
    original = read(ORIGINAL / "all_results_summary.json")
    output = {}
    for split, ids in (("development", DEV), ("sealed_test", SEALED)):
        records = []
        by_match = {}
        for mid in ids:
            data = joblib.load(FROZEN / f"private/downstream/{mid}_movement_causal.joblib")
            require(data["mid"] == mid and len(set(data["event"])) == len(data["y"]), f"pass IDs {mid}")
            row = score(data, probes)
            records.append(row)
            lane = {}
            for arm, menu in row["menus"].items():
                correct = sum(item[2] for item in menu.values())
                lane[arm] = {"n": len(menu), "open_picks": int(correct)}
            by_match[str(mid)] = {"attempted_pass": summarize([row]), "discordant_lanes": lane}
        metrics = summarize(records)
        for arm, values in metrics.items():
            archived = original[split + "_evaluation"]["arms"][arm]["all_passes"]
            for name in values:
                # The restored probes were published with four-decimal temperatures.
                require(np.isclose(values[name], archived[name], rtol=0, atol=2e-5),
                        f"{split}/{arm}/{name}: {values[name]} vs {archived[name]}")
        output[split] = {"attempted_pass": metrics, "by_match": by_match}
    options = original["secondary_multi_option_ranking_sealed_test"]
    for arm in probes:
        rows = [v["discordant_lanes"][arm] for v in output["sealed_test"]["by_match"].values()]
        n = sum(v["n"] for v in rows)
        rate = sum(v["open_picks"] for v in rows) / n
        require(n == 804 and rate == options["top1_unblocked_accuracy"][arm], f"sealed menus {arm}")
    return output


def margin():
    cutoff = read(MARGIN / "cutoff.json")["cutoff_m"]
    margins = []
    for mid in DEV:
        with (MARGIN / f"private/{mid}.jsonl").open(encoding="utf8") as stream:
            for line in stream:
                value = json.loads(line)["raw_margin_m"]
                if value is not None:
                    margins.append(value)
    require(len(margins) == 1622 and statistics.median(margins) == cutoff, "development cutoff")
    counts = {mid: dict(releases=0, eligible=0, issued=0, graded=0, blocked=0) for mid in SEVEN}
    keys = set()
    with (MARGIN / "per_release.csv").open(newline="", encoding="utf8") as stream:
        for row in csv.DictReader(stream):
            mid = int(row["match_id"])
            key = mid, row["event_id"]
            require(key not in keys, f"duplicate release {key}")
            keys.add(key)
            c = counts[mid]
            c["releases"] += 1
            eligible = int(row["n_options"]) >= 2
            issued = eligible and float(row["raw_margin_m"]) >= cutoff
            require(eligible == (row["eligible"] == "True") and issued == (row["issued"] == "True"), key)
            c["eligible"] += int(eligible)
            if issued:
                c["issued"] += 1
                if row["chosen_true_clearance_m"]:
                    blocked = float(row["chosen_true_clearance_m"]) <= 1.8
                    require(blocked == (row["ranker_pick_blocked"] == "True"), key)
                    c["graded"] += 1
                    c["blocked"] += int(blocked)
    totals = {key: sum(c[key] for c in counts.values()) for key in counts[SEVEN[0]]}
    require(totals == dict(releases=5392, eligible=3948, issued=1971, graded=1971, blocked=567),
            f"raw margin counts {totals}")
    return {"dev_median_m": cutoff, "seven": totals, "by_match": counts}


def observation_audit():
    """Count synthetic cone sightings that use estimated source coordinates at release."""
    import numpy as np
    from src.skillcorner_io import load_or_build_match_cache, load_pass_events
    from src.visibility_and_pose import compute_causal_headings_prefix

    rows = {}
    for mid in DEV:
        # The cache was required and verified by lock_sources. Read without rebuilding.
        meta, periods = load_or_build_match_cache(mid)
        events, _ = load_pass_events(mid, meta, periods)
        counts = dict(releases=0, finite_ball_at_release=0, undetected_finite_ball_at_release=0,
                      finite_ball_outside_cone_at_release=0, visible_opponent_sightings=0,
                      undetected_visible_opponent_sightings=0, releases_with_undetected_visible_opponent=0)
        for event in events:
            pt, fi = periods[event["period"]], event["fi"]
            actor, team = event["passer_idx"], event["team_id"]
            window = slice(max(0, fi - 5), fi + 1)
            heading = compute_causal_headings_prefix(pt.xy[:, window], pt.ball_xyz[window], actor,
                                                      meta.attack_sign[pt.period][team], "movement_causal")[-1]
            origin = pt.xy[actor, fi]

            def in_cone(xy):
                delta = xy - origin
                angle = np.arctan2(delta[..., 1], delta[..., 0]) - heading
                return (np.linalg.norm(delta, axis=-1) <= 50) & (abs(np.arctan2(np.sin(angle), np.cos(angle))) <= np.pi/3)

            visible = (meta.team_ids != team) & in_cone(pt.xy[:, fi])
            undetected = visible & ~pt.is_detected[:, fi]
            counts["releases"] += 1
            counts["visible_opponent_sightings"] += int(visible.sum())
            counts["undetected_visible_opponent_sightings"] += int(undetected.sum())
            counts["releases_with_undetected_visible_opponent"] += int(undetected.any())
            ball = pt.ball_xyz[fi, :2]
            if np.isfinite(ball).all():
                counts["finite_ball_at_release"] += 1
                counts["undetected_finite_ball_at_release"] += int(not pt.ball_detected[fi])
                # At zero range the ball is at the player's feet and has no bearing.
                counts["finite_ball_outside_cone_at_release"] += int(
                    np.any(ball != origin) and not in_cone(ball))
        rows[str(mid)] = counts
    pooled = {key: sum(counts[key] for counts in rows.values()) for key in next(iter(rows.values()))}
    return {"by_match": rows, "pooled": pooled}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-lock", type=Path, help="Check every input against a prior P0 JSON lock")
    args = parser.parse_args()
    started = perf_counter()
    sources = lock_sources()
    if args.check_lock:
        require(sources == read(args.check_lock)["sha256_inventory"], "local input inventory changed")
    split = read(ORIGINAL / "protocol.json")["cohort_split"]
    require((split["fit"], split["development"], split["sealed_test"]) == (FIT, DEV, SEALED), "partitions")
    require(len(set(FIT + DEV + SEALED + SEVEN + [2006363])) == 20, "disjoint match IDs")
    state = read(ORIGINAL / "mission_state.json")
    original = read(ORIGINAL / "all_results_summary.json")
    result = {
        "sha256_inventory": sources,
        "source_revisions": {
            "published_baseline": PUBLIC,
            "inner_checkout": git("rev-parse", "HEAD").decode().strip(),
            "inner_status": git("status", "--short", "--branch").decode().splitlines(),
            "opendata": read(ORIGINAL / "results/source_checksums.json")["opendata_commit"],
        },
        "matches": {**split, "previous_seven": SEVEN, "separate_previously_evaluated": 2006363,
                    "prohibited": read(ORIGINAL / "protocol.json")["resource_contract"]["untouched_closed_matches"]},
        "original_cohort_totals": original["gate1_cohort_totals"],
        "historical_resources": {**original["resources"], "ssl_seeds": [11, 29, 47],
                                 "probe_seed": 20261203, "record_start_utc": state["created_utc"],
                                 "record_end_utc": state["updated_utc"]},
        "original_temporal_block_intervals": {
            "lane_top1_learned_minus_cv": original["secondary_multi_option_ranking_sealed_test"]["contrasts"]["hybrid_ssl_rel_minus_cv_physics"],
            "attempted_pass_learned_minus_cv": original["sealed_test_evaluation"]["paired_block_contrasts"]["all_passes"]["hybrid_ssl_rel_minus_cv_physics"],
        },
        "frozen_rescore": scores(),
        "raw_margin_recount": margin(),
        "development_observation_audit": observation_audit(),
    }
    from importlib.metadata import version
    result["verification_environment"] = {
        "python": platform.python_version(), "platform": platform.platform(),
        "processor": platform.processor(), "logical_cpu": os.cpu_count(),
        "packages": {name: version(name) for name in ("numpy", "torch", "scikit-learn", "joblib")},
        "elapsed_s": round(perf_counter() - started, 2),
    }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
