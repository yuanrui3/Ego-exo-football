"""Within-release safety matching. Future observations enter only after selection."""
from collections import Counter
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
WORK = HERE.parent
SOURCE = WORK / "raw_margin_external"
PREVIOUS = WORK / "receiver_value"
sys.path[:0] = [str(PREVIOUS), str(SOURCE)]
from context_features import FIELDS, SPEC as OBSERVER, forecast, grade, np
from extract import DEV, paths, load_or_build_match_cache
from summarize import digest, read_lock, score_row
from pair_stats import summarize_group

RULE = json.loads((HERE / "protocol.json").read_bytes())
PROTOCOL_HASH = "ecd30dd9b3fb1e3572231368610717c997a8ec6f510641276c0e7bf4a1204b06"
LANE = FIELDS.index("lane")
ONWARD = FIELDS.index("advanced_outlets")


@dataclass(frozen=True)
class Option:
    player: int
    risk: float
    clearance: float


def select(menu, features):
    """Use menu order, release scores and the restricted observer only."""
    seen = [o for o in menu if o.player in features]
    if len(seen) < 2:
        return "insufficient_support", None
    open_lanes = [o for o in seen if min(o.clearance, features[o.player][LANE]) > RULE["radius_m"]]
    if len(open_lanes) < 2:
        return "insufficient_clearance", None
    low = [o for o in open_lanes if o.risk <= RULE["risk_ceiling"]]
    if len(low) < 2:
        return "over_ceiling", None
    limit = min(o.risk for o in menu) + RULE["risk_band"]
    safe = [o for o in low if o.risk <= limit]
    if len(safe) < 2:
        return "outside_risk_band", None
    positive = [o for o in safe if features[o.player][ONWARD] >= 1]
    zero = [o for o in safe if features[o.player][ONWARD] == 0]
    if not positive or not zero:
        return "all_project_outlet" if positive else "none_project_outlet", None
    # Stable min over the product resolves remaining ties in menu order (A, then B).
    return "flagged", min(product(positive, zero),
                          key=lambda p: (max(p[0].risk, p[1].risk), abs(p[0].risk - p[1].risk)))


def validate_inputs():
    if digest(HERE / "protocol.json") != PROTOCOL_HASH:
        raise ValueError("Pair protocol changed")
    prior = json.loads((PREVIOUS / "metrics.json").read_bytes())
    for key, expected in prior["sha256"].items():
        if digest(WORK / key) != expected:
            raise ValueError(f"Receiver study source changed: {key}")
    lock, evaluation = read_lock()
    archive = json.loads((SOURCE / "results.json").read_bytes())
    if (DEV != RULE["development"] or OBSERVER["development"] != DEV or evaluation != RULE["replay"]
            or set(evaluation) & set(DEV) or OBSERVER["radius_m"] != RULE["radius_m"]
            or archive["cutoff_sha256"] != digest(SOURCE / "cutoff.json")):
        raise ValueError("Split, geometry or frozen margin changed")
    hashes = {**lock["development_file_sha256"], **archive["evaluation_file_sha256"]}
    return lock["cutoff_m"], hashes


def inputs(mid, expected):
    raw, cache = paths(mid)
    menu_file = SOURCE / f"private/{mid}.jsonl"
    info = raw / f"matches/{mid}/{mid}_match.json"
    receipt = json.loads((SOURCE / f"receipts/{mid}.json").read_bytes())
    if receipt["match_id"] != mid or receipt["output_sha256"] != expected:
        raise ValueError("Unexpected archived receipt")
    for path, sha in ((info, receipt["input_sha256"][info.name]),
                      (cache / f"matches/{mid}.npz", receipt["cache_sha256"]), (menu_file, expected)):
        if digest(path) != sha:
            raise ValueError(f"Input changed or cache missing: {path}")
    meta, tracks = load_or_build_match_cache(mid, raw_dir=raw, cache_dir=cache)
    return meta, tracks, menu_file, receipt["counts"]


def measured(meta, track, actor, fi, a, b, options):
    from verify_geometry import verify
    ga, gb = (grade(meta, track, actor, fi, o.player) for o in (a, b))
    if ga is None or gb is None:
        return None
    independent = verify(meta, track, actor, fi, a.player, b.player)
    for label, choice, result in (("a", a, ga), ("b", b, gb)):
        if options[choice.player]["blocked"] != (not result["clear"]):
            raise ValueError("Frozen first-lane grade did not reproduce")
        if any(result[k] != independent[k + "_" + label] for k in ("clear", "outlet")):
            raise ValueError("Independent geometry disagrees")
    return dict(**independent, depth_gap_m=ga["depth_m"] - gb["depth_m"],
                space_gap_m=ga["space_m"] - gb["space_m"])


def match(mid, cutoff, expected):
    meta, periods, path, counts = inputs(mid, expected)
    lookup = {int(pid): i for i, pid in enumerate(meta.player_ids)}
    seen, flow, flags = set(), Counter(), []
    with path.open(encoding="utf8") as stream:
        for row in map(json.loads, stream):
            if row["match_id"] != mid or row["event_id"] in seen:
                raise ValueError("Duplicate or mismatched release")
            seen.add(row["event_id"])
            eligible = row["n_options"] >= 2
            flow["eligible_all_roles"] += int(eligible)
            if row["role_group"] != "outfield":
                continue
            flow["outfield_releases"] += 1
            if not eligible:
                continue
            flow["eligible"] += 1
            track = periods[row["period"]]
            actor = lookup[row["passer_id"]]
            fi = row["frame"] - track.start_frame
            menu = [Option(lookup[o["player_id"]], o["risk"], o["clearance_cv_m"]) for o in row["options"]]
            if (not 0 <= fi < track.n_frames or len(menu) != row["n_options"]
                    or any(o.player == actor or meta.team_ids[o.player] != meta.team_ids[actor]
                           or not 0 <= o.risk <= 1 or not np.isfinite(o.clearance) for o in menu)):
                raise ValueError("Invalid release, teammate or frozen estimate")
            features = forecast(meta, track, actor, fi, [o.player for o in menu])
            stage, pair = select(menu, features)
            flow[stage] += 1
            # Only after picking a pair, validate the archive and attach the old policy stratum.
            issued = score_row(row, cutoff)["issued"]
            flow["issued" if issued else "withheld"] += 1
            if pair is None:
                continue
            a, b = pair
            first = menu[row["chosen_index"]]
            record = dict(match=mid, event=row["event_id"], period=row["period"], frame=row["frame"],
                          passer=row["passer_id"], a=int(meta.player_ids[a.player]), b=int(meta.player_ids[b.player]),
                          issued=issued, first="a" if a == first else "b" if b == first else "other",
                          risk_a=a.risk, risk_b=b.risk, projected_gap_m=abs(a.clearance - b.clearance),
                          projected_outlets=int(features[a.player][ONWARD]))
            record["grade"] = measured(meta, track, actor, fi, a, b,
                                       {lookup[o["player_id"]]: o for o in row["options"]})
            flags.append(record)
    if (len(seen) != counts["releases"] or flow["eligible_all_roles"] != counts["eligible"]
            or flow["issued"] + flow["withheld"] != flow["eligible"] or len(flags) != flow["flagged"]):
        raise ValueError("Cohort mismatch")
    return flow, flags


def write_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n", encoding="utf8")
    tmp.replace(path)


def main():
    cutoff, hashes = validate_inputs()
    results = {"frozen_margin_m": cutoff}
    private = HERE / "private"
    private.mkdir(exist_ok=True)
    for label in ("development", "replay"):
        games = {}
        for mid in RULE[label]:
            flow, flags = match(mid, cutoff, hashes[str(mid)])
            games[mid] = (flow, flags)
            print(f"{mid}: {len(flags)}/{flow['eligible']} outfield decisions flagged", flush=True)
        results[label] = summarize_group(games, cutoff, RULE)
        write_json(private / f"{label}.json", [r for flow, flags in games.values() for r in flags])
        print(label, results[label]["pooled"], flush=True)
    sources = [HERE / name for name in ("protocol.json", "pairs.py", "pair_stats.py", "verify_geometry.py")]
    sources += [PREVIOUS / "metrics.json", PREVIOUS / "context_features.py", SOURCE / "cutoff.json",
                SOURCE / "results.json", SOURCE / "extract.py", SOURCE / "summarize.py",
                WORK / "research_20261214/p2/run.py", WORK / "ego_scan_prior_20261208T040349Z/snapshot.py"]
    results["sha256"] = {p.relative_to(WORK).as_posix(): digest(p) for p in sources}
    write_json(HERE / "metrics.json", results)


if __name__ == "__main__":
    main()
