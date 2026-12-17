"""Pair the frozen recommendation with the pass actually attempted, within a release."""
from collections import Counter
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "raw_margin_external"
sys.path.insert(0, str(SOURCE))
from extract import load_or_build_match_cache, load_pass_events, np, paths
from summarize import digest, read_lock, score_row
from verify import clearance, reference_clearance

SPEC = json.loads((HERE / "protocol.json").read_bytes())
RADIUS = SPEC["radius_m"]
GAP = SPEC["material_gap_m"]
GRADES = ("only_model_clear", "only_player_clear", "both_clear", "neither_clear")


def paired_grade(model_distance, played_distance):
    if model_distance > RADIUS:
        return "both_clear" if played_distance > RADIUS else "only_model_clear"
    return "only_player_clear" if played_distance > RADIUS else "neither_clear"


def depth_band(delta):
    if delta >= GAP:
        return "model_ahead"
    if delta <= -GAP:
        return "player_ahead"
    return "within_5m"


def pair(meta, track, event, options, indices):
    frame, actor = event["fi"], event["passer_idx"]
    sign = meta.attack_sign[event["period"]][event["team_id"]]
    opposition = meta.team_ids != event["team_id"]
    start = track.xy[:, frame]
    defenders = start[opposition & np.isfinite(start).all(axis=1)]
    if not len(defenders) or frame + 8 >= track.n_frames:
        return None
    distances, initial = [], []
    for option, j in zip(options, indices, strict=True):
        observed = reference_clearance(track, frame, j, actor, opposition)
        if observed is None or not np.isfinite(start[j]).all():
            return None
        if (option["player_id"] != meta.player_ids[j]
                or abs(option["clearance_true_m"] - observed) > 2e-5
                or option["blocked"] != (observed <= RADIUS)):
            raise ValueError("Archived lane does not reproduce from tracking")
        distances.append(observed)
        initial.append(clearance(defenders, start[actor], start[j]))
    model, played = indices
    future = track.xy[:, frame + 8]
    delta = sign * (float(start[model, 0]) - float(start[played, 0]))
    future_delta = sign * (float(future[model, 0]) - float(future[played, 0]))
    return dict(grade=paired_grade(*distances), initial_grade=paired_grade(*initial),
                delta_m=delta, future_delta_m=future_delta,
                clearance_difference_m=distances[0] - distances[1],
                model_clearance_m=distances[0], player_clearance_m=distances[1],
                detected=bool(track.is_detected[[model, played], frame].all()),
                high=event["high_pass"], completed=not event["incomplete"])


def match(mid, cutoff, archive, previous):
    raw, cache = paths(mid)
    root = raw / "matches" / str(mid)
    menu_file = SOURCE / f"private/{mid}.jsonl"
    receipt = json.loads((SOURCE / f"receipts/{mid}.json").read_bytes())
    required = {menu_file: archive["evaluation_file_sha256"][str(mid)],
                cache / f"matches/{mid}.npz": receipt["cache_sha256"]}
    for name in (f"{mid}_dynamic_events.csv", f"{mid}_match.json"):
        required[root / name] = receipt["input_sha256"][name]
    for path, expected in required.items():
        if digest(path) != expected:
            raise ValueError(f"Input changed: {path}")
    meta, periods = load_or_build_match_cache(mid, raw_dir=raw, cache_dir=cache)
    events, _ = load_pass_events(mid, meta, periods, raw_dir=raw)
    lookup = {int(pid): i for i, pid in enumerate(meta.player_ids)}
    info = json.loads((root / f"{mid}_match.json").read_bytes())
    names = {p["id"]: p["short_name"] for p in info["players"]}
    rows, counts = [], {"all": Counter(), "outfield": Counter()}
    with menu_file.open(encoding="utf8") as stream:
        for row, event in zip(map(json.loads, stream), events, strict=True):
            actor = int(meta.player_ids[event["passer_idx"]])
            if ((mid, event["event_id"], event["period"], event["frame_end"], actor) !=
                    (row["match_id"], row["event_id"], row["period"], row["frame"], row["passer_id"])):
                raise ValueError("Release identity mismatch")
            frozen = score_row(row, cutoff)
            if not frozen["issued"]:
                continue
            outfield = row["role_group"] == "outfield"
            model_id = frozen["issued_player_id"]
            actual_id = int(meta.player_ids[event["target_idx"]])
            menu = {o["player_id"]: o for o in row["options"]}
            if model_id == actual_id:
                category = "agreement"
            elif actual_id not in menu:
                category = "target_outside_menu"
            else:
                data = pair(meta, periods[event["period"]], event, (menu[model_id], menu[actual_id]),
                            (lookup[model_id], event["target_idx"]))
                category = "ungraded" if data is None else "paired"
                if data is not None:
                    rows.append(dict(**data, outfield=outfield, match_id=mid, event=event["event_id"],
                                     period=event["period"], frame=event["fi"], passer=names[actor],
                                     model=names[model_id], played=names[actual_id]))
            for group in (["all", "outfield"] if outfield else ["all"]):
                counts[group]["issued"] += 1
                counts[group][category] += 1
    prior = previous["by_match"][str(mid)]
    if (counts["all"]["issued"] != archive["by_match"][str(mid)]["issued"]
            or counts["all"]["agreement"] != prior["attempted"]):
        raise ValueError("Mismatch against original recommendation and attempted-pass totals")
    return counts, rows


def table(rows, grade="grade", depth="delta_m"):
    result = {}
    for key in GRADES:
        group = [r for r in rows if r[grade] == key]
        bands = Counter(depth_band(r[depth]) for r in group)
        result[key] = dict(n=len(group), completed=sum(r["completed"] for r in group),
                           model_ahead=bands["model_ahead"], player_ahead=bands["player_ahead"],
                           within_5m=bands["within_5m"],
                           model_at_least_level=sum(r[depth] >= 0 for r in group),
                           player_at_least_level=sum(r[depth] <= 0 for r in group))
    return result


def summarize(rows):
    main = table(rows)
    summary = dict(n=len(rows), lanes=main, release_lanes=table(rows, grade="initial_grade"),
                   future_positions=table(rows, depth="future_delta_m"))
    for side, sign in (("model", 1), ("player", -1)):
        key = f"only_{side}_clear"
        summary[side + "_clear"] = main[key]["n"] + main["both_clear"]["n"]
        summary[side + "_more_space"] = sum(sign * r["clearance_difference_m"] > 0 for r in rows)
        summary[side + "_ahead"] = sum(sign * r["delta_m"] >= GAP for r in rows)
        stable = [r for r in rows if r["grade"] == r["initial_grade"] == key and sign * r["delta_m"] >= 0]
        summary[side + "_only_clear_both_times_no_depth_loss"] = dict(
            n=len(stable), attempted_completed=sum(r["completed"] for r in stable))
    if rows:
        gaps = [r["delta_m"] for r in rows]
        summary["mean_depth_difference_m"] = float(np.mean(gaps))
        summary["median_depth_difference_m"] = float(np.median(gaps))
        summary["clear_difference_pp"] = 100 * (summary["model_clear"] - summary["player_clear"]) / len(rows)
    return summary


def intervals(groups):
    # Draw whole matches, retaining both options from each decision and weighting each pair equally.
    totals = np.array([[g["n"], g["model_clear"] - g["player_clear"],
                        g["n"] * g.get("mean_depth_difference_m", 0)] for g in groups])
    rng = np.random.default_rng(SPEC["seed"])
    draw = rng.integers(len(groups), size=(SPEC["bootstrap_draws"], len(groups)))
    counts, clear, depth = totals[draw].sum(axis=1).T
    keep = counts > 0
    return dict(valid_draws=int(keep.sum()),
                clear_difference_pp=np.percentile(100 * clear[keep] / counts[keep], [2.5, 97.5]).tolist(),
                mean_depth_difference_m=np.percentile(depth[keep] / counts[keep], [2.5, 97.5]).tolist())


def main():
    start = time.perf_counter()
    lock, ids = read_lock()
    archive = json.loads((SOURCE / "results.json").read_bytes())
    prior = json.loads((SOURCE / "attempted_picks.json").read_bytes())
    if (ids != SPEC["matches"] or archive["cutoff_sha256"] != digest(SOURCE / "cutoff.json")
            or prior["original_results_sha256"] != digest(SOURCE / "results.json")):
        raise ValueError("Archive, split or cutoff mismatch")
    games, all_rows = {}, []
    groups = {"all": lambda r: True, "outfield": lambda r: r["outfield"],
              "outfield_detected_nonhigh": lambda r: r["outfield"] and r["detected"] and not r["high"]}
    for mid in ids:
        counts, rows = match(mid, lock["cutoff_m"], archive, prior)
        games[mid] = dict(flow=counts)
        for key, include in groups.items():
            games[mid][key] = summarize([r for r in rows if include(r)])
        all_rows.extend(rows)
    totals = {key: sum((g["flow"][key] for g in games.values()), Counter()) for key in ("all", "outfield")}
    if totals["outfield"]["issued"] != archive["outfield"]["issued"]:
        raise ValueError("Outfield count mismatch")
    pooled = {}
    for key, include in groups.items():
        pooled[key] = summarize([r for r in all_rows if include(r)])
        pooled[key]["match_bootstrap_95"] = intervals([g[key] for g in games.values()])
    examples = {}
    for r in sorted(all_rows, key=lambda x: (ids.index(x["match_id"]), x["period"], x["frame"])):
        band = depth_band(r["delta_m"])
        if r["outfield"] and r["grade"] == "only_model_clear" and band != "within_5m":
            examples.setdefault(band, r)
    result = dict(flow=totals, pooled=pooled, by_match=games, examples=examples,
                  cutoff_m=lock["cutoff_m"], protocol_sha256=digest(HERE / "protocol.json"),
                  source_sha256=digest(SOURCE / "results.json"), script_sha256=digest(Path(__file__)),
                  runtime_seconds=round(time.perf_counter() - start, 2))
    dest = HERE / "results.json"
    temp = dest.with_suffix(".json.tmp")
    temp.write_text(json.dumps(result, indent=2, allow_nan=False, ensure_ascii=False) + "\n", encoding="utf8")
    temp.replace(dest)
    print(json.dumps(dict(flow=totals, outfield=pooled["outfield"], examples=examples), indent=2))


if __name__ == "__main__":
    main()
