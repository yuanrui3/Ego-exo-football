"""Development-only screen for a second passing option, independent of the actual choice."""
from collections import Counter
from itertools import product
import json
from pathlib import Path
import time

from compare import HERE, SOURCE, digest, load_or_build_match_cache, np, paths, read_lock, score_row
from extract import DEV, project
from snapshot import snapshot
from verify import reference_clearance


RULE = json.loads((HERE / "alternative_protocol.json").read_bytes())


def select(options, winner, visible, x):
    # Only pre-kick scores and positions enter this function.
    if winner not in visible:
        return "first_choice_out_of_view_or_pitch", None
    others = [i for i in visible if i != winner]
    if not others:
        return "no_visible_in_bounds_alternative", None
    advanced = [i for i in others if x[i] - x[winner] >= RULE["depth_m"]]
    if not advanced:
        return "no_depth_gain", None
    clear = [i for i in advanced if options[i]["clearance_cv_m"] > RULE["radius_m"]]
    if not clear:
        return "insufficient_projected_space", None
    limit = options[winner]["risk"] + RULE["max_risk_increase"]
    similar = [i for i in clear if options[i]["risk"] <= limit]
    if not similar:
        return "risk_gap", None
    return "offered", min(similar, key=lambda i: (-x[i], options[i]["risk"], i))


def evaluate(mid, lock):
    raw, cache = paths(mid)
    receipt = json.loads((SOURCE / f"receipts/{mid}.json").read_bytes())
    metadata = raw / f"matches/{mid}/{mid}_match.json"
    if (digest(cache / f"matches/{mid}.npz") != receipt["cache_sha256"]
            or digest(metadata) != receipt["input_sha256"][metadata.name]):
        raise ValueError("Development tracking or metadata changed")
    meta, periods = load_or_build_match_cache(mid, raw_dir=raw, cache_dir=cache)
    half_size = np.array([meta.pitch_length, meta.pitch_width]) / 2
    lookup = {int(pid): j for j, pid in enumerate(meta.player_ids)}
    counts, pairs = Counter(), []
    with (SOURCE / f"private/{mid}.jsonl").open(encoding="utf8") as stream:
        for row in map(json.loads, stream):
            if not score_row(row, lock["cutoff_m"])["issued"]:
                continue
            counts["issued_all"] += 1
            if row["role_group"] != "outfield":
                continue
            counts["issued_outfield"] += 1
            pt = periods[row["period"]]
            fi = row["frame"] - pt.start_frame
            actor = lookup[row["passer_id"]]
            if not pt.is_detected[actor, fi]:
                counts["passer_undetected"] += 1
                continue
            s = snapshot(meta, pt, actor, fi, "movement_causal")
            ids = [lookup[o["player_id"]] for o in row["options"]]
            points = project(s["last_xy"][ids], s["last_vel"][ids], s["age_s_now"][ids])
            visible = np.flatnonzero(s["vis_now"][ids] & pt.is_detected[ids, fi]
                                     & np.all(np.abs(points) <= half_size, axis=1))
            x = s["last_xy"][ids, 0].astype(float)
            first = row["chosen_index"]
            status, other = select(row["options"], first, visible, x)
            counts[status] += 1
            if other is None:
                continue
            # Grade both lanes on the observed trajectory only after selecting the pair.
            grades = []
            for i in (first, other):
                d = reference_clearance(pt, fi, ids[i], actor, meta.team_ids != meta.team_ids[actor])
                if d is None or abs(d - row["options"][i]["clearance_true_m"]) > 2e-5:
                    raise ValueError("Missing or inconsistent lane grade")
                grades.append(d > RULE["radius_m"])
            future = pt.xy[ids, fi + 8, 0].astype(float) * s["attack_sign"]
            pairs.append((grades[0], grades[1], x[other] - x[first], future[other] - future[first]))
    if counts["issued_all"] != lock["by_match"][str(mid)]["issued"]:
        raise ValueError("Development issue count changed")
    return counts, pairs


def stats(pairs):
    first = sum(p[0] for p in pairs)
    alternative = sum(p[1] for p in pairs)
    return dict(n=len(pairs), first_clear=first, alternative_clear=alternative,
                first_only_clear=sum(a and not b for a, b, _, _ in pairs),
                alternative_only_clear=sum(b and not a for a, b, _, _ in pairs),
                clear_delta_pp=100 * (alternative - first) / len(pairs) if pairs else None,
                median_gain_m=float(np.median([p[2] for p in pairs])) if pairs else None,
                median_gain_800ms_m=float(np.median([p[3] for p in pairs])) if pairs else None)


def main():
    start = time.perf_counter()
    lock, external = read_lock()
    if RULE["split"] != DEV or set(DEV) & set(external):
        raise ValueError("Expected original development games only")
    games, samples, counts = {}, [], Counter()
    for mid in DEV:
        flow, pairs = evaluate(mid, lock)
        counts.update(flow)
        games[mid] = dict(flow=flow, **stats(pairs))
        samples.append(pairs)
    pooled = stats(sum(samples, []))
    gaps = [stats(sum(draw, []))["clear_delta_pp"] for draw in product(samples, repeat=len(DEV)) if any(draw)]
    support = all(g["n"] >= RULE["min_pairs_per_game"] for g in games.values())
    passed = (support and pooled["clear_delta_pp"] >= -100 * RULE["max_clear_rate_loss"]
              and pooled["median_gain_800ms_m"] >= RULE["depth_m"])
    result = dict(flow=counts, pooled=pooled, by_match=games, enough_support=support, passed=passed,
                  clear_delta_pp_match_bootstrap_95=np.percentile(gaps, [2.5, 97.5]).tolist() if gaps else None,
                  nonempty_resamples=len(gaps), protocol_sha256=digest(HERE / "alternative_protocol.json"),
                  cutoff_sha256=digest(SOURCE / "cutoff.json"), script_sha256=digest(Path(__file__)),
                  runtime_seconds=round(time.perf_counter() - start, 2))
    dest = HERE / "alternative_results.json"
    temp = dest.with_suffix(".json.tmp")
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
    temp.replace(dest)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
