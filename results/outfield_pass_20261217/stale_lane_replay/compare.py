"""Abstention replay of the original three-match simultaneous-option benchmark."""
import csv
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "private/options.jsonl"
RULES = ("raw", "discounted")


def margins(group):
    options = group["options"]
    chosen = group["chosen_index"]
    pick = options[chosen]
    alternatives = [o for i, o in enumerate(options) if i != chosen]
    if not alternatives or chosen != min(range(len(options)), key=lambda i: options[i]["risk"]):
        raise ValueError("Recommendation differs from frozen minimum-risk choice")
    true = [o["clearance_true_m"] for o in options]
    if not (min(true) <= 1.8 < max(true)):
        raise ValueError("Input is not a discordant option menu")
    cv_alternative = max(o["clearance_cv_m"] for o in alternatives)
    true_alternative = max(o["clearance_true_m"] for o in alternatives)
    margin = pick["clearance_cv_m"] - cv_alternative
    age = pick["nearest_defender_age_s"]
    if not (math.isfinite(margin) and 0 <= age <= 15 and all(math.isfinite(x) for x in true)):
        raise ValueError("Invalid clearance or defender sighting age")
    return {
        "match_id": int(group["match_id"]), "event_id": str(group["event_id"]),
        "period": group["period"], "release_frame": int(group["frame"]),
        "n_options": len(options), "recommended_player_id": pick["player_id"],
        "recommended_option_id": pick["option_id"], "predicted_risk": pick["risk"],
        "predicted_chosen_clearance_m": pick["clearance_cv_m"],
        "predicted_best_alternative_m": cv_alternative, "limiting_defender_age_s": age,
        "raw_margin_m": margin, "discounted_margin_m": margin - 6.5 * age,
        "true_chosen_clearance_m": pick["clearance_true_m"], "true_best_alternative_m": true_alternative,
        "blocked_pick": int(pick["clearance_true_m"] <= 1.8),
        "worse_clearance_than_best_alternative": int(pick["clearance_true_m"] < true_alternative),
    }


def error_counts(rows):
    return {"n": len(rows), "blocked": sum(r["blocked_pick"] for r in rows),
            "lower_clearance": sum(r["worse_clearance_than_best_alternative"] for r in rows)}


def compare(rows):
    if len({r["event_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate pass ID within match")
    quota = len(rows) // 2
    if not quota:
        raise ValueError("Empty top half")
    stats = {"all": error_counts(rows)}
    top_rows = []
    for rule in RULES:
        ordered = sorted(rows, key=lambda r: (-r[f"{rule}_margin_m"], r["release_frame"], r["event_id"]))
        for rank, r in enumerate(ordered, start=1):
            r[f"{rule}_rank"] = rank
            r[f"{rule}_retained"] = int(rank <= quota)
        selection = ordered[:quota]
        stats[rule] = {**error_counts(selection), "cutoff_m": selection[-1][f"{rule}_margin_m"]}
        for rank, r in enumerate(selection, 1):
            top_rows.append({"match_id": r["match_id"], "rule": rule, "rank": rank,
                             "event_id": r["event_id"], "period": r["period"], "release_frame": r["release_frame"],
                             "recommended_player_id": r["recommended_player_id"], "confidence_margin_m": r[f"{rule}_margin_m"],
                             "limiting_defender_age_s": r["limiting_defender_age_s"], "blocked_pick": r["blocked_pick"],
                             "worse_clearance_than_best_alternative": r["worse_clearance_than_best_alternative"]})
    stats["retained_by_both"] = sum(r["raw_retained"] and r["discounted_retained"] for r in rows)
    for metric in ("blocked", "lower_clearance"):
        reduction = stats["raw"][metric] - stats["discounted"][metric]
        stats[metric + "_reduction_pp"] = 100 * reduction / quota
        stats[metric + "_meets_five_points"] = 100 * reduction >= 5 * quota
    return stats, top_rows


def write_csv(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    protocol = ROOT / "protocol.json"
    matches = json.loads(protocol.read_text(encoding="utf8"))["matches"]
    by_match = defaultdict(list)
    for line in INPUT.read_text(encoding="utf8").splitlines():
        r = margins(json.loads(line))
        by_match[r["match_id"]].append(r)
    all_rows = [r for mid in matches for r in by_match[mid]]
    if set(by_match) != set(matches) or error_counts(all_rows)["blocked"] != 222 or len(all_rows) != 804:
        raise ValueError("Historical 582/804 benchmark did not reproduce")
    by_result, top_rows = {}, []
    for mid in matches:
        by_result[mid], selected = compare(by_match[mid])
        top_rows.extend(selected)
    decisions = {metric: sum(m[metric + "_meets_five_points"] for m in by_result.values())
                 for metric in ("blocked", "lower_clearance")}
    summary = {
        "source_sha256": hashlib.sha256(INPUT.read_bytes()).hexdigest(),
        "protocol_sha256": hashlib.sha256(protocol.read_bytes()).hexdigest(),
        "total": error_counts(all_rows), "by_match": by_result, "qualifying_matches": decisions,
        "decision": "keep" if decisions["blocked"] >= 2 else "drop",
    }
    write_csv(ROOT / "top_half.csv", top_rows)
    write_csv(ROOT / "all_possessions.csv", sorted(all_rows, key=lambda r: (r["match_id"], r["raw_rank"])))
    (ROOT / "results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
