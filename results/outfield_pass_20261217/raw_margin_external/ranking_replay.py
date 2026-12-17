"""Rank each issued lane against its realized alternatives, using frozen menu files."""

import json
import math
from statistics import fmean

from summarize import ROOT, digest, read_lock, score_row, summarize


def compare(row):
    options = row["options"]
    clearances = [opt["clearance_true_m"] for opt in options]
    if any(x is None or not math.isfinite(x) for x in clearances):
        raise ValueError(f"Incomplete option grades in {row['match_id']}/{row['event_id']}")
    blocked = [x <= 1.8 for x in clearances]
    if blocked != [opt["blocked"] for opt in options]:
        raise ValueError("Option clearance and recorded grade disagree")
    chosen = row["chosen_index"]
    if all(blocked):
        situation = "all_blocked"
    elif not any(blocked):
        situation = "all_open"
    elif blocked[chosen]:
        situation = "mixed_chosen_blocked"
    else:
        situation = "mixed_chosen_open"
    highest = max(clearances)
    winners = clearances.count(highest)
    best = clearances[chosen] == highest
    return {
        "situation": situation,
        "strict_win": best and winners == 1,
        "shared_best": best and winners > 1,
        "random_pick": 1 / len(options),
        "strict_random_pick": (winners == 1) / len(options),
    }


def rank_summary(comparisons):
    n = len(comparisons)
    strict = sum(r["strict_win"] for r in comparisons)
    tied = sum(r["shared_best"] for r in comparisons)
    return {
        "issued": n, "strict_best": strict, "tied_best": tied, "behind": n - strict - tied,
        "strict_best_rate": strict / n, "best_including_ties_rate": (strict + tied) / n,
        "mean_one_over_options": fmean(r["random_pick"] for r in comparisons),
        "chance_strict_best": fmean(r["strict_random_pick"] for r in comparisons),
    }


def main():
    lock, matches = read_lock()
    previous = json.loads((ROOT / "results.json").read_bytes())
    if previous["cutoff_sha256"] != digest(ROOT / "cutoff.json"):
        raise ValueError("Original result does not match the frozen cutoff")
    all_issues, by_match = [], {}
    for mid in matches:
        filename = ROOT / "private" / f"{mid}.jsonl"
        if digest(filename) != previous["evaluation_file_sha256"][str(mid)]:
            raise ValueError(f"Input hash mismatch for {mid}")
        reports, issues = [], []
        with filename.open(encoding="utf8") as stream:
            for line in stream:
                row = json.loads(line)
                report = score_row(row, lock["cutoff_m"])
                reports.append(report)
                if report["issued"]:
                    issues.append(compare(row))
        if summarize(reports) != previous["by_match"][str(mid)]:
            raise ValueError(f"Counts differ from the frozen replay for {mid}")
        all_issues.extend(issues)
        by_match[str(mid)] = rank_summary(issues)
    if len(all_issues) != previous["pooled"]["issued"]:
        raise ValueError("Pooled recommendation total differs from previous replay")
    groups = ("all_open", "mixed_chosen_open", "mixed_chosen_blocked", "all_blocked")
    by_situation = {k: rank_summary([r for r in all_issues if r["situation"] == k]) for k in groups}
    results = {
        "cutoff_m": lock["cutoff_m"], "original_results_sha256": digest(ROOT / "results.json"),
        "grade": "Strictly greatest tracked clearance at +0.8 s. Exact ties at the maximum reported separately.",
        "chance": "mean_one_over_options is the requested 1/k baseline. chance_strict_best assigns zero probability of an outright win to any decision with a tied maximum.",
        "pooled": rank_summary(all_issues), "by_match": by_match, "by_situation": by_situation,
    }
    (ROOT / "ranking_replay.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
