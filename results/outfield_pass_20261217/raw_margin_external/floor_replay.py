"""Compare an absolute clearance floor with margin-only selection at equal coverage."""
import json
from dataclasses import dataclass

from summarize import ROOT, digest, ratio, read_lock, score_row


FLOOR_M = 1.8


@dataclass(frozen=True)
class Pick:
    match_id: int
    event_id: str
    margin: float
    projected_clearance: float
    blocked: bool | None
    all_lanes_blocked: bool


def top_margins(picks, count):
    ordered = sorted(picks, key=lambda p: (-p.margin, p.match_id, p.event_id))
    if not 0 <= count <= len(ordered):
        raise ValueError("Invalid comparison coverage")
    if not count:
        return [], {"margin_m": None, "tied_at_boundary": 0, "selected_at_boundary": 0}
    boundary = ordered[count - 1].margin
    return ordered[:count], {
        "margin_m": boundary,
        "tied_at_boundary": sum(p.margin == boundary for p in ordered),
        "selected_at_boundary": sum(p.margin == boundary for p in ordered[:count]),
    }


def frequencies(picks, eligible, releases):
    blocked = sum(p.blocked is True for p in picks)
    graded = sum(p.blocked is not None for p in picks)
    return {"issued": len(picks), "graded": graded, "blocked": blocked,
            "blocked_rate": ratio(blocked, graded), "coverage_eligible": ratio(len(picks), eligible),
            "coverage_releases": ratio(len(picks), releases)}


def analyze(picks, releases, cutoff, matched_b, pooled_b):
    initial = [p for p in picks if p.margin >= cutoff]
    floor = [p for p in initial if p.projected_clearance > FLOOR_M]
    removed = [p for p in initial if p.projected_clearance <= FLOOR_M]
    if len(matched_b) != len(floor):
        raise ValueError("Margin-only benchmark does not match floor coverage")
    n = len(picks)
    return {
        "eligible": n, "releases": releases,
        "original": frequencies(initial, n, releases),
        "floor": frequencies(floor, n, releases),
        "margin_matched": frequencies(matched_b, n, releases),
        "margin_pooled": frequencies(pooled_b, n, releases),
        "at_projected_floor_among_original": sum(p.projected_clearance == FLOOR_M for p in initial),
        "removed_by_floor": {"count": len(removed), "blocked": sum(p.blocked is True for p in removed),
                             "all_lanes_blocked": sum(p.all_lanes_blocked for p in removed)},
    }


def compare(games, arm):
    values = [(g["floor"]["blocked_rate"], g[arm]["blocked_rate"]) for g in games.values()]
    return {"better": sum(a < b for a, b in values), "equal": sum(a == b for a, b in values),
            "worse": sum(a > b for a, b in values)}


def main():
    lock, matches = read_lock()
    original = json.loads((ROOT / "results.json").read_bytes())
    if digest(ROOT / "cutoff.json") != original["cutoff_sha256"]:
        raise ValueError("Development lock differs from the saved replay")
    cutoff = lock["cutoff_m"]
    populations, releases = {}, {}
    for mid in matches:
        path = ROOT / "private" / f"{mid}.jsonl"
        receipt = json.loads((ROOT / "receipts" / f"{mid}.json").read_bytes())
        identity = digest(path)
        if identity != original["evaluation_file_sha256"][str(mid)] or identity != receipt["output_sha256"]:
            raise ValueError(f"Saved menu digest differs in {mid}")
        releases[mid] = 0
        pops = []
        with path.open(encoding="utf8") as stream:
            for line in stream:
                row = json.loads(line)
                scored = score_row(row, cutoff)
                releases[mid] += 1
                if scored["eligible"]:
                    opts = row["options"]
                    pops.append(Pick(mid, scored["event_id"], scored["raw_margin_m"],
                                     opts[row["chosen_index"]]["clearance_cv_m"], scored["ranker_pick_blocked"],
                                     all(o["blocked"] is True for o in opts)))
        populations[mid] = pops

    all_picks = [p for picks in populations.values() for p in picks]
    total_floor = sum(p.margin >= cutoff and p.projected_clearance > FLOOR_M for p in all_picks)
    pooled_b, pooled_boundary = top_margins(all_picks, total_floor)
    groups, all_matched = {}, []
    for mid in matches:
        sub = [p for p in pooled_b if p.match_id == mid]
        picks = populations[mid]
        floor_count = sum(p.margin >= cutoff and p.projected_clearance > FLOOR_M for p in picks)
        matched, boundary = top_margins(picks, floor_count)
        group = analyze(picks, releases[mid], cutoff, matched, sub)
        group["boundary_for_matched_margin"] = boundary
        historic = original["by_match"][str(mid)]
        if (group["original"]["issued"], group["original"]["blocked"], group["eligible"], group["releases"]) != (
                historic["issued"], historic["issued_blocked"], historic["eligible"], historic["releases"]):
            raise ValueError(f"Frozen replay denominator mismatch in {mid}")
        groups[mid] = group
        all_matched.extend(matched)
    pooled = analyze(all_picks, sum(releases.values()), cutoff, all_matched, pooled_b)
    output = {
        "scope": "Exploratory retrospective replay of the same seven matches.",
        "frozen_margin_m": cutoff, "strict_projected_floor_m": FLOOR_M,
        "rule_a": "Issue the frozen pick if margin >= frozen cutoff and chosen projected clearance > 1.8 m.",
        "margin_matched": "Select the largest margins separately in each game up to its Rule A count.",
        "margin_pooled": "Select the largest margins across all seven games up to the total Rule A count.",
        "tie_breaker": "Ascending numeric match ID and lexical event ID within equal margins.",
        "inputs_sha256": original["evaluation_file_sha256"], "cutoff_sha256": original["cutoff_sha256"],
        "boundary_for_pooled_margin": pooled_boundary, "pooled": pooled, "by_match": groups,
        "floor_by_game_vs_margin_matched": compare(groups, "margin_matched"),
        "floor_by_game_vs_margin_pooled": compare(groups, "margin_pooled"),
    }
    (ROOT / "floor_replay.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(json.dumps({k: output[k] for k in ("pooled", "floor_by_game_vs_margin_matched",
                                           "floor_by_game_vs_margin_pooled", "boundary_for_pooled_margin")}))


if __name__ == "__main__":
    main()
