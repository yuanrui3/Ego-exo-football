"""Apply the locked development threshold to each eligible evaluation menu."""
import csv
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CLOSED_STATUS_EXCEPTION = 1953632


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_lock():
    lock = json.loads((ROOT / "cutoff.json").read_bytes())
    protocol = json.loads((ROOT / "protocol.json").read_bytes())
    dev = protocol["development_matches"]
    tests = protocol["evaluation_matches"]
    if len(set(dev + tests)) != len(dev) + len(tests):
        raise ValueError("Overlapping or duplicated matches")
    hashes = lock["development_file_sha256"]
    if set(hashes) != set(map(str, dev)) or not math.isfinite(lock["cutoff_m"]):
        raise ValueError("Invalid development-set freeze")
    required = {ROOT / "protocol.json": lock["protocol_sha256"],
                ROOT / "extract.py": lock["extractor_sha256"],
                ROOT / "set_cutoff.py": lock["calibrator_sha256"]}
    required.update({ROOT / "private" / f"{mid}.jsonl": hashes[str(mid)] for mid in dev})
    for path, expected in required.items():
        if digest(path) != expected:
            raise ValueError(f"Locked input changed: {path.name}")
    return lock, tests


def score_row(row, cutoff):
    count, margin = row["n_options"], row["raw_margin_m"]
    eligible = count >= 2
    if eligible != (margin is not None):
        raise ValueError("Inconsistent menu eligibility and margin")
    if eligible:
        options = row["options"]
        if len(options) != count or len({o["player_id"] for o in options}) != count:
            raise ValueError("Duplicate or missing candidate")
        chosen = min(range(count), key=lambda i: options[i]["risk"])
        pick = options[chosen]
        if chosen != row["chosen_index"] or row["chosen_player_id"] != pick["player_id"]:
            raise ValueError("Chosen recipient differs from the frozen ranker")
        best_other = max(o["clearance_cv_m"] for i, o in enumerate(options) if i != chosen)
        if not math.isfinite(margin) or margin != pick["clearance_cv_m"] - best_other:
            raise ValueError("Margin does not match the signed clearance difference")
        truth = pick["clearance_true_m"]
        blocked = None if truth is None else truth <= 1.8
        if row["blocked"] is not blocked:
            raise ValueError("Chosen reference grade mismatch")
    issued = eligible and margin >= cutoff
    return {
        "match_id": row["match_id"], "event_id": row["event_id"],
        "period": row["period"], "release_frame": row["frame"], "passer_id": row["passer_id"],
        "role_group": row["role_group"], "n_options": count, "eligible": eligible,
        "raw_margin_m": margin, "ranker_pick_player_id": row["chosen_player_id"],
        "issued": issued, "issued_player_id": row["chosen_player_id"] if issued else None,
        "chosen_true_clearance_m": row["chosen_true_clearance_m"],
        "ranker_pick_blocked": row["blocked"], "discordant_menu": row["discordant"],
    }


def ratio(a, b):
    return a / b if b else None


def summarize(rows):
    eligible_rows = [r for r in rows if r["eligible"]]
    counts = {"releases": len(rows), "eligible": len(eligible_rows)}
    for name, issued in (("issued", True), ("withheld", False)):
        part = [r for r in eligible_rows if r["issued"] == issued]
        graded = [r["ranker_pick_blocked"] for r in part if r["ranker_pick_blocked"] is not None]
        counts[name] = len(part)
        counts[name + "_graded"] = len(graded)
        counts[name + "_blocked"] = sum(graded)
    counts["coverage_eligible"] = ratio(counts["issued"], counts["eligible"])
    counts["coverage_releases"] = ratio(counts["issued"], counts["releases"])
    counts["blocked_rate"] = ratio(counts["issued_blocked"], counts["issued_graded"])
    counts["withheld_blocked_rate"] = ratio(counts["withheld_blocked"], counts["withheld_graded"])
    return counts


def main():
    lock, matches = read_lock()
    cutoff = lock["cutoff_m"]
    records, by_match, hashes = [], {}, {}
    for mid in matches:
        path = ROOT / "private" / f"{mid}.jsonl"
        hashes[str(mid)] = digest(path)
        receipt = json.loads((ROOT / "receipts" / f"{mid}.json").read_bytes())
        if receipt["output_sha256"] != hashes[str(mid)] or receipt["extractor_sha256"] != lock["extractor_sha256"]:
            raise ValueError(f"Extraction receipt mismatch in {mid}")
        with path.open(encoding="utf8") as stream:
            rows = [score_row(json.loads(line), cutoff) for line in stream]
        if not rows or any(r["match_id"] != mid for r in rows) or len({r["event_id"] for r in rows}) != len(rows):
            raise ValueError(f"Invalid evaluation event identities in {mid}")
        records.extend(rows)
        by_match[str(mid)] = summarize(rows)
    summary = {
        "cutoff_m": cutoff, "cutoff_sha256": digest(ROOT / "cutoff.json"),
        "evaluation_file_sha256": hashes, "pooled": summarize(records), "by_match": by_match,
        "outfield": summarize([r for r in records if r["role_group"] == "outfield"]),
        "discordant": summarize([r for r in records if r["discordant_menu"] is True]),
        "six_closed": summarize([r for r in records if r["match_id"] != CLOSED_STATUS_EXCEPTION]),
    }
    with (ROOT / "per_release.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (ROOT / "results.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(json.dumps(summary["pooled"]))


if __name__ == "__main__":
    main()
