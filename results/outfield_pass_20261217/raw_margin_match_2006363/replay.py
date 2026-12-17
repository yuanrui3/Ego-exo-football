"""Apply the three previously fixed quiz rules to the separately held-aside fixture."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
SEVEN = WORK / "raw_margin_external"
FIXTURE = WORK / "outfield_fresh_match_20261208T044550Z"
sys.path.insert(0, str(WORK))
from raw_margin_external import extract
from raw_margin_external.summarize import digest, read_lock, score_row, summarize


def read(path):
    return json.loads(path.read_bytes())


def verify_inputs(spec):
    mid = spec["match_id"]
    paths = {"cutoff": SEVEN / "cutoff.json", "extractor": SEVEN / "extract.py",
             "seven_match_floor": SEVEN / "floor_replay.json", "match_source": FIXTURE / "source_receipt.json"}
    for key, path in paths.items():
        if digest(path) != spec["receipt_sha256"][key]:
            raise ValueError(f"Locked input changed: {path}")
    lock, evaluated = read_lock()
    rules = spec["rules"]
    earlier = read(paths["seven_match_floor"])
    if (mid in evaluated or mid in map(int, lock["development_file_sha256"])
            or rules["original_margin_at_least_m"] != lock["cutoff_m"]
            or rules["additional_projected_clearance_strictly_over_m"] != earlier["strict_projected_floor_m"]
            or rules["raised_margin_at_least_m"] != earlier["boundary_for_pooled_margin"]["margin_m"]):
        raise ValueError("Fixture or thresholds disagree with prior work")
    source = read(paths["match_source"])
    for filename, item in source["files"].items():
        if digest(FIXTURE / "private/raw/matches" / str(mid) / filename) != item["sha256"]:
            raise ValueError(f"Unverified match data: {filename}")
    return digest(paths["match_source"])


def evaluate(rows, rules):
    margin = rules["original_margin_at_least_m"]
    scored = [(r, score_row(r, margin)) for r in rows]
    eligible = [r for r, graded in scored if graded["eligible"]]
    original = [r for r, graded in scored if graded["issued"]]
    floor = [r for r in original if r["options"][r["chosen_index"]]["clearance_cv_m"]
            > rules["additional_projected_clearance_strictly_over_m"]]
    raised = [r for r in eligible if r["raw_margin_m"] >= rules["raised_margin_at_least_m"]]
    ordered = sorted(eligible, key=lambda r: (-r["raw_margin_m"], r["event_id"]))
    matched = ordered[:len(floor)]

    def rates(group):
        graded = [r for r in group if r["blocked"] is not None]
        blocked = sum(r["blocked"] for r in graded)
        return {"issued": len(group), "graded": len(graded), "blocked": blocked,
                "blocked_rate": blocked / len(graded) if graded else None,
                "coverage_eligible": len(group) / len(eligible) if eligible else None,
                "coverage_releases": len(group) / len(rows) if rows else None}

    ranking = {"strictly_clearest": 0, "tied_for_clearest": 0, "another_clearest": 0, "missing": 0}
    for r in original:
        clear = [o["clearance_true_m"] for o in r["options"]]
        if any(c is None for c in clear):
            ranking["missing"] += 1
            continue
        chosen = clear[r["chosen_index"]]
        if chosen < max(clear):
            ranking["another_clearest"] += 1
        elif clear.count(chosen) > 1:
            ranking["tied_for_clearest"] += 1
        else:
            ranking["strictly_clearest"] += 1
    return {"original": summarize([s for _, s in scored]), "original_rank": ranking,
            "floor": rates(floor), "raised_margin": rates(raised),
            "within_match_equal_count": rates(matched)}


def main():
    spec = read(HERE / "protocol.json")
    mid = spec["match_id"]
    source_hash = verify_inputs(spec)
    extract.verify_freeze()
    model, temp = extract.joblib.load(extract.FROZEN / "private/downstream/probes.joblib")["cv_physics_hgb"]
    # Redirect only input and output roots while executing the exact frozen match extractor.
    with patch.object(extract, "EXTERNAL", FIXTURE), patch.object(extract, "ROOT", HERE):
        extract.run_match(mid, model, temp)
    file = HERE / "private" / f"{mid}.jsonl"
    with file.open(encoding="utf8") as stream:
        rows = list(map(json.loads, stream))
    if len({r["event_id"] for r in rows}) != len(rows) or any(r["match_id"] != mid for r in rows):
        raise ValueError("Unexpected or duplicate event identities")
    players = [r for r in rows if r["role_group"] == "outfield"]
    old = read(FIXTURE / "results.json")
    if len(rows) != old["attrition"]["retained"] or len(players) != old["role_counts"]["outfield"]:
        raise ValueError("Retained release populations do not reproduce the earlier fixture analysis")
    results = {"match_id": mid, "protocol_sha256": digest(HERE / "protocol.json"), "source_sha256": source_hash,
               "menu_sha256": digest(file), "rules": spec["rules"], "all": evaluate(rows, spec["rules"]),
               "outfield": evaluate(players, spec["rules"])}
    (HERE / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(json.dumps(results["all"]))


if __name__ == "__main__":
    main()
