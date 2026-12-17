"""Set the single operating threshold from development margins alone."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import math
import statistics

ROOT = Path(__file__).resolve().parent


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    protocol_path = ROOT / "protocol.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf8"))
    development = protocol["development_matches"]
    evaluation = protocol["evaluation_matches"]
    if set(development) & set(evaluation):
        raise ValueError("Development and evaluation matches overlap")
    groups, digests, release_counts = {}, {}, {}
    for match_id in development:
        path = ROOT / "private" / f"{match_id}.jsonl"
        digests[str(match_id)] = sha(path)
        values = []
        ids = set()
        for line in path.read_text(encoding="utf8").splitlines():
            row = json.loads(line)
            if int(row["match_id"]) != match_id or row["event_id"] in ids:
                raise ValueError("Invalid development event identity")
            ids.add(row["event_id"])
            margin = row["raw_margin_m"]
            if row["n_options"] >= 2:
                if margin is None or not math.isfinite(margin):
                    raise ValueError("Eligible menu without a usable margin")
                values.append(margin)
            elif margin is not None:
                raise ValueError("Margin for an ineligible menu")
        if not values:
            raise ValueError("No development margins")
        groups[str(match_id)] = values
        release_counts[str(match_id)] = len(ids)
    pooled = [value for margins in groups.values() for value in margins]
    cutoff = statistics.median(pooled)
    by_match = {
        mid: {"releases": release_counts[mid], "eligible": len(margins),
              "issued": sum(value >= cutoff for value in margins),
              "ties": sum(value == cutoff for value in margins)}
        for mid, margins in groups.items()
    }
    receipt = {"cutoff_m": cutoff, "criterion": "raw_margin_m >= cutoff_m",
               "development_file_sha256": digests, "protocol_sha256": sha(protocol_path),
               "extractor_sha256": sha(ROOT / "extract.py"), "calibrator_sha256": sha(Path(__file__)),
               "eligible_development_menus": len(pooled),
               "issued_development_menus": sum(value >= cutoff for value in pooled),
               "by_match": by_match}
    output = ROOT / "cutoff.json"
    if output.exists():
        saved = json.loads(output.read_text(encoding="utf8"))
        if receipt != {k:v for k,v in saved.items() if k != "locked_utc"}:
            raise ValueError("Previously locked cutoff differs from this run")
    else:
        receipt["locked_utc"] = datetime.now(timezone.utc).isoformat()
        with output.open("x", encoding="utf8") as f:
            json.dump(receipt, f, indent=2, allow_nan=False)
            f.write("\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
