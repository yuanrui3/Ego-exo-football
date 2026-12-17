"""Independent ledger checks and descriptive sensitivity to omitting one game."""
import hashlib
import json
from pathlib import Path

from pair_stats import summarize, uncertainty

HERE = Path(__file__).resolve().parent


def main():
    results = json.loads((HERE / "metrics.json").read_bytes())
    factual = json.loads((HERE / "played.json").read_bytes())
    for source in (results, factual):
        for path, expected in source["sha256"].items():
            if hashlib.sha256((HERE.parent / path).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Source changed: {path}")
    report = {}
    for group in ("development", "replay"):
        flags = json.loads((HERE / f"private/{group}.json").read_bytes())
        block = results[group]
        if len({(r["match"], r["event"]) for r in flags}) != len(flags):
            raise ValueError("Multiple pairs at a release")
        if any(len({r["passer"], r["a"], r["b"]}) != 3 or max(r["risk_a"], r["risk_b"]) > .2
               or abs(r["risk_a"] - r["risk_b"]) > .05 + 1e-12 or r["projected_outlets"] < 1 for r in flags):
            raise ValueError("Pair membership or risk check failed")
        if summarize(flags) != block["pooled"]:
            raise ValueError("Aggregate differs from private ledger")
        report[group] = {}
        for mid, game in block["by_game"].items():
            subset = [r for r in flags if r["match"] == int(mid)]
            if summarize(subset) != game["pairs"]:
                raise ValueError("Match grade mismatch")
            observed = factual[group]["by_game"][mid]
            if sum(s.get("attempted", 0) for s in observed.values()) != len(subset):
                raise ValueError("Event join mismatch")
            others = [v["pairs"] for k, v in block["by_game"].items() if k != mid]
            kept = summarize([r for r in flags if r["match"] != int(mid)])
            report[group][mid] = dict(omitted_match=int(mid), remaining_pairs=kept["n"],
                clear_a=kept["clear_a"], clear_b=kept["clear_b"], chain_a=kept["chain_a"],
                chain_b=kept["chain_b"], **uncertainty(others))
    (HERE / "leave_one_out.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print("Verified source hashes, pair identities, scores, match counts and event joins.")


if __name__ == "__main__":
    main()
