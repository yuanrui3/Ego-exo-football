"""Verify public results using only the standard library and aggregate evidence."""
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parent
STUDY = ROOT / "phase3"
LOCK = "16fc9975be90a793450bd67c21cd4984df8cd7a4b566e1c0ddb42c8af199540d"
ARMS = ("reference", "proposed")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def verify_hash(path, expected):
    check(sha256(path.read_bytes()).hexdigest() == expected, f"Digest mismatch for {path.name}")


def verify_totals(data):
    games = list(data["games"].values())
    for key, total in data["flow"].items():
        if key != "by_condition":
            check(sum(g[key] for g in games) == total, f"Game total mismatch for {key}")
    for g in games:
        check(g["strict"] + g["offset"] == g["linked"], "Unbalanced alignment")
        check(g["linked"] + g["excluded"] == g["outfield"], "Unbalanced exclusions")
    for view, metrics in data["comparisons"].items():
        rows = [g["by_condition"][view] for g in games]
        totals = data["flow"]["by_condition"][view]
        for key, total in totals.items():
            check(sum(r[key] for r in rows) == total, f"Flow mismatch for {view}/{key}")
        for row in rows:
            check(row["open"] == row["outside"] + sum(row[a] for a in ARMS), "Unbalanced choices")
        for outcome, metric in metrics.items():
            counts = [r["outcomes"][outcome] for r in rows]
            for i, arm in enumerate(ARMS):
                yes = sum(c[i]["yes"] for c in counts)
                n = sum(c[i]["n"] for c in counts)
                check(0 <= yes <= n <= totals[arm], "Invalid denominator")
                if outcome == "advance_keep":
                    check(n == totals[arm], "Missing primary outcomes")
                m = metric[arm]
                check((yes, n) == (m["yes"], m["n"]), f"Count mismatch for {view}/{outcome}")
                check(n > 0 and isclose(100 * yes / n, m["pct"]), f"Rate mismatch for {view}/{outcome}")
            check(sum(all(c["n"] for c in pair) for pair in counts) == metric["games_both"],
                  f"Support mismatch for {view}/{outcome}")
            delta = metric["proposed"]["pct"] - metric["reference"]["pct"]
            check(isclose(delta, metric["crude"]["pp"], abs_tol=1e-9), "Raw contrast mismatch")


def verify_screen(data):
    metrics = data["comparisons"]["main"]
    primary = metrics["advance_keep"]
    criteria = {
        "sample": (len(data["games"]) == 16 and primary["games_both"] >= 12
                   and all(primary[a]["n"] >= 50 for a in ARMS)),
        "identified": primary["adjusted"]["pp"] is not None,
        "progress": primary["adjusted"]["lo"] > 0,
        "failure": metrics["failed"]["adjusted"]["hi"] <= 5,
        "possession": metrics["kept_or_shot"]["adjusted"]["lo"] >= -5,
    }
    check(criteria == data["screen"]["criteria"], "Decision checks disagree")
    check(all(criteria.values()) == data["screen"]["meets_screen"], "Verdict mismatch")
    check(not all(criteria.values()), "Unexpected policy change")


def main():
    verify_hash(STUDY / "lock.json", LOCK)
    lock = read(STUDY / "lock.json")
    for name, expected in lock["sha256"].items():
        verify_hash(STUDY / name, expected)
    scan = ROOT / "ego_scan_prior_20261208T040349Z"
    for name, expected in read(scan / "freeze.json")["sha256"].items():
        if not name.startswith("private/"):
            verify_hash(scan / name, expected)
    dev = read(ROOT / "external_pff" / "protocol.json")["matches"]
    files = set(read(STUDY / "sizes.json"))
    valid = sorted(int(name.split(".")[0]) for name in files if name.endswith(".json"))
    check(files == {f"{m}.{ext}" for m in valid for ext in ("json", "jsonl.bz2")}, "Incomplete manifest")
    check(dev == list(range(3813, 3820)) and len(valid) == 16, "Unexpected sample")
    check(set(dev + [3812]).isdisjoint(valid), "Previously used game in validation")
    render = runpy.run_path(str(STUDY / "tables.py"))["make"]
    for split, ids in (("development", dev), ("validation", valid)):
        data = read(STUDY / f"{split}.json")
        check(data["lock"] == LOCK and data["split"] == split, "Wrong inputs")
        check(data["ids"] == ids == [int(k) for k in data["games"]], "Match IDs differ")
        if split == "development":
            for m in ids:
                check(lock["development_menus"][f"{m}.json"] == data["games"][str(m)]["menu_sha"],
                      "Development receipt mismatch")
            check(data["screen"] is None, "Development used to decide validation")
        else:
            verify_screen(data)
        for name, expected in data["code"].items():
            verify_hash(STUDY / name, expected)
        verify_totals(data)
        check(render(data) == (STUDY / f"{split}.md").read_text(encoding="utf8"), "Stale report tables")
        main_counts = data["flow"]["by_condition"]["main"]
        print(split, len(ids), "games,", sum(main_counts[a] for a in ARMS), "attempts")
    print("Verified source locks, split, aggregate counts, raw differences, tables and decision.")


if __name__ == "__main__":
    main()
