"""Descriptive, post-hoc event join. Never feeds back into pair selection."""
from collections import Counter
import json

from pairs import (HERE, SOURCE, RULE, digest, inputs, paths, validate_inputs, write_json)
from outcomes import continuation, possession_links


def observed(mid, selected, expected):
    meta, tracks, _, _ = inputs(mid, expected)
    raw, _ = paths(mid)
    path = raw / f"matches/{mid}/{mid}_dynamic_events.csv"
    receipt = json.loads((SOURCE / f"receipts/{mid}.json").read_bytes())
    if digest(path) != receipt["input_sha256"][path.name]:
        raise ValueError("Event file differs from archived source")
    links = possession_links(path)
    counts = {k: Counter() for k in ("a", "b", "other")}
    for row in selected:
        link = links[row["event"]]
        event = link[0]
        if (row["match"] != mid or (int(event["player_id"]), int(event["period"]), int(event["frame_end"]))
                != (row["passer"], row["period"], row["frame"])
                or event["pass_outcome"] not in ("successful", "unsuccessful") or event["end_type"] != "pass"):
            raise ValueError("Flag and recorded event disagree")
        target = int(event["player_targeted_id"])
        side = "a" if target == row["a"] else "b" if target == row["b"] else "other"
        value, reason = continuation(link, meta, tracks[row["period"]])
        counts[side].update(attempted=1, completed=int(event["pass_outcome"] == "successful"),
                            unresolved=int(value is None), graded=int(value is not None),
                            productive=int(value == 1), shots=int(reason == "shot"))
    return counts


def main():
    _, hashes = validate_inputs()
    metrics = json.loads((HERE / "metrics.json").read_bytes())
    result = {}
    sources = [HERE / "played.py", HERE / "played_protocol.json", HERE / "metrics.json",
               HERE.parent / "receiver_value/outcomes.py"]
    for label in ("development", "replay"):
        file = HERE / f"private/{label}.json"
        flags = json.loads(file.read_bytes())
        sources.append(file)
        by_game = {}
        pooled = {k: Counter() for k in ("a", "b", "other")}
        for mid in RULE[label]:
            rows = [r for r in flags if r["match"] == mid]
            if (len(set(r["event"] for r in rows)) != metrics[label]["by_game"][str(mid)]["pairs"]["flags"]
                    or len(rows) != len(set(r["event"] for r in rows))):
                raise ValueError("Pair ledger changed")
            by_game[mid] = observed(mid, rows, hashes[str(mid)])
            for side in pooled:
                pooled[side].update(by_game[mid][side])
        if sum(s["attempted"] for s in pooled.values()) != len(flags):
            raise ValueError("Incomplete event join")
        result[label] = dict(pooled=pooled, by_game=by_game)
        print(label, pooled)
    result["sha256"] = {p.relative_to(HERE.parent).as_posix(): digest(p) for p in sources}
    write_json(HERE / "played.json", result)


if __name__ == "__main__":
    main()
