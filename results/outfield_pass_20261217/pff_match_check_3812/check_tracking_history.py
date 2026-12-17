"""Audit causal input availability at the PFF pass annotations without scoring outcomes."""
import argparse
import bz2
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def finite_xy(obj):
    return all(isinstance(obj.get(k), (float, int)) and math.isfinite(obj[k]) for k in ("x", "y"))


def identities(events):
    shirts, roles = {}, {}
    for e in events:
        for side in ("homePlayers", "awayPlayers"):
            for p in e[side] or []:
                pid = p.get("playerId")
                if pid is None:
                    continue
                key = (side, str(p["jerseyNum"]))
                if shirts.setdefault(key, pid) != pid or roles.setdefault(pid, p["positionGroupType"]) != p["positionGroupType"]:
                    raise ValueError("Conflicting player identity or role")
    return shirts, roles


def read_tracking(path, shirts, bits):
    timeline = defaultdict(lambda: {"times": [], "masks": [], "frames": []})
    duplicates = Counter()
    annotated = defaultdict(list)
    unknown = set()
    with bz2.open(path, "rb") as stream:
        for line in stream:
            r = json.loads(line)
            period = r["period"]
            if period not in (1, 2):
                continue
            data = timeline[period]
            mask = int(any(finite_xy(b) for b in r["balls"] or []))
            for side in ("homePlayers", "awayPlayers"):
                for p in r[side] or []:
                    key = (side, str(p["jerseyNum"]))
                    if key not in shirts:
                        unknown.add(key)
                    elif finite_xy(p):
                        mask |= bits[shirts[key]]
            if data["frames"] and data["frames"][-1] == r["frameNum"]:
                duplicates[period] += 1
                if data["times"][-1] != r["videoTimeMs"]:
                    raise ValueError("Conflicting timestamps for a repeated frame")
                index = len(data["frames"])-1
                data["masks"][index] &= mask
            else:
                index = len(data["times"])
                data["times"].append(r["videoTimeMs"])
                data["frames"].append(r["frameNum"])
                data["masks"].append(mask)
            if r.get("possession_event_id") is not None:
                annotated[int(r["possession_event_id"])].append((period, index))
    for d in timeline.values():
        for k in d:
            d[k] = np.asarray(d[k])
        if not (np.all(np.diff(d["times"]) > 0) and np.all(np.diff(d["frames"]) > 0)):
            raise ValueError("Non-monotonic tracking within a period")
    return timeline, annotated, sorted(unknown), duplicates


def audit(events_path, tracking_path):
    events = json.loads(events_path.read_bytes())
    if {e["gameId"] for e in events} != {3812}:
        raise ValueError("Expected match 3812")
    shirts, roles = identities(events)
    bits = {pid: 1 << i for i, pid in enumerate(sorted(roles), start=1)}
    tracks, markers, unknown, duplicates = read_tracking(tracking_path, shirts, bits)
    results = defaultdict(Counter)
    exceptions = []
    seen = set()
    for e in events:
        p, game = e["possessionEvents"], e["gameEvents"]
        if p["possessionEventType"] != "PA" or p["nonEvent"] or roles[p["passerPlayerId"]] == "GK":
            continue
        eid = e["possessionEventId"]
        if eid in seen:
            raise ValueError("Duplicate pass ID")
        seen.add(eid)
        half = game["period"]
        d = tracks[half]
        times = d["times"]
        t = 1000 * e["eventTime"]
        j = int(np.searchsorted(times, t))
        near = min((max(0,j-1),min(len(times)-1,j)),key=lambda idx: abs(times[idx]-t))
        direct = (half,near) in markers.get(eid,[])
        verified = abs(times[near]-t) <= 1 and direct
        row = {"passes":1, "id_and_time_within_1ms":int(verified),
               "time_within_1ms":int(abs(times[near]-t)<=1)}
        target = bits.get(p["targetPlayerId"])
        need = 1 | bits[p["passerPlayerId"]] | (target or 0)
        available = bool(target and (int(d["masks"][near]) & need) == need)
        row["ball_passer_target_at_release"] = int(available)
        # Evaluate each clock tick from the matched release toward the past; never use later frames.
        for n in (10,58,150):
            ticks = times[near] - 100.0*np.arange(n+1)
            indices = np.searchsorted(times,ticks,side="right")-1
            within = bool(indices.min()>=0 and np.max(ticks-times[indices])<35)
            key = {10:"one_second",58:"5_8_seconds",150:"15_seconds"}[n]
            row["continuous_"+key] = int(within)
            row["usable_"+key] = int(within and available and abs(times[near]-t)<=1 and
                                       np.all((d["masks"][indices] & need) == need))
        if not row["usable_one_second"]:
            exceptions.append({"pass_id":eid,"clock":p["formattedGameClock"],"passer":p["passerPlayerName"],
                               "target":p["targetPlayerName"],"release_positions":available,
                               "continuous_one_second":bool(row["continuous_one_second"]),
                               "time_error_ms":round(float(times[near]-t),3)})
        for key in ("all", f"half_{half}", "complete" if p["passOutcomeType"]=="C" else "incomplete",
                    "open_play" if game["setpieceType"]=="O" else "other_restart"):
            results[key].update(row)
    with tracking_path.open("rb") as f:
        sha = hashlib.file_digest(f,"sha256").hexdigest()
    return {"match":3812,"tracking_file_sha256":sha,"event_file_sha256":hashlib.sha256(events_path.read_bytes()).hexdigest(),
            "tracking_frames_by_half":{k:len(d["frames"]) for k,d in tracks.items()},
            "unmapped_tracking_jerseys":unknown,"additional_rows_at_repeated_frames_by_half":duplicates,
            "method":"Non-flagged outfield PA attempts. Nearest native frame in the same half to eventTime. Usable history means a timestamp within 1 ms at release and finite raw ball XY, passer XY and intended teammate XY at every 100 ms tick looking back from that frame. Each tick uses the latest prior or coincident frame, under 35 ms old. Includes provider-estimated positions. This is an availability check, not an inference run.",
            "coverage":results,"one_second_exceptions":exceptions}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events",type=Path)
    parser.add_argument("tracking",type=Path)
    args=parser.parse_args()
    result=audit(args.events,args.tracking)
    Path(__file__).with_name("tracking_history.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(json.dumps(result["coverage"],indent=2))
