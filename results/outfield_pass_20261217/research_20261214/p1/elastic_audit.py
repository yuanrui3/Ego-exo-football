"""Compare original DFL passes to the licensed, re-annotated ELASTIC contact frames on M07/M02."""
import argparse
import hashlib
import json
import time
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[1] / "football_tactical_llm_starter_v2/outputs/factual_pass_transfer_20261119T230035Z/private"
REVISION = "682bc99a5e15819f28c202d5ad7a8ee9d8655003"
ALLOWED = {"J03WMX": ("M07", "fit"), "J03WPY": ("M02", "development")}
CHECKSUMS = {
    "J03WMX": {"gt": "3bf246033e8df7028563f8b90ecf338212063b6aed9ac6772741d429feded52b",
               "unsynced": "505f9651a92d1e81b3f82341b33fd4fedaadb1d4b06de9c537c25c3957038b25"},
    "J03WPY": {"gt": "8ba1df509b68f1e2081b520f87f43ad39218436538023de2abeb31287bfc6dad",
               "unsynced": "23022aff1b69e248d531bc92e5340ebdaf1f66e3695fe90a916211cf8dcf6009"},
}


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def utc(text):
    return datetime.fromisoformat(text).astimezone(timezone.utc).replace(tzinfo=None)


def original_events(path, jerseys):
    ids = defaultdict(list)
    for e in ET.parse(path).iter("Event"):
        play = e.find(".//Play")
        if play is None or play.find("Pass") is None:
            continue
        actor = jerseys.get(play.get("Player"))
        if actor:
            ids[utc(e.attrib["EventTime"]), actor].append(e.attrib["EventId"])
    return ids


def contact_times(tracking, wanted):
    times = {}
    half = None
    with tracking.open("rb") as stream:
        for phase, e in ET.iterparse(stream, events=("start", "end")):
            if phase == "start" and e.tag == "FrameSet":
                half = {"firstHalf": 1, "secondHalf": 2}.get(e.get("GameSection"))
            if phase == "end":
                if e.tag == "Frame" and half:
                    key = (half, int(e.attrib["N"]))
                    if key in wanted and key not in times:
                        times[key] = utc(e.attrib["T"])
                        if len(times) == len(wanted):
                            break
                e.clear()
    if set(times) != wanted:
        raise ValueError("A re-annotated pass frame is absent from source tracking")
    return times


def describe(offsets):
    return {"n": len(offsets), "signed_median_ms": float(np.median(offsets)),
            "signed_mean_ms": float(np.mean(offsets)),
            "absolute_median_ms": float(np.median(np.abs(offsets))),
            "absolute_mean_ms": float(np.mean(np.abs(offsets))),
            "absolute_p90_ms": float(np.quantile(np.abs(offsets), .9)),
            "absolute_within_ms": {k: int((np.abs(offsets) <= k).sum()) for k in (40, 100, 200, 400)},
            "signed_positive_original_later": int((offsets > 0).sum())}


def audit(mid, folder, fetch):
    alias, role = ALLOWED[mid]
    split = read(ARCHIVE / "split_manifest_private.json")
    key = f"DFL-MAT-{mid}"
    assert split["private_aliases"][key] == alias
    assert next(r["role"] for r in split["matches"] if r["MatchId"] == key) == role
    metadata_receipt = next(r for r in read(ARCHIVE / "matchinformation_receipts.json")["files"] if key in r["name"])
    meta = ARCHIVE / "source_metadata" / metadata_receipt["name"]
    if sha(meta) != metadata_receipt["sha256"]:
        raise ValueError("Local metadata checksum changed")
    game = ARCHIVE / "source_data" / alias
    for row in read(ARCHIVE / "acquisition_receipts.json")["files"]:
        if row["match_alias"] == alias and sha(game / row["asset_kind"]) != row["sha256"]:
            raise ValueError("Local DFL input checksum changed")
    jerseys = {}
    for team in ET.parse(meta).iter("Team"):
        role_name = {"guest": "away", "home": "home"}[team.attrib["Role"]]
        for player in team.iter("Player"):
            jerseys[player.attrib["PersonId"]] = f"{role_name}_{int(player.attrib['ShirtNumber'])}"
    original = original_events(game / "events.xml", jerseys)
    frames, hashes = {}, {}
    for kind in ("gt", "unsynced"):
        path = folder / f"{mid}-{kind}.parquet"
        if not path.exists() and fetch:
            with urllib.request.urlopen(
                    f"https://raw.githubusercontent.com/hyunsungkim-ds/elastic/{REVISION}/benchmark/{kind}/{mid}.parquet",
                    timeout=30) as response:
                payload = response.read()
            folder.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
        hashes[kind] = sha(path)
        if hashes[kind] != CHECKSUMS[mid][kind]:
            raise ValueError("Incorrect public benchmark content for the pinned revision")
        frames[kind] = pl.read_parquet(path)
    gt, inputs = frames["gt"], frames["unsynced"]
    fields = ["period_id", "player_id", "spadl_type"]
    if not gt.select(fields).equals(inputs.select(fields)):
        raise ValueError("Published shared event indices fail the period/player/type identity check")
    all_rows = [dict(**r, source_time=t) for r, t in zip(gt.iter_rows(named=True), inputs["utc_timestamp"], strict=True)
                if r["spadl_type"] == "pass"]
    chosen = []
    miss = Counter()
    for r in all_rows:
        ids = original.get((r["source_time"], r["player_id"]), [])
        if len(ids) == 1:
            chosen.append((ids[0], r))
        else:
            miss["no_exact_raw_event" if not ids else "ambiguous_raw_event"] += 1
    keys = [event_id for event_id, _ in chosen]
    if len(keys) != len(set(keys)):
        raise ValueError("A raw DFL event ID was linked more than once")
    times = contact_times(game / "positions.xml", {(r["period_id"], r["frame_id"]) for _, r in chosen})
    offsets = np.array([round((r["source_time"] - times[r["period_id"], r["frame_id"]]).total_seconds() * 1000)
                        for _, r in chosen])
    return dict(alias=alias, role=role, release_checksums=hashes, all_benchmark_event_rows=len(gt),
                benchmark_pass_rows=len(all_rows), unmatched=dict(miss), **describe(offsets))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels_folder", type=Path)
    parser.add_argument("--fetch", action="store_true", help="Download missing eligible benchmark parquet files only")
    args = parser.parse_args()
    start = time.perf_counter()
    matches = {mid: audit(mid, args.labels_folder, args.fetch) for mid in ALLOWED}
    result = dict(published_revision=REVISION, matches=matches, runtime_seconds=time.perf_counter()-start)
    (HERE / "elastic_metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
