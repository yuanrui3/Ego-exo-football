"""Evaluate the already frozen visibility prior on one preregistered external match."""
from __future__ import annotations

from collections import Counter
import ctypes
import hashlib
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
PRIOR = ROOT.parent / "ego_scan_prior_20261208T040349Z"
sys.path.insert(0, str(PRIOR))

# downstream configures CPU-only execution before importing numpy or torch.
import downstream as frozen
import joblib
import numpy as np
from freeze_run import verify_freeze
from scan_prior import load_model, predict_period
from src.skillcorner_io import load_or_build_match_cache, load_pass_events

OUTFIELD_GROUPS = {"Central Defender", "Full Back", "Midfield", "Wide Attacker", "Center Forward"}
SUFFIXES = ("match.json", "tracking_extrapolated.jsonl", "dynamic_events.csv")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_sources(raw, protocol, receipt, protocol_sha):
    mid = protocol["match_id"]
    if type(mid) is not int or mid in frozen.FIT + frozen.DEV + frozen.TEST:
        raise ValueError("Registered match must be outside all historical splits")
    if (mid, protocol["source_commit"], protocol_sha) != (
        receipt["match_id"], receipt["source_commit"], receipt["protocol_sha256"]
    ):
        raise ValueError("Source receipt does not match the registration")
    required = {f"{mid}_{suffix}" for suffix in SUFFIXES}
    if set(receipt["files"]) != required:
        raise ValueError("Receipt must pin the match, tracking and event files")
    for name in sorted(required):
        rec = receipt["files"][name]
        path = raw / "matches" / str(mid) / name
        size = path.stat().st_size
        blob = hashlib.sha1(f"blob {size}\0".encode())
        sha = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                blob.update(chunk)
                sha.update(chunk)
        digest = sha.hexdigest()
        git_oid = blob.hexdigest()
        if name.endswith("_tracking_extrapolated.jsonl"):
            pointer = f"version https://git-lfs.github.com/spec/v1\noid sha256:{digest}\nsize {size}\n".encode()
            git_oid = hashlib.sha1(f"blob {len(pointer)}\0".encode() + pointer).hexdigest()
        if (size, git_oid, digest) != (rec["bytes"], rec["git_blob_sha1"], rec["sha256"]):
            raise ValueError(f"Verified source bytes differ for {name}")


def role_filter(roster, player_ids, events, scored_event_ids):
    roles = {}
    for player in roster:
        pid = int(player["id"])
        if pid in roles:
            raise ValueError("Duplicate player ID in roster")
        role = player.get("player_role") or {}
        if str(role.get("acronym", "")).upper() == "GK":
            roles[pid] = "goalkeeper"
        elif role.get("position_group") in OUTFIELD_GROUPS and role.get("acronym") not in (None, "", "SUB"):
            roles[pid] = "outfield"
        else:
            roles[pid] = "unspecified_or_substitute"
    by_event = {}
    for ev in events:
        event_id = str(ev["event_id"])
        if event_id in by_event:
            raise ValueError("Duplicate release event ID")
        by_event[event_id] = roles[int(player_ids[ev["passer_idx"]])]
    if len(set(scored_event_ids)) != len(scored_event_ids) or set(scored_event_ids) != set(by_event):
        raise ValueError("Scored release IDs do not match the uniquely retained events")
    ordered = [by_event[e] for e in scored_event_ids]
    counts = Counter(ordered)
    return np.asarray(ordered) == "outfield", {r: counts[r] for r in ("outfield", "goalkeeper", "unspecified_or_substitute")}


def compare(movement, learned, selected):
    if not np.array_equal(movement["blocks"], learned["blocks"]):
        raise ValueError("Temporal blocks differ between the two visibility conditions")
    if len(np.unique(movement["y"][selected])) < 2:
        return {"evaluable": False, "reason": "Average precision requires examples of both outcomes",
                "n": int(selected.sum()), "positives": int(movement["y"][selected].sum())}
    return frozen.matched_summary([movement], [learned], restrict={movement["mid"]: selected})


def evaluate():
    proto_path = ROOT / "protocol.json"
    receipt_path = ROOT / "source_receipt.json"
    protocol = json.loads(proto_path.read_text(encoding="utf-8"))
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    mid = protocol["match_id"]
    prior = verify_freeze()
    if prior["selected_mode"] != protocol["selected_mode"] or protocol["selected_mode"] != "head_wide":
        raise ValueError("Historical visibility selection has changed")
    if sha256(PRIOR / "freeze.json") != protocol["prior_freeze_sha256"]:
        raise ValueError("Registration does not match the frozen parent")
    raw = ROOT / "private" / "raw"
    protocol_sha = sha256(proto_path)
    verify_sources(raw, protocol, receipt, protocol_sha)
    provenance = {"protocol_sha256": protocol_sha, "source_receipt_sha256": sha256(receipt_path),
                  "prior_freeze_sha256": protocol["prior_freeze_sha256"], "evaluator_sha256": sha256(Path(__file__))}
    output = ROOT / "results.json"
    if output.is_file():
        if json.loads(output.read_text(encoding="utf-8")).get("provenance") != provenance:
            raise ValueError("Existing results came from different inputs")
        return
    cache = ROOT / "private" / "cache" / provenance["source_receipt_sha256"]
    meta, periods = load_or_build_match_cache(mid, raw_dir=raw, cache_dir=cache)
    events, attrition = load_pass_events(mid, meta, periods, raw_dir=raw)
    if not events:
        raise ValueError("No retained labeled pass releases")
    model = load_model()
    preds = {p: predict_period(model, meta, pt) for p, pt in periods.items()}
    ssl = frozen.models_for(mid)
    probes = joblib.load(frozen.PRIVATE / "probes.joblib")
    scores = {}
    for mode in (frozen.MOVEMENT, protocol["selected_mode"]):
        print(f"Scoring {mode}", flush=True)
        rows = frozen.extract(meta, periods, events, mode, preds, ssl, include_options=True)
        scores[mode] = frozen.score(rows, probes)
    movement = scores[frozen.MOVEMENT]
    learned = scores[protocol["selected_mode"]]
    metadata = json.loads((raw / "matches" / str(mid) / f"{mid}_match.json").read_text(encoding="utf-8"))
    take, counts = role_filter(metadata["players"], meta.player_ids, events, movement["event"])
    if not np.array_equal(movement["event"], learned["event"]) or not np.array_equal(movement["y"], learned["y"]):
        raise ValueError("Visibility arms disagree on ground truth or event identity")
    print("Computing paired 60-second block intervals", flush=True)
    result = {"match_id": mid, "selected_mode": protocol["selected_mode"], "provenance": provenance,
              "role_counts": counts, "attrition": attrition,
              "outfield_primary": compare(movement, learned, take),
              "all_passes": compare(movement, learned, np.ones(len(take), dtype=bool)),
              "outfield_time_blocks": len(np.unique(movement["blocks"][take])),
              "all_time_blocks": len(np.unique(movement["blocks"])),
              "bootstrap": {"repetitions": 2000, "seed": 20261208, "block_seconds": 60}}
    frozen.write_json(output, result)


def main():
    if os.name == "nt":
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        if not kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x4000):
            raise OSError("Could not set BelowNormal priority")
    frozen.torch.set_num_threads(2)
    frozen.torch.set_num_interop_threads(1)
    lock = ROOT / "private" / "evaluation.pid"
    with lock.open("x", encoding="ascii") as stream:
        stream.write(str(os.getpid()))
    try:
        evaluate()
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
