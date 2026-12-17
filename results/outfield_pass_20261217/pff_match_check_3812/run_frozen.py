"""Score match 3812 with the archived pass-risk probes at two tracking cutoffs."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "ego_scan_prior_20261208T040349Z"
sys.path.insert(0, str(PRIOR))

import downstream as frozen
from freeze_run import verify_freeze
from scan_prior import load_model, predict_period
import numpy as np
import joblib

CUTOFFS = {"release": 0, "early": 2}
MODES = ("movement_causal", "head_wide")
EXPECTED_FREEZE = "c10307f2bb0321271591fc6bdf1d4c703a5ac6849835e3c92605013968176fb2"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def at_cutoff(event, lag):
    return {**event, "fi": event["fi"] - lag, "frame_end": event["frame_end"] - lag,
            "candidate_options": []}


def paired_population(meta, periods, events):
    kept = []
    exclusions = Counter()
    for ev in events:
        pt = periods[ev["period"]]
        fi = ev["fi"]
        passer, target = ev["passer_idx"], ev["target_idx"]
        if meta.is_gk[passer] or passer == target or meta.team_ids[passer] != meta.team_ids[target]:
            raise ValueError(f"Unexpected passer/target in event {ev['event_id']}")
        if fi >= pt.n_frames or fi - CUTOFFS["early"] < 10:
            exclusions["insufficient_same_period_prefix"] += 1
            continue
        if not all(np.isfinite(pt.xy[[passer, target], fi-lag]).all() for lag in CUTOFFS.values()):
            exclusions["missing_passer_or_target_at_either_cutoff"] += 1
            continue
        kept.append(ev)
    if not kept or len({ev["event_id"] for ev in kept}) != len(kept):
        raise ValueError("Expected nonempty, unique paired events")
    return kept, dict(exclusions)


def run_modes(meta, periods, events, predictions, ssl, probes):
    expected = {
        "event": np.array([ev["event_id"] for ev in events], dtype=str),
        "blocks": np.array([ev["block_60s"] for ev in events], dtype=str),
        "y": np.array([ev["incomplete"] for ev in events], dtype=np.int8),
    }
    probabilities = {}
    for mode in MODES:
        features = frozen.extract(meta, periods, events, mode, predictions, ssl, include_options=False)
        # The verified extractor only returns x_cv and its SSL lane forecast to the probes.
        # The private omniscient diagnostics from downstream_pipeline stay outside this interface.
        if set(features) != {"cv", "ssl", "menus", "event", "y", "blocks", "pose", "mid"} or features["menus"]:
            raise ValueError("Unexpected non-risk features or options")
        output = frozen.score(features, probes)
        for key, values in expected.items():
            if not np.array_equal(values, output[key]):
                raise ValueError(f"{mode} {key} diverged from paired cohort")
        for arm in frozen.ARMS:
            p = np.asarray(output[arm], dtype=float)
            if p.shape != expected["y"].shape or not np.isfinite(p).all() or not ((p>0) & (p<1)).all():
                raise ValueError("Invalid risk probabilities")
            probabilities[f"{mode}__{arm}"] = p
    return probabilities


def verify_prefix(meta, periods, kept, arrays, learned, ssl, probes):
    """Physically remove the future at both cutoffs for one open-play example in each half."""
    checks = []
    for half in (1, 2):
        i, event = next((i, ev) for i, ev in enumerate(kept)
                        if ev["source_period"] == half and ev["open_play"] and ev["fi"] >= 200)
        pt = periods[event["period"]]
        for name, lag in CUTOFFS.items():
            ev = at_cutoff(event, lag)
            fi = ev["fi"]
            # 15 s snapshot memory plus 2 s of lagged inputs for its earliest head estimate.
            start = fi - 170
            cut = slice(start, fi+1)
            clipped = replace(pt, start_frame=pt.start_frame+start,
                              xy=pt.xy[:,cut], is_detected=pt.is_detected[:,cut],
                              ball_xyz=pt.ball_xyz[cut], ball_detected=pt.ball_detected[cut],
                              possession_team=pt.possession_team[cut])
            predictions = {pt.period: predict_period(learned, meta, clipped)}
            score = run_modes(meta, {pt.period:clipped}, [{**ev, "fi":fi-start}], predictions, ssl, probes)
            maxdiff = max(abs(float(p[0])-float(arrays[f"{name}__{key}"][i])) for key,p in score.items())
            if maxdiff > 1e-6:
                raise ValueError(f"Scores changed after removing post-cutoff tracking for {ev['event_id']}: {maxdiff}")
            checks.append({"half":half, "event":ev["event_id"], "cutoff":name, "maximum_probability_difference":maxdiff})
    return checks


def evaluate(events_path, tracking_path):
    from frozen_adapter import load_match

    protocol = HERE / "frozen_protocol.json"
    scores_path = HERE / "private/frozen_scores.npz"
    receipt_path = HERE / "frozen_score_receipt.json"
    provenance = {label:digest(path) for label, path in {
        "protocol_sha256":protocol, "events_sha256":events_path, "tracking_sha256":tracking_path,
        "freeze_sha256":PRIOR/"freeze.json", "adapter_sha256":HERE/"frozen_adapter.py",
        "scorer_sha256":Path(__file__),
    }.items()}
    history = json.loads((HERE/"tracking_history.json").read_text(encoding="utf8"))
    if (provenance["tracking_sha256"] != history["tracking_file_sha256"]
            or provenance["events_sha256"] != history["event_file_sha256"]):
        raise ValueError("Input bytes differ from the timing audit")
    if provenance["freeze_sha256"] != EXPECTED_FREEZE or verify_freeze()["selected_mode"] != MODES[1]:
        raise ValueError("Archived freeze changed")
    if receipt_path.is_file():
        receipt = json.loads(receipt_path.read_text(encoding="utf8"))
        if receipt["provenance"] != provenance or digest(scores_path) != receipt["scores_sha256"]:
            raise ValueError("Existing result belongs to different inputs or code")
        print("Verified completed run", flush=True)
        return
    print("Loading PFF phases", flush=True)
    meta, periods, events, audit = load_match(events_path, tracking_path)
    kept, exclusions = paired_population(meta, periods, events)
    arrays = {
        "event":np.asarray([e["event_id"] for e in kept],dtype=str),
        "y":np.asarray([e["incomplete"] for e in kept],dtype=np.int8),
        "period":np.asarray([e["source_period"] for e in kept],dtype=np.int8),
        "blocks":np.asarray([e["block_60s"] for e in kept],dtype=str),
        "open_play":np.asarray([e["open_play"] for e in kept],dtype=bool),
        "outcome_code":np.asarray([e["outcome_code"] for e in kept],dtype=str),
        "video_missing":np.asarray([e["video_missing"] for e in kept],dtype=bool),
        "release_native_frame":np.asarray([e["native_frame"] for e in kept],dtype=np.int64),
    }
    arrays["early_native_frame"] = arrays["release_native_frame"] - 6
    if not np.array_equal(arrays["y"],arrays["outcome_code"]!="C"):
        raise ValueError("Outcome encoding changed")
    print(f"Scoring {len(kept)} paired passes", flush=True)
    learned = load_model()
    ssl = frozen.models_for(meta.match_id)
    probes = joblib.load(frozen.PRIVATE/"probes.joblib")
    if set(probes) != set(frozen.ARMS):
        raise ValueError("Unexpected probes")
    predictions = {key:predict_period(learned,meta,pt) for key,pt in periods.items()}
    for name,lag in CUTOFFS.items():
        print(f"Scoring {name} with both visibility rules", flush=True)
        score = run_modes(meta, periods, [at_cutoff(ev,lag) for ev in kept], predictions, ssl, probes)
        arrays.update({f"{name}__{key}":p for key,p in score.items()})
    checks = verify_prefix(meta, periods, kept, arrays, learned, ssl, probes)
    with frozen.atomic_file(scores_path) as stream:
        np.savez_compressed(stream, **arrays)
    frozen.write_json(receipt_path, {
        "match":3812, "provenance":provenance, "scores_sha256":digest(scores_path),
        "adapter":audit, "paired_input_candidates":len(events), "paired_exclusions":exclusions,
        "retained":len(kept), "incomplete":int(arrays["y"].sum()), "prefix_checks":checks,
    })
    print("Saved verified paired scores", flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events",type=Path)
    parser.add_argument("tracking",type=Path)
    args=parser.parse_args()
    (HERE/"private").mkdir(exist_ok=True)
    frozen.torch.set_num_threads(2)
    frozen.torch.set_num_interop_threads(1)
    lock=HERE/"private/frozen_score.pid"
    with lock.open("x") as stream:
        stream.write(str(os.getpid()))
    try:
        evaluate(args.events,args.tracking)
    finally:
        lock.unlink()
