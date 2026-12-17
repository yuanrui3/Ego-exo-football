"""Compare the archived quiz advice with independent contact markings for the blinded draw."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "raw_margin_external"
sys.path.insert(0, str(ARCHIVE))
from extract import (FROZEN, ORIGINAL, apply_temperature, build_causal_memory_snapshot,
                     candidate_indices, joblib, load_or_build_match_cache, load_pass_events,
                     np, predict_menu, sha, verify_freeze)

MATCH = 2006229
STEP_MS = 100
CUTOFF = 0.47465288696018776


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def load_sample():
    path = HERE / "blind_samples.csv"
    manifest = json.loads((HERE / "draw_manifest.json").read_bytes())
    if sha(path) != manifest["blind_samples_sha256"]:
        raise ValueError("The sampled passes have changed since the draw.")
    rows = read_csv(path)
    if (len({r["event_id"] for r in rows}) != 24 or len({r["sample_id"] for r in rows}) != 24
            or Counter(int(r["period"]) for r in rows) != {1: 12, 2: 12}
            or {int(r["match_id"]) for r in rows} != {MATCH}):
        raise ValueError("Expected 24 distinct sampled passes, twelve per half in match 2006229.")
    return rows


def load_match():
    verify_freeze()
    cutoff = json.loads((ARCHIVE / "cutoff.json").read_bytes())
    receipt = json.loads((ARCHIVE / f"receipts/{MATCH}.json").read_bytes())
    if cutoff["cutoff_m"] != CUTOFF or cutoff["development_file_sha256"][str(MATCH)] != receipt["output_sha256"]:
        raise ValueError("Development archive or margin cutoff mismatch.")
    ref_file = ARCHIVE / f"private/{MATCH}.jsonl"
    probe_file = FROZEN / "private/downstream/probes.joblib"
    checks = {
        ref_file: receipt["output_sha256"], probe_file: receipt["frozen_probe_sha256"],
        ORIGINAL / f"private/cache/matches/{MATCH}.npz": receipt["cache_sha256"],
        ARCHIVE / "extract.py": receipt["extractor_sha256"],
        ARCHIVE.parent / "stale_lane_replay/recover.py": receipt["replay_sha256"]
    }
    for name in [f"{MATCH}_match.json", f"{MATCH}_dynamic_events.csv"]:
        checks[ORIGINAL / f"private/raw/matches/{MATCH}/{name}"] = receipt["input_sha256"][name]
    for path, digest in checks.items():
        if sha(path) != digest:
            raise ValueError(f"Archived input checksum mismatch: {path.name}")
    refs = {r["event_id"]: r for r in map(json.loads, ref_file.read_bytes().splitlines())}
    meta, periods = load_or_build_match_cache(MATCH)
    events, _ = load_pass_events(MATCH, meta, periods)
    return meta, periods, {str(e["event_id"]): e for e in events}, refs, joblib.load(probe_file)["cv_physics_hgb"]


def classify(provider, contact):
    """A supported quiz answer is either a player ID or quiet (None)."""
    if provider == contact:
        return "same_advice"
    if provider is None or contact is None:
        return "issue_quiet_switch"
    return "different_named_target"


def frames_for_interval(lo_ms, hi_ms):
    if lo_ms < 0 or lo_ms > hi_ms:
        raise ValueError("Invalid independently aligned contact interval.")
    return range(lo_ms // STEP_MS, hi_ms // STEP_MS + 1)


def decision(meta, pt, event, ref, frame, probe):
    if frame < 10 or frame >= pt.n_frames or not np.isfinite(pt.xy[event["passer_idx"], frame]).all():
        return False, None
    state = build_causal_memory_snapshot(meta, pt, event["passer_idx"], frame, mode="movement_causal")
    available = {str(o["option_event_id"]): o for o in candidate_indices(meta, event, state)}
    ids = [o["option_id"] for o in ref["options"]]
    if not all(i in available for i in ids):
        return False, None
    features = []
    opts = predict_menu(meta, event, state, [available[i] for i in ids], features)
    model, temp = probe
    risks = apply_temperature(model.predict_proba(np.asarray(features))[:, 1], temp)
    winner = int(np.argmin(risks))
    gap = opts[winner]["clearance_cv_m"] - max(o["clearance_cv_m"] for i, o in enumerate(opts) if i != winner)
    if frame == event["fi"]:
        if (not np.allclose(risks, [o["risk"] for o in ref["options"]], rtol=0, atol=1e-7)
                or abs(gap - ref["raw_margin_m"]) > 1e-6 or winner != ref["chosen_index"]
                or (gap >= CUTOFF) != (ref["raw_margin_m"] >= CUTOFF)):
            raise ValueError("Provider-frame replay failed parity with the archived choice, margin or risks.")
    return True, opts[winner]["player_id"] if gap >= CUTOFF else None


def evaluate_interval(provider, evaluated):
    """Require support and the same quiz-change classification across the entire timing interval."""
    if all(not ok for ok, _ in evaluated):
        return "menu_or_tracking_unavailable"
    if any(not ok for ok, _ in evaluated):
        return "uncertain_support"
    categories = {classify(provider, target) for _, target in evaluated}
    return categories.pop() if len(categories) == 1 else "uncertain_verdict"


def load_labels(path, sample):
    rows = read_csv(path)
    labels = {r["sample_id"]: r for r in rows}
    if len(labels) != len(rows) or set(labels) != {r["sample_id"] for r in sample}:
        raise ValueError("Expected exactly one review row for every sampled pass.")
    for r in rows:
        if r["status"] not in {"marked", "unclear", "unavailable"}:
            raise ValueError(f"Invalid review status for {r['sample_id']}.")
        if r["status"] == "marked" and not (r["review_source"].strip() and r["alignment_reference"].strip()):
            raise ValueError("A marked review needs a video source and an independently synced alignment reference.")
        if r["status"] != "marked" and (r["contact_lo_ms"].strip() or r["contact_hi_ms"].strip()):
            raise ValueError("Only a visually marked contact can have a timestamp.")
    return labels


def run(review=None):
    sample = load_sample()
    labels = load_labels(review, sample) if review else {}
    meta, periods, events, refs, probe = load_match()
    counts, details = Counter(), []
    for s in sample:
        key, period, sid = s["event_id"], int(s["period"]), s["sample_id"]
        e, ref, pt = events[key], refs[key], periods[period]
        if e["period"] != period or ref["period"] != period or ref["frame"] != e["frame_end"] or len(ref["options"]) < 2:
            raise ValueError("Sample/event mismatch or invalid release menu.")
        supported, provider = decision(meta, pt, e, ref, e["fi"], probe)
        if not supported:
            raise ValueError("Sampled release lost its baseline menu.")
        if review is None:
            continue
        label = labels[sid]
        if label["status"] != "marked":
            counts[label["status"]] += 1
            details.append(dict(sample_id=sid, category=label["status"]))
            continue
        lo, hi = int(label["contact_lo_ms"]), int(label["contact_hi_ms"])
        frames = frames_for_interval(lo, hi)
        if hi >= pt.n_frames * STEP_MS:
            raise ValueError(f"Contact interval outside the recorded half: {sid}.")
        answers = [decision(meta, pt, e, ref, frame, probe) for frame in frames]
        category = evaluate_interval(provider, answers)
        counts[category] += 1
        first_ok, first = answers[0]
        details.append(dict(sample_id=sid, category=category,
            offset_interval_ms=[lo - STEP_MS * e["fi"], hi - STEP_MS * e["fi"]],
            earliest_bound_result=classify(provider, first) if first_ok else "menu_or_tracking_unavailable",
            contact_grid_frames=len(frames)))
    if review is None:
        return dict(match=MATCH, provider_replays_verified=len(sample), independently_marked_contacts_scored=0)
    definite = sum(counts[k] for k in ("same_advice", "issue_quiet_switch", "different_named_target"))
    changed = counts["issue_quiet_switch"] + counts["different_named_target"]
    categories = ("same_advice", "different_named_target", "issue_quiet_switch", "uncertain_verdict",
                  "uncertain_support", "menu_or_tracking_unavailable", "unclear", "unavailable")
    return dict(match=MATCH, sample_n=len(sample), provider_replays_verified=len(sample),
                category_counts={k: counts[k] for k in categories},
                definite_changes=changed, definite_comparisons=definite,
                changed_among_definite=changed / definite if definite else None,
                changed_fraction_bounds_all_24=[changed / len(sample), (changed + len(sample) - definite) / len(sample)],
                review_sha256=sha(review), sample_sha256=sha(HERE / "blind_samples.csv"), rows=details)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--verify-provider", action="store_true", help="Verify original menu scores without revealing them.")
    group.add_argument("--annotations", type=Path, help="Blinded, independently timed video reviews as CSV.")
    args = parser.parse_args()
    print(json.dumps(run(args.annotations), indent=2, allow_nan=False))
