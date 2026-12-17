"""Offline timing sensitivity on the locked draw. No video labels are created."""
from collections import Counter
import json
from pathlib import Path

from score import (CUTOFF, HERE, MATCH, STEP_MS, classify, decision, evaluate_interval,
                   load_match, load_sample, np, sha)


# At 10 Hz, compare motion over 200 ms on either side of a candidate change.
SEARCH = 4
SPAN = 2
PAD = SEARCH + SPAN + 1  # extra tick for testing local maxima at the search edges
UNAVAILABLE = "menu_or_tracking_unavailable"


def motion_peak(ball, passer):
    """Return a frame offset and diagnostics from two observed XY windows only."""
    dt = SPAN * STEP_MS / 1000
    velocity = (ball[SPAN:] - ball[:-SPAN]) / dt
    change = np.linalg.norm(velocity[SPAN:] - velocity[:-SPAN], axis=1)
    gap = np.linalg.norm(ball - passer, axis=1)
    candidates = []
    for offset in range(-SEARCH, SEARCH + 1):
        i = PAD + offset
        j = i - SPAN
        if change[j] < 3 or change[j] <= change[j - 1] or change[j] < change[j + 1]:
            continue
        speed = float(np.linalg.norm(velocity[i]))
        if gap[i] > 2.5 or not 4 <= speed <= 40:
            continue
        if not gap[i] < gap[i + 1] < gap[i + 2] or gap[i + 2] - gap[i] < 0.5:
            continue
        candidates.append(dict(offset_frames=offset, delta_v_mps=float(change[j]),
                               outgoing_mps=speed, gap_m=float(gap[i])))
    if not candidates:
        return dict(status="no_clear_peak")
    candidates.sort(key=lambda c: c["delta_v_mps"], reverse=True)
    if len(candidates) > 1 and candidates[1]["delta_v_mps"] >= 0.8 * candidates[0]["delta_v_mps"]:
        return dict(status="competing_peaks")
    return dict(status="estimated", **candidates[0])


def estimate(pt, index, frame):
    if frame < PAD or frame + PAD >= pt.n_frames:
        return dict(status="outside_half")
    window = slice(frame - PAD, frame + PAD + 1)
    ball = pt.ball_xyz[window, :2].astype(float)
    passer = pt.xy[index, window].astype(float)
    required = slice(frame - SEARCH, frame + SEARCH + SPAN + 1)
    if (not pt.ball_detected[window].all() or not np.isfinite(ball).all()
            or not pt.is_detected[index, required].all()
            or not np.isfinite(pt.xy[index, required]).all()):
        return dict(status="missing_detection")
    return motion_peak(ball, passer)


def compare(meta, pt, event, ref, probe, estimate_row):
    marker = event["fi"]
    results = {}

    def at(offset):
        # Ball motion after the marker can locate a peak offline, never extend the quiz horizon.
        offset = min(0, offset)
        if offset not in results:
            results[offset] = decision(meta, pt, event, ref, marker + offset, probe)
        return results[offset]

    ok, provider = at(0)
    if not ok:
        raise ValueError("Lost baseline menu")

    def comparison(offset):
        supported, target = at(offset)
        if not supported:
            return UNAVAILABLE
        if target == provider:
            return "both_quiet" if provider is None else "same_target"
        if target is None:
            return "target_to_quiet"
        if provider is None:
            return "quiet_to_target"
        return classify(provider, target)

    result = dict(original="quiet" if provider is None else "named",
                  minus_100ms=comparison(-1), minus_200ms=comparison(-2))
    if estimate_row["status"] == "estimated":
        offset = estimate_row["offset_frames"]
        result.update(capped_offset_ms=min(offset, 0) * STEP_MS,
                      at_peak=comparison(offset), one_tick_before=comparison(offset - 1),
                      one_tick_after=comparison(offset + 1),
                      interval=evaluate_interval(provider, [at(k) for k in range(offset - 1, offset + 2)]))
    return result


def run():
    sample = load_sample()
    meta, periods, events, refs, probe = load_match()
    rows = []
    # Finish the motion-only estimates for all passes before computing any advice changes.
    for item in sample:
        event = events[item["event_id"]]
        if (int(item["period"]) != event["period"]
                or int(item["passer_id"]) != meta.player_ids[event["passer_idx"]]):
            raise ValueError("Passer or period mismatch")
        motion = estimate(periods[event["period"]], event["passer_idx"], event["fi"])
        rows.append(dict(sample_id=item["sample_id"], **motion))
    for item, row in zip(sample, rows, strict=True):
        event = events[item["event_id"]]
        ref = refs[item["event_id"]]
        if ref["period"] != event["period"] or ref["frame"] != event["frame_end"] or len(ref["options"]) < 2:
            raise ValueError("Invalid reference menu")
        row.update(compare(meta, periods[event["period"]], event, ref, probe, row))
    estimates = [r for r in rows if r["status"] == "estimated"]
    earlier = [r for r in estimates if r["offset_frames"] < 0]
    fields = ("original", "status", "minus_100ms", "minus_200ms", "at_peak",
              "one_tick_before", "one_tick_after", "interval")
    counts = {k: Counter(r[k] for r in rows if k in r) for k in fields}
    counts["raw_peak_offset_ms"] = Counter(r["offset_frames"] * STEP_MS for r in estimates)
    counts["earlier_peaks_only"] = Counter(r["at_peak"] for r in earlier)
    return dict(match_id=MATCH, n=len(rows), provider_replays_verified=len(rows),
                independent_video_contacts=0, cutoff_m=CUTOFF, counts=counts,
                scope="Tracking proxy only. All quiz cutoffs capped at the archived release. "
                      "Positive offsets leave the original cutoff in place. One tick is 100 ms.",
                sample_sha256=sha(HERE / "blind_samples.csv"), scorer_sha256=sha(HERE / "score.py"),
                analysis_sha256=sha(Path(__file__)), rows=rows)


if __name__ == "__main__":
    audit = run()
    output = HERE / "ball_timing.json"
    temp = output.with_suffix(".json.tmp")
    temp.write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(output)
    print(json.dumps(audit["counts"], indent=2))
