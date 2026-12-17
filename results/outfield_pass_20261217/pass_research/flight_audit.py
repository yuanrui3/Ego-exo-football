"""Post-protocol check of flight assumptions on fit and development completions.

No learning or recommendation code consumes these statistics. In particular,
the measured ball path and high-pass tag appear only in this retrospective audit.
"""
from collections import Counter
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True

import dataset as ds
from dataset import np
import physics
from receiver_value.outcomes import possession_links, reception


GROUPS = ("fit", "development")
BANDS = ("le15m", "gt15_le25m", "gt25m")
STYLES = ("not_flagged_high", "high")
METHOD = {
    "purpose": "Secondary descriptive audit specified after the primary protocol. Uses only fit and development. No adjustments to the models.",
    "cohort": "Retained confirmed-outfield attempts, recorded complete, next player possession is an uninterrupted same-half reception by the intended teammate, 0.2 to 5 s after release. All ball XY samples from release through reception must be finite and detected. Require both players detected at their respective endpoints, at most 2.5 m from the ball.",
    "observed": "Flight time is the provider release-to-reception interval at 10 Hz. Length is straight-line displacement between ball XY endpoints, banded at 15 and 25 m. Gross speed is this displacement divided by interval. Not flagged high includes any missing flags, reported in flag_counts.",
    "speed_change": "On flights lasting at least 0.7 s, compare net XY displacement per second from +0.1 to +0.3 and from +0.4 to +0.6. Positive slowing = (early speed minus late speed)/0.3 s. Both windows are entirely before recorded receipt.",
    "scenarios": "Among supported attempts use only the receiver's estimated position and velocity at release from the original restricted observer. Compare flight times at 12, 16, 20, 24 m/s under each style, irrespective of how the played pass was tagged. Exclude out-of-range speeds. The range check includes endpoints, and a secondary check expands both sides by 0.1 s. A range hit does not imply an exact speed, target or trajectory match.",
    "limitations": "Recorded completions with full detection select for clean, visible passes. Missing and failed flights may differ. Tags do not establish a true aerial trajectory. Provider contact times, receiver movement, reconstruction, curved paths and bounces affect timing and speed comparisons. Finite differences magnify position noise. Gross speed is not launch speed. No independent contact timing or causal claim."
}


def forecast_times(meta, pt, actor, q, fi):
    """Reuse the exact release-only support conditions in dataset.candidates."""
    if not pt.is_detected[actor, fi] or not np.isfinite(pt.xy[actor, fi]).all():
        return None, "actor"
    obs = ds.observe(meta, pt, actor, fi)
    recent = obs["known_now"] & (obs["age_s_now"] <= 1.)
    if not np.any(recent & (meta.team_ids != meta.team_ids[actor])):
        return None, "opponents"
    if not recent[q]:
        return None, "receiver"
    v = obs["last_vel"][q].astype(float)
    now = obs["last_xy"][q] + v * obs["age_s_now"][q]
    half = np.array([meta.pitch_length, meta.pitch_width]) / 2
    if np.any(np.abs(now) > half) or np.any(np.abs(now + .8*v) > half):
        return None, "receiver_outside"
    times, _, valid = physics._flights(now - obs["ego_pos"].astype(float), physics._capped(v))
    return np.where(valid, times, np.nan).reshape(2, len(physics.SPEEDS)), "supported"


def measure(meta, pt, event, links):
    first, nxt, _ = links[event["event_id"]]
    actor, q, fi = event["passer_idx"], event["target_idx"], event["fi"]
    if (first["pass_outcome"] != "successful"
            or int(first["frame_end"]) != fi + pt.start_frame
            or int(first["player_id"]) != int(meta.player_ids[actor])
            or int(first["player_targeted_id"]) != int(meta.player_ids[q])
            or int(first["period"]) != pt.period):
        raise ValueError("Provider identity mismatch")
    if not reception(first, nxt):
        return None, "unlinked_or_interrupted_or_beyond_5s"
    end = int(nxt["frame_start"]) - pt.start_frame
    if end - fi < 2 or end >= pt.n_frames:
        return None, "too_short_or_outside_period"
    ball = pt.ball_xyz[fi:end+1, :2].astype(float)
    if not np.isfinite(ball).all() or not pt.ball_detected[fi:end+1].all():
        return None, "ball_not_detected_throughout"
    players = pt.xy[[actor, q], [fi, end]].astype(float)
    if not pt.is_detected[[actor, q], [fi, end]].all() or not np.isfinite(players).all():
        return None, "player_endpoint_not_detected"
    if np.any(np.linalg.norm(players - ball[[0, -1]], axis=1) > 2.5):
        return None, "endpoint_separation_over_2_5m"
    observed_s = (end - fi) / 10
    length = float(np.linalg.norm(ball[-1] - ball[0]))
    times, status = forecast_times(meta, pt, actor, q, fi)
    record = dict(flag=first.get("high_pass") or "missing", style=STYLES[int(event["high_pass"])],
                  band=BANDS[(length > 15) + (length > 25)], distance=length, observed_s=observed_s,
                  gross_mps=length / observed_s, times=times, support=status)
    if end - fi >= 7:
        early, late = (float(np.linalg.norm(ball[k+2] - ball[k]) / .2) for k in (1, 4))
        record.update(early=early, late=late, slowing=(early - late) / .3)
    return record, "accepted"


def match(mid):
    if mid not in ds.SPEC["fit"] + ds.SPEC["development"]:
        raise ValueError("Flight diagnostic excludes replay and sealed games")
    raw, cache, required = ds.files(mid)
    for path in required:
        ds.check(path)
    meta, periods = ds.load_or_build_match_cache(mid, raw_dir=raw, cache_dir=cache)
    events, _ = ds.load_pass_events(mid, meta, periods, raw_dir=raw)
    links = possession_links(required[1])
    roles = {p["id"]: p["player_role"] or {} for p in json.loads(required[0].read_bytes())["players"]}
    attrition, rows = Counter(), []
    for event in events:
        role = roles[int(meta.player_ids[event["passer_idx"]])]
        if role.get("position_group") not in ds.ROLE_GROUPS or role.get("acronym") in ("GK", "SUB", "", None):
            attrition["other_role"] += 1
            continue
        if event["incomplete"]:
            attrition["incomplete"] += 1
            continue
        row, reason = measure(meta, periods[event["period"]], event, links)
        attrition[reason] += 1
        if row is not None:
            rows.append(row)
    if sum(attrition.values()) != len(events) or attrition["accepted"] != len(rows):
        raise ValueError("Attrition mismatch")
    return attrition, rows


def describe(x):
    if not len(x):
        return None
    q10, median, q90 = np.percentile(x, [10, 50, 90])
    return dict(mean=float(np.mean(x)), p10=float(q10), median=float(median), p90=float(q90))


def compare(supported, style):
    if not supported:
        return dict(n=0, no_feasible_speed=0)
    times = np.asarray([r["times"][style] for r in supported])
    observed = np.array([r["observed_s"] for r in supported])
    good = np.isfinite(times).any(axis=1)
    times, observed = times[good], observed[good]
    out = dict(n=len(times), no_feasible_speed=int((~good).sum()))
    if not len(times):
        return out
    low, high = np.nanmin(times, axis=1), np.nanmax(times, axis=1)
    outside = np.maximum(0., np.maximum(low - observed, observed - high))
    out.update(earlier=int((observed < low - 1e-9).sum()), later=int((observed > high + 1e-9).sum()),
               within=int((outside <= 1e-9).sum()), within_100ms=int((outside <= .1 + 1e-9).sum()),
               mean_outside_s=float(outside.mean()), per_speed={})
    for j, speed in enumerate(physics.SPEEDS):
        use = np.isfinite(times[:, j])
        residuals = times[use, j] - observed[use]
        out["per_speed"][str(int(speed))] = dict(
            n=len(residuals), mean_predicted_minus_observed_s=float(residuals.mean()) if len(residuals) else None,
            mae_s=float(np.abs(residuals).mean()) if len(residuals) else None)
    if out["earlier"] + out["later"] + out["within"] != out["n"]:
        raise ValueError("Flight-time accounting mismatch")
    return out


def summarize(rows):
    slowing = [r for r in rows if "slowing" in r]
    supported = [r for r in rows if r["times"] is not None]
    return dict(n=len(rows), displacement_m=describe([r["distance"] for r in rows]),
                duration_s=describe([r["observed_s"] for r in rows]),
                gross_mps=describe([r["gross_mps"] for r in rows]),
                n_speed_change=len(slowing), early_mps=describe([r["early"] for r in slowing]),
                late_mps=describe([r["late"] for r in slowing]),
                slowing_mps2=describe([r["slowing"] for r in slowing]),
                n_slowed=sum(r["slowing"] > 0 for r in slowing), supported=len(supported),
                ground=compare(supported, 0), air=compare(supported, 1))


def report(data):
    attrition = sum((counts for counts, rows in data), Counter())
    rows = [r for _, group in data for r in group]
    retained = sum(attrition.values())
    outfield = retained - attrition["other_role"]
    return dict(retained=retained, outfield=outfield, complete=outfield - attrition["incomplete"],
                attrition=attrition, flag_counts=Counter(r["flag"] for r in rows),
                prediction_support=Counter(r["support"] for r in rows), all=summarize(rows),
                by_style={s: summarize([r for r in rows if r["style"] == s]) for s in STYLES},
                by_style_and_distance={s: {b: summarize([r for r in rows if r["style"] == s and r["band"] == b])
                                           for b in BANDS} for s in STYLES})


def main():
    ds.check(ds.ARCHIVE / "protocol.json")
    original = json.loads((ds.ARCHIVE / "protocol.json").read_bytes())["cohort_split"]
    if ds.sha(ds.PROTOCOL) != "94a76878669bf6a7ff0927b77ee06e46dffe30ef8a62a92c52469a74bfa89a2d":
        raise ValueError("Parent study protocol changed")
    if any(original[k] != ds.SPEC[k] for k in GROUPS):
        raise ValueError("Incorrect audit split")
    sources = [Path(__file__), ds.PROTOCOL, Path(ds.__file__), Path(physics.__file__),
               ds.WORK / "receiver_value/outcomes.py", ds.WORK / "research_20261214/p2/run.py",
               ds.WORK / "research_20261214/p0/baseline_lock.json"]
    result = dict(method=METHOD, sha256={p.relative_to(ds.WORK).as_posix(): ds.sha(p) for p in sources})
    for group in GROUPS:
        by_game = {mid: match(mid) for mid in ds.SPEC[group]}
        result[group] = report(list(by_game.values()))
        result[group]["by_game"] = {mid: report([game]) for mid, game in by_game.items()}
        for style, vals in result[group]["by_style"].items():
            print(group, style, vals["n"], "supported", vals["supported"], "slowing", vals["slowing_mps2"])
    (ds.HERE / "flight_audit.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
