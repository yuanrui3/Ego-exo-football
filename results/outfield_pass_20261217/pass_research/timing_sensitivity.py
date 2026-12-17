"""Exploratory reception timing on the completed-pass cohort from flight_audit.

No models consume this diagnostic. The only learned quantity is an affine
function of release distance, fit before loading the development passes.
"""
from collections import Counter
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True

import flight_audit as audit
from flight_audit import ds, np, physics


METHOD = {
    "purpose": "Post hoc timing sensitivity following flight_audit. No changes to the models, study or quiz.",
    "cohort": "Same supported and synchronized outfield completions as flight_audit. Fit on six games, check on three development games. All passes weighted equally.",
    "target": "Time in seconds from recorded release to first linked reception. This includes any provider annotation lag and is not a direct measurement of physical contact.",
    "line": "Pooled least squares with intercept and nonnegative slope on release-time passer to receiver distance alone. Use the restricted observer's estimate of the intended teammate at release. No future locations, flags or flight measurements in predictors.",
    "baselines": "Compare a fixed 0.8 s and existing rolling-ball lead scenarios. ground_mean is the existing ground_flight_s feature over feasible 12/16/20/24 m/s speeds. middle is the mean of the two central launch times (16 and 20), both also reported separately. Paired on identical records.",
    "slow": "Compare 10 m/s and 12 m/s launches on the common reachable subset of short passes. Same 2 m/s² deceleration, receiver speed cap and 1.2 s lead as existing scenarios. Report short by observed displacement and separately by estimated distance at release.",
    "groups": "Observed length is ball endpoint displacement in metres. High is the provider flag. Not flagged high includes missing flags. These groups are used only for reporting.",
    "errors": "All errors in seconds. Signed bias = prediction minus recorded duration. Shift only the development receipt times by plus or minus one frame (0.1 s), leaving the fit, inputs, support and groups fixed.",
    "limitations": "Completed, supported and fully detected passes select for visible, successful play. Development was inspected before this diagnostic. Three games and few flagged or long passes cannot validate a general model. This comparison does not test interception, completion, choice utility or unplayed alternatives."
}


def rolling_time(relative, v, speed):
    """Solve the lead-pass equation by bisection, returning NaN outside range."""
    if speed - physics.DECEL * physics.LEAD <= physics.RUN:
        raise ValueError("Monotonicity during the receiver lead is not guaranteed")
    lo, hi = 0., speed / physics.DECEL
    x, y = relative
    vx, vy = v

    def gap(t):
        lead = min(t, physics.LEAD)
        return t * (speed - .5 * physics.DECEL * t) - np.hypot(x + lead*vx, y + lead*vy)

    if gap(0.) >= -1e-8 or gap(hi) < 0:
        return np.nan
    for _ in range(40):
        t = .5 * (lo + hi)
        if gap(t) < 0:
            lo = t
        else:
            hi = t
    return .5 * (lo + hi)


def release_inputs(meta, pt, actor, fi, query):
    state = ds.observe(meta, pt, actor, fi)
    v = state["last_vel"][query].astype(float)
    now = state["last_xy"][query] + v * state["age_s_now"][query]
    return now - state["ego_pos"].astype(float), physics._capped(v)


def matched(mid, previous):
    if mid not in ds.SPEC["fit"] + ds.SPEC["development"]:
        raise ValueError("Only fit and development records are permitted")
    raw, cache, required = ds.files(mid)
    for path in required:
        ds.check(path)
    meta, periods = ds.load_or_build_match_cache(mid, raw_dir=raw, cache_dir=cache)
    events, _ = ds.load_pass_events(mid, meta, periods, raw_dir=raw)
    links = audit.possession_links(required[1])
    roles = {p["id"]: p["player_role"] or {} for p in json.loads(required[0].read_bytes())["players"]}
    counts, rows = Counter(), []
    for event in events:
        actor = event["passer_idx"]
        role = roles[int(meta.player_ids[actor])]
        if (role.get("position_group") not in ds.ROLE_GROUPS
                or role.get("acronym") in ("GK", "SUB", "", None) or event["incomplete"]):
            continue
        pt = periods[event["period"]]
        row, _ = audit.measure(meta, pt, event, links)
        if row is None or row["times"] is None:
            continue
        relative, velocity = release_inputs(meta, pt, actor, event["fi"], event["target_idx"])
        roll = row["times"][0]
        if not np.isfinite(roll[1:3]).all():
            raise ValueError("Missing mid-speed comparison on supported records")
        # Cross-check the independent solver against the original 12 m/s scenario.
        if not np.isclose(roll[0], rolling_time(relative, velocity, 12.), atol=1e-8, rtol=0., equal_nan=True):
            raise ValueError("Lead equation disagrees with original timing")
        rows.append(dict(mid=mid, style=row["style"], band=row["band"], observed=row["observed_s"],
                         distance=float(np.linalg.norm(relative)), fixed=.8, ground_mean=float(np.nanmean(roll)),
                         middle=float(roll[1:3].mean()), roll16=roll[1], roll20=roll[2], roll12=roll[0],
                         roll10=rolling_time(relative, velocity, 10.)))
        counts[row["style"], row["band"]] += 1
    if (len(rows) != previous["prediction_support"]["supported"]
            or any(counts[s, b] != previous["by_style_and_distance"][s][b]["supported"]
                   for s in audit.STYLES for b in audit.BANDS)):
        raise ValueError("Cohort differs from flight audit")
    return rows


def fit_line(rows):
    x = np.array([r["distance"] for r in rows])
    y = np.array([r["observed"] for r in rows])
    centered = x - x.mean()
    slope = max(0., float((centered @ (y - y.mean())) / (centered @ centered)))
    return float(y.mean() - slope * x.mean()), slope


def scores(rows, slow=False):
    methods = ["line", "fixed", "ground_mean", "middle", "roll16", "roll20"]
    result = dict(n=len(rows))
    if slow:
        rows = [r for r in rows if np.isfinite(r["roll10"]) and np.isfinite(r["roll12"])]
        result["jointly_reachable"] = len(rows)
        methods += ["roll12", "roll10"]
    if not rows:
        return result
    duration = np.array([r["observed"] for r in rows])
    result["mean_observed_s"] = float(duration.mean())
    for label, offset in (("as_recorded", 0.), ("earlier", -.1), ("later", .1)):
        result[label] = {}
        for method in methods:
            err = np.array([r[method] for r in rows]) - (duration + offset)
            result[label][method] = dict(mae_s=float(np.mean(abs(err))), bias_s=float(err.mean()))
    return result


def groups(rows):
    return dict(pooled=scores(rows),
                by_observed_length={b: scores([r for r in rows if r["band"] == b]) for b in audit.BANDS},
                by_game={mid: scores([r for r in rows if r["mid"] == mid]) for mid in ds.SPEC["development"]},
                short_observed=scores([r for r in rows if r["band"] == audit.BANDS[0]], slow=True),
                short_at_release=scores([r for r in rows if r["distance"] <= 15.], slow=True))


def main():
    reference = ds.HERE / "flight_audit.json"
    previous = json.loads(reference.read_bytes())
    ds.check(ds.ARCHIVE / "protocol.json")
    original = json.loads((ds.ARCHIVE / "protocol.json").read_bytes())["cohort_split"]
    if (any(original[k] != ds.SPEC[k] for k in audit.GROUPS)
            or any(ds.sha(ds.WORK / p) != digest for p, digest in previous["sha256"].items())):
        raise ValueError("Study split or audit source changed")
    fit = [r for mid in ds.SPEC["fit"] for r in matched(mid, previous["fit"]["by_game"][str(mid)])]
    intercept, slope = fit_line(fit)
    dev = [r for mid in ds.SPEC["development"]
           for r in matched(mid, previous["development"]["by_game"][str(mid)])]
    for r in dev:
        r["line"] = intercept + slope * r["distance"]
    hashes = {p.relative_to(ds.WORK).as_posix(): ds.sha(p) for p in [reference, Path(__file__)]}
    result = dict(method=METHOD, sha256={**previous["sha256"], **hashes},
                  fit=dict(n=len(fit), by_game=Counter(r["mid"] for r in fit),
                           intercept_s=intercept, slope_s_per_m=slope),
                  development=dict(all=groups(dev), **{s: groups([r for r in dev if r["style"] == s])
                                                       for s in audit.STYLES}))
    (ds.HERE / "timing_sensitivity.json").write_text(
        json.dumps(result, allow_nan=False, indent=2) + "\n", encoding="utf8")
    print(result["fit"], result["development"]["all"]["pooled"])


if __name__ == "__main__":
    main()
