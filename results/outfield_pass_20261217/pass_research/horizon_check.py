"""Post hoc timing check on the seven replay games. No fitting or reselection."""
import json
from dataset import (np, HERE, PRIVATE, SPEC, WORK, files, load_or_build_match_cache,
                     point_to_segment_dist, read, sha, validate)
import policy


ARMS = ("first", "hard", "soft", "full")
PAIRS = (("first", "soft"), ("first", "full"), ("hard", "soft"), ("first", "hard"))


def choices(mid, info):
    """Reproduce locked choices before any access to the grading trajectory."""
    d, receipt = read(mid)
    path = PRIVATE / f"scores_{mid}.npz"
    if info["games"][str(mid)] != dict(inputs=receipt["sha256"], scores=sha(path)):
        raise ValueError("Prediction mismatch")
    col = dict(zip(d["columns"], d["x"].T))
    with np.load(path, allow_pickle=False) as s:
        args = d["ix"], s["risk_frozen"], col["lane"], col["context_progress_m"]
        c = policy.choose(*args, s["reward_hard"], s["reward_full"])
        soft = policy.choose(*args, s["reward_soft"], s["reward_full"])
    for k in ("first", "size", "full"):
        np.testing.assert_array_equal(c[k], soft[k])
    c["soft"] = soft["hard"]
    for k in ARMS:
        np.testing.assert_array_equal(d["ix"][c[k]], d["ix"][c["first"]])
    if len(c["first"]) != receipt["flow"]["menus"]:
        raise ValueError("Menu count mismatch")
    return d, col["distance"], c


def grade(meta, pt, actor, fi, j, distance, frames, detail=None):
    """Onward timing starts immediately on reaching j, separately for each outlet.

    Require identical complete teams from release through the last required
    snapshot, even if a single early outlet would establish a positive grade.
    A valid first clearance survives a missing second grade.
    """
    out = np.full(3, np.nan)
    arrival = fi + int(frames(distance))
    if arrival >= pt.n_frames:
        return out
    own = meta.team_ids == meta.team_ids[actor]
    sign = meta.attack_sign[pt.period][int(meta.team_ids[actor])]
    active = np.isfinite(pt.xy[:, fi]).all(axis=1)
    defenders = active & ~own
    if (not active[actor] or not active[j] or (active & own).sum() != 11
            or defenders.sum() != 11 or not own[j] or j == actor):
        return out

    def stable(start, last):
        return (last < pt.n_frames and
                (np.isfinite(pt.xy[:, start:last+1]).all(axis=2) == active[:, None]).all())

    if not stable(fi, arrival):
        return out
    start = pt.xy[actor, fi].astype(float) * sign
    first = pt.xy[:, arrival].astype(float) * sign
    origin = first[j]
    gap = point_to_segment_dist(first[defenders], start, origin)[0].min()
    out[0] = gap > 1.8
    if detail is not None:
        detail.update(first_m=distance, first_s=(arrival - fi)/10, first_gap_m=gap, routes={})
    others = own & active
    others[[actor, j]] = False
    mates = np.flatnonzero(others)
    lengths = np.linalg.norm(first[mates] - origin, axis=1)
    ends = arrival + frames(lengths)
    if not stable(arrival + 1, ends.max()):
        return out
    half = np.array([meta.pitch_length, meta.pitch_width]) / 2
    out[1:] = 0
    for k, before, last in zip(mates, lengths, ends):
        endpoint = pt.xy[k, last].astype(float) * sign
        step, net = endpoint[0] - origin[0], endpoint[0] - start[0]
        on_pitch = (np.abs([origin, endpoint]) <= half).all()
        length = np.linalg.norm(endpoint - origin)
        qualifies = on_pitch and step >= 5 and net >= 10 and length <= 35
        if detail is None and not (out[0] and qualifies):
            continue
        opponents = pt.xy[defenders, last].astype(float) * sign
        gap = point_to_segment_dist(opponents, origin, endpoint)[0].min()
        if detail is not None:
            detail["routes"][int(meta.player_ids[k])] = dict(
                initial_m=before, duration_s=(last-arrival)/10, length_m=length,
                step_m=step, net_m=net, on_pitch=on_pitch, gap_m=gap)
        if out[0] and qualifies and gap > 1.8:
            out[2] = 1
            if length <= 25:
                out[1] = 1
    return out


def match(mid, info, frames, checks, metrics):
    d, distance, c = choices(mid, info)
    old = d["truth"]
    for a, b in PAIRS:
        x, y = c[a], c[b]
        diff = x != y
        original = policy._compare([(old[x[diff]], old[y[diff]])])
        if b == "hard":
            expected = metrics["by_game"][str(mid)]["policy"]["hard"]["switched"]
        else:
            key = b + "_vs_" + ("frozen" if a == "first" else a)
            expected = checks["by_game"][str(mid)][key]["disagreements"]
        if original != expected:
            raise ValueError(f"Original switched grades changed for {mid}, {a}/{b}")
    raw, cache, _ = files(mid)
    meta, periods = load_or_build_match_cache(mid, raw_dir=raw, cache_dir=cache)
    rows = np.unique(np.concatenate([c[k] for k in ARMS]))
    varying, fixed = (np.full(old.shape, np.nan) for _ in range(2))
    for i in rows:
        e = d["ix"][i]
        args = (meta, periods[d["period"][e]], d["passer_idx"][e], d["fi"][e],
                d["receivers"][i], distance[i])
        varying[i] = grade(*args, frames)
        fixed[i] = grade(*args, lambda length: np.full(np.shape(length), 8))
    known = np.isfinite(fixed)
    np.testing.assert_array_equal(fixed[known], old[known])
    print(mid, len(c["first"]), "menus,", len(rows), "unique selected lanes", flush=True)
    return c, varying, fixed


def summary(games, paired_fixed):
    """Main estimates use both selected routes graded. Match timing comparisons too."""
    n = sum(len(c["first"]) for c, _, _ in games)
    result = dict(menus=n, by_arm={})
    for k in ARMS:
        scores = np.concatenate([v[c[k]] for c, v, _ in games])
        result["by_arm"][k] = {}
        for j, label in enumerate(policy.GRADES):
            good = scores[np.isfinite(scores[:, j]), j]
            result["by_arm"][k][label] = dict(
                graded=len(good), missing=n-len(good), positive=int(good.sum()),
                rate=float(good.mean()) if len(good) else None)
    for a, b in PAIRS:
        switched, fixed, varying = [], [], []
        for c, v, f in games:
            x, y = c[a], c[b]
            diff = x != y
            pair = v[x[diff]], v[y[diff]]
            baseline = f[x[diff]], f[y[diff]]
            switched.append(pair)
            common = np.isfinite([*pair, *baseline]).all(axis=0)
            fixed.append(tuple(np.where(common, g, np.nan) for g in baseline))
            varying.append(tuple(np.where(common, g, np.nan) for g in pair))
        name = b + "_vs_" + ("frozen" if a == "first" else a)
        result[name] = dict(switched=policy._compare(switched))
        if paired_fixed:
            result[name]["matched_timing"] = dict(fixed=policy._compare(fixed),
                                                   varying=policy._compare(varying))
    return result


def main():
    validate()
    info = json.loads((PRIVATE / "fit.json").read_bytes())
    metrics, checks, timing = [json.loads((HERE / f"{name}.json").read_bytes())
                               for name in ("metrics", "checks", "timing_sensitivity")]
    if info["models_sha256"] != metrics["fit"]["models_sha256"] or set(
            map(int, timing["fit"]["by_game"])) != set(SPEC["fit"]):
        raise ValueError("Model or timing cohort mismatch")
    for root, hashes in ((HERE, metrics["sources"]), (WORK, timing["sha256"])):
        if any(sha(root / name) != digest for name, digest in hashes.items()):
            raise ValueError("Source mismatch")
    line = timing["fit"]

    def frames(d):
        return np.rint(10 * (line["intercept_s"] + line["slope_s_per_m"] * d)).astype(int)

    games = {m: match(m, info, frames, checks, metrics) for m in SPEC["replay"]}
    out = dict(
        scope="Exploratory retrospective geometry on the original seven replay games. "
              "Players moved in response to factual play. Results do not estimate completion, "
              "interception along the flight, or responses to alternative passes.",
        timing="Fit-only prediction of recorded reception time rounded to 10 Hz per leg. "
               "First uses release-estimated distance. Second uses each teammate's measured "
               "distance at first arrival, with no dwell. Grade to their later position.",
        fit=line,
        geometry="Full tracking, clearance >1.8 m at each arrival. A chain also requires the "
                 "first receiver and next endpoint in bounds, >=5 m forward and >=10 m net, "
                 "and <=25 m or <=35 m measured second length. No return to original passer.",
        coverage="Unchanged supported menus. Same 11 per side with finite coordinates throughout "
                 "release to arrival. Chain grades require all nine onward arrivals in the period. "
                 "First clearance may be graded when chains are missing. Matched timing additionally "
                 "requires both routes at fixed 0.8/1.6 s on the same menus.",
        comparison="By arm over available menus. Differences only on disagreements, requiring both "
                   "grades for that endpoint. Pooled percentage point changes and exact 95% match "
                   "bootstrap intervals. Per-game intervals collapse to point values.",
        verification="All per-game switch tallies and original grade summaries reproduced. "
                     "All available fixed-timing grades under stricter coverage matched original.",
        by_game={m: summary([g], False) for m, g in games.items()},
        replay=summary(list(games.values()), True),
        six_closed=summary([g for m, g in games.items() if m != 1953632], True))
    out["sha256"] = {k: sha(HERE / k) for k in (
        "horizon_check.py", "timing_sensitivity.json", "metrics.json", "checks.json",
        "private/fit.json", "dataset.py", "policy.py", "inference.py", "protocol.json")}
    (HERE / "horizon_check.json").write_text(
        json.dumps(out, indent=2, allow_nan=False)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
