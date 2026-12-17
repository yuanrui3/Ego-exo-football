"""Compare memory of a sighting with location estimates during a natural loss of sight."""
from collections import Counter
from dataclasses import replace
import itertools
import json
from pathlib import Path
import sys
from time import perf_counter

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
ARCHIVE = BASE / "ego_scan_prior_20261208T040349Z"
sys.path.insert(0, str(ARCHIVE))
import downstream as frozen
import numpy as np
from snapshot import movement_headings, snapshot
import torch

AGES = (2, 3, 5, 10, 20, 40)
NATIVE = (4, 10, 20)
ALL = sorted(set(AGES + NATIVE))
MEASURES = ("movement_m", "last_seen_to_last_m", "last_seen_to_now_m", "cv_to_last_m", "cv_to_now_m")
LEARNED = ("learned_to_last_m", "learned_to_now_m")


def in_view(meta, pt, actor, lo, hi):
    """Framewise visibility on a detected-only period; include five extra past frames for heading."""
    start = max(0, lo - 5)
    xy = pt.xy[:, start:hi + 1]
    ego = xy[actor]
    sign = meta.attack_sign[pt.period][int(meta.team_ids[actor])]
    heading = movement_headings(ego, pt.ball_xyz[start:hi + 1], sign)
    delta = xy - ego
    angle = np.arctan2(delta[:, :, 1], delta[:, :, 0]) - heading
    visible = (np.linalg.norm(delta, axis=-1) <= 50) & (np.abs(np.arctan2(np.sin(angle), np.cos(angle))) <= np.pi/3)
    return visible[:, lo - start:]


def anchors(meta, observed, events):
    unique = set()
    counts = Counter(source_releases=len(events))
    for event in events:
        half, actor, end = event["period"], event["passer_idx"], event["fi"]
        if meta.is_gk[actor]:
            continue
        counts["outfield_releases"] += 1
        pt = observed[half]
        start = max(0, end - 60)
        visible = in_view(meta, pt, actor, start, end)
        detected = np.isfinite(pt.xy[:, start:end + 1]).all(axis=-1)
        ready = detected & detected[actor] & (meta.team_ids != meta.team_ids[actor])[:, None]
        target, steps = np.nonzero(ready[:, :-1] & ready[:, 1:] & visible[:, :-1] & ~visible[:, 1:])
        counts["outfield_releases_with_a_transition"] += int(len(target) > 0)
        counts["transition_observations_before_dedup"] += len(target)
        unique.update((half, actor, int(start + dt), int(j)) for j, dt in zip(target, steps, strict=True))
    counts["distinct_sightings"] = len(unique)
    return sorted(unique), counts


def hidden_duration(visible, detected):
    """Return last continuous hidden, detected frame count and first censoring reason."""
    for i, (seen, tracked) in enumerate(zip(visible, detected, strict=True)):
        if not tracked:
            return i, "camera_gap"
        if seen:
            return i, "reacquired"
    return len(visible), "period_end" if len(visible) < max(ALL) else "survived"


def estimates(last, vel, truth, frames, learned_residual=None):
    cv = np.clip(last + vel * (frames / 10.0), [-54., -35.], [54., 35.])
    movement = np.linalg.norm(truth - last)
    values = [movement, 0., movement, np.linalg.norm(cv - last), np.linalg.norm(cv - truth)]
    if learned_residual is not None:
        pred = cv + learned_residual
        values.extend([np.linalg.norm(pred - last), np.linalg.norm(pred - truth)])
    return values


@torch.inference_mode()
def forecast(states, models):
    tensor = torch.from_numpy(np.stack([state["seq_feat"] for state in states]))
    return np.mean([model.encode_context(tensor)[1].numpy() * 10.0 for model in models], axis=0)


def match(mid, models):
    archive = frozen.PARENT / f"private/cache/matches/{mid}.npz"
    if not archive.is_file():
        raise FileNotFoundError(archive)
    meta, truth, events = frozen.read_match(mid, [])
    observed = {p: replace(pt, xy=np.where(pt.is_detected[:, :, None], pt.xy, np.nan),
                           ball_xyz=np.full_like(pt.ball_xyz, np.nan)) for p, pt in truth.items()}
    onset, counts = anchors(meta, observed, events)
    # Group multiple defenders at one last-sighting snapshot for efficient batch prediction.
    groups = [(k, [t[3] for t in g]) for k, g in itertools.groupby(onset, key=lambda t: t[:3])]
    pools = {key: {f: [] for f in frames} for key, frames in
             (("available", AGES), ("same_four_second_survivors", AGES), ("native_learned", NATIVE))}
    censor = {f: Counter() for f in ALL}
    for batch_start in range(0, len(groups), 64):
        batch = groups[batch_start:batch_start + 64]
        states = [snapshot(meta, observed[p], a, f, "movement_causal") for (p, a, f), _ in batch]
        residuals = forecast(states, models)
        for idx, (((p, actor, fi), targets), state) in enumerate(zip(batch, states, strict=True)):
            pt = observed[p]
            stop = min(fi + max(ALL), pt.n_frames - 1)
            future_view = in_view(meta, pt, actor, fi + 1, stop)
            detected = np.isfinite(pt.xy[:, fi + 1:stop + 1]).all(axis=-1)
            slot = {j: i for i, j in enumerate(state["opp_order"])}
            for j in targets:
                if not state["vis_now"][j] or state["age_s_now"][j] != 0:
                    raise ValueError("Last sighting does not match frozen observer")
                last = state["last_xy"][j]
                vel = state["last_vel"][j]
                duration, reason = hidden_duration(future_view[j], detected[actor] & detected[j])
                if duration == 0:
                    raise ValueError("Invalid sighting transition")
                for frame in ALL:
                    if duration < frame:
                        censor[frame][reason] += 1
                        continue
                    censor[frame]["survived"] += 1
                    endpoint = truth[p].xy[j, fi + frame] * state["attack_sign"]
                    if frame in AGES:
                        values = estimates(last, vel, endpoint, frame)
                        pools["available"][frame].append(values)
                        if duration >= 40:
                            pools["same_four_second_survivors"][frame].append(values)
                    if frame in NATIVE and j in slot:
                        res = residuals[idx, slot[j], NATIVE.index(frame)]
                        pools["native_learned"][frame].append(estimates(last, vel, endpoint, frame, res))
    return dict(counts=dict(counts), censor={f: dict(c) for f, c in censor.items()}), pools


def summary(data):
    output = {}
    for pool, rows in data.items():
        output[pool] = {}
        for f, records in rows.items():
            names = MEASURES + (LEARNED if pool == "native_learned" else ())
            means = np.mean(records, axis=0) if records else [None] * len(names)
            output[pool][f] = dict(n=len(records), **dict(zip(names, means, strict=True)))
    return output


def main():
    start = perf_counter()
    protocol = json.loads((HERE / "protocol.json").read_text())
    dev = protocol["matches"]
    if dev != frozen.DEV or dev != [1986691, 1996436, 2006229]:
        raise ValueError("Development split mismatch")
    freeze = json.loads((ARCHIVE / "freeze.json").read_bytes())
    for name in ("downstream.py", "snapshot.py"):
        if frozen.sha256_file(ARCHIVE / name) != freeze["sha256"][name]:
            raise ValueError(f"Frozen code mismatch: {name}")
    torch.set_num_threads(2)
    models = frozen.models_for(dev[0])
    games, combined = {}, {}
    for mid in dev:
        coverage, data = match(mid, models)
        games[mid] = {**coverage, "metrics": summary(data)}
        for pool, rows in data.items():
            dest = combined.setdefault(pool, {})
            for f, recs in rows.items():
                dest.setdefault(f, []).extend(recs)
    pooled = summary(combined)
    for pool, rows in pooled.items():
        for f, rec in rows.items():
            for first, second in [("cv", "last_seen")] + ([("learned", "cv")] if pool == "native_learned" else []):
                values = [game["metrics"][pool][f] for game in games.values()]
                if all(v["n"] for v in values):
                    delta = [v[first + "_to_now_m"] - v[second + "_to_now_m"] for v in values]
                    resamples = [float(np.mean(triple)) for triple in itertools.product(delta, repeat=3)]
                    rec[first + "_minus_" + second + "_equal_match_m"] = float(np.mean(delta))
                    rec[first + "_minus_" + second + "_equal_match_percentile95_m"] = np.quantile(
                        resamples, [0.025, 0.975]).tolist()
    output = {"protocol_sha256": frozen.sha256_file(HERE / "protocol.json"), "by_match": games, "pooled": pooled,
              "elapsed_s": round(perf_counter() - start, 2), "ssl_seeds": [11, 29, 47], "new_fits": 0}
    print(json.dumps(output, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
