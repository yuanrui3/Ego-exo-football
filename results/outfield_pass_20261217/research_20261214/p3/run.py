"""Development-only routing ablation of the archived candidate-conditioned clearance head."""
from __future__ import annotations

import itertools
import json
import os
from dataclasses import replace
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent.parent
ARCHIVE = WORKSPACE / "ego_scan_prior_20261208T040349Z"
sys.path.insert(0, str(ARCHIVE))
import downstream as frozen
from snapshot import snapshot
from src.ssl_models import build_teammate_query_features
from src.visibility_and_pose import point_to_segment_dist
import numpy as np
import torch

PROTOCOL = json.loads((HERE / "protocol.json").read_text())
ARMS = PROTOCOL["arms"]
AGE_GROUPS = ("visible", "stale_up_to_1s", "stale_1_to_3s", "stale_over_3s")


def current_packet(full, meta, actor):
    """Rebuild slots from current sightings, including visible-only nearest-neighbour selection."""
    visible = full["vis_now"]
    same_team = meta.team_ids == meta.team_ids[actor]
    distance = np.linalg.norm(full["last_xy"] - full["ego_pos"], axis=1)
    seq = np.zeros_like(full["seq_feat"])
    seq[-1, :12] = full["seq_feat"][-1, :12]
    packed = dict(full, seq_feat=seq, known_now=visible.copy())
    for key, mask, count, start, width in [
        ("opp_order", ~same_team, 6, 12, 8),
        ("tm_order", same_team & ~meta.is_gk & (np.arange(len(visible)) != actor), 4, 60, 7),
    ]:
        candidates = np.flatnonzero(visible & mask)
        indices = candidates[np.argsort(distance[candidates], kind="stable")[:count]]
        packed[key] = indices
        for slot, idx in enumerate(indices):
            base = start + width * slot
            seq[-1, base:base + 2] = np.clip((full["last_xy"][idx] - full["ego_pos"]) / 30, -3, 3)
            seq[-1, base + 2:base + 4] = full["last_vel"][idx] / 10
            seq[-1, base + 4] = seq[-1, base + 6] = 1
            if width == 8:
                seq[-1, base + 7] = min(distance[idx] / 30, 3)
    return packed


def project(state, indices):
    horizon = state["age_s_now"][indices, None] + 1.0
    return np.clip(state["last_xy"][indices] + horizon * state["last_vel"][indices],
                   [-54, -35], [54, 35])


def forecast_input(state, menu):
    defenders = state["opp_order"]
    future_xy = project(state, defenders)
    queries, clearance_now, cv = [], [], []
    for target, target_future in zip(menu, project(state, menu), strict=True):
        query, clearance, _ = build_teammate_query_features(
            state, state["last_xy"][target], state["last_vel"][target], True, 0.0)
        queries.append(query)
        clearance_now.append(min(clearance, 20.0))  # baseline used by the SSL residual target
        cv.append(point_to_segment_dist(future_xy, state["ego_pos"], target_future)[0].min())
    return dict(seq=state["seq_feat"], queries=np.stack(queries),
                base=np.array(clearance_now), cv=np.array(cv), defender_cv=future_xy)


def observe(meta, tracks, events):
    counts = dict(retained_source=len(events), outfield=0, actor_detected=0,
                  live_menus=0, gradeable_menus=0)
    observed = {half: replace(pt, xy=np.where(pt.is_detected[..., None], pt.xy, np.nan),
                              ball_xyz=np.full_like(pt.ball_xyz, np.nan))
                for half, pt in tracks.items()}
    rows = []
    for event in events:
        actor, fi, half = event["passer_idx"], event["fi"], event["period"]
        if meta.is_gk[actor]:
            continue
        counts["outfield"] += 1
        pt = observed[half]
        if not np.isfinite(pt.xy[actor, fi]).all():
            continue
        counts["actor_detected"] += 1
        state = snapshot(meta, pt, actor, fi, "movement_causal")
        opponents = meta.team_ids != meta.team_ids[actor]
        menu = np.flatnonzero(~opponents & ~meta.is_gk & state["vis_now"] &
                              (np.arange(len(opponents)) != actor))
        if len(menu) < 2 or not np.any(opponents & state["vis_now"]):
            continue
        counts["live_menus"] += 1
        # Build every arm's information before looking up any future label or receiver.
        present = forecast_input(current_packet(state, meta, actor), menu)
        memory = forecast_input(state, menu)
        source = tracks[half]
        if fi + 10 >= source.n_frames:
            continue
        endpoint = source.xy[:, fi + 10] * state["attack_sign"]
        valid = np.isfinite(endpoint).all(axis=1)
        if np.sum(opponents & valid) != 11 or not valid[menu].all():
            continue
        counts["gradeable_menus"] += 1
        truth = [point_to_segment_dist(endpoint[opponents & valid], state["ego_pos"], xy)[0].min()
                 for xy in endpoint[menu]]
        defenders = state["opp_order"]
        rows.append(dict(present=present, memory=memory, truth=np.array(truth),
                         receiver=next((j for j, t in enumerate(menu) if t == event["target_idx"]), -1),
                         defender_truth=endpoint[defenders], ages=state["age_s_now"][defenders]))
    return rows, counts


@torch.inference_mode()
def decode(rows, key, models):
    lane_res, positions, uncertainty = [], [], []
    for start in range(0, len(rows), 64):
        part = [r[key] for r in rows[start:start + 64]]
        seq = torch.from_numpy(np.stack([p["seq"] for p in part]))
        sizes = [len(p["queries"]) for p in part]
        query = torch.from_numpy(np.concatenate([p["queries"] for p in part]))
        indices = torch.tensor(np.repeat(np.arange(len(part)), sizes))
        lane, pos, unc = [], [], []
        for model in models:
            z, residual, log_scale, _ = model.encode_context(seq)
            lane.append(model.query_lanes(z[indices], query).numpy())
            pos.append(residual[:, :, 1].numpy() * 10)
            unc.append(torch.exp(0.5 * log_scale[:, :, 1]).numpy())
        lane_res.extend(np.split(np.mean(lane, axis=0), np.cumsum(sizes)[:-1]))
        positions.extend(np.mean(pos, axis=0))
        uncertainty.extend(np.mean(unc, axis=0))
    return lane_res, positions, uncertainty


def evaluate(rows, models):
    current_delta, _, _ = decode(rows, "present", models)
    memory_delta, pos, uncertainty = decode(rows, "memory", models)
    decisions, errors = [], []
    for row, cd, md, residual, scale in zip(rows, current_delta, memory_delta, pos, uncertainty, strict=True):
        current, memory, truth = row["present"], row["memory"], row["truth"]
        scores = [current["cv"], memory["cv"], memory["base"] + 10 * cd[:, 3],
                  memory["base"] + 10 * md[:, 3]]
        opened = truth > 1.5
        event = dict(mixed=bool(opened.any() and not opened.all()), included=row["receiver"] >= 0)
        for arm, score in zip(ARMS, scores, strict=True):
            ranking = np.argsort(-score, kind="stable")
            pick = ranking[0]
            rank = int(np.flatnonzero(ranking == row["receiver"])[0]) + 1 if event["included"] else 0
            event[arm] = [bool(opened[pick]), float(truth.max() - truth[pick]), rank]
        decisions.append(event)
        target = row["defender_truth"]
        cv = memory["defender_cv"]
        valid = np.isfinite(target).all(axis=1)
        learned = cv + residual[:len(cv)]
        for age, ref, pred, u in zip(row["ages"][valid], np.linalg.norm(cv[valid] - target[valid], axis=1),
                                     np.linalg.norm(learned[valid] - target[valid], axis=1),
                                     scale[:len(cv)][valid], strict=True):
            errors.append([float(age), float(ref), float(pred), float(u)])
    return decisions, errors


def summarize(decisions, errors):
    output = dict(menus=len(decisions), mixed=sum(r["mixed"] for r in decisions),
                  target_in_menu=sum(r["included"] for r in decisions), arms={})
    for arm in ARMS:
        hits = [r[arm][0] for r in decisions if r["mixed"]]
        ranks = np.array([r[arm][2] for r in decisions if r["included"]])
        output["arms"][arm] = dict(open_picks_mixed=sum(hits), open_rate_mixed=float(np.mean(hits)),
                                   regret_m=float(np.mean([r[arm][1] for r in decisions])),
                                   target_top1=float(np.mean(ranks == 1)), target_mrr=float(np.mean(1/ranks)))
    output["changed_mixed_outcome"] = sum(r["mixed"] and r[ARMS[2]][0] != r[ARMS[3]][0] for r in decisions)
    data = np.array(errors)
    age, cv, learned, uncertainty = data.T
    output["forecast_errors_by_age"] = {}
    for name, mask in zip(AGE_GROUPS, [age == 0, (age > 0) & (age <= 1),
                                       (age > 1) & (age <= 3), age > 3], strict=True):
        if mask.any():
            output["forecast_errors_by_age"][name] = dict(n=int(mask.sum()), cv_mae_m=float(cv[mask].mean()),
                learned_mae_m=float(learned[mask].mean()), mean_uncertainty_score=float(uncertainty[mask].mean()))
    return output


def run():
    start = time.perf_counter()
    dev = PROTOCOL["development_only"]
    if dev != frozen.DEV or dev != [1986691, 1996436, 2006229]:
        raise ValueError("Development split mismatch")
    torch.set_num_threads(2)
    for name, digest in frozen.json.loads((ARCHIVE / "freeze.json").read_text())["sha256"].items():
        if name in ("snapshot.py", "downstream.py") and frozen.sha256_file(ARCHIVE / name) != digest:
            raise ValueError(f"Input version mismatch: {name}")
    models = frozen.models_for(dev[0])
    games, all_decisions, all_errors = {}, [], []
    for mid in dev:
        meta, tracks, events = frozen.read_match(mid, [])
        rows, counts = observe(meta, tracks, events)
        decisions, errors = evaluate(rows, models)
        games[mid] = dict(coverage=counts, **summarize(decisions, errors))
        all_decisions.extend(decisions)
        all_errors.extend(errors)
        print(mid, counts, flush=True)
    pooled = summarize(all_decisions, all_errors)
    def delta(result, key):
        return result["arms"][ARMS[3]][key] - result["arms"][ARMS[2]][key]
    gains = [delta(g, "open_rate_mixed") for g in games.values()]
    draws = [np.mean(x) for x in itertools.product(gains, repeat=len(gains))]
    result = dict(games=games, pooled=pooled, match_equal_gain_mixed=float(np.mean(gains)),
                  exact_three_match_bootstrap_percentiles=np.quantile(draws, [.025, .975]).tolist(),
                  pass_gate=bool(min(gains) > 0 and delta(pooled, "regret_m") < 0),
                  wall_seconds=time.perf_counter()-start, protocol_sha256=frozen.sha256_file(HERE/"protocol.json"))
    tmp = HERE / "metrics.json.tmp"
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, HERE / "metrics.json")


if __name__ == "__main__":
    run()
