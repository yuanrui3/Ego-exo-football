"""Equal-capacity fit-only clearance readouts, retaining the frozen encoder and protocol."""
from __future__ import annotations

import itertools
import json
import os
import time
from pathlib import Path

import run
import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HEADS = ("scorer_only", "scorer_and_forecast")
HERE = Path(__file__).resolve().parent


def examples(mid):
    meta, tracks, events = run.frozen.read_match(mid, [])
    rows, counts = run.observe(meta, tracks, events)
    models = run.frozen.models_for(mid)
    current, _, _ = run.decode(rows, "present", models)
    full, residuals, scale = run.decode(rows, "memory", models)
    features = {k: [] for k in HEADS}
    raw, targets, places, outcomes, calibration = [], [], [], [], []
    for row, ct, ft, offset, sigma in zip(rows, current, full, residuals, scale, strict=True):
        memory = row["memory"]
        base = memory["base"]
        for key, forecast in zip(HEADS, (ct, ft), strict=True):
            features[key].append(np.column_stack([base, memory["cv"], forecast]))
        raw.extend(base)
        targets.extend(row["truth"])
        places.append(row["receiver"])
        outcomes.append(len(base))
        forecast_xy = memory["defender_cv"] + offset[:len(memory["defender_cv"])]
        err = np.linalg.norm(forecast_xy - row["defender_truth"], axis=1)
        finite = np.isfinite(err)
        calibration.extend(np.column_stack([sigma[:len(err)][finite], err[finite]]))
    return dict(x={k: np.concatenate(v) for k, v in features.items()}, base=np.array(raw),
                true=np.array(targets), receiver=places, sizes=outcomes, uncertainty=np.array(calibration),
                coverage=counts, cv_current=np.concatenate([r["present"]["cv"] for r in rows]))


def statistics(results):
    mixed = np.array([r[0] for r in results], dtype=bool)
    all_ranks = np.array([r[3] for r in results])
    ranks = all_ranks[all_ranks > 0]
    return dict(mixed=int(mixed.sum()), open_mixed=sum(bool(r[1]) for r in results if r[0]),
                open_rate=float(np.mean([r[1] for r in results if r[0]])),
                regret_m=float(np.mean([r[2] for r in results])),
                target_in_menu=len(ranks), top1=float(np.mean(ranks == 1)), mrr=float(np.mean(1/ranks)))


def grade(scores, d):
    rows = []
    offset = 0
    for n, receiver in zip(d["sizes"], d["receiver"], strict=True):
        truth = d["true"][offset:offset+n]
        order = np.argsort(-scores[offset:offset+n], kind="stable")
        opened = truth > 1.5
        rank = int(np.flatnonzero(order == receiver)[0]) + 1 if receiver >= 0 else 0
        rows.append((opened.any() and not opened.all(), opened[order[0]], truth.max()-truth[order[0]], rank))
        offset += n
    assert offset == len(scores)
    return rows


def calibration_summary(data, edges, radii):
    bins = np.searchsorted(edges, data[:, 0], side="right")
    result = []
    for i, radius in enumerate(radii):
        errors = data[bins == i, 1]
        result.append(dict(n=len(errors), fit_radius_m=float(radius),
                           within_radius=float(np.mean(errors <= radius)) if len(errors) else None,
                           mean_error_m=float(np.mean(errors)) if len(errors) else None))
    return dict(bins=result, coverage=float(np.mean(data[:, 1] <= radii[bins])),
                mean_radius_m=float(radii[bins].mean()))


def main():
    start = time.perf_counter()
    protocol = json.loads((HERE / "readout_protocol.json").read_text())
    fit, dev = protocol["fit"], protocol["development"]
    if fit != run.frozen.FIT or dev != run.frozen.DEV or set(fit) & set(dev):
        raise ValueError("Frozen split mismatch")
    torch.set_num_threads(2)
    training = {mid: examples(mid) for mid in fit}
    response = np.concatenate([v["true"] - v["base"] for v in training.values()])
    models = {k: make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(
        np.concatenate([v["x"][k] for v in training.values()]), response) for k in HEADS}
    cal = np.concatenate([v["uncertainty"] for v in training.values()])
    # The frozen uncertainty head clips its output and multiple quartiles can coincide
    # with its lower bound. Keep tied scores together and omit empty fit strata.
    edges = np.unique(np.quantile(cal[:, 0], [.25, .50, .75]))
    edges = edges[(edges > cal[:, 0].min()) & (edges <= cal[:, 0].max())]
    fit_bin = np.searchsorted(edges, cal[:, 0], side="right")
    radii = np.array([np.quantile(cal[fit_bin == i, 1], .8, method="higher")
                      for i in range(len(edges) + 1)])
    combined = {k: [] for k in (*HEADS, "current_cv")}
    dev_cal, game_results = [], {}
    for mid in dev:
        data = examples(mid)
        scores = {k: data["base"] + model.predict(data["x"][k]) for k, model in models.items()}
        scores["current_cv"] = data["cv_current"]
        game_results[mid] = {}
        for arm, values in scores.items():
            rows = grade(values, data)
            combined[arm].extend(rows)
            game_results[mid][arm] = statistics(rows)
        dev_cal.append(data["uncertainty"])
    pooled = {k: statistics(v) for k, v in combined.items()}
    differences = {}
    for baseline in ("current_cv", "scorer_only"):
        values = [g["scorer_and_forecast"]["open_rate"] - g[baseline]["open_rate"] for g in game_results.values()]
        draws = [np.mean(x) for x in itertools.product(values, repeat=len(values))]
        differences[baseline] = dict(equal_match_delta=float(np.mean(values)), game_deltas=values,
                                     three_game_resampling=np.quantile(draws, [.025, .975]).tolist())
    result = dict(fit_menu_counts={k: v["coverage"]["gradeable_menus"] for k, v in training.items()},
                  fit_lane_count=len(response), data_columns=9, pooled=pooled, games=game_results,
                  paired_open_rate=differences, fit_uncertainty_bin_edges=edges.tolist(),
                  development_uncertainty=calibration_summary(np.concatenate(dev_cal), edges, radii),
                  pass_gate=bool(all(min(v["game_deltas"]) > 0 for v in differences.values()) and
                                 all(pooled["scorer_and_forecast"]["regret_m"] < pooled[k]["regret_m"]
                                     for k in differences)), wall_seconds=time.perf_counter()-start,
                  protocol_sha256=run.frozen.sha256_file(HERE/"readout_protocol.json"))
    path = HERE / "matched_metrics.tmp"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(path, HERE / "matched_metrics.json")


if __name__ == "__main__":
    main()
