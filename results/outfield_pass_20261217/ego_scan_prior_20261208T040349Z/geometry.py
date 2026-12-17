"""Compare 2D orientation estimates with measured pose and release-time visibility."""
from __future__ import annotations

import argparse
import ctypes
import importlib
import json
import os
from pathlib import Path
import sys

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np

ROOT = Path(__file__).resolve().parent
STUDY_NAME = "ego_pose_pass_ssl_20261203T051528Z"
TRACK_FPS = 10
RESAMPLES = 2000


def angular_error_deg(a, b):
    delta = np.asarray(a) - np.asarray(b)
    return np.rad2deg(np.abs(np.arctan2(np.sin(delta), np.cos(delta))))


def paired_gain(reference, estimate, block, period):
    """Mean paired difference and interval preserving all players in each minute."""
    reference, estimate = np.asarray(reference), np.asarray(estimate)
    difference = reference.astype(np.float64) - estimate
    if not len(difference):
        return {"n": 0, "gain": None, "ci95": None}
    rng = np.random.default_rng(20261208)
    totals = np.zeros(RESAMPLES)
    counts = np.zeros(RESAMPLES)
    n_blocks = 0
    for half in np.unique(period):
        ix = period == half
        minute, inv = np.unique(block[ix], return_inverse=True)
        n_blocks += len(minute)
        sums = np.bincount(inv, weights=difference[ix])
        sizes = np.bincount(inv)
        selected = rng.integers(len(minute), size=(RESAMPLES, len(minute)))
        totals += sums[selected].sum(axis=1)
        counts += sizes[selected].sum(axis=1)
    return {
        "n": int(len(difference)), "n_blocks": n_blocks,
        "gain": float(difference.mean()),
        "ci95": np.quantile(totals / counts, [0.025, 0.975]).tolist(),
    }


def error_summary(movement, predicted, truth, valid, block, period):
    movement = movement[valid]
    predicted = predicted[valid]
    truth = truth[valid]
    travel_error = angular_error_deg(movement, truth)
    prior_error = angular_error_deg(predicted, truth)
    if not len(truth):
        return {"n": 0}
    return {
        "n": int(len(truth)),
        "movement_mean_deg": float(travel_error.mean(dtype=np.float64)),
        "movement_median_deg": float(np.median(travel_error)),
        "predicted_mean_deg": float(prior_error.mean(dtype=np.float64)),
        "predicted_median_deg": float(np.median(prior_error)),
        "mean_error_reduction_deg": paired_gain(travel_error, prior_error, block[valid], period[valid]),
    }


def angle_metrics(periods, poses, forecasts):
    """Match each 25 Hz observation to an observed or earlier tracking frame."""
    period = poses["obs_period"]
    n = len(period)
    names = ("movement", "head", "torso")
    est = {name: np.full(n, np.nan, np.float32) for name in names}
    speed = np.full(n, np.nan, np.float32)
    block = np.zeros(n, np.int16)
    for p, pt in periods.items():
        rows = np.flatnonzero(period == p)
        fi = (2 * poses["obs_frame25"][rows].astype(np.int64)) // 5 - pt.start_frame
        valid = (fi >= 0) & (fi < pt.n_frames)
        rows, fi = rows[valid], fi[valid]
        actor = poses["obs_pidx"][rows]
        block[rows] = fi // (60 * TRACK_FPS)
        for name in names:
            est[name][rows] = forecasts[p][name][actor, fi]
        past = fi >= 5
        dx = pt.xy[actor[past], fi[past]] - pt.xy[actor[past], fi[past] - 5]
        speed[rows[past]] = np.linalg.norm(dx, axis=-1) / 0.5
    output = {"total_pose_observations_25hz": n}
    for target in ("head", "torso"):
        truth = poses[f"obs_{target}_az"]
        baseline = est["movement"]
        prediction = est[target]
        usable = np.isfinite(truth) & np.isfinite(prediction) & np.isfinite(baseline)
        moving = usable & (speed >= 1.0)
        output[target] = {
            "all": error_summary(baseline, prediction, truth, usable, block, period),
            "moving": error_summary(baseline, prediction, truth, moving, block, period),
        }
        if target == "head":
            true_scan = angular_error_deg(truth, baseline) > 60
            pred_scan = angular_error_deg(prediction, baseline) > 60
            positives = int((true_scan & moving).sum())
            predicted = int((pred_scan & moving).sum())
            hits = int((true_scan & pred_scan & moving).sum())
            output["moving_scan_over_60deg"] = {
                "n": int(moving.sum()), "actual_scans": positives, "predicted_scans": predicted,
                "true_positives": hits, "recall": hits / positives if positives else None,
                "precision": hits / predicted if predicted else None,
            }
    return output


def release_mask(xy, actor, heading, half_width_deg=60.0):
    """Visibility of the other players in the 50 m ego cone at a single instant."""
    delta = xy - xy[actor]
    distance = np.linalg.norm(delta, axis=-1)
    angle = np.arctan2(delta[:, 1], delta[:, 0])
    visible = (distance <= 50.0) & (angular_error_deg(angle, heading) <= half_width_deg)
    visible[actor] = False
    return visible


def jaccard(a, b):
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else np.nan


def pass_release_metrics(periods, events, forecasts, selected_mode):
    names = ("movement", "head", "torso", "head_wide", "measured_torso")
    scores = {name: [] for name in names}
    blocks, halves = [], []
    for ev in events:
        half, fi, actor = ev["period"], ev["fi"], ev["passer_idx"]
        pt, forecast = periods[half], forecasts[half]
        true_head = pt.head_az_10hz[actor, fi]
        if not np.isfinite(true_head):
            continue
        xy = pt.xy[:, fi]
        target = release_mask(xy, actor, true_head)
        blocks.append(fi // (TRACK_FPS * 60))
        halves.append(half)
        for name in names:
            width = 60.
            if name == "measured_torso":
                heading = pt.torso_az_10hz[actor, fi]
                if not np.isfinite(heading):
                    heading = forecast["movement"][actor, fi]
            elif name == "head_wide":
                heading = forecast["head"][actor, fi]
                width += 30. / (1. + forecast["head_kappa"][actor, fi])
            else:
                heading = forecast[name][actor, fi]
            value = jaccard(release_mask(xy, actor, heading, width), target)
            scores[name].append(value if np.isfinite(heading) else np.nan)
    scores = {name: np.asarray(values) for name, values in scores.items()}
    blocks, halves = np.asarray(blocks), np.asarray(halves)
    baseline = scores["movement"]
    results = {}
    for name, values in scores.items():
        ok = np.isfinite(values) & np.isfinite(baseline)
        if not ok.any():
            results[name] = {"n_paired": 0}
            continue
        base_mean = float(baseline[ok].mean())
        method_mean = float(values[ok].mean())
        results[name] = {
            "n_all_defined": int(np.isfinite(values).sum()),
            "n_paired": int(ok.sum()), "all_mean_jaccard": float(np.nanmean(values)),
            "paired_mean_jaccard": method_mean, "paired_movement_mean": base_mean,
            "jaccard_gain": paired_gain(values[ok], baseline[ok], blocks[ok], halves[ok]),
            "fraction_of_gap_to_perfect": (method_mean - base_mean) / (1 - base_mean) if base_mean < 1 else None,
        }
    return {"retained_passes": len(events), "pose_resolved_passes": len(blocks),
            "selected_mode": selected_mode, "methods": results}


def evaluate(match_id, selected_mode):
    if str(ROOT.parent) not in sys.path:
        sys.path.insert(0, str(ROOT.parent))
    io = importlib.import_module(f"{STUDY_NAME}.src.skillcorner_io")
    from scan_prior import load_model, predict_period

    for cache in (io.CACHE_DIR / "matches" / f"{match_id}.npz",
                  io.CACHE_DIR / "pose" / f"{match_id}_pose.npz"):
        if not cache.is_file():
            raise FileNotFoundError(cache)
    meta, periods = io.load_or_build_match_cache(match_id)
    model = load_model()
    # Score both periods before attaching pose labels for evaluation.
    forecasts = {p: predict_period(model, meta, pt) for p, pt in periods.items()}
    poses = io.load_or_build_pose_cache(match_id, meta, periods)
    events, _ = io.load_pass_events(match_id, meta, periods)
    return {"match_id": match_id, "bootstrap": {
        "resamples": RESAMPLES, "seed": 20261208, "unit_seconds": 60,
        "stratification": "within period of this single match"
    }, "angles": angle_metrics(periods, poses, forecasts),
        "pass_release": pass_release_metrics(periods, events, forecasts, selected_mode)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--match-id", required=True, type=int, choices=[1925299, 1996435])
    args = parser.parse_args()
    selected = None
    if args.match_id == 1996435:
        from freeze_run import verify_freeze
        verify_freeze()
        manifest = json.loads((ROOT / "freeze.json").read_text(encoding="utf-8-sig"))
        selected = manifest["selected_mode"]
        if selected not in ("head", "torso", "head_wide"):
            raise ValueError("Missing or invalid development-selected mode")
    if sys.platform == "win32":
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        if not kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x4000):
            raise ctypes.WinError()
    out = ROOT / "results" / f"geometry_{args.match_id}.json"
    out.parent.mkdir(exist_ok=True)
    lock = ROOT / "private" / "geometry.lock"
    with lock.open("x", encoding="utf-8") as stream:
        stream.write(str(os.getpid()))
    try:
        result = evaluate(args.match_id, selected)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(tmp, out)
        print(out, flush=True)
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
