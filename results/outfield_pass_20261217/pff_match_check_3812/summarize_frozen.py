"""Compare four frozen predictions per pass and resample their differences together."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from outfield_remaining_20261208T045439Z.summarize import (
    ARMS, MODES, ap_weighted, interval, pair, weighted_means,
)

CUTOFFS = ("release", "early")
REPS = 2000
SEED = 20261209


def paired_draws(period, blocks, reps, seed):
    """Each half retains its observed count of occupied 60-second blocks."""
    rng = np.random.default_rng(seed)
    codes = np.empty(len(period), dtype=int)
    weights = []
    offset = 0
    for half in np.unique(period):
        take = period == half
        levels, inverse = np.unique(blocks[take], return_inverse=True)
        n = len(levels)
        codes[take] = offset + inverse
        weights.append(rng.multinomial(n, np.full(n, 1 / n), size=reps))
        offset += n
    draws = np.column_stack(weights)
    # Row zero evaluates the unresampled match.
    return codes, np.vstack((np.ones(offset, dtype=int), draws))


def validate(rows):
    y = rows["y"]
    if y.ndim != 1 or not len(y) or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected a nonempty vector of binary pass outcomes")
    required = ["event", "y", "period", "blocks", "open_play"]
    scores = [f"{cutoff}__{mode}__{arm}" for cutoff in CUTOFFS for mode in MODES for arm in ARMS]
    if any(rows[key].shape != y.shape for key in required + scores):
        raise ValueError("Pass IDs, labels and all frozen score columns must align")
    if len(np.unique(rows["event"])) != len(y):
        raise ValueError("Duplicate pass ID in the common cohort")
    if not np.isin(rows["period"], [1, 2]).all() or not np.isin(rows["open_play"], [False, True]).all():
        raise ValueError("Invalid period or open-play flag")
    for key in scores:
        p = rows[key]
        if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
            raise ValueError(f"Invalid pass risk in {key}")


def metric_draws(y, p, codes, draws):
    # Match the historical log-loss clipping convention at 0/1.
    observed_probability = np.clip(np.where(y == 1, p, 1.0 - p), 1e-15, 1)
    return {
        "ap": ap_weighted(y, p, codes, draws),
        "brier": weighted_means((p - y) ** 2, codes, draws),
        "log_loss": weighted_means(-np.log(observed_probability), codes, draws),
    }


def uncertainty(deltas):
    return {"ci95": interval(deltas[1:]),
            "valid_replicates": int(np.isfinite(deltas[1:]).sum())}


def cohort_summary(rows, selection, reps=REPS, seed=SEED):
    y = rows["y"][selection].astype(int)
    if not len(y):
        return {"passes": 0, "incomplete": 0, "blocks": 0, "arms": {}}
    halves, blocks = rows["period"][selection], rows["blocks"][selection]
    codes, draws = paired_draws(halves, blocks, reps, seed)
    report = {"passes": len(y), "incomplete": int(y.sum()), "blocks": draws.shape[1],
              "by_half": {}, "arms": {}}
    for half in np.unique(halves):
        take = halves == half
        report["by_half"][str(half)] = {
            "passes": int(take.sum()), "incomplete": int(y[take].sum()),
            "blocks": len(np.unique(blocks[take])),
        }
    for arm in ARMS:
        contrasts = {}
        arm_report = {}
        for cutoff in CUTOFFS:
            motion, head = (metric_draws(y, rows[f"{cutoff}__{mode}__{arm}"][selection], codes, draws)
                            for mode in MODES)
            arm_report[cutoff] = {}
            contrasts[cutoff] = {}
            for metric in motion:
                a, b = motion[metric], head[metric]
                delta = b - a
                contrasts[cutoff][metric] = delta
                arm_report[cutoff][metric] = (
                    {**pair(a[0], b[0]), **uncertainty(delta)} if np.isfinite(delta[0]) else None
                )
        changes = {}
        for metric in contrasts["early"]:
            change = contrasts["early"][metric] - contrasts["release"][metric]
            changes[metric] = (
                {"delta": float(change[0]), **uncertainty(change)}
                if np.isfinite(change[0]) else None
            )
        arm_report["early_minus_release_effect"] = changes
        report["arms"][arm] = arm_report
    return report


def analyze(rows, reps=REPS, seed=SEED):
    validate(rows)
    return {
        "primary_arm": ARMS[0], "positive_outcome": "incomplete",
        "seed": seed, "bootstrap_replicates": reps,
        "interval_method": "Paired percentile bootstrap of occupied 60-second blocks sampled within each half.",
        "delta_definition": "Head minus movement for each metric. Change in effect is early delta minus release delta.",
        "common_cohort": cohort_summary(rows, np.ones(len(rows["y"]), dtype=bool), reps, seed),
        "open_play": cohort_summary(rows, rows["open_play"].astype(bool), reps, seed),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=ROOT / "private/frozen_scores.npz")
    parser.add_argument("--output", type=Path, default=ROOT / "frozen_summary.json")
    args = parser.parse_args()
    with args.scores.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as scores:
            report = analyze(dict(scores))
    report["scores_sha256"] = digest
    if args.scores.resolve() == ROOT / "private/frozen_scores.npz":
        receipt_bytes = (ROOT / "frozen_score_receipt.json").read_bytes()
        receipt = json.loads(receipt_bytes)
        cohort = report["common_cohort"]
        if (digest, cohort["passes"], cohort["incomplete"]) != (
            receipt["scores_sha256"], receipt["retained"], receipt["incomplete"]
        ):
            raise ValueError("Paired score file or counts differ from the frozen scorer receipt")
        report["receipt_sha256"] = hashlib.sha256(receipt_bytes).hexdigest()
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=2):
        main()
