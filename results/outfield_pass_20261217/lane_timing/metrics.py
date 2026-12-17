"""Paired tests of pass-lane verdicts against recorded incompletions."""
import math

import numpy as np


STATIC_THRESHOLD_M = 1.8
BOOTSTRAP_SEED = 20261211
BOOTSTRAP_DRAWS = 10_000
MEASURES = ("sensitivity", "specificity", "balanced_accuracy", "precision",
            "incomplete_rate_unflagged", "auroc", "average_precision")


def ratio(x, y):
    return float(x / y) if y else None


def difference(new, old):
    return None if new is None or old is None else float(new - old)


def ranking(y, scores):
    """Evaluate a score where smaller means a tighter or earlier defender arrival."""
    positives = int(y.sum())
    negatives = len(y) - positives
    if not positives:
        return None, None
    _, grouped = np.unique(scores, return_inverse=True)
    pos = np.bincount(grouped, weights=y)
    neg = np.bincount(grouped, weights=~y)
    cumulative_pos, cumulative_neg = np.cumsum(pos), np.cumsum(neg)
    precision = cumulative_pos / (cumulative_pos + cumulative_neg)
    # A same-score positive/negative pair gets half credit in AUROC.
    favorable_pairs = np.dot(pos, negatives - cumulative_neg + 0.5 * neg)
    return ratio(favorable_pairs, positives * negatives), float(np.dot(pos, precision) / positives)


def count_metrics(y, scores, threshold):
    flag = scores <= threshold
    tp = int((flag & y).sum())
    fp = int((flag & ~y).sum())
    fn = int((~flag & y).sum())
    tn = int((~flag & ~y).sum())
    sensitivity, specificity = ratio(tp, tp + fn), ratio(tn, tn + fp)
    balanced = (sensitivity + specificity) / 2 if sensitivity is not None and specificity is not None else None
    auc, ap = ranking(y, scores)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "flagged": tp + fp,
            "sensitivity": sensitivity, "specificity": specificity, "balanced_accuracy": balanced,
            "precision": ratio(tp, tp + fp), "incomplete_rate_unflagged": ratio(fn, fn + tn),
            "auroc": auc, "average_precision": ap}


def prepare(rows, margin_key, include_high):
    kept, high, missing = [], 0, 0
    for row in rows:
        if row["high_pass"] not in (False, True) or row["incomplete"] not in (False, True):
            raise ValueError("Missing or invalid pass outcome or high-pass flag")
        if row["high_pass"] and not include_high:
            high += 1
            continue
        values = (row["static_clearance_m"], row.get(margin_key))
        if any(v is None or not math.isfinite(v) for v in values):
            missing += 1
            continue
        kept.append(row)
    return kept, {"input": len(rows), "excluded_high": high, "excluded_missing_score": missing}


def summarize(rows, margin_key, threshold, include_high):
    kept, exclusions = prepare(rows, margin_key, include_high)
    y = np.array([r["incomplete"] for r in kept], dtype=bool)
    static = np.array([r["static_clearance_m"] for r in kept], dtype=float)
    timing = np.array([r[margin_key] for r in kept], dtype=float)
    old, new = count_metrics(y, static, STATIC_THRESHOLD_M), count_metrics(y, timing, threshold)
    old_flag, new_flag = static <= STATIC_THRESHOLD_M, timing <= threshold
    switches = {
        "completed_old_flag_to_no_flag": int((~y & old_flag & ~new_flag).sum()),
        "incomplete_old_flag_to_no_flag": int((y & old_flag & ~new_flag).sum()),
        "completed_old_no_flag_to_flag": int((~y & ~old_flag & new_flag).sum()),
        "incomplete_old_no_flag_to_flag": int((y & ~old_flag & new_flag).sum()),
    }
    return {**exclusions, "n": len(kept), "incomplete": int(y.sum()), "completed": int((~y).sum()),
            "static": old, "timing": new,
            "delta": {m: difference(new[m], old[m]) for m in MEASURES},
            "switches": switches}


def vector_rate(a, b):
    return np.divide(a, b, out=np.full(a.shape, np.nan, dtype=float), where=b != 0)


def weighted_metrics(kept, games, field, threshold, weights):
    """One column per fixture; repeated fixture weights preserve every paired pass."""
    y = np.array([r["incomplete"] for r in kept], dtype=bool)
    scores = np.array([r[field] for r in kept], dtype=float)
    game = np.array([games.index(int(r["match_id"])) for r in kept], dtype=int)
    flag = scores <= threshold
    tp, fp, fn, tn = [
        weights @ np.bincount(game[mask], minlength=len(games))
        for mask in (flag & y, flag & ~y, ~flag & y, ~flag & ~y)
    ]
    sensitivity, specificity = vector_rate(tp, tp + fn), vector_rate(tn, tn + fp)
    out = {"sensitivity": sensitivity, "specificity": specificity,
           "balanced_accuracy": (sensitivity + specificity) / 2, "precision": vector_rate(tp, tp + fp),
           "incomplete_rate_unflagged": vector_rate(fn, fn + tn)}
    levels, group = np.unique(scores, return_inverse=True)
    pos = np.zeros((len(games), len(levels)), dtype=float)
    neg = np.zeros_like(pos)
    np.add.at(pos, (game[y], group[y]), 1)
    np.add.at(neg, (game[~y], group[~y]), 1)
    auc, ap = [], []
    for start in range(0, len(weights), 128):
        block = weights[start:start + 128]
        p, n = block @ pos, block @ neg
        cp, cn = p.cumsum(axis=1), n.cumsum(axis=1)
        p_total, n_total = p.sum(axis=1), n.sum(axis=1)
        auc.append(vector_rate((p * (n_total[:, None] - cn + 0.5 * n)).sum(axis=1), p_total * n_total))
        precision = np.divide(cp, cp + cn, out=np.zeros_like(cp), where=cp + cn != 0)
        ap.append(vector_rate((p * precision).sum(axis=1), p_total))
    out.update(auroc=np.concatenate(auc), average_precision=np.concatenate(ap))
    return out


def cluster_bootstrap(rows, games, margin_key, threshold, include_high):
    kept, _ = prepare(rows, margin_key, include_high)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    samples = rng.multinomial(len(games), [1 / len(games)] * len(games), BOOTSTRAP_DRAWS)
    # Many samples select the same multiset of fixtures. Calculate each once.
    weights, inverse = np.unique(samples, axis=0, return_inverse=True)
    old = weighted_metrics(kept, games, "static_clearance_m", STATIC_THRESHOLD_M, weights)
    new = weighted_metrics(kept, games, margin_key, threshold, weights)
    intervals = {}
    for m in MEASURES:
        values = (new[m] - old[m])[inverse]
        valid = values[np.isfinite(values)]
        intervals[m] = {"interval": np.quantile(valid, [0.025, 0.975]).tolist() if len(valid) else None,
                        "defined_draws": len(valid)}
    return {"draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED, "fixtures": len(games),
            "delta_percentile_95": intervals}


def compare(rows, seven_ids, separate_id, margin_key="reach_margin_s", timing_threshold=0.0,
            timing_label="defender reach", include_high=False):
    """Compare non-high attempted passes on one shared complete-case denominator.

    Rows require match_id, event_id, high_pass, incomplete, static_clearance_m,
    and the selected timing field. A missing score excludes both rules. Scores
    are risk-ascending; values at or below the thresholds receive a warning.
    """
    rows = list(rows)
    games = list(map(int, seven_ids))
    separate_id = int(separate_id)
    if len(set(games)) != 7 or len(games) != 7 or separate_id in games:
        raise ValueError("Expected seven distinct fixtures plus a separate fixture")
    identities = {(int(r["match_id"]), r["event_id"]) for r in rows}
    if len(identities) != len(rows) or any(mid not in games + [separate_id] for mid, _ in identities):
        raise ValueError("Duplicated or unexpected event identity")
    seven = [r for r in rows if int(r["match_id"]) in games]
    groups = {str(mid): summarize([r for r in rows if int(r["match_id"]) == mid], margin_key,
                                  timing_threshold, include_high) for mid in games + [separate_id]}
    eighth = groups.pop(str(separate_id))
    pooled = summarize(seven, margin_key, timing_threshold, include_high)
    bootstrap = cluster_bootstrap(seven, games, margin_key, timing_threshold, include_high)
    ba = pooled["delta"]["balanced_accuracy"]
    interval = bootstrap["delta_percentile_95"]["balanced_accuracy"]["interval"]
    sensitivity = pooled["delta"]["sensitivity"]
    wins = sum(v["delta"]["balanced_accuracy"] is not None and v["delta"]["balanced_accuracy"] > 0
               for v in groups.values())
    secondary = eighth["delta"]["balanced_accuracy"]
    checks = {"pooled_ba_gain": ba is not None and ba > 0,
              "match_bootstrap_ba_lower_above_zero": interval is not None and interval[0] > 0,
              "at_least_five_of_seven_positive": wins >= 5,
              "separate_ba_gain": secondary is not None and secondary > 0,
              "pooled_sensitivity_loss_within_five_points": sensitivity is not None and sensitivity >= -0.05 - 1e-12}
    return {"timing_label": timing_label, "timing_field": margin_key, "timing_threshold": timing_threshold,
            "static_threshold_m": STATIC_THRESHOLD_M, "includes_high_passes": include_high,
            "pooled": pooled, "by_match": groups, "separate_match_id": separate_id, "separate": eighth,
            "bootstrap": bootstrap, "games_with_positive_ba_delta": wins,
            "gate": {"met": all(checks.values()), "checks": checks}}
