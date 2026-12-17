"""Paired pass-risk comparisons across the registered outfield fixtures."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
ARMS = ("hybrid_ssl_rel_hgb", "cv_physics_hgb")
MODES = ("movement_causal", "head_wide")
SEED = 20261208
GAME_REPS = 20000
BLOCK_REPS = 2000


def interval(values):
    valid = np.asarray(values)
    valid = valid[np.isfinite(valid)]
    return np.quantile(valid, [.025, .975]).tolist() if len(valid) else None


def pair(base, learned):
    return {"movement": float(base), "learned": float(learned), "delta": float(learned - base)}


def outfield_rows(data):
    y = data["y"]
    n = len(y)
    if any(value.shape != (n,) for value in data.values()):
        raise ValueError("All score columns must be aligned one-dimensional pass arrays")
    if not np.isin(y, (0, 1)).all() or len(np.unique(data["event"])) != n:
        raise ValueError("Expected binary outcomes and distinct pass IDs within each fixture")
    if not np.isin(data["outfield"], (False, True)).all():
        raise ValueError("Invalid outfield filter")
    for arm in ARMS:
        for mode in MODES:
            score = data[f"{mode}__{arm}"]
            hit = data[f"{mode}__{arm}__choice_hit"]
            if not (np.isfinite(score) & (score >= 0) & (score <= 1)).all():
                raise ValueError("Pass risk must be a finite probability")
            if not np.isin(hit, (-1, 0, 1)).all():
                raise ValueError("Open lane hits must be binary or marked unavailable")
        a, b = [data[f"{mode}__{arm}__choice_hit"] for mode in MODES]
        if not np.array_equal(a >= 0, b >= 0):
            raise ValueError("Mismatched option menus between comparators")
    take = data["outfield"].astype(bool)
    return {key: val[take] for key, val in data.items()}


def block_counts(game, block, reps):
    """Draw occupied one-minute blocks separately inside each game, always pairing arms."""
    rng = np.random.default_rng(SEED)
    codes = np.empty(len(game), dtype=int)
    draws = []
    offset = 0
    for match_id in np.unique(game):
        mask = game == match_id
        levels, inverse = np.unique(block[mask], return_inverse=True)
        n = len(levels)
        codes[mask] = inverse + offset
        draws.append(rng.multinomial(n, np.full(n, 1.0 / n), size=reps))
        offset += n
    return codes, np.column_stack(draws)


def ap_weighted(y, score, block_idx, draws):
    """Average precision for each bootstrap draw, using exact tied-score thresholds."""
    order = np.argsort(-score, kind="stable")
    sorted_y = y[order]
    blocks = block_idx[order]
    ends = np.r_[np.flatnonzero(np.diff(score[order]) != 0), len(score) - 1]
    result = np.full(len(draws), np.nan)
    for start in range(0, len(draws), 32):
        ids = slice(start, start + 32)
        weights = draws[ids][:, blocks]
        total = np.cumsum(weights, axis=1)[:, ends]
        positives = np.cumsum(weights * sorted_y, axis=1)[:, ends]
        increments = np.diff(positives, prepend=0, axis=1)
        valid = (positives[:, -1] > 0) & (positives[:, -1] < total[:, -1])
        precision = np.divide(positives, total, where=total > 0,
                              out=np.zeros_like(positives, dtype=float))
        result[start + np.flatnonzero(valid)] = ((precision * increments).sum(axis=1)[valid] /
                                                 positives[valid, -1])
    return result


def weighted_means(values, codes, draws):
    keep = np.isfinite(values)
    n = np.bincount(codes[keep], minlength=draws.shape[1])
    sums = np.bincount(codes[keep], weights=values[keep], minlength=draws.shape[1])
    denom = draws @ n
    return np.divide(draws @ sums, denom, where=denom > 0,
                     out=np.full(len(denom), np.nan, dtype=float))


def summarize_passes(data, game, reps):
    y = data["y"].astype(int)
    codes, draws = block_counts(game, data["blocks"], reps)
    # Include the observed sample as the first draw with unit weight on every occupied block.
    draws = np.vstack((np.ones(draws.shape[1], dtype=np.int64), draws))
    result = {"passes": len(y), "incomplete": int(y.sum()), "blocks": draws.shape[1],
              "arms": {}}
    for arm in ARMS:
        a, b = [data[f"{mode}__{arm}"] for mode in MODES]
        first, second = [ap_weighted(y, score, codes, draws) for score in (a, b)]
        measurements = {}
        if np.isfinite(first[0]):
            measurements["ap"] = {**pair(first[0], second[0]),
                                  "ci95": interval(second[1:] - first[1:]),
                                  "valid_bootstrap": int(np.isfinite(first[1:]).sum())}
        else:
            measurements["ap"] = None
        for metric in ("brier", "nll"):
            if metric == "brier":
                one, two = (score - y for score in (a, b))
                one, two = one**2, two**2
            else:
                losses = [np.clip(np.where(y, score, 1.0 - score), 1e-15, 1.0) for score in (a, b)]
                one, two = [-np.log(p) for p in losses]
            measurements[metric] = {**pair(one.mean(), two.mean()),
                                    "ci95": interval(weighted_means(two - one, codes, draws[1:]))}
        h0, h1 = [data[f"{mode}__{arm}__choice_hit"] for mode in MODES]
        matched = h0 >= 0
        measures = {"matched": int(matched.sum()),
                    "movement_eligible": int(np.count_nonzero(data[f"{MODES[0]}__option_eligible"])),
                    "learned_eligible": int(np.count_nonzero(data[f"{MODES[1]}__option_eligible"]))}
        if np.any(matched):
            measures.update(pair(h0[matched].mean(), h1[matched].mean()))
            deltas = np.where(matched, h1.astype(float) - h0, np.nan)
            measures["ci95"] = interval(weighted_means(deltas, codes, draws[1:]))
        measurements["matched_option_accuracy"] = measures
        result["arms"][arm] = measurements
    return result


def equal_game(matches, ids, reps):
    out = {"game_ids": list(ids), "fixtures": len(ids), "arms": {}}
    for arm in ARMS:
        metrics = {}
        for metric in ("ap", "brier", "nll", "matched_option_accuracy"):
            eligible = [mid for mid in ids if matches[mid]["arms"][arm][metric]
                        and "delta" in matches[mid]["arms"][arm][metric]]
            if not eligible:
                metrics["macro_" + metric] = None
                continue
            rng = np.random.default_rng(SEED)
            rows = [matches[mid]["arms"][arm][metric] for mid in eligible]
            means = np.array([[v["movement"], v["learned"], v["delta"]] for v in rows]).mean(axis=0)
            diff = np.array([v["delta"] for v in rows])
            n = len(diff)
            draw_ids = rng.integers(n, size=(reps, n))
            summary = {**pair(means[0], means[1]), "delta": float(means[2]),
                       "ci95": interval(diff[draw_ids].mean(axis=1)) if n > 1 else None,
                       "evaluable_fixtures": n}
            if metric == "ap":
                summary.update(improved=int(sum(diff > 0)), tied=int(sum(diff == 0)),
                               worse=int(sum(diff < 0)), median=float(np.median(diff)),
                               range=[float(np.min(diff)), float(np.max(diff))],
                               leave_one_out={str(mid): float(np.delete(diff, i).mean())
                                              for i, mid in enumerate(eligible)} if n > 1 else {})
            metrics["macro_" + metric] = summary
        out["arms"][arm] = metrics
    return out


def analyze(records, block_reps=BLOCK_REPS, game_reps=GAME_REPS):
    """records maps match ID to raw aligned scorer columns; never fits on evaluation outcomes."""
    kept = {mid: outfield_rows(record) for mid, record in records.items()}
    empty = [mid for mid, data in kept.items() if not len(data["y"])]
    kept = {mid: data for mid, data in kept.items() if len(data["y"])}
    if not kept:
        raise ValueError("No eligible outfield passes across attempted fixtures")
    per_game = {}
    for mid, data in kept.items():
        game = np.full(len(data["y"]), mid)
        per_game[mid] = summarize_passes(data, game, block_reps)
    combined = {key: np.concatenate([v[key] for v in kept.values()]) for key in next(iter(kept.values()))}
    game = np.concatenate([np.full(len(v["y"]), mid) for mid, v in kept.items()])
    return {"primary_arm": ARMS[0], "population": "outfield only",
            "seed": SEED, "game_replicates": game_reps, "block_replicates": block_reps,
            "zero_outfield_passes": empty,
            "one_class_games": [mid for mid, v in per_game.items() if v["arms"][ARMS[0]]["ap"] is None],
            "by_match": {str(mid): stats for mid, stats in per_game.items()},
            "cross_game": equal_game(per_game, list(per_game), game_reps),
            "closed_sensitivity": equal_game(per_game, [mid for mid in per_game if mid != 1953632], game_reps),
            "micro": summarize_passes(combined, game, block_reps)}


def from_receipts():
    protocol = json.loads((ROOT / "protocol.json").read_text(encoding="utf8"))
    records, unavailable = {}, {}
    for mid in protocol["match_ids"]:
        receipt = json.loads((ROOT / "receipts" / f"{mid}.json").read_text(encoding="utf8"))
        if int(receipt["match_id"]) != mid:
            raise ValueError(f"Receipt fixture ID differs for {mid}")
        path = ROOT / "private" / "scores" / f"{mid}.npz"
        if receipt["status"] == "excluded":
            if path.exists() or not receipt.get("reason"):
                raise ValueError(f"Invalid exclusion receipt for {mid}")
            unavailable[mid] = {"status": receipt["status"], "reason": receipt.get("reason")}
            continue
        if receipt["status"] != "scored" or not receipt.get("scores_sha256"):
            raise ValueError(f"Unresolved fixture {mid}: {receipt['status']}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != receipt["scores_sha256"].lower():
            raise ValueError(f"Score digest differs for {mid}")
        with np.load(path, allow_pickle=False) as archive:
            records[mid] = dict(archive)
    report = analyze(records)
    report["registered_game_ids"] = protocol["match_ids"]
    report["unavailable"] = unavailable
    report["previous_external_match"] = protocol["previous_external_match"]
    path = ROOT / "summary.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    os.replace(temp, path)


if __name__ == "__main__":
    import ctypes
    from threadpoolctl import threadpool_limits
    if os.name == "nt":
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        if not kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x4000):
            raise ctypes.WinError(ctypes.get_last_error())
    with threadpool_limits(limits=2):
        from_receipts()
