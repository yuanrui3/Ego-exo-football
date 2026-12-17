"""Sweep event alignment on the frozen pre-kick receiver ranker, on its one development match."""
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from unittest.mock import patch

sys.dont_write_bytecode = True
os.environ["OMP_NUM_THREADS"] = "2"
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1] / "football_tactical_llm_starter_v2"
PRIOR = REPO / "outputs/decision_first_visibility_20261102_133500"
MEMORY = REPO / "outputs/receiver_teammate_ssl_20261115T212605Z"
sys.path.insert(0, str(PRIOR))
import decision_experiment as di
import numpy as np
import torch

POLICY = "LEGACY_MOTION_120_NO_DROPOUT"
DEVELOPMENT = "132877"
SHIFTS = (-400, -200, -100, -40, 0, 40, 100, 200, 400)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def development_opportunities(br):
    # Use the original proxy builder and timing/identity resolver, restrict file discovery to this match.
    split = {"fit": [], "development": [DEVELOPMENT], "retrospective": []}
    actions = REPO / f"data/{DEVELOPMENT}_12_class_events.json"
    with patch("src.audit_pass_receivers.glob.glob", return_value=[str(actions)]):
        events = br.load_events(br.DATA)
    with patch.object(br, "protocol", return_value={**br.protocol(), "splits": split}), \
            patch.object(br, "load_events", return_value=events):
        return di.collect_locked_opportunities(br)


def summaries(logits, y, masks):
    p = torch.softmax(torch.from_numpy(np.where(masks, logits, -np.inf)), dim=1).numpy()
    metrics, _ = di.logits_metrics(logits, y, masks)
    predicted = np.argmax(p, axis=1)
    top = p.max(axis=1)
    correct = predicted == y
    ece = 0.
    for idx in range(10):
        selected = np.minimum((top * 10).astype(int), 9) == idx
        if selected.any():
            ece += selected.mean() * abs(top[selected].mean() - correct[selected].mean())
    truth = np.eye(p.shape[1])[y]
    metrics.update(multiclass_brier=float(np.mean(np.sum((p - truth)**2, axis=1))),
                   top_label_ece=float(ece))
    order = np.argsort(-p, axis=1)
    rank = np.argmax(order == y[:, None], axis=1) + 1
    contributions = np.column_stack([rank == 1, 1 / rank, -np.log(p[np.arange(len(y)), y])])
    return metrics, contributions


def paired_intervals(contributions, half, frame):
    unique, block = np.unique([f"{h}-{f // 1500}" for h, f in zip(half, frame, strict=True)],
                              return_inverse=True)
    counts = np.bincount(block)
    rng = np.random.default_rng(20261214)
    weights = np.zeros((2000, len(unique)), dtype=int)
    for h in np.unique(half):
        ix = np.flatnonzero(np.char.startswith(unique, f"{h}-"))
        weights[:, ix] = rng.multinomial(len(ix), np.full(len(ix), 1 / len(ix)), size=len(weights))
    result = {}
    for ms, x in contributions.items():
        delta = x - contributions[0]
        sums = np.zeros((len(unique), delta.shape[1]))
        np.add.at(sums, block, delta)
        samples = weights @ sums / (weights @ counts)[:, None]
        result[ms] = dict(zip(("top1", "mrr", "nll"), np.quantile(samples, [.025, .975], axis=0).T.tolist()))
    return result


def main():
    start = time.perf_counter()
    torch.set_num_threads(2)
    protocol = read(PRIOR / "protocol.lock.json")
    assert protocol["splits"]["development"] == [DEVELOPMENT] and di.SEEDS == (42, 137, 901)
    archived = read(MEMORY / "cohort_manifest.json")
    files = {REPO / p: v for p, v in archived["source_hashes"].items()
             if DEVELOPMENT in p or p.endswith(".py") or p.endswith("feature_arrays_local.npz")
             or p.endswith("protocol.lock.json")}
    files[MEMORY / "private_local/candidate_mapping.json"] = archived["candidate_mapping_sha256"]
    for path, expected in files.items():
        if digest(path) != expected:
            raise ValueError(f"Historical source differs: {path}")
    mapping = {e["event_hash"]: e for e in read(MEMORY / "private_local/candidate_mapping.json")}
    with np.load(PRIOR / "feature_arrays_local.npz", allow_pickle=False) as cache:
        dev = cache["split"] == "development"
        if set(cache["match"][dev]) != {DEVELOPMENT}:
            raise ValueError("Wrong match role")
        ids = cache["event_hash"][dev]
        y = cache["target"][dev]
        base_x = cache[f"x_{POLICY}"][0, dev]
        base_masks = cache[f"mask_{POLICY}"][0, dev]
        base_frames = cache["query_frame"][dev]
        halves = cache["half"][dev]
    br = di.load_receiver_runner()
    opportunities = development_opportunities(br)
    eligible = [r for r in opportunities if r["confidence"] == "HIGH" and r["receiver_id"]]
    assert len(opportunities) == 1076 and len(eligible) == 788
    rows = {key: {} for key in SHIFTS}
    realized = {key: Counter() for key in SHIFTS}
    native = Counter()
    native_all = Counter()
    id_to_row = {key: i for i, key in enumerate(ids)}
    for half in ("1st", "2nd"):
        source = br.SoccerTrackSource(REPO, DEVELOPMENT, half)
        for item in (r for r in eligible if r["half"] == half):
            event = item["event_hash"]
            if event not in id_to_row:
                for ms in SHIFTS:
                    ctx, _ = di.build_event_context(item, source.raw, (800-ms) / 1000.)
                    native_all[ms] += ctx is not None and ctx["target_index"] is not None
                continue
            i = id_to_row[event]
            rec = mapping[event]
            tokens = list(map(tuple, rec["tokens"]))
            action_ms = item["action_position_ms"]
            seen = {}
            for ms in SHIFTS:
                lead = (800-ms) / 1000.
                frame = di.anchor_frame(action_ms, lead)
                if frame * 40 > float(action_ms) - 400:
                    raise ValueError("Frame crosses the declared retrospective cutoff")
                realized[ms][int((frame - base_frames[i]) * 40)] += 1
                if frame not in seen:
                    ctx, _ = di.build_event_context(item, source.raw, lead)
                    available = ctx is not None and ctx["target_index"] is not None
                    result = None
                    if available:
                        at_frame = [entry["token"] for entry in ctx["teammates"]]
                        if set(at_frame) == set(tokens) and at_frame[ctx["target_index"]] == tokens[y[i]]:
                            by_token = {t["token"]: t for t in ctx["teammates"]}
                            ctx["teammates"] = [by_token[t] for t in tokens]
                            ctx["target_token"] = None   # the feature extractor only uses it in diagnostics
                            x, mask, _ = di.build_view_features(ctx, source.raw, POLICY, 42, None, None)
                            if not np.array_equal(mask, base_masks[i]):
                                raise ValueError("Native roster mask changed")
                            result = x
                    seen[frame] = available, result
                available, result = seen[frame]
                native[ms] += available
                native_all[ms] += available
                if result is not None:
                    rows[ms][i] = result
                if ms == 0 and (result is None or frame != base_frames[i] or
                                not np.allclose(result, base_x[i], rtol=0, atol=1e-6)):
                    raise ValueError(f"Zero-shift feature parity failed for {event}")
    common = np.array(sorted(set.intersection(*(set(r) for r in rows.values()))))
    if len(rows[0]) != len(ids):
        raise ValueError("Zero-shift coverage differs from archive")
    weights = {}
    scorers = {}
    for seed in di.SEEDS:
        path = PRIOR / f"local_ranker_{POLICY.lower()}_seed{seed}.pt"
        weights[seed] = digest(path)
        saved = torch.load(path, map_location="cpu", weights_only=False)
        assert saved["seed"] == seed and saved["policy"] == POLICY
        model = di.CandidateRanker()
        model.load_state_dict(saved["state_dict"])
        scorers[seed] = model.eval(), saved["normalizer"]
    metrics, contributions = {}, {}
    for ms, r in rows.items():
        xs = np.stack([r[i] for i in common])
        masks = base_masks[common]
        per_seed, scores = {}, []
        for seed, (model, norm) in scorers.items():
            normalized = di.normalize_features(xs, masks, norm)
            logits = di.predict_logits(model, normalized, masks, np.arange(len(xs)), torch.device("cpu"))
            per_seed[seed], per_row = summaries(logits, y[common], masks)
            scores.append(per_row)
        contributions[ms] = np.mean(scores, axis=0)
        values = {k: float(np.mean([v[k] for v in per_seed.values()])) for k in per_seed[42] if k != "n"}
        # Nearest causally remembered teammate, unseen teammate last, original order breaks ties.
        distance = np.where(xs[..., 9] > 0, xs[..., 2], 2)
        distance = np.where(masks, distance, np.inf)
        ranked = np.argsort(distance, axis=1, kind="stable")
        rank = np.argmax(ranked == y[common, None], axis=1) + 1
        metrics[ms] = dict(native_supported_all_788=int(native_all[ms]), native_supported_within_frozen_782=int(native[ms]),
                           fixed_menu_supported=len(r), common=len(common), realized_ms=dict(realized[ms]),
                           mean_across_seeds=values, by_seed=per_seed,
                           nearest_remembered=dict(top1=float(np.mean(rank == 1)), mrr=float(np.mean(1/rank))))
    output = dict(development_match=DEVELOPMENT, development_pass_opportunities=1076,
                  high_confidence_proxies=788, historical_supported=len(ids), seeds=di.SEEDS,
                  frozen_checkpoint_sha256=weights, runtime_seconds=time.perf_counter()-start,
                  metrics=metrics, common_event_order_sha256=digest_ids(ids[common]),
                  paired_within_game_60s_block_ci95=paired_intervals(contributions, halves[common], base_frames[common]))
    (HERE / "receiver_metrics.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")


def digest_ids(ids):
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


if __name__ == "__main__":
    main()
