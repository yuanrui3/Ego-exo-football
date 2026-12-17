"""Development-only causal timing sensitivity for the archived A-League lane and outcome scores."""
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1]
sys.path.insert(0, str(WORK / "raw_margin_external"))
from extract import (DEV, FROZEN, ORIGINAL, _lane_kinematic_features, apply_temperature,
                     candidate_indices, joblib, load_or_build_match_cache, load_pass_events,
                     np, predict_menu, sha, verify_freeze)
from snapshot import snapshot
from src.downstream_pipeline import evaluate_predictions
from itertools import product

REQUESTED = (-400, -200, -100, -40, 0, 40, 100, 200, 400)
FRAME = {ms: min(ms // 100, 0) for ms in REQUESTED}
CUTOFF = json.loads((WORK / "raw_margin_external/cutoff.json").read_bytes())["cutoff_m"]


def actual_target_features(meta, event, snap):
    j = event["target_idx"]
    known = snap["known_now"][j]
    xy = snap["last_xy"][j] if known else snap["ego_pos"] + np.array([12, 0], dtype=np.float32)
    velocity = snap["last_vel"][j] if known else np.zeros(2, dtype=np.float32)
    opp = (meta.team_ids != event["team_id"]) & snap["known_now"]
    return _lane_kinematic_features(
        snap["ego_pos"], snap["ego_vel"], snap["ball_now"], snap["ball_vel"], snap["ball_known"],
        xy, velocity, bool(snap["vis_now"][j]), float(snap["age_s_now"][j]) if known else 15.,
        snap["last_xy"][opp], snap["last_vel"][opp], snap["vis_now"][opp], snap["age_s_now"][opp])[2]


def replay(mid, model, temperature):
    reference = WORK / "raw_margin_external"
    receipt = json.loads((reference / f"receipts/{mid}.json").read_bytes())
    files = {reference / f"private/{mid}.jsonl": receipt["output_sha256"],
             ORIGINAL / f"private/cache/matches/{mid}.npz": receipt["cache_sha256"]}
    for name in (f"{mid}_dynamic_events.csv", f"{mid}_match.json"):
        files[ORIGINAL / f"private/raw/matches/{mid}/{name}"] = receipt["input_sha256"][name]
    for path, expected in files.items():
        if sha(path) != expected:
            raise ValueError(f"Changed archive {path}")
    meta, periods = load_or_build_match_cache(mid)
    events, _ = load_pass_events(mid, meta, periods)
    refs = [json.loads(line) for line in (reference / f"private/{mid}.jsonl").read_text().splitlines()]
    predictions = {}
    for lag in sorted(set(FRAME.values())):
        rows, features = [], []
        for event, ref in zip(events, refs, strict=True):
            if str(event["event_id"]) != ref["event_id"] or event["frame_end"] != ref["frame"]:
                raise ValueError("Release population changed")
            pt = periods[event["period"]]
            fi = event["fi"] + lag
            assert fi <= event["fi"] and pt.period == event["period"]
            row = dict(native=0, actual=None, menu=None)
            rows.append(row)
            if fi < 10 or not np.isfinite(pt.xy[event["passer_idx"], fi]).all():
                continue
            snap = snapshot(meta, pt, event["passer_idx"], fi, "movement_causal")
            row["actual"] = len(features)
            features.append(actual_target_features(meta, event, snap))
            options = candidate_indices(meta, event, snap)
            row["native"] = len(options)
            if not ref["options"]:
                continue
            by_id = {str(option["option_event_id"]): option for option in options}
            ids = [option["option_id"] for option in ref["options"]]
            if not all(key in by_id for key in ids):
                continue
            start = len(features)
            menu = predict_menu(meta, event, snap, [by_id[key] for key in ids], features)
            row["menu"] = (start, len(features), np.array([o["clearance_cv_m"] for o in menu]))
        risk = apply_temperature(model.predict_proba(np.asarray(features))[:, 1], temperature)
        for row, ref in zip(rows, refs, strict=True):
            if row["actual"] is not None:
                row["actual"] = float(risk[row["actual"]])
            if row["menu"] is None:
                continue
            start, end, clear = row["menu"]
            choice = int(np.argmin(risk[start:end]))
            simple = int(np.argmax(clear))
            if lag == 0 and (ref["chosen_index"] != choice or
                             max(abs(risk[start:end] - [o["risk"] for o in ref["options"]])) > 1e-7):
                raise ValueError(f"Archived lane-risk baseline failed for {mid} {ref['event_id']}")
            margin = clear[choice] - np.delete(clear, choice).max()
            row["menu"] = (choice, simple, bool(margin >= CUTOFF))
        if lag == 0:
            old = joblib.load(FROZEN / f"private/downstream/{mid}_movement_causal.joblib")
            if not np.array_equal(old["event"], [r["event_id"] for r in refs]) or not np.array_equal(
                    old["y"], [e["incomplete"] for e in events]):
                raise ValueError(f"Archived factual targets or order differ for {mid}")
            baseline = apply_temperature(model.predict_proba(old["cv"][:len(refs)])[:, 1], temperature)
            if not np.allclose(baseline, [r["actual"] for r in rows], atol=1e-7, rtol=0):
                raise ValueError(f"Factual pass probabilities differ at zero shift for {mid}")
        predictions[lag] = rows
    return events, refs, predictions


def score(events, refs, predictions):
    lags = sorted(predictions)
    common_menu = [i for i, r in enumerate(refs) if r["options"] and r["discordant"] is not None
                   and all(predictions[k][i]["menu"] is not None for k in lags)]
    common_actual = [i for i in range(len(events)) if all(predictions[k][i]["actual"] is not None for k in lags)]
    metrics = {}
    for lag in lags:
        rows = predictions[lag]
        discordant = [i for i in common_menu if refs[i]["discordant"]]
        def safe(i, arm):
            return not refs[i]["options"][rows[i]["menu"][arm]]["blocked"]
        issued = [i for i in common_menu if rows[i]["menu"][2]]
        outcome = evaluate_predictions(np.array([events[i]["incomplete"] for i in common_actual]),
                                       np.array([rows[i]["actual"] for i in common_actual]))
        metrics[lag * 100] = {
            "actual_target_incompletion": outcome, "releases": len(rows),
            "actual_target_scored_native": sum(r["actual"] is not None for r in rows),
            "release_eligible_menus": sum(bool(r["options"]) for r in refs),
            "native_eligible_menus": sum(r["native"] >= 2 for r in rows),
            "fixed_release_menus_supported": sum(r["menu"] is not None for r in rows),
            "common_graded_menus": len(common_menu), "discordant_menus": len(discordant),
            "safe_top1_probe": np.mean([safe(i, 0) for i in discordant]),
            "safe_top1_clearance_only": np.mean([safe(i, 1) for i in discordant]),
            "probe_pick_changed_from_release": np.mean([rows[i]["menu"][0] != predictions[0][i]["menu"][0]
                                                        for i in common_menu]),
            "frozen_margin_issued": len(issued), "frozen_margin_blocked": sum(not safe(i, 0) for i in issued),
        }
    return metrics


def main():
    started = time.perf_counter()
    verify_freeze()
    assert DEV == [1986691, 1996436, 2006229]
    model, temp = joblib.load(FROZEN / "private/downstream/probes.joblib")["cv_physics_hgb"]
    matches = [replay(mid, model, temp) for mid in DEV]
    by_match = {mid: score(*data) for mid, data in zip(DEV, matches, strict=True)}
    pooled = score(sum((v[0] for v in matches), []), sum((v[1] for v in matches), []),
                   {k: sum((v[2][k] for v in matches), []) for k in matches[0][2]})
    intervals = {}
    for lag in pooled:
        fields = {"safe_top1_probe": lambda m: m["safe_top1_probe"],
                  "safe_top1_clearance_only": lambda m: m["safe_top1_clearance_only"],
                  "incompletion_brier": lambda m: m["actual_target_incompletion"]["brier"],
                  "incompletion_ap": lambda m: m["actual_target_incompletion"]["ap"]}
        intervals[lag] = {}
        for name, get in fields.items():
            deltas = [get(by_match[mid][lag]) - get(by_match[mid][0]) for mid in DEV]
            values = [np.mean(sample) for sample in product(deltas, repeat=len(DEV))]
            intervals[lag][name] = dict(equal_game_mean=float(np.mean(deltas)),
                                        percentile95=np.quantile(values, [.025, .975]).tolist())
    results = dict(development=DEV, request_to_realized_ms={k: 100 * v for k, v in FRAME.items()},
                   cutoff_m=CUTOFF, runtime_seconds=time.perf_counter()-started, pooled=pooled,
                   by_match=by_match, equal_game_paired_bootstrap=intervals,
                   probe_sha256=sha(FROZEN / "private/downstream/probes.joblib"))
    (HERE / "lane_metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
