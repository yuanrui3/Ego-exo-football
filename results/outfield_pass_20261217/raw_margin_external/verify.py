"""Check causal menus, risks and geometric grades independently against tracking and archives."""
import argparse
import json
import os
from pathlib import Path
import sys

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "2"

import joblib
import numpy as np

HERE = Path(__file__).resolve().parent
ORIG = HERE.parent / "ego_pose_pass_ssl_20261203T051528Z"
FROZEN = HERE.parent / "ego_scan_prior_20261208T040349Z"
EXT = HERE.parent / "outfield_remaining_20261208T045439Z"
sys.path[:0] = [str(FROZEN), str(ORIG)]
from snapshot import snapshot
from src.downstream_pipeline import _lane_kinematic_features, apply_temperature
from src.skillcorner_io import load_or_build_match_cache, load_pass_events


def clearance(points, origin, end):
    direction = end.astype(float) - origin
    relative = points.astype(float) - origin
    fraction = np.clip((relative @ direction) / max(float(direction @ direction), 1e-8), 0, 1)
    return float(np.linalg.norm(relative - fraction[:, None] * direction, axis=1).min())


def reference_clearance(period, frame, receiver_idx, passer_idx, opposition):
    if frame + 8 >= period.n_frames:
        return None
    future = period.xy[:, frame + 8]
    defenders = future[opposition & np.isfinite(future).all(axis=1)]
    if not len(defenders) or not np.isfinite(future[receiver_idx]).all():
        return None
    return clearance(defenders, period.xy[passer_idx, frame], future[receiver_idx])


def verify_match(mid, model, temp, development):
    rows = [json.loads(line) for line in (HERE / f"private/{mid}.jsonl").read_text().splitlines()]
    raw = (ORIG if development else EXT) / "private/raw"
    cache = ORIG / "private/cache"
    if not development:
        cache_file, = (EXT / "private/cache").glob(f"*/matches/{mid}.npz")
        cache = cache_file.parents[1]
    if not (cache / f"matches/{mid}.npz").is_file():
        raise ValueError("Expected existing dense match cache")
    meta, periods = load_or_build_match_cache(mid, raw_dir=raw, cache_dir=cache)
    events, _ = load_pass_events(mid, meta, periods, raw_dir=raw)
    features, probabilities, legacy_hit, legacy_discordant = [], [], [], {}
    for e, row in zip(events, rows, strict=True):
        p, fi = periods[e["period"]], e["fi"]
        assert (e["event_id"], e["frame_end"]) == (row["event_id"], row["frame"])
        opts = {}
        if e["candidate_options"]:
            # Alternate implementation of the original visibility/memory function.
            s = snapshot(meta, p, e["passer_idx"], fi, mode="movement_causal")
            for c in e["candidate_options"]:
                j = c["player_idx"]
                if s["known_now"][j]:
                    opts.setdefault(j, c["option_event_id"])
        assert len(opts) == row["n_options"]
        gradable = []
        if len(opts) >= 2:
            opposition = meta.team_ids != e["team_id"]
            known = np.flatnonzero(s["known_now"] & opposition)
            xy, vel, age = s["last_xy"], s["last_vel"], s["age_s_now"]
            estimated = np.clip(xy + vel * (age[:, None] + 0.8), [-54, -35], [54, 35])
            for (j, oid), out in zip(opts.items(), row["options"], strict=True):
                assert (oid, meta.player_ids[j]) == (out["option_id"], out["player_id"])
                predicted = clearance(estimated[known], s["ego_pos"], estimated[j]) if len(known) else 25.0
                assert abs(predicted - out["clearance_cv_m"]) < 2e-5
                features.append(_lane_kinematic_features(
                    s["ego_pos"], s["ego_vel"], s["ball_now"], s["ball_vel"], s["ball_known"],
                    xy[j], vel[j], bool(s["vis_now"][j]), float(age[j]),
                    xy[known], vel[known], s["vis_now"][known], age[known],
                )[2])
                probabilities.append(out["risk"])
                ref = reference_clearance(p, fi, j, e["passer_idx"], opposition)
                if ref is None:
                    assert out["clearance_true_m"] is None and out["blocked"] is None
                else:
                    assert abs(ref - out["clearance_true_m"]) < 2e-5
                    assert bool(ref <= 1.8) == out["blocked"]
                    gradable.append(out)
            recommends = row["options"][row["chosen_index"]]
            assert recommends == min(row["options"], key=lambda o: o["risk"])
            assert row["chosen_player_id"] == recommends["player_id"]
            assert row["chosen_true_clearance_m"] == recommends["clearance_true_m"]
            other = max(o["clearance_cv_m"] for o in row["options"] if o is not recommends)
            assert recommends["clearance_cv_m"] - other == row["raw_margin_m"]
            assert row["blocked"] == recommends["blocked"]
            expected_mixed = None
            if len(gradable) == len(opts):
                expected_mixed = len({o["blocked"] for o in gradable}) == 2
            assert row["discordant"] is expected_mixed
        else:
            assert row["chosen_index"] is None and row["raw_margin_m"] is None
        if len({o["blocked"] for o in gradable}) == 2:
            legacy_discordant[row["event_id"]] = gradable
            legacy_hit.append(int(not min(gradable, key=lambda o: o["risk"])["blocked"]))
        else:
            legacy_hit.append(-1)
    independent = apply_temperature(model.predict_proba(np.stack(features))[:, 1], temp)
    np.testing.assert_allclose(independent, probabilities, atol=1e-10, rtol=0)
    if development:
        old = joblib.load(FROZEN / f"private/downstream/{mid}_movement_causal.joblib")
        assert len(old["menus"]) == len(legacy_discordant)
        for i, ids, safe in old["menus"]:
            options = legacy_discordant[str(old["event"][i])]
            assert list(ids) == [o["option_id"] for o in options]
            assert list(safe.astype(bool)) == [not o["blocked"] for o in options]
        matched = len(old["menus"])
    else:
        with np.load(EXT / f"private/scores/{mid}.npz", allow_pickle=False) as old:
            assert list(old["event"]) == [r["event_id"] for r in rows]
            assert list(old["outfield"]) == [r["role_group"] == "outfield" for r in rows]
            hits = np.asarray(legacy_hit)
            assert np.array_equal(old["movement_causal__option_eligible"], hits >= 0)
            prior_hits = old["movement_causal__cv_physics_hgb__choice_hit"]
            matched = int((prior_hits >= 0).sum())
            assert np.array_equal(prior_hits[prior_hits >= 0], hits[prior_hits >= 0])
    return {
        "match": mid, "pass_ids": len(rows), "eligible": sum(r["n_options"] >= 2 for r in rows),
        "verified_option_rows": len(probabilities), "legacy_discordant": len(legacy_discordant),
        "archived_menus_or_hits_checked": matched,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["development", "external"])
    args = parser.parse_args()
    dev = args.split == "development"
    if not dev and not (HERE / "cutoff.json").is_file():
        parser.error("Lock the development cutoff before verifying external matches.")
    protocol = json.loads((HERE / "protocol.json").read_text())
    mids = protocol["development_matches" if dev else "evaluation_matches"]
    model, temp = joblib.load(FROZEN / "private/downstream/probes.joblib")["cv_physics_hgb"]
    for mid in mids:
        print(json.dumps(verify_match(mid, model, temp, dev)), flush=True)
