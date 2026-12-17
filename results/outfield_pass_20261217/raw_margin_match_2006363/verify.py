"""Independently reconstruct the separate fixture's menus, choices, grades and counts."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
FIXTURE = HERE.parent / "outfield_fresh_match_20261208T044550Z"
sys.path.insert(0, str(HERE.parent))
from raw_margin_external import verify as audit
from src.visibility_and_pose import point_to_segment_dist

np = audit.np
MID = 2006363


def reconstruct():
    file = HERE / "private" / f"{MID}.jsonl"
    rows = [json.loads(line) for line in file.read_text(encoding="utf8").splitlines()]
    raw = FIXTURE / "private/raw"
    cache_file, = (FIXTURE / "private/cache").glob(f"*/matches/{MID}.npz")
    meta, periods = audit.load_or_build_match_cache(MID, raw, cache_file.parents[1])
    events, _ = audit.load_pass_events(MID, meta, periods, raw_dir=raw)
    source = raw / f"matches/{MID}"
    roster = {p["id"]: p["player_role"] or {} for p in json.loads((source / f"{MID}_match.json").read_bytes())["players"]}
    with (source / f"{MID}_dynamic_events.csv").open(encoding="utf8") as stream:
        csv_events = {r["event_id"]: r for r in csv.DictReader(stream) if r["event_type"] == "player_possession"}
    feature_rows, archived_risks, menus = [], [], []
    maximum_distance_difference = 0.0
    for event, saved in zip(events, rows, strict=True):
        period = periods[event["period"]]
        fi, actor = event["fi"], event["passer_idx"]
        recorded = csv_events[saved["event_id"]]
        assert (event["event_id"], int(recorded["frame_end"]), int(recorded["period"]), int(recorded["player_id"])) == (
            saved["event_id"], saved["frame"], saved["period"], saved["passer_id"])
        assert meta.player_ids[actor] == saved["passer_id"]
        role = roster[saved["passer_id"]]
        outfield = role.get("position_group") in {"Central Defender", "Full Back", "Midfield", "Wide Attacker", "Center Forward"} and role.get("acronym") not in {None, "", "GK", "SUB"}
        assert outfield == (saved["role_group"] == "outfield")
        known_options = {}
        if event["candidate_options"]:
            snap = audit.snapshot(meta, period, actor, fi, mode="movement_causal")
            for opt in event["candidate_options"]:
                if snap["known_now"][opt["player_idx"]]:
                    known_options.setdefault(opt["player_idx"], opt["option_event_id"])
        assert len(known_options) == saved["n_options"]
        menu = {"event": saved["event_id"], "outfield": outfield, "projection": [], "tracking": []}
        menus.append(menu)
        if len(known_options) < 2:
            assert saved["chosen_index"] is None and saved["raw_margin_m"] is None
            continue
        enemy = meta.team_ids != event["team_id"]
        known = enemy & snap["known_now"]
        xy, vel, age = snap["last_xy"], snap["last_vel"], snap["age_s_now"]
        projected = np.clip(xy + vel * (age[:, None] + 0.8), [-54, -35], [54, 35])
        for (receiver, oid), stored in zip(known_options.items(), saved["options"], strict=True):
            assert (meta.player_ids[receiver], oid) == (stored["player_id"], stored["option_id"])
            cv = audit.clearance(projected[known], snap["ego_pos"], projected[receiver]) if known.any() else 25.0
            reference = audit.reference_clearance(period, fi, receiver, actor, enemy)
            # Use the benchmark's native coordinate precision for its exact tie convention.
            future = period.xy[:, fi + 8]
            defenders = future[enemy & np.isfinite(future).all(axis=1)]
            native = float(point_to_segment_dist(defenders, period.xy[actor, fi], future[receiver])[0].min())
            assert reference is not None and abs(reference - native) < 2e-5
            assert native == stored["clearance_true_m"] and (native <= 1.8) == stored["blocked"]
            assert abs(cv - stored["clearance_cv_m"]) < 2e-5
            maximum_distance_difference = max(maximum_distance_difference, abs(cv - stored["clearance_cv_m"]), abs(reference - native))
            feature_rows.append(audit._lane_kinematic_features(
                snap["ego_pos"], snap["ego_vel"], snap["ball_now"], snap["ball_vel"], snap["ball_known"],
                xy[receiver], vel[receiver], bool(snap["vis_now"][receiver]), float(age[receiver]),
                xy[known], vel[known], snap["vis_now"][known], age[known])[2])
            archived_risks.append(stored["risk"])
            menu["projection"].append(cv)
            menu["tracking"].append(native)
    model, temperature = audit.joblib.load(audit.FROZEN / "private/downstream/probes.joblib")["cv_physics_hgb"]
    probabilities = audit.apply_temperature(model.predict_proba(np.stack(feature_rows))[:, 1], temperature)
    np.testing.assert_allclose(probabilities, archived_risks, atol=1e-10, rtol=0)
    offset = 0
    for menu, saved in zip(menus, rows, strict=True):
        count = len(menu["projection"])
        if count:
            pick = int(np.argmin(probabilities[offset:offset + count]))
            assert pick == saved["chosen_index"] and saved["options"][pick]["player_id"] == saved["chosen_player_id"]
            offset += count
            other = max(v for j, v in enumerate(menu["projection"]) if j != pick)
            margin = menu["projection"][pick] - other
            assert abs(margin - saved["raw_margin_m"]) < 4e-5
            assert saved["blocked"] == (menu["tracking"][pick] <= 1.8)
            menu.update(pick=pick, margin=margin, stored_margin=saved["raw_margin_m"])
    assert offset == len(probabilities)
    return menus, len(probabilities), maximum_distance_difference


def summarize(menus, rules):
    cutoff = rules["original_margin_at_least_m"]
    raised = rules["raised_margin_at_least_m"]
    floor = rules["additional_projected_clearance_strictly_over_m"]
    eligible = [m for m in menus if m["projection"]]
    for m in eligible:
        # The independent floating-point implementation must give the same threshold decisions.
        assert (m["margin"] >= cutoff) == (m["stored_margin"] >= cutoff)
        assert (m["margin"] >= raised) == (m["stored_margin"] >= raised)
    original = [m for m in eligible if m["margin"] >= cutoff]
    kept = [m for m in original if m["projection"][m["pick"]] > floor]
    arms = {"original": original, "floor": kept, "raised_margin": [m for m in eligible if m["margin"] >= raised],
            "within_match_equal_count": sorted(eligible, key=lambda m: (-m["margin"], m["event"]))[:len(kept)]}
    out = {"releases": len(menus), "eligible": len(eligible)}
    for arm, selected in arms.items():
        counts = Counter()
        for m in selected:
            d = m["tracking"]
            picked = d[m["pick"]]
            counts["blocked"] += picked <= 1.8
            if picked < max(d):
                counts["another_clearest"] += 1
            elif d.count(picked) > 1:
                counts["tied_for_clearest"] += 1
            else:
                counts["strictly_clearest"] += 1
        out[arm] = {"issued": len(selected), **counts}
    out["original_withheld_blocked"] = sum(m["tracking"][m["pick"]] <= 1.8 for m in eligible if m["margin"] < cutoff)
    return out


def main():
    results = json.loads((HERE / "results.json").read_bytes())
    spec = json.loads((HERE / "protocol.json").read_bytes())
    menus, options, discrepancy = reconstruct()
    assert spec["rules"] == results["rules"]
    receipt = {"match_id": MID, "results_sha256": hashlib.sha256((HERE/"results.json").read_bytes()).hexdigest(),
               "verified_options": options, "max_distance_discrepancy_m": discrepancy}
    for key, group in (("all", menus), ("outfield", [m for m in menus if m["outfield"]])):
        checked = summarize(group, spec["rules"])
        archive = results[key]
        assert (checked["releases"], checked["eligible"]) == (archive["original"]["releases"], archive["original"]["eligible"])
        assert checked["original_withheld_blocked"] == archive["original"]["withheld_blocked"]
        for arm in ("original", "floor", "raised_margin", "within_match_equal_count"):
            n = checked[arm]
            assert (n["issued"], n["blocked"]) == (archive[arm]["issued"], archive[arm].get("issued_blocked", archive[arm].get("blocked")))
        assert all(checked["original"][k] == archive["original_rank"][k] for k in ("strictly_clearest", "tied_for_clearest", "another_clearest"))
        receipt[key] = checked
    (HERE / "verification.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf8")
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
