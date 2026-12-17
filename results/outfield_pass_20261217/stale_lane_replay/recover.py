"""Recover fixed option choices and their causal and reference lane geometry."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "2"
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
ORIGINAL = ROOT.parent / "ego_pose_pass_ssl_20261203T051528Z"
FROZEN = ROOT.parent / "ego_scan_prior_20261208T040349Z"
sys.path.insert(0, str(ORIGINAL))
sys.path.insert(0, str(FROZEN))

import joblib
import numpy as np
from freeze_run import verify_freeze
from src.downstream_pipeline import _lane_kinematic_features, apply_temperature
from src.skillcorner_io import load_or_build_match_cache, load_pass_events
from src.visibility_and_pose import build_causal_memory_snapshot, point_to_segment_dist


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def project(xy, velocity, ages):
    # The archive's CV projection clips extrapolated coordinates to these bounds.
    return np.clip(xy + velocity * (ages[:, None] + 0.8), [-54., -35.], [54., 35.])


def recover(mid, scorer, temperature):
    folder = FROZEN / "private" / "downstream"
    cached_file = folder / f"{mid}_movement_causal.joblib"
    if not (ORIGINAL / f"private/cache/matches/{mid}.npz").exists():
        raise FileNotFoundError("Expected read-only historical match cache")
    meta, periods = load_or_build_match_cache(mid)
    events, _ = load_pass_events(mid, meta, periods)
    by_event = {e["event_id"]: e for e in events}
    data = joblib.load(cached_file)
    assert list(data["event"]) == [e["event_id"] for e in events]
    start = len(data["y"])
    records, original_feature_rows = [], []
    discrepancies = []
    for i, saved_ids, saved_safe in data["menus"]:
        event_id = str(data["event"][i])
        e = by_event[event_id]
        pt, fi = periods[e["period"]], e["fi"]
        snap = build_causal_memory_snapshot(meta, pt, e["passer_idx"], fi, mode="movement_causal")
        opp = meta.team_ids != e["team_id"]
        known = np.flatnonzero(opp & snap["known_now"])
        ages = snap["age_s_now"][known]
        projected = project(snap["last_xy"][known], snap["last_vel"][known], ages)
        origin = snap["ego_pos"]
        # Full tracking only enters the archived menu's eligibility and evaluation labels.
        future = pt.xy[:,fi+8] * snap["attack_sign"]
        reference = future[opp & np.isfinite(future).all(axis=1)]
        opts, features = [], []
        for c in e["candidate_options"]:
            j = c["player_idx"]
            if not snap["known_now"][j] or not np.isfinite(future[j]).all():
                continue
            target_xy = snap["last_xy"][[j]]
            target_vel = snap["last_vel"][[j]]
            target_age = snap["age_s_now"][[j]]
            target = project(target_xy, target_vel, target_age)[0]
            distances, _ = point_to_segment_dist(projected, origin, target)
            truth = float(point_to_segment_dist(reference, origin, future[j])[0].min())
            nearest = int(np.argmin(distances)) if len(distances) else None
            features.append(_lane_kinematic_features(
                origin, snap["ego_vel"], snap["ball_now"], snap["ball_vel"], snap["ball_known"],
                target_xy[0], target_vel[0], bool(snap["vis_now"][j]), float(target_age[0]),
                snap["last_xy"][known], snap["last_vel"][known], snap["vis_now"][known], ages,
            )[2])
            opts.append(dict(option_id=str(c["option_event_id"]), player_id=int(meta.player_ids[j]),
                             clearance_cv_m=float(distances[nearest]) if nearest is not None else 25.,
                             clearance_true_m=truth, unblocked=bool(truth>1.8),
                             nearest_defender_age_s=float(ages[nearest]) if nearest is not None else 15.,
                             defender_distances_cv_m=distances.tolist(), defender_ages_s=ages.tolist()))
        if [o["option_id"] for o in opts] != list(saved_ids):
            raise ValueError(f"Menu identity mismatch: {mid} {event_id}")
        if [o["unblocked"] for o in opts] != list(saved_safe.astype(bool)):
            raise ValueError(f"Full-tracking labels do not match archive: {mid} {event_id}")
        original = np.asarray(features)
        discrepancies.append(float(np.max(np.abs(original-data["cv"][start:start+len(opts)]))))
        original_feature_rows.extend(features)
        start += len(opts)
        records.append(dict(match_id=mid,event_id=event_id,period=e["period"],frame=e["frame_end"],
                            block=e["block_60s"],options=opts))
    assert start == len(data["cv"])
    archived_risks = apply_temperature(scorer.predict_proba(data["cv"][len(data["y"]):])[:,1],temperature)
    original_risks = apply_temperature(scorer.predict_proba(np.asarray(original_feature_rows))[:,1],temperature)
    max_diff = float(np.max(np.abs(archived_risks-original_risks)))
    choice_parity = 0
    start = 0
    for row in records:
        opts = row["options"]
        end = start+len(opts)
        risks = archived_risks[start:end]
        pick = int(np.argmin(risks))
        row["chosen_index"] = pick
        choice_parity += int(pick == int(np.argmin(original_risks[start:end])))
        for opt,risk in zip(opts,risks,strict=True):
            opt["risk"] = float(risk)
        start = end
    stats = dict(passes=len(events),menus=len(records),option_rows=len(original_feature_rows),
                 hits=sum(row["options"][row["chosen_index"]]["unblocked"] for row in records),
                 cached_feature_sha256=sha(cached_file), max_abs_feature_difference=max(discrepancies),
                 max_abs_probability_difference=max_diff, identical_recommendations=choice_parity,
                 empty_defender_menus=sum(not row["options"][0]["defender_ages_s"] for row in records),
                 duplicate_recipient_menus=sum(len(set(o["player_id"] for o in r["options"]))!=len(r["options"]) for r in records))
    if choice_parity != len(records):
        raise ValueError(f"Recomputed choices differ: {stats}")
    return records,stats


def main():
    verify_freeze()
    mids=json.loads((ORIGINAL/"protocol.json").read_text())["cohort_split"]["sealed_test"]
    probes_path=FROZEN/"private/downstream/probes.joblib"
    scorer,temperature=joblib.load(probes_path)["cv_physics_hgb"]
    out,stats=[],{}
    for mid in mids:
        rows,stat=recover(mid,scorer,temperature)
        out.extend(rows)
        stats[str(mid)]=stat
        print(mid,stat,flush=True)
    if len(out)!=804 or sum(v["hits"] for v in stats.values())!=582:
        raise ValueError("Baseline does not reproduce historical safe-choice result")
    folder=ROOT/"private"
    folder.mkdir(exist_ok=True)
    tmp=folder/"options.jsonl.tmp"
    with tmp.open("w",encoding="utf8",newline="\n") as stream:
        for row in out:
            stream.write(json.dumps(row,allow_nan=False,separators=(",",":"))+"\n")
    dest=folder/"options.jsonl"
    os.replace(tmp,dest)
    receipt=dict(matches=stats,option_data_sha256=sha(dest),probe_sha256=sha(probes_path),temperature=temperature,
                 frozen_fit_manifest_sha256=sha(FROZEN/"freeze.json"),replay_script_sha256=sha(Path(__file__)))
    (ROOT/"recovery_receipt.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
