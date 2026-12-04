"""Resumable, single-worker, CPU-only coordinator for 3D Pose & SSL Defender-Belief study."""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import numpy as np
import torch

torch.set_num_threads(2)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

from .skillcorner_io import (
    CACHE_DIR,
    RAW_DIR,
    ROOT,
    load_or_build_match_cache,
    load_or_build_pose_cache,
    load_pass_events,
    sha256_file,
)
from .visibility_and_pose import (
    HeadingMode,
    run_gate2_pose_visibility_audit,
)
from .ssl_models import (
    CausalBeliefSSLNet,
    extract_ssl_forecast_features,
    sample_ordinary_ssl_windows,
    train_ssl_model,
)
from .downstream_pipeline import (
    apply_temperature,
    concat_match_dicts,
    evaluate_predictions,
    extract_pass_rows_for_match,
    fit_select_hgb_probe,
    paired_block_bootstrap,
    score_option_groups,
)

PRIVATE_DIR = ROOT / "private"
RESULTS_DIR = ROOT / "results"
CKPT_DIR = PRIVATE_DIR / "checkpoints" / "ssl"
LOCK_PATH = PRIVATE_DIR / "coordinator.lock"
STATE_PATH = ROOT / "mission_state.json"
PROGRESS_PATH = PRIVATE_DIR / "progress.jsonl"
SEEDS = (11, 29, 47)
SSL_ARMS = (
    "ssl_relational_lane",
    "ssl_position_only",
    "ssl_shuffled_falsification",
    "random_encoder",
)


def set_below_normal_priority() -> str:
    if os.name == "nt":
        BELOW_NORMAL = 0x00004000
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        k32.SetPriorityClass.restype = ctypes.c_int
        handle = k32.GetCurrentProcess()
        ok = k32.SetPriorityClass(handle, BELOW_NORMAL)
        return "BelowNormal" if ok else "Normal_fallback"
    return "non_windows"


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        h = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not h:
            return False
        exit_code = ctypes.c_ulong()
        ok = ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(exit_code))
        ctypes.windll.kernel32.CloseHandle(h)
        return bool(ok and exit_code.value == 259)  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def acquire_lock() -> None:
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    if LOCK_PATH.is_file():
        try:
            info = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
            old_pid = int(info.get("pid", -1))
            if old_pid != os.getpid() and pid_alive(old_pid):
                raise RuntimeError(f"Another coordinator is actively running (PID {old_pid})")
        except json.JSONDecodeError:
            pass
    payload = {
        "pid": os.getpid(),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    tmp = LOCK_PATH.with_name(f"coordinator.lock.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, LOCK_PATH)


def release_lock() -> None:
    if LOCK_PATH.is_file():
        try:
            info = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
            if int(info.get("pid", -1)) == os.getpid():
                LOCK_PATH.unlink()
        except Exception:
            pass


def atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def log_progress(stage: str, message: str, **extra) -> None:
    PROGRESS_PATH.parent.mkdir(parents=True, exist_ok=True)
    rec = {
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pid": os.getpid(),
        "stage": stage,
        "message": message,
        **extra,
    }
    with PROGRESS_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, sort_keys=True) + "\n")
    print(f"[{rec['utc']}] [{stage}] {message}", flush=True)


def load_or_init_state(priority_label: str) -> dict:
    protocol_sha = sha256_file((ROOT / "protocol.json") if (ROOT / "protocol.json").is_file() else (Path(__file__).resolve().parents[2] / "results" / "pose_pass_ssl_20261203" / "protocol.json"))
    if STATE_PATH.is_file():
        st = json.loads(STATE_PATH.read_text(encoding="utf-8"))
        if st.get("protocol_sha256") != protocol_sha:
            raise RuntimeError("protocol.json SHA-256 changed; refusing mismatched resume")
        st["last_pid"] = os.getpid()
        st["priority"] = priority_label
        st["torch_num_threads"] = torch.get_num_threads()
        st["cuda_available"] = torch.cuda.is_available()
        atomic_json(STATE_PATH, st)
        return st
    st = {
        "study": "ego_pose_pass_ssl_20261203T051528Z",
        "protocol_sha256": protocol_sha,
        "status": "RUNNING",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "last_pid": os.getpid(),
        "priority": priority_label,
        "torch_num_threads": torch.get_num_threads(),
        "cuda_available": torch.cuda.is_available(),
        "completed_stages": [],
        "ssl_checkpoints": {},
    }
    atomic_json(STATE_PATH, st)
    return st


def mark_stage_done(state: dict, stage: str) -> None:
    if stage not in state["completed_stages"]:
        state["completed_stages"].append(stage)
    state["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    atomic_json(STATE_PATH, state)


def load_or_build_ssl_shard(match_id: int) -> dict[str, np.ndarray]:
    spath = CACHE_DIR / "ssl_windows" / f"{match_id}_ssl.npz"
    if spath.is_file():
        d = np.load(spath, allow_pickle=False)
        return {k: d[k] for k in d.files}
    meta, periods = load_or_build_match_cache(match_id)
    shard = sample_ordinary_ssl_windows(meta, periods, mode="movement_causal", stride_frames=20, actors_per_tick=3)
    spath.parent.mkdir(parents=True, exist_ok=True)
    tmp = spath.with_name(f"{spath.name}.tmp.{os.getpid()}.npz")
    np.savez_compressed(tmp, **shard)
    os.replace(tmp, spath)
    return shard


def concat_ssl_shards(shards: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    keys = shards[0].keys()
    return {k: np.concatenate([s[k] for s in shards], axis=0) for k in keys}


def load_or_train_ssl_unit(
    unit_name: str,
    train_data: dict[str, np.ndarray],
    val_data: dict[str, np.ndarray] | None,
    arm: str,
    seed: int,
    epochs: int,
    state: dict,
) -> tuple[CausalBeliefSSLNet, dict]:
    ckpt_path = CKPT_DIR / f"{unit_name}.pt"
    meta_path = CKPT_DIR / f"{unit_name}.json"
    if ckpt_path.is_file() and meta_path.is_file():
        rec = json.loads(meta_path.read_text(encoding="utf-8"))
        if sha256_file(ckpt_path) == rec.get("sha256"):
            model = CausalBeliefSSLNet()
            model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
            model.eval()
            return model, rec

    t0 = time.perf_counter()
    model, info = train_ssl_model(train_data, val_data, arm=arm, seed=seed, epochs=epochs, batch_size=256)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_pt = ckpt_path.with_name(f"{ckpt_path.name}.tmp.{os.getpid()}")
    torch.save(model.state_dict(), tmp_pt)
    os.replace(tmp_pt, ckpt_path)
    digest = sha256_file(ckpt_path)
    info["unit_name"] = unit_name
    info["sha256"] = digest
    info["wall_seconds"] = round(time.perf_counter() - t0, 2)
    atomic_json(meta_path, info)
    state["ssl_checkpoints"][unit_name] = {"sha256": digest, "updates": info["optimizer_updates"], "seconds": info["wall_seconds"]}
    atomic_json(STATE_PATH, state)
    return model, info


def evaluate_direct_ssl_geometry_on_shard(
    shard: dict[str, np.ndarray],
    models_rel: list[CausalBeliefSSLNet],
    models_pos: list[CausalBeliefSSLNet],
) -> dict:
    """Evaluate direct geometric opponent-position & 1.5m corridor-occupancy quality on ordinary windows."""
    seq = shard["seq"]
    targ_res = shard["opp_res_target"] * 10.0  # metres over CV [N, K_OPP, 3, 2]
    mask = shard["opp_res_mask"] > 0.5         # [N, K_OPP, 3]
    # Extract staleness age from last step of seq_feat: col = 12 + k*8 + 5 (stored as age_s / 5.0)
    ages_s = np.stack([seq[:, -1, 12 + k * 8 + 5] * 5.0 for k in range(6)], axis=1)  # [N, K_OPP]

    with torch.no_grad():
        s_t = torch.from_numpy(seq)
        q_t = torch.from_numpy(shard["tm_query"])
        rel_res_list, pos_res_list, occ_prob_list = [], [], []
        for m in models_rel:
            z, r_res, _, _ = m.encode_context(s_t)
            rel_res_list.append(r_res.cpu().numpy() * 10.0)
            l_out = m.query_lanes(z, q_t).cpu().numpy()
            occ_prob_list.append(1.0 / (1.0 + np.exp(-np.clip(l_out[..., 0:2], -15.0, 15.0))))
        for m in models_pos:
            _, p_res, _, _ = m.encode_context(s_t)
            pos_res_list.append(p_res.cpu().numpy() * 10.0)

    pred_rel = np.mean(rel_res_list, axis=0)   # [N, 6, 3, 2]
    pred_pos = np.mean(pos_res_list, axis=0)   # [N, 6, 3, 2]
    pred_occ = np.mean(occ_prob_list, axis=0)  # [N, 4, 2]

    # CV error = ||0 - targ_res||; SSL error = ||pred - targ_res||
    cv_err = np.linalg.norm(targ_res, axis=-1)
    rel_err = np.linalg.norm(pred_rel - targ_res, axis=-1)
    pos_err = np.linalg.norm(pred_pos - targ_res, axis=-1)

    horizons_out = {}
    for h_i, h_name in enumerate(("0.4s", "1.0s", "2.0s")):
        m_all = mask[:, :, h_i]
        m_vis = m_all & (ages_s == 0.0)
        m_stale = m_all & (ages_s > 0.0)
        horizons_out[h_name] = {
            "all_opponents": {
                "n": int(m_all.sum()),
                "cv_mae_m": float(cv_err[:, :, h_i][m_all].mean()),
                "ssl_pos_mae_m": float(pos_err[:, :, h_i][m_all].mean()),
                "ssl_rel_mae_m": float(rel_err[:, :, h_i][m_all].mean()),
            },
            "visible_age0": {
                "n": int(m_vis.sum()),
                "cv_mae_m": float(cv_err[:, :, h_i][m_vis].mean()),
                "ssl_pos_mae_m": float(pos_err[:, :, h_i][m_vis].mean()),
                "ssl_rel_mae_m": float(rel_err[:, :, h_i][m_vis].mean()),
            },
            "occluded_stale_age_gt0": {
                "n": int(m_stale.sum()),
                "cv_mae_m": float(cv_err[:, :, h_i][m_stale].mean()),
                "ssl_pos_mae_m": float(pos_err[:, :, h_i][m_stale].mean()),
                "ssl_rel_mae_m": float(rel_err[:, :, h_i][m_stale].mean()),
            },
        }

    # Direct 1.5m corridor occupancy AP on ordinary windows
    from sklearn.metrics import average_precision_score, brier_score_loss
    occ_out = {}
    for h_i, h_name in enumerate(("0.4s", "1.0s")):
        tm_m = shard["tm_mask"][:, :, h_i] > 0.5
        y_occ = shard["lane_occ_target"][:, :, h_i][tm_m].astype(np.int32)
        p_occ = pred_occ[:, :, h_i][tm_m]
        occ_out[h_name] = {
            "n_lanes": int(len(y_occ)),
            "prevalence": float(y_occ.mean()),
            "ssl_rel_ap": float(average_precision_score(y_occ, p_occ)),
            "ssl_rel_brier": float(brier_score_loss(y_occ, p_occ)),
        }

    return {"opponent_position_error_m": horizons_out, "corridor_occupancy_direct": occ_out}


def run_pilot_path(protocol: dict) -> dict:
    """Fast end-to-end smoke verification on fit match 1925299 before full multi-match training."""
    mid = 1925299
    meta, periods = load_or_build_match_cache(mid)
    pose_arr = load_or_build_pose_cache(mid, meta, periods)
    events, attr = load_pass_events(mid, meta, periods)
    shard = sample_ordinary_ssl_windows(meta, periods, stride_frames=120, actors_per_tick=2, seed=11)
    sub_shard = {k: v[:160] for k, v in shard.items()}
    m_rel, info_rel = train_ssl_model(sub_shard, sub_shard, arm="ssl_relational_lane", seed=11, epochs=2, batch_size=64)
    ds_sub = extract_pass_rows_for_match(meta, periods, events[:120], mode="head_causal_3d")
    f_ssl = extract_ssl_forecast_features(
        m_rel, ds_sub["seq"], ds_sub["query"], ds_sub["ego_pos"], ds_sub["targ_pos"], ds_sub["targ_vel"],
        ds_sub["opp_cv04"], ds_sub["opp_cv10"], ds_sub["opp_valid"], include_relational_head=True,
    )
    X = np.concatenate([ds_sub["x_cv"], f_ssl], axis=-1)
    clf, temp, _ = fit_select_hgb_probe(X[:80], ds_sub["y"][:80], X[80:], ds_sub["y"][80:], seed=11)
    probs = apply_temperature(clf.predict_proba(X[80:])[:, 1], temp)
    ev_metrics = evaluate_predictions(ds_sub["y"][80:], probs)
    return {
        "pilot_match": mid,
        "retained_passes_full_match": len(events),
        "attrition": attr,
        "pose_25hz_observations": int(len(pose_arr["obs_frame25"])),
        "pilot_ssl_windows": int(len(sub_shard["seq"])),
        "pilot_ssl_updates": info_rel["optimizer_updates"],
        "pilot_eval_metrics": ev_metrics,
        "cuda_available": torch.cuda.is_available(),
        "torch_threads": torch.get_num_threads(),
    }


def load_or_extract_pass_cache(match_id: int, mode: HeadingMode = "movement_causal", lead_frames: int = 0) -> dict:
    meta, periods = load_or_build_match_cache(match_id)
    if mode in ("head_causal_3d", "torso_causal_3d"):
        load_or_build_pose_cache(match_id, meta, periods)
    events, _ = load_pass_events(match_id, meta, periods)
    return extract_pass_rows_for_match(meta, periods, events, mode=mode, lead_frames=lead_frames)


def run_all(pilot_only: bool = False) -> None:
    priority_label = set_below_normal_priority()
    acquire_lock()
    try:
        protocol = json.loads(((ROOT / "protocol.json") if (ROOT / "protocol.json").is_file() else (Path(__file__).resolve().parents[2] / "results" / "pose_pass_ssl_20261203" / "protocol.json")).read_text(encoding="utf-8"))
        state = load_or_init_state(priority_label)
        fit_ids = [int(x) for x in protocol["cohort_split"]["fit"]]
        dev_ids = [int(x) for x in protocol["cohort_split"]["development"]]
        test_ids = [int(x) for x in protocol["cohort_split"]["sealed_test"]]
        all_ids = fit_ids + dev_ids + test_ids

        # Stage 0: Pilot
        if "pilot" not in state["completed_stages"]:
            log_progress("pilot", "Starting one-match data-to-report pilot on fit match 1925299")
            pilot_res = run_pilot_path(protocol)
            atomic_json(RESULTS_DIR / "pilot_receipt.json", pilot_res)
            mark_stage_done(state, "pilot")
            log_progress("pilot", "Pilot completed cleanly", retained_passes=pilot_res["retained_passes_full_match"])

        if pilot_only:
            return

        # Stage 1: Build caches & Gate 1 Data Audit across all 12 matches
        if "gate1_data_audit" not in state["completed_stages"]:
            log_progress("gate1_data_audit", "Building dense tracking/pose caches and running Gate 1 audit")
            gate1_matches = {}
            split_lookup = {
                **{m: "fit" for m in fit_ids},
                **{m: "development" for m in dev_ids},
                **{m: "sealed_test" for m in test_ids},
            }
            for mid in all_ids:
                meta, periods = load_or_build_match_cache(mid)
                has_pose = mid in (1925299, 1996435)
                pose_obs_cnt = 0
                if has_pose:
                    p_arr = load_or_build_pose_cache(mid, meta, periods)
                    pose_obs_cnt = int(len(p_arr["obs_frame25"]))
                events, attr = load_pass_events(mid, meta, periods)
                total_f = sum(pt.n_frames for pt in periods.values())
                ball_present = sum(int(np.isfinite(pt.ball_xyz[:, 0]).sum()) for pt in periods.values())
                ball_z_finite = sum(int(np.isfinite(pt.ball_xyz[:, 2]).sum()) for pt in periods.values())
                incomp = sum(ev["incomplete"] for ev in events)
                multi_opt = sum(len(ev["candidate_options"]) >= 2 for ev in events)
                gate1_matches[str(mid)] = {
                    "role": split_lookup[mid],
                    "frames_10hz": total_f,
                    "ball_live_frames": ball_present,
                    "ball_z_finite_on_live_fraction": float(ball_z_finite / max(1, ball_present)),
                    "has_3d_body_pose": has_pose,
                    "resolved_25hz_pose_player_frames": pose_obs_cnt,
                    "attrition": attr,
                    "retained_passes": len(events),
                    "incomplete_passes": incomp,
                    "incomplete_rate": float(incomp / max(1, len(events))),
                    "multi_option_passes": multi_opt,
                }
                log_progress("gate1_data_audit", f"Cached & audited match {mid} ({split_lookup[mid]})",
                             passes=len(events), incomplete=incomp)

            role_totals = {}
            for role_name, mids in (("fit", fit_ids), ("development", dev_ids), ("sealed_test", test_ids)):
                role_totals[role_name] = {
                    "matches": len(mids),
                    "retained_passes": sum(gate1_matches[str(m)]["retained_passes"] for m in mids),
                    "incomplete_passes": sum(gate1_matches[str(m)]["incomplete_passes"] for m in mids),
                    "multi_option_passes": sum(gate1_matches[str(m)]["multi_option_passes"] for m in mids),
                }
            atomic_json(RESULTS_DIR / "gate1_data_audit.json", {"matches": gate1_matches, "role_totals": role_totals})
            mark_stage_done(state, "gate1_data_audit")

        # Stage 2: Gate 2 Empirical 3D Head/Torso/Movement Visibility & Scanning Grounding
        if "gate2_pose_grounding" not in state["completed_stages"]:
            log_progress("gate2_pose_grounding", "Running 3D head vs torso vs movement visibility audit on 1925299 & 1996435")
            gate2_out = {}
            for role_tag, mid in (("fit_1925299", 1925299), ("sealed_holdout_1996435", 1996435)):
                meta, periods = load_or_build_match_cache(mid)
                pose_arr = load_or_build_pose_cache(mid, meta, periods)
                events, _ = load_pass_events(mid, meta, periods)
                gate2_out[role_tag] = run_gate2_pose_visibility_audit(mid, meta, periods, pose_arr, events)
                log_progress(
                    "gate2_pose_grounding",
                    f"Completed Gate 2 audit for {role_tag}",
                    obs=gate2_out[role_tag]["resolved_25hz_pose_observations"],
                    false_vis_rate=round(gate2_out[role_tag]["pass_release_fov_comparison"]["movement_false_visible_corridor_defender_rate"], 4),
                )
            atomic_json(RESULTS_DIR / "gate2_pose_visibility_grounding.json", gate2_out)
            mark_stage_done(state, "gate2_pose_grounding")

        # Stage 3: Build ordinary annotation-blind SSL windows for fit + dev + test (test used strictly for direct geometry evaluation)
        if "ssl_windows" not in state["completed_stages"]:
            log_progress("ssl_windows", "Sampling annotation-blind ordinary 6.0s causal SSL windows")
            window_counts = {}
            for mid in all_ids:
                sh = load_or_build_ssl_shard(mid)
                window_counts[str(mid)] = int(len(sh["seq"]))
                log_progress("ssl_windows", f"Built SSL shard for match {mid}", windows=window_counts[str(mid)])
            atomic_json(RESULTS_DIR / "ssl_window_manifest.json", {
                "per_match_windows": window_counts,
                "fit_total_windows": sum(window_counts[str(m)] for m in fit_ids),
                "dev_total_windows": sum(window_counts[str(m)] for m in dev_ids),
                "test_total_windows": sum(window_counts[str(m)] for m in test_ids),
            })
            mark_stage_done(state, "ssl_windows")

        # Stage 4: Train matched 3-seed SSL models (full-fit + 6-fold leave-one-fit-match-out for leak-free HGB cross-fitting)
        fit_shards = {m: load_or_build_ssl_shard(m) for m in fit_ids}
        dev_ssl = concat_ssl_shards([load_or_build_ssl_shard(m) for m in dev_ids])
        full_fit_ssl = concat_ssl_shards([fit_shards[m] for m in fit_ids])

        full_models: dict[tuple[str, int], CausalBeliefSSLNet] = {}
        fold_models: dict[tuple[str, int, int], CausalBeliefSSLNet] = {}

        log_progress("ssl_training", "Training/verifying full-fit and 6-fold match-excluded SSL models")
        ssl_training_summary = {"full_fit": {}, "crossfit_folds": {}}
        for arm in SSL_ARMS:
            for seed in SEEDS:
                uname = f"full_{arm}_s{seed}"
                model, info = load_or_train_ssl_unit(uname, full_fit_ssl, dev_ssl, arm=arm, seed=seed, epochs=16, state=state)
                full_models[(arm, seed)] = model
                ssl_training_summary["full_fit"][uname] = {
                    "updates": info["optimizer_updates"],
                    "best_epoch": info.get("best_epoch"),
                    "best_val_loss": info.get("best_val_loss"),
                    "sha256": info["sha256"],
                }
            log_progress("ssl_training", f"Full-fit 3-seed models ready for {arm}")

        for fold_idx, held_fit_mid in enumerate(fit_ids):
            sub_train = concat_ssl_shards([fit_shards[m] for m in fit_ids if m != held_fit_mid])
            sub_val = fit_shards[held_fit_mid]
            for arm in SSL_ARMS:
                for seed in SEEDS:
                    uname = f"fold{fold_idx}_{held_fit_mid}_{arm}_s{seed}"
                    model, info = load_or_train_ssl_unit(uname, sub_train, sub_val, arm=arm, seed=seed, epochs=12, state=state)
                    fold_models[(arm, seed, held_fit_mid)] = model
                    ssl_training_summary["crossfit_folds"][uname] = {
                        "held_fit_match": held_fit_mid,
                        "updates": info["optimizer_updates"],
                        "sha256": info["sha256"],
                    }
            log_progress("ssl_training", f"Completed leave-one-fit-match-out SSL fold {fold_idx + 1}/6 (excluded {held_fit_mid})")

        atomic_json(RESULTS_DIR / "ssl_training_summary.json", ssl_training_summary)
        mark_stage_done(state, "ssl_training")

        # Stage 5: Downstream Probe Selection on Dev -> Freeze -> Sealed External Test + Follow-ups
        if "downstream_and_followups" not in state["completed_stages"]:
            log_progress("downstream", "Extracting causal pass rows for fit and development matches")
            fit_ds_by_m = {m: load_or_extract_pass_cache(m, mode="movement_causal", lead_frames=0) for m in fit_ids}
            dev_ds_by_m = {m: load_or_extract_pass_cache(m, mode="movement_causal", lead_frames=0) for m in dev_ids}
            fit_ds = concat_match_dicts([fit_ds_by_m[m] for m in fit_ids])
            dev_ds = concat_match_dicts([dev_ds_by_m[m] for m in dev_ids])

            def _oof_ssl_fit(arm: str, seed: int, include_rel: bool) -> np.ndarray:
                parts = []
                for m in fit_ids:
                    d = fit_ds_by_m[m]
                    mdl = fold_models[(arm, seed, m)]
                    parts.append(extract_ssl_forecast_features(
                        mdl, d["seq"], d["query"], d["ego_pos"], d["targ_pos"], d["targ_vel"],
                        d["opp_cv04"], d["opp_cv10"], d["opp_valid"], include_relational_head=include_rel,
                    ))
                return np.concatenate(parts, axis=0)

            def _full_ssl_eval(ds: dict, arm: str, seed: int, include_rel: bool) -> np.ndarray:
                mdl = full_models[(arm, seed)]
                return extract_ssl_forecast_features(
                    mdl, ds["seq"], ds["query"], ds["ego_pos"], ds["targ_pos"], ds["targ_vel"],
                    ds["opp_cv04"], ds["opp_cv10"], ds["opp_valid"], include_relational_head=include_rel,
                )

            # Fit & select baseline kinematic HGB probes strictly on Fit -> Dev
            probes: dict[str, tuple] = {}
            freeze_records: dict[str, dict] = {}

            for b_name, feat_key in (
                ("visible_only_hgb", "x_vis"),
                ("last_seen_physics_hgb", "x_ls"),
                ("cv_physics_hgb", "x_cv"),
                ("privileged_full_tracking_diag", "x_priv"),
            ):
                clf, temp, sel_meta = fit_select_hgb_probe(fit_ds[feat_key], fit_ds["y"], dev_ds[feat_key], dev_ds["y"])
                probes[b_name] = (clf, temp, feat_key)
                freeze_records[b_name] = sel_meta

            # Fit & select per-seed and 3-seed ensemble hybrid SSL probes strictly using OOF fit features -> Dev
            hybrid_specs = [
                ("hybrid_random_hgb", "random_encoder", True),
                ("hybrid_ssl_pos_hgb", "ssl_position_only", False),
                ("hybrid_ssl_shuffled_hgb", "ssl_shuffled_falsification", True),
                ("hybrid_ssl_rel_hgb", "ssl_relational_lane", True),
            ]
            hybrid_seed_probes: dict[tuple[str, int], tuple] = {}
            hybrid_ens_probes: dict[str, tuple] = {}

            for h_name, ssl_arm, inc_rel in hybrid_specs:
                oof_seeds = []
                dev_seeds = []
                freeze_records[h_name] = {"per_seed": {}}
                for seed in SEEDS:
                    f_oof = _oof_ssl_fit(ssl_arm, seed, inc_rel)
                    f_dev = _full_ssl_eval(dev_ds, ssl_arm, seed, inc_rel)
                    oof_seeds.append(f_oof)
                    dev_seeds.append(f_dev)
                    X_f = np.concatenate([fit_ds["x_cv"], f_oof], axis=-1)
                    X_d = np.concatenate([dev_ds["x_cv"], f_dev], axis=-1)
                    clf_s, temp_s, sel_s = fit_select_hgb_probe(X_f, fit_ds["y"], X_d, dev_ds["y"], seed=seed)
                    hybrid_seed_probes[(h_name, seed)] = (clf_s, temp_s, ssl_arm, inc_rel)
                    freeze_records[h_name]["per_seed"][str(seed)] = sel_s

                # 3-seed averaged forecast features -> single ensemble probe
                f_oof_mean = np.mean(oof_seeds, axis=0)
                f_dev_mean = np.mean(dev_seeds, axis=0)
                X_f_ens = np.concatenate([fit_ds["x_cv"], f_oof_mean], axis=-1)
                X_d_ens = np.concatenate([dev_ds["x_cv"], f_dev_mean], axis=-1)
                clf_e, temp_e, sel_e = fit_select_hgb_probe(X_f_ens, fit_ds["y"], X_d_ens, dev_ds["y"], seed=20261203)
                hybrid_ens_probes[h_name] = (clf_e, temp_e, ssl_arm, inc_rel)
                freeze_records[h_name]["ensemble_3seed"] = sel_e

            # WRITE FREEZE MANIFEST BEFORE TOUCHING OR SCORING SEALED EXTERNAL TEST MATCHES!
            freeze_payload = {
                "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "protocol_sha256": state["protocol_sha256"],
                "fit_matches": fit_ids,
                "development_matches": dev_ids,
                "sealed_test_matches_unscored_at_freeze": test_ids,
                "selected_probes_and_temperatures": freeze_records,
                "full_ssl_checkpoint_sha256": {
                    f"{arm}_s{s}": state["ssl_checkpoints"][f"full_{arm}_s{s}"]["sha256"]
                    for arm in SSL_ARMS for s in SEEDS
                },
            }
            atomic_json(RESULTS_DIR / "freeze_manifest.json", freeze_payload)
            log_progress("downstream", "Wrote freeze_manifest.json; now extracting & scoring sealed external test matches ONCE")

            # Score Dev and Sealed Test
            test_ds_by_m = {m: load_or_extract_pass_cache(m, mode="movement_causal", lead_frames=0) for m in test_ids}
            test_ds = concat_match_dicts([test_ds_by_m[m] for m in test_ids])

            def _predict_all_arms(ds: dict) -> tuple[dict[str, np.ndarray], dict[str, dict[int, np.ndarray]]]:
                preds: dict[str, np.ndarray] = {}
                seed_preds: dict[str, dict[int, np.ndarray]] = {}
                for b_name, (clf, temp, fkey) in probes.items():
                    preds[b_name] = apply_temperature(clf.predict_proba(ds[fkey])[:, 1], temp)
                for h_name, ssl_arm, inc_rel in hybrid_specs:
                    seed_preds[h_name] = {}
                    s_feats = []
                    for seed in SEEDS:
                        f_s = _full_ssl_eval(ds, ssl_arm, seed, inc_rel)
                        s_feats.append(f_s)
                        clf_s, temp_s, _, _ = hybrid_seed_probes[(h_name, seed)]
                        X_s = np.concatenate([ds["x_cv"], f_s], axis=-1)
                        seed_preds[h_name][seed] = apply_temperature(clf_s.predict_proba(X_s)[:, 1], temp_s)
                    clf_e, temp_e, _, _ = hybrid_ens_probes[h_name]
                    X_e = np.concatenate([ds["x_cv"], np.mean(s_feats, axis=0)], axis=-1)
                    preds[h_name] = apply_temperature(clf_e.predict_proba(X_e)[:, 1], temp_e)
                return preds, seed_preds

            dev_preds, dev_seed_preds = _predict_all_arms(dev_ds)
            test_preds, test_seed_preds = _predict_all_arms(test_ds)

            def _summarize_split(ds: dict, preds: dict[str, np.ndarray], seed_preds: dict[str, dict[int, np.ndarray]], match_list: list[int]) -> dict:
                y = ds["y"]
                hid = ds["hidden_threat"]
                vis = ~hid
                arms_summary = {}
                for arm_name, p_arr in preds.items():
                    arms_summary[arm_name] = {
                        "all_passes": evaluate_predictions(y, p_arr),
                        "hidden_threat_stratum": evaluate_predictions(y[hid], p_arr[hid]),
                        "visible_threat_stratum": evaluate_predictions(y[vis], p_arr[vis]),
                        "per_match": {
                            str(m): evaluate_predictions(y[ds["match_ids"] == m], p_arr[ds["match_ids"] == m])
                            for m in match_list
                        },
                    }
                per_seed_summary = {}
                for h_name, smap in seed_preds.items():
                    per_seed_summary[h_name] = {}
                    for seed, sp_arr in smap.items():
                        per_seed_summary[h_name][str(seed)] = {
                            "all_passes": evaluate_predictions(y, sp_arr),
                            "hidden_threat_stratum": evaluate_predictions(y[hid], sp_arr[hid]),
                        }
                contrasts = {
                    "all_passes": {
                        "hybrid_ssl_rel_minus_cv_physics": paired_block_bootstrap(y, preds["hybrid_ssl_rel_hgb"], preds["cv_physics_hgb"], ds["blocks"]),
                        "hybrid_ssl_rel_minus_ssl_pos": paired_block_bootstrap(y, preds["hybrid_ssl_rel_hgb"], preds["hybrid_ssl_pos_hgb"], ds["blocks"]),
                        "hybrid_ssl_rel_minus_shuffled": paired_block_bootstrap(y, preds["hybrid_ssl_rel_hgb"], preds["hybrid_ssl_shuffled_hgb"], ds["blocks"]),
                        "hybrid_ssl_rel_minus_random": paired_block_bootstrap(y, preds["hybrid_ssl_rel_hgb"], preds["hybrid_random_hgb"], ds["blocks"]),
                        "cv_physics_minus_visible_only": paired_block_bootstrap(y, preds["cv_physics_hgb"], preds["visible_only_hgb"], ds["blocks"]),
                        "last_seen_minus_visible_only": paired_block_bootstrap(y, preds["last_seen_physics_hgb"], preds["visible_only_hgb"], ds["blocks"]),
                    },
                    "hidden_threat_stratum": {
                        "hybrid_ssl_rel_minus_cv_physics": paired_block_bootstrap(y[hid], preds["hybrid_ssl_rel_hgb"][hid], preds["cv_physics_hgb"][hid], ds["blocks"][hid]),
                        "hybrid_ssl_rel_minus_ssl_pos": paired_block_bootstrap(y[hid], preds["hybrid_ssl_rel_hgb"][hid], preds["hybrid_ssl_pos_hgb"][hid], ds["blocks"][hid]),
                        "hybrid_ssl_rel_minus_shuffled": paired_block_bootstrap(y[hid], preds["hybrid_ssl_rel_hgb"][hid], preds["hybrid_ssl_shuffled_hgb"][hid], ds["blocks"][hid]),
                        "cv_physics_minus_visible_only": paired_block_bootstrap(y[hid], preds["cv_physics_hgb"][hid], preds["visible_only_hgb"][hid], ds["blocks"][hid]),
                    },
                }
                return {
                    "n_total": int(len(y)),
                    "n_hidden_threat": int(hid.sum()),
                    "hidden_threat_fraction": float(hid.mean()),
                    "arms": arms_summary,
                    "per_seed": per_seed_summary,
                    "paired_block_contrasts": contrasts,
                }

            dev_eval = _summarize_split(dev_ds, dev_preds, dev_seed_preds, dev_ids)
            test_eval = _summarize_split(test_ds, test_preds, test_seed_preds, test_ids)

            # Direct geometric SSL quality on sealed_test ordinary windows
            test_ssl_shard = concat_ssl_shards([load_or_build_ssl_shard(m) for m in test_ids])
            direct_ssl_geom = evaluate_direct_ssl_geometry_on_shard(
                test_ssl_shard,
                [full_models[("ssl_relational_lane", s)] for s in SEEDS],
                [full_models[("ssl_position_only", s)] for s in SEEDS],
            )

            # Secondary Endpoint: Simultaneous Multi-Option Safe-Choice Ranking on Sealed Test
            opt_hits = {}
            opt_blocks = None
            for label, arm_t, p_tuple, m_list, inc_r in [
                ("visible_only_hgb", "visible_only", probes["visible_only_hgb"], None, False),
                ("last_seen_physics_hgb", "last_seen", probes["last_seen_physics_hgb"], None, False),
                ("cv_physics_hgb", "cv_physics", probes["cv_physics_hgb"], None, False),
                ("hybrid_ssl_pos_hgb", "ssl_hybrid", hybrid_ens_probes["hybrid_ssl_pos_hgb"], [full_models[("ssl_position_only", s)] for s in SEEDS], False),
                ("hybrid_ssl_rel_hgb", "ssl_hybrid", hybrid_ens_probes["hybrid_ssl_rel_hgb"], [full_models[("ssl_relational_lane", s)] for s in SEEDS], True),
            ]:
                hits, blks = score_option_groups(test_ds, p_tuple[0], p_tuple[1], arm_t, ssl_models=m_list, include_rel=inc_r)
                opt_hits[label] = hits
                opt_blocks = blks

            # Paired block bootstrap on option top-1 accuracy
            def _opt_boot(ha: np.ndarray, hb: np.ndarray, blks: np.ndarray) -> dict:
                ub, inv = np.unique(blks, return_inverse=True)
                b_idx = [np.flatnonzero(inv == i) for i in range(len(ub))]
                rng = np.random.default_rng(20261203)
                diffs = []
                for _ in range(2000):
                    samp = rng.integers(0, len(ub), size=len(ub))
                    ix = np.concatenate([b_idx[j] for j in samp])
                    diffs.append(float(np.mean(ha[ix]) - np.mean(hb[ix])))
                return {
                    "diff": float(np.mean(ha) - np.mean(hb)),
                    "ci95": [float(q) for q in np.quantile(diffs, [0.025, 0.975])],
                }

            option_ranking_eval = {
                "n_discordant_multi_option_possessions": int(len(opt_blocks)) if opt_blocks is not None else 0,
                "top1_unblocked_accuracy": {k: float(np.mean(v)) for k, v in opt_hits.items()},
                "contrasts": {
                    "hybrid_ssl_rel_minus_cv_physics": _opt_boot(opt_hits["hybrid_ssl_rel_hgb"], opt_hits["cv_physics_hgb"], opt_blocks),
                    "hybrid_ssl_rel_minus_ssl_pos": _opt_boot(opt_hits["hybrid_ssl_rel_hgb"], opt_hits["hybrid_ssl_pos_hgb"], opt_blocks),
                    "cv_physics_minus_visible_only": _opt_boot(opt_hits["cv_physics_hgb"], opt_hits["visible_only_hgb"], opt_blocks),
                },
            }

            # Follow-Up 1: Pre-Release Causal Lead (-0.4s before pass kick, lead_frames=4)
            log_progress("followups", "Running Follow-Up 1: pre-release t - 0.4s causal cutoff evaluation")
            fit_lead_by_m = {m: load_or_extract_pass_cache(m, mode="movement_causal", lead_frames=4) for m in fit_ids}
            fit_lead = concat_match_dicts([fit_lead_by_m[m] for m in fit_ids])
            dev_lead = concat_match_dicts([load_or_extract_pass_cache(m, mode="movement_causal", lead_frames=4) for m in dev_ids])
            test_lead = concat_match_dicts([load_or_extract_pass_cache(m, mode="movement_causal", lead_frames=4) for m in test_ids])

            clf_cv_l, tmp_cv_l, _ = fit_select_hgb_probe(fit_lead["x_cv"], fit_lead["y"], dev_lead["x_cv"], dev_lead["y"])
            # OOF SSL features at t - 0.4s
            oof_l_seeds = []
            dev_l_seeds = []
            test_l_seeds = []
            for seed in SEEDS:
                oof_l_seeds.append(np.concatenate([
                    extract_ssl_forecast_features(
                        fold_models[("ssl_relational_lane", seed, m)],
                        fit_lead_by_m[m]["seq"], fit_lead_by_m[m]["query"], fit_lead_by_m[m]["ego_pos"],
                        fit_lead_by_m[m]["targ_pos"], fit_lead_by_m[m]["targ_vel"],
                        fit_lead_by_m[m]["opp_cv04"], fit_lead_by_m[m]["opp_cv10"], fit_lead_by_m[m]["opp_valid"], True
                    ) for m in fit_ids
                ], axis=0))
                dev_l_seeds.append(_full_ssl_eval(dev_lead, "ssl_relational_lane", seed, True))
                test_l_seeds.append(_full_ssl_eval(test_lead, "ssl_relational_lane", seed, True))

            X_fl = np.concatenate([fit_lead["x_cv"], np.mean(oof_l_seeds, axis=0)], axis=-1)
            X_dl = np.concatenate([dev_lead["x_cv"], np.mean(dev_l_seeds, axis=0)], axis=-1)
            X_tl = np.concatenate([test_lead["x_cv"], np.mean(test_l_seeds, axis=0)], axis=-1)
            clf_ssl_l, tmp_ssl_l, _ = fit_select_hgb_probe(X_fl, fit_lead["y"], X_dl, dev_lead["y"])
            p_cv_l = apply_temperature(clf_cv_l.predict_proba(test_lead["x_cv"])[:, 1], tmp_cv_l)
            p_ssl_l = apply_temperature(clf_ssl_l.predict_proba(X_tl)[:, 1], tmp_ssl_l)
            followup_prerelease = {
                "lead_seconds": 0.4,
                "n_test_passes": int(len(test_lead["y"])),
                "cv_physics_hgb": evaluate_predictions(test_lead["y"], p_cv_l),
                "hybrid_ssl_rel_hgb": evaluate_predictions(test_lead["y"], p_ssl_l),
                "contrast_ssl_minus_cv": paired_block_bootstrap(test_lead["y"], p_ssl_l, p_cv_l, test_lead["blocks"]),
            }

            # Follow-Up 2: Reduced Downstream Supervised Label Fractions (25% and 50% of Fit passes)
            log_progress("followups", "Running Follow-Up 2: reduced downstream label-budget comparison (25% & 50%)")
            f_oof_rel_mean = np.mean([_oof_ssl_fit("ssl_relational_lane", s, True) for s in SEEDS], axis=0)
            f_dev_rel_mean = np.mean([_full_ssl_eval(dev_ds, "ssl_relational_lane", s, True) for s in SEEDS], axis=0)
            f_test_rel_mean = np.mean([_full_ssl_eval(test_ds, "ssl_relational_lane", s, True) for s in SEEDS], axis=0)
            X_fit_rel_full = np.concatenate([fit_ds["x_cv"], f_oof_rel_mean], axis=-1)
            X_dev_rel_full = np.concatenate([dev_ds["x_cv"], f_dev_rel_mean], axis=-1)
            X_test_rel_full = np.concatenate([test_ds["x_cv"], f_test_rel_mean], axis=-1)

            reduced_label_results = {}
            for frac in (0.25, 0.50):
                ap_cv_runs, ap_ssl_runs, brier_cv_runs, brier_ssl_runs = [], [], [], []
                for seed in SEEDS:
                    rng_sub = np.random.default_rng(seed + int(frac * 1000))
                    n_sub = int(round(len(fit_ds["y"]) * frac))
                    sub_ix = rng_sub.choice(len(fit_ds["y"]), size=n_sub, replace=False)
                    c_cv, t_cv, _ = fit_select_hgb_probe(fit_ds["x_cv"][sub_ix], fit_ds["y"][sub_ix], dev_ds["x_cv"], dev_ds["y"], seed=seed)
                    c_sl, t_sl, _ = fit_select_hgb_probe(X_fit_rel_full[sub_ix], fit_ds["y"][sub_ix], X_dev_rel_full, dev_ds["y"], seed=seed)
                    pc = apply_temperature(c_cv.predict_proba(test_ds["x_cv"])[:, 1], t_cv)
                    ps = apply_temperature(c_sl.predict_proba(X_test_rel_full)[:, 1], t_sl)
                    ap_cv_runs.append(float(evaluate_predictions(test_ds["y"], pc)["ap"]))
                    ap_ssl_runs.append(float(evaluate_predictions(test_ds["y"], ps)["ap"]))
                    brier_cv_runs.append(float(evaluate_predictions(test_ds["y"], pc)["brier"]))
                    brier_ssl_runs.append(float(evaluate_predictions(test_ds["y"], ps)["brier"]))
                reduced_label_results[f"fraction_{int(frac * 100)}pct"] = {
                    "n_fit_labels": int(round(len(fit_ds["y"]) * frac)),
                    "cv_physics_ap_mean": float(np.mean(ap_cv_runs)),
                    "hybrid_ssl_rel_ap_mean": float(np.mean(ap_ssl_runs)),
                    "ap_gain_mean": float(np.mean(np.array(ap_ssl_runs) - np.array(ap_cv_runs))),
                    "cv_physics_brier_mean": float(np.mean(brier_cv_runs)),
                    "hybrid_ssl_rel_brier_mean": float(np.mean(brier_ssl_runs)),
                }

            # Follow-Up 3: 3D Head-Pose vs Torso vs Movement vs Camera-Detected FoV on Sealed Holdout 1996435
            log_progress("followups", "Running Follow-Up 3: 3D Head-Pose vs Torso vs Movement vs Camera FoV on sealed holdout 1996435")
            pose_holdout_modes = {}
            pose_holdout_preds = {}
            ds_head_ref = load_or_extract_pass_cache(1996435, mode="head_causal_3d", lead_frames=0)
            pose_resolved_mask = ds_head_ref["has_head_pose"]

            for vmode in ("head_causal_3d", "torso_causal_3d", "movement_causal", "camera_detected"):
                d_m = ds_head_ref if vmode == "head_causal_3d" else load_or_extract_pass_cache(1996435, mode=vmode, lead_frames=0)
                c_vis, t_vis, _ = probes["visible_only_hgb"]
                c_cv, t_cv, _ = probes["cv_physics_hgb"]
                c_rel, t_rel, _, _ = hybrid_ens_probes["hybrid_ssl_rel_hgb"]
                f_rel_m = np.mean([_full_ssl_eval(d_m, "ssl_relational_lane", s, True) for s in SEEDS], axis=0)
                X_rel_m = np.concatenate([d_m["x_cv"], f_rel_m], axis=-1)

                p_vis = apply_temperature(c_vis.predict_proba(d_m["x_vis"])[:, 1], t_vis)
                p_cv = apply_temperature(c_cv.predict_proba(d_m["x_cv"])[:, 1], t_cv)
                p_rel = apply_temperature(c_rel.predict_proba(X_rel_m)[:, 1], t_rel)
                pose_holdout_preds[vmode] = {"vis": p_vis, "cv": p_cv, "rel": p_rel}

                pose_holdout_modes[vmode] = {
                    "hidden_threat_rate": float(d_m["hidden_threat"].mean()),
                    "all_passes": {
                        "visible_only_hgb": evaluate_predictions(d_m["y"], p_vis),
                        "cv_physics_hgb": evaluate_predictions(d_m["y"], p_cv),
                        "hybrid_ssl_rel_hgb": evaluate_predictions(d_m["y"], p_rel),
                    },
                    "passer_3d_pose_resolved_subset": {
                        "visible_only_hgb": evaluate_predictions(d_m["y"][pose_resolved_mask], p_vis[pose_resolved_mask]),
                        "cv_physics_hgb": evaluate_predictions(d_m["y"][pose_resolved_mask], p_cv[pose_resolved_mask]),
                        "hybrid_ssl_rel_hgb": evaluate_predictions(d_m["y"][pose_resolved_mask], p_rel[pose_resolved_mask]),
                    },
                }

            pose_holdout_contrasts = {
                "pose_resolved_n": int(pose_resolved_mask.sum()),
                "ssl_rel_minus_visible_only_under_3d_head_fov": paired_block_bootstrap(
                    ds_head_ref["y"][pose_resolved_mask],
                    pose_holdout_preds["head_causal_3d"]["rel"][pose_resolved_mask],
                    pose_holdout_preds["head_causal_3d"]["vis"][pose_resolved_mask],
                    ds_head_ref["blocks"][pose_resolved_mask],
                ),
                "ssl_rel_minus_cv_under_3d_head_fov": paired_block_bootstrap(
                    ds_head_ref["y"][pose_resolved_mask],
                    pose_holdout_preds["head_causal_3d"]["rel"][pose_resolved_mask],
                    pose_holdout_preds["head_causal_3d"]["cv"][pose_resolved_mask],
                    ds_head_ref["blocks"][pose_resolved_mask],
                ),
                "head_3d_minus_movement_fov_visible_only": paired_block_bootstrap(
                    ds_head_ref["y"][pose_resolved_mask],
                    pose_holdout_preds["head_causal_3d"]["vis"][pose_resolved_mask],
                    pose_holdout_preds["movement_causal"]["vis"][pose_resolved_mask],
                    ds_head_ref["blocks"][pose_resolved_mask],
                ),
            }

            summary_all = {
                "study": protocol["study"],
                "protocol_sha256": state["protocol_sha256"],
                "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "resources": {
                    "device": "cpu",
                    "cuda_available": torch.cuda.is_available(),
                    "torch_threads": torch.get_num_threads(),
                    "priority": priority_label,
                },
                "development_evaluation": dev_eval,
                "sealed_test_evaluation": test_eval,
                "direct_ssl_geometric_evaluation_sealed_test": direct_ssl_geom,
                "secondary_multi_option_ranking_sealed_test": option_ranking_eval,
                "followups": {
                    "prerelease_minus_0_4s": followup_prerelease,
                    "reduced_downstream_labels": reduced_label_results,
                    "holdout_1996435_3d_pose_vs_synthetic_fov": {
                        "modes": pose_holdout_modes,
                        "contrasts": pose_holdout_contrasts,
                    },
                },
            }
            atomic_json(RESULTS_DIR / "all_results_summary.json", summary_all)
            mark_stage_done(state, "downstream_and_followups")
            state["status"] = "RESULTS_READY"
            atomic_json(STATE_PATH, state)
            log_progress("complete", "ALL REGISTERED STAGES COMPLETED SUCCESSFULLY (RESULTS_READY)")
    finally:
        release_lock()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="Run only Stage 0 pilot path")
    parser.add_argument("--status", action="store_true", help="Print current mission_state.json")
    args = parser.parse_args()
    if args.status:
        if STATE_PATH.is_file():
            print(STATE_PATH.read_text(encoding="utf-8"))
        else:
            print("No mission_state.json yet.")
        return
    run_all(pilot_only=args.pilot)


if __name__ == "__main__":
    main()
