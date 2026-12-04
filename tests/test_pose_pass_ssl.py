"""Unit and integration tests for 3D pose orientation, strict causal memory, and matched SSL pipeline."""
from __future__ import annotations

import math
import numpy as np
import pytest

from src.pose_pass_ssl.skillcorner_io import MatchMeta, PeriodTrack, compute_pose_angles_from_joints
from src.pose_pass_ssl.visibility_and_pose import build_causal_memory_snapshot
from src.pose_pass_ssl.ssl_models import (
    CausalBeliefSSLNet,
    extract_ssl_forecast_features,
    sample_ordinary_ssl_windows,
    train_ssl_model,
)
from src.pose_pass_ssl.downstream_pipeline import (
    evaluate_predictions,
    extract_pass_rows_for_match,
    fit_select_hgb_probe,
    paired_block_bootstrap,
)


def _synthetic_match(n_frames: int = 120) -> tuple[MatchMeta, dict[int, PeriodTrack]]:
    # 8 players: 4 home (id 10..13, 10=GK), 4 away (id 20..23, 20=GK)
    pids = np.array([10, 11, 12, 13, 20, 21, 22, 23], dtype=np.int64)
    tids = np.array([1, 1, 1, 1, 2, 2, 2, 2], dtype=np.int64)
    is_gk = np.array([True, False, False, False, True, False, False, False], dtype=bool)
    roles = ["GK", "CM", "RW", "CF", "GK", "CB", "LB", "DM"]
    meta = MatchMeta(
        match_id=999001,
        home_team_id=1,
        away_team_id=2,
        pitch_length=105.0,
        pitch_width=68.0,
        attack_sign={1: {1: 1.0, 2: -1.0}, 2: {1: -1.0, 2: 1.0}},
        period_bounds={1: (10, 10 + n_frames - 1), 2: (1000, 1000 + n_frames - 1)},
        player_ids=pids,
        team_ids=tids,
        is_gk=is_gk,
        role_acronyms=roles,
    )
    rng = np.random.default_rng(42)
    t = np.arange(n_frames, dtype=np.float32) * 0.1
    xy = np.zeros((8, n_frames, 2), dtype=np.float32)
    # Home GK near -48, Away GK near +48 in period 1
    xy[0, :, 0] = -48.0
    xy[4, :, 0] = 48.0
    # Outfield smooth trajectories
    bases = [(-10.0, 0.0), (5.0, 12.0), (12.0, -8.0), (0.0, 0.0), (8.0, 10.0), (6.0, -4.0), (15.0, 2.0)]
    vels = [(2.5, 0.2), (2.0, -0.3), (1.8, 0.5), (0.0, 0.0), (-1.5, -0.8), (-1.0, 1.2), (-0.5, -0.5)]
    for idx, p in enumerate([1, 2, 3, 4, 5, 6, 7]):
        if p == 4:
            continue
        bx, by = bases[idx]
        vx, vy = vels[idx]
        xy[p, :, 0] = bx + vx * t + 0.1 * rng.standard_normal(n_frames)
        xy[p, :, 1] = by + vy * t + 0.1 * rng.standard_normal(n_frames)

    ball = np.zeros((n_frames, 3), dtype=np.float32)
    ball[:, :2] = xy[1] + np.array([0.4, 0.1], dtype=np.float32)
    ball[:, 2] = 0.2
    det = np.ones((8, n_frames), dtype=bool)
    bdet = np.ones(n_frames, dtype=bool)
    poss = np.ones(n_frames, dtype=np.int64)
    head_az = np.full((8, n_frames), 0.15, dtype=np.float32)
    torso_az = np.full((8, n_frames), 0.05, dtype=np.float32)

    p1 = PeriodTrack(999001, 1, 10, xy, det, ball, bdet, poss, head_az_10hz=head_az, torso_az_10hz=torso_az)
    p2 = PeriodTrack(999001, 2, 1000, -xy, det.copy(), -ball, bdet.copy(), poss.copy(), head_az_10hz=head_az, torso_az_10hz=torso_az)
    p2.ball_xyz[:, 2] = 0.2
    return meta, {1: p1, 2: p2}


def test_pose_joint_right_hand_convention():
    # Facing +x (angle 0): nose at (+0.10, 0), ears at (-0.05, +/-0.08),
    # left shoulder at (0, +0.20), right shoulder at (0, -0.20)
    joints = {
        "nose": {"xyz": [0.12, 0.0, 1.65], "p90_mae_cm": 6.0},
        "lEye": {"xyz": [0.10, 0.03, 1.70], "p90_mae_cm": 6.0},
        "rEye": {"xyz": [0.10, -0.03, 1.70], "p90_mae_cm": 6.0},
        "lEar": {"xyz": [-0.04, 0.08, 1.70], "p90_mae_cm": 6.0},
        "rEar": {"xyz": [-0.04, -0.08, 1.70], "p90_mae_cm": 6.0},
        "lShoulder": {"xyz": [0.0, 0.20, 1.45], "p90_mae_cm": 5.0},
        "rShoulder": {"xyz": [0.0, -0.20, 1.45], "p90_mae_cm": 5.0},
    }
    parsed = compute_pose_angles_from_joints(joints)
    assert parsed is not None
    head_az, torso_az, h_mae, t_mae = parsed
    assert abs(head_az - 0.0) < 1e-5
    assert abs(torso_az - 0.0) < 1e-5
    assert h_mae == pytest.approx(6.0)
    assert t_mae == pytest.approx(5.0)


def test_causal_memory_snapshot_is_strictly_prefix_invariant():
    meta, periods = _synthetic_match(120)
    pt = periods[1]
    cutoff = 75
    snap_clean = build_causal_memory_snapshot(meta, pt, actor_idx=1, fi=cutoff, mode="head_causal_3d")

    # Corrupt everything strictly after cutoff (tau > cutoff) with NaNs and extreme values
    xy_mut = pt.xy.copy()
    xy_mut[:, cutoff + 1 :] = np.nan
    ball_mut = pt.ball_xyz.copy()
    ball_mut[cutoff + 1 :] = 999.0
    det_mut = pt.is_detected.copy()
    det_mut[:, cutoff + 1 :] = False
    head_mut = pt.head_az_10hz.copy()
    head_mut[:, cutoff + 1 :] = -3.14
    torso_mut = pt.torso_az_10hz.copy()
    torso_mut[:, cutoff + 1 :] = 2.71

    pt_mut = PeriodTrack(
        pt.match_id, pt.period, pt.start_frame, xy_mut, det_mut, ball_mut,
        pt.ball_detected.copy(), pt.possession_team.copy(),
        head_az_10hz=head_mut, torso_az_10hz=torso_mut,
    )
    snap_mut = build_causal_memory_snapshot(meta, pt_mut, actor_idx=1, fi=cutoff, mode="head_causal_3d")

    np.testing.assert_array_equal(snap_clean["seq_feat"], snap_mut["seq_feat"])
    np.testing.assert_array_equal(snap_clean["last_xy"], snap_mut["last_xy"])
    np.testing.assert_array_equal(snap_clean["last_vel"], snap_mut["last_vel"])
    np.testing.assert_array_equal(snap_clean["age_s_now"], snap_mut["age_s_now"])
    np.testing.assert_array_equal(snap_clean["vis_now"], snap_mut["vis_now"])


def test_hidden_player_motion_never_leaks_into_stale_memory():
    meta, periods = _synthetic_match(100)
    pt = periods[1]
    # Place opponent 5 behind actor 1 (actor at x ~ -2, facing +x; put opponent 5 at x = -25 from frame 40..70)
    pt.xy[5, :40, 0] = 10.0  # visible in front until frame 39
    pt.xy[5, :40, 1] = 0.0
    pt.xy[5, 40:75, 0] = -30.0  # behind actor's 120-deg forward FoV!
    pt.xy[5, 40:75, 1] = 5.0

    snap_a = build_causal_memory_snapshot(meta, pt, actor_idx=1, fi=70, mode="head_causal_3d")
    assert not snap_a["vis_now"][5]
    assert snap_a["age_s_now"][5] > 2.5

    # Mutate opponent 5's hidden trajectory at frames 45..70 while still behind FoV
    pt_b = PeriodTrack(
        pt.match_id, pt.period, pt.start_frame, pt.xy.copy(), pt.is_detected.copy(),
        pt.ball_xyz.copy(), pt.ball_detected.copy(), pt.possession_team.copy(),
        head_az_10hz=pt.head_az_10hz.copy(), torso_az_10hz=pt.torso_az_10hz.copy(),
    )
    pt_b.xy[5, 45:71, 0] = -42.0
    pt_b.xy[5, 45:71, 1] = -12.0
    snap_b = build_causal_memory_snapshot(meta, pt_b, actor_idx=1, fi=70, mode="head_causal_3d")

    np.testing.assert_array_equal(snap_a["last_xy"][5], snap_b["last_xy"][5])
    np.testing.assert_array_equal(snap_a["last_vel"][5], snap_b["last_vel"][5])


def test_end_to_end_ssl_and_downstream_matched_controls():
    meta, periods = _synthetic_match(120)
    ssl_data = sample_ordinary_ssl_windows(meta, periods, stride_frames=10, actors_per_tick=2, seed=7)
    assert len(ssl_data["seq"]) >= 8

    m_rel, info_rel = train_ssl_model(ssl_data, ssl_data, arm="ssl_relational_lane", seed=11, epochs=3, batch_size=8)
    m_pos, info_pos = train_ssl_model(ssl_data, ssl_data, arm="ssl_position_only", seed=11, epochs=3, batch_size=8)
    m_shf, info_shf = train_ssl_model(ssl_data, ssl_data, arm="ssl_shuffled_falsification", seed=11, epochs=3, batch_size=8)
    m_rnd, info_rnd = train_ssl_model(ssl_data, ssl_data, arm="random_encoder", seed=11, epochs=3, batch_size=8)

    assert info_rel["optimizer_updates"] == info_pos["optimizer_updates"] == info_shf["optimizer_updates"] > 0
    assert info_rnd["optimizer_updates"] == 0

    # Synthetic pass events
    events = []
    for i, fi in enumerate(range(20, 100, 4)):
        events.append({
            "match_id": 999001,
            "event_id": f"ev_{i}",
            "period": 1 if i % 2 == 0 else 2,
            "frame_start": 10 + fi - 5,
            "frame_end": 10 + fi,
            "fi": fi,
            "block_60s": f"999001:P1:{i // 5:03d}",
            "passer_idx": 1,
            "target_idx": 2 if i % 3 else 3,
            "team_id": 1,
            "incomplete": int(i % 4 == 0),
            "high_pass": False,
            "start_type": "pass_reception",
            "candidate_options": [
                {"option_event_id": f"o1_{i}", "player_idx": 2, "targeted": True},
                {"option_event_id": f"o2_{i}", "player_idx": 3, "targeted": False},
            ],
        })
    ds = extract_pass_rows_for_match(meta, periods, events, mode="movement_causal")
    f_rel = extract_ssl_forecast_features(
        m_rel, ds["seq"], ds["query"], ds["ego_pos"], ds["targ_pos"], ds["targ_vel"],
        ds["opp_cv04"], ds["opp_cv10"], ds["opp_valid"], include_relational_head=True,
    )
    f_pos = extract_ssl_forecast_features(
        m_pos, ds["seq"], ds["query"], ds["ego_pos"], ds["targ_pos"], ds["targ_vel"],
        ds["opp_cv04"], ds["opp_cv10"], ds["opp_valid"], include_relational_head=False,
    )
    assert f_rel.shape == (len(events), 23)
    assert f_pos.shape == (len(events), 16)

    X_rel = np.concatenate([ds["x_cv"], f_rel], axis=-1)
    clf, temp, _ = fit_select_hgb_probe(X_rel, ds["y"], X_rel, ds["y"], seed=11)
    probs = clf.predict_proba(X_rel)[:, 1]
    metrics = evaluate_predictions(ds["y"], probs)
    assert 0.0 <= metrics["brier"] <= 1.0
    boot = paired_block_bootstrap(ds["y"], probs, np.full_like(probs, 0.25), ds["blocks"], n_boot=100, seed=11)
    assert len(boot["ap_ci95"]) == 2
