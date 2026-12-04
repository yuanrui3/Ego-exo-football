"""Causal ego-centric visibility, stale-state memory, and Gate 2 3D pose-visibility grounding."""
from __future__ import annotations

import math
from typing import Literal

import numpy as np

from .skillcorner_io import MatchMeta, PeriodTrack, TRACK_FPS

HeadingMode = Literal[
    "movement_causal",
    "torso_causal_3d",
    "head_causal_3d",
    "camera_detected",
    "privileged_full",
]

FOV_DEGREES_DEFAULT = 120.0
MAX_RANGE_M_DEFAULT = 50.0
MEMORY_LOOKBACK_FRAMES = 150  # 15.0s at 10Hz
SEQ_STEPS = 30                # 6.0s at 5Hz (stride 2 over 60 frames at 10Hz)
SEQ_STRIDE = 2
K_OPP = 6
K_TM = 4
MAX_SPEED_MPS = 11.5


def wrap_angle_rad(angle: np.ndarray | float) -> np.ndarray | float:
    return np.arctan2(np.sin(angle), np.cos(angle))


def abs_angle_diff_deg(a_rad: np.ndarray, b_rad: np.ndarray) -> np.ndarray:
    diff = np.abs(np.arctan2(np.sin(a_rad - b_rad), np.cos(a_rad - b_rad)))
    return np.degrees(diff)


def point_to_segment_dist(
    pts: np.ndarray, a: np.ndarray, b: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Perpendicular/clamped Euclidean distance from pts [..., 2] to segment a->b [2], plus proj t in [0,1]."""
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-8:
        d = np.linalg.norm(pts - a, axis=-1)
        return d, np.zeros_like(d)
    ap = pts - a
    t = np.clip((ap[..., 0] * ab[0] + ap[..., 1] * ab[1]) / denom, 0.0, 1.0)
    proj = a + t[..., None] * ab
    d = np.linalg.norm(pts - proj, axis=-1)
    return d, t


def compute_causal_headings_prefix(
    xy_prefix: np.ndarray,          # [P, L, 2] strictly <= cutoff
    ball_prefix: np.ndarray,        # [L, 3] strictly <= cutoff
    actor_idx: int,
    attack_sign: float,
    mode: HeadingMode,
    head_prefix: np.ndarray | None = None,   # [L] float32 in raw pitch frame
    torso_prefix: np.ndarray | None = None,  # [L] float32 in raw pitch frame
) -> np.ndarray:
    """Compute causal actor heading [L] in raw pitch coordinates using ONLY prefix frames <= tau."""
    L = xy_prefix.shape[1]
    ego_xy = xy_prefix[actor_idx]  # [L, 2]
    headings = np.zeros(L, dtype=np.float32)
    default_heading = 0.0 if attack_sign > 0 else math.pi

    # Step 1: movement_causal baseline over 0.5s (5 frames) causal window
    for tau in range(L):
        h = default_heading
        if np.isfinite(ego_xy[tau]).all():
            prev_tau = max(0, tau - 5)
            # Find earliest finite sample in [tau-5, tau-1]
            found_move = False
            for k in range(prev_tau, tau):
                if np.isfinite(ego_xy[k]).all():
                    dx = float(ego_xy[tau, 0] - ego_xy[k, 0])
                    dy = float(ego_xy[tau, 1] - ego_xy[k, 1])
                    if math.hypot(dx, dy) >= 0.50:
                        h = math.atan2(dy, dx)
                        found_move = True
                    break
            if not found_move and np.isfinite(ball_prefix[tau, :2]).all():
                bx, by = float(ball_prefix[tau, 0] - ego_xy[tau, 0]), float(ball_prefix[tau, 1] - ego_xy[tau, 1])
                if math.hypot(bx, by) >= 0.25:
                    h = math.atan2(by, bx)
        headings[tau] = h

    if mode in ("movement_causal", "camera_detected", "privileged_full"):
        return headings

    if torso_prefix is not None:
        valid_t = np.isfinite(torso_prefix)
        headings = np.where(valid_t, torso_prefix, headings)
    if mode == "torso_causal_3d":
        return headings

    if mode == "head_causal_3d":
        if head_prefix is not None:
            valid_h = np.isfinite(head_prefix)
            headings = np.where(valid_h, head_prefix, headings)
        return headings

    raise ValueError(f"Unknown heading mode: {mode!r}")


def build_causal_memory_snapshot(
    meta: MatchMeta,
    pt: PeriodTrack,
    actor_idx: int,
    fi: int,
    mode: HeadingMode = "movement_causal",
    fov_degrees: float = FOV_DEGREES_DEFAULT,
    max_range_m: float = MAX_RANGE_M_DEFAULT,
    lookback_frames: int = MEMORY_LOOKBACK_FRAMES,
) -> dict:
    """Build strictly causal partial-observation state & 6.0s sequence at 10Hz index `fi`.

    Physical slicing `[:, lo:fi+1]` guarantees zero access to frames > fi.
    All returned coordinates/velocities are rotated into the actor team's attacking frame (+x = opponent goal).
    """
    if fi < 0 or fi >= pt.n_frames:
        raise ValueError(f"Frame index {fi} out of bounds [0, {pt.n_frames})")
    lo = max(0, fi - lookback_frames)
    # STRICT CAUSAL SLICES (tau <= fi)
    xy_pre = pt.xy[:, lo : fi + 1]                  # [P, L, 2]
    det_pre = pt.is_detected[:, lo : fi + 1]        # [P, L]
    ball_pre = pt.ball_xyz[lo : fi + 1]             # [L, 3]
    bdet_pre = pt.ball_detected[lo : fi + 1]        # [L]
    head_pre = pt.head_az_10hz[actor_idx, lo : fi + 1] if pt.head_az_10hz is not None else None
    torso_pre = pt.torso_az_10hz[actor_idx, lo : fi + 1] if pt.torso_az_10hz is not None else None

    actor_team = int(meta.team_ids[actor_idx])
    sign = float(meta.attack_sign[pt.period][actor_team])
    L = xy_pre.shape[1]
    P = xy_pre.shape[0]

    headings_raw = compute_causal_headings_prefix(
        xy_pre, ball_pre, actor_idx, sign, mode, head_pre, torso_pre
    )

    # Vectorized visibility mask [P, L]
    finite_p = np.isfinite(xy_pre).all(axis=-1)     # [P, L]
    ego_xy_raw = xy_pre[actor_idx]                  # [L, 2]
    ego_finite = np.isfinite(ego_xy_raw).all(axis=-1)

    if mode == "privileged_full":
        vis_mask = finite_p & ego_finite[None, :]
    elif mode == "camera_detected":
        vis_mask = finite_p & det_pre & ego_finite[None, :]
    else:
        delta = xy_pre - ego_xy_raw[None, :, :]     # [P, L, 2]
        dist = np.linalg.norm(delta, axis=-1)       # [P, L]
        bearing = np.arctan2(delta[:, :, 1], delta[:, :, 0])
        ang_off = np.abs(
            np.arctan2(
                np.sin(bearing - headings_raw[None, :]),
                np.cos(bearing - headings_raw[None, :]),
            )
        )
        half_fov = math.radians(fov_degrees) * 0.5
        vis_mask = finite_p & ego_finite[None, :] & (dist <= max_range_m) & (ang_off <= half_fov)
    vis_mask[actor_idx, :] = finite_p[actor_idx, :]

    # Rotate coordinates into attacking frame (+x = attacking direction, +y = left wing)
    xy_rot = xy_pre.astype(np.float64) * np.array([sign, sign], dtype=np.float64)
    ball_rot = ball_pre.astype(np.float64).copy()
    ball_rot[:, 0] *= sign
    ball_rot[:, 1] *= sign
    headings_rot = np.arctan2(np.sin(headings_raw) * sign, np.cos(headings_raw) * sign)

    # Causal stale-state memory rollout from lo -> fi using ONLY visible sightings
    last_xy = np.full((P, 2), np.nan, dtype=np.float32)
    last_vel = np.zeros((P, 2), dtype=np.float32)
    last_step = np.full(P, -10**6, dtype=np.int32)

    # Store history at the 30 sequence steps: fi - 58, fi - 56, ..., fi (in local index L-1 - 2*(29-s))
    seq_local_indices = [L - 1 - SEQ_STRIDE * (SEQ_STEPS - 1 - s) for s in range(SEQ_STEPS)]
    seq_set = {idx: s for s, idx in enumerate(seq_local_indices) if idx >= 0}

    hist_last_xy = np.full((SEQ_STEPS, P, 2), np.nan, dtype=np.float32)
    hist_last_vel = np.zeros((SEQ_STEPS, P, 2), dtype=np.float32)
    hist_age_s = np.full((SEQ_STEPS, P), 15.0, dtype=np.float32)
    hist_known = np.zeros((SEQ_STEPS, P), dtype=bool)
    hist_vis = np.zeros((SEQ_STEPS, P), dtype=bool)

    for tau in range(L):
        seen_mask = vis_mask[:, tau]
        if np.any(seen_mask):
            pos_tau = xy_rot[:, tau].astype(np.float32)
            gaps = tau - last_step
            valid_vel = seen_mask & (gaps > 0) & (gaps <= 6) & np.isfinite(last_xy[:, 0])
            if np.any(valid_vel):
                dt = (gaps[valid_vel] * (1.0 / TRACK_FPS))[:, None].astype(np.float32)
                v = (pos_tau[valid_vel] - last_xy[valid_vel]) / dt
                spd = np.linalg.norm(v, axis=-1, keepdims=True)
                scale = np.where(spd > MAX_SPEED_MPS, MAX_SPEED_MPS / np.maximum(spd, 1e-6), 1.0).astype(np.float32)
                last_vel[valid_vel] = v * scale
            reset_vel = seen_mask & (gaps > 6)
            if np.any(reset_vel):
                last_vel[reset_vel] = 0.0
            last_xy[seen_mask] = pos_tau[seen_mask]
            last_step[seen_mask] = tau

        if tau in seq_set:
            s_idx = seq_set[tau]
            known_tau = last_step >= 0
            hist_known[s_idx] = known_tau
            hist_vis[s_idx] = seen_mask
            hist_last_xy[s_idx] = last_xy
            hist_last_vel[s_idx] = last_vel
            ages = np.where(known_tau, (tau - last_step) * (1.0 / TRACK_FPS), 15.0)
            hist_age_s[s_idx] = np.minimum(ages, 15.0).astype(np.float32)

    known_now = last_step >= 0
    vis_now = vis_mask[:, L - 1]
    age_s_now = np.where(known_now, (L - 1 - last_step) * (1.0 / TRACK_FPS), 15.0).astype(np.float32)
    age_s_now = np.minimum(age_s_now, 15.0)

    # Causal ball state & velocity over up to 0.3s (3 frames) prefix
    ball_now = np.zeros(3, dtype=np.float32)
    ball_vel = np.zeros(3, dtype=np.float32)
    ball_known = False
    for tau_b in range(L - 1, max(-1, L - 15), -1):
        if np.isfinite(ball_rot[tau_b]).all():
            ball_now = ball_rot[tau_b].astype(np.float32)
            ball_known = True
            for prev_b in range(max(0, tau_b - 3), tau_b):
                if np.isfinite(ball_rot[prev_b]).all():
                    dt_b = (tau_b - prev_b) * (1.0 / TRACK_FPS)
                    ball_vel = ((ball_rot[tau_b] - ball_rot[prev_b]) / dt_b).astype(np.float32)
                    break
            break

    ego_pos = last_xy[actor_idx].copy()
    ego_vel = last_vel[actor_idx].copy()

    # Select K_OPP=6 nearest known opponents & K_TM=4 nearest known outfield teammates at cutoff
    is_opp = meta.team_ids != actor_team
    is_tm = (meta.team_ids == actor_team) & (np.arange(P) != actor_idx) & (~meta.is_gk)

    opp_candidates = np.flatnonzero(is_opp & known_now)
    if len(opp_candidates) > 0:
        d_opp = np.linalg.norm(last_xy[opp_candidates] - ego_pos[None, :], axis=-1)
        opp_order = opp_candidates[np.argsort(d_opp)[:K_OPP]]
    else:
        opp_order = np.array([], dtype=np.int64)

    tm_candidates = np.flatnonzero(is_tm & known_now)
    if len(tm_candidates) > 0:
        d_tm = np.linalg.norm(last_xy[tm_candidates] - ego_pos[None, :], axis=-1)
        tm_order = tm_candidates[np.argsort(d_tm)[:K_TM]]
    else:
        tm_order = np.array([], dtype=np.int64)

    # Build compact ego-centric sequence tensor [SEQ_STEPS=30, 88] for the SSL encoder:
    # Per step s:
    # - ego state (6): ego_pos/52.5 (2), ego_vel/10 (2), cos/sin heading (2)
    # - ball state (6): rel_ball_xy/30 (2), ball_z/5 (1), ball_vel/25 (3) [0 if unknown]
    # - K_OPP=6 opponents * 8 = 48: rel_last_xy/30 (2), last_vel/10 (2), vis_flag (1), age_s/5 (1), known_flag (1), dist/30 (1)
    # - K_TM=4 teammates * 7 = 28: rel_last_xy/30 (2), last_vel/10 (2), vis_flag (1), age_s/5 (1), known_flag (1)
    # Total = 6 + 6 + 48 + 28 = 88 features per step!
    seq_feat = np.zeros((SEQ_STEPS, 88), dtype=np.float32)
    for s in range(SEQ_STEPS):
        tau_loc = seq_local_indices[s]
        if tau_loc < 0 or not hist_known[s, actor_idx]:
            continue
        ep = hist_last_xy[s, actor_idx]
        ev = hist_last_vel[s, actor_idx]
        hd = headings_rot[tau_loc]
        seq_feat[s, 0:2] = ep / np.array([52.5, 34.0], dtype=np.float32)
        seq_feat[s, 2:4] = ev / 10.0
        seq_feat[s, 4] = math.cos(float(hd))
        seq_feat[s, 5] = math.sin(float(hd))

        if np.isfinite(ball_rot[tau_loc]).all():
            b_xy = ball_rot[tau_loc, :2].astype(np.float32) - ep
            seq_feat[s, 6:8] = np.clip(b_xy / 30.0, -3.0, 3.0)
            seq_feat[s, 8] = np.clip(float(ball_rot[tau_loc, 2]) / 5.0, -1.0, 4.0)
            if tau_loc >= 2 and np.isfinite(ball_rot[tau_loc - 2]).all():
                bv = (ball_rot[tau_loc] - ball_rot[tau_loc - 2]) * (TRACK_FPS / 2.0)
                seq_feat[s, 9:12] = np.clip(bv / 25.0, -3.0, 3.0)

        base_col = 12
        for k_i, p_idx in enumerate(opp_order):
            col = base_col + k_i * 8
            if hist_known[s, p_idx]:
                rel = hist_last_xy[s, p_idx] - ep
                dist_k = float(np.hypot(rel[0], rel[1]))
                seq_feat[s, col : col + 2] = np.clip(rel / 30.0, -3.0, 3.0)
                seq_feat[s, col + 2 : col + 4] = hist_last_vel[s, p_idx] / 10.0
                seq_feat[s, col + 4] = 1.0 if hist_vis[s, p_idx] else 0.0
                seq_feat[s, col + 5] = min(float(hist_age_s[s, p_idx]) / 5.0, 3.0)
                seq_feat[s, col + 6] = 1.0
                seq_feat[s, col + 7] = min(dist_k / 30.0, 3.0)

        base_tm = 12 + K_OPP * 8
        for k_i, p_idx in enumerate(tm_order):
            col = base_tm + k_i * 7
            if hist_known[s, p_idx]:
                rel = hist_last_xy[s, p_idx] - ep
                seq_feat[s, col : col + 2] = np.clip(rel / 30.0, -3.0, 3.0)
                seq_feat[s, col + 2 : col + 4] = hist_last_vel[s, p_idx] / 10.0
                seq_feat[s, col + 4] = 1.0 if hist_vis[s, p_idx] else 0.0
                seq_feat[s, col + 5] = min(float(hist_age_s[s, p_idx]) / 5.0, 3.0)
                seq_feat[s, col + 6] = 1.0

    return {
        "attack_sign": sign,
        "ego_pos": ego_pos,
        "ego_vel": ego_vel,
        "heading_rot": float(headings_rot[L - 1]),
        "ball_now": ball_now,
        "ball_vel": ball_vel,
        "ball_known": ball_known,
        "ball_detected": bool(bdet_pre[L - 1]),
        "known_now": known_now,
        "vis_now": vis_now,
        "age_s_now": age_s_now,
        "last_xy": last_xy,
        "last_vel": last_vel,
        "opp_order": opp_order,
        "tm_order": tm_order,
        "seq_feat": seq_feat,
    }


def run_gate2_pose_visibility_audit(
    match_id: int,
    meta: MatchMeta,
    periods: dict[int, PeriodTrack],
    pose_arrays: dict[str, np.ndarray],
    pass_events: list[dict],
) -> dict:
    """Empirical 3D head vs torso vs movement heading & hidden-defender exposure audit."""
    obs_period = pose_arrays["obs_period"]
    obs_f25 = pose_arrays["obs_frame25"]
    obs_pidx = pose_arrays["obs_pidx"]
    obs_head = pose_arrays["obs_head_az"]
    obs_torso = pose_arrays["obs_torso_az"]
    obs_hmae = pose_arrays["obs_head_mae"]
    obs_tmae = pose_arrays["obs_torso_mae"]
    obs_carrier = pose_arrays["obs_is_carrier"]

    # Map each 25Hz observation to causal 10Hz movement speed & movement heading
    f10_approx = (obs_f25.astype(np.int64) * 2) // 5
    n_obs = len(obs_f25)
    move_az = np.full(n_obs, np.nan, dtype=np.float32)
    speed_mps = np.zeros(n_obs, dtype=np.float32)
    has_move = np.zeros(n_obs, dtype=bool)

    for p in (1, 2):
        pt = periods[p]
        mask_p = obs_period == p
        idxs = np.flatnonzero(mask_p)
        fi = f10_approx[idxs] - pt.start_frame
        valid_fi = (fi >= 5) & (fi < pt.n_frames)
        sub_idxs = idxs[valid_fi]
        sub_fi = fi[valid_fi]
        sub_pidx = obs_pidx[sub_idxs]
        pos_now = pt.xy[sub_pidx, sub_fi]
        pos_prev = pt.xy[sub_pidx, sub_fi - 5]
        ok = np.isfinite(pos_now).all(axis=-1) & np.isfinite(pos_prev).all(axis=-1)
        delta = pos_now[ok] - pos_prev[ok]
        disp = np.linalg.norm(delta, axis=-1)
        spd = disp / 0.5
        ok_idxs = sub_idxs[ok]
        speed_mps[ok_idxs] = spd
        moving = disp >= 0.50
        mov_idxs = ok_idxs[moving]
        move_az[mov_idxs] = np.arctan2(delta[moving, 1], delta[moving, 0])
        has_move[mov_idxs] = True

    head_torso_deg = abs_angle_diff_deg(obs_head, obs_torso)
    mov_mask = has_move
    head_move_deg = abs_angle_diff_deg(obs_head[mov_mask], move_az[mov_mask])
    torso_move_deg = abs_angle_diff_deg(obs_torso[mov_mask], move_az[mov_mask])

    def summarize_angles(arr: np.ndarray) -> dict:
        if len(arr) == 0:
            return {"n": 0}
        q10, q25, q50, q75, q90 = np.quantile(arr, [0.10, 0.25, 0.50, 0.75, 0.90])
        return {
            "n": int(len(arr)),
            "mean_deg": float(np.mean(arr)),
            "median_deg": float(q50),
            "iqr_deg": [float(q25), float(q75)],
            "p10_p90_deg": [float(q10), float(q90)],
            "frac_gt_30deg": float(np.mean(arr > 30.0)),
            "frac_gt_60deg_active_scan": float(np.mean(arr > 60.0)),
        }

    # Stratify head-vs-movement decoupling by speed and ball-carrier status
    spd_mov = speed_mps[mov_mask]
    car_mov = obs_carrier[mov_mask]
    strata = {
        "all_moving_ge_1mps": summarize_angles(head_move_deg),
        "jogging_1_to_4mps": summarize_angles(head_move_deg[(spd_mov >= 1.0) & (spd_mov < 4.0)]),
        "high_speed_ge_4mps": summarize_angles(head_move_deg[spd_mov >= 4.0]),
        "ball_carrier_moving": summarize_angles(head_move_deg[car_mov]),
        "off_ball_moving": summarize_angles(head_move_deg[~car_mov]),
    }

    # Pass-moment FoV & Hidden-Defender Exposure audit across modes
    pass_with_head_pose = 0
    fov_jaccard_mov_vs_head = []
    fov_jaccard_torso_vs_head = []
    corridor_false_visible_mov = 0   # movement says corridor defender visible, 3D head says hidden!
    corridor_scan_rescued_head = 0   # movement says hidden, 3D head scan makes defender visible!
    corridor_total_checked = 0
    pre_pass_head_move_angles = []

    for ev in pass_events:
        pt = periods[ev["period"]]
        fi = ev["fi"]
        p_idx = ev["passer_idx"]
        t_idx = ev["target_idx"]
        if pt.head_az_10hz is None or not np.isfinite(pt.head_az_10hz[p_idx, fi]):
            continue
        pass_with_head_pose += 1

        # Pre-pass scanning angles in [fi - 20, fi] (2.0s before release)
        lo_scan = max(5, fi - 20)
        for tau in range(lo_scan, fi + 1):
            h_tau = pt.head_az_10hz[p_idx, tau]
            if np.isfinite(h_tau) and np.isfinite(pt.xy[p_idx, tau]).all() and np.isfinite(pt.xy[p_idx, tau - 5]).all():
                dxy = pt.xy[p_idx, tau] - pt.xy[p_idx, tau - 5]
                if float(np.hypot(dxy[0], dxy[1])) >= 0.50:
                    m_tau = math.atan2(float(dxy[1]), float(dxy[0]))
                    pre_pass_head_move_angles.append(
                        float(abs_angle_diff_deg(np.array([h_tau]), np.array([m_tau]))[0])
                    )

        snap_head = build_causal_memory_snapshot(meta, pt, p_idx, fi, mode="head_causal_3d")
        snap_torso = build_causal_memory_snapshot(meta, pt, p_idx, fi, mode="torso_causal_3d")
        snap_move = build_causal_memory_snapshot(meta, pt, p_idx, fi, mode="movement_causal")

        others = np.arange(pt.n_players) != p_idx
        vh = snap_head["vis_now"][others]
        vt = snap_torso["vis_now"][others]
        vm = snap_move["vis_now"][others]

        union_mh = int(np.sum(vm | vh))
        if union_mh > 0:
            fov_jaccard_mov_vs_head.append(float(np.sum(vm & vh) / union_mh))
        union_th = int(np.sum(vt | vh))
        if union_th > 0:
            fov_jaccard_torso_vs_head.append(float(np.sum(vt & vh) / union_th))

        # Check nearest true opponent to pass segment passer->target at release
        sign = snap_head["attack_sign"]
        xy_true = pt.xy[:, fi].astype(np.float64) * np.array([sign, sign])
        opp_mask = (meta.team_ids != ev["team_id"]) & np.isfinite(xy_true).all(axis=-1)
        opp_idxs = np.flatnonzero(opp_mask)
        if len(opp_idxs) > 0:
            dists, _ = point_to_segment_dist(xy_true[opp_idxs], xy_true[p_idx], xy_true[t_idx])
            nearest_opp = int(opp_idxs[int(np.argmin(dists))])
            corridor_total_checked += 1
            vis_h = bool(snap_head["vis_now"][nearest_opp])
            vis_m = bool(snap_move["vis_now"][nearest_opp])
            if vis_m and not vis_h:
                corridor_false_visible_mov += 1
            elif vis_h and not vis_m:
                corridor_scan_rescued_head += 1

    # Total player-frames denominator across both periods for pose resolution rate
    total_present_player_frames_10hz = sum(
        int(np.sum(np.isfinite(pt.xy[:, :, 0]))) for pt in periods.values()
    )
    resolved_head_10hz = sum(
        int(np.sum(np.isfinite(pt.head_az_10hz))) for pt in periods.values() if pt.head_az_10hz is not None
    )

    return {
        "match_id": match_id,
        "resolved_25hz_pose_observations": int(n_obs),
        "player_frame_10hz_pose_coverage": float(resolved_head_10hz / max(1, total_present_player_frames_10hz)),
        "joint_error_p90_mae_cm_median": {
            "head_joints": float(np.median(obs_hmae)) if n_obs else None,
            "shoulder_joints": float(np.median(obs_tmae)) if n_obs else None,
        },
        "head_vs_torso_deg": summarize_angles(head_torso_deg),
        "torso_vs_movement_deg": summarize_angles(torso_move_deg),
        "head_vs_movement_by_stratum": strata,
        "pre_pass_2s_head_vs_movement_deg": summarize_angles(np.array(pre_pass_head_move_angles, dtype=np.float32)),
        "pass_release_fov_comparison": {
            "total_retained_passes": len(pass_events),
            "passes_with_causal_3d_head_pose": pass_with_head_pose,
            "passes_with_head_pose_fraction": float(pass_with_head_pose / max(1, len(pass_events))),
            "mean_fov_jaccard_movement_vs_3d_head": float(np.mean(fov_jaccard_mov_vs_head)) if fov_jaccard_mov_vs_head else None,
            "mean_fov_jaccard_torso_vs_3d_head": float(np.mean(fov_jaccard_torso_vs_head)) if fov_jaccard_torso_vs_head else None,
            "corridor_defender_checked": corridor_total_checked,
            "movement_false_visible_corridor_defender_count": corridor_false_visible_mov,
            "movement_false_visible_corridor_defender_rate": float(corridor_false_visible_mov / max(1, corridor_total_checked)),
            "head_scan_rescued_corridor_defender_count": corridor_scan_rescued_head,
            "head_scan_rescued_corridor_defender_rate": float(corridor_scan_rescued_head / max(1, corridor_total_checked)),
        },
    }
