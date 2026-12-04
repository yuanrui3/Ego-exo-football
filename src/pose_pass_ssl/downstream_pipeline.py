"""Leak-free downstream feature extraction, cross-fitted HGB probes, calibration, and block bootstrap."""
from __future__ import annotations

import math
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from .skillcorner_io import MatchMeta, PeriodTrack
from .ssl_models import (
    CausalBeliefSSLNet,
    K_OPP,
    QUERY_DIM,
    build_teammate_query_features,
    extract_ssl_forecast_features,
)
from .visibility_and_pose import (
    HeadingMode,
    build_causal_memory_snapshot,
    point_to_segment_dist,
)

PASS_BALL_SPEED_MPS = 14.0
DEFENDER_MAX_REACH_SPEED_MPS = 6.5


def _lane_kinematic_features(
    ego_pos: np.ndarray,
    ego_vel: np.ndarray,
    ball_now: np.ndarray,
    ball_vel: np.ndarray,
    ball_known: bool,
    target_xy: np.ndarray,
    target_vel: np.ndarray,
    target_vis: bool,
    target_age: float,
    opp_xy: np.ndarray,        # [M, 2]
    opp_vel: np.ndarray,       # [M, 2]
    opp_vis: np.ndarray,       # [M] bool
    opp_age: np.ndarray,       # [M] float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (x_vis_only [20], x_last_seen [26], x_cv_physics [36]) for one ego->target lane."""
    rel_t = target_xy - ego_pos
    pass_dist = float(math.hypot(float(rel_t[0]), float(rel_t[1])))
    pass_ang = math.atan2(float(rel_t[1]), float(rel_t[0])) if pass_dist > 1e-4 else 0.0
    ego_spd = float(math.hypot(float(ego_vel[0]), float(ego_vel[1])))
    t_flight = float(np.clip(pass_dist / PASS_BALL_SPEED_MPS, 0.20, 2.20))

    b_rel = (ball_now[:2] - ego_pos) if ball_known else np.zeros(2, dtype=np.float32)
    b_z = float(ball_now[2]) if ball_known else 0.0
    b_spd = float(np.linalg.norm(ball_vel)) if ball_known else 0.0

    # 1. Visible-only subset (strictly age == 0)
    vis_opp_idx = np.flatnonzero(opp_vis)
    if target_vis:
        t_xy_vis = target_xy
        t_vel_vis = target_vel
        rel_vis = rel_t
        dist_vis = pass_dist
    else:
        # Target not currently in FoV: visible_only has no stale memory of target!
        t_xy_vis = ego_pos + np.array([10.0, 0.0], dtype=np.float32)
        t_vel_vis = np.zeros(2, dtype=np.float32)
        rel_vis = np.zeros(2, dtype=np.float32)
        dist_vis = 10.0

    if len(vis_opp_idx) > 0:
        vo_xy = opp_xy[vis_opp_idx]
        d_lane_vis, proj_t_vis = point_to_segment_dist(vo_xy, ego_pos, t_xy_vis)
        min_lane_vis = float(np.min(d_lane_vis))
        d_rec_vis = np.linalg.norm(vo_xy - t_xy_vis[None, :], axis=-1)
        min_rec_vis = float(np.min(d_rec_vis))
        d_ego_vis = float(np.min(np.linalg.norm(vo_xy - ego_pos[None, :], axis=-1)))
        n_lane_3m_vis = float(np.sum(d_lane_vis <= 3.0))
        n_ahead_vis = float(np.sum(vo_xy[:, 0] > ego_pos[0]))
        ball_t_proj = np.maximum(proj_t_vis * dist_vis / PASS_BALL_SPEED_MPS, 0.1)
        opp_t_proj = d_lane_vis / DEFENDER_MAX_REACH_SPEED_MPS
        min_margin_vis = float(np.min(opp_t_proj - ball_t_proj))
    else:
        min_lane_vis, min_rec_vis, d_ego_vis = 25.0, 25.0, 25.0
        n_lane_3m_vis, n_ahead_vis, min_margin_vis = 0.0, 0.0, 3.0

    x_vis = np.array(
        [
            ego_pos[0] / 52.5,
            ego_pos[1] / 34.0,
            ego_vel[0] / 10.0,
            ego_vel[1] / 10.0,
            ego_spd / 10.0,
            b_rel[0] / 10.0,
            b_rel[1] / 10.0,
            b_z / 5.0,
            b_spd / 25.0,
            1.0 if target_vis else 0.0,
            rel_vis[0] / 40.0,
            rel_vis[1] / 34.0,
            dist_vis / 40.0,
            t_vel_vis[0] / 10.0,
            t_vel_vis[1] / 10.0,
            min(min_lane_vis, 25.0) / 15.0,
            min(min_rec_vis, 25.0) / 15.0,
            min(d_ego_vis, 25.0) / 15.0,
            n_lane_3m_vis / 5.0,
            np.clip(min_margin_vis, -3.0, 3.0),
        ],
        dtype=np.float32,
    )

    # 2. Last-seen stale memory features (frozen at last_xy, zero velocity extrapolation)
    if len(opp_xy) > 0:
        d_lane_ls, proj_t_ls = point_to_segment_dist(opp_xy, ego_pos, target_xy)
        k_near = int(np.argmin(d_lane_ls))
        min_lane_ls = float(d_lane_ls[k_near])
        near_opp_age = float(opp_age[k_near])
        d_rec_ls = np.linalg.norm(opp_xy - target_xy[None, :], axis=-1)
        min_rec_ls = float(np.min(d_rec_ls))
        d_ego_ls = float(np.min(np.linalg.norm(opp_xy - ego_pos[None, :], axis=-1)))
        n_lane_2m_ls = float(np.sum(d_lane_ls <= 2.0))
        n_lane_4m_ls = float(np.sum(d_lane_ls <= 4.0))
        ball_t_ls = np.maximum(proj_t_ls * pass_dist / PASS_BALL_SPEED_MPS, 0.1)
        opp_t_ls = d_lane_ls / DEFENDER_MAX_REACH_SPEED_MPS
        min_margin_ls = float(np.min(opp_t_ls - ball_t_ls))
        mean_opp_age = float(np.mean(opp_age))
        frac_stale_opp = float(np.mean(opp_age > 0.0))
    else:
        min_lane_ls, near_opp_age, min_rec_ls, d_ego_ls = 25.0, 15.0, 25.0, 25.0
        n_lane_2m_ls, n_lane_4m_ls, min_margin_ls = 0.0, 0.0, 3.0
        mean_opp_age, frac_stale_opp = 15.0, 1.0

    ls_extra = np.array(
        [
            rel_t[0] / 40.0,
            rel_t[1] / 34.0,
            pass_dist / 40.0,
            math.cos(pass_ang),
            math.sin(pass_ang),
            target_xy[0] / 52.5,
            target_xy[1] / 34.0,
            target_vel[0] / 10.0,
            target_vel[1] / 10.0,
            min(target_age, 15.0) / 5.0,
            min(min_lane_ls, 25.0) / 15.0,
            min(min_rec_ls, 25.0) / 15.0,
            min(d_ego_ls, 25.0) / 15.0,
            n_lane_2m_ls / 4.0,
            n_lane_4m_ls / 6.0,
            np.clip(min_margin_ls, -3.0, 3.0),
            min(near_opp_age, 15.0) / 5.0,
            min(mean_opp_age, 15.0) / 5.0,
            frac_stale_opp,
        ],
        dtype=np.float32,
    )
    # 7 ego/ball base + 19 ls_extra = 26 dims
    x_ls = np.concatenate([x_vis[:7], ls_extra], axis=0)

    # 3. Constant-velocity extrapolated physics at +0.4s, +1.0s, and pass arrival t_flight
    def _cv_pos(xy_arr: np.ndarray, vel_arr: np.ndarray, age_arr: np.ndarray | float, h_s: float) -> np.ndarray:
        dt = age_arr + h_s
        if np.ndim(dt) > 0:
            dt = dt[:, None]
        out = xy_arr + vel_arr * dt
        out[..., 0] = np.clip(out[..., 0], -54.0, 54.0)
        out[..., 1] = np.clip(out[..., 1], -35.0, 35.0)
        return out

    t_cv_04 = _cv_pos(target_xy, target_vel, target_age, 0.4)
    t_cv_10 = _cv_pos(target_xy, target_vel, target_age, 1.0)
    t_cv_arr = _cv_pos(target_xy, target_vel, target_age, t_flight)

    if len(opp_xy) > 0:
        o_cv_04 = _cv_pos(opp_xy, opp_vel, opp_age, 0.4)
        o_cv_10 = _cv_pos(opp_xy, opp_vel, opp_age, 1.0)
        o_cv_arr = _cv_pos(opp_xy, opp_vel, opp_age, t_flight)

        dl_04, _ = point_to_segment_dist(o_cv_04, ego_pos, t_cv_04)
        dl_10, _ = point_to_segment_dist(o_cv_10, ego_pos, t_cv_10)
        dl_arr, proj_arr = point_to_segment_dist(o_cv_arr, ego_pos, t_cv_arr)

        dr_04 = float(np.min(np.linalg.norm(o_cv_04 - t_cv_04[None, :], axis=-1)))
        dr_10 = float(np.min(np.linalg.norm(o_cv_10 - t_cv_10[None, :], axis=-1)))
        dr_arr = float(np.min(np.linalg.norm(o_cv_arr - t_cv_arr[None, :], axis=-1)))

        min_dl_04 = float(np.min(dl_04))
        min_dl_10 = float(np.min(dl_10))
        min_dl_arr = float(np.min(dl_arr))
        n_occ_15_arr = float(np.sum(dl_arr <= 1.5))
        n_occ_30_arr = float(np.sum(dl_arr <= 3.0))

        # Dynamic intercept margin along flight
        seg_len = float(np.linalg.norm(t_cv_arr - ego_pos))
        b_times = np.maximum(proj_arr * seg_len / PASS_BALL_SPEED_MPS, 0.1)
        # Distance from each opponent's last_xy + age*vel to projected intercept point
        o_now_est = _cv_pos(opp_xy, opp_vel, opp_age, 0.0)
        intercept_pts = ego_pos[None, :] + proj_arr[:, None] * (t_cv_arr - ego_pos)[None, :]
        d_to_int = np.linalg.norm(o_now_est - intercept_pts, axis=-1)
        dyn_margin = float(np.min(d_to_int / DEFENDER_MAX_REACH_SPEED_MPS - b_times))
    else:
        min_dl_04 = min_dl_10 = min_dl_arr = 25.0
        dr_04 = dr_10 = dr_arr = 25.0
        n_occ_15_arr = n_occ_30_arr = 0.0
        dyn_margin = 3.0

    cv_extra = np.array(
        [
            t_flight / 2.0,
            min(min_dl_04, 25.0) / 15.0,
            min(min_dl_10, 25.0) / 15.0,
            min(min_dl_arr, 25.0) / 15.0,
            min(dr_04, 25.0) / 15.0,
            min(dr_10, 25.0) / 15.0,
            min(dr_arr, 25.0) / 15.0,
            n_occ_15_arr / 3.0,
            n_occ_30_arr / 5.0,
            np.clip(dyn_margin, -3.0, 3.0),
        ],
        dtype=np.float32,
    )
    x_cv = np.concatenate([x_ls, cv_extra], axis=0)  # 26 + 10 = 36 dims
    return x_vis, x_ls, x_cv


def extract_pass_rows_for_match(
    meta: MatchMeta,
    periods: dict[int, PeriodTrack],
    pass_events: list[dict],
    mode: HeadingMode = "movement_causal",
    lead_frames: int = 0,
) -> dict:
    """Extract causal pass-level tensors, evaluator strata, and simultaneous option tensors."""
    x_vis_list, x_ls_list, x_cv_list, x_priv_list = [], [], [], []
    seqs, queries = [], []
    ego_pos_list, targ_pos_list, targ_vel_list = [], [], []
    opp_cv04_list, opp_cv10_list, opp_valid_list = [], [], []
    labels, blocks, event_ids = [], [], []
    hidden_threat_flags, corridor_ages = [], []
    has_head_pose_flags = []

    # Option-level arrays for secondary multi-option ranking evaluation
    opt_groups = []

    for ev in pass_events:
        pt = periods[ev["period"]]
        fi = ev["fi"] - lead_frames
        if fi < 10 or fi >= pt.n_frames:
            continue
        p_idx = ev["passer_idx"]
        t_idx = ev["target_idx"]
        if not np.isfinite(pt.xy[p_idx, fi]).all():
            continue

        snap = build_causal_memory_snapshot(meta, pt, p_idx, fi, mode=mode)
        if not snap["known_now"][t_idx]:
            # If target was never seen in last 15s, still evaluate with fallback position in front of ego
            t_xy = snap["ego_pos"] + np.array([12.0, 0.0], dtype=np.float32)
            t_vel = np.zeros(2, dtype=np.float32)
            t_vis = False
            t_age = 15.0
        else:
            t_xy = snap["last_xy"][t_idx]
            t_vel = snap["last_vel"][t_idx]
            t_vis = bool(snap["vis_now"][t_idx])
            t_age = float(snap["age_s_now"][t_idx])

        opp_known = np.flatnonzero((meta.team_ids != ev["team_id"]) & snap["known_now"])
        x_vis, x_ls, x_cv = _lane_kinematic_features(
            snap["ego_pos"],
            snap["ego_vel"],
            snap["ball_now"],
            snap["ball_vel"],
            snap["ball_known"],
            t_xy,
            t_vel,
            t_vis,
            t_age,
            snap["last_xy"][opp_known],
            snap["last_vel"][opp_known],
            snap["vis_now"][opp_known],
            snap["age_s_now"][opp_known],
        )

        # Privileged omniscient diagnostic features (strictly separate!)
        snap_priv = build_causal_memory_snapshot(meta, pt, p_idx, fi, mode="privileged_full")
        priv_opp = np.flatnonzero((meta.team_ids != ev["team_id"]) & snap_priv["known_now"])
        t_xy_true = snap_priv["last_xy"][t_idx] if snap_priv["known_now"][t_idx] else t_xy
        t_vel_true = snap_priv["last_vel"][t_idx] if snap_priv["known_now"][t_idx] else t_vel
        _, _, x_priv = _lane_kinematic_features(
            snap_priv["ego_pos"],
            snap_priv["ego_vel"],
            snap_priv["ball_now"],
            snap_priv["ball_vel"],
            snap_priv["ball_known"],
            t_xy_true,
            t_vel_true,
            True,
            0.0,
            snap_priv["last_xy"][priv_opp],
            snap_priv["last_vel"][priv_opp],
            snap_priv["vis_now"][priv_opp],
            snap_priv["age_s_now"][priv_opp],
        )

        # Evaluator-only ground-truth hidden-threat stratum assignment at fi
        if len(priv_opp) > 0 and snap_priv["known_now"][t_idx]:
            true_opp_xy = snap_priv["last_xy"][priv_opp]
            d_true_lane, _ = point_to_segment_dist(true_opp_xy, snap_priv["ego_pos"], t_xy_true)
            nearest_true_opp = int(priv_opp[int(np.argmin(d_true_lane))])
            is_hidden = not bool(snap["vis_now"][nearest_true_opp])
            c_age = float(snap["age_s_now"][nearest_true_opp])
        else:
            is_hidden = False
            c_age = 0.0

        # SSL query & K_OPP CV arrays
        q_vec, _, _ = build_teammate_query_features(snap, t_xy, t_vel, t_vis, t_age)
        o_cv04 = np.zeros((K_OPP, 2), dtype=np.float32)
        o_cv10 = np.zeros((K_OPP, 2), dtype=np.float32)
        o_val = np.zeros(K_OPP, dtype=bool)
        for k_i, oidx in enumerate(snap["opp_order"]):
            lxy = snap["last_xy"][oidx]
            lvel = snap["last_vel"][oidx]
            age_k = float(snap["age_s_now"][oidx])
            o_cv04[k_i] = np.clip(lxy + lvel * (age_k + 0.4), [-54.0, -35.0], [54.0, 35.0])
            o_cv10[k_i] = np.clip(lxy + lvel * (age_k + 1.0), [-54.0, -35.0], [54.0, 35.0])
            o_val[k_i] = True

        x_vis_list.append(x_vis)
        x_ls_list.append(x_ls)
        x_cv_list.append(x_cv)
        x_priv_list.append(x_priv)
        seqs.append(snap["seq_feat"])
        queries.append(q_vec)
        ego_pos_list.append(snap["ego_pos"])
        targ_pos_list.append(t_xy)
        targ_vel_list.append(t_vel)
        opp_cv04_list.append(o_cv04)
        opp_cv10_list.append(o_cv10)
        opp_valid_list.append(o_val)
        labels.append(ev["incomplete"])
        blocks.append(ev["block_60s"])
        event_ids.append(ev["event_id"])
        hidden_threat_flags.append(is_hidden)
        corridor_ages.append(c_age)
        has_hp = pt.head_az_10hz is not None and bool(np.isfinite(pt.head_az_10hz[p_idx, fi]))
        has_head_pose_flags.append(has_hp)

        # Simultaneous candidate option group (when >=2 tracked options and +0.8s future exists)
        cands = ev["candidate_options"]
        if lead_frames == 0 and len(cands) >= 2 and fi + 8 < pt.n_frames:
            sign = snap["attack_sign"]
            opp_fut_raw = pt.xy[:, fi + 8]
            valid_fut_opp = np.flatnonzero((meta.team_ids != ev["team_id"]) & np.isfinite(opp_fut_raw[:, 0]))
            if len(valid_fut_opp) > 0:
                opp_fut = opp_fut_raw[valid_fut_opp].astype(np.float32) * float(sign)
                opt_vis_f, opt_ls_f, opt_cv_f, opt_q, opt_tpos, opt_tvel, opt_safe = [], [], [], [], [], [], []
                for c in cands:
                    oidx = c["player_idx"]
                    tm_fut_raw = pt.xy[oidx, fi + 8]
                    if not np.isfinite(tm_fut_raw).all() or not snap["known_now"][oidx]:
                        continue
                    tm_fut = tm_fut_raw.astype(np.float32) * float(sign)
                    d_fut, _ = point_to_segment_dist(opp_fut, snap["ego_pos"], tm_fut)
                    is_unblocked = int(float(np.min(d_fut)) > 1.8)
                    ox = snap["last_xy"][oidx]
                    ov = snap["last_vel"][oidx]
                    ovis = bool(snap["vis_now"][oidx])
                    oage = float(snap["age_s_now"][oidx])
                    fv, fl, fc = _lane_kinematic_features(
                        snap["ego_pos"], snap["ego_vel"], snap["ball_now"], snap["ball_vel"], snap["ball_known"],
                        ox, ov, ovis, oage,
                        snap["last_xy"][opp_known], snap["last_vel"][opp_known],
                        snap["vis_now"][opp_known], snap["age_s_now"][opp_known],
                    )
                    oq, _, _ = build_teammate_query_features(snap, ox, ov, ovis, oage)
                    opt_vis_f.append(fv)
                    opt_ls_f.append(fl)
                    opt_cv_f.append(fc)
                    opt_q.append(oq)
                    opt_tpos.append(ox)
                    opt_tvel.append(ov)
                    opt_safe.append(is_unblocked)
                # Keep discordant multi-option scenes (at least one safe and one blocked option)
                if len(opt_safe) >= 2 and 0 < sum(opt_safe) < len(opt_safe):
                    opt_groups.append({
                        "row_idx": len(labels) - 1,
                        "block_60s": ev["block_60s"],
                        "x_vis": np.stack(opt_vis_f),
                        "x_ls": np.stack(opt_ls_f),
                        "x_cv": np.stack(opt_cv_f),
                        "queries": np.stack(opt_q),
                        "tpos": np.stack(opt_tpos),
                        "tvel": np.stack(opt_tvel),
                        "safe": np.array(opt_safe, dtype=np.int32),
                    })

    return {
        "match_id": meta.match_id,
        "x_vis": np.stack(x_vis_list).astype(np.float32),
        "x_ls": np.stack(x_ls_list).astype(np.float32),
        "x_cv": np.stack(x_cv_list).astype(np.float32),
        "x_priv": np.stack(x_priv_list).astype(np.float32),
        "seq": np.stack(seqs).astype(np.float32),
        "query": np.stack(queries).astype(np.float32),
        "ego_pos": np.stack(ego_pos_list).astype(np.float32),
        "targ_pos": np.stack(targ_pos_list).astype(np.float32),
        "targ_vel": np.stack(targ_vel_list).astype(np.float32),
        "opp_cv04": np.stack(opp_cv04_list).astype(np.float32),
        "opp_cv10": np.stack(opp_cv10_list).astype(np.float32),
        "opp_valid": np.stack(opp_valid_list),
        "y": np.array(labels, dtype=np.int32),
        "blocks": np.array(blocks),
        "event_ids": event_ids,
        "hidden_threat": np.array(hidden_threat_flags, dtype=bool),
        "corridor_age_s": np.array(corridor_ages, dtype=np.float32),
        "has_head_pose": np.array(has_head_pose_flags, dtype=bool),
        "option_groups": opt_groups,
    }


def concat_match_dicts(dicts: list[dict]) -> dict:
    out: dict = {}
    array_keys = (
        "x_vis", "x_ls", "x_cv", "x_priv", "seq", "query",
        "ego_pos", "targ_pos", "targ_vel", "opp_cv04", "opp_cv10",
        "opp_valid", "y", "blocks", "hidden_threat", "corridor_age_s", "has_head_pose",
    )
    for k in array_keys:
        out[k] = np.concatenate([d[k] for d in dicts], axis=0)
    out["match_ids"] = np.concatenate([np.full(len(d["y"]), d["match_id"], dtype=np.int64) for d in dicts])
    # Re-index option_groups to global row_idx
    opt_all = []
    offset = 0
    for d in dicts:
        for g in d["option_groups"]:
            g_copy = dict(g)
            g_copy["row_idx"] = g["row_idx"] + offset
            opt_all.append(g_copy)
        offset += len(d["y"])
    out["option_groups"] = opt_all
    return out


def _logit(p: np.ndarray) -> np.ndarray:
    p_c = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p_c / (1.0 - p_c))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def fit_temperature_scaler(probs: np.ndarray, y: np.ndarray) -> float:
    logits = _logit(probs)

    def obj(temp: float) -> float:
        scaled = _sigmoid(logits / temp)
        return float(log_loss(y, scaled, labels=[0, 1]))

    res = minimize_scalar(obj, bounds=(0.35, 4.0), method="bounded")
    return float(res.x) if res.success else 1.0


def apply_temperature(probs: np.ndarray, temp: float) -> np.ndarray:
    return _sigmoid(_logit(probs) / temp)


def fit_select_hgb_probe(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_dev: np.ndarray,
    y_dev: np.ndarray,
    seed: int = 20261203,
) -> tuple[HistGradientBoostingClassifier, float, dict]:
    """Select HGB regularization & temperature strictly on DEV NLL, never touching test."""
    candidates = [
        {"max_depth": 3, "min_samples_leaf": 40, "l2_regularization": 3.0, "learning_rate": 0.05, "max_iter": 140},
        {"max_depth": 4, "min_samples_leaf": 30, "l2_regularization": 2.0, "learning_rate": 0.05, "max_iter": 160},
        {"max_depth": 3, "min_samples_leaf": 60, "l2_regularization": 6.0, "learning_rate": 0.04, "max_iter": 140},
    ]
    best_nll = float("inf")
    best_clf = None
    best_temp = 1.0
    best_cfg = None

    for cfg in candidates:
        clf = HistGradientBoostingClassifier(random_state=seed, **cfg)
        clf.fit(X_fit, y_fit)
        raw_dev = clf.predict_proba(X_dev)[:, 1]
        temp = fit_temperature_scaler(raw_dev, y_dev)
        cal_dev = apply_temperature(raw_dev, temp)
        nll = float(log_loss(y_dev, cal_dev, labels=[0, 1]))
        if nll < best_nll:
            best_nll = nll
            best_clf = clf
            best_temp = temp
            best_cfg = cfg

    assert best_clf is not None and best_cfg is not None
    return best_clf, best_temp, {"selected_hgb": best_cfg, "temperature": round(best_temp, 4), "dev_nll": round(best_nll, 5)}


def compute_ece(y: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    if n == 0:
        return 0.0
    for b_i in range(n_bins):
        lo, hi = bins[b_i], bins[b_i + 1]
        mask = (probs >= lo) & (probs <= hi if b_i == n_bins - 1 else probs < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(probs[mask])) - float(np.mean(y[mask])))
    return float(ece)


def evaluate_predictions(y: np.ndarray, probs: np.ndarray) -> dict:
    if len(y) == 0 or len(np.unique(y)) < 2:
        return {"n": int(len(y)), "positives": int(np.sum(y)), "prevalence": float(np.mean(y)) if len(y) else 0.0}
    return {
        "n": int(len(y)),
        "positives": int(np.sum(y)),
        "prevalence": float(np.mean(y)),
        "ap": float(average_precision_score(y, probs)),
        "roc_auc": float(roc_auc_score(y, probs)),
        "brier": float(brier_score_loss(y, probs)),
        "nll": float(log_loss(y, probs, labels=[0, 1])),
        "ece": compute_ece(y, probs),
    }


def paired_block_bootstrap(
    y: np.ndarray,
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    blocks: np.ndarray,
    n_boot: int = 2000,
    seed: int = 20261203,
) -> dict:
    """Paired 60-second temporal-block bootstrap for (arm_a - arm_b) on AP, Brier, and NLL."""
    uniq_blocks, inv = np.unique(blocks, return_inverse=True)
    n_b = len(uniq_blocks)
    block_indices = [np.flatnonzero(inv == i) for i in range(n_b)]

    obs_ap = float(average_precision_score(y, probs_a) - average_precision_score(y, probs_b))
    obs_brier = float(brier_score_loss(y, probs_a) - brier_score_loss(y, probs_b))
    obs_nll = float(log_loss(y, probs_a, labels=[0, 1]) - log_loss(y, probs_b, labels=[0, 1]))

    rng = np.random.default_rng(seed)
    ap_diffs, brier_diffs, nll_diffs = [], [], []
    for _ in range(n_boot):
        sampled = rng.integers(0, n_b, size=n_b)
        idx = np.concatenate([block_indices[j] for j in sampled])
        yb = y[idx]
        if len(np.unique(yb)) < 2:
            continue
        pa, pb = probs_a[idx], probs_b[idx]
        ap_diffs.append(float(average_precision_score(yb, pa) - average_precision_score(yb, pb)))
        brier_diffs.append(float(brier_score_loss(yb, pa) - brier_score_loss(yb, pb)))
        nll_diffs.append(float(log_loss(yb, pa, labels=[0, 1]) - log_loss(yb, pb, labels=[0, 1])))

    return {
        "n_rows": int(len(y)),
        "n_blocks": int(n_b),
        "ap_diff": obs_ap,
        "ap_ci95": [float(q) for q in np.quantile(ap_diffs, [0.025, 0.975])],
        "brier_diff": obs_brier,
        "brier_ci95": [float(q) for q in np.quantile(brier_diffs, [0.025, 0.975])],
        "nll_diff": obs_nll,
        "nll_ci95": [float(q) for q in np.quantile(nll_diffs, [0.025, 0.975])],
    }


def score_option_groups(
    dataset: dict,
    clf: HistGradientBoostingClassifier,
    temp: float,
    arm_type: str,
    ssl_models: list[CausalBeliefSSLNet] | None = None,
    include_rel: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-scene top1_safe accuracy array and blocks on discordant multi-option scenes."""
    groups = dataset["option_groups"]
    top1_hits = []
    blocks = []
    for g in groups:
        ridx = g["row_idx"]
        M = len(g["safe"])
        if arm_type == "visible_only":
            X = g["x_vis"]
        elif arm_type == "last_seen":
            X = g["x_ls"]
        elif arm_type == "cv_physics":
            X = g["x_cv"]
        elif arm_type == "ssl_hybrid":
            assert ssl_models is not None
            seq_rep = np.repeat(dataset["seq"][ridx : ridx + 1], M, axis=0)
            ep_rep = np.repeat(dataset["ego_pos"][ridx : ridx + 1], M, axis=0)
            c04_rep = np.repeat(dataset["opp_cv04"][ridx : ridx + 1], M, axis=0)
            c10_rep = np.repeat(dataset["opp_cv10"][ridx : ridx + 1], M, axis=0)
            val_rep = np.repeat(dataset["opp_valid"][ridx : ridx + 1], M, axis=0)
            ssl_f_list = [
                extract_ssl_forecast_features(
                    m, seq_rep, g["queries"], ep_rep, g["tpos"], g["tvel"],
                    c04_rep, c10_rep, val_rep, include_relational_head=include_rel
                )
                for m in ssl_models
            ]
            ssl_f = np.mean(ssl_f_list, axis=0)
            X = np.concatenate([g["x_cv"], ssl_f], axis=-1)
        else:
            raise ValueError(arm_type)

        risk = apply_temperature(clf.predict_proba(X)[:, 1], temp)
        best_opt = int(np.argmin(risk))  # choose option with lowest predicted interception/incompletion risk
        top1_hits.append(int(g["safe"][best_opt]))
        blocks.append(g["block_60s"])

    return np.array(top1_hits, dtype=np.float64), np.array(blocks)
