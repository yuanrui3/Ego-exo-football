"""Build the archived 15-second memory and 30-step SSL inputs with alternative FoVs."""
from __future__ import annotations

import math
import numpy as np


def movement_headings(ego, ball, sign):
    """Earliest valid sample in [t-5,t), matching the archived baseline at crop edges."""
    n = len(ego)
    t = np.arange(n)
    valid = np.isfinite(ego).all(axis=1)
    first = np.minimum.accumulate(np.where(valid, t, n)[::-1])[::-1]
    previous = first[np.maximum(t - 5, 0)]
    delta = ego - ego[np.minimum(previous, n - 1)]
    ball_delta = ball[:, :2] - ego
    movement_ok = (previous < t) & (np.hypot(*delta.astype(float).T) >= 0.5)
    ball_ok = np.hypot(*ball_delta.astype(float).T) >= 0.25
    heading = np.where(ball_ok, np.arctan2(*ball_delta.astype(float).T[::-1]), 0.0 if sign > 0 else math.pi)
    return np.where(movement_ok, np.arctan2(*delta.astype(float).T[::-1]), heading).astype(np.float32)


def snapshot(meta, pt, actor_idx, fi, mode, prediction=None):
    sign = float(meta.attack_sign[pt.period][int(meta.team_ids[actor_idx])])
    lo = max(0, fi - 150)
    sl = slice(lo, fi + 1)
    xy = pt.xy[:, sl]
    ball = pt.ball_xyz[sl]
    ego = xy[actor_idx]
    players, length = xy.shape[:2]
    heading = movement_headings(ego, ball, sign)
    half = math.pi / 3
    if mode in ("head", "torso", "head_wide"):
        field = "head" if mode == "head_wide" else mode
        pred = prediction[field][actor_idx, sl]
        heading = np.where(np.isfinite(pred), pred, heading)
        if mode == "head_wide":
            kappa = np.nan_to_num(prediction["head_kappa"][actor_idx, sl], nan=0.0)
            half = np.deg2rad(60.0 + 30.0 / (1.0 + kappa))
    elif mode in ("head_causal_3d", "torso_causal_3d"):
        for field in ([pt.torso_az_10hz, pt.head_az_10hz] if mode == "head_causal_3d" else [pt.torso_az_10hz]):
            if field is not None:
                ref = field[actor_idx, sl]
                heading = np.where(np.isfinite(ref), ref, heading)
    elif mode not in ("movement_causal", "privileged_full"):
        raise ValueError(f"Unknown FoV {mode}")

    finite = np.isfinite(xy).all(axis=-1)
    seen = finite & finite[actor_idx]
    if mode != "privileged_full":
        offsets = xy - ego
        angle = np.arctan2(offsets[..., 1], offsets[..., 0]) - heading
        seen &= (np.linalg.norm(offsets, axis=-1) <= 50.0) & (np.abs(np.arctan2(np.sin(angle), np.cos(angle))) <= half)
    seen[actor_idx] = finite[actor_idx]
    # Pair each sighting with its predecessor. Then gather the state at the 30
    # requested sequence steps. Negative indices for unknown players are masked.
    t = np.arange(length)
    p = np.arange(players)[:, None]
    last = np.maximum.accumulate(np.where(seen, t, -1), axis=1)
    last_at = np.arange(length - 59, length, 2)
    step = np.maximum(last_at, 0)
    idx = last[:, step]
    known = (idx >= 0) & (last_at >= 0)
    observed = seen[:, step] & (last_at >= 0)
    prev = last[p, np.maximum(idx - 1, 0)]
    prev = np.where(idx > 0, prev, -1)
    gap = idx - prev
    position = xy[p, np.maximum(idx, 0)] * np.float32(sign)
    position[~known] = np.nan
    delta = position - xy[p, np.maximum(prev, 0)] * np.float32(sign)
    dt = (np.maximum(1, gap) * 0.1).astype(np.float32)
    velocity = delta / dt[..., None]
    speed = np.linalg.norm(velocity, axis=-1, keepdims=True)
    velocity *= np.minimum(1.0, 11.5 / np.maximum(speed, 1e-6))
    velocity[~(known & (prev >= 0) & (gap <= 6))] = 0
    age = np.minimum(15, np.where(known, (last_at - idx) * 0.1, 15)).astype(np.float32)
    ep, ev = position[actor_idx], velocity[actor_idx]
    present = known[actor_idx]
    team = meta.team_ids == meta.team_ids[actor_idx]
    distance = np.linalg.norm(position[:, -1] - ep[-1], axis=1)

    def nearest(mask, count):
        candidates = np.flatnonzero(mask & known[:, -1])
        return candidates[np.argsort(distance[candidates])[:count]]

    opp = nearest(~team, 6)
    tm = nearest(team & ~meta.is_gk & (np.arange(players) != actor_idx), 4)
    # Match the archived double-precision ball rotation and its float32 output.
    ball = ball.astype(np.float64)
    ball[:, :2] *= sign
    ball_good = np.isfinite(ball).all(axis=1)
    recent_ball = t[(t > max(-1, length - 15)) & ball_good]
    ball_now = np.zeros(3, dtype=np.float32)
    ball_vel = np.zeros(3, dtype=np.float32)
    if recent_ball.size:
        b = recent_ball[-1]
        ball_now = ball[b].astype(np.float32)
        previous = t[(t >= b - 3) & (t < b) & ball_good]
        if previous.size:
            k = previous[0]
            ball_vel = ((ball[b] - ball[k]) / ((b - k) * 0.1)).astype(np.float32)
    rotated = np.arctan2(np.sin(heading) * sign, np.cos(heading) * sign)
    seq = np.zeros((30, 88), dtype=np.float32)
    seq[:, :2] = ep / np.array([52.5, 34.0], dtype=np.float32)
    seq[:, 2:4] = ev / 10.0
    seq[:, 4] = np.cos(rotated[step].astype(float))
    seq[:, 5] = np.sin(rotated[step].astype(float))
    seen_ball = ball_good[step]
    seq[seen_ball, 6:8] = np.clip((ball[step[seen_ball], :2].astype(np.float32) - ep[seen_ball]) / 30, -3, 3)
    seq[seen_ball, 8] = np.clip(ball[step[seen_ball], 2] / 5, -1, 4)
    moving_ball = seen_ball & (last_at >= 2) & ball_good[np.maximum(step - 2, 0)]
    ticks = step[moving_ball]
    seq[moving_ball, 9:12] = np.clip((ball[ticks] - ball[ticks - 2]) * 0.2, -3, 3)

    for indices, start, stride in ((opp, 12, 8), (tm, 60, 7)):
        if not len(indices):
            continue
        rows = seq[:, start : start + stride * len(indices)].reshape(30, len(indices), stride)
        rel = (position[indices] - ep).transpose(1, 0, 2)
        rows[..., :2] = np.clip(rel / 30, -3, 3)
        rows[..., 2:4] = velocity[indices].transpose(1, 0, 2) / 10
        rows[..., 4] = observed[indices].T
        rows[..., 5] = age[indices].T / 5
        rows[..., 6] = 1.0
        if stride == 8:
            rows[..., 7] = np.clip(np.hypot(rel[..., 0], rel[..., 1]).astype(float) / 30, 0, 3)
        rows[~known[indices].T] = 0
    seq[~present] = 0
    return dict(attack_sign=sign, ego_pos=ep[-1], ego_vel=ev[-1], heading_rot=float(rotated[-1]),
                ball_now=ball_now, ball_vel=ball_vel, ball_known=bool(recent_ball.size),
                ball_detected=bool(pt.ball_detected[fi]), known_now=known[:, -1], vis_now=observed[:, -1],
                age_s_now=age[:, -1], last_xy=position[:, -1], last_vel=velocity[:, -1],
                opp_order=opp, tm_order=tm, seq_feat=seq)
