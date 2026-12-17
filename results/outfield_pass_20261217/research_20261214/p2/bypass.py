"""Endpoint geometry; all decision inputs are passed explicitly in attack-normalized metres."""
from __future__ import annotations

import numpy as np

EPS = 1e-6
SPEEDS = (10.0, 14.0, 18.0)


def goal_distance(xy, pitch_length):
    """Distance to the nearest point on the 7.32 m wide goal segment at +x."""
    xy = np.asarray(xy, dtype=float)
    return np.hypot(pitch_length / 2 - xy[..., 0], np.maximum(np.abs(xy[..., 1]) - 3.66, 0))


def bypass_count(start, end, opponents_start, opponents_end, pitch_length):
    """Count strict, identity-paired crossings. Caller must establish/mask identical rows."""
    start, end = np.asarray(start), np.asarray(end)
    a, b = np.asarray(opponents_start), np.asarray(opponents_end)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 2:
        raise ValueError("Expected matching [opponent, xy] arrays")
    if not (np.isfinite(start).all() and np.isfinite(end).all()
            and np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Missing endpoint or opponent coordinates")
    if end[0] < start[0] - EPS:
        return 0
    ahead = goal_distance(a, pitch_length) < goal_distance(start, pitch_length) - EPS
    behind = goal_distance(b, pitch_length) > goal_distance(end, pitch_length) + EPS
    return int(np.sum(ahead & behind))


def arrival_time(origin, receiver, velocity, speed):
    """First strictly positive constant-speed intercept, capped to the archived 0.2–2.2 s range."""
    offset = receiver - origin
    a = float(velocity @ velocity - speed ** 2)
    b = float(2 * (offset @ velocity))
    c = float(offset @ offset)
    if c < EPS:
        return 0.2
    if abs(a) < EPS:
        roots = [-c / b] if abs(b) > EPS else []
    else:
        disc = b * b - 4 * a * c
        roots = [(-b + s * np.sqrt(disc)) / (2 * a) for s in (-1, 1)] if disc >= 0 else []
    return float(np.clip(min((t for t in roots if t > 0), default=2.2), 0.2, 2.2))


def forecast(origin, target_now, target_vel, defenders_now, defenders_vel, length, width):
    """Scenario mean conditional on a completed pass. An off-pitch receiver earns zero."""
    counts, outside = [], []
    for speed in SPEEDS:
        t = arrival_time(origin, target_now, target_vel, speed)
        end = target_now + t * target_vel
        off_pitch = bool(abs(end[0]) > length / 2 or abs(end[1]) > width / 2)
        outside.append(off_pitch)
        counts.append(0 if off_pitch else bypass_count(
            origin, end, defenders_now, defenders_now + t * defenders_vel, length
        ))
    return float(np.mean(counts)), float(np.mean(outside))
