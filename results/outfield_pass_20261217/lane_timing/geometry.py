"""Continuous, planar defender/ball timing on piecewise-linear tracking intervals."""
import numpy as np


def _intervals(times_s, ball_xy):
    times = np.asarray(times_s, dtype=float)
    ball = np.asarray(ball_xy, dtype=float)
    if times.ndim != 1 or not np.isfinite(times).all() or (times < 0).any() or (np.diff(times) <= 0).any():
        raise ValueError("Expected strictly increasing, finite, non-negative times from release")
    if ball.shape != (len(times), 2) or np.isinf(ball).any():
        raise ValueError("Expected (time, 2) ball positions; use NaN for missing coordinates")
    # Include single samples as zero-duration intervals. This keeps isolated finite
    # observations without interpolating across missing frames.
    sample = np.arange(len(times))
    left, right = np.r_[sample, sample[:-1]], np.r_[sample, sample[1:]]
    return times, ball, left, right


def _ids(ids, count):
    result = list(range(count)) if ids is None else list(ids)
    if len(result) != count:
        raise ValueError("Expected one identifier per defender")
    return [item.item() if isinstance(item, np.generic) else item for item in result]


def _winner(values, at_time):
    valid = np.isfinite(values)
    if not valid.any():
        return None
    row, defender = np.nonzero(values == np.min(values[valid]))
    # Prefer the earliest instant, then original defender order on exact ties.
    first = np.lexsort((defender, at_time[row, defender]))[0]
    return int(row[first]), int(defender[first])


def potential_reach(times_s, ball_xy, defender_release_xy, defender_ids=None, speed_mps=6.5, radius_m=0.0):
    """Minimum defender arrival time minus ball time, with time measured from release.

    A defender starts at its tracked release position and may move in any direction
    immediately at up to speed_mps. radius_m is an additional contact radius. A
    non-positive margin means the ball enters a defender's expanding reach disk.
    time_s identifies the minimum-margin instant, which may follow first entry.
    defender_xy is the defender's release position. Returns None without valid pairs.
    """
    times, ball, left, right = _intervals(times_s, ball_xy)
    defenders = np.asarray(defender_release_xy, dtype=float)
    if defenders.ndim != 2 or defenders.shape[1] != 2 or np.isinf(defenders).any():
        raise ValueError("Expected (defender, 2) release positions")
    if not np.isfinite(speed_mps) or speed_mps <= 0 or not np.isfinite(radius_m) or radius_m < 0:
        raise ValueError("Expected a positive speed and non-negative contact radius")
    ids = _ids(defender_ids, len(defenders))
    start = ball[left]
    step = ball[right] - start
    span = times[right] - times[left]
    length = np.linalg.norm(step, axis=1)
    reach_distance = speed_mps * span
    fraction = np.ones((len(left), len(defenders)))

    # When the ball moves no faster than the defender, the margin cannot
    # increase, so the interval end attains the minimum. For faster ball motion
    # use coordinates along its segment: x is signed distance from the foot
    # of the defender's perpendicular, h is the perpendicular distance.
    fast = length > reach_distance
    if fast.any():
        unit = step[fast] / length[fast, None]
        relative = start[fast, None, :] - defenders
        x_start = np.einsum("sdc,sc->sd", relative, unit)
        height = np.abs(relative[:, :, 0] * unit[:, None, 1] - relative[:, :, 1] * unit[:, None, 0])
        ball_distance = length[fast]
        defender_distance = reach_distance[fast]
        denominator = np.sqrt((ball_distance - defender_distance) * (ball_distance + defender_distance))
        # Set the derivative of sqrt(h²+x²)/speed - t to zero. Inside the
        # contact disk the arrival time is zero, so its exit can be the minimum.
        stationary = height * (defender_distance / denominator)[:, None]
        disk_exit = np.sqrt(np.maximum(radius_m**2 - height**2, 0.0))
        x_minimum = np.maximum(stationary, disk_exit)
        fraction[fast] = np.clip((x_minimum - x_start) / ball_distance[:, None], 0.0, 1.0)

    positions = start[:, None, :] + fraction[:, :, None] * step[:, None, :]
    gap = np.linalg.norm(positions - defenders, axis=2)
    reach_time = np.maximum(gap - radius_m, 0.0) / speed_mps
    at_time = times[left, None] + fraction * span[:, None]
    margin = reach_time - at_time
    best = _winner(margin, at_time)
    if best is None:
        return None
    i, j = best
    return {"time_s": float(at_time[i, j]), "defender_index": j, "defender_id": ids[j],
            "ball_xy": positions[i, j].tolist(), "defender_xy": defenders[j].tolist(),
            "gap_m": float(gap[i, j]), "reach_time_s": float(reach_time[i, j]), "margin_s": float(margin[i, j])}


def tracked_proximity(times_s, ball_xy, defender_xy, defender_ids=None):
    """Closest simultaneous ball/defender positions along recorded tracking segments.

    xy arrays interpolate only between successive supplied samples with finite
    coordinates at both ends. defender_xy in the result is the defender position
    at time_s. Returns None without any valid pair.
    """
    times, ball, left, right = _intervals(times_s, ball_xy)
    tracked = np.asarray(defender_xy, dtype=float)
    if tracked.ndim != 3 or tracked.shape[0] != len(times) or tracked.shape[2] != 2 or np.isinf(tracked).any():
        raise ValueError("Expected (time, defender, 2) tracked defender positions")
    ids = _ids(defender_ids, tracked.shape[1])
    start = ball[left, None, :] - tracked[left]
    ball_step = ball[right] - ball[left]
    defender_step = tracked[right] - tracked[left]
    relative_step = ball_step[:, None, :] - defender_step
    squared_length = np.einsum("sdc,sdc->sd", relative_step, relative_step)
    slope = np.einsum("sdc,sdc->sd", start, relative_step)
    fraction = np.clip(np.divide(-slope, squared_length, out=np.zeros_like(slope), where=squared_length > 0), 0.0, 1.0)
    gap = np.linalg.norm(start + fraction[:, :, None] * relative_step, axis=2)
    at_time = times[left, None] + fraction * (times[right] - times[left])[:, None]
    best = _winner(gap, at_time)
    if best is None:
        return None
    i, j = best
    u = fraction[i, j]
    return {"time_s": float(at_time[i, j]), "defender_index": j, "defender_id": ids[j],
            "ball_xy": (ball[left[i]] + u * ball_step[i]).tolist(),
            "defender_xy": (tracked[left[i], j] + u * defender_step[i, j]).tolist(), "gap_m": float(gap[i, j])}
