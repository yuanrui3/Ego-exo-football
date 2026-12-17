"""Release-only projections for an already supported teammate menu at 10 Hz.

The old lane and arrival measures freeze all players at a common future instant
and measure distance to the entire segment. Path instead compares defender and
ball at the same instant throughout a constant-speed trip to the moving target.
All distances are metres, ages are seconds. No offside or control judgment.
"""
import numpy as np

from dataset import observe


_NAMES = ("distance", "lane", "frames", "arrival", "path", "inside",
          "arrival_early", "path_early", "inside_early",
          "arrival_late", "path_late", "inside_late", "opponents", "age_s", "opponent_age_s")


def _gaps(start, end, defenders, velocities, seconds):
    """Broadcast end (..., 2), seconds (...) against defenders (K, 2)."""
    travel = seconds[..., None, None] * velocities
    delta = (end - start)[..., None, :]
    future = defenders + travel
    # Same clamped segment and degenerate fallback as point_to_segment_dist.
    denom = (delta ** 2).sum(axis=-1)
    dot = ((future - start) * delta).sum(axis=-1)
    u = np.divide(dot, denom, out=np.zeros_like(dot), where=denom >= 1e-8)
    closest = start + np.clip(u, 0., 1.)[..., None] * delta
    arrival = np.linalg.norm(future - closest, axis=-1).min(axis=-1)

    # At fraction f of the trip the separation is offset + f * change.
    # Minimize its squared norm for each defender, including both endpoints.
    offset, change = defenders - start, travel - delta
    denom = (change ** 2).sum(axis=-1)
    dot = -(offset * change).sum(axis=-1)
    f = np.divide(dot, denom, out=np.zeros_like(dot), where=denom > 0)
    gap = offset + np.clip(f, 0., 1.)[..., None] * change
    return arrival, np.linalg.norm(gap, axis=-1).min(axis=-1)


def features(meta, pt, actor, fi, receivers, clock):
    """Preserve the caller's order. Reject unsupported queries without dropping rows.

    The supplied clock maps the estimated release distance vector to positive
    frame counts. The early time is floored at one frame. Out-of-bounds
    projections at the new times are flagged and retained without clipping.
    """
    ids = np.asarray(receivers)
    if ids.ndim != 1:
        raise ValueError("Expected one-dimensional receiver indices")
    if not ids.size:
        return {k: np.empty(0, dtype=int if k == "frames" else float) for k in _NAMES}
    if (ids.dtype.kind not in "iu" or (ids < 0).any() or (ids >= len(meta.team_ids)).any()
            or (ids == actor).any()):
        raise ValueError("Invalid receiver indices")
    if fi < 0 or not pt.is_detected[actor, fi] or not np.isfinite(pt.xy[actor, fi]).all():
        raise ValueError("Passer unsupported at release")
    state = observe(meta, pt, actor, fi)
    own = meta.team_ids == meta.team_ids[actor]
    age = state["age_s_now"].astype(float)
    recent = state["known_now"] & (age <= 1.)
    opp = recent & ~own
    if not opp.any() or not (own & recent)[ids].all():
        raise ValueError("Missing recent opposition or unsupported receiver")

    def current(index):
        velocity = state["last_vel"][index].astype(float)
        return state["last_xy"][index] + velocity * age[index, None], velocity

    start = state["ego_pos"].astype(float)
    now, v = current(ids)
    d, dv = current(opp)
    half = np.array([meta.pitch_length, meta.pitch_width]) / 2
    if (np.abs(now) > half).any() or (np.abs(now + .8 * v) > half).any():
        raise ValueError("Receiver outside original menu bounds")
    distance = np.linalg.norm(now - start, axis=-1)
    frames = np.asarray(clock(distance.copy()))
    if (frames.shape != distance.shape or frames.dtype.kind not in "iuf" or not np.isfinite(frames).all()
            or (frames < 1).any() or (frames != np.floor(frames)).any()):
        raise ValueError("Clock must return one positive integer frame count per receiver")
    frames = frames.astype(np.int64)
    times = np.stack((np.full_like(frames, 8), frames, np.maximum(1, frames - 2), frames + 2)) / 10.
    end = now + times[..., None] * v
    arrival, path = _gaps(start, end, d, dv, times)
    inside = (np.abs(end) <= half).all(axis=-1).astype(float)
    result = dict(distance=distance, lane=arrival[0], frames=frames)
    for i, suffix in enumerate(("", "_early", "_late"), start=1):
        result["arrival" + suffix] = arrival[i]
        result["path" + suffix] = path[i]
        result["inside" + suffix] = inside[i]
    result.update(opponents=np.full(len(ids), opp.sum(), dtype=float),
                  age_s=age[ids], opponent_age_s=np.full(len(ids), age[opp].mean()))
    if not np.isfinite(list(result.values())).all():
        raise ValueError("Non-finite projection")
    return result
