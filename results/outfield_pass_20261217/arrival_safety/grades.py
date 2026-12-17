"""Retrospective arrival and synchronous path geometry on the factual timeline.

The receiver's later position and measured defender movements belong only in
grading. A straight constant-speed ground pass ignores launch type, control,
reaction, reach and how players would respond to a different choice. Distances
measure proximity to player centres, and cannot establish actual interceptions.
"""
import numpy as np
from horizon_check import grade as arrival_grade

NAMES = ("clear", "chain25", "chain35", "path07", "path18",
         "clear_early", "chain25_early", "chain35_early",
         "clear_late", "chain25_late", "chain35_late")


def _path_gap(start, end, tracks):
    """Minimum simultaneous gap, including between consecutive 10 Hz frames.

    In coordinates relative to the ball, each defender traces a segment per
    frame interval. Project the origin onto each segment and clamp to [0,1].
    """
    ball = np.linspace(start, end, tracks.shape[1], dtype=float)
    relative = tracks - ball
    left = relative[:, :-1, :]
    step = np.diff(relative, axis=1)
    denom = np.einsum("ijk,ijk->ij", step, step)
    numer = -np.einsum("ijk,ijk->ij", left, step)
    u = np.divide(numer, denom, out=np.zeros_like(numer), where=denom > 0)
    nearest = left + np.clip(u, 0., 1.)[:, :, None] * step
    return np.sqrt(np.einsum("ijk,ijk->ij", nearest, nearest).min())


def grade(meta, pt, actor, fi, j, distance, clock):
    """Return binary floats in NAMES order, with unavailable grades as NaN.

    Clock maps metres to integer frames. Timing perturbations shift each leg
    by two frames, including a fresh measurement of all teammate distances at
    the shifted first arrival. Only the nominal first leg gets a path grade.
    """
    out = np.full(len(NAMES), np.nan)
    if fi < 0 or fi >= pt.n_frames or not np.isfinite(distance) or distance < 0:
        return out

    def frames(length, offset=0):
        # Cast before subtraction so a one-frame unsigned duration cannot wrap.
        return np.maximum(1, np.asarray(clock(length), dtype=np.intp) + offset)

    args = meta, pt, actor, fi, j, distance
    out[:3] = arrival_grade(*args, frames)
    out[5:8] = arrival_grade(*args, lambda d: frames(d, -2))
    out[8:] = arrival_grade(*args, lambda d: frames(d, 2))
    if np.isfinite(out[0]):
        # The arrival grade has already required identical 11-a-side lineups
        # with both coordinates finite from release through the first arrival.
        arrival = fi + int(frames(distance))
        defenders = (meta.team_ids != meta.team_ids[actor]) & np.isfinite(pt.xy[:, fi]).all(axis=1)
        gap = _path_gap(pt.xy[actor, fi].astype(float), pt.xy[j, arrival].astype(float),
                        pt.xy[defenders, fi:arrival+1])
        out[3:5] = gap > .7, gap > 1.8
    return out
