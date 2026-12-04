"""Deterministic, two-second shot-stop diagnostic; not a fitted shot model.

Metres, seconds, x=0 defended line. The point ball has linear horizontal
drag (s^-1), ballistic height and a perfectly inelastic first ground impact:
it then rolls with the same horizontal drag. No spin, bounce or post rebound.
A save requires both centres in the penalty box, horizontal separation at
most ``radius``, and ball height at most 2.40 m (fixed standing/hand reach).
A line crossing wins an exact tie with contact. Posts/bar are inside the mouth.
"""

import math
from dataclasses import dataclass

import numpy as np

from . import goalkeeper_real_geometry as rg


HORIZON = 2.0
GRAVITY = 9.81
GOAL_HEIGHT = 2.44
REACH_HEIGHT = 2.40
ACCEL = 8.0  # m/s², Euclidean acceleration and braking limit
FIRST_SPEED = 2.0  # m/s; at most 1 m of commanded displacement in rg.T1
EPS = 1e-10


def _vector(state, name, size):
    value = np.asarray(state[name], dtype=float)
    if value.shape != (size,) or not np.isfinite(value).all():
        raise ValueError(f"{name} must be a finite vector of length {size}")
    return value


def _decision(ball, velocity, keeper):
    # action_menu itself calls rg.intercept_target on the horizontal CV ray.
    menu, info = rg.action_menu(ball[:2], velocity[:2], keeper, rg.KEEPER_SPEED)
    zero = (0.0, 0.0)
    commands = {name: menu.get(name, zero) for name in rg.MENU}
    commands.update(lateral_left=(0.0, FIRST_SPEED), lateral_right=(0.0, -FIRST_SPEED))
    line_y_speed = 0.0
    if velocity[0] < 0 and ball[0] >= keeper[0] >= 0:
        time_to_plane = (keeper[0] - ball[0]) / velocity[0]
        offset = ball[1] + velocity[1] * time_to_plane - keeper[1]
        line_y_speed = float(np.clip(offset / rg.T1, -FIRST_SPEED, FIRST_SPEED))
    commands["line"] = (0.0, line_y_speed)
    intercept = "intercept" in menu and info["intercept_target"] is not None
    policies = {"hold": "hold", "time_to_ball": "intercept" if intercept else "hold",
                "shot_line": "line" if line_y_speed else "hold"}
    return commands, policies


def recommend(state: dict) -> dict:
    """Ordered cutoff-only baselines.

    time_to_ball uses the existing feasible CV intercept, otherwise hold.
    shot_line moves laterally toward the CV ray at the keeper's current x;
    it holds if already aligned or the incoming ray won't reach that plane.
    """
    _, policies = _decision(_vector(state, "ball", 3), _vector(state, "velocity", 3),
                            _vector(state, "keeper", 2))
    return policies


@dataclass(frozen=True)
class _Flight:
    ball: np.ndarray
    velocity: np.ndarray
    drag: float

    def at(self, times):
        travel = -np.expm1(-self.drag * times) / self.drag if self.drag else times
        xy = self.ball[:2] + travel[:, None] * self.velocity[:2]
        z = max(0.0, self.ball[2]) + times * (self.velocity[2] - 0.5 * GRAVITY * times)
        return np.column_stack((xy, np.maximum(0.0, z)))

    def crossing(self):
        """Exact first x=0 time within the horizon, not the next solver tick."""
        x, vx = self.ball[0], self.velocity[0]
        if x < 0:  # already past the line: classify at cutoff, never claim a save
            return 0.0
        if vx >= 0:
            return None
        travel = x / -vx
        if self.drag * travel >= 1:  # drag stops the ball short (or asymptotically)
            return None
        time = -math.log1p(-self.drag * travel) / self.drag if self.drag else travel
        return min(float(time), HORIZON) if time <= HORIZON + EPS else None

    def grid(self, end, dt, breaks):
        # Split the ballistic arc at the apex and both reach-height roots.
        # Height eligibility then cannot change twice inside an event segment.
        vz = self.velocity[2]
        disc = vz * vz + 2 * GRAVITY * (max(0.0, self.ball[2]) - REACH_HEIGHT)
        knots = [0.0, end, vz / GRAVITY, *breaks]
        if disc >= 0:
            root = math.sqrt(disc)
            knots.extend(((vz - root) / GRAVITY, (vz + root) / GRAVITY))
        return np.unique(np.clip(np.r_[np.arange(0.0, end, dt), knots], 0.0, end))


def _cap(x, y, limit):
    length = math.hypot(x, y)
    scale = limit / length if length > limit else 1.0
    return x * scale, y * scale


def _keeper_path(times, ball, start, velocity, command, latency):
    """Coast through latency, track first command until 0.5 s from cutoff,
    then pursue the current ball with the same controller for every action.
    Momentum may carry the keeper outside the box; that never permits a save.
    """
    x, y = start
    vx, vy = _cap(*velocity, rg.KEEPER_SPEED)
    path = np.empty((len(times), 2))
    path[0] = start
    for i, step in enumerate(np.diff(times)):
        t = times[i]
        if t < latency:
            want_x, want_y = vx, vy
        elif t < rg.T1:
            want_x, want_y = command
        else:
            dx, dy = ball[i, :2] - (x, y)
            want_x, want_y = _cap(dx / step, dy / step, rg.KEEPER_SPEED)
        dvx, dvy = _cap(want_x - vx, want_y - vy, ACCEL * step)
        ramp = math.hypot(dvx, dvy) / ACCEL
        vx, vy = vx + dvx, vy + dvy
        # Constant acceleration up to desired velocity, then coast.
        x += vx * step - 0.5 * dvx * ramp
        y += vy * step - 0.5 * dvy * ramp
        path[i + 1] = x, y
    return path


def _contact_time(times, ball, keeper, radius):
    """Earliest legal cylinder contact on the piecewise-linear path segments."""
    # Include the single cutoff point, even when no second observation exists.
    prev = np.maximum(0, np.arange(len(times)) - 1)
    lo, hi = np.zeros(len(times)), np.ones(len(times))
    for coord, lower, upper in ((ball[:, 0], 0, rg.BOX_X), (keeper[:, 0], 0, rg.BOX_X),
                                (ball[:, 1], -rg.BOX_Y, rg.BOX_Y),
                                (keeper[:, 1], -rg.BOX_Y, rg.BOX_Y),
                                (ball[:, 2], 0, REACH_HEIGHT)):
        start = coord[prev]
        delta = coord - start
        moving = delta != 0
        divisor = np.where(moving, delta, 1)
        a, b = (lower - start) / divisor, (upper - start) / divisor
        fixed_ok = (start >= lower - EPS) & (start <= upper + EPS)
        lo = np.maximum(lo, np.where(moving, np.minimum(a, b), 0))
        hi = np.minimum(hi, np.where(moving, np.maximum(a, b), np.where(fixed_ok, 1, -1)))

    # Intersect the remaining fraction interval with the horizontal reach disk.
    rel = ball[:, :2] - keeper
    start = rel[prev]
    delta = rel - start
    length = np.hypot(*delta.T)
    moving = length != 0
    divisor = np.where(moving, length, 1)
    ux, uy = (delta / divisor[:, None]).T
    x, y = start.T
    along = -(x * ux + y * uy)
    perp = np.where(moving, np.abs(x * uy - y * ux), np.hypot(x, y))
    half_chord = np.sqrt(np.maximum(0, (radius - perp) * (radius + perp)))
    lo = np.maximum(lo, np.where(moving, (along - half_chord) / divisor, 0))
    hi = np.minimum(hi, np.where(moving, (along + half_chord) / divisor, 1))
    hits = np.flatnonzero((perp <= radius + EPS) & (lo <= hi + EPS))
    if not len(hits):
        return None
    i = hits[0]
    return float(times[prev[i]] + lo[i] * (times[i] - times[prev[i]]))


def _label(times, ball, keeper, radius, crossing, fallback):
    contact = _contact_time(times, ball, keeper, radius)
    if contact is not None and (crossing is None or contact < crossing - EPS):
        return "save"
    return fallback


def _replay(observed, flight, end, dt, radius, crossing, outcome):
    if observed is None:
        return "missing_keeper"
    path = np.asarray(observed, dtype=float)
    if path.size == 0:
        return "missing_keeper"
    if path.ndim != 2 or path.shape[1] != 2 or len(path) > 51:
        raise ValueError("observed_keeper must have shape (<=51, 2) at 25 Hz")
    invalid = np.flatnonzero(~np.isfinite(path).all(axis=1))
    if len(invalid):
        path = path[:invalid[0]]  # an earlier save in a tracking gap cannot be ruled out
    if not len(path):
        return "missing_keeper"
    frames = np.arange(len(path)) / 25
    times = flight.grid(min(end, frames[-1]), dt, frames)
    keeper = np.column_stack([np.interp(times, frames, coord) for coord in path.T])
    fallback = outcome if frames[-1] >= end - EPS else "missing_keeper"
    return _label(times, flight.at(times), keeper, radius, crossing, fallback)


def evaluate(state: dict, observed_keeper, *, dt=0.01, drag=0.65, radius=1.0, latency=0.12) -> dict:
    """Roll out all actions from one cutoff, then separately score measured XY.

    Measured XY is an optional prefix of 0..51 samples at 25 Hz, starting at
    cutoff. Replay stops at the first missing sample; counterfactuals never
    see these samples. Lateral left is +y and forward is +x.
    No random draws or post-cutoff inputs to the decision. ``flight`` is the
    no-keeper outcome; ``hindsight_goal`` is the within-2-s goal indicator
    minimized over actions *for this episode*, not a selectable policy.
    ``unresolved`` means no modeled terminal event by 2 s, not a save.
    """
    finite = all(map(math.isfinite, (dt, drag, radius, latency)))
    if not finite or dt <= 0 or min(drag, radius, latency) < 0:
        raise ValueError("require finite dt > 0 and nonnegative drag, radius, latency")
    ball, velocity = _vector(state, "ball", 3), _vector(state, "velocity", 3)
    keeper, kv = _vector(state, "keeper", 2), _vector(state, "keeper_velocity", 2)
    commands, policies = _decision(ball, velocity, keeper)
    flight = _Flight(ball, velocity, drag)
    crossing = flight.crossing()
    end = HORIZON if crossing is None else crossing
    times = flight.grid(end, dt, [latency, rg.T1])
    positions = flight.at(times)
    outcome, y, z = "unresolved", None, None
    if crossing is not None:
        y, z = map(float, positions[-1, 1:])
        outcome = "goal" if abs(y) <= rg.GOAL_Y + EPS and z <= GOAL_HEIGHT + EPS else "off_target"
    actions = {}
    for name, command in commands.items():
        path = _keeper_path(times, positions, keeper, kv, command, latency)
        actions[name] = _label(times, positions, path, radius, crossing, outcome)
    return {
        "actions": actions, "policies": policies,
        "replay": _replay(observed_keeper, flight, end, dt, radius, crossing, outcome),
        "flight": {"outcome": outcome, "crossing_time": crossing, "crossing_y": y, "crossing_z": z},
        "hindsight_goal": min(int(label == "goal") for label in actions.values()),
    }
