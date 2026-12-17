"""Scenario features for one proposed pass, conditional on the supplied release state.

Coordinates are metres and velocities are m/s. Speeds and motion limits below
are hypotheses, not fitted player abilities. Nothing here reads actual flight,
intended receiver labels, the observed high-pass flag or post-release frames.
Both delivery styles are evaluated for every candidate. Equal scenario counts
describe sensitivity, not probabilities or a claim that the passer can execute
each kick. Pitch bounds and offside are outside this geometry calculation.
"""
import numpy as np

SPEEDS = (12., 16., 20., 24.)
DECEL = 2.0
GRAVITY = 9.81
HEAD_HEIGHT = 2.0
RUN = 6.5
LEAD = 1.2
REACTION = .20
ACCEL = 4.0
CONTACT = .70
MAX_STEP = .12

_SPEED = np.array(SPEEDS * 2)
_DRAG = np.repeat([DECEL, 0.], len(SPEEDS))
_LIMIT = np.r_[_SPEED[:4] / DECEL, 2 * _SPEED[4:] / GRAVITY]


def _capped(vel):
    speed = np.hypot(vel[..., 0], vel[..., 1])
    return vel * (RUN / np.maximum(speed, RUN))[..., None]


def _flights(relative, velocity):
    """Straight lead passes. A moving receiver continues for up to LEAD, then holds.

    The first four shots roll with constant deceleration until they stop. The
    last four are airborne, with constant horizontal speed and symmetric height
    z(t) = g*t*(T-t)/2. Limit launch elevation to 45 degrees, i.e. g*T/2 <= v.
    If the target is out of range we return a zero time and an explicit mask.
    """
    far = relative + LEAD * velocity
    dist = np.hypot(*far)
    feasible = (np.hypot(*relative) > 1e-8) & (dist <= _LIMIT * (_SPEED - .5 * _DRAG * _LIMIT))
    # Stable inverse of distance = speed*t - .5*drag*t² for a fixed endpoint.
    time = 2 * dist / (_SPEED + np.sqrt(np.maximum(0., _SPEED**2 - 2 * _DRAG * dist)))
    early = time < LEAD
    if early.any():
        # During the lead interval even the slowest ball exceeds RUN, so the
        # relative range equation is strictly increasing. It is also concave.
        # Newton from the left bracket converges to its unique first root.
        t = np.zeros_like(time)
        for _ in range(8):
            x = relative[0] + t * velocity[0]
            y = relative[1] + t * velocity[1]
            d = np.hypot(x, y)
            radial = (x * velocity[0] + y * velocity[1]) / np.maximum(d, 1e-12)
            t = np.clip(t + (d - t * (_SPEED - .5 * _DRAG * t)) /
                        (_SPEED - _DRAG * t - radial), 0., LEAD)
        time = np.where(early, t, time)
    time = np.where(feasible, time, 0.)
    aim = relative + np.minimum(time, LEAD)[:, None] * velocity
    return time, aim, feasible


def _windows(time):
    """Return two inclusive windows per shot, excluding unreachable aerial height."""
    half = .5 * time
    width = half.copy()
    # On a lofted pass, split at the height threshold on ascent/descent.
    width[4:] -= np.sqrt(np.maximum(0., half[4:]**2 - 2 * HEAD_HEIGHT / GRAVITY))
    n = max(1, int(np.ceil(width.max() / MAX_STEP)))
    start = np.stack([np.zeros_like(width), time - width], axis=1)
    return start[:, :, None] + width[:, None, None] * np.linspace(0., 1., n + 1)


def _clearance(time, aim, defenders, velocities):
    """Return planar reach slack, time of tightest point and arrival slack.

    Each defender coasts during reaction, then changes velocity linearly to
    any chosen vector u of norm <= RUN in tau=(RUN+|v|)/ACCEL seconds and
    holds u. This bounds acceleration even for a complete reversal. Integrating
    this velocity gives d + v*(t-h) + u*h. Over all u it is a disk, enlarged
    by CONTACT. Negative slack means contact is possible under this model.

    Minimize distance to that disk over each continuous linear interpolation
    interval, not just the grid points. Combined ball, centre and radius
    interpolation error is bounded by (DECEL+ACCEL)*MAX_STEP²/8 = 0.0108 m
    up to rounding. The airborne gap is never joined by an interval.
    """
    t = _windows(time)
    distance = t * (_SPEED[:, None, None] - .5 * _DRAG[:, None, None] * t)
    direction = aim / np.maximum(np.hypot(aim[:, 0], aim[:, 1]), 1e-12)[:, None]
    tau = (RUN + np.hypot(velocities[:, 0], velocities[:, 1])) / ACCEL
    s = np.maximum(t[..., None] - REACTION, 0.)
    h = np.minimum(s, tau)**2 / (2 * tau) + np.maximum(0., s - tau)
    coast = t[..., None] - h
    radius = CONTACT + RUN * h
    x, y = (distance[..., None] * direction[:, j, None, None, None]
            - defenders[:, j] - velocities[:, j] * coast for j in (0, 1))
    arrival = (np.hypot(x[:, 1, -1], y[:, 1, -1]) - radius[:, 1, -1]).min(axis=1)
    # In local coordinates (along, across) over a segment of length L,
    # minimize hypot(along + f*L, across) - f*dr for 0 <= f <= 1.
    # If dr >= L the distance cannot grow faster than the disk.
    dx, dy, dr = (a[:, :, 1:] - a[:, :, :-1] for a in (x, y, radius))
    x0, y0 = x[:, :, :-1], y[:, :, :-1]
    length2 = dx*dx + dy*dy
    denom = length2 - dr*dr
    stationary = dr * np.abs(x0*dy - y0*dx) / np.sqrt(np.maximum(denom, 1e-20))
    f = np.clip((stationary - x0*dx - y0*dy) / np.maximum(length2, 1e-20), 0., 1.)
    f[denom <= 0] = 1.
    slack = np.hypot(x0 + f*dx, y0 + f*dy) - radius[:, :, :-1] - f*dr
    winner = np.unravel_index(slack.reshape(len(time), -1).argmin(axis=1), slack.shape[1:])
    a, b, c = np.arange(len(time)), winner[0], winner[1]
    when = t[a, b, c] + f[a, *winner] * (t[a, b, c + 1] - t[a, b, c])
    return slack[a, *winner], when, arrival


def features(origin, receiver, velocity, defenders, defender_velocities):
    """Fixed ordered feature dictionary. All arrays refer to the same instant.

    Each style's reachable_share counts launch speeds able to reach the target.
    safe_share counts speeds also clearing all modeled defenders. Both use all
    four launch speeds as denominator. Other summaries are means over reachable
    speeds (spread is max minus min slack), or zero when none can reach.
    """
    origin, receiver, velocity, defenders, defender_velocities = (
        np.asarray(a, dtype=float) for a in (origin, receiver, velocity, defenders, defender_velocities))
    if (origin.shape != (2,) or receiver.shape != (2,) or velocity.shape != (2,)
            or defenders.ndim != 2 or defenders.shape[1] != 2 or not len(defenders)
            or defender_velocities.shape != defenders.shape
            or not all(np.isfinite(a).all() for a in
                       (origin, receiver, velocity, defenders, defender_velocities))):
        raise ValueError("Expected three finite xy vectors and matching nonempty defender matrices")
    relative = receiver - origin
    defenders = defenders - origin
    velocity, velocities = _capped(velocity), _capped(defender_velocities)
    unit = relative / max(1e-12, np.hypot(*relative))
    gaps = defenders - relative
    distances = np.hypot(gaps[:, 0], gaps[:, 1])
    j = distances.argmin()
    out = dict(motion_radial_mps=float(velocity @ unit),
               motion_lateral_mps=float(abs(unit[0] * velocity[1] - unit[1] * velocity[0])),
               motion_closing_mps=float(gaps[j] @ (velocity - velocities[j]) / max(distances[j], 1e-12)))
    time, aim, feasible = _flights(relative, velocity)
    margin, tightest, arrival = _clearance(time, aim, defenders, velocities)
    # Expected nearby pressure if opponents simply continue then hold. The
    # acceleration-based arrival margin above is the separate reach envelope.
    dr = defenders[None, :, :] + velocities * np.minimum(time, LEAD)[:, None, None] - aim[:, None, :]
    space = np.hypot(dr[:, :, 0], dr[:, :, 1]).min(axis=1)
    for prefix, sub in (("ground_", slice(0, 4)), ("air_", slice(4, 8))):
        valid = feasible[sub]
        values = margin[sub][valid]
        out[prefix + "reachable_share"] = len(values) / len(SPEEDS)
        out[prefix + "safe_share"] = float(np.count_nonzero(values > 0)) / len(SPEEDS)
        out[prefix + "margin_m"] = float(values.mean()) if len(values) else 0.
        out[prefix + "spread_m"] = float(np.ptp(values)) if len(values) else 0.
        for name, a in (("flight_s", time), ("tightest_s", tightest),
                        ("arrival_margin_m", arrival), ("receive_space_m", space)):
            out[prefix + name] = float(a[sub][valid].mean()) if len(values) else 0.
    return out
