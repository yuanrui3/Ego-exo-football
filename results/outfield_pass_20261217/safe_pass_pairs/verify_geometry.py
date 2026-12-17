"""Independent replay of pair geometry, retaining the identity of each onward target."""
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research_20261214/p2"))
from run import np, observe


def _clear(start, end, defenders):
    direction = end - start
    length_sq = direction @ direction
    # A very short segment reduces to a point, including at either endpoint.
    rel = defenders - start
    if length_sq >= 1e-8:
        along = np.clip((rel @ direction) / length_sq, 0., 1.)
        rel = rel - np.outer(along, direction)
    return bool(np.all(np.einsum("ij,ij->i", rel, rel) > 1.8 ** 2))


def _targets(origin, receiver, later, teammates, opponents, half):
    result = set()
    if not np.all(np.abs(receiver) <= half):
        return result
    for j in teammates:
        target = later[j]
        if (np.all(np.abs(target) <= half) and target[0] - origin[0] >= 10
                and target[0] - receiver[0] >= 5 and np.linalg.norm(target - receiver) <= 25
                and _clear(receiver, target, opponents)):
            result.add(j)
    return result


def _projected(meta, pt, actor, fi, a, b):
    # Crop before any observer operation, including heading and sighting velocity.
    sl = slice(0, fi + 1)
    prefix = SimpleNamespace(period=pt.period, xy=pt.xy[:, sl], is_detected=pt.is_detected[:, sl],
                             ball_xyz=pt.ball_xyz[sl], ball_detected=pt.ball_detected[sl])
    if not prefix.is_detected[actor, fi] or not np.isfinite(prefix.xy[actor, fi]).all():
        raise ValueError("Expected a detected passer")
    state = observe(meta, prefix, actor, fi)
    own = meta.team_ids == meta.team_ids[actor]
    age = state["age_s_now"]
    recent = state["known_now"] & (age <= 1.)
    teammates = set(np.flatnonzero(own & recent)) - {actor}
    if not {a, b} <= teammates or not (recent & ~own).any():
        raise ValueError("Pair is missing receiver or opponent support")
    velocity = state["last_vel"].astype(float)
    now = state["last_xy"] + age[:, None] * velocity
    arrival, later = now + .8 * velocity, now + 1.6 * velocity
    half = np.array([meta.pitch_length, meta.pitch_width]) / 2
    if not (np.all(np.abs(now[[a, b]]) <= half) and np.all(np.abs(arrival[[a, b]]) <= half)):
        raise ValueError("Projected receiver off the pitch")
    return tuple(_targets(state["ego_pos"].astype(float), arrival[j], later,
                          teammates - {j}, later[recent & ~own], half) for j in (a, b))


def verify(meta, pt, actor, fi, a, b):
    """Check one gradable pair with one or more projected advanced targets only for A."""
    if len({actor, a, b}) != 3 or fi < 0 or fi + 16 >= pt.n_frames:
        raise ValueError("Invalid pair or tracking window")
    predicted_a, predicted_b = _projected(meta, pt, actor, fi, a, b)
    if not predicted_a or predicted_b:
        raise AssertionError("Pair contrast does not reproduce with release-only observations")
    own = meta.team_ids == meta.team_ids[actor]
    sign = meta.attack_sign[pt.period][int(meta.team_ids[actor])]
    origin = pt.xy[actor, fi].astype(float) * sign
    arrival, later = (pt.xy[:, fi + offset].astype(float) * sign for offset in (8, 16))
    d8 = arrival[~own & np.isfinite(arrival).all(axis=1)]
    d16 = later[~own & np.isfinite(later).all(axis=1)]
    teammates = set(np.flatnonzero(own & np.isfinite(later).all(axis=1)))
    if (len(d8) != 11 or len(d16) != 11 or len(teammates) != 11
            or not {actor, a, b} <= teammates or not np.isfinite(arrival[[a, b]]).all()):
        raise ValueError("Incomplete tracking for verification")
    half = np.array([meta.pitch_length, meta.pitch_width]) / 2
    actual_a, actual_b = (_targets(origin, arrival[j], later, teammates - {actor, j}, d16, half)
                          for j in (a, b))
    matched = predicted_a & actual_a
    return dict(clear_a=_clear(origin, arrival[a], d8), clear_b=_clear(origin, arrival[b], d8),
                outlet_a=bool(actual_a), outlet_b=bool(actual_b), external_a=bool(actual_a - {b}),
                external_b=bool(actual_b - {a}), matched_a=bool(matched),
                matched_external_a=bool(matched - {b}))
