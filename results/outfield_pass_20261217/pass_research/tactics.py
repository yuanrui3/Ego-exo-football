"""Release-time tactical features in metres, attacking toward positive x.

All horizons are constant-velocity projections from supplied observations. The
inputs are the same recent players for all arms. No pass labels, menu identity,
post-release sightings or actual ball path enter this module.

The two triplets separate the earlier binary rule from a smooth alternative.
The alternative is an uncalibrated index with fixed design scales. For example
a 40 m unobstructed route retains exp(-1) of its short-range weight. The 25 m
distance limit appears only in the historical arm. Pitch boundaries still apply.
"""
import numpy as np


def _sigmoid(x):
    return 0.5 + 0.5 * np.tanh(0.5 * x)


def _gap(start, ends, defenders):
    """Minimum defender distance for each clamped start-to-end segment."""
    delta = ends - start
    relative = defenders - start
    norm2 = np.einsum("ij,ij->i", delta, delta)
    projected = (delta @ relative.T) / np.where(norm2 < 1.e-8, 1., norm2)[:, None]
    projected[norm2 < 1.e-8] = 0.
    errors = relative[None, :, :] - np.clip(projected, 0., 1.)[:, :, None] * delta[:, None, :]
    return np.sqrt(np.einsum("ijk,ijk->ij", errors, errors).min(axis=1))


def _goal_distance(xy, goal_x):
    """Distance to the nearest point of the 7.32 m goal segment."""
    return np.hypot(goal_x - xy[..., 0], np.maximum(np.abs(xy[..., 1]) - 3.66, 0.))


def _norm(xy):
    return np.hypot(xy[..., 0], xy[..., 1])


def features(origin, receiver, velocity, teammates, teammate_velocities,
             defenders, defender_velocities, half):
    """Produce an ordered set of finite scalars for one supported receiver.

    origin, receiver, velocity, half are 2-vectors. The other arrays have one
    row per observed player; teammates exclude the passer and receiver. At
    least one opponent is required. Every position is already advanced to
    release. half gives pitch half-length and half-width. A receiver outside
    now or at +0.8 s is ineligible for credit on either onward rule.
    """
    p, r, v, half = (np.asarray(x, dtype=float).reshape(2) for x in (origin, receiver, velocity, half))
    mates, mv, opp, ov = (np.asarray(x, dtype=float).reshape(-1, 2)
                          for x in (teammates, teammate_velocities, defenders, defender_velocities))
    if len(mates) != len(mv) or len(opp) != len(ov) or not len(opp):
        raise ValueError("A matched velocity is required per player and at least one opponent is needed")
    if not all(np.isfinite(a).all() for a in (p, r, v, half, mates, mv, opp, ov)) or (half <= 0).any():
        raise ValueError("Expected finite observations and positive pitch dimensions")

    arrival = r + .8 * v
    d8, d16 = opp + .8 * ov, opp + 1.6 * ov
    t8, t16 = mates + .8 * mv, mates + 1.6 * mv
    valid = bool((np.abs(r) <= half).all() and (np.abs(arrival) <= half).all())
    keep = (np.abs(t16) <= half).all(axis=1) & valid
    ends = t16[keep]
    delta = ends - arrival
    length = np.linalg.norm(delta, axis=1)
    clearance = _gap(arrival, ends, d16)
    net = ends[:, 0] - p[0]
    step = delta[:, 0]

    # Exactly the three historical endpoint summaries from receiver_value.
    hard = (length <= 25.) & (clearance > 1.8) & (step >= 5.)
    hard_net = net[hard]
    # One smooth route score per third teammate. Increasing available space
    # can compensate for extra distance without guaranteeing a completion.
    base = np.exp(-np.square(length / 40.)) * _sigmoid((clearance - 1.8) / .8)
    advancing = base * _sigmoid((step - 5.) / 2.)
    advanced = advancing * _sigmoid((net - 10.) / 3.)
    # Score added access to an advancing third teammate whose direct route
    # from the original passer is screened in the +0.8 s projection.
    direct = _sigmoid((_gap(p, t8[keep], d8) - 1.8) / .8)
    reset = base * _sigmoid((5. - step) / 2.) * _sigmoid((length - 3.) / 1.5)

    # Match the strict goal-distance crossings in research_20261214/p2/bypass.
    before = _goal_distance(p, half[0])
    after = _goal_distance(arrival, half[0])
    passed = ((_goal_distance(opp, half[0]) < before - 1.e-6)
              & (_goal_distance(d8, half[0]) > after + 1.e-6))
    bypass = passed.sum() if valid and arrival[0] >= p[0] - 1.e-6 else 0
    # On a change of side, quantify the width reached on BOTH sides of centre.
    switch = 2. * min(abs(arrival[1]), abs(p[1])) if arrival[1] * p[1] < 0 else 0.
    gaps = _norm(d8 - arrival)
    gap12 = _norm(opp + 1.2 * ov - r - 1.2 * v).min()
    near8 = _norm(t8 - arrival)
    near16 = _norm(t16 - r - 1.6 * v)
    # The passer supplies an additional support point at the release spot.
    # Treat that player as stationary because this API lacks passer velocity.
    nearby = (near8 <= 10.).sum() + int(_norm(arrival - p) <= 10.)
    support_change = (_sigmoid((10. - near16) / 2.) - _sigmoid((10. - near8) / 2.)).sum()
    # Goal access is a range-weighted mean of three shot corridors at
    # projected reception. Own-goal exposure is position-only, without an
    # assumed opponent transition. Neither measure is expected goals.
    mouth = np.array([[half[0], -3.], [half[0], 0.], [half[0], 3.]])
    shot_gap = _gap(arrival, mouth, d8)
    access = np.exp(-(after / 22.) ** 2) * _sigmoid((shot_gap - 1.8) / .8).mean() if valid else 0.
    danger = np.exp(-_goal_distance(arrival, -half[0]) / 25.)
    return dict(
        old_outlets=float(hard.sum()),
        old_best_net_gain=float(hard_net.max(initial=0.)),
        old_advanced=float((hard_net >= 10.).sum()),
        soft_outlets=float(advancing.sum()),
        soft_best_net_gain=float((net * advancing).max(initial=0.)),
        soft_advanced=float(advanced.max(initial=0.)),
        context_progress_m=float(arrival[0] - p[0]),
        context_switch_m=float(switch),
        context_bypassed=float(bypass),
        context_space_m=float(gaps.min()),
        context_relief_m=float(gaps.min() - _norm(opp - p).min()),
        context_closing_mps=float((gaps.min() - gap12) / .4),
        context_local_balance=float(nearby - (gaps <= 10.).sum()),
        context_support_change=float(support_change),
        context_reset=float(reset.max(initial=0.)),
        context_indirect=float((advanced * (1. - direct)).max(initial=0.)),
        context_goal_access=float(access),
        context_turnover_exposure=float(danger),
    )
