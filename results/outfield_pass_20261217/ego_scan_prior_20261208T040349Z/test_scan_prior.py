from types import SimpleNamespace

import numpy as np

from scan_prior import _inputs, movement_period, predict_period


def tracking():
    rng = np.random.default_rng(731)
    xy = rng.uniform(-0.4, 0.4, (3, 35, 2)).astype("f").cumsum(axis=1)
    ball = rng.uniform(-0.6, 0.6, (35, 3)).astype("f").cumsum(axis=0)
    xy[1, 7:10] = np.nan
    ball[12:15] = np.nan
    meta = SimpleNamespace(team_ids=np.array([1, 2, 2]), attack_sign={1: {1: 1, 2: -1}},
                           pitch_length=105.0, pitch_width=68.0)
    return meta, SimpleNamespace(period=1, xy=xy, ball_xyz=ball)


def test_pitch_headings_depend_only_on_tracking_prefix():
    meta, pt = tracking()
    width = _inputs(meta, pt, np.array([0]), np.array([2]))[0].shape[1]
    rng = np.random.default_rng(870)
    params = {}
    for i, (n_in, n_out) in enumerate(((width, 10), (10, 8), (8, 4))):
        params[f"w{i}"] = rng.normal(scale=.1, size=(n_in, n_out)).astype("f")
        params[f"b{i}"] = rng.normal(scale=.1, size=n_out).astype("f")
    full = predict_period(params, meta, pt)
    cutoff = 17
    prefix = SimpleNamespace(period=1, xy=pt.xy[:, :cutoff], ball_xyz=pt.ball_xyz[:cutoff])
    past = predict_period(params, meta, prefix)
    pt.xy[:, cutoff:] *= -70
    pt.ball_xyz[cutoff:] += 300
    # Pose, event and future observations must all be irrelevant to prefix predictions.
    pt.head_az_10hz = np.full(pt.xy.shape[:2], np.inf)
    pt.torso_az_10hz = pt.head_az_10hz
    pt.possession_team = np.full(pt.xy.shape[1], -9999)
    poisoned = predict_period(params, meta, pt)
    for name, actual in past.items():
        np.testing.assert_allclose(actual, full[name][:, :cutoff], rtol=0, atol=1e-6)
        np.testing.assert_allclose(actual, poisoned[name][:, :cutoff], rtol=0, atol=1e-6)
        assert np.isnan(actual[1, 8])
    for name in ("head_kappa", "torso_kappa"):
        assert np.nanmin(past[name]) >= 0


def test_movement_matches_historical_rule_with_missing_player_and_ball_tracks():
    import sys
    from scan_prior import HISTORICAL
    sys.path.insert(0, str(HISTORICAL))
    from src.visibility_and_pose import compute_causal_headings_prefix

    meta, pt = tracking()
    actual = movement_period(meta, pt)
    for player, team in enumerate(meta.team_ids):
        baseline = compute_causal_headings_prefix(
            pt.xy, pt.ball_xyz, player, meta.attack_sign[pt.period][team], "movement_causal")
        present = np.isfinite(pt.xy[player]).all(axis=-1)
        delta = actual[player, present] - baseline[present]
        np.testing.assert_allclose(np.arctan2(np.sin(delta), np.cos(delta)), 0, atol=1e-6)
