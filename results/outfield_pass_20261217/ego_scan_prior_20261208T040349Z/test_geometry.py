from types import SimpleNamespace

import numpy as np

from geometry import angle_metrics, angular_error_deg, paired_gain, pass_release_metrics


def test_circular_distance_crosses_pi_boundary():
    assert np.isclose(angular_error_deg(np.deg2rad(179), np.deg2rad(-179)), 2.0)


def test_paired_bootstrap_keeps_half_blocks_and_paired_differences():
    x = np.arange(13)
    period = np.repeat([1, 2], [7, 6])
    gain = paired_gain(x, x - 0.25, x // 4, period)
    assert gain["n_blocks"] == 5
    np.testing.assert_allclose(gain["ci95"], [0.25, 0.25])


def test_geometry_alignment_and_release_fov():
    xy = np.zeros((4, 7, 2), np.float32)
    xy[:, :, 0] = np.arange(7) * .2
    xy[1, :, 0] += 5
    xy[2, :, 1] += 5
    xy[3, :, 1] += 60
    angles = np.full((4, 7), np.pi / 2)
    pt = SimpleNamespace(xy=xy, start_frame=0, n_frames=7, head_az_10hz=angles, torso_az_10hz=angles)
    movement = np.zeros_like(angles)
    head_forecast = angles.copy()
    head_forecast[:, 6] = -np.pi / 2
    forecast = {1: {"head": head_forecast, "torso": angles, "movement": movement, "head_kappa": np.ones_like(angles)}}
    events = [{"period": 1, "fi": 5, "passer_idx": 0}]
    result = pass_release_metrics({1: pt}, events, forecast, "head")
    assert result["methods"]["movement"]["all_mean_jaccard"] == 0
    assert result["methods"]["head"]["all_mean_jaccard"] == 1
    labels = {"obs_period": np.array([1, 1]), "obs_pidx": np.array([0, 0]),
              "obs_frame25": np.array([13, 14]), "obs_head_az": np.full(2, np.pi / 2),
              "obs_torso_az": np.full(2, np.pi / 2)}
    angular = angle_metrics({1: pt}, labels, forecast)
    assert angular["head"]["moving"]["n"] == 2
    assert angular["head"]["moving"]["predicted_mean_deg"] < 0.001
    assert np.isclose(angular["head"]["moving"]["movement_mean_deg"], 90.0)
