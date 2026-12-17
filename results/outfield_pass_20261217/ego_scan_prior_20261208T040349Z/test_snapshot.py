from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest

from snapshot import snapshot

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ego_pose_pass_ssl_20261203T051528Z"))
from src.visibility_and_pose import build_causal_memory_snapshot


def fixture():
    rng = np.random.default_rng(84)
    p, f = 14, 220
    xy = (rng.normal(size=(p, 1, 2)) * 15 + np.cumsum(rng.normal(size=(p, f, 2)) * .25, axis=1)).astype("f")
    xy[0, 17:25] = np.nan
    xy[4, 18:60] = np.nan
    xy[-1] = np.nan
    ball = np.c_[xy[2] + 0.2, np.ones(f)].astype("f")
    ball[30:47] = np.nan
    angles = rng.normal(size=(p, f)).astype("f")
    angles[:, 14:17] = np.nan
    pt = SimpleNamespace(period=1, n_frames=f, xy=xy, ball_xyz=ball, is_detected=np.isfinite(xy[..., 0]),
                         ball_detected=np.isfinite(ball[:, 0]), torso_az_10hz=angles * .9, head_az_10hz=angles)
    meta = SimpleNamespace(team_ids=np.arange(p) // 7, attack_sign={1: {0: -1., 1: 1.}},
                           is_gk=np.arange(p) % 7 == 0)
    return meta, pt


@pytest.mark.parametrize("mode", ["movement_causal", "privileged_full", "head_causal_3d"])
def test_agrees_with_archived_snapshot(mode):
    meta, pt = fixture()
    for actor, fi in [(2, 1), (0, 25), (1, 44), (2, 170), (8, 219)]:
        ref = build_causal_memory_snapshot(meta, pt, actor, fi, mode=mode)
        got = snapshot(meta, pt, actor, fi, mode)
        assert got.keys() == ref.keys()
        for key in ref:
            np.testing.assert_allclose(got[key], ref[key], rtol=1e-6, atol=2e-6, err_msg=key)


def test_variable_fov_and_future_inputs():
    meta, pt = fixture()
    a, b = 2, 10
    pt.xy[a] = [0., 0.]
    pt.xy[b] = [1., 4.]  # 76 degrees from head mean
    pred = {"head": np.zeros_like(pt.head_az_10hz), "head_kappa": np.zeros_like(pt.head_az_10hz)}
    fixed = snapshot(meta, pt, a, 65, "head", pred)
    wide = snapshot(meta, pt, a, 65, "head_wide", pred)
    assert not fixed["vis_now"][b] and wide["vis_now"][b]
    pt.xy[:, 66:] = np.nan
    pt.ball_xyz[66:] = 99
    pred["head"][:, 66:] = np.pi
    for key, value in snapshot(meta, pt, a, 65, "head_wide", pred).items():
        np.testing.assert_array_equal(value, wide[key])
