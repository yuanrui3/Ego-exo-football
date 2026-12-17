import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from summarize import ARMS, MODES, analyze, ap_weighted, block_counts, outfield_rows


def fixture(y, movement, learned):
    y = np.array(y)
    n = len(y)
    rows = {"event": np.arange(n).astype(str), "outfield": np.ones(n, dtype=bool),
            "blocks": (np.arange(n) // 2).astype(str), "y": y}
    for mode, score in zip(MODES, (movement, learned), strict=True):
        rows[f"{mode}__option_eligible"] = np.arange(n) % 2 == 1
        for arm in ARMS:
            rows[f"{mode}__{arm}"] = np.array(score, dtype=float)
            rows[f"{mode}__{arm}__choice_hit"] = np.where(np.arange(n) % 2, int(mode == MODES[1]), -1)
    return rows


def test_paired_block_ap_handles_ties_and_matches_explicit_sklearn_resampling():
    y = np.array([0, 1, 1, 0, 1, 0, 0, 1, 0, 0])
    score = np.array([.1, .7, .7, .8, .1, .5, .3, .5, .7, .1])
    games = np.repeat([10, 11], 5)
    # Period labels repeat across fixtures and must still be resampled separately.
    blocks = np.tile([0, 0, 1, 1, 2], 2)
    codes, draws = block_counts(games, blocks, 50)
    np.testing.assert_array_equal(draws[:, :3].sum(axis=1), 3)
    np.testing.assert_array_equal(draws[:, 3:].sum(axis=1), 3)
    got = ap_weighted(y, score, codes, draws)
    for weights, val in zip(draws[:, codes], got, strict=True):
        idx = np.repeat(np.arange(len(y)), weights)
        if np.unique(y[idx]).size == 2:
            assert val == pytest.approx(average_precision_score(y[idx], score[idx]))
        else:
            assert np.isnan(val)


def test_macro_weights_games_equally_and_excludes_one_class_only_for_ap():
    short = fixture([1, 0], [.1, .9], [.9, .1])
    long = fixture([1, 0] * 5, [.9, .1] * 5, [.1, .9] * 5)
    single = fixture([0, 0, 0], [.1] * 3, [.1] * 3)
    long["outfield"][-2:] = False
    res = analyze({1953632: short, 2: long, 3: single}, block_reps=50, game_reps=1000)
    macro = res["cross_game"]["arms"][ARMS[0]]
    ap = macro["macro_ap"]
    assert ap["delta"] == pytest.approx(0)
    assert (ap["improved"], ap["worse"], ap["evaluable_fixtures"]) == (1, 1, 2)
    assert ap["range"] == pytest.approx([-.5, .5])
    assert ap["leave_one_out"] == pytest.approx({"1953632": -.5, "2": .5})
    assert macro["macro_brier"]["evaluable_fixtures"] == 3
    assert macro["macro_matched_option_accuracy"]["delta"] == 1
    assert res["one_class_games"] == [3]
    assert res["by_match"]["2"]["passes"] == 8
    assert res["closed_sensitivity"]["arms"][ARMS[0]]["macro_ap"]["delta"] == pytest.approx(-.5)
    assert res["micro"]["arms"][ARMS[0]]["ap"]["delta"] < 0
    assert res["micro"]["arms"][ARMS[0]]["matched_option_accuracy"]["matched"] == 6


def test_unmatched_option_flags_and_duplicate_passes_rejected():
    rows = fixture([1, 0], [.3, .5], [.6, .5])
    rows[f"{MODES[1]}__{ARMS[0]}__choice_hit"][1] = -1
    with pytest.raises(ValueError, match="Mismatched option"):
        outfield_rows(rows)
    rows["event"][1] = rows["event"][0]
    with pytest.raises(ValueError, match="distinct pass"):
        outfield_rows(rows)
