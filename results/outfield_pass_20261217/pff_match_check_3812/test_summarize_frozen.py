import numpy as np
import pytest
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss

from summarize_frozen import ARMS, CUTOFFS, MODES, analyze, paired_draws


def example():
    rng = np.random.default_rng(31)
    rows = {"event": np.arange(16), "y": np.tile([0, 0, 1, 1], 4),
            "period": np.repeat([1, 2], 8), "blocks": np.tile(np.repeat([0, 1, 2, 3], 2), 2),
            "open_play": np.tile([False, True], 8)}
    for arm in ARMS:
        for cutoff in CUTOFFS:
            for mode in MODES:
                rows[f"{cutoff}__{mode}__{arm}"] = rng.choice([.1, .25, .5, .7, .8], 16)
    return rows


def test_observed_metrics_and_paired_change_match_explicit_sklearn_resampling():
    rows = example()
    reps, seed = 80, 12
    data = analyze(rows, reps, seed)["common_cohort"]
    assert (data["passes"], data["incomplete"], data["blocks"]) == (16, 8, 8)
    codes, draws = paired_draws(rows["period"], rows["blocks"], reps, seed)
    for half in (1, 2):
        block_ids = np.unique(codes[rows["period"] == half])
        assert np.all(draws[:, block_ids].sum(axis=1) == 4)
    y = rows["y"]
    observed = data["arms"][ARMS[0]]
    changes = []
    for j, draw in enumerate(draws):
        indices = np.repeat(np.arange(len(y)), draw[codes])
        outcome = y[indices]
        if np.unique(outcome).size < 2:
            continue
        gains = []
        for cutoff in CUTOFFS:
            ap = []
            for name, mode in zip(("movement", "learned"), MODES, strict=True):
                p = rows[f"{cutoff}__{mode}__{ARMS[0]}"][indices]
                ap.append(average_precision_score(outcome, p))
                if j == 0:
                    assert observed[cutoff]["ap"][name] == pytest.approx(ap[-1])
                    assert observed[cutoff]["log_loss"][name] == pytest.approx(log_loss(outcome, p))
                    assert observed[cutoff]["brier"][name] == pytest.approx(brier_score_loss(outcome, p))
            gains.append(ap[1] - ap[0])
        changes.append(gains[1] - gains[0])
    diff = observed["early_minus_release_effect"]["ap"]
    assert diff["delta"] == pytest.approx(changes[0])
    assert diff["ci95"] == pytest.approx(np.quantile(changes[1:], [.025, .975]))
    assert diff["valid_replicates"] == len(changes) - 1


def test_shared_predictions_have_zero_change_and_one_class_subset_is_explicit():
    rows = example()
    rows["open_play"] = rows["y"] == 1
    for arm in ARMS:
        for mode in MODES:
            rows[f"early__{mode}__{arm}"] = rows[f"release__{mode}__{arm}"].copy()
    result = analyze(rows, reps=20)
    for arm in ARMS:
        change = result["common_cohort"]["arms"][arm]["early_minus_release_effect"]["ap"]
        assert change["ci95"] == [0, 0]
        assert result["open_play"]["arms"][arm]["early"]["ap"] is None
    rows["event"][0] = rows["event"][1]
    with pytest.raises(ValueError, match="Duplicate pass ID"):
        analyze(rows, reps=20)
