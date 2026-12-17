import numpy as np
import pytest

import evaluate as ev


def test_score_rows_keep_outfield_filter_eligibility_and_identical_choice_labels():
    scores = {}
    for mode in ev.MODES:
        entry = {"mid": 99999, "event": np.array(["e1", "e2", "e3", "e4"]), "blocks": np.array(["a", "a", "b", "c"]),
                 "y": np.array([1, 0, 0, 1]), "menus": {}}
        scores[mode] = entry
        for arm in ev.frozen.ARMS:
            entry[arm] = np.array([.7, .5, .1, .8])
            entry["menus"][arm] = {0: (("L", "R"), (1, 0), 1), 1: (("A", "B"), (1, 0), 0)}
            if mode == "head_wide":
                entry["menus"][arm][0] = (("L", "R"), (1, 0), 0)
                entry["menus"][arm][1] = (("A", "C"), (1, 0), 0)
                entry["menus"][arm][2] = (("U", "V"), (0, 1), 1)
    take = np.array([True, False, True, True])
    out = ev.paired_arrays(scores, take)
    assert np.array_equal(out["outfield"], take)
    assert out["head_wide__option_eligible"].tolist() == [True, True, True, False]
    for arm in ev.frozen.ARMS:
        assert out[f"head_wide__{arm}__choice_hit"].tolist() == [0, -1, -1, -1]
        assert out[f"movement_causal__{arm}__choice_hit"].tolist() == [1, -1, -1, -1]
    scores["head_wide"]["blocks"] = np.array(["a", "b", "b", "c"])
    with pytest.raises(ValueError, match="temporal blocks"):
        ev.paired_arrays(scores, take)


def test_isolated_source_receipt_and_historical_reuse():
    protocol = {"match_ids": [777, 778], "source_commit": "pinned"}
    receipt = {"protocol_sha256": "reg", "source_commit": "pinned", "files": {"777": {"a": 1}, "778": {"b": 2}}}
    single = ev.select_sources(777, protocol, receipt, "reg")
    assert single["files"] == {"a": 1}
    receipt["files"]["778"]["b"] = 3
    assert ev.select_sources(777, protocol, receipt, "reg") == single
    with pytest.raises(ValueError, match="registered"):
        ev.select_sources(779, protocol, receipt, "reg")
    protocol["match_ids"].append(2006363)
    with pytest.raises(ValueError, match="Previous"):
        ev.select_sources(2006363, protocol, receipt, "reg")
