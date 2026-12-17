"""Verify the two development sweeps against their archived anchors and support contracts."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def main():
    lane = read(HERE / "lane_metrics.json")
    assert lane["development"] == [1986691, 1996436, 2006229]
    for request, actual in lane["request_to_realized_ms"].items():
        assert actual <= min(0, int(request)) and abs(actual - min(0, int(request))) < 100
    for lag, row in lane["pooled"].items():
        assert row["common_graded_menus"] <= row["fixed_release_menus_supported"] <= row["release_eligible_menus"]
        assert row["frozen_margin_blocked"] <= row["frozen_margin_issued"] <= row["common_graded_menus"]
        assert row["actual_target_incompletion"]["n"] <= row["actual_target_scored_native"]
        for name in ("common_graded_menus", "discordant_menus", "frozen_margin_issued", "frozen_margin_blocked"):
            assert row[name] == sum(d[lag][name] for d in lane["by_match"].values())
        assert row["common_graded_menus"] == lane["pooled"]["0"]["common_graded_menus"]
    receiver = read(HERE / "receiver_metrics.json")
    assert receiver["development_match"] == "132877" and receiver["seeds"] == [42, 137, 901]
    prior = HERE.parents[1] / "football_tactical_llm_starter_v2/outputs/decision_first_visibility_20261102_133500"
    historic = read(prior / "lead_sensitivity_development_only.json")["development"]["LEGACY_MOTION_120_NO_DROPOUT"]
    for shift, lead in (("0", "0.8"), ("400", "0.4")):
        assert abs(receiver["metrics"][shift]["mean_across_seeds"]["nll"] - historic[lead]["nll_mean"]) < 1e-5
    for shift, row in receiver["metrics"].items():
        assert row["common"] <= row["fixed_menu_supported"] <= row["native_supported_all_788"] <= 788
        assert sum(row["realized_ms"].values()) == receiver["historical_supported"] == 782
        assert all(abs(int(shift) - int(actual)) < 200 for actual in row["realized_ms"])
    assert all(v == [0., 0.] for v in receiver["paired_within_game_60s_block_ci95"]["0"].values())
    elastic = read(HERE / "elastic_metrics.json")
    assert {r["alias"] for r in elastic["matches"].values()} == {"M02", "M07"}
    for row in elastic["matches"].values():
        assert row["n"] + sum(row["unmatched"].values()) == row["benchmark_pass_rows"]
        within = row["absolute_within_ms"]
        assert sorted(within.values()) == [within[str(t)] for t in (40, 100, 200, 400)]
    print("Matched cohorts, timing grids, release cap, historical anchors, uncertainty and DFL attribution checks passed.")


if __name__ == "__main__":
    main()
