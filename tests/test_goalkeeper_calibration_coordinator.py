import functools
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from src import goalkeeper_calibration_coordinator as co
from src import goalkeeper_replay_calibration as rc
from tests.test_goalkeeper_release_coordinator import FUTURE, REPO, _config, _env


@pytest.fixture
def fast_runtime(monkeypatch):
    monkeypatch.setattr(co.v2c, "stage_env", lambda run, protocol: {"stub": True})
    monkeypatch.setattr(co.v2c, "_apply_runtime_limits", lambda: None)
    monkeypatch.setattr(co.rc, "calibrated_scene", functools.partial(rc.calibrated_scene, n_draws=2))
    monkeypatch.setattr(co.rc, "positioning_scene", functools.partial(rc.positioning_scene, n_draws=2))


def test_init_registers_only_fit_and_development(tmp_path):
    with pytest.raises(co.IntegrityError):
        co.init_run(tmp_path / "bad", _config(tmp_path, {"fit": ["MA"], "development": ["MB"], "held": ["MC"]}))
    run_dir = tmp_path / "run"
    co.init_run(run_dir, _config(tmp_path))
    protocol = co.verify_registration(co.Run(run_dir))
    assert set(protocol["input_sha256"]) == {"MA.npz", "MA_sheet.json", "MB.npz", "MB_sheet.json"}
    assert protocol["ball_fit"] == rc.BALL_FIT and protocol["positioning"] == rc.POSITION
    assert protocol["gates"]["headroom"]["min_point_gain_per_100"] == 3.0
    assert "src/goalkeeper_replay_calibration.py" in protocol["source_sha256"]


def _row(pop, match, observed, sims, tti_cv, tti_drag):
    names = [v.name for v in rc.variant_grid(0.65)]
    return {"population": pop, "sid": f"{match}{observed}", "match": match, "block": "b", "observed": observed,
            "observed_time": 1.0, "replay": {n: {"class": c, "time": 1.0} for n, c in zip(names, sims)},
            "tti": {"tti_cv": tti_cv, "tti_drag": tti_drag}}


def test_selection_uses_agreement_with_grid_order_ties():
    rows = [_row("release", "MA", "keeper", ["ball_exit", "keeper", "keeper", "keeper"], "keeper", "keeper"),
            _row("approach", "MA", "defender", ["ball_exit", "defender", "defender", "ball_exit"], "keeper",
                 "defender")]
    sel = co.select_from_rows(rows, 0.65)
    assert sel["frozen_variant"]["name"] == "drag" and sel["frozen_variant"]["drag_per_s"] == 0.65
    assert sel["simulator_fit_agreement"]["v2_baseline"] == 0.0
    assert sel["frozen_rule"] == "tti_drag" and sel["rule_fit_agreement"]["tti_cv"] == 0.5
    assert sel["fit_rows_by_population"] == {"release": 1, "approach": 1}
    with pytest.raises(co.IntegrityError):
        co.select_from_rows([], 0.65)


def test_verdict_rules():
    assert co.fidelity_verdict(19, 5.0, 1.0) == "INSUFFICIENT_SUPPORT"
    assert co.fidelity_verdict(26, -0.1, -9.0) == "SIMULATOR_BELOW_RULE_DEV"
    assert co.fidelity_verdict(26, 0.0, -9.0) == "SIMULATOR_MATCHES_RULE_DEV"
    assert co.fidelity_verdict(26, 8.0, 0.5) == "SIMULATOR_BEATS_RULE_DEV"
    assert co.positioning_verdict(30, 2.9, 1.0) == "POSITIONING_CEILING_BELOW_GATE_DEV"
    assert co.positioning_verdict(30, 3.0, 0.0) == "POSITIONING_CEILING_INCONCLUSIVE_DEV"
    assert co.positioning_verdict(30, 3.0, 0.1) == "POSITIONING_CEILING_ABOVE_GATE_DEV"
    assert co.positioning_verdict(19, 9.0, 5.0) == "INSUFFICIENT_SUPPORT"


def test_heavy_deadline_stops_before_dev_replay(tmp_path, fast_runtime):
    run_dir = tmp_path / "run"
    co.init_run(run_dir, _config(tmp_path, heavy="2020-01-01T00:00:00Z", real=True))
    assert co.main(["--run-dir", str(run_dir)]) == 2
    stages = co.read_json(run_dir / "state.json")["stages"]
    assert stages["registry:MB"]["status"] == "done" and stages["ball_fit"]["status"] == "deadline"
    assert "dev_replay" not in stages or stages["dev_replay"]["status"] != "done"
    assert stages["analysis"]["status"] == "done"
    assert not (run_dir / "private" / "dev_replay").exists()


def test_end_to_end_resume_lock_tamper_and_package(tmp_path, fast_runtime):
    run_dir = tmp_path / "run"
    co.init_run(run_dir, _config(tmp_path, real=True))
    assert co.main(["--run-dir", str(run_dir)]) == 0
    state = co.read_json(run_dir / "state.json")
    assert all(v["status"] == "done" for v in state["stages"].values()), state["stages"]
    log = [json.loads(x) for x in (run_dir / "live.jsonl").read_text(encoding="utf-8").splitlines()]
    events = [(e.get("event"), e.get("stage")) for e in log]
    assert events.index(("stage_done", "select")) < events.index(("stage_start", "dev_replay"))
    assert events.index(("stage_done", "select")) < events.index(("stage_start", "dev_truth"))
    sel = co.read_json(run_dir / "private" / "select" / "selection.json")
    assert sel["fit_rows"] >= 1 and set(sel["fit_rows_by_population"]) == {"release", "approach"}
    summary = co.read_json(run_dir / "results" / "summary.json")
    assert summary["fidelity"]["gate"]["verdict"] == "INSUFFICIENT_SUPPORT"
    assert summary["headroom"]["gate"]["verdict"] == "INSUFFICIENT_SUPPORT"
    assert summary["positioning"]["zero_offset_truth_mismatches"] == 0
    assert summary["headroom"]["thresholds"]["long"] is not None
    assert (run_dir / "results" / "report.md").read_text(encoding="utf-8").startswith("# Simulator factual")
    zip_path = run_dir / "handover" / f"gk_calibration_handover_{run_dir.name}.zip"
    with zipfile.ZipFile(zip_path) as zf:
        assert zf.testzip() is None
        names = set(zf.namelist())
    assert {"results/summary.json", "results/paired_results.csv", "results/fidelity_agreement.csv",
            "handover_inputs/clone.patch", "source/src/goalkeeper_replay_calibration.py"} <= names
    assert not any("/private/" in n or n.endswith((".pt", ".npz", ".jsonl")) for n in names)
    units = sorted(p.relative_to(run_dir).as_posix() for p in (run_dir / "private").rglob("*.json"))
    assert co.main(["--run-dir", str(run_dir)]) == 0
    assert sorted(p.relative_to(run_dir).as_posix() for p in (run_dir / "private").rglob("*.json")) == units

    first = co.Run(run_dir)
    first.acquire()
    try:
        proc = subprocess.run([sys.executable, "-m", "src.goalkeeper_calibration_coordinator", "--run-dir",
                               str(run_dir)], cwd=REPO, env=_env(), capture_output=True, text=True, timeout=120)
        assert proc.returncode == 3, proc.stderr
    finally:
        first.release()
    protocol = co.read_json(run_dir / "protocol_registered.json")
    protocol["gates"]["fidelity"]["min_dev_scenes"] = 0
    (run_dir / "protocol_registered.json").write_text(json.dumps(protocol))
    assert co.main(["--run-dir", str(run_dir)]) == 4
