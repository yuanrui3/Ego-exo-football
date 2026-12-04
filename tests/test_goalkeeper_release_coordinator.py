import functools
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from src import goalkeeper_real_geometry as rg
from src import goalkeeper_release_coordinator as co
from src import goalkeeper_release_decision as rd
from tests.test_goalkeeper_release_decision import _match

REPO = Path(__file__).resolve().parents[1]
FUTURE = "2099-01-01T00:00:00Z"


def _env(**extra):
    env = dict(os.environ, PYTHONPATH=str(REPO), PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="-1")
    env.update(extra)
    return env


def _config(tmp_path: Path, roles=None, heavy=FUTURE, real=False) -> Path:
    cache = tmp_path / "cache"
    cache.mkdir(exist_ok=True)
    roles = roles or {"fit": ["MA"], "development": ["MB"]}
    for i, m in enumerate(sorted({m for ms in roles.values() for m in ms})):
        if real:
            sections, sheet = _match(seed=i)
            rg.save_cache(sections, cache / f"{m}.npz")
            (cache / f"{m}_sheet.json").write_text(json.dumps(sheet))
        else:
            (cache / f"{m}.npz").write_bytes(m.encode())
            (cache / f"{m}_sheet.json").write_text("{}")
    extra = tmp_path / "handover_inputs"
    (extra / "private").mkdir(parents=True, exist_ok=True)
    (extra / "private" / "rows.json").write_text("[]")
    (extra / "weights.pt").write_bytes(b"x")
    (extra / "clone.patch").write_text("diff\n")
    config = {"roles": roles, "cache_dir": str(cache), "handover_inputs": str(extra), "limits": {},
              "deadlines": {"heavy_stop_utc": heavy, "hard_stop_utc": FUTURE}}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    return path


@pytest.fixture
def fast_runtime(monkeypatch):
    monkeypatch.setattr(co.v2c, "stage_env", lambda run, protocol: {"stub": True})
    monkeypatch.setattr(co.v2c, "_apply_runtime_limits", lambda: None)
    monkeypatch.setattr(co.rd, "evaluate_release_scene",
                        functools.partial(rd.evaluate_release_scene, n_draws=2))


def test_init_registers_only_fit_and_development(tmp_path):
    with pytest.raises(co.IntegrityError):
        co.init_run(tmp_path / "bad", _config(tmp_path, {"fit": ["MA"], "development": ["MB"], "held": ["MC"]}))
    run_dir = tmp_path / "run"
    config = _config(tmp_path)
    co.init_run(run_dir, config)
    with pytest.raises(FileExistsError):
        co.init_run(run_dir, config)
    protocol = co.verify_registration(co.Run(run_dir))
    assert set(protocol["input_sha256"]) == {"MA.npz", "MA_sheet.json", "MB.npz", "MB_sheet.json"}
    assert protocol["gate"]["min_point_gain_per_100"] == 3.0 and protocol["release_detector"] == rd.RELEASE


def test_tamper_exits_4_and_lock_exits_3(tmp_path):
    run_dir = tmp_path / "run"
    co.init_run(run_dir, _config(tmp_path))
    first = co.Run(run_dir)
    first.acquire()
    try:
        proc = subprocess.run([sys.executable, "-m", "src.goalkeeper_release_coordinator", "--run-dir", str(run_dir)],
                              cwd=REPO, env=_env(), capture_output=True, text=True, timeout=120)
        assert proc.returncode == 3, proc.stderr
        assert json.loads(proc.stdout.strip().splitlines()[-1])["exit_code"] == 3
    finally:
        first.release()
    protocol = co.read_json(run_dir / "protocol_registered.json")
    protocol["gate"]["min_point_gain_per_100"] = 0.0
    (run_dir / "protocol_registered.json").write_text(json.dumps(protocol))
    assert co.main(["--run-dir", str(run_dir)]) == 4
    assert co.read_json(run_dir / "exit_status.json")["exit_code"] == 4


def test_gate_verdicts():
    stable, unstable = {"status": "stable"}, {"status": "unstable"}
    c = lambda est, lo: {"estimate_per_100": est, "ci95_per_100": [lo, 9.0]}  # noqa: E731
    assert co.gate(c(4.0, 0.5), stable, 30)["verdict"] == "HEADROOM_FOUND_DEV"
    assert co.gate(c(4.0, 0.5), unstable, 30)["verdict"] == "HEADROOM_INCONCLUSIVE_DEV"
    assert co.gate(c(4.0, 0.0), stable, 30)["verdict"] == "HEADROOM_INCONCLUSIVE_DEV"
    assert co.gate(c(2.9, 0.5), stable, 30)["verdict"] == "NO_DEMONSTRATED_HEADROOM_DEV"
    assert co.gate(c(4.0, 0.5), stable, 19)["verdict"] == "INSUFFICIENT_SUPPORT"
    assert co.gate({"estimate_per_100": None}, stable, 30)["verdict"] == "INSUFFICIENT_SUPPORT"


def _rec(sid, late_status, table, release_sid=None):
    return {"sid": sid, "release_sid": release_sid or sid, "late_status": late_status, "match": "MB", "block": "b1",
            "feasible": list(rg.MENU), "truth": {"nominal": {a: [list(x) for x in rows] for a, rows in table.items()}}}


def test_late_pairing_counts_resolved_plays_as_zero_later_headroom():
    T, I, S = ("attacker_touch", 0.3), ("keeper_interception", 1.0), ("safe", 2.0)
    release = [_rec("R1", "late", {"hold": [T, T], "forward": [I, I]}),
               _rec("R2", "resolved_before_late", {"hold": [T, S], "forward": [T, T]}),
               _rec("R3", "late", {"hold": [T, T], "forward": [I, I]}),
               _rec("R4", "section_end", {"hold": [T, T], "forward": [I, I]}),
               _rec("R5", "dead_before_late", {"hold": [T, T], "retreat": [I, T]})]
    late = [_rec("L1", "late", {"hold": [T, T], "forward": [T, T]}, release_sid="R1")]
    out = co.late_pairing(release, late, "always_hold", {})
    assert out["pairs"] == {"dead_before_late": 1, "evaluated": 1, "excluded:late_not_evaluable": 1,
                            "excluded:section_end": 1, "resolved_before_late": 1}
    assert out["n"] == 3 and out["helps"] == 2 and out["harms"] == 0
    assert out["estimate_per_100"] == pytest.approx(50.0)


def test_heavy_deadline_skips_scenes_but_still_reports(tmp_path, fast_runtime):
    run_dir = tmp_path / "run"
    co.init_run(run_dir, _config(tmp_path, heavy="2020-01-01T00:00:00Z", real=True))
    assert co.main(["--run-dir", str(run_dir)]) == 2
    stages = co.read_json(run_dir / "state.json")["stages"]
    assert stages["registry:MB"]["status"] == "done" and stages["dev_release"]["status"] == "deadline"
    assert stages["analysis"]["status"] == "done"
    summary = co.read_json(run_dir / "results" / "summary.json")
    assert summary["gate"]["verdict"] == "INSUFFICIENT_SUPPORT"
    assert [r["with_future"] for r in summary["support"]] == [1, 1]


def test_end_to_end_resume_and_package(tmp_path, fast_runtime):
    run_dir = tmp_path / "run"
    co.init_run(run_dir, _config(tmp_path, real=True))
    assert co.main(["--run-dir", str(run_dir)]) == 0
    state = co.read_json(run_dir / "state.json")
    assert all(v["status"] == "done" for v in state["stages"].values())
    units = sorted(p.relative_to(run_dir).as_posix() for p in (run_dir / "private").rglob("*.json"))
    assert {u.split("/")[1] for u in units} >= {"registry", "dev_release", "fit_release", "dev_late", "fit_late"}
    summary = co.read_json(run_dir / "results" / "summary.json")
    assert summary["gate"]["verdict"] == "INSUFFICIENT_SUPPORT" and summary["gate"]["n_scenes"] == 1
    assert summary["comparator"] in summary["comparator_pool"]
    assert summary["development"]["n_scenes"] == 1 and "fast_menu_hindsight_vs_comparator" in summary["development"]
    assert summary["late_pairing"]["development"]["pairs"] == {"evaluated": 1}
    assert summary["numerics_dev"]["status"] == "unresolved" and summary["numerics_dev"]["n"] == 1
    assert summary["ttb_thresholds_fit"]["long"] is not None
    assert (run_dir / "results" / "report.md").read_text(encoding="utf-8").startswith("# v3 release-time")
    zip_path = run_dir / "handover" / f"gk_v3_release_handover_{run_dir.name}.zip"
    with zipfile.ZipFile(zip_path) as zf:
        assert zf.testzip() is None
        names = set(zf.namelist())
    assert {"results/summary.json", "results/paired_results.csv", "handover_inputs/clone.patch",
            "source/src/goalkeeper_release_decision.py"} <= names
    assert not any("/private/" in n or n.endswith((".pt", ".npz", ".jsonl")) for n in names)
    assert co.sha256_file(zip_path) == zip_path.with_name(zip_path.name + ".sha256").read_text().split()[0]

    assert co.main(["--run-dir", str(run_dir)]) == 0
    again = sorted(p.relative_to(run_dir).as_posix() for p in (run_dir / "private").rglob("*.json"))
    assert again == units
    log = [json.loads(line) for line in (run_dir / "live.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sum(e.get("event") == "block_done" for e in log) == 4
