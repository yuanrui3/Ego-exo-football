import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from src import goalkeeper_v2_coordinator as co

REPO = Path(__file__).resolve().parents[1]


def _env(**extra):
    env = dict(os.environ, PYTHONPATH=str(REPO), PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="-1")
    env.update(extra)
    return env


def _config(tmp_path: Path) -> Path:
    cache, models = tmp_path / "cache", tmp_path / "models"
    cache.mkdir()
    models.mkdir()
    for m in ("MA", "MB"):
        (cache / f"{m}.npz").write_bytes(m.encode())
        (cache / f"{m}_sheet.json").write_text("{}")
    for s in (11, 29, 47):
        (models / f"mlp_h128_s{s}.pt").write_bytes(str(s).encode())
    config = {"roles": {"fit": ["MA"], "development": ["MB"], "held": ["MC"]}, "cache_dir": str(cache),
              "models_dir": str(models), "source_root": str(tmp_path / "nowhere"), "k_dev": 1, "k_held": 1,
              "deadlines": {"first_inspection_utc": "2026-01-01T00:00:00Z", "optional_cutoff_utc": "2099-01-01T00:00:00Z",
                            "heavy_stop_utc": "2099-01-01T00:00:00Z", "hard_stop_utc": "2099-01-01T00:00:00Z"}}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    return path


def test_os_lock_is_exclusive_across_handles_and_processes(tmp_path):
    first = co.Run(tmp_path / "run")
    first.acquire()
    try:
        with pytest.raises(co.LockHeld):
            co.Run(tmp_path / "run").acquire()
        proc = subprocess.run([sys.executable, "-m", "src.goalkeeper_v2_coordinator", "--run-dir", str(tmp_path / "run")],
                              cwd=REPO, env=_env(), capture_output=True, text=True, timeout=120)
        assert proc.returncode == 3, proc.stderr
        assert json.loads(proc.stdout.strip().splitlines()[-1])["exit_code"] == 3
        assert not (tmp_path / "run" / "exit_status.json").exists()
    finally:
        first.release()
    second = co.Run(tmp_path / "run")
    second.acquire()
    second.release()
    assert co.read_json(tmp_path / "run" / "coordinator.owner.json")["released_utc"]


def test_receipt_mismatch_is_quarantined_and_recomputed(tmp_path):
    run = co.Run(tmp_path)
    run.write_unit("dev_real/b1.json", {"records": [1, 2]})
    run.state()["stages"].update({"dev_real": {"status": "done"}, "freeze": {"status": "done"}})
    run.save_state()
    assert run.read_unit("dev_real/b1.json") == {"records": [1, 2]}
    run.unit_path("dev_real/b1.json").write_text('{"records": [1, 3]}')
    fresh = co.Run(tmp_path)
    assert fresh.verify_all_receipts() == {"verified": 0, "quarantined": ["dev_real/b1.json"]}
    assert not run.unit_path("dev_real/b1.json").exists()
    assert list((tmp_path / "private" / "quarantine").iterdir())
    assert fresh.read_unit("dev_real/b1.json") is None
    state = co.read_json(tmp_path / "state.json")
    assert "dev_real/b1.json" not in state["receipts"]
    assert "dev_real" not in state["stages"] and state["stages"]["freeze"]["status"] == "done"


def test_owning_stage_mapping():
    assert co.owning_stage("registry/M04.json") == "registry:M04"
    assert co.owning_stage("fit_truth/M01.json") == co.owning_stage("semi_pool.json") == "fit_truth"
    assert co.owning_stage("held_semi/M04_H1_03.json") == "held_semi"


@pytest.mark.parametrize("point,target_exists", [("tmp", False), ("file", True)])
def test_interrupted_unit_write_leaves_no_receipt(tmp_path, point, target_exists):
    script = ("import sys; from pathlib import Path; from src.goalkeeper_v2_coordinator import Run; "
              "r = Run(Path(sys.argv[1])); r.write_unit('dev_semi/a.json', {'v': 1})")
    proc = subprocess.run([sys.executable, "-c", script, str(tmp_path)], cwd=REPO, timeout=120,
                          env=_env(GK_V2_TEST_CRASH=f"{point}:1"), capture_output=True, text=True)
    assert proc.returncode == 9, proc.stderr
    assert (tmp_path / "private" / "dev_semi" / "a.json").exists() == target_exists
    state = tmp_path / "state.json"
    assert not state.exists() or "dev_semi/a.json" not in co.read_json(state)["receipts"]
    assert co.Run(tmp_path).read_unit("dev_semi/a.json") is None


def test_init_refuses_existing_run_and_tamper_exits_4(tmp_path):
    config = _config(tmp_path)
    run_dir = tmp_path / "run"
    co.init_run(run_dir, config)
    with pytest.raises(FileExistsError):
        co.init_run(run_dir, config)
    protocol = co.read_json(run_dir / "protocol_registered.json")
    assert protocol["deadlines"]["hard_stop_utc"] == "2099-01-01T00:00:00Z"
    assert co.verify_registration(co.Run(run_dir))["k_dev"] == 1
    protocol["k_held"] = 99
    (run_dir / "protocol_registered.json").write_text(json.dumps(protocol))
    assert co.main(["--run-dir", str(run_dir)]) == 4
    assert co.read_json(run_dir / "exit_status.json")["exit_code"] == 4
    assert co.status(run_dir)["state"] == "EXITED(4)"


def test_corrupt_state_exits_4(tmp_path):
    run_dir = tmp_path / "run"
    co.init_run(run_dir, _config(tmp_path))
    (run_dir / "state.json").write_text("{not json")
    assert co.main(["--run-dir", str(run_dir)]) == 4


def test_package_refuses_private_material(tmp_path):
    run = co.Run(tmp_path / "run")
    run.results.mkdir(parents=True)
    (run.results / "summary.json").write_text("{}")
    (run.results / "rows.jsonl").write_text("{}\n")
    extra = tmp_path / "inputs"
    (extra / "private").mkdir(parents=True)
    (extra / "private" / "rows.json").write_text("[]")
    (extra / "weights.pt").write_bytes(b"x")
    (extra / "positions.xml").write_text("<x/>")
    (extra / "clone.patch").write_text("diff\n")
    info = co.package(run, {"handover_inputs": str(extra)})
    zip_path = Path(info["zip"])
    with zipfile.ZipFile(zip_path) as zf:
        assert zf.testzip() is None
        names = set(zf.namelist())
        manifest = json.loads(zf.read("MANIFEST.json"))
    assert {"results/summary.json", "handover_inputs/clone.patch", "source/src/goalkeeper_v2_coordinator.py"} <= names
    assert set(info["zip_refused"]) == {"results/rows.jsonl", "handover_inputs/private/rows.json",
                                        "handover_inputs/weights.pt", "handover_inputs/positions.xml"}
    assert not any(n.endswith((".pt", ".xml", ".jsonl", ".npz")) or "/private/" in n for n in names)
    assert set(manifest["files"]) == names - {"MANIFEST.json"}
    recorded = zip_path.with_name(zip_path.name + ".sha256").read_text().split()[0]
    assert recorded == co.sha256_file(zip_path) == info["zip_sha256"]


def _res(point, lo, hi, stress_lo, numerics="stable", attribution_lo=0.5):
    return {"available": True, "primary": {"estimate_per_100": point, "ci95_per_100": [lo, hi]},
            "stress_primary": {"ci95_per_100": [stress_lo, 1.0]}, "sentinel": {"primary": {"status": numerics}},
            "learning_attribution_cv_minus_learned": {"ci95_per_100": [attribution_lo, 2.0]}}


def test_gate_verdicts():
    assert co.gate({"available": False})["verdict"] == "NOT_RUN"
    advance = co.gate(_res(4.0, 0.5, 7.0, -2.0))
    assert advance["verdict"] == "ADVANCE" and advance["learning_attributed"]
    assert co.gate(_res(4.0, 0.5, 7.0, -2.0, numerics="unstable"))["verdict"] == "INCONCLUSIVE"
    assert co.gate(_res(4.0, 0.5, 7.0, -3.5))["verdict"] == "INCONCLUSIVE"
    assert co.gate(_res(2.9, 0.5, 7.0, -2.0))["verdict"] == "INCONCLUSIVE"
    assert co.gate(_res(4.0, 0.0, 7.0, -2.0))["verdict"] == "INCONCLUSIVE"
    assert co.gate(_res(-4.0, -7.0, -0.5, -9.0))["verdict"] == "BASELINE_WIN"
    assert co.gate(_res(None, None, None, None, attribution_lo=None))["verdict"] == "INCONCLUSIVE"
    assert co.gate(_res(4.0, 0.5, 7.0, -2.0), {"met": False})["verdict"] == "INSUFFICIENT_SUPPORT"


def test_support_floor_requires_every_held_match():
    protocol = {"roles": {"held": ["M04", "M06"]},
                "support_floor": {"total": 100, "per_held_match": 25, "blocks_per_held_match": 10}}
    rec = lambda m, i: {"match": m, "block": f"{m}|{i % 12}"}
    balanced = [rec("M04", i) for i in range(60)] + [rec("M06", i) for i in range(45)]
    assert co.support_floor(balanced, protocol)["met"]
    lopsided = [rec("M04", i) for i in range(90)] + [rec("M06", i) for i in range(20)]
    assert not co.support_floor(lopsided, protocol)["met"]


def test_interleave_and_sentinel_selection():
    assert co.interleave([[1, 2, 3], ["a"], ["x", "y"]]) == [1, "a", "x", 2, "y", 3]
    sids = [f"s{i}" for i in range(100)]
    chosen = co.sentinel_sids(sids)
    assert len(chosen) == 20 and chosen == co.sentinel_sids(list(reversed(sids)))
    assert len(co.sentinel_sids(sids[:10])) == 8
