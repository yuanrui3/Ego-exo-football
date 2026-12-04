import json
import subprocess
import sys

import numpy as np
import pytest

from src import goalkeeper_box_release as box
from tests.test_goalkeeper_release_decision import KICK, _match, _mutate_after, _truncate
from tests.test_goalkeeper_release_coordinator import _env, REPO


def fixture(origin_x=10.5, passer_team="TB"):
    sections, sheet = _match(passer_team=passer_team)
    d = sections["firstHalf"]
    dx = origin_x - 37.5
    d["ball_xy"][:, 0] += dx
    for person, _, _, xy in d["players"]:
        if person == "B3":
            xy[:, 0] += dx
        elif person == "B1":
            xy[:, 1] = 0.8
    return sections, sheet


def flags(sections, sheet):
    d = box.rg.densify(sections)["firstHalf"]
    ctx = box.rg.team_contexts(d, sheet)["TA"]
    return box.box_flags(d, ctx["sign"], "TA")


def test_inside_box_release_excludes_previous_population():
    sections, sheet = fixture()
    assert box.rd.detect_release_cutoffs(flags(sections, sheet)) == [KICK + 3]
    d = box.rg.densify(sections)["firstHalf"]
    near, nearest = box.rd.contact_state(d)
    assert not box.rd.release_flags(d, 1.0, "TA", near, nearest).any()
    outside, sheet = fixture(origin_x=17.0)
    assert not flags(outside, sheet).any()
    defender, sheet = fixture(passer_team="TA")
    assert not flags(defender, sheet)[KICK + 3]
    assert flags(defender, sheet)[KICK + 11]


def test_prefix_causality_and_rotation():
    sections, sheet = fixture()
    f = KICK + 3
    expected = flags(sections, sheet)[:f + 1]
    assert np.array_equal(flags(_mutate_after(sections, f), sheet)[:f + 1], expected)
    assert np.array_equal(flags(_truncate(sections, f), sheet), expected)
    original = box.box_items(sections, sheet, "M02")[0]["episode"]
    truncated = box.box_items(_truncate(sections, f), sheet, "M02")[0]["episode"]
    a, b = original.descriptor(), truncated.descriptor()
    a.pop("future_ok")
    b.pop("future_ok")
    assert a == b
    sections["firstHalf"]["ball_xy"] *= -1
    for _, _, _, xy in sections["firstHalf"]["players"]:
        xy *= -1
    assert np.array_equal(flags(sections, sheet)[:f + 1], expected)


def test_prerequisite_does_not_treat_nonsignificance_as_equivalence():
    def gate(n=30, blocks=20, lower=0):
        return box.prerequisite({"development": {"covered": n, "blocks": blocks,
                                                "paired": {"ci95_per_100": [lower, 20]}}})
    assert gate()["proceed"]
    assert not gate(n=19)["proceed"]
    assert not gate(blocks=9)["proceed"]
    assert not gate(lower=-18.5)["proceed"]
    assert not box.prerequisite({"development": {"covered": 0, "blocks": 0}})["proceed"]


def config(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    for match in box.ROLES["fit"] + box.ROLES["development"]:
        sections, sheet = fixture()
        box.rg.save_cache(sections, cache / f"{match}.npz")
        (cache / f"{match}_sheet.json").write_text(json.dumps(sheet))
    selection = tmp_path / "selection.json"
    selection.write_text(json.dumps({"frozen_rule": "tti_drag", "frozen_variant": {
        "name": "drag_radius_1m", "drag_per_s": 0.65, "contact_radius_m": 1.0}}))
    p = {"roles": box.ROLES, "cache_dir": str(cache), "calibration_selection": str(selection),
         "deadlines": {"heavy_stop_utc": "2099-01-01T00:00:00Z", "hard_stop_utc": "2099-01-01T01:00:00Z"}}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(p))
    return path


def test_end_to_end_blocked_gate_resume_lock_and_tamper(tmp_path, monkeypatch):
    monkeypatch.setattr(box.co, "stage_env", lambda run, p: {"test": True})
    monkeypatch.setattr(box.co, "_apply_runtime_limits", lambda: None)
    run = tmp_path / "run"
    box.init_run(run, config(tmp_path))
    with pytest.raises(FileExistsError):
        box.init_run(run, tmp_path / "config.json")
    assert box.main(["--run-dir", str(run)]) == 0
    summary = box.co.read_json(run / "results" / "summary.json")
    assert summary["audit"]["development"]["covered"] == 1
    assert not summary["audit"]["gate"]["proceed"]
    assert "headroom" not in summary
    receipts = box.co.read_json(run / "state.json")["receipts"]
    assert box.main(["--run-dir", str(run)]) == 0
    assert box.co.read_json(run / "state.json")["receipts"].keys() == receipts.keys()
    owner = box.co.Run(run)
    owner.acquire()
    try:
        p = subprocess.run([sys.executable, "-m", "src.goalkeeper_box_release", "--run-dir", str(run)],
                           cwd=REPO, env=_env(), capture_output=True, timeout=60)
        assert p.returncode == 3
    finally:
        owner.release()
    p = box.co.read_json(run / "protocol_registered.json")
    p["roles"]["development"] = ["M04"]
    (run / "protocol_registered.json").write_text(json.dumps(p))
    assert box.main(["--run-dir", str(run)]) == 4


def test_closed_matches_refused_before_reading(tmp_path):
    path = config(tmp_path)
    p = box.co.read_json(path)
    p["roles"]["development"] = ["M04"]
    path.write_text(json.dumps(p))
    with pytest.raises(box.co.IntegrityError):
        box.init_run(tmp_path / "run", path)
    with pytest.raises(box.co.IntegrityError):
        box.Data(p).items("M06")


def test_deadline_reports_partial_without_scoring(tmp_path, monkeypatch):
    monkeypatch.setattr(box.co, "stage_env", lambda run, p: {"test": True})
    monkeypatch.setattr(box.co, "_apply_runtime_limits", lambda: None)
    path = config(tmp_path)
    p = box.co.read_json(path)
    p["deadlines"]["heavy_stop_utc"] = "2020-01-01T00:00:00Z"
    path.write_text(json.dumps(p))
    run = tmp_path / "run"
    box.init_run(run, path)
    assert box.main(["--run-dir", str(run)]) == 2
    assert not (run / "private" / "registry").exists()
    assert (run / "results" / "report.md").exists()


def test_permitted_headroom_path(tmp_path, monkeypatch):
    monkeypatch.setattr(box.co, "stage_env", lambda run, p: {"test": True})
    monkeypatch.setattr(box.co, "_apply_runtime_limits", lambda: None)
    monkeypatch.setattr(box, "prerequisite", lambda audit: {"proceed": True, "reasons": [], "test_only": True})
    original = box.rc.calibrated_scene
    monkeypatch.setattr(box.rc, "calibrated_scene", lambda *args, **kw: original(*args, **kw, n_draws=1))
    run = tmp_path / "run"
    box.init_run(run, config(tmp_path))
    assert box.main(["--run-dir", str(run)]) == 0
    summary = box.co.read_json(run / "results" / "summary.json")
    assert summary["headroom"]["n_scenes"] == 1
    assert summary["headroom"]["fit"]["n_scenes"] == 4
    assert summary["headroom"]["numerics"]["n"] == 1
