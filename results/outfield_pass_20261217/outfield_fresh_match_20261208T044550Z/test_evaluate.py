import hashlib
from unittest.mock import patch

import numpy as np
import pytest

import evaluate as ev


def test_exclude_goalkeepers_and_unspecified_roles_by_passer_not_receiver():
    roster = [
        {"id": 8, "player_role": {"acronym": "LM", "position_group": "Midfield"}},
        {"id": 3, "player_role": {"acronym": "SUB", "position_group": "Other"}},
        {"id": 1, "player_role": {"acronym": "GK", "position_group": "Other"}},
    ]
    events = [{"event_id": str(i), "passer_idx": i, "target_idx": 2} for i in (0, 1, 2)]
    take, counts = ev.role_filter(roster, [3, 8, 1], events, ["1", "2", "0"])
    assert take.tolist() == [True, False, False]
    assert counts == {"outfield": 1, "goalkeeper": 1, "unspecified_or_substitute": 1}
    with pytest.raises(ValueError, match="Scored release IDs"):
        ev.role_filter(roster, [3, 8, 1], events, ["1", "1", "2"])


def test_reject_tampered_source_and_historical_match(tmp_path):
    mid = 99999
    directory = tmp_path / "matches" / str(mid)
    directory.mkdir(parents=True)
    receipt = {"match_id": mid, "source_commit": "c", "protocol_sha256": "p", "files": {}}
    protocol = {"match_id": mid, "source_commit": "c"}
    for suffix in ev.SUFFIXES:
        body = suffix.encode()
        path = directory / f"{mid}_{suffix}"
        path.write_bytes(body)
        digest = hashlib.sha256(body).hexdigest()
        stored = body
        if suffix == "tracking_extrapolated.jsonl":
            stored = f"version https://git-lfs.github.com/spec/v1\noid sha256:{digest}\nsize {len(body)}\n".encode()
        receipt["files"][path.name] = {"bytes": len(body), "sha256": digest,
            "git_blob_sha1": hashlib.sha1(f"blob {len(stored)}\0".encode() + stored).hexdigest()}
    ev.verify_sources(tmp_path, protocol, receipt, "p")
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Verified source bytes"):
        ev.verify_sources(tmp_path, protocol, receipt, "p")
    with pytest.raises(ValueError, match="outside"):
        ev.verify_sources(tmp_path, dict(protocol, match_id=ev.frozen.FIT[0]), receipt, "p")


def test_paired_evaluation_restricts_to_identical_outfield_events_and_menus():
    ids = np.array(["e0", "e1", "e2", "e3", "e4"])
    base = {"mid": 42, "event": ids, "blocks": np.array(["p1-1", "p1-1", "p1-2", "p1-2", "p1-3"]),
            "y": np.array([1, 0, 1, 0, 0]), "menus": {}}
    alt = dict(base, menus={})
    for arm in ev.frozen.ARMS:
        base[arm] = np.array([.3, .4, .8, .7, .2])
        alt[arm] = np.array([.8, .2, .8, .2, .2])
        base["menus"][arm] = {i: (("L", "R"), (0, 1), 0) for i in (0, 1, 4)}
        alt["menus"][arm] = {0: (("L", "R"), (0, 1), 1), 1: (("R", "X"), (0, 1), 1),
                             4: (("L", "R"), (0, 1), 1)}
    take = np.array([True, True, True, True, False])
    sampler = ev.frozen.samples
    with patch.object(ev.frozen, "samples", lambda blocks, mids: sampler(blocks, mids, repetitions=16)):
        report = ev.compare(base, alt, take)
    for arm in ev.frozen.ARMS:
        row = report[arm]
        assert row["alternative"]["n"] == 4 and row["paired_delta"]["ap"] > 0
        assert row["open_lane_top1"]["matched"] == 1
        assert row["open_lane_top1"]["delta"] == 1
        assert np.isfinite(row["delta_ci95"]["nll"]).all()
    with pytest.raises(ValueError, match="Temporal blocks"):
        ev.compare(base, dict(alt, blocks=alt["blocks"][::-1]), take)
