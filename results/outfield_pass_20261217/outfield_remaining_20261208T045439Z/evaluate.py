"""Score one registered match with frozen models. This script has no training mode."""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
PREVIOUS = ROOT.parent / "outfield_fresh_match_20261208T044550Z"
# Import the exact verifier and role mapping used for external match one.
spec = importlib.util.spec_from_file_location("previous_external_evaluation", PREVIOUS / "evaluate.py")
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
frozen = previous.frozen
np = previous.np
MODES = (frozen.MOVEMENT, "head_wide")


def digest_record(record):
    return hashlib.sha256(json.dumps(record, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def select_sources(mid, protocol, receipt, protocol_sha):
    registered = protocol["match_ids"]
    if mid not in registered or len(set(registered)) != len(registered):
        raise ValueError(f"Match {mid} must be registered exactly once")
    if mid == 2006363 or mid in frozen.DEV + frozen.FIT + frozen.TEST:
        raise ValueError("Previous fit, development or evaluation fixtures cannot be reused")
    if (protocol["source_commit"], protocol_sha) != (receipt["source_commit"], receipt["protocol_sha256"]):
        raise ValueError("Receipt and protocol disagree")
    # Use the individual source slice, independent of later receipts for other matches.
    rec = {"match_id": mid, "source_commit": receipt["source_commit"], "protocol_sha256": protocol_sha,
           "files": receipt["files"][str(mid)]}
    return rec


def paired_arrays(scores, outfield):
    a, b = (scores[m] for m in MODES)
    if a["mid"] != b["mid"] or any(not np.array_equal(a[k], b[k]) for k in ("event", "blocks", "y")):
        raise ValueError("Arms differ in pass identity, outcomes or temporal blocks")
    n = len(a["y"])
    if len(set(a["event"])) != n or outfield.shape != (n,) or not np.isin(a["y"], [0, 1]).all():
        raise ValueError("Invalid pass identity, role mask or outcomes")
    arrays = {"event": np.asarray(a["event"], dtype=str), "blocks": np.asarray(a["blocks"], dtype=str),
              "y": np.asarray(a["y"], dtype=np.int8), "outfield": np.asarray(outfield, dtype=bool)}
    for mode in MODES:
        eligible = np.zeros(n, dtype=bool)
        native = scores[mode]["menus"][frozen.ARMS[0]]
        eligible[list(native)] = True
        arrays[f"{mode}__option_eligible"] = eligible
    for arm in frozen.ARMS:
        menus = [s["menus"][arm] for s in (a, b)]
        shared = sorted(menus[0].keys() & menus[1].keys())
        matched = [i for i in shared if menus[0][i][:2] == menus[1][i][:2]]
        for mode, menu in zip(MODES, menus, strict=True):
            if set(menu) != set(scores[mode]["menus"][frozen.ARMS[0]]):
                raise ValueError("Feature probes disagree on eligible option groups")
            for i, (option_ids, safe, _) in menu.items():
                if not 0 <= i < n or (option_ids, safe) != scores[mode]["menus"][frozen.ARMS[0]][i][:2]:
                    raise ValueError("Invalid option menu or row index")
            prob = np.asarray(scores[mode][arm], dtype=np.float64)
            if prob.shape != (n,) or not np.isfinite(prob).all() or not ((0 < prob) & (prob < 1)).all():
                raise ValueError("Invalid frozen probabilities")
            hit = np.full(n, -1, dtype=np.int8)
            hit[matched] = [menu[i][2] for i in matched]
            arrays[f"{mode}__{arm}"] = prob
            arrays[f"{mode}__{arm}__choice_hit"] = hit
    return arrays


def score_match(mid, raw, source, prior_mode):
    cache = ROOT / "private" / "cache" / digest_record(source)
    meta, periods = previous.load_or_build_match_cache(mid, raw_dir=raw, cache_dir=cache)
    events, attrition = previous.load_pass_events(mid, meta, periods, raw_dir=raw)
    if not events:
        return None, {"status": "excluded", "reason": "No labeled pass releases passed the registered filters",
                      "attrition": attrition, "role_counts": {"outfield": 0, "goalkeeper": 0, "unspecified_or_substitute": 0}}
    roster = json.loads((raw / "matches" / str(mid) / f"{mid}_match.json").read_text(encoding="utf-8"))["players"]
    learned = previous.load_model()
    preds = {p: previous.predict_period(learned, meta, pt) for p, pt in periods.items()}
    ssl = frozen.models_for(mid)
    probes = previous.joblib.load(frozen.PRIVATE / "probes.joblib")
    scores = {}
    for mode in (frozen.MOVEMENT, prior_mode):
        print(f"Scoring {mid} {mode}", flush=True)
        features = frozen.extract(meta, periods, events, mode, preds, ssl, include_options=True)
        scores[mode] = frozen.score(features, probes)
    take, role_counts = previous.role_filter(roster, meta.player_ids, events, scores[frozen.MOVEMENT]["event"])
    arrays = paired_arrays(scores, take)
    return arrays, {"status": "scored", "role_counts": role_counts, "attrition": attrition,
                    "retained_passes": len(take), "incomplete_outfield": int(arrays["y"][take].sum()),
                    "outfield_time_blocks": len(np.unique(arrays["blocks"][take]))}


def evaluate(mid):
    protocol_path = ROOT / "protocol.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    protocol_sha = previous.sha256(protocol_path)
    receipt = json.loads((ROOT / "source_receipt.json").read_text(encoding="utf-8"))
    source = select_sources(mid, protocol, receipt, protocol_sha)
    if previous.sha256(PREVIOUS / "evaluate.py") != protocol["previous_evaluator_sha256"]:
        raise ValueError("The registered external evaluator has changed")
    prior = previous.verify_freeze()
    if prior["selected_mode"] != MODES[1] or protocol["selected_mode"] != MODES[1]:
        raise ValueError("Unexpected frozen visibility selection")
    if previous.sha256(previous.PRIOR / "freeze.json") != protocol["prior_freeze_sha256"]:
        raise ValueError("Historical model freeze does not match this registration")
    raw = ROOT / "private" / "raw"
    previous.verify_sources(raw, {"match_id": mid, **protocol}, source, protocol_sha)
    provenance = {"protocol_sha256": protocol_sha, "source_commit": source["source_commit"],
                  "match_source_sha256": digest_record(source), "prior_freeze_sha256": protocol["prior_freeze_sha256"],
                  "evaluator_sha256": previous.sha256(Path(__file__)), "previous_evaluator_sha256": previous.sha256(PREVIOUS / "evaluate.py")}
    path = ROOT / "private" / "scores" / f"{mid}.npz"
    completed = ROOT / "receipts" / f"{mid}.json"
    if completed.is_file():
        saved = json.loads(completed.read_text())
        if saved["provenance"] != provenance:
            raise ValueError("Existing score receipt has different inputs")
        if saved["status"] == "scored" and previous.sha256(path) != saved["scores_sha256"]:
            raise ValueError("Private score rows fail the recorded checksum")
        print(f"Already completed {mid}: {saved['status']}", flush=True)
        return
    arrays, result = score_match(mid, raw, source, prior["selected_mode"])
    if arrays is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with frozen.atomic_file(path) as stream:
            np.savez_compressed(stream, **arrays)
        result["scores_sha256"] = previous.sha256(path)
    completed.parent.mkdir(parents=True, exist_ok=True)
    frozen.write_json(completed, {"match_id": mid, "provenance": provenance, **result})
    print(f"Completed {mid}: {result['status']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("match_id", type=int)
    args = parser.parse_args()
    if os.name == "nt":
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        if not kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x4000):
            raise OSError("Could not set BelowNormal CPU priority")
    frozen.torch.set_num_threads(2)
    frozen.torch.set_num_interop_threads(1)
    lock = ROOT / "private" / "evaluation.pid"
    with lock.open("x", encoding="ascii") as stream:
        stream.write(str(os.getpid()))
    try:
        evaluate(args.match_id)
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
