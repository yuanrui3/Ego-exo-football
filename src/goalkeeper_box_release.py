"""Fit/development-only support audit for goalward releases originating inside the box.

The delivered release detector excludes the penalty area. This follow-up changes
only that population definition, not the frozen calibration or outcome model.
All detection uses a prefix; tracking-proximity labels and factual replay remain
evaluator-only. These candidates are not provider-labelled shots or 1v1s.
"""

from __future__ import annotations

import os
import sys

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[_key] = "2"

import argparse
import json
import time
import traceback
from collections import Counter
from pathlib import Path

import numpy as np

from . import goalkeeper_calibration_coordinator as ca
from . import goalkeeper_real_geometry as rg
from . import goalkeeper_release_coordinator as r3
from . import goalkeeper_release_decision as rd
from . import goalkeeper_replay_calibration as rc
from . import goalkeeper_v2_coordinator as co

REPO = Path(__file__).resolve().parents[1]
ROLES = {"fit": ["M01", "M03", "M05", "M07"], "development": ["M02"]}
DETECTOR = {**rd.RELEASE, "population": "last contact and cutoff both inside defended penalty area",
            "box_x_m": rg.BOX_X, "box_half_width_m": rg.BOX_Y}
GATE = {"min_dev_covered": 20, "min_dev_blocks": 10,
        "min_fidelity_difference_lower95_per_100": 0.0,
        "scope": "prerequisite for exploratory headroom only; not counterfactual or deployment validation"}
SOURCE_FILES = ca.SOURCE_FILES + ("src/goalkeeper_box_release.py",)
TEST_FILES = ca.TEST_FILES + ("tests/test_goalkeeper_box_release.py",)


def box_flags(d: rg.DenseSection, sign: float, team: str) -> np.ndarray:
    """Same release-time prefix checks, but the last contact must originate in the box."""
    near, nearest = rd.contact_state(d)
    k = DETECTOR["free_frames"]
    ball = rg.to_goal_frame(d.ball.astype(float), sign)
    vel = np.full_like(ball, np.nan)
    vel[k:] = (ball[k:] - ball[:-k]) / (k / rg.FPS)
    speed = np.linalg.norm(vel, axis=1)
    inside = ((ball[:, 0] > 0) & (ball[:, 0] <= rg.BOX_X) & (np.abs(ball[:, 1]) <= rg.BOX_Y))
    origin = np.zeros(d.frames, dtype=bool)
    origin[k:] = inside[:-k] & near[:-k]
    passer = np.full(d.frames, -1, dtype=int)
    passer[k:] = nearest[:-k]
    opponent = np.zeros(d.frames, dtype=bool)
    tracked = passer >= 0
    opponent[tracked] = np.asarray(d.teams)[passer[tracked]] != team
    return (inside & origin & opponent & rg._window_all(~near, k)
            & rg._window_all(d.status == 1, DETECTOR["live_frames"])
            & rg._window_all(d.ball_z <= DETECTOR["low_ball_z_m"], k + 1)
            & (vel[:, 0] < 0) & (speed >= DETECTOR["min_ball_speed"])
            & (speed <= DETECTOR["max_ball_speed"])
            & (np.arange(d.frames) >= DETECTOR["history_frames"]))


def box_items(sections: dict, sheet: dict, match: str) -> list:
    items = []
    for d in rg.densify(sections).values():
        for team, ctx in rg.team_contexts(d, sheet).items():
            if ctx["sign"] is None:
                continue
            attacking = [p for t, ks in sheet["keepers"].items() if t != team for p in ks]
            for f in rd.detect_release_cutoffs(box_flags(d, ctx["sign"], team)):
                ep = rd.build_episode_k(d, match, team, ctx, f, attacking,
                                        DETECTOR["velocity_frames"], "B")
                ep.origin = "attacking"
                item = rd._item(d, ep, ctx, f"{match}|{d.name}|{ep.block:02d}")
                item["max_height_before_event_m"] = None
                if ep.status == "eligible" and ep.future_ok:
                    seconds = item["factual"]["observed"]["time"]
                    n = rg.FUT_FRAMES if seconds is None else int(round(seconds * rg.FPS))
                    height = d.ball_z[f:f + n + 1]
                    if np.isfinite(height).all():
                        item["max_height_before_event_m"] = float(height.max())
                items.append(item)
    return sorted(items, key=lambda x: (x["episode"].section, x["episode"].frame, x["episode"].team))


def source_hashes() -> dict:
    return {name: co.sha256_file(REPO / name) for name in SOURCE_FILES + TEST_FILES}


def init_run(run_dir: Path, config_path: Path) -> None:
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"refusing nonempty run directory: {run_dir}")
    config = co.read_json(config_path)
    if config["roles"] != ROLES:
        raise co.IntegrityError("only the registered M01/M03/M05/M07 fit and M02 development roles are permitted")
    selection_path = Path(config["calibration_selection"])
    selection = co.read_json(selection_path)
    if selection["frozen_rule"] != "tti_drag":
        raise co.IntegrityError("expected the delivered frozen drag-rule comparator")
    names = [name for m in ROLES["fit"] + ROLES["development"] for name in (f"{m}.npz", f"{m}_sheet.json")]
    protocol = {**config, "registered_utc": co.utcnow(), "source_sha256": source_hashes(),
                "input_sha256": {n: co.sha256_file(Path(config["cache_dir"]) / n) for n in names},
                "selection_sha256": co.sha256_file(selection_path), "frozen_variant": selection["frozen_variant"],
                "detector": DETECTOR, "gate": GATE,
                "closed": ["M04", "M06", "SoccerTrack", "PR #3", "PR #5"],
                "no_training": True, "development_reused": True}
    run_dir.mkdir(parents=True, exist_ok=True)
    co.atomic_json(run_dir / "protocol_registered.json", protocol)
    co.atomic_write(run_dir / "protocol_registered.sha256",
                    (co.sha256_file(run_dir / "protocol_registered.json") + "\n").encode())


def verify_registration(run: co.Run) -> dict:
    path = run.dir / "protocol_registered.json"
    if co.sha256_file(path) != (run.dir / "protocol_registered.sha256").read_text().strip():
        raise co.IntegrityError("registered protocol changed")
    p = co.read_json(path)
    if p["source_sha256"] != source_hashes():
        raise co.IntegrityError("source or tests changed since registration")
    if co.sha256_file(p["calibration_selection"]) != p["selection_sha256"]:
        raise co.IntegrityError("delivered calibration selection changed")
    return p


def variant(p: dict) -> rc.Variant:
    v = p["frozen_variant"]
    return rc.Variant(v["name"], v["drag_per_s"], v["contact_radius_m"])


class Data:
    def __init__(self, protocol: dict):
        self.protocol = protocol
        self.cache: dict[str, list] = {}

    def items(self, match: str) -> list:
        if match not in ROLES["fit"] + ROLES["development"]:
            raise co.IntegrityError(f"closed match requested: {match}")
        if match not in self.cache:
            p = self.protocol
            for name in (f"{match}.npz", f"{match}_sheet.json"):
                if co.sha256_file(Path(p["cache_dir"]) / name) != p["input_sha256"][name]:
                    raise co.IntegrityError(f"input changed: {name}")
            self.cache.clear()
            self.cache[match] = box_items(rg.load_cache(Path(p["cache_dir"]) / f"{match}.npz"),
                                          co.read_json(Path(p["cache_dir"]) / f"{match}_sheet.json"), match)
        return self.cache[match]


def registry(run: co.Run, data: Data, match: str, p: dict) -> dict:
    rel = f"registry/{match}.json"
    saved = run.read_unit(rel)
    if saved is not None:
        return saved["support"]
    rows = []
    for item in data.items(match):
        co.check_heavy(p)
        ep = item["episode"]
        row = {**ep.descriptor(), "sid": ep.episode_id, "block": item["label"],
               "max_height_before_event_m": item["max_height_before_event_m"],
               "covered": False, "factual": item["factual"]}
        if ca.covered(item):
            obs = item["factual"]["observed"]
            replay = rc.factual_replay(item["start"], obs["keeper_displacement"],
                                       obs["keeper_displacement_s"], variant(p))
            if replay["class"] == "not_representable":
                raise co.IntegrityError("frozen and v2 factual replay representability disagree")
            row.update(covered=True, observed=obs["class"], replay=replay,
                       rule=rc.tti_baseline(item["start"], variant(p).drag))
        rows.append(row)
    support = {"match": match, "candidates": len(rows),
               "statuses": dict(Counter(r["status"] for r in rows)),
               "eligible_with_future": sum(r["status"] == "eligible" and r["future_ok"] for r in rows),
               "covered": sum(r["covered"] for r in rows),
               "blocks": len({r["block"] for r in rows if r["covered"]}),
               "observed_counts": dict(Counter(r["factual"]["observed"]["class"]
                                               for r in rows if r["factual"] is not None)),
               "height_above_1m_before_event": sum(r["max_height_before_event_m"] is not None
                                                  and r["max_height_before_event_m"] > 1 for r in rows)}
    run.write_unit(rel, {"support": support, "rows": rows})
    run.log("registry_done", **support, **run.cpu_ratio())
    return support


def assess(rows: list) -> dict:
    cov = [r for r in rows if r["covered"]]
    result = {"covered": len(cov), "blocks": len({r["block"] for r in cov}),
              "observed_counts": dict(Counter(r["observed"] for r in cov))}
    if cov:
        sim_correct = lambda r: r["replay"]["class"] == r["observed"]
        rule_correct = lambda r: r["rule"] == r["observed"]
        result.update(simulator_agreement=float(np.mean([sim_correct(r) for r in cov])),
                      rule_agreement=float(np.mean([rule_correct(r) for r in cov])),
                      paired=r3.paired(cov, lambda r: float(sim_correct(r)) - float(rule_correct(r))),
                      simulator_confusion=dict(Counter(f"{r['observed']}->{r['replay']['class']}" for r in cov)))
    return co.sanitize(result)


def prerequisite(audit: dict) -> dict:
    dev = audit["development"]
    reasons = []
    if dev["covered"] < GATE["min_dev_covered"]:
        reasons.append("fewer than 20 covered development scenes")
    if dev["blocks"] < GATE["min_dev_blocks"]:
        reasons.append("fewer than 10 development time blocks")
    lo = dev.get("paired", {}).get("ci95_per_100", [None, None])[0]
    if lo is None or lo < GATE["min_fidelity_difference_lower95_per_100"]:
        reasons.append("factual replay is not established at least as accurate as the frozen rule")
    return {"proceed": not reasons, "reasons": reasons, "checked_utc": co.utcnow()}


def audit(run: co.Run) -> dict:
    groups, support = {}, []
    for role, matches in ROLES.items():
        rows = []
        for match in matches:
            unit = run.read_unit(f"registry/{match}.json")
            if unit is None:
                raise co.IntegrityError(f"missing completed registry {match}")
            rows.extend(unit["rows"])
            support.append(unit["support"])
        groups[role] = assess(rows)
    result = {**groups, "support": support}
    result["gate"] = prerequisite(result)
    run.write_unit("audit/audit.json", result)
    return result


def run_truth(run: co.Run, data: Data, p: dict, role: str) -> dict:
    phase = "dev_truth" if role == "development" else "fit_truth"
    count = 0
    for match in ROLES[role]:
        items = [it for it in data.items(match) if it["start"] is not None]
        for label in sorted({it["label"] for it in items}):
            rel = f"{phase}/{label.replace('|', '_')}.json"
            unit = run.read_unit(rel)
            if unit is None:
                co.check_heavy(p, expected_seconds=120)
                records = []
                for it in [it for it in items if it["label"] == label]:
                    rec = rc.calibrated_scene(it["start"], variant(p), stress=role == "development",
                                              sentinel=role == "development", fast=role == "development")
                    rec.update(match=match, block=label)
                    records.append(rec)
                unit = {"records": records}
                run.write_unit(rel, unit)
                run.log("block_done", phase=phase, block=label, scenes=len(records), **run.cpu_ratio())
            count += len(unit["records"])
    return {"scenes": count}


def report(summary: dict) -> str:
    lines = ["# Inside-box release feasibility follow-up", "",
             "This is development-only; candidates are not labelled shots or 1v1s.", "",
             "| Match | Candidates | Eligible with future | Covered | Time blocks |",
             "|---|---:|---:|---:|---:|"]
    for r in summary.get("audit", {}).get("support", []):
        lines.append(f"| {r['match']} | {r['candidates']} | {r['eligible_with_future']} | {r['covered']} | {r['blocks']} |")
    lines += ["", "## Factual replay prerequisites", ""]
    for role in ROLES:
        a = summary.get("audit", {}).get(role, {})
        lines.append(f"- {role}: {json.dumps(a, sort_keys=True)}")
    lines += ["", "Continuation gate: " + json.dumps(summary.get("audit", {}).get("gate", {})), "",
              "## Headroom", "", json.dumps(summary.get("headroom", {"status": "not run"}), sort_keys=True), "",
              "## Interpretation", "",
              "- The existing outside-box calibration's equal point accuracy is not an equivalence test.",
              "- Its zero observed headroom does not prove counterfactual validity or impossibility in other decisions.",
              "- Drag 0.65/s and radius 1 m remain exploratory frozen parameters, not repository defaults.",
              "- An actual pass, shot quality, or action-responsive pass model is not validated by these proximity labels.",
              "- M04/M06 and SoccerTrack remain closed. No learned forecaster was trained or evaluated.",
              "- The 23:00 local cutoff and 22:15 heavy-work stop remain in force; do not pad compute.", ""]
    return "\n".join(lines)


def analyse(run: co.Run, p: dict) -> dict:
    result = {"study": "inside-box release feasibility", "created_utc": co.utcnow(),
              "deadlines": p["deadlines"], "variant": p["frozen_variant"],
              "audit": run.read_unit("audit/audit.json"),
              "stages": {k: v["status"] for k, v in run.state()["stages"].items()}}
    if result["audit"] is None:
        result["audit"] = {}
    if run.state()["stages"].get("dev_truth", {}).get("status") == "done":
        result["headroom"] = ca.headroom(run)
    run.results.mkdir(exist_ok=True)
    co.atomic_json(run.results / "summary.json", result)
    co.atomic_write(run.results / "report.md", report(result).encode())
    co.write_csv(run.results / "support.csv", [
        {k: row[k] for k in ("match", "candidates", "eligible_with_future", "covered", "blocks")}
        for row in result["audit"].get("support", [])],
        ["match", "candidates", "eligible_with_future", "covered", "blocks"])
    return {"headroom_run": "headroom" in result, "gate": result["audit"].get("gate")}


def execute(run: co.Run, p: dict) -> int:
    data = Data(p)
    stage = lambda name, deps, fn, heavy=True: r3.run_stage(run, p, name, deps, fn, heavy)
    stage("env", [], lambda: co.stage_env(run, p), False)
    stage("inputs", [], lambda: r3.stage_inputs(p), False)
    regs = []
    for match in ROLES["fit"] + ROLES["development"]:
        name = f"registry:{match}"
        regs.append(name)
        stage(name, ["env", "inputs"], lambda m=match: registry(run, data, m, p))
    run.state()["stages"].pop("audit", None)
    audit_status = stage("audit", regs, lambda: audit(run), False)
    gate = run.read_unit("audit/audit.json") if audit_status == "done" else None
    if gate is not None and gate["gate"]["proceed"]:
        stage("fit_truth", ["audit"], lambda: run_truth(run, data, p, "fit"))
        stage("dev_truth", ["fit_truth"], lambda: run_truth(run, data, p, "development"))
    elif gate is not None:
        run.log("continuation_blocked", reasons=gate["gate"]["reasons"])
    run.state()["stages"].pop("analysis", None)
    stage("analysis", [], lambda: analyse(run, p), False)
    stages = run.state()["stages"]
    expected = ["env", "inputs", "audit", "analysis"] + regs
    if gate is not None and gate["gate"]["proceed"]:
        expected += ["fit_truth", "dev_truth"]
    if any(v["status"] == "failed" for v in stages.values()):
        return 1
    return 0 if all(stages.get(k, {}).get("status") == "done" for k in expected) else 2


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--init", action="store_true")
    ap.add_argument("--config", type=Path)
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args(argv)
    if args.status:
        print(json.dumps(co.status(args.run_dir), indent=1))
        return 0
    if args.init:
        if args.config is None:
            ap.error("--init requires --config")
        init_run(args.run_dir, args.config)
        return 0
    run = co.Run(args.run_dir)
    try:
        run.acquire()
    except co.LockHeld as exc:
        print(json.dumps({"exit_code": 3, "reason": str(exc)}))
        return 3
    code = 1
    try:
        p = verify_registration(run)
        verified = run.verify_all_receipts()
        co._apply_runtime_limits()
        run.log("coordinator_start", receipts=verified, deadlines=p["deadlines"])
        code = execute(run, p)
    except co.IntegrityError as exc:
        run.log("integrity_failure", error=str(exc))
        code = 4
    except Exception as exc:
        run.log("coordinator_error", error=repr(exc), traceback=traceback.format_exc())
    finally:
        co.atomic_json(run.dir / "exit_status.json", {"exit_code": code, "utc": co.utcnow(), "pid": os.getpid()})
        run.log("coordinator_exit", exit_code=code)
        run.release()
    return code


if __name__ == "__main__":
    sys.exit(main())
