"""Single resumable coordinator for the v3 release-time headroom study (development only).

Usage (from the repository root):
  python -m src.goalkeeper_release_coordinator --run-dir RUN --init --config CONFIG.json
  python -m src.goalkeeper_release_coordinator --run-dir RUN            # run or resume
  python -m src.goalkeeper_release_coordinator --run-dir RUN --status

Question: when the keeper's decision is moved to ball-flight onset (pass
release), does the development match show at least 3 per 100 hindsight
headroom over the best simple comparator? Only fit (M01/M03/M05/M07) and
development (M02) caches are registered; held matches are never opened.

Lock, receipts, quarantine and atomic writes are reused from the v2
coordinator. Durations use monotonic clocks. Exit codes: 0 complete,
1 error, 2 stopped at a deadline (partial, analysable), 3 lock held,
4 integrity failure.
"""

from __future__ import annotations

import os
import sys

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                  "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[_name] = "2"

import argparse
import json
import math
import time
import traceback
import zipfile
from pathlib import Path

import numpy as np

from . import goalkeeper_real_geometry as rg
from . import goalkeeper_release_decision as rd
from . import goalkeeper_tracking_pilot as gk
from . import goalkeeper_v2_coordinator as v2c
from .goalkeeper_v2_coordinator import (IntegrityError, LockHeld, Run, atomic_json, atomic_write, read_json,
                                        sanitize, sha256_bytes, sha256_file, utcnow)

REPO = Path(__file__).resolve().parents[1]
SOURCE_FILES = ("src/goalkeeper_counterfactual.py", "src/goalkeeper_tracking_pilot.py",
                "src/player_centric_visibility.py", "src/goalkeeper_real_geometry.py",
                "src/goalkeeper_v2_coordinator.py", "src/goalkeeper_release_decision.py",
                "src/goalkeeper_release_coordinator.py")
TEST_FILES = ("tests/test_goalkeeper_release_decision.py", "tests/test_goalkeeper_release_coordinator.py",
              "tests/test_goalkeeper_real_geometry.py", "tests/test_goalkeeper_v2_coordinator.py")
GATE = {"min_point_gain_per_100": 3.0, "lower_bound_gt": 0.0, "min_dev_scenes": 20,
        "numerics": "fine-dt sentinel on every development release scene must not be 'unstable'",
        "estimand": "M02 release scenes, nominal attacker, primary scoring: rate(comparator) - rate(hindsight_episode)",
        "verdicts": {"HEADROOM_FOUND_DEV": "point >= 3 and 95% lower bound > 0 and numerics not unstable",
                     "HEADROOM_INCONCLUSIVE_DEV": "point >= 3 but lower bound <= 0 or numerics unstable",
                     "NO_DEMONSTRATED_HEADROOM_DEV": "point < 3",
                     "INSUFFICIENT_SUPPORT": "fewer than 20 evaluated development release scenes"}}


# --------------------------------------------------------------- protocol

def source_hashes() -> dict:
    return {name: sha256_file(REPO / name) for name in SOURCE_FILES}


def build_protocol(config: dict) -> dict:
    cache_dir = Path(config["cache_dir"])
    roles = config["roles"]
    if set(roles) != {"fit", "development"}:
        raise IntegrityError("only fit and development roles may be registered in this study")
    fitdev = roles["fit"] + roles["development"]
    inputs = {name: sha256_file(cache_dir / name) for m in fitdev for name in (f"{m}.npz", f"{m}_sheet.json")}
    protocol = dict(config)
    protocol.update({
        "registered_utc": utcnow(),
        "source_sha256": source_hashes(),
        "input_sha256": inputs,
        "release_detector": rd.RELEASE, "late_cutoff": rd.LATE, "fast_menu_diagnostic": rd.FAST_MENU,
        "observer": rg.OBSERVER, "actor": rg.ACTOR, "keeper_speed_mps": rg.KEEPER_SPEED,
        "factual": rg.FACTUAL,
        "simulation": {"reused_unchanged": "goalkeeper_real_geometry v2 menu, simulate_branch, censor_time, "
                                           "truth_outcomes, plan, ttb_margin, scoring and draws",
                       "first_interval_s": rg.T1, "menu": list(rg.MENU), "horizon_s": gk.HORIZON,
                       "primary_dt": rg.PRIMARY_DT, "sentinel_dt": rg.SENTINEL_DT, "planner_dt": rg.PLANNER_DT,
                       "eval_draws": rg.EVAL_DRAWS, "planner_draws": gk.PLANNER_DRAWS,
                       "scores": {"primary": rg.PRIMARY_SCORE, "pessimistic": rg.PESSIMISTIC_SCORE}},
        "policies": {"comparator_pool": list(rg.COMPARATOR_POOL), "ttb_grid": [rg.jnum(t) for t in rg.TTB_GRID],
                     "ttb_selection": "fit release scenes, equal-weight match rate, nominal primary; ties -> smaller "
                                      "threshold; if fit_release is incomplete the TTB policies leave the pool",
                     "comparator_selection": "lowest development release nominal primary rate; ties -> pool order "
                                             "(selected on the same scenes, so headroom is conservative)",
                     "references": ["oracle_path (true attacker path through the CV planner)",
                                    "hindsight_episode (best single action per scene after outcomes)",
                                    "hindsight_draw (best action per draw)"],
                     "no_learned_forecaster": "no model is trained or loaded in this study"},
        "phases": {"dev_release": "every M02 release scene; nominal + stress + fine-dt sentinel + fast menu",
                   "fit_release": "every fit release scene; nominal + stress + fast menu (TTB thresholds, support)",
                   "dev_late": "paired decision 0.4 s later in the same play; nominal only",
                   "fit_late": "paired decision 0.4 s later; nominal only"},
        "gate": GATE,
        "bootstrap": {"n_boot": 10000, "seed": 20261129, "block_seconds": rg.BLOCK_SECONDS,
                      "weighting": "equal weight per match; 120 s blocks resampled within match"},
        "closed": ["M04", "M06", "SoccerTrack 118577/128058/117092/118578", "GitHub PRs #3 and #5"],
    })
    return sanitize(protocol)


def init_run(run_dir: Path, config_path: Path) -> None:
    run_dir = Path(run_dir)
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"{run_dir} already exists and is not empty")
    run_dir.mkdir(parents=True, exist_ok=True)
    protocol = build_protocol(read_json(config_path))
    atomic_json(run_dir / "protocol_registered.json", protocol)
    digest = gk.json_digest(read_json(run_dir / "protocol_registered.json"))
    (run_dir / "protocol_registered.sha256").write_text(digest + "\n", encoding="utf-8")
    print(json.dumps({"run_dir": str(run_dir), "protocol_sha256": digest}))


def verify_registration(run: Run) -> dict:
    path = run.dir / "protocol_registered.json"
    if not path.exists():
        raise IntegrityError("protocol_registered.json is missing; run --init first")
    protocol = read_json(path)
    expected = (run.dir / "protocol_registered.sha256").read_text(encoding="utf-8").strip()
    if gk.json_digest(protocol) != expected:
        raise IntegrityError("registered protocol changed")
    if protocol["source_sha256"] != source_hashes():
        raise IntegrityError("source files changed since registration")
    return protocol


# ------------------------------------------------------------------- data

class Data:
    def __init__(self, protocol: dict):
        self.protocol = protocol
        self._items = {}

    def _verified(self, name: str) -> Path:
        path = Path(self.protocol["cache_dir"]) / name
        if sha256_file(path) != self.protocol["input_sha256"].get(name):
            raise IntegrityError(f"input {name} does not match its registered SHA-256")
        return path

    def items(self, match: str) -> tuple:
        if match not in self._items:
            if len(self._items) >= 2:
                self._items.pop(next(iter(self._items)))
            sections = rg.load_cache(self._verified(f"{match}.npz"))
            sheet = read_json(self._verified(f"{match}_sheet.json"))
            self._items[match] = rd.release_items(sections, sheet, match)
        return self._items[match]


def _row(item: dict) -> dict:
    row = item["episode"].descriptor()
    row.update({"label": item["label"], "factual": item["factual"]})
    return row


def items_digest(items: list) -> str:
    rows = []
    for it in items:
        late = it.get("late")
        rows.append([it["episode"].descriptor(), it.get("late_status"),
                     None if late is None else late["episode"].descriptor()])
    return gk.json_digest(sanitize(rows))


def registry_match(run: Run, data: Data, match: str) -> dict:
    rel = f"registry/{match}.json"
    items, verification = data.items(match)
    digest = items_digest(items)
    unit = run.read_unit(rel)
    if unit is not None:
        if unit["digest"] != digest:
            raise IntegrityError(f"recomputed {match} registry differs from its checkpoint")
        return _registry_summary(unit)
    t0 = time.monotonic()
    rows = []
    for it in items:
        row = _row(it)
        row["evaluator"] = it.get("evaluator")
        row["late_status"] = it.get("late_status")
        row["late"] = None if it.get("late") is None else _row(it["late"])
        rows.append(row)
    unit = {"match": match, "episodes": sanitize(rows), "digest": digest, "verification": sanitize(verification),
            "seconds": round(time.monotonic() - t0, 2)}
    run.write_unit(rel, unit)
    summary = _registry_summary(unit)
    run.log("registry_done", match=match, **summary)
    return summary


def _registry_summary(unit: dict) -> dict:
    statuses = {}
    for row in unit["episodes"]:
        statuses[row["status"]] = statuses.get(row["status"], 0) + 1
    eligible = [r for r in unit["episodes"] if r["status"] == "eligible"]
    late = {}
    for r in eligible:
        late[r["late_status"]] = late.get(r["late_status"], 0) + 1
    return {"releases": len(unit["episodes"]), "statuses": statuses, "eligible": len(eligible),
            "future_ok": sum(bool(r["future_ok"]) for r in eligible),
            "blocks": len({r["label"] for r in eligible if r["future_ok"]}), "late_status": late,
            "late_with_future": sum(bool(r["late"] and r["late"]["status"] == "eligible" and r["late"]["future_ok"])
                                    for r in eligible),
            "digest": unit["digest"]}


# ----------------------------------------------------------------- stages

def stage_inputs(protocol: dict) -> dict:
    out = {}
    for name, digest in protocol["input_sha256"].items():
        if sha256_file(Path(protocol["cache_dir"]) / name) != digest:
            raise IntegrityError(f"input {name} changed since registration")
        out[name] = digest
    return {"inputs_verified": out}


def _limit(protocol: dict, key: str, default=None):
    return protocol.get("limits", {}).get(key, default)


PHASES = {"dev_release": {"late": False, "stress": True, "sentinel": True, "fast": True},
          "fit_release": {"late": False, "stress": True, "sentinel": False, "fast": True},
          "dev_late": {"late": True, "stress": False, "sentinel": False, "fast": False},
          "fit_late": {"late": True, "stress": False, "sentinel": False, "fast": False}}


def scene_items(data: Data, match: str, late: bool) -> list:
    out = []
    for it in data.items(match)[0]:
        if it["start"] is None:
            continue
        if not late:
            out.append((it, it))
        elif it.get("late") is not None and it["late"]["start"] is not None:
            out.append((it["late"], it))
    return out


def scene_record(item: dict, release: dict, phase: str) -> dict:
    cfg = PHASES[phase]
    s, ep = item["start"], item["episode"]
    record = rd.evaluate_release_scene(s, stress=cfg["stress"], sentinel=cfg["sentinel"], fast=cfg["fast"])
    record.update({"kind": phase, "match": ep.match, "block": release["label"], "sentinel_member": cfg["sentinel"],
                   "release_sid": release["start"].sid, "late_status": release.get("late_status"),
                   "observed_class": item["factual"]["observed"]["class"],
                   "observed_time_s": item["factual"]["observed"]["time"],
                   "keeper_reach_s": item["factual"]["keeper_reach_s"], "actor_tti_s": ep.actor_tti_s,
                   "evaluator": release.get("evaluator")})
    return sanitize(record)


def run_phase(run: Run, data: Data, protocol: dict, matches: list, phase: str) -> dict:
    cfg = PHASES[phase]
    done = scenes = 0
    total_seconds = 0.0
    queue = []
    for match in matches:
        pairs = scene_items(data, match, cfg["late"])
        labels = sorted({release["label"] for _, release in pairs})[:_limit(protocol, f"max_{phase}_blocks")]
        queue += [(match, label, [p for p in pairs if p[1]["label"] == label]) for label in labels]
    for i, (match, label, pairs) in enumerate(queue):
        rel = f"{phase}/{label.replace('|', '_')}.json"
        unit = run.read_unit(rel)
        if unit is None:
            v2c.check_heavy(protocol)
            t0 = time.monotonic()
            records = [scene_record(item, release, phase) for item, release in pairs]
            unit = {"phase": phase, "block": label, "records": records, "seconds": round(time.monotonic() - t0, 2)}
            run.write_unit(rel, unit)
            run.log("block_done", phase=phase, block=label, scenes=len(records), seconds=unit["seconds"],
                    progress=f"{i + 1}/{len(queue)}", **run.cpu_ratio())
        done += 1
        scenes += len(unit["records"])
        total_seconds += unit["seconds"]
    return {"blocks": done, "scenes": scenes, "unit_seconds_monotonic": round(total_seconds, 1)}


def records_of(run: Run, phase: str) -> list:
    out = []
    for rel in run.units(phase + "/"):
        unit = run.read_unit(rel)
        if unit is None:
            raise IntegrityError(f"{rel} failed receipt verification while being read")
        out.extend(unit["records"])
    return out


# --------------------------------------------------------------- analysis

def ttb_thresholds(records: list) -> tuple:
    by_match = {}
    for r in records:
        by_match.setdefault(r["match"], []).append(r)
    thresholds, grid = {}, {}
    for variant in ("long", "intercept"):
        best, table = None, []
        for theta in rg.TTB_GRID:
            rates = [np.mean([rg.table_score(r["truth"]["nominal"], rg.ttb_policy(
                rg.unnum(r["ttb"]["margin"]), r["ttb"]["claim_x"], r["keeper_pos"][0], theta, variant, r["feasible"]))
                for r in rows]) for rows in by_match.values()]
            rate = float(np.mean(rates))
            table.append({"threshold": rg.jnum(theta), "fit_rate_per_100": 100 * rate})
            if best is None or rate < best[0] - 1e-12:
                best = (rate, theta)
        thresholds[variant] = rg.jnum(best[1])
        grid[variant] = table
    return thresholds, grid


def paired(records: list, fn, n_boot: int = 10_000) -> dict:
    values, matches, blocks = [], [], []
    for r in records:
        v = fn(r)
        if v is None:
            continue
        values.append(float(v))
        matches.append(r["match"])
        blocks.append(r["block"])
    out = rg.block_bootstrap(values, matches, blocks, n_boot=n_boot)
    out.update({"n": len(values), "helps": int(sum(v > 1e-12 for v in values)),
                "harms": int(sum(v < -1e-12 for v in values))})
    return sanitize(out)


def scene_headroom(r: dict, comparator: str, thresholds: dict, table: str = "nominal") -> float:
    return v2c.scene_value(r, comparator, thresholds, table) - rg.hindsight(r["truth"][table])[0]


def outcome_mix(records: list, table: str = "nominal") -> dict:
    out = {}
    for action in rg.MENU:
        counts, n = {}, 0
        for r in records:
            rows = r["truth"].get(table, {}).get(action)
            for kind, _ in rows or ():
                key = "censored" if kind.startswith("censored") else kind
                counts[key] = counts.get(key, 0) + 1
                n += 1
        if n:
            out[action] = {k: round(v / n, 4) for k, v in sorted(counts.items())}
    return out


def divergence_summary(records: list, table: str) -> dict:
    rows = [r["divergence"][table] for r in records if table in r.get("divergence", {})]
    if not rows:
        return {"n": 0}
    return {"n": len(rows),
            "scenes_any_score_difference": int(sum(x["draws_score_differs"] > 0 for x in rows)),
            "scenes_any_class_difference": int(sum(x["draws_class_differs"] > 0 for x in rows)),
            "draw_fraction_score_differs": float(sum(x["draws_score_differs"] for x in rows)
                                                 / max(1, sum(x["draws"] for x in rows)))}


def population(records: list, comparator: str, thresholds: dict, pool: tuple) -> dict:
    if not records:
        return {"n_scenes": 0, "available": False}
    policies = tuple(pool) + ("cv_planner", "oracle_path", "hindsight_episode", "hindsight_draw")
    has_stress = all("stress" in r["truth"] for r in records)
    has_fast = all("fast" in r["truth"] for r in records)
    res = {"available": True, "n_scenes": len(records), "comparator": comparator,
           "matches": sorted({r["match"] for r in records}),
           "blocks": {m: len({r["block"] for r in records if r["match"] == m}) for m in sorted({r["match"] for r in records})},
           "rates_per_100": {"nominal": v2c.policy_rates(records, policies, thresholds),
                             "pessimistic": v2c.policy_rates(records, policies, thresholds, coding="pessimistic")},
           "hindsight_episode_vs_comparator": v2c.contrast(records, comparator, "hindsight_episode", thresholds),
           "hindsight_draw_vs_comparator": v2c.contrast(records, comparator, "hindsight_draw", thresholds),
           "oracle_path_vs_comparator": v2c.contrast(records, comparator, "oracle_path", thresholds),
           "hindsight_episode_vs_cv": v2c.contrast(records, "cv_planner", "hindsight_episode", thresholds),
           "oracle_path_vs_cv": v2c.contrast(records, "cv_planner", "oracle_path", thresholds),
           "comparator_minus_cv": v2c.contrast(records, comparator, "cv_planner", thresholds),
           "pessimistic_hindsight_vs_comparator": v2c.contrast(records, comparator, "hindsight_episode", thresholds,
                                                               coding="pessimistic"),
           "outcome_mix_nominal": outcome_mix(records),
           "divergence_nominal": divergence_summary(records, "nominal")}
    if has_stress:
        res["rates_per_100"]["stress"] = v2c.policy_rates(records, policies, thresholds, "stress")
        res["stress_hindsight_vs_comparator"] = v2c.contrast(records, comparator, "hindsight_episode", thresholds,
                                                             "stress")
    if has_fast:
        res["fast_menu_hindsight_vs_comparator"] = paired(
            records, lambda r: v2c.scene_value(r, comparator, thresholds) - rg.hindsight(r["truth"]["fast"])[0])
        res["fast_menu_rates_per_100"] = {a: 100 * float(np.mean([rg.table_score(r["truth"]["fast"], a)
                                                                  for r in records if a in r["truth"]["fast"]]))
                                          for a in rg.MENU if any(a in r["truth"]["fast"] for r in records)}
        res["divergence_fast"] = divergence_summary(records, "fast")
    return sanitize(res)


def late_pairing(release: list, late: list, comparator: str, thresholds: dict) -> dict:
    """Per play: release headroom minus headroom at the decision 0.4 s later.

    A play touched or dead before the later moment has no later decision, so its later headroom is 0.
    """
    by_release = {r["release_sid"]: r for r in late}
    reasons = {}

    def diff(r):
        h_release = scene_headroom(r, comparator, thresholds)
        if r["late_status"] in ("resolved_before_late", "dead_before_late"):
            reasons[r["late_status"]] = reasons.get(r["late_status"], 0) + 1
            return h_release
        if r["sid"] in by_release:
            reasons["evaluated"] = reasons.get("evaluated", 0) + 1
            return h_release - scene_headroom(by_release[r["sid"]], comparator, thresholds)
        key = "excluded:" + str(r["late_status"] if r["late_status"] != "late" else "late_not_evaluable")
        reasons[key] = reasons.get(key, 0) + 1
        return None

    out = paired(release, diff)
    out["pairs"] = dict(sorted(reasons.items()))
    out["late_population"] = {"n": len(late),
                              "hindsight_episode_vs_comparator": v2c.contrast(late, comparator, "hindsight_episode",
                                                                              thresholds) if late else None,
                              "divergence_nominal": divergence_summary(late, "nominal")}
    return sanitize(out)


def sentinel(records: list, comparator: str, thresholds: dict) -> dict:
    subset = [r for r in records if "sentinel" in r]
    out = {"n": len(subset)}
    if not subset:
        out["status"] = "unresolved"
        return out
    coarse = v2c.contrast(subset, comparator, "hindsight_episode", thresholds, "nominal", n_boot=2000)["estimate_per_100"]
    fine = v2c.contrast(subset, comparator, "hindsight_episode", thresholds, "fine", n_boot=2000)["estimate_per_100"]
    drift = fine - coarse
    reversal = coarse * fine < 0
    out.update({"dt_primary_per_100": coarse, "dt_half_per_100": fine, "drift_per_100": drift,
                "reversal": bool(reversal),
                "status": "unresolved" if len(subset) < 16 else
                          ("stable" if abs(drift) <= 0.5 and not reversal else "unstable")})
    pairs = [(r["sentinel"]["plans_check_dt"].get("cv:primary"), r["plans"]["cv:primary"]["action"]) for r in subset]
    pairs = [(x, y) for x, y in pairs if x is not None]
    out["cv_planner_action_agreement_check_dt"] = float(np.mean([x == y for x, y in pairs])) if pairs else None
    return sanitize(out)


def gate(primary: dict, numerics: dict, n: int) -> dict:
    est, (lo, hi) = primary.get("estimate_per_100"), primary.get("ci95_per_100", [None, None])
    if n < GATE["min_dev_scenes"] or est is None:
        verdict = "INSUFFICIENT_SUPPORT"
    elif est >= GATE["min_point_gain_per_100"] and lo is not None and lo > 0 and numerics.get("status") != "unstable":
        verdict = "HEADROOM_FOUND_DEV"
    elif est >= GATE["min_point_gain_per_100"]:
        verdict = "HEADROOM_INCONCLUSIVE_DEV"
    else:
        verdict = "NO_DEMONSTRATED_HEADROOM_DEV"
    return {"verdict": verdict, "estimate_per_100": est, "ci95_per_100": [lo, hi], "n_scenes": n,
            "numerics": numerics.get("status"), "rule": GATE["verdicts"][verdict]}


def _q(values) -> dict:
    return v2c._q([v for v in values if isinstance(v, (int, float))])


def support(run: Run, protocol: dict) -> tuple:
    rows_by_group, table = {"fit": [], "development": []}, []
    for role in ("fit", "development"):
        for m in protocol["roles"][role]:
            unit = run.read_unit(f"registry/{m}.json")
            rows = [] if unit is None else unit["episodes"]
            rows_by_group[role] += rows
            eligible = [r for r in rows if r["status"] == "eligible"]
            usable = [r for r in eligible if r["future_ok"]]
            first = [r["evaluator"]["first_contact_s"] for r in usable]
            reach = [r["factual"]["keeper_reach_s"] for r in usable]
            statuses, observed, late = {}, {}, {}
            for r in rows:
                key = r["status"].split(":")[0]
                statuses[key] = statuses.get(key, 0) + 1
            for r in usable:
                c = r["factual"]["observed"]["class"]
                observed[c] = observed.get(c, 0) + 1
                late[r["late_status"]] = late.get(r["late_status"], 0) + 1
            both = [(a, b) for a, b in zip(first, reach) if isinstance(a, (int, float)) and isinstance(b, (int, float))]
            table.append({"match": m, "role": role, "release_cutoffs": len(rows), "eligible": len(eligible),
                          "with_future": len(usable), "blocks": len({r["label"] for r in usable}),
                          "statuses": statuses, "observed_first_involvement": observed, "late_status": late,
                          "first_contact_after_cutoff_s": _q(first), "keeper_cv_reach_s": _q(reach),
                          "actor_tti_s": _q([r["actor_tti_s"] for r in usable]),
                          "v2_detector_fires_in_same_flight": sum(r["evaluator"]["v2_cutoff_lag_s"] is not None
                                                                  for r in usable),
                          "v2_cutoff_lag_s": _q([r["evaluator"]["v2_cutoff_lag_s"] for r in usable]),
                          "first_contact_before_T1": sum(a < rg.T1 for a, _ in both),
                          "keeper_reach_before_first_contact": sum(b < a for a, b in both),
                          "no_contact_within_4s": sum(a is None for a in first)})
    dev_rows = rows_by_group["development"]
    factual = v2c.factual_tables(rows_by_group, dev_rows) if dev_rows else {}
    return table, factual


def stage_analysis(run: Run, protocol: dict) -> dict:
    run.results.mkdir(parents=True, exist_ok=True)
    dev, fit = records_of(run, "dev_release"), records_of(run, "fit_release")
    dev_late, fit_late = records_of(run, "dev_late"), records_of(run, "fit_late")
    stages = run.state()["stages"]
    fit_complete = stages.get("fit_release", {}).get("status") == "done"
    if fit_complete and fit:
        thresholds, grid = ttb_thresholds(fit)
        pool = tuple(rg.COMPARATOR_POOL)
    else:
        thresholds, grid = {"long": None, "intercept": None}, {}
        pool = tuple(p for p in rg.COMPARATOR_POOL if not p.startswith("ttb"))
    rates = v2c.policy_rates(dev, pool, thresholds) if dev else {}
    comparator = min(pool, key=lambda p: (round(rates[p], 9), pool.index(p))) if dev else None
    summary = {"study": "v3 release-time headroom (development only)", "created_utc": utcnow(),
               "run": run.dir.name, "stages": {k: v.get("status") for k, v in stages.items()},
               "ttb_thresholds_fit": thresholds, "ttb_grid_fit": grid, "comparator_pool": list(pool),
               "comparator": comparator, "comparator_dev_rates_per_100": rates}
    if comparator is not None:
        summary["development"] = population(dev, comparator, thresholds, pool)
        summary["fit"] = population(fit, comparator, thresholds, pool)
        summary["numerics_dev"] = sentinel(dev, comparator, thresholds)
        summary["gate"] = gate(summary["development"]["hindsight_episode_vs_comparator"], summary["numerics_dev"],
                               len(dev))
        summary["late_pairing"] = {"development": late_pairing(dev, dev_late, comparator, thresholds),
                                   "fit": late_pairing(fit, fit_late, comparator, thresholds) if fit else None}
    else:
        summary["gate"] = {"verdict": "INSUFFICIENT_SUPPORT", "n_scenes": 0, "rule": GATE["verdicts"]["INSUFFICIENT_SUPPORT"]}
    table, factual = support(run, protocol)
    summary["support"] = table
    summary["factual_replay"] = factual
    summary["timing"] = timing(dev, fit, dev_late, fit_late)
    summary = sanitize(summary)
    atomic_json(run.results / "summary.json", summary)
    write_tables(run, summary)
    atomic_write(run.results / "report.md", report_md(summary).encode("utf-8"))
    info = package(run, protocol)
    return {"verdict": summary["gate"]["verdict"], **info}


def timing(*groups) -> dict:
    out = {}
    for name, records in zip(("dev_release", "fit_release", "dev_late", "fit_late"), groups):
        secs = [r["seconds"]["total"] for r in records]
        out[name] = {"scenes": len(records), "perf_counter_seconds": round(float(sum(secs)), 1),
                     "seconds_per_scene": round(float(np.mean(secs)), 2) if secs else None}
    return out


CONTRASTS = ("hindsight_episode_vs_comparator", "hindsight_draw_vs_comparator", "oracle_path_vs_comparator",
             "hindsight_episode_vs_cv", "oracle_path_vs_cv", "comparator_minus_cv",
             "pessimistic_hindsight_vs_comparator", "stress_hindsight_vs_comparator",
             "fast_menu_hindsight_vs_comparator")


def write_tables(run: Run, summary: dict) -> None:
    rows = []
    for pop in ("development", "fit"):
        res = summary.get(pop) or {}
        for key in CONTRASTS:
            c = res.get(key)
            if not c:
                continue
            rows.append({"population": pop, "contrast": key, "a": c.get("a", summary["comparator"]), "b": c.get("b"),
                         "n": c["n"], "estimate_per_100": c["estimate_per_100"], "ci95_lo": c["ci95_per_100"][0],
                         "ci95_hi": c["ci95_per_100"][1], "helps": c["helps"], "harms": c["harms"]})
        lp = (summary.get("late_pairing") or {}).get(pop)
        if lp:
            rows.append({"population": pop, "contrast": "release_minus_late_headroom", "a": "late+0.4s", "b": "release",
                         "n": lp["n"], "estimate_per_100": lp["estimate_per_100"], "ci95_lo": lp["ci95_per_100"][0],
                         "ci95_hi": lp["ci95_per_100"][1], "helps": lp["helps"], "harms": lp["harms"]})
    v2c.write_csv(run.results / "paired_results.csv", rows,
                  ["population", "contrast", "a", "b", "n", "estimate_per_100", "ci95_lo", "ci95_hi", "helps", "harms"])
    flat = []
    for row in summary["support"]:
        flat.append({"match": row["match"], "role": row["role"], "release_cutoffs": row["release_cutoffs"],
                     "eligible": row["eligible"], "with_future": row["with_future"], "blocks": row["blocks"],
                     "first_contact_median_s": row["first_contact_after_cutoff_s"].get("p50"),
                     "keeper_reach_median_s": row["keeper_cv_reach_s"].get("p50"),
                     "first_contact_before_T1": row["first_contact_before_T1"],
                     "keeper_reach_before_first_contact": row["keeper_reach_before_first_contact"],
                     "v2_detector_same_flight": row["v2_detector_fires_in_same_flight"],
                     "v2_cutoff_lag_median_s": row["v2_cutoff_lag_s"].get("p50"),
                     "resolved_before_late": row["late_status"].get("resolved_before_late", 0)})
    v2c.write_csv(run.results / "support_table.csv", flat, list(flat[0]) if flat else ["match"])
    trows = [{"phase": k, **v} for k, v in summary["timing"].items()]
    v2c.write_csv(run.results / "timing.csv", trows, ["phase", "scenes", "perf_counter_seconds", "seconds_per_scene"])


def _fmt(c) -> str:
    if not c or c.get("estimate_per_100") is None:
        return "n/a"
    lo, hi = c["ci95_per_100"]
    return f"{c['estimate_per_100']:+.2f} [{lo:+.2f}, {hi:+.2f}] (n={c['n']}, helps {c['helps']}, harms {c['harms']})"


def report_md(s: dict) -> str:
    g = s["gate"]
    lines = ["# v3 release-time goalkeeper headroom (development only)", "",
             f"Verdict: **{g['verdict']}** — {g.get('rule', '')}", ""]
    dev = s.get("development") or {}
    if dev.get("available"):
        nom = dev["rates_per_100"]["nominal"]
        lines += [f"Development M02: {dev['n_scenes']} release scenes in {sum(dev['blocks'].values())} blocks. "
                  f"Comparator (selected on these scenes): `{s['comparator']}` at {nom[s['comparator']]:.2f} adverse per 100; "
                  f"CV planner {nom['cv_planner']:.2f}; oracle path {nom['oracle_path']:.2f}; "
                  f"hindsight (episode) {nom['hindsight_episode']:.2f}; hindsight (draw) {nom['hindsight_draw']:.2f}.", "",
                  "| Contrast (adverse per 100, positive = second arm better) | Development | Fit (supporting) |",
                  "|---|---|---|"]
        fit = s.get("fit") or {}
        for key in CONTRASTS:
            lines.append(f"| {key} | {_fmt(dev.get(key))} | {_fmt(fit.get(key))} |")
        lp = s.get("late_pairing") or {}
        lines.append(f"| release headroom − headroom 0.4 s later | {_fmt(lp.get('development'))} | {_fmt(lp.get('fit'))} |")
        lines += ["", f"Numerics (fine-dt sentinel, all dev scenes): {s['numerics_dev'].get('status')} "
                      f"(drift {s['numerics_dev'].get('drift_per_100')}).",
                  f"Decision-sensitive scenes (any draw where actions differ in score), standard menu: dev "
                  f"{dev['divergence_nominal'].get('scenes_any_score_difference')}/{dev['divergence_nominal'].get('n')}, "
                  f"fit {fit.get('divergence_nominal', {}).get('scenes_any_score_difference')}/{fit.get('divergence_nominal', {}).get('n')}; "
                  f"fast menu: dev {dev.get('divergence_fast', {}).get('scenes_any_score_difference')}/{dev.get('divergence_fast', {}).get('n')}, "
                  f"fit {fit.get('divergence_fast', {}).get('scenes_any_score_difference')}/{fit.get('divergence_fast', {}).get('n')}.", ""]
    lines += ["## Support and timing at the release cutoff", "",
              "| Match | Role | Scenes | Blocks | First contact median s | Keeper CV reach median s | Contact < T1 | Keeper reach before contact | v2 fires same flight (median lag s) |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in s["support"]:
        lines.append(f"| {r['match']} | {r['role']} | {r['with_future']} | {r['blocks']} | "
                     f"{r['first_contact_after_cutoff_s'].get('p50', 'n/a')} | {r['keeper_cv_reach_s'].get('p50', 'n/a')} | "
                     f"{r['first_contact_before_T1']} | {r['keeper_reach_before_first_contact']} | "
                     f"{r['v2_detector_fires_in_same_flight']} ({r['v2_cutoff_lag_s'].get('p50', 'n/a')}) |")
    fr = (s.get("factual_replay") or {}).get("groups", {})
    if fr:
        lines += ["", "Factual replay (observed first tracking-proximity involvement vs simulator / time-to-ball rule): " +
                  "; ".join(f"{k}: simulator {v['replay_agreement']:.3f}, rule {v['baseline_agreement']:.3f} (covered {v['covered']})"
                            for k, v in fr.items() if v.get("covered"))]
    lines += ["", "Measured: tracking positions up to each cutoff, the next tracked contact and the keeper's observed "
              "next 0.5 s. Simulated: every alternative first move and its outcome (v2 simulator, unchanged).",
              "Hindsight headroom is an upper bound on what any adviser could gain at this decision moment in this simulator."]
    return "\n".join(lines) + "\n"


DENY_PARTS = v2c.DENY_PARTS
DENY_SUFFIXES = v2c.DENY_SUFFIXES


def package(run: Run, protocol: dict) -> dict:
    members = [(f"run/{n}", run.dir / n) for n in ("protocol_registered.json", "protocol_registered.sha256")
               if (run.dir / n).exists()]
    members += [(f"results/{p.name}", p) for p in sorted(run.results.glob("*")) if p.is_file()]
    members += [(f"source/{rel}", REPO / rel) for rel in SOURCE_FILES + TEST_FILES if (REPO / rel).exists()]
    extra = protocol.get("handover_inputs")
    if extra and Path(extra).exists():
        members += [(f"handover_inputs/{p.relative_to(extra).as_posix()}", p)
                    for p in sorted(Path(extra).rglob("*")) if p.is_file()]
    kept, refused = [], []
    for arc, path in members:
        parts = {part.lower() for part in Path(arc).parts}
        if parts & DENY_PARTS or path.suffix.lower() in DENY_SUFFIXES or path.stat().st_size > v2c.MAX_MEMBER_BYTES:
            refused.append(arc)
        else:
            kept.append((arc, path))
    blobs = {arc: path.read_bytes() for arc, path in kept}
    manifest = {"run": run.dir.name, "created_utc": utcnow(), "refused": refused,
                "files": {arc: {"sha256": sha256_bytes(b), "bytes": len(b)} for arc, b in blobs.items()}}
    out_dir = run.dir / "handover"
    out_dir.mkdir(exist_ok=True)
    zip_path = out_dir / f"gk_v3_release_handover_{run.dir.name}.zip"
    tmp = zip_path.with_name(zip_path.name + ".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("MANIFEST.json", json.dumps(manifest, indent=1, sort_keys=True))
        for arc, blob in blobs.items():
            zf.writestr(arc, blob)
    with zipfile.ZipFile(tmp) as zf:
        if zf.testzip() is not None:
            raise IntegrityError("handover ZIP failed its CRC test")
        for arc, info in manifest["files"].items():
            if sha256_bytes(zf.read(arc)) != info["sha256"]:
                raise IntegrityError(f"handover ZIP member {arc} differs from its source")
    os.replace(tmp, zip_path)
    digest = sha256_file(zip_path)
    atomic_write(zip_path.with_name(zip_path.name + ".sha256"), f"{digest}  {zip_path.name}\n".encode())
    return {"zip": str(zip_path), "zip_sha256": digest, "zip_members": len(blobs), "zip_refused": refused}


# ------------------------------------------------------------------ main

def run_stage(run: Run, protocol: dict, name: str, deps: list, fn, heavy: bool = True) -> str:
    stages = run.state()["stages"]
    if stages.get(name, {}).get("status") == "done":
        return "done"
    missing = [d for d in deps if stages.get(d, {}).get("status") != "done"]
    if missing:
        run.log("stage_skipped", stage=name, missing=missing)
        return "skipped"
    if heavy and time.time() > v2c.deadline(protocol, "heavy_stop_utc"):
        stages[name] = {"status": "deadline", "reason": "heavy-compute stop passed before start", "utc": utcnow()}
        run.save_state()
        run.log("stage_deadline", stage=name)
        return "deadline"
    run.log("stage_start", stage=name)
    t0 = time.monotonic()
    try:
        result = fn()
    except v2c.DeadlineReached as exc:
        stages[name] = {"status": "deadline", "reason": str(exc), "utc": utcnow()}
        run.save_state()
        run.log("stage_deadline", stage=name, reason=str(exc))
        return "deadline"
    except IntegrityError:
        raise
    except Exception as exc:
        stages[name] = {"status": "failed", "error": repr(exc), "utc": utcnow()}
        run.state()["failures"].setdefault(name, []).append(
            {"utc": utcnow(), "error": repr(exc), "traceback": traceback.format_exc()[-4000:]})
        run.save_state()
        run.log("stage_failed", stage=name, error=repr(exc))
        return "failed"
    stages[name] = {"status": "done", "result": sanitize(result), "seconds_monotonic": round(time.monotonic() - t0, 1),
                    "completed_utc": utcnow()}
    run.save_state()
    run.log("stage_done", stage=name, seconds=stages[name]["seconds_monotonic"])
    return "done"


def execute(run: Run, protocol: dict) -> int:
    data = Data(protocol)
    fit, dev = protocol["roles"]["fit"], protocol["roles"]["development"]

    def stage(name, deps, fn, heavy=True):
        return run_stage(run, protocol, name, deps, fn, heavy)

    stage("env", [], lambda: v2c.stage_env(run, protocol), heavy=False)
    stage("inputs", [], lambda: stage_inputs(protocol), heavy=False)
    for m in dev + fit:
        stage(f"registry:{m}", ["inputs"], lambda m=m: registry_match(run, data, m), heavy=False)
    reg = lambda ms: [f"registry:{m}" for m in ms]  # noqa: E731
    stage("dev_release", reg(dev), lambda: run_phase(run, data, protocol, dev, "dev_release"))
    stage("fit_release", reg(fit), lambda: run_phase(run, data, protocol, fit, "fit_release"))
    stage("dev_late", reg(dev), lambda: run_phase(run, data, protocol, dev, "dev_late"))
    stage("fit_late", reg(fit), lambda: run_phase(run, data, protocol, fit, "fit_late"))
    stages = run.state()["stages"]
    stages.pop("analysis", None)
    run_stage(run, protocol, "analysis", [], lambda: stage_analysis(run, protocol), heavy=False)
    statuses = {k: v.get("status") for k, v in stages.items()}
    expected = ["env", "inputs", "dev_release", "fit_release", "dev_late", "fit_late", "analysis"] + reg(dev + fit)
    if any(s == "failed" for s in statuses.values()):
        return 1
    if any(statuses.get(k) != "done" for k in expected):
        return 2
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--init", action="store_true")
    ap.add_argument("--config")
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args(argv)
    run_dir = Path(args.run_dir).resolve()
    if args.status:
        print(json.dumps(v2c.status(run_dir), indent=1, default=str))
        return 0
    if args.init:
        if not args.config:
            ap.error("--init needs --config")
        init_run(run_dir, Path(args.config))
        return 0
    run = Run(run_dir)
    try:
        run.acquire()
    except LockHeld as exc:
        print(json.dumps({"exit_code": 3, "reason": str(exc)}), flush=True)
        return 3
    code = 1
    try:
        protocol = verify_registration(run)
        run.state()
        verified = run.verify_all_receipts()
        v2c._apply_runtime_limits()
        run.log("coordinator_start", argv=sys.argv, receipts=verified, deadlines=protocol["deadlines"],
                **run.cpu_ratio())
        code = execute(run, protocol)
    except IntegrityError as exc:
        run.log("integrity_failure", error=str(exc))
        code = 4
    except Exception as exc:
        run.log("coordinator_error", error=repr(exc), traceback=traceback.format_exc()[-4000:])
        code = 1
    finally:
        try:
            atomic_json(run.dir / "exit_status.json", {"exit_code": code, "utc": utcnow(), "pid": os.getpid()})
            run.log("coordinator_exit", exit_code=code)
        finally:
            run.release()
    return code


if __name__ == "__main__":
    sys.exit(main())
