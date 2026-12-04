"""Single resumable coordinator for simulator factual-fidelity calibration (development only).

Usage (from the repository root):
  python -m src.goalkeeper_calibration_coordinator --run-dir RUN --init --config CONFIG.json
  python -m src.goalkeeper_calibration_coordinator --run-dir RUN            # run or resume
  python -m src.goalkeeper_calibration_coordinator --run-dir RUN --status

Questions (registered before any development replay is computed):
  B. With a fit-estimated free-ball drag and/or the 1 m factual contact radius,
     does the fit-selected simulator variant reproduce the observed first
     involvement on M02 release scenes at least as well as the fit-selected
     cutoff-only time-to-ball rule?
  C. Under the frozen variant, is there >= 3 per 100 hindsight headroom over
     the best simple comparator at pass release on M02?
  D. Retrospective ceiling: with the realized pass fixed, how much could a
     different pre-release keeper position (+-2 m) plus the best first action
     have prevented on M02?
Only fit (M01/M03/M05/M07) and development (M02) caches are registered.

Exit codes: 0 complete, 1 error, 2 stopped at a deadline (partial, analysable),
3 lock held, 4 integrity failure.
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
from . import goalkeeper_release_coordinator as r3
from . import goalkeeper_release_decision as rd
from . import goalkeeper_replay_calibration as rc
from . import goalkeeper_tracking_pilot as gk
from . import goalkeeper_v2_coordinator as v2c
from .goalkeeper_v2_coordinator import (IntegrityError, LockHeld, Run, atomic_json, atomic_write, read_json,
                                        sanitize, sha256_bytes, sha256_file, utcnow)

REPO = Path(__file__).resolve().parents[1]
SOURCE_FILES = r3.SOURCE_FILES + ("src/goalkeeper_replay_calibration.py", "src/goalkeeper_calibration_coordinator.py")
TEST_FILES = ("tests/test_goalkeeper_replay_calibration.py", "tests/test_goalkeeper_calibration_coordinator.py") \
    + r3.TEST_FILES
DEFINITE = v2c.DEFINITE
POOL = ("always_hold", "always_forward", "always_retreat", "always_intercept", "ttb_long", "ttb_intercept")
GATES = {
    "fidelity": {
        "population": "M02 release scenes (v3 detector) with definite observed first involvement and a representable "
                      "replay",
        "estimand": "100 x [agreement(frozen simulator variant) - agreement(frozen rule baseline)], paired per scene",
        "verdicts": {"SIMULATOR_BEATS_RULE_DEV": "point >= 0 and 95% lower bound > 0",
                     "SIMULATOR_MATCHES_RULE_DEV": "point >= 0 and lower bound <= 0",
                     "SIMULATOR_BELOW_RULE_DEV": "point < 0",
                     "INSUFFICIENT_SUPPORT": "fewer than 20 covered development release scenes"},
        "min_dev_scenes": 20},
    "headroom": dict(r3.GATE, estimand="M02 release scenes, frozen calibrated simulator, nominal attacker, primary "
                                       "scoring: rate(comparator) - rate(hindsight_episode)"),
    "positioning": {
        "estimand": "M02 release scenes, frozen variant, nominal: rate(comparator at the observed keeper position) - "
                    "rate(best offset and best first action, chosen after outcomes)",
        "verdicts": {"POSITIONING_CEILING_ABOVE_GATE_DEV": "point >= 3 and 95% lower bound > 0",
                     "POSITIONING_CEILING_INCONCLUSIVE_DEV": "point >= 3 and lower bound <= 0",
                     "POSITIONING_CEILING_BELOW_GATE_DEV": "point < 3",
                     "INSUFFICIENT_SUPPORT": "fewer than 20 evaluated development release scenes"},
        "status": "retrospective upper bound with the realized pass fixed; not a deployable policy"},
}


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
        "ball_fit": rc.BALL_FIT,
        "variants": {"grid": "v2_baseline (drag 0, contact 0.6 m), drag (fitted k, 0.6 m), radius_1m (drag 0, 1.0 m), "
                             "drag_radius_1m (fitted k, 1.0 m); censoring stays 1.0 m",
                     "selection": "highest fit agreement pooled over fit release and approach covered scenes "
                                  "(scene-weighted); ties -> grid order",
                     "frozen_before": "any development replay, truth or positioning unit is computed"},
        "rule_baselines": {"candidates": ["tti_cv (v2 rule)", "tti_drag (same rule on the fitted drag ball path)",
                                          "majority:<fit majority observed class>"],
                           "selection": "highest pooled fit agreement; ties -> listed order"},
        "populations": {"release": "v3 release-onset scenes (rd.release_items)",
                        "approach": "v2 approach-window scenes (v2c.real_items)",
                        "primary": "release"},
        "factual": rg.FACTUAL, "release_detector": rd.RELEASE,
        "simulation": {"first_interval_s": rg.T1, "menu": list(rg.MENU), "horizon_s": gk.HORIZON,
                       "primary_dt": rg.PRIMARY_DT, "sentinel_dt": rg.SENTINEL_DT, "eval_draws": rg.EVAL_DRAWS,
                       "censor_radius_m": rg.CENSOR_RADIUS,
                       "policy_inputs": "v2 menu (CV intercept target) and v2 TTB margin from the cutoff state",
                       "scores": {"primary": rg.PRIMARY_SCORE, "pessimistic": rg.PESSIMISTIC_SCORE}},
        "policies": {"comparator_pool": list(POOL), "ttb_grid": [rg.jnum(t) for t in rg.TTB_GRID],
                     "ttb_selection": "fit release scenes under the frozen variant, nominal; if fit_truth is "
                                      "incomplete the TTB policies leave the pool",
                     "comparator_selection": "lowest development nominal primary rate; ties -> pool order",
                     "no_planner": "no forecaster or planner is run in this study"},
        "positioning": rc.POSITION,
        "phases": {"dev_truth": "M02 release scenes; nominal + stress + fast menu + fine-dt sentinel",
                   "fit_truth": "fit release scenes; nominal (TTB thresholds, support)",
                   "dev_position": "M02 release scenes; offsets x menu, nominal"},
        "gates": GATES,
        "bootstrap": {"n_boot": 10000, "seed": 20261129, "block_seconds": rg.BLOCK_SECONDS,
                      "weighting": "equal weight per match; 120 s blocks resampled within match"},
        "disclosure": "M02 was analysed in v2 and v3; the calibration hypotheses (frictionless ball, 0.6 vs 1.0 m "
                      "contact) were motivated partly by the v3 M02 replay confusion. Every parameter and selection "
                      "here uses fit matches only.",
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

    def sections(self, match: str) -> dict:
        return rg.load_cache(self._verified(f"{match}.npz"))

    def items(self, match: str) -> dict:
        if match not in self._items:
            while self._items:
                self._items.pop(next(iter(self._items)))
            sections = self.sections(match)
            sheet = read_json(self._verified(f"{match}_sheet.json"))
            release, _ = rd.release_items(sections, sheet, match, late=False)
            approach, _ = v2c.real_items(sections, sheet, match)
            self._items[match] = {"release": release, "approach": approach}
        return self._items[match]


def items_digest(items: dict) -> str:
    return gk.json_digest(sanitize({pop: [it["episode"].descriptor() for it in rows] for pop, rows in items.items()}))


def covered(item: dict) -> bool:
    f = item["factual"]
    return (item["episode"].status == "eligible" and item["start"] is not None and f is not None
            and f["observed"]["class"] in DEFINITE and f["replay"]["class"] != "not_representable")


def registry_match(run: Run, data: Data, match: str) -> dict:
    rel = f"registry/{match}.json"
    items = data.items(match)
    digest = items_digest(items)
    unit = run.read_unit(rel)
    if unit is None:
        summary = {pop: {"episodes": len(rows), "eligible": sum(it["episode"].status == "eligible" for it in rows),
                         "with_start": sum(it["start"] is not None for it in rows),
                         "covered": sum(covered(it) for it in rows),
                         "blocks_with_start": len({it["label"] for it in rows if it["start"] is not None})}
                   for pop, rows in items.items()}
        unit = {"match": match, "digest": digest, "summary": summary}
        run.write_unit(rel, unit)
        run.log("registry_done", match=match, **summary)
    elif unit["digest"] != digest:
        raise IntegrityError(f"recomputed {match} registry differs from its checkpoint")
    return unit["summary"]


# -------------------------------------------------------------- ball fit

def stage_ball_fit(run: Run, data: Data, protocol: dict) -> dict:
    rel = "ball_fit/ball_fit.json"
    unit = run.read_unit(rel)
    if unit is None:
        segs = {}
        for m in protocol["roles"]["fit"]:
            dense = rg.densify(data.sections(m))
            segs[m] = [s for d in dense.values() for s in rc.free_ball_segments(d)]
        unit = rc.fit_drag(segs)
        run.write_unit(rel, sanitize(unit))
    return {k: unit[k] for k in ("drag_per_s", "rmse_drag_m", "rmse_cv_m", "const_decel_mps2", "rmse_const_m",
                                 "segments")}


def frozen_drag(run: Run) -> float:
    unit = run.read_unit("ball_fit/ball_fit.json")
    if unit is None:
        raise IntegrityError("ball_fit checkpoint missing")
    return float(unit["drag_per_s"])


# ---------------------------------------------------------------- replay

def replay_rows(items: dict, drag: float) -> list:
    rows = []
    variants = rc.variant_grid(drag)
    for pop, its in items.items():
        for it in its:
            if not covered(it):
                continue
            s, obs = it["start"], it["factual"]["observed"]
            replay = {}
            for v in variants:
                out = rc.factual_replay(s, obs["keeper_displacement"], obs["keeper_displacement_s"], v)
                replay[v.name] = {"class": out["class"], "time": out["time"]}
            if replay["v2_baseline"]["class"] != it["factual"]["replay"]["class"]:
                raise IntegrityError(f"v2 replay of {s.sid} differs from the v2 builder")
            rows.append({"population": pop, "sid": s.sid, "match": it["episode"].match, "block": it["label"],
                         "observed": obs["class"], "observed_time": obs["time"], "replay": replay,
                         "tti": {"tti_cv": rc.tti_baseline(s, 0.0), "tti_drag": rc.tti_baseline(s, drag)}})
    return rows


def stage_replay(run: Run, data: Data, protocol: dict, matches: list, phase: str) -> dict:
    drag = frozen_drag(run)
    n = 0
    for i, m in enumerate(matches):
        rel = f"{phase}/{m}.json"
        unit = run.read_unit(rel)
        if unit is None:
            v2c.check_heavy(protocol)
            t0 = time.monotonic()
            unit = {"match": m, "rows": sanitize(replay_rows(data.items(m), drag)),
                    "seconds": round(time.monotonic() - t0, 2)}
            run.write_unit(rel, unit)
            run.log("replay_done", phase=phase, match=m, rows=len(unit["rows"]), seconds=unit["seconds"],
                    progress=f"{i + 1}/{len(matches)}", **run.cpu_ratio())
        n += len(unit["rows"])
    return {"rows": n}


def replay_of(run: Run, phase: str) -> list:
    out = []
    for rel in run.units(phase + "/"):
        unit = run.read_unit(rel)
        if unit is None:
            raise IntegrityError(f"{rel} failed receipt verification while being read")
        out.extend(unit["rows"])
    return out


def method_class(row: dict, method: str) -> str:
    if method.startswith("sim:"):
        return row["replay"][method[4:]]["class"]
    if method.startswith("majority:"):
        return method.split(":", 1)[1]
    return row["tti"][method]


def agreement(rows: list, method: str) -> float:
    return float(np.mean([method_class(r, method) == r["observed"] for r in rows])) if rows else math.nan


def select_from_rows(rows: list, drag: float) -> dict:
    """Fit-only freeze: best simulator variant and best rule baseline (ties -> listed order)."""
    if not rows:
        raise IntegrityError("no fit replay rows")
    variants = rc.variant_grid(drag)
    sims = {v.name: agreement(rows, "sim:" + v.name) for v in variants}
    chosen = max(variants, key=lambda v: (round(sims[v.name], 12), -variants.index(v)))
    counts = {c: sum(r["observed"] == c for r in rows) for c in DEFINITE}
    majority = max(DEFINITE, key=lambda c: (counts[c], -DEFINITE.index(c)))
    rules = ["tti_cv", "tti_drag", f"majority:{majority}"]
    rule_acc = {m: agreement(rows, m) for m in rules}
    rule = max(rules, key=lambda m: (round(rule_acc[m], 12), -rules.index(m)))
    return {"fit_rows": len(rows), "fit_rows_by_population": {p: sum(r["population"] == p for r in rows)
                                                              for p in ("release", "approach")},
            "simulator_fit_agreement": sims, "frozen_variant": chosen.as_dict(), "rule_fit_agreement": rule_acc,
            "frozen_rule": rule, "fit_observed_counts": counts}


def stage_select(run: Run, protocol: dict) -> dict:
    rel = "select/selection.json"
    unit = run.read_unit(rel)
    if unit is None:
        rows = replay_of(run, "fit_replay")
        if any(r["match"] not in protocol["roles"]["fit"] for r in rows):
            raise IntegrityError("non-fit rows reached selection")
        unit = select_from_rows(rows, frozen_drag(run))
        unit["frozen_utc"] = utcnow()
        run.write_unit(rel, sanitize(unit))
        run.log("selection_frozen", variant=unit["frozen_variant"]["name"], rule=unit["frozen_rule"])
    return unit


def frozen(run: Run) -> tuple:
    unit = run.read_unit("select/selection.json")
    if unit is None:
        raise IntegrityError("selection checkpoint missing")
    v = unit["frozen_variant"]
    return rc.Variant(v["name"], float(v["drag_per_s"]), float(v["contact_radius_m"])), unit["frozen_rule"]


# ----------------------------------------------------------------- truth

PHASES = {"dev_truth": {"stress": True, "sentinel": True, "fast": True},
          "fit_truth": {"stress": False, "sentinel": False, "fast": False}}


def release_starts(data: Data, match: str) -> list:
    return [it for it in data.items(match)["release"] if it["start"] is not None]


def run_blocks(run: Run, data: Data, protocol: dict, matches: list, phase: str, fn) -> dict:
    queue = []
    for m in matches:
        its = release_starts(data, m)
        labels = sorted({it["label"] for it in its})[:r3._limit(protocol, f"max_{phase}_blocks")]
        queue += [(m, label, [it for it in its if it["label"] == label]) for label in labels]
    done = scenes = 0
    total = 0.0
    for i, (m, label, its) in enumerate(queue):
        rel = f"{phase}/{label.replace('|', '_')}.json"
        unit = run.read_unit(rel)
        if unit is None:
            v2c.check_heavy(protocol)
            t0 = time.monotonic()
            records = []
            for it in its:
                rec = fn(it)
                rec.update({"kind": phase, "match": m, "block": label,
                            "observed_class": it["factual"]["observed"]["class"],
                            "observed_time_s": it["factual"]["observed"]["time"]})
                records.append(sanitize(rec))
            unit = {"phase": phase, "block": label, "records": records, "seconds": round(time.monotonic() - t0, 2)}
            run.write_unit(rel, unit)
            run.log("block_done", phase=phase, block=label, scenes=len(records), seconds=unit["seconds"],
                    progress=f"{i + 1}/{len(queue)}", **run.cpu_ratio())
        done += 1
        scenes += len(unit["records"])
        total += unit["seconds"]
    return {"blocks": done, "scenes": scenes, "unit_seconds_monotonic": round(total, 1)}


def stage_truth(run: Run, data: Data, protocol: dict, matches: list, phase: str) -> dict:
    variant, _ = frozen(run)
    cfg = PHASES[phase]
    return run_blocks(run, data, protocol, matches, phase,
                      lambda it: rc.calibrated_scene(it["start"], variant, **cfg))


def stage_position(run: Run, data: Data, protocol: dict, matches: list) -> dict:
    variant, _ = frozen(run)
    return run_blocks(run, data, protocol, matches, "dev_position",
                      lambda it: rc.positioning_scene(it["start"], variant))


def records_of(run: Run, phase: str) -> list:
    return r3.records_of(run, phase)


# --------------------------------------------------------------- analysis

paired_rows = r3.paired


def confusion(rows: list, method: str) -> dict:
    out = {}
    for r in rows:
        key = f"{r['observed']}->{method_class(r, method)}"
        out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items()))


def fidelity(run: Run, selection: dict) -> dict:
    variant, rule = frozen(run)
    sim = "sim:" + variant.name
    methods = ["sim:" + v.name for v in rc.variant_grid(frozen_drag(run))] + list(selection["rule_fit_agreement"])
    out = {"frozen_variant": variant.as_dict(), "frozen_rule": rule, "groups": {}}
    for role, phase in (("fit", "fit_replay"), ("development", "dev_replay")):
        rows_all = replay_of(run, phase)
        for pop in ("release", "approach"):
            rows = [r for r in rows_all if r["population"] == pop]
            g = {"covered": len(rows), "agreement": {m: agreement(rows, m) for m in methods}}
            if rows:
                g["confusion_frozen_simulator"] = confusion(rows, sim)
                g["confusion_v2_simulator"] = confusion(rows, "sim:v2_baseline")
                g["confusion_frozen_rule"] = confusion(rows, rule)
                g["frozen_minus_rule"] = paired_rows(rows, lambda r: float(method_class(r, sim) == r["observed"])
                                                     - float(method_class(r, rule) == r["observed"]))
                g["frozen_minus_v2_rule"] = paired_rows(rows, lambda r: float(method_class(r, sim) == r["observed"])
                                                        - float(r["tti"]["tti_cv"] == r["observed"]))
                g["frozen_minus_v2_simulator"] = paired_rows(
                    rows, lambda r: float(method_class(r, sim) == r["observed"])
                    - float(method_class(r, "sim:v2_baseline") == r["observed"]))
                timing = [abs(r["replay"][variant.name]["time"] - r["observed_time"]) for r in rows
                          if method_class(r, sim) == r["observed"] and r["observed_time"] is not None
                          and r["replay"][variant.name]["time"] is not None]
                g["timing_abs_error_s_on_agreements"] = r3._q(timing)
            out["groups"][f"{role}:{pop}"] = g
    dev = out["groups"].get("development:release", {})
    n = dev.get("covered", 0)
    c = dev.get("frozen_minus_rule", {})
    out["gate"] = {"verdict": fidelity_verdict(n, c.get("estimate_per_100"), (c.get("ci95_per_100") or [None])[0]),
                   "n": n}
    return sanitize(out)


def fidelity_verdict(n: int, est, lo) -> str:
    if n < GATES["fidelity"]["min_dev_scenes"] or est is None:
        return "INSUFFICIENT_SUPPORT"
    if est < 0:
        return "SIMULATOR_BELOW_RULE_DEV"
    return "SIMULATOR_BEATS_RULE_DEV" if lo is not None and lo > 0 else "SIMULATOR_MATCHES_RULE_DEV"


def positioning_verdict(n: int, est, lo) -> str:
    if n < r3.GATE["min_dev_scenes"] or est is None:
        return "INSUFFICIENT_SUPPORT"
    if est < 3.0:
        return "POSITIONING_CEILING_BELOW_GATE_DEV"
    return "POSITIONING_CEILING_ABOVE_GATE_DEV" if lo is not None and lo > 0 else "POSITIONING_CEILING_INCONCLUSIVE_DEV"


def select_comparator(records: list, thresholds: dict, pool: tuple) -> tuple:
    rates = v2c.policy_rates(records, pool, thresholds)
    best = min(pool, key=lambda p: (round(rates[p], 9), pool.index(p)))
    return best, rates


def sensitive(records: list, table: str = "nominal") -> int:
    return int(sum(len({round(rg.table_score(r["truth"][table], a), 9) for a in r["feasible"]}) > 1
                   for r in records))


def headroom(run: Run) -> dict:
    dev, fit = records_of(run, "dev_truth"), records_of(run, "fit_truth")
    stages = run.state()["stages"]
    if fit and stages.get("fit_truth", {}).get("status") == "done":
        thresholds, grid = r3.ttb_thresholds(fit)
        pool = POOL
    else:
        thresholds, grid, pool = {"long": None, "intercept": None}, {}, POOL[:4]
    out = {"thresholds": thresholds, "ttb_fit_grid": grid, "pool": list(pool)}
    if not dev:
        out["available"] = False
        return sanitize(out)
    comparator, rates = select_comparator(dev, thresholds, pool)
    policies = tuple(pool) + ("hindsight_episode", "hindsight_draw")
    res = {"available": True, "n_scenes": len(dev), "blocks": len({r["block"] for r in dev}),
           "comparator": comparator, "comparator_rates_dev": rates,
           "rates_per_100": {"nominal": v2c.policy_rates(dev, policies, thresholds),
                             "pessimistic": v2c.policy_rates(dev, policies, thresholds, coding="pessimistic"),
                             "stress": v2c.policy_rates(dev, policies, thresholds, "stress")},
           "hindsight_episode_vs_comparator": v2c.contrast(dev, comparator, "hindsight_episode", thresholds),
           "hindsight_draw_vs_comparator": v2c.contrast(dev, comparator, "hindsight_draw", thresholds),
           "stress_hindsight_vs_comparator": v2c.contrast(dev, comparator, "hindsight_episode", thresholds, "stress"),
           "pessimistic_hindsight_vs_comparator": v2c.contrast(dev, comparator, "hindsight_episode", thresholds,
                                                               coding="pessimistic"),
           "fast_menu_hindsight_vs_comparator": r3.paired(
               dev, lambda r: v2c.scene_value(r, comparator, thresholds) - rg.hindsight(r["truth"]["fast"])[0]),
           "decision_sensitive_scenes": {"nominal": sensitive(dev), "stress": sensitive(dev, "stress"),
                                         "fast": sum(len({round(rg.table_score(r["truth"]["fast"], a), 9)
                                                          for a in r["truth"]["fast"]}) > 1 for r in dev)},
           "outcome_mix_nominal": r3.outcome_mix(dev),
           "divergence_nominal": r3.divergence_summary(dev, "nominal")}
    subset = [r for r in dev if "sentinel" in r]
    numerics = {"n": len(subset)}
    if subset:
        coarse = v2c.contrast(subset, comparator, "hindsight_episode", thresholds, "nominal",
                              n_boot=2000)["estimate_per_100"]
        fine = v2c.contrast(subset, comparator, "hindsight_episode", thresholds, "fine",
                            n_boot=2000)["estimate_per_100"]
        numerics.update({"dt_primary_per_100": coarse, "dt_half_per_100": fine, "drift_per_100": fine - coarse,
                         "reversal": bool(coarse * fine < 0)})
    drift = numerics.get("drift_per_100", math.inf)
    numerics["status"] = ("unresolved" if numerics["n"] < 16 else
                          "stable" if abs(drift) <= 0.5 and not numerics.get("reversal") else "unstable")
    res["numerics"] = numerics
    if fit:
        res["fit"] = {"n_scenes": len(fit), "rates_per_100": v2c.policy_rates(fit, policies, thresholds),
                      "hindsight_episode_vs_comparator": v2c.contrast(fit, comparator, "hindsight_episode", thresholds),
                      "decision_sensitive_scenes": sensitive(fit), "outcome_mix_nominal": r3.outcome_mix(fit)}
    res["gate"] = r3.gate(res["hindsight_episode_vs_comparator"], numerics, len(dev))
    out.update(res)
    return sanitize(out)


def positioning(run: Run, head: dict) -> dict:
    pos = {r["sid"]: r for r in records_of(run, "dev_position")}
    dev = [r for r in records_of(run, "dev_truth") if r["sid"] in pos]
    if not dev or not head.get("available"):
        return {"available": False, "n": len(dev)}
    comparator, thresholds = head["comparator"], head["thresholds"]
    mismatch = sum(pos[r["sid"]]["positions"][0]["truth"] != r["truth"]["nominal"] for r in dev)
    best_offsets = {}
    for r in dev:
        p = min(pos[r["sid"]]["positions"], key=lambda q: (q["hindsight_episode"], q["offset"] != [0.0, 0.0]))
        key = f"{p['offset'][0]:+.0f},{p['offset'][1]:+.0f}"
        best_offsets[key] = best_offsets.get(key, 0) + 1

    def ceiling(r):
        return v2c.scene_value(r, comparator, thresholds) - min(q["hindsight_episode"] for q in pos[r["sid"]]["positions"])

    def increment(r):
        return rg.hindsight(r["truth"]["nominal"])[0] - min(q["hindsight_episode"] for q in pos[r["sid"]]["positions"])

    def hold_only(r):
        return v2c.scene_value(r, comparator, thresholds) - min(
            rg.table_score(q["truth"], "hold") for q in pos[r["sid"]]["positions"] if "hold" in q["truth"])

    res = {"available": True, "n": len(dev), "comparator": comparator, "offsets_m": rc.POSITION["offsets_m"],
           "zero_offset_truth_mismatches": int(mismatch),
           "positioning_ceiling_vs_comparator": r3.paired(dev, ceiling),
           "positioning_increment_over_action_hindsight": r3.paired(dev, increment),
           "position_then_hold_vs_comparator": r3.paired(dev, hold_only),
           "best_offset_counts": dict(sorted(best_offsets.items()))}
    c = res["positioning_ceiling_vs_comparator"]
    res["gate"] = {"verdict": positioning_verdict(len(dev), c.get("estimate_per_100"),
                                                  (c.get("ci95_per_100") or [None])[0])}
    return sanitize(res)


def stage_analysis(run: Run, protocol: dict) -> dict:
    selection = run.read_unit("select/selection.json")
    ball = run.read_unit("ball_fit/ball_fit.json")
    regs = {m: run.read_unit(f"registry/{m}.json") for m in protocol["roles"]["fit"] + protocol["roles"]["development"]}
    summary = {"study": "simulator factual-fidelity calibration (development only)",
               "run": run.dir.name, "created_utc": utcnow(), "roles": protocol["roles"],
               "stages": {k: v.get("status") for k, v in run.state()["stages"].items()},
               "ball_fit": None if ball is None else {k: v for k, v in ball.items() if k != "grid_rmse"},
               "selection": selection,
               "support": {m: (u or {}).get("summary") for m, u in regs.items()}}
    if selection is not None and run.units("dev_replay/"):
        summary["fidelity"] = fidelity(run, selection)
    head = headroom(run) if run.units("dev_truth/") else {"available": False}
    summary["headroom"] = head
    summary["positioning"] = positioning(run, head) if run.units("dev_position/") else {"available": False}
    timing = {}
    for phase in ("dev_truth", "fit_truth", "dev_position"):
        recs = records_of(run, phase)
        if recs:
            secs = [r["seconds"] for r in recs]
            timing[phase] = {"scenes": len(recs), "mean_s": float(np.mean(secs)), "total_s": float(np.sum(secs))}
    summary["timing"] = timing
    summary = sanitize(summary)
    run.results.mkdir(parents=True, exist_ok=True)
    atomic_json(run.results / "summary.json", summary)
    write_tables(run, summary)
    atomic_write(run.results / "report.md", report_md(summary).encode("utf-8"))
    pkg = package(run, protocol)
    return {"verdicts": verdicts(summary), **pkg}


def verdicts(s: dict) -> dict:
    return {"fidelity": (s.get("fidelity") or {}).get("gate", {}).get("verdict"),
            "headroom": (s.get("headroom") or {}).get("gate", {}).get("verdict"),
            "positioning": (s.get("positioning") or {}).get("gate", {}).get("verdict")}


def write_tables(run: Run, s: dict) -> None:
    rows = []
    for group, g in (s.get("fidelity") or {}).get("groups", {}).items():
        for method, acc in g["agreement"].items():
            rows.append({"group": group, "covered": g["covered"], "method": method, "agreement": acc})
    v2c.write_csv(run.results / "fidelity_agreement.csv", rows, ["group", "covered", "method", "agreement"])
    paired = []
    for group, g in (s.get("fidelity") or {}).get("groups", {}).items():
        for key in ("frozen_minus_rule", "frozen_minus_v2_rule", "frozen_minus_v2_simulator"):
            if key in g:
                paired.append({"analysis": "fidelity", "population": group, "contrast": key, "n": g[key]["n"],
                               "estimate_per_100": g[key]["estimate_per_100"],
                               "ci_low": g[key]["ci95_per_100"][0], "ci_high": g[key]["ci95_per_100"][1],
                               "helps": g[key]["helps"], "harms": g[key]["harms"]})
    h = s.get("headroom") or {}
    for key in ("hindsight_episode_vs_comparator", "hindsight_draw_vs_comparator", "stress_hindsight_vs_comparator",
                "pessimistic_hindsight_vs_comparator", "fast_menu_hindsight_vs_comparator"):
        if key in h:
            c = h[key]
            paired.append({"analysis": "headroom", "population": "development:release", "contrast": key, "n": c["n"],
                           "estimate_per_100": c["estimate_per_100"], "ci_low": c["ci95_per_100"][0],
                           "ci_high": c["ci95_per_100"][1], "helps": c["helps"], "harms": c["harms"]})
    p = s.get("positioning") or {}
    for key in ("positioning_ceiling_vs_comparator", "positioning_increment_over_action_hindsight",
                "position_then_hold_vs_comparator"):
        if key in p:
            c = p[key]
            paired.append({"analysis": "positioning", "population": "development:release", "contrast": key,
                           "n": c["n"], "estimate_per_100": c["estimate_per_100"], "ci_low": c["ci95_per_100"][0],
                           "ci_high": c["ci95_per_100"][1], "helps": c["helps"], "harms": c["harms"]})
    v2c.write_csv(run.results / "paired_results.csv", paired,
                  ["analysis", "population", "contrast", "n", "estimate_per_100", "ci_low", "ci_high", "helps", "harms"])


def _fmt(c) -> str:
    if not c or c.get("n", 0) == 0:
        return "n/a"
    lo, hi = c["ci95_per_100"]
    return f"{c['estimate_per_100']:+.2f} [{lo:+.2f}, {hi:+.2f}] per 100 (n={c['n']}, +{c['helps']}/-{c['harms']})"


def report_md(s: dict) -> str:
    v = verdicts(s)
    lines = ["# Simulator factual-fidelity calibration (development only)", "",
             f"Run `{s['run']}`; created {s['created_utc']}.", "",
             "## Verdicts", "",
             f"- Fidelity (B): **{v['fidelity']}**",
             f"- Headroom under the frozen simulator (C): **{v['headroom']}**",
             f"- Retrospective positioning ceiling (D): **{v['positioning']}**", ""]
    b = s.get("ball_fit")
    if b:
        lines += ["## A. Free-ball model (fit matches only)", "",
                  f"- {b['segments']} free-ball onsets. Constant-velocity position RMSE {b['rmse_cv_m']:.2f} m; "
                  f"exponential drag k = {b['drag_per_s']:.2f} /s RMSE {b['rmse_drag_m']:.2f} m; best constant "
                  f"deceleration {b['const_decel_mps2']:.2f} m/s^2 RMSE {b['rmse_const_m']:.2f} m.",
                  "- Per-match k: " + ", ".join(f"{m} {x['best_k']:.2f}" for m, x in b["per_match"].items()), ""]
    sel = s.get("selection")
    if sel:
        lines += ["## B. Factual replay fidelity", "",
                  f"Fit selection ({sel['fit_rows']} covered fit scenes, release + approach): " +
                  ", ".join(f"{k} {x:.3f}" for k, x in sel["simulator_fit_agreement"].items()) +
                  f". Frozen variant **{sel['frozen_variant']['name']}**; rule baselines " +
                  ", ".join(f"{k} {x:.3f}" for k, x in sel["rule_fit_agreement"].items()) +
                  f"; frozen rule **{sel['frozen_rule']}**.", ""]
    f = s.get("fidelity")
    if f:
        lines += ["| group | covered | " + " | ".join(next(iter(f["groups"].values()))["agreement"]) + " |",
                  "|---|---|" + "---|" * len(next(iter(f["groups"].values()))["agreement"])]
        for group, g in f["groups"].items():
            lines.append(f"| {group} | {g['covered']} | " +
                         " | ".join("n/a" if not isinstance(x, (int, float)) or math.isnan(x) else f"{x:.3f}"
                                    for x in g["agreement"].values()) + " |")
        dev = f["groups"].get("development:release", {})
        lines += ["", f"- Dev release, frozen simulator minus frozen rule: {_fmt(dev.get('frozen_minus_rule'))}",
                  f"- Dev release, frozen simulator minus v2 TTB rule: {_fmt(dev.get('frozen_minus_v2_rule'))}",
                  f"- Dev release, frozen simulator minus v2 simulator: {_fmt(dev.get('frozen_minus_v2_simulator'))}"]
        app = f["groups"].get("development:approach", {})
        lines += [f"- Dev approach (secondary), frozen simulator minus frozen rule: "
                  f"{_fmt(app.get('frozen_minus_rule'))}",
                  f"- Dev release confusion (frozen simulator): {dev.get('confusion_frozen_simulator')}",
                  f"- Dev release confusion (v2 simulator): {dev.get('confusion_v2_simulator')}", ""]
    h = s.get("headroom") or {}
    if h.get("available"):
        lines += ["## C. Release-time headroom under the frozen simulator", "",
                  f"- Development ({', '.join(s['roles']['development'])}) release scenes {h['n_scenes']} "
                  f"({h['blocks']} blocks); comparator **{h['comparator']}**; "
                  f"TTB thresholds {h['thresholds']}.",
                  f"- Hindsight (episode) vs comparator: {_fmt(h['hindsight_episode_vs_comparator'])}",
                  f"- Hindsight (draw) vs comparator: {_fmt(h['hindsight_draw_vs_comparator'])}",
                  f"- Stress attacker: {_fmt(h['stress_hindsight_vs_comparator'])}",
                  f"- Pessimistic coding: {_fmt(h['pessimistic_hindsight_vs_comparator'])}",
                  f"- Fast menu (diagnostic): {_fmt(h['fast_menu_hindsight_vs_comparator'])}",
                  f"- Decision-sensitive scenes: {h['decision_sensitive_scenes']}",
                  f"- Numerics: {h['numerics']['status']} (sentinel n={h['numerics']['n']}, drift "
                  f"{h['numerics'].get('drift_per_100', math.nan):+.2f} per 100)",
                  f"- Nominal rates per 100: " + ", ".join(f"{k} {x:.2f}" for k, x in h["rates_per_100"]["nominal"].items())]
        if "fit" in h:
            lines.append(f"- Fit ({h['fit']['n_scenes']} scenes): hindsight vs comparator "
                         f"{_fmt(h['fit']['hindsight_episode_vs_comparator'])}; decision-sensitive "
                         f"{h['fit']['decision_sensitive_scenes']}")
        lines.append("")
    p = s.get("positioning") or {}
    if p.get("available"):
        lines += ["## D. Retrospective pre-release positioning ceiling (fixed realized pass)", "",
                  f"- Offsets {p['offsets_m']} m; comparator {p['comparator']}; zero-offset truth mismatches "
                  f"{p['zero_offset_truth_mismatches']}.",
                  f"- Best offset + best action vs comparator: {_fmt(p['positioning_ceiling_vs_comparator'])}",
                  f"- Increment over action-only hindsight: {_fmt(p['positioning_increment_over_action_hindsight'])}",
                  f"- Best offset then hold vs comparator: {_fmt(p['position_then_hold_vs_comparator'])}",
                  f"- Best offsets: {p['best_offset_counts']}", ""]
    lines += ["## Scope and disclosures", "",
              f"- Roles: fit {', '.join(s['roles']['fit'])}; development {', '.join(s['roles']['development'])}. "
              "Held M04/M06 and SoccerTrack stayed closed. No model was trained.",
              "- M02 was analysed in v2 and v3; the calibration hypotheses were motivated partly by the v3 M02 "
              "replay confusion. Drag, variant and rule were fitted/selected on fit matches only.",
              "- Observed first involvement is tracking proximity (1 m, z <= 2 m), not provider events.",
              "- Section D keeps the realized pass, attacker path and other players fixed when the keeper is moved; "
              "it is an optimistic retrospective bound, not a policy.",
              f"- Timing: {s.get('timing')}"]
    return "\n".join(lines) + "\n"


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
        if parts & v2c.DENY_PARTS or path.suffix.lower() in v2c.DENY_SUFFIXES \
                or path.stat().st_size > v2c.MAX_MEMBER_BYTES:
            refused.append(arc)
        else:
            kept.append((arc, path))
    blobs = {arc: path.read_bytes() for arc, path in kept}
    manifest = {"run": run.dir.name, "created_utc": utcnow(), "refused": refused,
                "files": {arc: {"sha256": sha256_bytes(b), "bytes": len(b)} for arc, b in blobs.items()}}
    out_dir = run.dir / "handover"
    out_dir.mkdir(exist_ok=True)
    zip_path = out_dir / f"gk_calibration_handover_{run.dir.name}.zip"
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

def execute(run: Run, protocol: dict) -> int:
    data = Data(protocol)
    fit, dev = protocol["roles"]["fit"], protocol["roles"]["development"]

    def stage(name, deps, fn, heavy=True):
        return r3.run_stage(run, protocol, name, deps, fn, heavy)

    stage("env", [], lambda: v2c.stage_env(run, protocol), heavy=False)
    stage("inputs", [], lambda: r3.stage_inputs(protocol), heavy=False)
    stage("ball_fit", ["inputs"], lambda: stage_ball_fit(run, data, protocol))
    for m in fit + dev:
        stage(f"registry:{m}", ["inputs"], lambda m=m: registry_match(run, data, m), heavy=False)
    reg = lambda ms: [f"registry:{m}" for m in ms]  # noqa: E731
    stage("fit_replay", ["ball_fit"] + reg(fit), lambda: stage_replay(run, data, protocol, fit, "fit_replay"))
    stage("select", ["fit_replay"], lambda: {k: v for k, v in stage_select(run, protocol).items()
                                             if k in ("frozen_variant", "frozen_rule")}, heavy=False)
    stage("dev_replay", ["select"] + reg(dev), lambda: stage_replay(run, data, protocol, dev, "dev_replay"))
    stage("dev_truth", ["select"] + reg(dev), lambda: stage_truth(run, data, protocol, dev, "dev_truth"))
    stage("fit_truth", ["select"] + reg(fit), lambda: stage_truth(run, data, protocol, fit, "fit_truth"))
    stage("dev_position", ["select"] + reg(dev), lambda: stage_position(run, data, protocol, dev))
    stages = run.state()["stages"]
    stages.pop("analysis", None)
    r3.run_stage(run, protocol, "analysis", [], lambda: stage_analysis(run, protocol), heavy=False)
    statuses = {k: v.get("status") for k, v in stages.items()}
    expected = ["env", "inputs", "ball_fit", "fit_replay", "select", "dev_replay", "dev_truth", "fit_truth",
                "dev_position", "analysis"] + reg(fit + dev)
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
