"""Single resumable coordinator for the tracking goalkeeper pilot.

Usage (from the repository root):
  python -m src.goalkeeper_pilot_coordinator --run-dir RUN --init [--smoke]
  python -m src.goalkeeper_pilot_coordinator --run-dir RUN          # run or resume
  python -m src.goalkeeper_pilot_coordinator --run-dir RUN --status

The registered protocol is written once by --init and verified on every
resume. Development selections are frozen into protocol_frozen.json before
any held match is parsed. Held results are checkpointed per family.
Exit codes: 0 complete, 2 stopped at the work cutoff (partial, analysable),
3 another live coordinator owns the lock, 4 integrity failure, 1 error.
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
import csv
import hashlib
import json
import math
import platform
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import goalkeeper_tracking_pilot as gk
from .goalkeeper_counterfactual import ACTIONS

REPO = Path(__file__).resolve().parents[1]
SOURCE_FILES = ("src/goalkeeper_counterfactual.py", "src/goalkeeper_tracking_pilot.py",
                "src/goalkeeper_pilot_coordinator.py")
DATA_ROOT = Path(r"C:\Users\flexadmin\Downloads\football_tactical_llm_starter_v2"
                 r"\football_tactical_llm_starter_v2\outputs\factual_pass_transfer_20261119T230035Z\private")
POOL = ("always_hold", "always_forward", "always_retreat", "ttb", "cv_planner")


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_utc(text: str) -> float:
    return datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True, default=_json_default), encoding="utf-8")
    for attempt in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.25 * (attempt + 1))
    raise PermissionError(f"could not replace {path}")


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def default_protocol(smoke: bool) -> dict:
    roles = ({"fit": ["M01"], "development": ["M03"], "held": ["M05"]} if smoke else
             {"fit": ["M01", "M03", "M05", "M07"], "development": ["M02"], "held": ["M04", "M06"]})
    return {
        "study": "goalkeeper_tracking_pilot_v1" + ("_SMOKE" if smoke else ""),
        "smoke": smoke,
        "first_inspection_utc": "2026-11-27T18:25:02Z",
        "hard_stop_utc": "2026-11-28T10:25:02Z",
        "work_cutoff_utc": "2026-11-28T09:40:02Z",
        "pr5_base_commit": "34c9d2052003b555541ed7971bb03e5958738f11",
        "data_root": str(DATA_ROOT),
        "roles": roles,
        "role_notes": {
            "fit": "forecaster training, feature statistics, TTB threshold tuning",
            "development": "forecaster selection and simple-comparator selection only",
            "held": ("DFL M04/M06, previously studied exploratory external matches; parsed only "
                     "after protocol_frozen.json exists; never used for fitting or selection"),
            "closed": "SoccerTrack 118577, 128058, 117092, 118578 are not opened",
        },
        "units": "metres, seconds; goal x=0; pitch x 0..105, y -34..34; DFL 25 Hz",
        "forecaster": {
            "history_seconds": 6.0, "observation_hz": 5, "taus_s": gk.TAUS.tolist(),
            "target": "attacker positions at taus as residual over constant velocity, canonical causal frame",
            "train_stride_frames": 10 if not smoke else 50, "train_mask_seed": 11,
            "train_mask": "p=0.30 none; 0.35 tail block 0.2-1.2 s; 0.35 mid block 0.4-2.0 s ending before cutoff",
            "min_clean_speed_mps": gk.MIN_RUN_SPEED,
            "ridge_alphas": [1.0, 10.0, 100.0, 1000.0],
            "mlp": {"hidden": 128, "epochs": 30 if not smoke else 1, "seeds": [11, 29, 47],
                    "lr": 1e-3, "batch": 512, "weight_decay": 1e-5},
            "ensemble": "mean of the three MLP seeds",
            "dev_eval_windows": 12000 if not smoke else 500,
            "selection_metric": ("mean M02 position error over taus 0.0-3.0 s averaged over "
                                 "clean, tail_0p4, tail_1p0, mid_reacq; lowest wins; CV is a reference, not a candidate"),
        },
        "scenes": {
            "generator": ("real run rigidly rotated so the clean cutoff heading is within 60 deg of goal-ward; "
                          "true position at t_meet~U(1.0,2.2) s placed at meet~U(x 4-16, |y|<=14); ball aimed at "
                          "meet+N(0,1.2 m) from a bearing within 55 deg of +x at 11-19 m/s; keeper 2-10 m from goal "
                          "centre toward the ball (x>=1.2), speed U(5.5,7.5)"),
            "noise": {"ball_velocity_noise": gk.SCENE_NOISE.ball_velocity_noise,
                      "attacker_speed_noise": gk.SCENE_NOISE.attacker_speed_noise},
            "pursuit_speed": "max(clean cutoff speed, 5 m/s) + realized draw, clipped to 0..12",
            "family": "120 s block of a match half; windows crossing a block edge are excluded",
            "populations": {
                "contested": {"max_abs_margin_s": 0.2, "max_tries": 200, "role": "primary",
                              "definition": ("privileged noise-free race: min over actions of |attacker first contact - "
                                             "keeper first legal claim| <= 0.2 s (race_margin, nominal dynamics, no draws)")},
                "natural": {"max_abs_margin_s": None, "max_tries": 30, "role": "secondary",
                            "definition": "same generator without the race-margin condition"},
            },
            "population_rationale": ("M02 design pilots, policy-agnostic diagnostics only: natural population pivotal 5.2%, "
                                     "branch-oracle ceiling 3.1/100 (below the 3/100 gate); race window 0.35 s pivotal 17.7%; "
                                     "0.2 s pivotal 25.0%, ceiling 5.2/100. The PR keeper action is a <=1 m "
                                     "first-interval step that only matters in close races"),
            "fit_scenes_per_family": 6 if not smoke else 2,
            "dev_scenes_per_family": 10 if not smoke else 2,
            "held_scenes_per_family": {"contested": 32, "natural": 16} if not smoke else {"contested": 2, "natural": 2},
            "held_sizing": ("smoke throughput ~7 s per held scene with all measurements; ~95 M04/M06 families x "
                            "(32 contested + 16 natural) ~ 9 h, inside the 09:40Z work cutoff"),
            "max_families_smoke": 4 if smoke else None,
        },
        "evaluator": {
            "scorer": "goalkeeper_counterfactual.evaluate (unchanged PR #5 code)",
            "primary_dt": 0.005, "dt_levels": [0.04, 0.02, 0.01, 0.005, 0.0025, 0.00125],
            "nominal_attacker": {"reaction_radius": 3.0, "avoidance": 0.0},
            "stress_attacker": {"reaction_radius": 6.0, "avoidance": 1.0,
                                "note": "PR action-responsive avoidance: aims 1 m away from the keeper"},
            "contact_radius": gk.CONTACT_RADIUS, "horizon_s": gk.HORIZON, "first_interval_s": 0.5,
        },
        "planner": {"dt": gk.PLANNER_CONFIG.dt, "draws": gk.PLANNER_DRAWS,
                    "rule": "min expected adverse score; ties hold, earlier mean claim, ACTIONS order"},
        "ttb_thresholds": [-1e9, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 2.0, 1e9],
        "ttb_tuning": "contested fit scenes, nominal truth at primary dt, clean observations; lowest adverse, ties smaller threshold",
        "simple_comparator_pool": list(POOL),
        "comparator_selection": ("lowest contested M02 adverse rate (nominal, primary dt, clean); ties resolved in pool order"),
        "observation_conditions": list(gk.OBS_CONDITIONS), "primary_condition": "clean",
        "outcome": {"adverse": sorted(gk.ADVERSE),
                    "definition": "first event is an attacker playable touch on the pitch or a goal, before any legal keeper interception",
                    "contested": "reported separately; 0.5 in the unresolved/contested sensitivity",
                    "unresolved": "ball leaves the pitch outside the goal or no event by 4 s; reported and in a sensitivity counted adverse"},
        "gate": {"primary": "learned_planner minus selected comparator, contested population, nominal, primary dt, clean, held families",
                 "require_reduction_per_100": 3.0, "require_ci_upper_below": 0.0,
                 "stress_ci_upper_below_per_100": 3.0,
                 "verdicts": "ADVANCE if all hold; BASELINE_WIN if comparator better with CI lower > 0; else INCONCLUSIVE"},
        "bootstrap": {"unit": "family", "n_boot": 10000, "seed": 20261127, "interval": "percentile 95%"},
        "seed_variation": "learned planner per MLP seed (clean, nominal, primary dt)",
        "queue_priority": ["contested held families (primary + stress + missing observations + dt levels + seeds)",
                           "natural held families (same measurements)"],
        "secondary_not_queued": "older lane-Brier audit (not part of this coordinator)",
    }


class Run:
    def __init__(self, run_dir: Path):
        self.dir = run_dir
        self.private = run_dir / "private"
        self.results = run_dir / "results"
        self.log_path = run_dir / "live.jsonl"
        self.state_path = run_dir / "state.json"
        self.lock_path = run_dir / "coordinator.lock.json"
        self.started = time.time()
        self._cpu_mark = None

    # ---------------------------------------------------------------- logging
    def log(self, event: str, **fields) -> None:
        record = {"utc": utcnow(), "event": event, "pid": os.getpid(), **fields}
        line = json.dumps(record, sort_keys=True, default=_json_default)
        with open(self.log_path, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        print(line, flush=True)

    def state(self) -> dict:
        return read_json(self.state_path) if self.state_path.exists() else {"stages": {}, "held_done": []}

    def save_state(self, state: dict) -> None:
        state["updated_utc"] = utcnow()
        atomic_json(self.state_path, state)

    def cpu_ratio(self) -> dict:
        import psutil
        proc = psutil.Process()
        cpu = proc.cpu_times()
        now = (time.time(), cpu.user + cpu.system)
        ratio = None
        if self._cpu_mark is not None and now[0] > self._cpu_mark[0]:
            ratio = (now[1] - self._cpu_mark[1]) / (now[0] - self._cpu_mark[0])
        self._cpu_mark = now
        return {"cpu_per_wall": None if ratio is None else round(ratio, 3),
                "os_threads": proc.num_threads(), "priority": int(proc.nice())}

    # ------------------------------------------------------------------- lock
    def acquire(self) -> None:
        import psutil
        if self.lock_path.exists():
            lock = read_json(self.lock_path)
            alive = False
            try:
                other = psutil.Process(lock["pid"])
                alive = abs(other.create_time() - lock["create_time"]) < 1.0
            except (psutil.NoSuchProcess, KeyError):
                alive = False
            if alive and lock["pid"] != os.getpid():
                raise LockHeld(f"live coordinator PID {lock['pid']} owns {self.lock_path}")
            self.log("stale_lock_replaced", previous=lock)
        proc = psutil.Process()
        atomic_json(self.lock_path, {"pid": os.getpid(), "create_time": proc.create_time(),
                                     "acquired_utc": utcnow(), "argv": sys.argv,
                                     "host": platform.node()})

    def release(self) -> None:
        try:
            lock = read_json(self.lock_path)
            if lock.get("pid") == os.getpid():
                self.lock_path.unlink()
        except FileNotFoundError:
            pass


class LockHeld(RuntimeError):
    pass


class IntegrityError(RuntimeError):
    pass


def source_hashes() -> dict:
    return {name: sha256_file(REPO / name) for name in SOURCE_FILES}


def init_run(run_dir: Path, smoke: bool) -> None:
    run_dir.mkdir(parents=True, exist_ok=False)
    protocol = default_protocol(smoke)
    protocol["registered_utc"] = utcnow()
    protocol["source_sha256"] = source_hashes()
    atomic_json(run_dir / "protocol_registered.json", protocol)
    digest = gk.json_digest(read_json(run_dir / "protocol_registered.json"))
    (run_dir / "protocol_registered.sha256").write_text(digest + "\n", encoding="utf-8")
    print(json.dumps({"run_dir": str(run_dir), "protocol_sha256": digest}))


def verify_registration(run: Run) -> dict:
    protocol = read_json(run.dir / "protocol_registered.json")
    expected = (run.dir / "protocol_registered.sha256").read_text(encoding="utf-8").strip()
    if gk.json_digest(protocol) != expected:
        raise IntegrityError("registered protocol changed")
    if protocol["source_sha256"] != source_hashes():
        raise IntegrityError("source files changed since registration")
    frozen = run.dir / "protocol_frozen.json"
    if frozen.exists():
        data = read_json(frozen)
        if gk.json_digest(data) != (run.dir / "protocol_frozen.sha256").read_text().strip():
            raise IntegrityError("frozen protocol changed")
    return protocol


# ----------------------------------------------------------------- stages

def stage_env(run: Run, protocol: dict) -> dict:
    import psutil
    import torch
    from threadpoolctl import threadpool_info, threadpool_limits
    threadpool_limits(2)
    torch.set_num_threads(2)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    proc = psutil.Process()
    proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    a = np.random.default_rng(0).normal(size=(1500, 1500))
    run.cpu_ratio()
    t0 = time.time()
    while time.time() - t0 < 3.0:
        a @ a
    probe = run.cpu_ratio()
    return {
        "python": sys.version, "numpy": np.__version__, "torch": torch.__version__,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "torch_cuda_available": bool(torch.cuda.is_available()),
        "torch_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
        "threadpools": [{k: v for k, v in info.items() if k in ("internal_api", "num_threads", "user_api")}
                        for info in threadpool_info()],
        "priority_class": int(proc.nice()), "below_normal": int(proc.nice()) == psutil.BELOW_NORMAL_PRIORITY_CLASS,
        "matmul_probe": probe, "host": platform.node(), "pid": os.getpid(),
    }


def _apply_runtime_limits() -> None:
    import psutil
    import torch
    from threadpoolctl import threadpool_limits
    threadpool_limits(2)
    torch.set_num_threads(2)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)


def stage_parse(run: Run, protocol: dict, matches) -> dict:
    out = {}
    cache = run.private / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    for match in matches:
        target = cache / f"{match}.npz"
        source = Path(protocol["data_root"]) / "source_data" / match / "positions.xml"
        t0 = time.time()
        source_sha = sha256_file(source)
        if not target.exists():
            gk.save_match_cache(gk.parse_dfl_positions(source), target)
        out[match] = {"source_bytes": source.stat().st_size, "source_sha256": source_sha,
                      "cache_sha256": sha256_file(target), "seconds": round(time.time() - t0, 1)}
        run.log("parsed", match=match, **out[match])
    return out


def _windows(run: Run, match: str, stride: int, full_future: bool) -> dict:
    return gk.extract_windows(gk.load_match_cache(run.private / "cache" / f"{match}.npz"), match,
                              stride_frames=stride, full_future=full_future)


def stage_forecast_data(run: Run, protocol: dict) -> dict:
    cfg = protocol["forecaster"]
    fit = [_windows(run, m, cfg["train_stride_frames"], False) for m in protocol["roles"]["fit"]]
    hist = np.concatenate([w["hist"] for w in fit])
    fut = np.concatenate([w["future"] for w in fit])
    rng = np.random.default_rng(cfg["train_mask_seed"])
    masks = np.stack([gk.training_mask(rng) for _ in range(len(hist))])
    x, _, _, _, y = gk.encode_batch(hist, masks, fut)
    np.savez(run.private / "train_xy.npz", x=x.astype(np.float32), y=y.astype(np.float32))
    dev_rows = {}
    for match in protocol["roles"]["development"]:
        w = _windows(run, match, 10, False)
        pick = np.random.default_rng(gk.stable_seed("deveval", match)).choice(
            len(w["hist"]), min(cfg["dev_eval_windows"], len(w["hist"])), replace=False)
        dev_rows[match] = (w["hist"][pick], w["future"][pick])
    hist_d = np.concatenate([v[0] for v in dev_rows.values()])
    fut_d = np.concatenate([v[1] for v in dev_rows.values()])
    np.savez(run.private / "dev_eval.npz", hist=hist_d, future=fut_d)
    return {"train_windows": int(len(x)), "train_masked_fraction": float((~masks).any(axis=1).mean()),
            "dev_eval_windows": int(len(hist_d)),
            "train_windows_by_match": {w["match"]: int(len(w["hist"])) for w in fit}}


def stage_train(run: Run, protocol: dict) -> dict:
    cfg = protocol["forecaster"]
    data = np.load(run.private / "train_xy.npz")
    x, y = data["x"].astype(np.float64), data["y"].astype(np.float64)
    models = run.private / "models"
    models.mkdir(exist_ok=True)
    state = run.state()
    done = state.setdefault("train_done", {})
    for alpha in cfg["ridge_alphas"]:
        key = f"ridge_a{alpha:g}"
        if key in done:
            continue
        model = gk.RidgeForecaster(alpha).fit(x, y)
        atomic_json(models / f"{key}.json", model.to_dict())
        done[key] = {"file": f"{key}.json", "sha256": sha256_file(models / f"{key}.json")}
        run.save_state(state)
        run.log("trained", model=key)
    mlp = cfg["mlp"]
    for seed in mlp["seeds"]:
        key = f"mlp_h{mlp['hidden']}_s{seed}"
        if key in done:
            continue
        t0 = time.time()
        model = gk.MLPForecaster(seed, mlp["hidden"], mlp["epochs"], mlp["lr"], mlp["batch"],
                                 mlp["weight_decay"])
        model.fit(x, y, progress=lambda e, loss, key=key: run.log("epoch", model=key, epoch=e, loss=round(loss, 5)))
        model.save(models / f"{key}.pt")
        done[key] = {"file": f"{key}.pt", "sha256": sha256_file(models / f"{key}.pt"),
                     "seconds": round(time.time() - t0, 1), "final_loss": model.history[-1]}
        run.save_state(state)
        run.log("trained", model=key, seconds=done[key]["seconds"])
    return {"models": done}


def load_candidates(run: Run, protocol: dict) -> dict:
    cfg = protocol["forecaster"]
    models = run.private / "models"
    out = {}
    for alpha in cfg["ridge_alphas"]:
        key = f"ridge_a{alpha:g}"
        out[key] = gk.RidgeForecaster.from_dict(read_json(models / f"{key}.json"))
    mlps = []
    for seed in cfg["mlp"]["seeds"]:
        key = f"mlp_h{cfg['mlp']['hidden']}_s{seed}"
        out[key] = gk.MLPForecaster.load(models / f"{key}.pt")
        mlps.append(out[key])
    out["mlp_ensemble"] = gk.EnsembleForecaster(mlps)
    return out


def stage_select_forecaster(run: Run, protocol: dict) -> dict:
    data = np.load(run.private / "dev_eval.npz")
    hist, truth = data["hist"], data["future"]
    candidates = load_candidates(run, protocol)
    table = {}
    for name, model in [("constant_velocity", gk.ConstantVelocity())] + list(candidates.items()):
        table[name] = {}
        for cond in gk.OBS_CONDITIONS:
            rng = np.random.default_rng(gk.stable_seed("devmask", cond))
            masks = np.stack([gk.condition_mask(cond, rng) for _ in range(len(hist))])
            err = gk.forecast_errors(gk.forecast_paths(model, hist, masks), truth)
            table[name][cond] = {"ade_0_3s": float(err[:, :16].mean()), "fde_1s": float(err[:, 5].mean()),
                                 "fde_2s": float(err[:, 10].mean()), "err_0s": float(err[:, 0].mean())}
    sel_conds = ("clean", "tail_0p4", "tail_1p0", "mid_reacq")
    score = {name: float(np.mean([table[name][c]["ade_0_3s"] for c in sel_conds])) for name in table}
    selected = min(candidates, key=lambda n: (score[n], n))
    return {"table": table, "selection_score": score, "selected": selected,
            "cv_reference_score": score["constant_velocity"]}


def iter_family_scenes(run: Run, protocol: dict, matches, per_family: int, tag: str,
                       population: str = "contested", skip=frozenset()):
    """Yield (family, scenes, attempt) per family; skipped families yield no scenes."""
    limit = protocol["scenes"].get("max_families_smoke")
    pop = protocol["scenes"]["populations"][population]
    for match in matches:
        w = _windows(run, match, 10, True)
        meta = w["meta"]
        fams = sorted({(int(r[0]), int(r[3])) for r in meta if r[3] >= 0})
        if limit:
            fams = fams[:limit]
        for s_idx, block in fams:
            rows = np.flatnonzero((meta[:, 0] == s_idx) & (meta[:, 3] == block))
            fam = gk.family_name(match, meta[rows[0]])
            if fam in skip:
                yield fam, [], None
                continue
            rng = np.random.default_rng(gk.stable_seed(tag, population, fam))
            made, tried, scenes = 0, 0, []
            for row in gk.select_anchors(meta, rows, len(rows), rng):
                tried += 1
                scene = gk.make_scene(w["hist"][row], w["future"][row], rng,
                                      f"{fam}-{population[:3]}{made:02d}", fam, match,
                                      gk.stable_seed(tag, population, "draw", fam, made),
                                      max_tries=pop["max_tries"], max_abs_margin=pop["max_abs_margin_s"])
                if scene is not None:
                    scenes.append(scene)
                    made += 1
                if made == per_family:
                    break
            yield fam, scenes, {"made": made, "anchors_tried": tried, "eligible_windows": int(len(rows))}


def build_scenes(run: Run, protocol: dict, matches, per_family: int, tag: str,
                 population: str = "contested") -> tuple:
    scenes, attempts = [], {}
    for fam, fam_scenes, attempt in iter_family_scenes(run, protocol, matches, per_family, tag, population):
        scenes.extend(fam_scenes)
        attempts[fam] = attempt
    return scenes, attempts


def _adverse(kind: str) -> int:
    return int(kind in gk.ADVERSE)


def truth_record(scene, protocol, dts=None, stress=True) -> dict:
    ev = protocol["evaluator"]
    dts = dts or [ev["primary_dt"]]
    rec = {}
    for dt in dts:
        rec[f"nominal@{dt:g}"] = {a: [o.kind, round(o.time, 5)] for a, o in
                                  gk.branch_outcomes(scene, gk.NOMINAL_ATTACKER, dt).items()}
    if stress:
        rec[f"stress@{ev['primary_dt']:g}"] = {a: [o.kind, round(o.time, 5)] for a, o in
                                              gk.branch_outcomes(scene, gk.STRESS_ATTACKER, ev["primary_dt"]).items()}
    return rec


def stage_fit_scenes(run: Run, protocol: dict) -> dict:
    scenes, attempts = build_scenes(run, protocol, protocol["roles"]["fit"],
                                    protocol["scenes"]["fit_scenes_per_family"], "fitscene")
    primary = f"nominal@{protocol['evaluator']['primary_dt']:g}"
    rows = []
    mask = gk.condition_mask("clean")
    for k, scene in enumerate(scenes):
        truth = truth_record(scene, protocol, stress=False)[primary]
        margin, claim_x = gk.ttb_margin(scene, mask)
        rows.append({"family": scene.family, "truth": truth, "margin": margin, "claim_x": claim_x,
                     "keeper_x": scene.keeper_pos[0]})
        if k % 200 == 0:
            run.log("fit_scene_progress", done=k, total=len(scenes), **run.cpu_ratio())
    rates = {}
    for theta in protocol["ttb_thresholds"]:
        rates[str(theta)] = float(np.mean([_adverse(r["truth"][gk.ttb_action(r["margin"], r["claim_x"], r["keeper_x"], theta)][0])
                                           for r in rows]))
    best = min(protocol["ttb_thresholds"], key=lambda t: (rates[str(t)], t))
    return {"scenes": len(rows), "families": len({r["family"] for r in rows}), "adverse_by_threshold": rates,
            "selected_threshold": best, "fixed_action_adverse": {
                a: float(np.mean([_adverse(r["truth"][a][0]) for r in rows])) for a in ACTIONS},
            "attempts_summary": {"families": len(attempts), "scenes": sum(v["made"] for v in attempts.values())}}


def policy_actions(scene, cond: str, models: dict, theta: float, protocol: dict) -> dict:
    rng = np.random.default_rng(gk.stable_seed("obsmask", scene.scene_id, cond))
    mask = gk.condition_mask(cond, rng)
    draws = gk.planner_draws(scene.scene_id)
    _, _, _, pursuit = gk.observed_attacker(scene, mask)
    margin, claim_x = gk.ttb_margin(scene, mask)
    out = {"always_hold": "hold", "always_forward": "forward", "always_retreat": "retreat",
           "ttb": gk.ttb_action(margin, claim_x, scene.keeper_pos[0], theta)}
    errors = {}
    truth = scene.future[::gk.OBS_STRIDE]
    for name, model in models.items():
        path = gk.forecast_paths(model, scene.hist[None], mask[None])[0]
        action, expected = gk.plan_action(scene, path, pursuit, draws)
        out[name] = action
        out[name + "__expected"] = expected
        err = np.linalg.norm(path - truth, axis=1)
        errors[name] = {"ade_0_3s": float(err[:16].mean()), "fde_1s": float(err[5]), "fde_2s": float(err[10])}
    out["__forecast_errors"] = errors
    return out


def stage_dev_scenes(run: Run, protocol: dict, frozen_partial: dict) -> dict:
    candidates = load_candidates(run, protocol)
    learned = candidates[frozen_partial["forecaster"]]
    theta = frozen_partial["ttb_threshold"]
    scenes, attempts = build_scenes(run, protocol, protocol["roles"]["development"],
                                    protocol["scenes"]["dev_scenes_per_family"], "devscene")
    primary = f"nominal@{protocol['evaluator']['primary_dt']:g}"
    stress = f"stress@{protocol['evaluator']['primary_dt']:g}"
    rows = []
    models = {"cv_planner": gk.ConstantVelocity(), "learned_planner": learned}
    for k, scene in enumerate(scenes):
        truth = truth_record(scene, protocol)
        acts = policy_actions(scene, "clean", models, theta, protocol)
        oracle = gk.plan_action(scene, scene.future[::gk.OBS_STRIDE], scene.pursuit_nominal,
                                gk.planner_draws(scene.scene_id))
        acts["oracle_planner"] = oracle[0]
        rows.append({"scene_id": scene.scene_id, "family": scene.family, "truth": truth, "actions": acts})
        if k % 50 == 0:
            run.log("dev_scene_progress", done=k, total=len(scenes), **run.cpu_ratio())
    atomic_json(run.private / "dev_rows.json", rows)
    summary = {}
    for variant in (primary, stress):
        summary[variant] = {}
        for pol in list(POOL) + ["learned_planner", "oracle_planner", "branch_oracle"]:
            if pol == "branch_oracle":
                vals = [min(_adverse(r["truth"][variant][a][0]) for a in ACTIONS) for r in rows]
            else:
                vals = [_adverse(r["truth"][variant][r["actions"][pol]][0]) for r in rows]
            summary[variant][pol] = float(np.mean(vals))
    pool_rates = {p: summary[primary][p] for p in POOL}
    comparator = min(POOL, key=lambda p: (pool_rates[p], POOL.index(p)))
    pivotal = float(np.mean([len({_adverse(r["truth"][primary][a][0]) for a in ACTIONS}) > 1 for r in rows]))
    demo = dev_demo(scenes, rows, learned, theta, protocol)
    atomic_json(run.private / "dev_demo_scene.json", demo)
    return {"scenes": len(rows), "families": len({r["family"] for r in rows}), "adverse": summary,
            "pivotal_fraction": pivotal, "selected_comparator": comparator, "pool_rates": pool_rates,
            "actions": {p: {a: int(sum(r["actions"][p] == a for r in rows)) for a in ACTIONS}
                        for p in ("ttb", "cv_planner", "learned_planner", "oracle_planner")},
            "demo_scene_summary": demo["summary"]}


def dev_demo(scenes, rows, learned, theta, protocol) -> dict:
    """End-to-end trace of the first pivotal development scene (private file)."""
    primary = f"nominal@{protocol['evaluator']['primary_dt']:g}"
    pick = next((i for i, r in enumerate(rows)
                 if len({_adverse(r["truth"][primary][a][0]) for a in ACTIONS}) > 1), 0)
    scene = scenes[pick]
    mask = gk.condition_mask("clean")
    current, velocity, speed, pursuit = gk.observed_attacker(scene, mask)
    cv = gk.forecast_paths(gk.ConstantVelocity(), scene.hist[None], mask[None])[0]
    lf = gk.forecast_paths(learned, scene.hist[None], mask[None])[0]
    draws = gk.planner_draws(scene.scene_id)
    chosen = rows[pick]["actions"]["learned_planner"]
    config = gk.Config(dt=protocol["evaluator"]["primary_dt"], contact_radius=gk.CONTACT_RADIUS)
    trajectory = gk.simulate_run(scene.ball_pos, scene.ball_vel, scene.keeper_pos, scene.keeper_speed,
                                 scene.true_path(), scene.pursuit_nominal, gk.NOMINAL_ATTACKER, config,
                                 chosen, scene.draws(gk.SCENE_NOISE))
    step_check = [trajectory[i + 1].time - trajectory[i].time for i in range(5)]
    excerpt = [{"t": round(s.time, 3), "ball": np.round(s.ball, 2).tolist(),
                "attacker": np.round(s.attacker, 2).tolist(), "keeper": np.round(s.keeper, 2).tolist()}
               for s in trajectory if abs(s.time / 0.5 - round(s.time / 0.5)) < 1e-9]
    return {
        "scene_id": scene.scene_id,
        "units_axes": protocol["units"],
        "observations": {"times_s": [round(-6 + 0.2 * i, 1) for i in range(gk.HIST_POINTS)],
                         "attacker_m": np.round(scene.hist, 3).tolist(), "mask": mask.tolist(),
                         "ball_pos_m": scene.ball_pos, "ball_vel_mps": scene.ball_vel,
                         "keeper_pos_m": scene.keeper_pos, "keeper_speed_mps": scene.keeper_speed},
        "observed_speed_mps": speed, "observed_velocity_mps": velocity.tolist(),
        "cv_forecast_m": np.round(cv, 3).tolist(), "learned_forecast_m": np.round(lf, 3).tolist(),
        "true_future_every_0p2s_m": np.round(scene.future[::5], 3).tolist(),
        "planner_expected": {"cv": gk.plan_action(scene, cv, pursuit, draws),
                             "learned": gk.plan_action(scene, lf, pursuit, draws)},
        "chosen_action_learned": chosen, "ttb_threshold": theta,
        "realized_branches": rows[pick]["truth"],
        "evaluator_dt_s": config.dt, "first_steps_s": step_check, "trajectory_every_0p5s": excerpt,
        "summary": {
            "scene_id": scene.scene_id, "observed_speed_mps": round(speed, 3),
            "heading_deg_from_plus_x": round(math.degrees(math.atan2(velocity[1], velocity[0])), 1),
            "ball_speed_mps": round(float(np.hypot(*scene.ball_vel)), 3),
            "keeper_distance_from_goal_centre_m": round(float(np.hypot(*scene.keeper_pos)), 3),
            "cv_error_at_1s_m": round(float(np.hypot(*(cv[5] - scene.future[25]))), 3),
            "learned_error_at_1s_m": round(float(np.hypot(*(lf[5] - scene.future[25]))), 3),
            "learned_action": chosen, "cv_action": rows[pick]["actions"]["cv_planner"],
            "evaluator_dt_s": config.dt, "first_steps_s": [round(v, 6) for v in step_check],
            "branch_outcomes_primary": {a: v[0] for a, v in rows[pick]["truth"][primary].items()},
        },
    }


def stage_freeze(run: Run, protocol: dict, state: dict) -> dict:
    stages = state["stages"]
    selected = stages["select_forecaster"]["result"]["selected"]
    models = stages["train"]["result"]["models"]
    if selected == "mlp_ensemble":
        weights = {k: v["sha256"] for k, v in models.items() if k.startswith("mlp_")}
    else:
        weights = {selected: models[selected]["sha256"]}
    frozen = {
        "frozen_utc": utcnow(),
        "registered_protocol_sha256": (run.dir / "protocol_registered.sha256").read_text().strip(),
        "source_sha256": source_hashes(),
        "forecaster": selected, "forecaster_weight_sha256": weights,
        "ttb_threshold": stages["fit_scenes"]["result"]["selected_threshold"],
        "selected_comparator": stages["dev_scenes"]["result"]["selected_comparator"],
        "learned_policy": "learned_planner (shared MC planner with the selected forecaster)",
        "outcome": protocol["outcome"], "gate": protocol["gate"],
        "held_matches": protocol["roles"]["held"],
        "held_family_rule": protocol["scenes"]["family"],
        "held_scenes_per_family": protocol["scenes"]["held_scenes_per_family"],
        "evaluator": protocol["evaluator"], "observation_conditions": protocol["observation_conditions"],
        "seed_variation_models": [k for k in models if k.startswith("mlp_")],
        "dev_result_sha256": gk.json_digest(stages["dev_scenes"]["result"]),
        "held_parsed_before_freeze": any((run.private / "cache" / f"{m}.npz").exists()
                                         for m in protocol["roles"]["held"]),
    }
    if frozen["held_parsed_before_freeze"] and not protocol["smoke"]:
        raise IntegrityError("held cache exists before freeze")
    atomic_json(run.dir / "protocol_frozen.json", frozen)
    (run.dir / "protocol_frozen.sha256").write_text(gk.json_digest(frozen) + "\n", encoding="utf-8")
    return {"frozen_sha256": gk.json_digest(frozen)}


def stage_held(run: Run, protocol: dict, deadline: float) -> dict:
    frozen = read_json(run.dir / "protocol_frozen.json")
    candidates = load_candidates(run, protocol)
    models = {"cv_planner": gk.ConstantVelocity(), "learned_planner": candidates[frozen["forecaster"]]}
    seed_models = {f"seed_{k}": candidates[k] for k in frozen["seed_variation_models"]}
    theta = frozen["ttb_threshold"]
    ev = protocol["evaluator"]
    family_dir = run.private / "held_families"
    family_dir.mkdir(exist_ok=True)
    state = run.state()
    done = set(state.get("held_done", []))
    attempts_path = run.results / "held_family_attempts.json"
    attempts = read_json(attempts_path) if attempts_path.exists() else {}
    populations = sorted(protocol["scenes"]["populations"],
                         key=lambda p: protocol["scenes"]["populations"][p]["role"] != "primary")
    total = 0
    for population in populations:
        per_family = protocol["scenes"]["held_scenes_per_family"][population]
        run.log("held_population_start", population=population, already_done=len(done))
        for fam, scenes, attempt in iter_family_scenes(run, protocol, protocol["roles"]["held"], per_family,
                                                       "heldscene", population,
                                                       skip={d.split("/", 1)[1] for d in done
                                                             if d.startswith(population + "/")}):
            key = f"{population}/{fam}"
            total += 1
            if key in done:
                continue
            if time.time() > deadline:
                run.log("work_cutoff_reached", done=len(done))
                return {"complete": False, "families_done": len(done)}
            t0 = time.time()
            attempts[key] = attempt
            rows = []
            for scene in scenes:
                truth = truth_record(scene, protocol, dts=ev["dt_levels"])
                actions = {cond: policy_actions(scene, cond, models, theta, protocol)
                           for cond in protocol["observation_conditions"]}
                seed_acts = policy_actions(scene, "clean", seed_models, theta, protocol)
                oracle = gk.plan_action(scene, scene.future[::gk.OBS_STRIDE], scene.pursuit_nominal,
                                        gk.planner_draws(scene.scene_id))
                rows.append({"scene_id": scene.scene_id, "family": fam, "match": scene.match,
                             "population": population, "truth": truth, "actions": actions,
                             "seed_actions": {k: seed_acts[k] for k in seed_models},
                             "seed_errors": seed_acts["__forecast_errors"],
                             "oracle_planner": oracle[0], "t_meet": scene.t_meet,
                             "race_margin": gk.race_margin(scene)})
            atomic_json(family_dir / f"{population}__{fam}.json", rows)
            atomic_json(attempts_path, attempts)
            done.add(key)
            state = run.state()
            state["held_done"] = sorted(done)
            run.save_state(state)
            run.log("held_family_done", population=population, family=fam, done=len(done), scenes=len(rows),
                    seconds=round(time.time() - t0, 1), **run.cpu_ratio())
    return {"complete": True, "families_done": len(done), "families_total": total}


# --------------------------------------------------------------- analysis

def _boot(values, families, protocol):
    b = protocol["bootstrap"]
    return gk.family_bootstrap(np.asarray(values, float), families, b["n_boot"], b["seed"])


def analyse(run: Run, protocol: dict) -> dict:
    frozen = read_json(run.dir / "protocol_frozen.json")
    rows = []
    for path in sorted((run.private / "held_families").glob("*.json")):
        rows.extend(read_json(path))
    if not rows:
        raise RuntimeError("no held rows")
    out = {"forecaster": frozen["forecaster"], "ttb_threshold": frozen["ttb_threshold"],
           "comparator": frozen["selected_comparator"], "populations": {}}
    for population, spec in protocol["scenes"]["populations"].items():
        sel = [r for r in rows if r["population"] == population]
        if sel:
            out["populations"][population] = _analyse_rows(sel, protocol, frozen)
            out["populations"][population]["role"] = spec["role"]
    primary_pop = next(p for p, s in protocol["scenes"]["populations"].items() if s["role"] == "primary")
    out["gate_population"] = primary_pop
    out["gate_verdict"] = out["populations"].get(primary_pop, {}).get("gate_verdict", "NOT_RUN")
    return out


def _analyse_rows(rows: list, protocol: dict, frozen: dict) -> dict:
    comp = frozen["selected_comparator"]
    ev = protocol["evaluator"]
    primary = f"nominal@{ev['primary_dt']:g}"
    stress = f"stress@{ev['primary_dt']:g}"
    fams = [r["family"] for r in rows]

    def adverse(r, variant, action, unresolved_bad=False):
        kind = r["truth"][variant][action][0]
        if unresolved_bad and kind in ("unresolved", "contested"):
            return 1.0 if kind == "unresolved" else 0.5
        return float(_adverse(kind))

    def act(r, pol, cond="clean"):
        if pol == "oracle_planner":
            return r["oracle_planner"]
        if pol.startswith("seed_"):
            return r["seed_actions"][pol]
        return r["actions"][cond][pol]

    policies = list(POOL) + ["learned_planner", "oracle_planner"]
    out = {"scenes": len(rows), "families": len(set(fams)),
           "matches": sorted({r["match"] for r in rows}), "comparator": comp,
           "forecaster": frozen["forecaster"], "ttb_threshold": frozen["ttb_threshold"]}
    variants = [primary, stress] + [f"nominal@{dt:g}" for dt in ev["dt_levels"] if f"nominal@{dt:g}" != primary]
    rates = {}
    for variant in variants:
        rates[variant] = {}
        for pol in policies:
            vals = [adverse(r, variant, act(r, pol)) for r in rows]
            rates[variant][pol] = _boot(vals, fams, protocol)
        rates[variant]["branch_oracle"] = _boot(
            [min(adverse(r, variant, a) for a in ACTIONS) for r in rows], fams, protocol)
        rates[variant]["pivotal_fraction"] = float(np.mean(
            [len({adverse(r, variant, a) for a in ACTIONS}) > 1 for r in rows]))
    out["adverse_rates"] = rates

    def contrast(pol_a, pol_b, variant=primary, cond="clean", unresolved_bad=False, subset=None):
        sel = rows if subset is None else [r for r in rows if subset(r)]
        diffs = [adverse(r, variant, act(r, pol_a, cond), unresolved_bad) -
                 adverse(r, variant, act(r, pol_b, cond), unresolved_bad) for r in sel]
        result = _boot(diffs, [r["family"] for r in sel], protocol)
        a_vals = [adverse(r, variant, act(r, pol_a, cond), unresolved_bad) for r in sel]
        b_vals = [adverse(r, variant, act(r, pol_b, cond), unresolved_bad) for r in sel]
        result.update({"a": pol_a, "b": pol_b, "variant": variant, "condition": cond,
                       "rate_a_per_100": 100 * float(np.mean(a_vals)), "rate_b_per_100": 100 * float(np.mean(b_vals)),
                       "harms": int(sum(x > y for x, y in zip(a_vals, b_vals))),
                       "helps": int(sum(x < y for x, y in zip(a_vals, b_vals))),
                       "action_differs": int(sum(act(r, pol_a, cond) != act(r, pol_b, cond) for r in sel))})
        return result

    primary_c = contrast("learned_planner", comp)
    stress_c = contrast("learned_planner", comp, variant=stress)
    out["primary"] = primary_c
    out["stress"] = stress_c
    gate = protocol["gate"]
    advance = (primary_c["estimate_per_100"] <= -gate["require_reduction_per_100"]
               and primary_c["ci95_per_100"][1] < gate["require_ci_upper_below"]
               and stress_c["ci95_per_100"][1] < gate["stress_ci_upper_below_per_100"])
    if advance:
        verdict = "ADVANCE"
    elif primary_c["ci95_per_100"][0] > 0:
        verdict = "BASELINE_WIN"
    else:
        verdict = "INCONCLUSIVE"
    out["gate_verdict"] = verdict
    out["secondary_contrasts"] = {
        "learned_vs_cv_planner": contrast("learned_planner", "cv_planner"),
        "learned_vs_cv_planner_stress": contrast("learned_planner", "cv_planner", variant=stress),
        "learned_vs_hold": contrast("learned_planner", "always_hold"),
        "oracle_planner_vs_comparator": contrast("oracle_planner", comp),
        "cv_planner_vs_comparator": contrast("cv_planner", comp),
        "ttb_vs_hold": contrast("ttb", "always_hold"),
        "primary_unresolved_as_adverse": contrast("learned_planner", comp, unresolved_bad=True),
    }
    out["by_match"] = {m: {"primary": contrast("learned_planner", comp, subset=lambda r, m=m: r["match"] == m),
                           "learned_vs_cv": contrast("learned_planner", "cv_planner", subset=lambda r, m=m: r["match"] == m)}
                       for m in out["matches"]}
    out["missing_observation"] = {}
    for cond in protocol["observation_conditions"]:
        out["missing_observation"][cond] = {
            "rates_per_100": {p: 100 * float(np.mean([adverse(r, primary, act(r, p, cond)) for r in rows]))
                              for p in ("ttb", "cv_planner", "learned_planner")},
            "learned_vs_comparator": contrast("learned_planner", comp, cond=cond),
            "learned_vs_cv_planner": contrast("learned_planner", "cv_planner", cond=cond),
            "forecast_error": {m: {k: float(np.mean([r["actions"][cond]["__forecast_errors"][m][k] for r in rows]))
                                   for k in ("ade_0_3s", "fde_1s", "fde_2s")}
                               for m in ("cv_planner", "learned_planner")},
            "actions": {p: {a: int(sum(act(r, p, cond) == a for r in rows)) for a in ACTIONS}
                        for p in ("ttb", "cv_planner", "learned_planner")},
        }
    conv = {}
    finest = f"nominal@{min(ev['dt_levels']):g}"
    for dt in ev["dt_levels"]:
        variant = f"nominal@{dt:g}"
        agree = [r["truth"][variant][a][0] == r["truth"][finest][a][0] for r in rows for a in ACTIONS]
        conv[variant] = {"branch_kind_agreement_with_finest": float(np.mean(agree)),
                         "fixed_action_adverse_per_100": {a: 100 * float(np.mean([adverse(r, variant, a) for r in rows]))
                                                          for a in ACTIONS},
                         "primary_contrast": contrast("learned_planner", comp, variant=variant)}
    out["solver_convergence"] = conv
    out["seed_variation"] = {}
    for key in frozen["seed_variation_models"]:
        pol = f"seed_{key}"
        out["seed_variation"][key] = {
            "vs_comparator": contrast(pol, comp), "vs_cv_planner": contrast(pol, "cv_planner"),
            "forecast_ade_0_3s": float(np.mean([r["seed_errors"][pol]["ade_0_3s"] for r in rows]))}
    out["outcome_kinds_primary"] = {p: {k: int(sum(r["truth"][primary][act(r, p)][0] == k for r in rows))
                                        for k in ("keeper_interception", "attacker_touch", "goal", "unresolved", "contested")}
                                    for p in policies}
    out["actions_primary"] = {p: {a: int(sum(act(r, p) == a for r in rows)) for a in ACTIONS} for p in policies}
    per_family = []
    for fam in sorted(set(fams)):
        sel = [r for r in rows if r["family"] == fam]
        per_family.append({
            "family": fam, "match": sel[0]["match"], "scenes": len(sel),
            "learned_adverse": int(sum(adverse(r, primary, act(r, "learned_planner")) for r in sel)),
            "comparator_adverse": int(sum(adverse(r, primary, act(r, comp)) for r in sel)),
            "cv_adverse": int(sum(adverse(r, primary, act(r, "cv_planner")) for r in sel)),
            "hold_adverse": int(sum(adverse(r, primary, "hold") for r in sel)),
            "unresolved_hold": int(sum(r["truth"][primary]["hold"][0] == "unresolved" for r in sel)),
            "stress_learned_adverse": int(sum(adverse(r, stress, act(r, "learned_planner")) for r in sel)),
            "stress_comparator_adverse": int(sum(adverse(r, stress, act(r, comp)) for r in sel)),
        })
    out["per_family"] = per_family
    out["fallbacks"] = {"learned_forecast_available": len(rows), "fallback_used": 0,
                        "note": "the learned forecaster accepts every registered mask; no fallback path exists"}
    return out


def _contrast_row(name: str, population: str, c: dict) -> dict:
    return {"population": population, "contrast": name, "a": c["a"], "b": c["b"], "variant": c["variant"],
            "condition": c["condition"], "scenes": c["scenes"], "families": c["families"],
            "rate_a_per_100": round(c["rate_a_per_100"], 3), "rate_b_per_100": round(c["rate_b_per_100"], 3),
            "diff_per_100": round(c["estimate_per_100"], 3),
            "ci_low": round(c["ci95_per_100"][0], 3), "ci_high": round(c["ci95_per_100"][1], 3),
            "harms": c["harms"], "helps": c["helps"], "action_differs": c["action_differs"]}


def write_reports(run: Run, protocol: dict, analysis: dict, state: dict) -> None:
    run.results.mkdir(exist_ok=True)
    atomic_json(run.results / "held_analysis.json", analysis)
    family_rows, rows = [], []
    for population, block in analysis["populations"].items():
        family_rows.extend({"population": population, **f} for f in block["per_family"])
        rows.append(_contrast_row("primary_gate", population, block["primary"]))
        rows.append(_contrast_row("stress", population, block["stress"]))
        rows.extend(_contrast_row(name, population, c) for name, c in block["secondary_contrasts"].items())
        for match, m in block["by_match"].items():
            rows.extend(_contrast_row(f"{match}:{k}", population, c) for k, c in m.items())
        for cond, obs in block["missing_observation"].items():
            for key in ("learned_vs_comparator", "learned_vs_cv_planner"):
                rows.append(_contrast_row(f"{cond}:{key}", population, obs[key]))
        for variant, conv in block["solver_convergence"].items():
            rows.append(_contrast_row(f"{variant}:primary_contrast", population, conv["primary_contrast"]))
        for key, seed in block["seed_variation"].items():
            rows.append(_contrast_row(f"{key}:vs_comparator", population, seed["vs_comparator"]))
            rows.append(_contrast_row(f"{key}:vs_cv_planner", population, seed["vs_cv_planner"]))
    for path, data in ((run.results / "per_family.csv", family_rows), (run.results / "paired_contrasts.csv", rows)):
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    for name in ("env", "parse_fitdev", "parse_held", "forecast_data", "select_forecaster", "fit_scenes", "dev_scenes"):
        if name in state["stages"]:
            atomic_json(run.results / f"stage_{name}.json", state["stages"][name])


# ------------------------------------------------------------------- main

def run_all(run: Run) -> int:
    protocol = verify_registration(run)
    run.acquire()
    try:
        stale_exit = run.dir / "exit_status.json"
        if stale_exit.exists():
            run.log("previous_exit_status", previous=read_json(stale_exit))
            stale_exit.unlink()
        _apply_runtime_limits()
        deadline = parse_utc(protocol["work_cutoff_utc"])
        hard = parse_utc(protocol["hard_stop_utc"])
        if time.time() > hard:
            run.log("hard_stop_passed")
            return 2
        state = run.state()
        run.log("coordinator_start", resumed=bool(state["stages"]), stages_done=sorted(state["stages"]),
                held_done=len(state.get("held_done", [])), **run.cpu_ratio())

        def stage(name, fn, *args):
            nonlocal state
            state = run.state()
            if name in state["stages"]:
                return state["stages"][name]["result"]
            t0 = time.time()
            run.log("stage_start", stage=name)
            result = fn(*args)
            state = run.state()
            state["stages"][name] = {"result": result, "seconds": round(time.time() - t0, 1),
                                     "completed_utc": utcnow()}
            run.save_state(state)
            run.log("stage_done", stage=name, seconds=state["stages"][name]["seconds"])
            return result

        stage("env", stage_env, run, protocol)
        stage("parse_fitdev", stage_parse, run, protocol,
              protocol["roles"]["fit"] + protocol["roles"]["development"])
        stage("forecast_data", stage_forecast_data, run, protocol)
        stage("train", stage_train, run, protocol)
        selection = stage("select_forecaster", stage_select_forecaster, run, protocol)
        fit = stage("fit_scenes", stage_fit_scenes, run, protocol)
        stage("dev_scenes", stage_dev_scenes, run, protocol,
              {"forecaster": selection["selected"], "ttb_threshold": fit["selected_threshold"]})
        stage("freeze", stage_freeze, run, protocol, run.state())
        protocol = verify_registration(run)
        stage("parse_held", stage_parse, run, protocol, protocol["roles"]["held"])
        state = run.state()
        held = state["stages"].get("held", {}).get("result")
        if not held or not held.get("complete"):
            t0 = time.time()
            held = stage_held(run, protocol, deadline)
            state = run.state()
            state["stages"]["held"] = {"result": held, "seconds": round(time.time() - t0, 1),
                                       "completed_utc": utcnow()}
            run.save_state(state)
        analysis = analyse(run, protocol)
        analysis["held_complete"] = held["complete"]
        write_reports(run, protocol, analysis, run.state())
        state = run.state()
        state["analysis_utc"] = utcnow()
        run.save_state(state)
        code = 0 if held["complete"] else 2
        gate = analysis["populations"].get(analysis["gate_population"], {}).get("primary", {})
        run.log("coordinator_done", exit_code=code, verdict=analysis["gate_verdict"],
                primary=gate.get("estimate_per_100"), ci=gate.get("ci95_per_100"))
        return code
    finally:
        run.release()


def status(run: Run) -> dict:
    import psutil
    info = {"run_dir": str(run.dir)}
    if run.lock_path.exists():
        lock = read_json(run.lock_path)
        try:
            proc = psutil.Process(lock["pid"])
            info["lock"] = {"pid": lock["pid"], "alive": abs(proc.create_time() - lock["create_time"]) < 1.0,
                            "status": proc.status(), "priority": int(proc.nice()),
                            "threads": proc.num_threads(), "cpu_s": sum(proc.cpu_times()[:2])}
        except psutil.NoSuchProcess:
            info["lock"] = {"pid": lock["pid"], "alive": False, "stale": True}
    else:
        info["lock"] = None
    if run.state_path.exists():
        state = run.state()
        info["stages_done"] = sorted(state["stages"])
        info["held_done"] = len(state.get("held_done", []))
    exit_path = run.dir / "exit_status.json"
    if exit_path.exists():
        info["exit_status"] = read_json(exit_path)
    if run.log_path.exists():
        with open(run.log_path, "r", encoding="utf-8") as handle:
            info["last_events"] = [json.loads(line) for line in handle.readlines()[-3:]]
    return info


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--init", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    run = Run(args.run_dir.resolve())
    if args.init:
        init_run(run.dir, args.smoke)
        return 0
    if args.status:
        print(json.dumps(status(run), indent=1, default=_json_default))
        return 0
    code = 1
    try:
        code = run_all(run)
    except LockHeld as exc:
        print(str(exc), file=sys.stderr)
        return 3
    except IntegrityError as exc:
        run.log("integrity_failure", error=str(exc))
        code = 4
    except Exception as exc:  # noqa: BLE001 - recorded for the handoff
        run.log("error", error=repr(exc), traceback=traceback.format_exc())
        code = 1
    atomic_json(run.dir / "exit_status.json", {"exit_code": code, "pid": os.getpid(), "utc": utcnow(),
                                               "elapsed_s": round(time.time() - run.started, 1)})
    return code


if __name__ == "__main__":
    sys.exit(main())
