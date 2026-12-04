"""Single resumable coordinator for the v2 real-geometry goalkeeper study.

Usage (from the repository root):
  python -m src.goalkeeper_v2_coordinator --run-dir RUN --init --config CONFIG.json
  python -m src.goalkeeper_v2_coordinator --run-dir RUN            # run or resume
  python -m src.goalkeeper_v2_coordinator --run-dir RUN --status

--init writes the registered protocol once (deadlines included) and it is
verified on every resume. Development selections are frozen into
protocol_frozen.json before any held match is parsed. Every unit of work is
written atomically under private/ with a SHA-256 receipt in state.json; all
receipts are verified before any unit is skipped. A real OS lock on
coordinator.lock makes startup mutually exclusive.
Exit codes: 0 complete, 1 error (independent work continued), 2 stopped at a
deadline (partial, analysable), 3 another coordinator owns the lock,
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
import csv
import hashlib
import io
import json
import math
import platform
import shutil
import time
import traceback
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import goalkeeper_real_geometry as rg
from . import goalkeeper_tracking_pilot as gk

REPO = Path(__file__).resolve().parents[1]
SOURCE_FILES = ("src/goalkeeper_counterfactual.py", "src/goalkeeper_tracking_pilot.py",
                "src/player_centric_visibility.py", "src/goalkeeper_real_geometry.py",
                "src/goalkeeper_v2_coordinator.py")
ALIASES = {"M01": "J03WOH", "M02": "J03WPY", "M03": "J03WOY", "M04": "J03WQQ", "M05": "J03WR9",
           "M06": "J03WN1", "M07": "J03WMX"}
CRASH_ENV = "GK_V2_TEST_CRASH"      # test hook only: "<point>:<n>", point in {tmp, file}


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_utc(text: str) -> float:
    return datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_default(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, tuple):
        return list(value)
    raise TypeError(type(value))


def dumps(data) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), default=_json_default).encode("utf-8")


_CRASH_COUNTS = {"tmp": 0, "file": 0}


def _maybe_crash(point: str) -> None:
    spec = os.environ.get(CRASH_ENV, "")
    if not spec.startswith(point + ":"):
        return
    _CRASH_COUNTS[point] += 1
    if _CRASH_COUNTS[point] >= int(spec.split(":", 1)[1]):
        os._exit(9)


def atomic_write(path, data: bytes, crash_hook: bool = False) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    if crash_hook:
        _maybe_crash("tmp")
    for attempt in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.25 * (attempt + 1))
    raise PermissionError(f"could not replace {path}")


def atomic_json(path, data) -> None:
    atomic_write(path, json.dumps(data, indent=1, sort_keys=True, default=_json_default).encode("utf-8"))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sanitize(obj):
    """Strict-JSON copy: non-finite floats become None or +/-'inf' strings."""
    if isinstance(obj, dict):
        return {str(k): sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return rg.jnum(float(obj))
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


class LockHeld(RuntimeError):
    pass


def owning_stage(rel: str) -> str:
    """Stage whose completion depends on checkpoint ``rel``; it is reopened if the unit is quarantined."""
    head = rel.split("/", 1)[0]
    if head == "registry":
        return "registry:" + Path(rel).stem
    if head in ("fit_truth", "semi_pool.json"):
        return "fit_truth"
    return head


class IntegrityError(RuntimeError):
    pass


def _os_lock(fd: int) -> None:
    if os.name == "nt":
        import msvcrt
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _os_unlock(fd: int) -> None:
    if os.name == "nt":
        import msvcrt
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    else:
        import fcntl
        fcntl.flock(fd, fcntl.LOCK_UN)


class Run:
    def __init__(self, run_dir: Path):
        self.dir = Path(run_dir)
        self.private = self.dir / "private"
        self.results = self.dir / "results"
        self.log_path = self.dir / "live.jsonl"
        self.state_path = self.dir / "state.json"
        self.lock_path = self.dir / "coordinator.lock"
        self.owner_path = self.dir / "coordinator.owner.json"
        self.started = time.time()
        self._fd = None
        self._cpu_mark = None
        self._state = None

    # ---------------------------------------------------------------- logging
    def log(self, event: str, **fields) -> None:
        record = {"utc": utcnow(), "event": event, "pid": os.getpid(), **fields}
        line = json.dumps(sanitize(record), sort_keys=True)
        with open(self.log_path, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        print(line, flush=True)

    def cpu_ratio(self) -> dict:
        import psutil
        proc = psutil.Process()
        cpu = proc.cpu_times()
        now = (time.time(), cpu.user + cpu.system)
        ratio = None
        if self._cpu_mark is not None and now[0] > self._cpu_mark[0] + 1e-3:
            ratio = (now[1] - self._cpu_mark[1]) / (now[0] - self._cpu_mark[0])
        self._cpu_mark = now
        return {"cpu_per_wall": None if ratio is None else round(ratio, 3),
                "os_threads": proc.num_threads(), "priority": int(proc.nice()),
                "rss_mb": round(proc.memory_info().rss / 2 ** 20, 1)}

    # ------------------------------------------------------------------ state
    def state(self) -> dict:
        if self._state is None:
            if self.state_path.exists():
                try:
                    self._state = read_json(self.state_path)
                except json.JSONDecodeError as exc:
                    raise IntegrityError(f"state.json is unreadable: {exc}") from exc
            else:
                self._state = {"stages": {}, "receipts": {}, "failures": {}}
        return self._state

    def save_state(self) -> None:
        state = self.state()
        state["updated_utc"] = utcnow()
        atomic_json(self.state_path, state)

    # ------------------------------------------------------------------- lock
    def acquire(self) -> None:
        import psutil
        self.dir.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self.lock_path), os.O_RDWR | os.O_CREAT, 0o644)
        try:
            _os_lock(fd)
        except OSError:
            os.close(fd)
            owner = None
            try:
                owner = read_json(self.owner_path)
            except (OSError, json.JSONDecodeError):
                pass
            raise LockHeld(f"another coordinator holds {self.lock_path}; owner={owner}")
        self._fd = fd
        if self.owner_path.exists():
            try:
                previous = read_json(self.owner_path)
            except (OSError, json.JSONDecodeError):
                previous = "unreadable"
            if isinstance(previous, dict) and not previous.get("released_utc"):
                self.log("previous_owner_not_released", previous=previous)
        proc = psutil.Process()
        atomic_json(self.owner_path, {"pid": os.getpid(), "create_time": proc.create_time(),
                                      "acquired_utc": utcnow(), "argv": sys.argv, "host": platform.node()})

    def release(self) -> None:
        if self._fd is None:
            return
        try:
            owner = read_json(self.owner_path)
            if owner.get("pid") == os.getpid():
                owner["released_utc"] = utcnow()
                atomic_json(self.owner_path, owner)
        except (OSError, json.JSONDecodeError):
            pass
        try:
            _os_unlock(self._fd)
        finally:
            os.close(self._fd)
            self._fd = None

    # -------------------------------------------------------------- receipts
    def unit_path(self, rel: str) -> Path:
        return self.private / rel

    def write_unit(self, rel: str, data) -> str:
        payload = dumps(data)
        atomic_write(self.unit_path(rel), payload, crash_hook=True)
        _maybe_crash("file")
        digest = sha256_bytes(payload)
        self.state()["receipts"][rel] = digest
        self.save_state()
        return digest

    def _quarantine(self, rel: str, reason: str) -> None:
        path = self.unit_path(rel)
        if path.exists():
            target = self.private / "quarantine" / (rel.replace("/", "__") + "." + utcnow().replace(":", ""))
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(path), str(target))
        self.state()["receipts"].pop(rel, None)
        reopened = owning_stage(rel)
        previous = self.state()["stages"].pop(reopened, None)
        self.save_state()
        self.log("receipt_mismatch_quarantined", unit=rel, reason=reason,
                 reopened_stage=reopened if previous is not None else None)

    def read_unit(self, rel: str):
        """Verified unit content, or None when it must be (re)computed."""
        digest = self.state()["receipts"].get(rel)
        if digest is None:
            return None
        path = self.unit_path(rel)
        if not path.exists():
            self._quarantine(rel, "missing file")
            return None
        payload = path.read_bytes()
        if sha256_bytes(payload) != digest:
            self._quarantine(rel, "sha256 mismatch")
            return None
        return json.loads(payload)

    def verify_all_receipts(self) -> dict:
        receipts = dict(self.state()["receipts"])
        bad = []
        for rel, digest in sorted(receipts.items()):
            path = self.unit_path(rel)
            if not path.exists() or sha256_file(path) != digest:
                bad.append(rel)
        for rel in bad:
            self._quarantine(rel, "startup verification")
        return {"verified": len(receipts) - len(bad), "quarantined": bad}

    def units(self, prefix: str) -> list:
        return sorted(rel for rel in self.state()["receipts"] if rel.startswith(prefix))


# --------------------------------------------------------------- protocol

def source_hashes() -> dict:
    return {name: sha256_file(REPO / name) for name in SOURCE_FILES}


def build_protocol(config: dict) -> dict:
    cache_dir = Path(config["cache_dir"])
    models_dir = Path(config["models_dir"])
    fitdev = config["roles"]["fit"] + config["roles"]["development"]
    inputs = {name: sha256_file(cache_dir / name)
              for m in fitdev for name in (f"{m}.npz", f"{m}_sheet.json")}
    models = {p.name: sha256_file(p) for p in sorted(models_dir.glob("mlp_h128_s*.pt"))}
    if len(models) != 3:
        raise IntegrityError(f"expected 3 frozen v1 MLP members in {models_dir}")
    protocol = dict(config)
    protocol.update({
        "registered_utc": utcnow(),
        "source_sha256": source_hashes(),
        "input_sha256": inputs,
        "model_sha256": models,
        "learned_predictor": "v1 frozen EnsembleForecaster(mlp_h128_s11, s29, s47); no retraining",
        "detector": rg.DETECTOR, "observer": rg.OBSERVER, "actor": rg.ACTOR,
        "keeper_speed_mps": rg.KEEPER_SPEED, "factual": rg.FACTUAL, "factual_classes": list(rg.FACTUAL_CLASSES),
        "simulation": {
            "first_interval_s": rg.T1, "menu": list(rg.MENU), "horizon_s": gk.HORIZON,
            "action_cap": "min(keeper speed, 2 m/s, 1 m / T1); endpoint must stay on the pitch",
            "intercept": "step toward earliest keeper-reachable in-box point on the pre-cutoff CV ball path "
                         "(grid 0.02 s, contact radius 0.6 m); fallback hold",
            "post_step": "v1 pursuit of the ball at keeper speed",
            "primary_dt": rg.PRIMARY_DT, "sentinel_dt": rg.SENTINEL_DT,
            "planner_dt": rg.PLANNER_DT, "planner_check_dt": rg.PLANNER_CHECK_DT,
            "eval_draws": rg.EVAL_DRAWS, "planner_draws": gk.PLANNER_DRAWS,
            "eval_draw_seed": "stable_seed('eval', sid, d)", "planner_draw_seed": "stable_seed('planner', sid)",
            "scene_noise": {"ball_velocity_sd_mps": gk.SCENE_NOISE.ball_velocity_noise,
                            "attacker_speed_sd_mps": gk.SCENE_NOISE.attacker_speed_noise},
            "attackers": {"nominal": vars(gk.NOMINAL_ATTACKER), "stress": vars(gk.STRESS_ATTACKER)},
            "censoring": {"radius_m": rg.CENSOR_RADIUS, "grid_s": rg.CENSOR_GRID_DT,
                          "rule": "first real competing player within 1 m of the simulated CV ball; same for all arms"},
            "scores": {"primary": rg.PRIMARY_SCORE, "pessimistic": rg.PESSIMISTIC_SCORE},
            "tie_rule": "lowest expected adverse; then hold; then earliest mean claim; then MENU order",
        },
        "policies": {"comparator_pool": list(rg.COMPARATOR_POOL), "ttb_grid": [rg.jnum(t) for t in rg.TTB_GRID],
                     "ttb_selection": "fit matches, equal-weight match rate, nominal primary score; ties -> smaller threshold",
                     "comparator_selection": "lowest development nominal primary rate; ties -> pool order",
                     "min_learned_observations": rg.MIN_LEARNED_OBS,
                     "conditions": ["primary", "clean", "dropout_30", "tail_0p4"],
                     "learned_fallback": "fewer than 3 delivered points -> CV path through the same planner"},
        "semi_synthetic": rg.SEMI,
        "sentinel": {"real": "per match the max(8, ceil(20%)) eligible episodes with smallest stable_seed('sentinel', sid)",
                     "semi": "stable_seed('sentinel', sid) % 5 == 0",
                     "stability": "|delta| <= 0.5 per 100 on the subset and no reversal; fewer than 16 scenes -> unresolved"},
        "gate": {"min_point_gain_per_100": 3.0, "lower_bound_gt": 0.0, "stress_lower_bound_gt": -3.0,
                 "numerics": "stable", "learning_attribution": "cv_planner - learned lower bound > 0",
                 "held_queue_rule": "M02 episode-level hindsight gain vs frozen comparator >= 3 per 100 and verified geometry"},
        "support_floor": {"total": 100, "per_held_match": 25, "blocks_per_held_match": 10},
        "bootstrap": {"n_boot": 10000, "seed": 20261129, "block_seconds": rg.BLOCK_SECONDS,
                      "weighting": "equal weight per match; blocks resampled within match"},
        "queue": ["env", "inputs", "registry fit/dev", "fit_truth (TTB thresholds, semi geometry pool)",
                  "dev_real", "dev_semi", "freeze", "parse_held", "registry held + factual replay",
                  "held_real (if queued)", "held_semi (optional, deadline-bounded, interleaved by match)",
                  "analysis + reports + ZIP"],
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
    frozen = run.dir / "protocol_frozen.json"
    if frozen.exists():
        if gk.json_digest(read_json(frozen)) != (run.dir / "protocol_frozen.sha256").read_text().strip():
            raise IntegrityError("frozen protocol changed")
    return protocol


# ------------------------------------------------------------------- data

def real_items(sections: dict, sheet: dict, match: str):
    """(episodes with cutoff Start and factual audit, keeper-context verification per half)."""
    dense = rg.densify(sections)
    items, verification = [], {}
    for name in rg.SECTIONS:
        if name not in dense:
            continue
        d = dense[name]
        contexts = {rg._short(t): c for t, c in rg.team_contexts(d, sheet).items()}
        verification[name] = {team: {"verified": bool(c["verified"]), "reason": c.get("reason"),
                                     "defended_end_known": c.get("sign") is not None,
                                     "median_side_agrees": c.get("median_agrees")}
                              for team, c in sorted(contexts.items())}
        verification[name]["ball_z_finite_fraction"] = float(np.isfinite(d.ball_z).mean())
        for ep in rg.detect_episodes(d, match, sheet):
            item = {"episode": ep, "start": None, "factual": None, "label": f"{match}|{name}|{ep.block:02d}"}
            if ep.status == "eligible":
                ctx = contexts[ep.team]
                observed = rg.observed_involvement(d, ep, ctx)
                factual = {"observed": observed}
                if ep.future_ok:
                    start = rg.episode_start(d, ep, ctx, "")
                    item["start"] = start
                    factual["replay"] = rg.factual_replay(start, observed["keeper_displacement"],
                                                          observed["keeper_displacement_s"])
                    factual["tti_baseline"] = rg.tti_baseline(start)
                else:
                    factual["replay"] = {"class": "not_representable", "time": None, "reason": "missing_future"}
                    factual["tti_baseline"] = None
                item["factual"] = factual
            items.append(item)
    return items, verification


def items_digest(items: list) -> str:
    return gk.json_digest(sanitize([it["episode"].descriptor() for it in items]))


class Data:
    def __init__(self, run: Run, protocol: dict):
        self.run, self.protocol = run, protocol
        self._real, self._windows = {}, {}

    def _held(self, match: str) -> bool:
        return match in self.protocol["roles"]["held"]

    def paths(self, match: str):
        base = self.run.private / "cache" if self._held(match) else Path(self.protocol["cache_dir"])
        return base / f"{match}.npz", base / f"{match}_sheet.json"

    def _expected(self, name: str):
        if name in self.protocol["input_sha256"]:
            return self.protocol["input_sha256"][name]
        parsed = self.run.state()["stages"].get("parse_held", {}).get("result", {})
        return parsed.get("files", {}).get(name)

    def _verified(self, path: Path) -> Path:
        expected = self._expected(path.name)
        if expected is None or sha256_file(path) != expected:
            raise IntegrityError(f"input {path.name} does not match its recorded SHA-256")
        return path

    def sheet(self, match: str) -> dict:
        return read_json(self._verified(self.paths(match)[1]))

    def sections(self, match: str) -> dict:
        return rg.load_cache(self._verified(self.paths(match)[0]))

    def real(self, match: str) -> list:
        return self._real_pair(match)[0]

    def verification(self, match: str) -> dict:
        return self._real_pair(match)[1]

    def _real_pair(self, match: str):
        if match not in self._real:
            if len(self._real) >= 2:
                self._real.pop(next(iter(self._real)))
            self._real[match] = real_items(self.sections(match), self.sheet(match), match)
        return self._real[match]

    def windows(self, match: str) -> dict:
        if match not in self._windows:
            if len(self._windows) >= 2:
                self._windows.pop(next(iter(self._windows)))
            sections = self.sections(match)
            keepers = {p for ks in self.sheet(match)["keepers"].values() for p in ks}
            semi = self.protocol["semi_synthetic"]
            w = gk.extract_windows(sections, match, stride_frames=int(semi["window_stride_frames"]),
                                   min_speed=float(semi["window_min_speed_mps"]), full_future=True)
            persons = [[p[0] for p in sections[name]["players"]] if name in sections else []
                       for name in rg.SECTIONS]
            keep = np.array([persons[int(s)][int(p)] not in keepers for s, p in w["meta"][:, :2]], dtype=bool)
            self._windows[match] = {"hist": w["hist"][keep], "future": w["future"][keep],
                                    "meta": w["meta"][keep], "excluded_keeper_windows": int((~keep).sum())}
        return self._windows[match]


def load_learned(protocol: dict):
    members = []
    for name, digest in sorted(protocol["model_sha256"].items()):
        path = Path(protocol["models_dir"]) / name
        if sha256_file(path) != digest:
            raise IntegrityError(f"model {name} does not match its frozen SHA-256")
        members.append(gk.MLPForecaster.load(path))
    return gk.EnsembleForecaster(members)


# ----------------------------------------------------------------- stages

def stage_env(run: Run, protocol: dict) -> dict:
    import psutil
    import torch
    from threadpoolctl import threadpool_info
    _apply_runtime_limits()
    proc = psutil.Process()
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
        "env_threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
        "priority_class": int(proc.nice()), "below_normal": int(proc.nice()) == psutil.BELOW_NORMAL_PRIORITY_CLASS,
        "matmul_probe": probe, "host": platform.node(), "pid": os.getpid(),
        "crash_hook_env": os.environ.get(CRASH_ENV),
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
    if os.name == "nt":
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)


def stage_inputs(run: Run, protocol: dict) -> dict:
    out = {}
    for name, digest in protocol["input_sha256"].items():
        path = Path(protocol["cache_dir"]) / name
        if sha256_file(path) != digest:
            raise IntegrityError(f"input {name} changed since registration")
        out[name] = digest
    load_learned(protocol)
    return {"inputs_verified": out, "models_verified": protocol["model_sha256"]}


def registry_match(run: Run, data: Data, match: str) -> dict:
    rel = f"registry/{match}.json"
    unit = run.read_unit(rel)
    items = data.real(match)
    digest = items_digest(items)
    if unit is not None:
        if unit["digest"] != digest:
            raise IntegrityError(f"recomputed {match} registry differs from its checkpoint")
        return _registry_summary(unit)
    t0 = time.time()
    episodes = []
    for it in items:
        row = it["episode"].descriptor()
        row["label"] = it["label"]
        row["factual"] = it["factual"]
        episodes.append(row)
    unit = {"match": match, "episodes": sanitize(episodes), "digest": digest,
            "verification": sanitize(data.verification(match)), "seconds": round(time.time() - t0, 1)}
    run.write_unit(rel, unit)
    summary = _registry_summary(unit)
    run.log("registry_done", match=match, **summary)
    return summary


def _registry_summary(unit: dict) -> dict:
    statuses = {}
    for row in unit["episodes"]:
        statuses[row["status"]] = statuses.get(row["status"], 0) + 1
    eligible = [r for r in unit["episodes"] if r["status"] == "eligible"]
    verification = unit["verification"]
    teams = [v for sec in verification.values() for k, v in sec.items() if isinstance(v, dict)]
    return {"approaches": len(unit["episodes"]), "statuses": statuses, "eligible": len(eligible),
            "future_ok": sum(bool(r["future_ok"]) for r in eligible),
            "eligible_blocks": len({r["label"] for r in eligible}), "digest": unit["digest"],
            "keeper_contexts_verified": sum(t["verified"] for t in teams), "keeper_contexts": len(teams),
            "ball_z_finite_fraction": min((sec["ball_z_finite_fraction"] for sec in verification.values()),
                                          default=0.0)}


def _limit(protocol: dict, key: str, default=None):
    return protocol.get("limits", {}).get(key, default)


def build_pool(data: Data, protocol: dict) -> list:
    pool = []
    for match in protocol["roles"]["fit"]:
        for it in data.real(match):
            s = it["start"]
            if s is None:
                continue
            entry = rg.geometry_entry(s.hist, s.ball_pos, s.ball_vel, s.keeper_pos)
            if entry is not None:
                pool.append(entry)
    return sanitize(pool)


def semi_pool(run: Run, data: Data, protocol: dict) -> list:
    expected = run.state()["stages"]["fit_truth"]["result"]["pool_digest"]
    unit = run.read_unit("semi_pool.json")
    if unit is None:
        unit = {"pool": build_pool(data, protocol)}
        run.write_unit("semi_pool.json", unit)
    if gk.json_digest(unit["pool"]) != expected:
        raise IntegrityError("semi-synthetic geometry pool differs from the fit_truth record")
    return unit["pool"]


def stage_fit_truth(run: Run, data: Data, protocol: dict) -> dict:
    rows_by_match = {}
    for match in protocol["roles"]["fit"]:
        items = [it for it in data.real(match) if it["start"] is not None]
        rel = f"fit_truth/{match}.json"
        unit = run.read_unit(rel)
        if unit is None:
            t0 = time.time()
            rows = []
            for it in items[:_limit(protocol, "max_fit_episodes_per_match")]:
                s = it["start"]
                velocities, _ = rg.action_menu(s.ball_pos, s.ball_vel, s.keeper_pos, s.keeper_speed)
                draws = rg.eval_draws(s, rg.EVAL_DRAWS)
                nominal = rg.truth_outcomes(s, velocities, gk.NOMINAL_ATTACKER, rg.PRIMARY_DT, draws)
                margin, claim = rg.ttb_margin(s, s.mask)
                rows.append({"sid": s.sid, "match": match, "block": it["label"], "feasible": list(velocities),
                             "keeper_pos": list(s.keeper_pos), "ttb": {"margin": rg.jnum(margin), "claim_x": claim},
                             "truth": {"nominal": {a: [[k, t] for k, t in r] for a, r in nominal.items()}}})
            unit = {"match": match, "rows": rows, "seconds": round(time.time() - t0, 1)}
            run.write_unit(rel, unit)
            run.log("fit_truth_done", match=match, episodes=len(rows), seconds=unit["seconds"])
        rows_by_match[match] = unit["rows"]
    pool = build_pool(data, protocol)
    run.write_unit("semi_pool.json", {"pool": pool})
    thresholds, grid = {}, {}
    for variant in ("long", "intercept"):
        best, table = None, []
        for theta in rg.TTB_GRID:
            rates = [np.mean([rg.table_score(r["truth"]["nominal"], rg.ttb_policy(
                rg.unnum(r["ttb"]["margin"]), r["ttb"]["claim_x"], r["keeper_pos"][0], theta, variant, r["feasible"]))
                for r in rows]) for rows in rows_by_match.values() if rows]
            rate = float(np.mean(rates))
            table.append({"threshold": rg.jnum(theta), "fit_rate_per_100": 100 * rate})
            if best is None or rate < best[0] - 1e-12:
                best = (rate, theta)
        thresholds[variant] = rg.jnum(best[1])
        grid[variant] = table
    fixed = {}
    for policy, action in rg.FIXED_POLICIES.items():
        fixed[policy] = 100 * float(np.mean([np.mean([rg.table_score(r["truth"]["nominal"], rg.fixed_policy(
            action, r["feasible"])) for r in rows]) for rows in rows_by_match.values() if rows]))
    return {"ttb_threshold": thresholds, "ttb_grid": grid, "fixed_fit_rates_per_100": fixed,
            "fit_episodes": {m: len(r) for m, r in rows_by_match.items()}, "pool_size": len(pool),
            "pool_digest": gk.json_digest(pool)}


# -------------------------------------------------------------- deadlines

class DeadlineReached(RuntimeError):
    pass


def deadline(protocol: dict, key: str) -> float:
    return parse_utc(protocol["deadlines"][key])


def check_heavy(protocol: dict, expected_seconds: float = 0.0) -> None:
    if time.time() + expected_seconds > deadline(protocol, "heavy_stop_utc"):
        raise DeadlineReached(f"heavy-compute stop {protocol['deadlines']['heavy_stop_utc']}")


# ------------------------------------------------------------ evaluations

def sentinel_sids(sids) -> set:
    ranked = sorted(sids, key=lambda s: (gk.stable_seed("sentinel", s), s))
    return set(ranked[:max(8, math.ceil(0.2 * len(ranked)))])


def real_record(item: dict, learned, sentinel: bool) -> dict:
    s, ep = item["start"], item["episode"]
    clean = np.isfinite(s.hist).all(axis=1)
    record = rg.evaluate_scene(s, learned, rg.condition_masks(s.mask, clean, s.sid), sentinel=sentinel)
    record.update({"kind": "real", "match": ep.match, "block": item["label"], "sentinel_member": bool(sentinel),
                   "origin": ep.origin, "intervening_defenders": ep.intervening_defenders,
                   "observed_class": item["factual"]["observed"]["class"]})
    return sanitize(record)


def run_real(run: Run, data: Data, learned, protocol: dict, match: str, phase: str) -> dict:
    items = [it for it in data.real(match) if it["start"] is not None]
    sentinels = sentinel_sids([it["start"].sid for it in items])
    labels = sorted({it["label"] for it in items})[:_limit(protocol, f"max_{phase}_blocks")]
    scenes = 0
    for i, label in enumerate(labels):
        rel = f"{phase}/{label.replace('|', '_')}.json"
        unit = run.read_unit(rel)
        if unit is None:
            check_heavy(protocol)
            t0 = time.time()
            records = [real_record(it, learned, it["start"].sid in sentinels) for it in items if it["label"] == label]
            unit = {"phase": phase, "block": label, "records": records, "seconds": round(time.time() - t0, 2)}
            run.write_unit(rel, unit)
            run.log("block_done", phase=phase, block=label, scenes=len(records), seconds=unit["seconds"],
                    progress=f"{i + 1}/{len(labels)}", **run.cpu_ratio())
        scenes += len(unit["records"])
    return {"blocks": len(labels), "scenes": scenes, "sentinel_set": len(sentinels),
            "eligible_with_future": len(items)}


def semi_blocks(data: Data, match: str) -> list:
    meta = data.windows(match)["meta"]
    return sorted({(int(s), int(f)) for s, f in meta[:, [0, 3]].tolist() if f >= 0})


def semi_unit(data: Data, learned, pool: list, match: str, section: int, family: int, k: int, phase: str) -> dict:
    t0 = time.time()
    w = data.windows(match)
    rows = np.flatnonzero((w["meta"][:, 0] == section) & (w["meta"][:, 3] == family))
    anchors = gk.select_anchors(w["meta"], rows, k,
                                np.random.default_rng(gk.stable_seed("semi-anchor", match, section, family)))
    block = f"{match}|H{section + 1}|{family:02d}"
    records, rejected = [], 0
    for j, row in enumerate(anchors):
        sid = f"semi-{match}-H{section + 1}-{family:02d}-{j}"
        start = rg.semi_synthetic_start(w["hist"][row], w["future"][row], pool,
                                        np.random.default_rng(gk.stable_seed("semi-geometry", sid)), sid)
        if start is None:
            rejected += 1
            continue
        sentinel = gk.stable_seed("sentinel", sid) % 5 == 0
        record = rg.evaluate_scene(start, learned, rg.condition_masks(start.mask, None, sid), sentinel=sentinel)
        record.update({"kind": "semi", "match": match, "block": block, "sentinel_member": bool(sentinel)})
        records.append(sanitize(record))
    return {"phase": phase, "block": block, "records": records, "anchors": len(anchors), "rejected": rejected,
            "candidate_windows": int(len(rows)), "seconds": round(time.time() - t0, 2)}


def interleave(lists: list) -> list:
    out = []
    for i in range(max((len(x) for x in lists), default=0)):
        out.extend(x[i] for x in lists if i < len(x))
    return out


def stage_semi(run: Run, data: Data, learned, protocol: dict, matches: list, k: int, phase: str,
               bounded: bool) -> dict:
    pool = semi_pool(run, data, protocol)
    order = interleave([[(m, s, f) for s, f in semi_blocks(data, m)] for m in matches])
    order = order[:_limit(protocol, f"max_{phase}_blocks")]
    run.log("semi_planned", phase=phase, blocks=len(order), anchors_per_block=k, pool=len(pool))
    durations, scenes, rejected, stopped = [], 0, 0, None
    for i, (m, s, f) in enumerate(order):
        rel = f"{phase}/{m}_H{s + 1}_{f:02d}.json"
        unit = run.read_unit(rel)
        if unit is None:
            expected = 1.5 * float(np.mean(durations)) if durations else 0.0
            try:
                check_heavy(protocol, expected if bounded else 0.0)
            except DeadlineReached as exc:
                if not bounded:
                    raise
                stopped = str(exc)
                run.log("semi_stopped_at_deadline", phase=phase, completed=i, planned=len(order),
                        expected_block_s=round(expected, 1))
                break
            unit = semi_unit(data, learned, pool, m, s, f, k, phase)
            run.write_unit(rel, unit)
            run.log("block_done", phase=phase, block=unit["block"], scenes=len(unit["records"]),
                    rejected=unit["rejected"], seconds=unit["seconds"], progress=f"{i + 1}/{len(order)}",
                    **run.cpu_ratio())
        durations.append(unit["seconds"])
        scenes += len(unit["records"])
        rejected += unit["rejected"]
    completed = len(durations)
    return {"planned_blocks": len(order), "completed_blocks": completed, "scenes": scenes, "rejected": rejected,
            "anchors_per_block": k, "partial": completed < len(order), "stopped": stopped,
            "mean_block_seconds": round(float(np.mean(durations)), 2) if durations else None}


# ------------------------------------------------------ scoring helpers

def truth_table(record: dict, table: str) -> dict:
    return record["sentinel"]["truth_fine"] if table == "fine" else record["truth"][table]


def scene_value(record: dict, policy: str, thresholds: dict, table: str = "nominal", coding: str = "primary"):
    truth = truth_table(record, table)
    if policy == "hindsight_episode":
        return rg.hindsight(truth, coding)[0]
    if policy == "hindsight_draw":
        return rg.hindsight(truth, coding)[1]
    action = rg.policy_action(record, policy, thresholds)
    return None if action is None else rg.table_score(truth, action, coding)


def scene_action(record: dict, policy: str, thresholds: dict):
    if policy.startswith("hindsight"):
        return None
    return rg.policy_action(record, policy, thresholds)


def contrast(records: list, a: str, b: str, thresholds: dict, table: str = "nominal", coding: str = "primary",
             n_boot: int = 10_000) -> dict:
    """Paired 100 x (rate of a - rate of b); positive means b prevents adverse outcomes relative to a."""
    values, matches, blocks = [], [], []
    helps = harms = disagree = changed = 0
    for r in records:
        if table == "fine" and "sentinel" not in r:
            continue
        va, vb = scene_value(r, a, thresholds, table, coding), scene_value(r, b, thresholds, table, coding)
        if va is None or vb is None:
            continue
        d = va - vb
        values.append(d)
        matches.append(r["match"])
        blocks.append(r["block"])
        helps += d > 1e-12
        harms += d < -1e-12
        aa, ab = scene_action(r, a, thresholds), scene_action(r, b, thresholds)
        if aa is not None and ab is not None and aa != ab:
            disagree += 1
            changed += abs(d) > 1e-12
    out = rg.block_bootstrap(values, matches, blocks, n_boot=n_boot)
    out.update({"a": a, "b": b, "table": table, "coding": coding, "n": len(values), "helps": int(helps),
                "harms": int(harms), "action_disagreements": int(disagree),
                "disagreements_changing_outcome": int(changed)})
    return sanitize(out)


def policy_rates(records: list, policies, thresholds: dict, table: str = "nominal", coding: str = "primary") -> dict:
    out = {}
    for p in policies:
        vals = [v for v in (scene_value(r, p, thresholds, table, coding) for r in records) if v is not None]
        out[p] = 100 * float(np.mean(vals)) if vals else math.nan
    return out


def select_comparator(records: list, thresholds: dict):
    if not records:
        return None, {}
    rates = policy_rates(records, rg.COMPARATOR_POOL, thresholds)
    best = min(rg.COMPARATOR_POOL, key=lambda p: (round(rates[p], 9), rg.COMPARATOR_POOL.index(p)))
    return best, rates


def records_of(run: Run, phase: str) -> list:
    out = []
    for rel in run.units(phase + "/"):
        unit = run.read_unit(rel)
        if unit is None:
            raise IntegrityError(f"{rel} failed receipt verification while being read")
        out.extend(unit["records"])
    return out


def headroom(records: list, comparator: str, thresholds: dict) -> dict:
    out = {}
    for ref in ("oracle_path", "hindsight_episode", "hindsight_draw"):
        out[f"{ref}_vs_comparator"] = contrast(records, comparator, ref, thresholds)
        out[f"{ref}_vs_cv"] = contrast(records, "cv_planner", ref, thresholds)
    return out


# ----------------------------------------------------------------- freeze

def stage_freeze(run: Run, protocol: dict) -> dict:
    path = run.dir / "protocol_frozen.json"
    if path.exists():
        frozen = read_json(path)
        if gk.json_digest(frozen) != (run.dir / "protocol_frozen.sha256").read_text().strip():
            raise IntegrityError("frozen protocol changed")
        return {"reused_existing_freeze": True, "frozen_sha256": gk.json_digest(frozen)}
    stages = run.state()["stages"]
    thresholds = stages["fit_truth"]["result"]["ttb_threshold"]
    dev = protocol["roles"]["development"]
    real = records_of(run, "dev_real")
    semi = records_of(run, "dev_semi") if stages.get("dev_semi", {}).get("status") == "done" else []
    comparator, rates = select_comparator(real, thresholds)
    semi_comparator, semi_rates = select_comparator(semi, thresholds)
    real_headroom = headroom(real, comparator, thresholds) if comparator else {}
    registry = [stages[f"registry:{m}"]["result"] for m in dev]
    geometry = {"keeper_contexts_verified": all(r["keeper_contexts_verified"] == r["keeper_contexts"] for r in registry),
                "ball_height_present": all(r["ball_z_finite_fraction"] >= 0.99 for r in registry),
                "eligible_with_future": sum(r["future_ok"] for r in registry)}
    geometry["verified"] = bool(geometry["keeper_contexts_verified"] and geometry["ball_height_present"]
                                and geometry["eligible_with_future"] > 0)
    gain = real_headroom.get("hindsight_episode_vs_comparator", {}).get("estimate_per_100")
    gain = math.nan if gain is None else float(gain)
    queued = bool(geometry["verified"] and math.isfinite(gain) and gain >= 3.0)
    reason = ("queued: geometry verified and M02 hindsight gain >= 3 per 100" if queued else
              "NO_DEMONSTRATED_HEADROOM: " + ("geometry not verified" if not geometry["verified"]
                                              else f"M02 hindsight gain {gain:.2f} < 3 per 100"))
    frozen = sanitize({
        "frozen_utc": utcnow(),
        "registered_protocol_sha256": (run.dir / "protocol_registered.sha256").read_text().strip(),
        "source_sha256": source_hashes(), "model_sha256": protocol["model_sha256"],
        "ttb_threshold": thresholds,
        "real": {"comparator": comparator, "dev_rates_per_100": rates, "dev_episodes": len(real),
                 "geometry": geometry, "hindsight_gain_vs_comparator_per_100": gain,
                 "held_real_queued": queued, "decision": reason,
                 "dev_headroom": {k: {kk: v[kk] for kk in ("estimate_per_100", "ci95_per_100", "n")}
                                  for k, v in real_headroom.items()}},
        "semi": {"comparator": semi_comparator, "dev_rates_per_100": semi_rates, "dev_scenes": len(semi)},
        "held_matches": protocol["roles"]["held"],
        "held_queue": ["parse_held", "registry + factual replay per held match",
                       "held_real (all eligible episodes with future)" if queued else "held_real skipped",
                       f"held_semi: {protocol['k_held']} anchors per family, M04/M06 interleaved, deadline-bounded"],
        "k_held": protocol["k_held"], "evaluation_draws": rg.EVAL_DRAWS, "primary_dt": rg.PRIMARY_DT,
        "gate": protocol["gate"], "support_floor": protocol["support_floor"],
    })
    atomic_json(path, frozen)
    digest = gk.json_digest(read_json(path))
    atomic_write(run.dir / "protocol_frozen.sha256", (digest + "\n").encode())
    run.log("frozen", comparator=comparator, semi_comparator=semi_comparator, held_real_queued=queued,
            hindsight_gain=gain, sha256=digest)
    return {"frozen_sha256": digest, "comparator": comparator, "semi_comparator": semi_comparator,
            "held_real_queued": queued}


def frozen_protocol(run: Run) -> dict:
    frozen = read_json(run.dir / "protocol_frozen.json")
    if gk.json_digest(frozen) != (run.dir / "protocol_frozen.sha256").read_text().strip():
        raise IntegrityError("frozen protocol changed")
    return frozen


# ------------------------------------------------------------------- held

def stage_parse_held(run: Run, protocol: dict) -> dict:
    frozen_protocol(run)
    source = Path(protocol["source_root"])
    files, audit = {}, {}
    for match in protocol["roles"]["held"]:
        t0 = time.time()
        npz = run.private / "cache" / f"{match}.npz"
        sheet_path = run.private / "cache" / f"{match}_sheet.json"
        npz.parent.mkdir(parents=True, exist_ok=True)
        sections = rg.parse_positions(source / "source_data" / match / "positions.xml")
        rg.save_cache(sections, npz)
        meta = sorted((source / "source_metadata").glob(f"*DFL-MAT-{ALIASES[match]}.xml"))
        if len(meta) != 1:
            raise FileNotFoundError(f"expected one match-information file for {match}, found {len(meta)}")
        sheet = rg.parse_team_sheet(meta[0])
        atomic_write(sheet_path, json.dumps(sheet).encode("utf-8"))
        files[npz.name], files[sheet_path.name] = sha256_file(npz), sha256_file(sheet_path)
        audit[match] = rg.data_audit(sections, sheet)
        audit[match]["parse_seconds"] = round(time.time() - t0, 1)
        run.log("held_parsed", match=match, seconds=audit[match]["parse_seconds"])
    return sanitize({"files": files, "audit": audit})


def stage_held_real(run: Run, data: Data, learned, protocol: dict) -> dict:
    frozen = frozen_protocol(run)
    if not frozen["real"]["held_real_queued"]:
        return {"skipped": True, "reason": frozen["real"]["decision"]}
    return {m: run_real(run, data, learned, protocol, m, "held_real") for m in protocol["roles"]["held"]}


def stage_held_semi(run: Run, data: Data, learned, protocol: dict) -> dict:
    frozen = frozen_protocol(run)
    if frozen["semi"]["comparator"] is None:
        return {"skipped": True, "reason": "no development semi-synthetic comparator was frozen"}
    if not run.units("held_semi/") and time.time() > deadline(protocol, "optional_cutoff_utc"):
        return {"skipped": True, "reason": "not started before the optional-stage cutoff"}
    return stage_semi(run, data, learned, protocol, protocol["roles"]["held"], int(protocol["k_held"]),
                      "held_semi", bounded=True)


# --------------------------------------------------------------- analysis

DEFINITE = ("keeper", "chosen_attacker", "other_attacker", "defender", "goal", "ball_exit", "ball_dead")
CONDITIONS = ("clean", "dropout_30", "tail_0p4")


def _q(values, qs=(0.1, 0.5, 0.9)) -> dict:
    v = np.asarray([x for x in values if x is not None and math.isfinite(x)], float)
    if not len(v):
        return {"n": 0}
    return {"n": int(len(v)), "mean": float(v.mean()), **{f"p{int(q * 100)}": float(np.quantile(v, q)) for q in qs}}


def registry_rows(run: Run, match: str) -> list:
    unit = run.read_unit(f"registry/{match}.json")
    return [] if unit is None else unit["episodes"]


def support_row(match: str, role: str, rows: list) -> dict:
    eligible = [r for r in rows if r["status"] == "eligible"]
    statuses = {}
    for r in rows:
        key = r["status"].split(":")[0]
        statuses[key] = statuses.get(key, 0) + 1
    observed = {}
    for r in eligible:
        c = r["factual"]["observed"]["class"]
        observed[c] = observed.get(c, 0) + 1
    return {"match": match, "role": role, "approaches": len(rows), "eligible": len(eligible),
            "eligible_with_future": sum(bool(r["future_ok"]) for r in eligible),
            "missing_future": sum(not r["future_ok"] for r in eligible),
            "eligible_blocks": len({r["label"] for r in eligible}), "statuses": statuses,
            "observed_first_involvement": observed,
            "origin": {o: sum(r["origin"] == o for r in eligible) for o in ("attacking", "defending", "unknown")},
            "actor_gap_s": _q([r["actor_gap_s"] for r in eligible]),
            "actor_observations": _q([r["actor_observations"] for r in eligible]),
            "observed_opponents": _q([r["observed_opponents"] for r in eligible]),
            "intervening_defenders": _q([r["intervening_defenders"] for r in eligible])}


def factual_tables(rows_by_group: dict, dev_rows: list) -> dict:
    """Observed tracking-proximity first involvement vs replay and a dev-selected cutoff baseline."""
    def covered(rows):
        return [r for r in rows if r["status"] == "eligible" and r["future_ok"]
                and r["factual"]["observed"]["class"] in DEFINITE
                and r["factual"]["replay"]["class"] != "not_representable"]

    dev_cov = covered(dev_rows)
    majority = max(DEFINITE, key=lambda c: (sum(r["factual"]["observed"]["class"] == c for r in dev_cov), -DEFINITE.index(c)))
    candidates = {"tti_baseline": lambda r: r["factual"]["tti_baseline"], f"majority:{majority}": lambda r: majority}
    dev_acc = {name: (float(np.mean([fn(r) == r["factual"]["observed"]["class"] for r in dev_cov])) if dev_cov else math.nan)
               for name, fn in candidates.items()}
    chosen = max(candidates, key=lambda n: (dev_acc[n] if math.isfinite(dev_acc[n]) else -1, n == "tti_baseline"))
    out = {"baseline_dev_accuracy": dev_acc, "baseline_selected_on_dev": chosen, "groups": {}}
    for group, rows in rows_by_group.items():
        eligible = [r for r in rows if r["status"] == "eligible"]
        future = [r for r in eligible if r["future_ok"]]
        cov = covered(rows)
        representable = [r for r in future if r["factual"]["replay"]["class"] != "not_representable"]
        confusion, base_conf, timing = {}, {}, []
        for r in cov:
            obs, rep = r["factual"]["observed"]["class"], r["factual"]["replay"]["class"]
            confusion[f"{obs}->{rep}"] = confusion.get(f"{obs}->{rep}", 0) + 1
            b = candidates[chosen](r)
            base_conf[f"{obs}->{b}"] = base_conf.get(f"{obs}->{b}", 0) + 1
            if obs == rep and r["factual"]["observed"]["time"] is not None and r["factual"]["replay"]["time"] is not None:
                timing.append(abs(r["factual"]["replay"]["time"] - r["factual"]["observed"]["time"]))
        disp = [r["factual"]["observed"]["keeper_displacement"] for r in eligible]
        out["groups"][group] = {
            "eligible": len(eligible), "with_future": len(future), "representable": len(representable),
            "covered": len(cov),
            "representable_fraction": len(representable) / len(future) if future else math.nan,
            "coverage_fraction_of_eligible": len(cov) / len(eligible) if eligible else math.nan,
            "replay_agreement": (sum(r["factual"]["observed"]["class"] == r["factual"]["replay"]["class"] for r in cov)
                                 / len(cov)) if cov else math.nan,
            "baseline_agreement": (sum(r["factual"]["observed"]["class"] == candidates[chosen](r) for r in cov)
                                   / len(cov)) if cov else math.nan,
            "replay_confusion": dict(sorted(confusion.items())),
            "baseline_confusion": dict(sorted(base_conf.items())),
            "timing_abs_error_s_on_agreements": _q(timing),
            "observed_ambiguous": sum(r["factual"]["observed"]["class"] == "ambiguous" for r in eligible),
            "observed_unresolved": sum(r["factual"]["observed"]["class"] == "unresolved" for r in eligible),
            "observed_missing_future": sum(r["factual"]["observed"]["class"] == "missing_future" for r in eligible),
            "touch_deflection_evidence": sum(bool(r["factual"]["observed"].get("touch_evidence")) for r in eligible),
            "keeper_next_0p5s_forward_m": _q([d[0] for d in disp]),
            "keeper_next_0p5s_lateral_m": _q([d[1] for d in disp]),
            "keeper_next_0p5s_distance_m": _q([math.hypot(*d) for d in disp]),
        }
    return out


def sentinel_check(records: list, comparator: str, thresholds: dict) -> dict:
    subset = [r for r in records if "sentinel" in r]
    out = {"n": len(subset)}
    for name, (a, b) in {"primary": (comparator, "learned"), "cv_vs_learned": ("cv_planner", "learned"),
                         "comparator_vs_cv": (comparator, "cv_planner")}.items():
        coarse = contrast(subset, a, b, thresholds, "nominal", n_boot=2000)["estimate_per_100"]
        fine = contrast(subset, a, b, thresholds, "fine", n_boot=2000)["estimate_per_100"]
        if coarse is None or fine is None:
            out[name] = {"status": "unresolved", "reason": "empty subset"}
            continue
        drift = fine - coarse
        reversal = coarse * fine < 0
        status = ("unresolved" if len(subset) < 16 else
                  "stable" if abs(drift) <= 0.5 and not reversal else "unstable")
        out[name] = {"dt_primary_per_100": coarse, "dt_half_per_100": fine, "drift_per_100": drift,
                     "reversal": bool(reversal), "status": status}
    for arm in ("cv:primary", "learned:primary"):
        pairs = [(r["sentinel"]["plans_check_dt"].get(arm), r["plans"][arm]["action"]) for r in subset
                 if arm in r["plans"]]
        pairs = [(x, y) for x, y in pairs if x is not None]
        out[f"planner_action_agreement_{arm}"] = {"n": len(pairs),
                                                   "agree_fraction": float(np.mean([x == y for x, y in pairs])) if pairs else None}
    return sanitize(out)


def comparison(records: list, comparator: str, thresholds: dict) -> dict:
    if not records or comparator is None:
        return {"n_scenes": len(records), "available": False}
    policies = tuple(rg.COMPARATOR_POOL) + ("learned", "oracle_path", "hindsight_episode", "hindsight_draw")
    res = {"available": True, "n_scenes": len(records), "comparator": comparator,
           "matches": sorted({r["match"] for r in records}),
           "blocks": {m: len({r["block"] for r in records if r["match"] == m}) for m in sorted({r["match"] for r in records})},
           "rates_per_100": {"nominal": policy_rates(records, policies, thresholds),
                             "stress": policy_rates(records, policies, thresholds, "stress"),
                             "pessimistic": policy_rates(records, policies, thresholds, coding="pessimistic")},
           "primary": contrast(records, comparator, "learned", thresholds),
           "learning_attribution_cv_minus_learned": contrast(records, "cv_planner", "learned", thresholds),
           "comparator_minus_cv": contrast(records, comparator, "cv_planner", thresholds),
           "stress_primary": contrast(records, comparator, "learned", thresholds, "stress"),
           "stress_cv_minus_learned": contrast(records, "cv_planner", "learned", thresholds, "stress"),
           "pessimistic_primary": contrast(records, comparator, "learned", thresholds, coding="pessimistic"),
           "pessimistic_cv_minus_learned": contrast(records, "cv_planner", "learned", thresholds, coding="pessimistic"),
           "headroom": headroom(records, comparator, thresholds),
           "conditions": {c: {"comparator_minus_learned": contrast(records, comparator, f"learned:{c}", thresholds),
                              "cv_minus_learned": contrast(records, f"cv:{c}", f"learned:{c}", thresholds)}
                          for c in CONDITIONS},
           "sentinel": sentinel_check(records, comparator, thresholds)}
    kinds = {}
    for policy in (comparator, "cv_planner", "learned"):
        counts = {}
        for r in records:
            a = rg.policy_action(r, policy, thresholds)
            for kind, _ in r["truth"]["nominal"][a]:
                counts[kind] = counts.get(kind, 0) + 1
        kinds[policy] = dict(sorted(counts.items()))
    res["outcome_kinds_nominal"] = kinds
    res["actions"] = {p: {a: sum(rg.policy_action(r, p, thresholds) == a for r in records) for a in rg.MENU}
                      for p in (comparator, "cv_planner", "learned", "oracle_path")}
    res["cv_learned_same_action_fraction"] = float(np.mean([r["plans"]["cv:primary"]["action"]
                                                            == r["plans"]["learned:primary"]["action"] for r in records]))
    res["ade_m"] = {k: _q([r["ade"].get(k) for r in records])
                    for k in sorted({k for r in records for k in r["ade"]})}
    res["learned_fallbacks"] = {c: sum(bool(r["plans"].get(f"learned:{c}", {}).get("fallback")) for r in records)
                                for c in ("primary",) + CONDITIONS}
    res["intercept_fallbacks"] = sum(bool(r["menu"]["intercept_fallback"]) for r in records)
    res["infeasible_actions"] = sum(len(r["menu"]["infeasible"]) for r in records)
    overall = res["primary"]["estimate_per_100"]
    res["match_reversals"] = [m for m, v in res["primary"]["per_match"].items()
                              if overall is not None and v["estimate_per_100"] * overall < 0]
    res["seconds_per_scene"] = _q([r["seconds"]["total"] for r in records])
    return sanitize(res)


def gate(res: dict, support: dict = None) -> dict:
    if not res.get("available"):
        return {"verdict": "NOT_RUN"}
    p, s = res["primary"], res["stress_primary"]
    numerics = res["sentinel"]["primary"]["status"]
    attribution = res["learning_attribution_cv_minus_learned"]
    out = {"point_per_100": p["estimate_per_100"], "ci95_per_100": p["ci95_per_100"],
           "stress_ci95_per_100": s["ci95_per_100"], "numerics": numerics,
           "learning_attributed": bool(attribution["ci95_per_100"][0] is not None and attribution["ci95_per_100"][0] > 0)}
    bounds = [p["estimate_per_100"], *p["ci95_per_100"], s["ci95_per_100"][0]]
    if support is not None and not support["met"]:
        out["verdict"] = "INSUFFICIENT_SUPPORT"
    elif any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in bounds):
        out["verdict"] = "INCONCLUSIVE"
        out["reason"] = "no finite paired estimate"
    elif (p["estimate_per_100"] >= 3 and p["ci95_per_100"][0] > 0 and s["ci95_per_100"][0] > -3
          and numerics == "stable"):
        out["verdict"] = "ADVANCE"
    elif p["ci95_per_100"][1] < 0:
        out["verdict"] = "BASELINE_WIN"
    else:
        out["verdict"] = "INCONCLUSIVE"
    return out


def support_floor(records: list, protocol: dict) -> dict:
    floor = protocol["support_floor"]
    per = {m: {"episodes": sum(r["match"] == m for r in records),
               "blocks": len({r["block"] for r in records if r["match"] == m})} for m in protocol["roles"]["held"]}
    met = (sum(v["episodes"] for v in per.values()) >= floor["total"]
           and all(v["episodes"] >= floor["per_held_match"] and v["blocks"] >= floor["blocks_per_held_match"]
                   for v in per.values()))
    return {"floor": floor, "per_match": per, "met": bool(met)}


# ---------------------------------------------------------------- reports

CONTRAST_KEYS = ("primary", "learning_attribution_cv_minus_learned", "comparator_minus_cv", "stress_primary",
                 "stress_cv_minus_learned", "pessimistic_primary", "pessimistic_cv_minus_learned")


def write_csv(path: Path, rows: list, fields: list) -> None:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fields, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: (json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v) for k, v in row.items()})
    atomic_write(path, buf.getvalue().encode("utf-8"))


def contrast_rows(population: str, res: dict) -> list:
    if not res.get("available"):
        return []
    items = [(k, res[k]) for k in CONTRAST_KEYS]
    items += [(f"headroom:{k}", v) for k, v in res["headroom"].items()]
    items += [(f"condition:{c}:{k}", v) for c, d in res["conditions"].items() for k, v in d.items()]
    rows = []
    for name, c in items:
        ci = c.get("ci95_per_100") or [None, None]
        rows.append({"population": population, "contrast": name, "a": c["a"], "b": c["b"], "table": c["table"],
                     "coding": c["coding"], "n": c["n"], "estimate_per_100": c.get("estimate_per_100"),
                     "ci95_low": ci[0], "ci95_high": ci[1], "helps": c["helps"], "harms": c["harms"],
                     "action_disagreements": c["action_disagreements"],
                     "disagreements_changing_outcome": c["disagreements_changing_outcome"],
                     "per_match": {m: v["estimate_per_100"] for m, v in c.get("per_match", {}).items()}})
    return rows


def _fmt(c: dict) -> str:
    if not c or c.get("estimate_per_100") is None:
        return "n/a"
    lo, hi = c["ci95_per_100"]
    return f"{c['estimate_per_100']:+.2f} [{lo:+.2f}, {hi:+.2f}] (n={c['n']})"


def next_decision(real_verdict: str, semi: dict) -> str:
    if real_verdict == "ADVANCE":
        return ("Plan an independent validation of the frozen adviser on unseen matches before any coaching claim; "
                "the gain is simulated, not observed.")
    if real_verdict == "NO_DEMONSTRATED_HEADROOM":
        return ("Stop forecast-model work for this keeper first-move decision: even outcome-aware choices do not clear "
                "3/100 on real development geometry. Next, expand verified real opportunities or change the decision "
                "being advised before spending on forecasters.")
    if real_verdict == "INSUFFICIENT_SUPPORT":
        return ("Obtain more matches with verified keeper identities so the held real cohort reaches the registered "
                "floor; until then treat all policy contrasts as descriptive.")
    if real_verdict == "BASELINE_WIN":
        return "Keep the frozen simple comparator; the learned adviser is worse on held real geometry."
    return ("Keep the simple comparator as the default; collect more real opportunities before another policy test, "
            "because the held comparison could not separate the adviser from it.")


def report_md(summary: dict) -> str:
    s = summary
    L = [f"# Goalkeeper adviser v2 (real tracking geometry) - one-page report", "",
         f"Run `{s['run']}` | generated {s['generated_utc']} | coordinator stages: "
         + ", ".join(f"{k}={v}" for k, v in s["stage_status"].items()), ""]
    L += ["## 1. Real goalkeeper opportunities (measured from tracking prefixes)", "",
          "| match | role | approaches | eligible | with 4 s future | missing future | blocks |", "|---|---|---|---|---|---|---|"]
    for r in s["support"]:
        L.append(f"| {r['match']} | {r['role']} | {r['approaches']} | {r['eligible']} | {r['eligible_with_future']} | "
                 f"{r['missing_future']} | {r['eligible_blocks']} |")
    L += ["", f"Verified eligible opportunities: {s['opportunities']}", ""]
    L += ["## 2. Did the simulator reproduce observed plays? (factual replay, observed keeper first 0.5 s)", ""]
    f = s.get("factual") or {}
    for g, v in (f.get("groups") or {}).items():
        t = v["timing_abs_error_s_on_agreements"]
        L.append(f"- {g}: covered {v['covered']}/{v['eligible']} eligible; replay agreement "
                 f"{v['replay_agreement'] if v['replay_agreement'] is None else round(v['replay_agreement'], 3)}; "
                 f"dev-selected baseline ({f['baseline_selected_on_dev']}) agreement "
                 f"{v['baseline_agreement'] if v['baseline_agreement'] is None else round(v['baseline_agreement'], 3)}; "
                 f"median timing error on agreements {t.get('p50', 'n/a')} s (n={t['n']}).")
    L += ["", "## 3. Development headroom (M02, simulated; frozen before held access)", ""]
    fr = s.get("frozen") or {}
    if fr:
        L.append(f"Frozen real comparator: `{fr['real']['comparator']}`; semi-synthetic comparator: `{fr['semi']['comparator']}`.")
        for k, v in fr["real"]["dev_headroom"].items():
            L.append(f"- {k}: {_fmt(dict(v, n=v.get('n')))}")
        L.append(f"- Held real queue decision: {fr['real']['decision']}")
    L += ["", "## 4. Simulated comparisons (adverse outcomes prevented per 100; positive favours the learned adviser)", ""]
    for pop in ("dev_real", "held_real", "dev_semi", "held_semi"):
        res = s["populations"].get(pop, {})
        if not res.get("available"):
            L.append(f"- {pop}: not run ({s['verdicts'].get(pop, {}).get('verdict', 'n/a')})")
            continue
        L.append(f"- {pop} (comparator `{res['comparator']}`, {res['n_scenes']} scenes): primary {_fmt(res['primary'])}; "
                 f"CV-learned {_fmt(res['learning_attribution_cv_minus_learned'])}; stress {_fmt(res['stress_primary'])}; "
                 f"pessimistic {_fmt(res['pessimistic_primary'])}; numerics {res['sentinel']['primary'].get('status')}; "
                 f"verdict {s['verdicts'].get(pop, {}).get('verdict')}.")
    L += ["", "## 5. Verdicts", "",
          f"- Real geometry: **{s['verdicts']['real']['verdict']}**",
          f"- Semi-synthetic (reported separately): **{s['verdicts']['held_semi'].get('verdict')}**",
          f"- Learning over CV (same planner): {s['learning_over_cv']}", "",
          "## 6. Measured versus simulated", "",
          "Measured: episode registry, keeper identities/ends, observed first involvement (tracking-proximity proxy, not "
          "provider events), keeper 0.5 s displacement, forecast ADE. Simulated: every policy outcome, factual replay "
          "classes, oracle and hindsight references. Ball/keeper state is idealized full state; keeper visibility is a "
          "synthetic proxy; semi-synthetic scenes use fit-only geometry with real attacker histories.", "",
          f"## 7. Next roadmap decision", "", s["next_decision"], ""]
    return "\n".join(L)


def stage_analysis(run: Run, protocol: dict) -> dict:
    stages = run.state()["stages"]
    roles = protocol["roles"]
    run.results.mkdir(parents=True, exist_ok=True)
    frozen = frozen_protocol(run) if (run.dir / "protocol_frozen.json").exists() else None
    thresholds = stages.get("fit_truth", {}).get("result", {}).get("ttb_threshold")
    support, groups = [], {}
    for role in ("fit", "development", "held"):
        for m in roles[role]:
            rows = registry_rows(run, m)
            if rows:
                support.append(support_row(m, role, rows))
                groups.setdefault(role, []).extend(rows)
    factual = factual_tables(groups, groups["development"]) if groups.get("development") else None
    populations, verdicts = {}, {}
    if thresholds is not None:
        dev_cmp = frozen["real"]["comparator"] if frozen else select_comparator(records_of(run, "dev_real"), thresholds)[0]
        semi_cmp = frozen["semi"]["comparator"] if frozen else select_comparator(records_of(run, "dev_semi"), thresholds)[0]
        for pop, cmp_ in (("dev_real", dev_cmp), ("held_real", dev_cmp), ("dev_semi", semi_cmp), ("held_semi", semi_cmp)):
            populations[pop] = comparison(records_of(run, pop), cmp_, thresholds)
    held_real = populations.get("held_real", {"available": False})
    if frozen is None:
        verdicts["real"] = {"verdict": "NOT_FROZEN"}
    elif not frozen["real"]["held_real_queued"]:
        verdicts["real"] = {"verdict": "NO_DEMONSTRATED_HEADROOM", "reason": frozen["real"]["decision"]}
    else:
        floor = support_floor(records_of(run, "held_real"), protocol)
        verdicts["real"] = dict(gate(held_real, floor), support=floor)
    for pop in ("dev_real", "dev_semi", "held_semi"):
        verdicts[pop] = gate(populations.get(pop, {"available": False}))
    verdicts["held_real"] = verdicts["real"]
    learning = {pop: (res["learning_attribution_cv_minus_learned"]["estimate_per_100"],
                      res["learning_attribution_cv_minus_learned"]["ci95_per_100"])
                for pop, res in populations.items() if res.get("available")}
    timing = []
    for phase in ("fit_truth", "dev_real", "dev_semi", "held_real", "held_semi"):
        units = [run.read_unit(rel) for rel in run.units(phase + "/")]
        units = [u for u in units if u is not None]
        scenes = sum(len(u.get("records", u.get("rows", []))) for u in units)
        seconds = sum(float(u.get("seconds", 0.0)) for u in units)
        timing.append({"phase": phase, "units": len(units), "scenes": scenes, "seconds": round(seconds, 1),
                       "seconds_per_scene": round(seconds / scenes, 2) if scenes else None})
    summary = sanitize({
        "run": run.dir.name, "generated_utc": utcnow(),
        "stage_status": {k: v.get("status") for k, v in stages.items() if k != "analysis"},
        "stage_results": {k: v.get("result") for k, v in stages.items()
                          if k in ("env", "fit_truth", "dev_real", "dev_semi", "freeze", "held_real", "held_semi")},
        "support": support,
        "opportunities": {"fit_dev_eligible": sum(r["eligible"] for r in support if r["role"] != "held"),
                          "fit_dev_with_future": sum(r["eligible_with_future"] for r in support if r["role"] != "held"),
                          "held_eligible": sum(r["eligible"] for r in support if r["role"] == "held"),
                          "held_with_future": sum(r["eligible_with_future"] for r in support if r["role"] == "held")},
        "factual": factual, "frozen": frozen, "populations": populations, "verdicts": verdicts,
        "learning_over_cv": learning, "timing": timing,
        "held_audit": {m: {"sections": {s: {k: v for k, v in sec.items() if k != "keepers"}
                                        for s, sec in a.get("sections", {}).items()}}
                       for m, a in stages.get("parse_held", {}).get("result", {}).get("audit", {}).items()},
    })
    summary["next_decision"] = next_decision(verdicts["real"]["verdict"], verdicts["held_semi"])
    atomic_json(run.results / "summary.json", summary)
    write_csv(run.results / "support_table.csv", support,
              ["match", "role", "approaches", "eligible", "eligible_with_future", "missing_future", "eligible_blocks",
               "statuses", "observed_first_involvement", "origin", "actor_gap_s", "observed_opponents"])
    rows = []
    for g, v in ((factual or {}).get("groups") or {}).items():
        for kind in ("replay_confusion", "baseline_confusion"):
            for key, count in v[kind].items():
                obs, pred = key.split("->")
                rows.append({"group": g, "predictor": kind.split("_")[0], "observed": obs, "predicted": pred, "count": count})
    write_csv(run.results / "factual_replay_confusion.csv", rows, ["group", "predictor", "observed", "predicted", "count"])
    paired = [row for pop, res in populations.items() for row in contrast_rows(pop, res)]
    write_csv(run.results / "paired_results.csv", paired,
              ["population", "contrast", "a", "b", "table", "coding", "n", "estimate_per_100", "ci95_low", "ci95_high",
               "helps", "harms", "action_disagreements", "disagreements_changing_outcome", "per_match"])
    write_csv(run.results / "timing.csv", timing, ["phase", "units", "scenes", "seconds", "seconds_per_scene"])
    atomic_write(run.results / "report.md", report_md(summary).encode("utf-8"))
    zip_info = package(run, protocol)
    return {"real_verdict": verdicts["real"]["verdict"], "semi_verdict": verdicts["held_semi"].get("verdict"), **zip_info}


# -------------------------------------------------------------- packaging

TEST_FILES = ("tests/test_goalkeeper_real_geometry.py", "tests/test_goalkeeper_v2_coordinator.py",
              "tests/test_goalkeeper_tracking_pilot.py", "tests/test_goalkeeper_pilot_coordinator.py",
              "tests/test_synthetic_goalkeeper_pilot.py", "tests/test_goalkeeper_counterfactual.py")
DENY_PARTS = {"private", "cache", "models", "quarantine", ".venv", ".git", "__pycache__"}
DENY_SUFFIXES = {".pt", ".npz", ".npy", ".pkl", ".parquet", ".xml", ".zip", ".gz", ".jsonl", ".lock"}
MAX_MEMBER_BYTES = 5 * 2 ** 20


def package(run: Run, protocol: dict) -> dict:
    members = []
    for name in ("protocol_registered.json", "protocol_registered.sha256", "protocol_frozen.json",
                 "protocol_frozen.sha256"):
        if (run.dir / name).exists():
            members.append((f"run/{name}", run.dir / name))
    members += [(f"results/{p.name}", p) for p in sorted(run.results.glob("*")) if p.is_file()]
    members += [(f"source/{rel}", REPO / rel) for rel in SOURCE_FILES + TEST_FILES if (REPO / rel).exists()]
    extra = protocol.get("handover_inputs")
    if extra and Path(extra).exists():
        members += [(f"handover_inputs/{p.relative_to(extra).as_posix()}", p)
                    for p in sorted(Path(extra).rglob("*")) if p.is_file()]
    kept, refused = [], []
    for arc, path in members:
        parts = {part.lower() for part in Path(arc).parts}
        if parts & DENY_PARTS or path.suffix.lower() in DENY_SUFFIXES or path.stat().st_size > MAX_MEMBER_BYTES:
            refused.append(arc)
        else:
            kept.append((arc, path))
    blobs = {arc: path.read_bytes() for arc, path in kept}
    manifest = {"run": run.dir.name, "created_utc": utcnow(), "refused": refused,
                "files": {arc: {"sha256": sha256_bytes(b), "bytes": len(b)} for arc, b in blobs.items()}}
    out_dir = run.dir / "handover"
    out_dir.mkdir(exist_ok=True)
    zip_path = out_dir / f"gk_v2_handover_{run.dir.name}.zip"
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
    if heavy and time.time() > deadline(protocol, "heavy_stop_utc"):
        stages[name] = {"status": "deadline", "reason": "heavy-compute stop passed before start", "utc": utcnow()}
        run.save_state()
        run.log("stage_deadline", stage=name)
        return "deadline"
    run.log("stage_start", stage=name)
    t0 = time.time()
    try:
        result = fn()
    except DeadlineReached as exc:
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
    stages[name] = {"status": "done", "result": sanitize(result), "seconds": round(time.time() - t0, 1),
                    "completed_utc": utcnow()}
    run.save_state()
    run.log("stage_done", stage=name, seconds=stages[name]["seconds"])
    return "done"


def execute(run: Run, protocol: dict) -> int:
    data = Data(run, protocol)
    box = {}

    def learned():
        if "model" not in box:
            box["model"] = load_learned(protocol)
        return box["model"]

    roles = protocol["roles"]
    fit, dev, held = roles["fit"], roles["development"], roles["held"]

    def stage(name, deps, fn, heavy=True):
        return run_stage(run, protocol, name, deps, fn, heavy)

    stage("env", [], lambda: stage_env(run, protocol), heavy=False)
    stage("inputs", [], lambda: stage_inputs(run, protocol), heavy=False)
    for m in fit + dev:
        stage(f"registry:{m}", ["inputs"], lambda m=m: registry_match(run, data, m), heavy=False)
    stage("fit_truth", [f"registry:{m}" for m in fit], lambda: stage_fit_truth(run, data, protocol))
    stage("dev_real", ["inputs"] + [f"registry:{m}" for m in dev],
          lambda: {m: run_real(run, data, learned(), protocol, m, "dev_real") for m in dev})
    stage("dev_semi", ["fit_truth"],
          lambda: stage_semi(run, data, learned(), protocol, dev, int(protocol["k_dev"]), "dev_semi", bounded=False))
    stage("freeze", ["fit_truth", "dev_real"], lambda: stage_freeze(run, protocol), heavy=False)
    stage("parse_held", ["freeze"], lambda: stage_parse_held(run, protocol), heavy=False)
    for m in held:
        stage(f"registry:{m}", ["parse_held"], lambda m=m: registry_match(run, data, m), heavy=False)
    stage("held_real", ["freeze"] + [f"registry:{m}" for m in held],
          lambda: stage_held_real(run, data, learned(), protocol))
    stage("held_semi", ["freeze", "parse_held"], lambda: stage_held_semi(run, data, learned(), protocol))
    stages = run.state()["stages"]
    stages.pop("analysis", None)
    run_stage(run, protocol, "analysis", [], lambda: stage_analysis(run, protocol), heavy=False)
    statuses = {k: v.get("status") for k, v in stages.items()}
    expected = (["env", "inputs", "fit_truth", "dev_real", "dev_semi", "freeze", "parse_held", "held_real",
                 "held_semi", "analysis"] + [f"registry:{m}" for m in fit + dev + held])
    if any(s == "failed" for s in statuses.values()):
        return 1
    partial = stages.get("held_semi", {}).get("result", {}).get("partial")
    if partial or any(statuses.get(k) != "done" for k in expected):
        return 2
    return 0


def status(run_dir: Path) -> dict:
    import psutil
    run = Run(run_dir)
    out = {"run_dir": str(run_dir), "utc": utcnow()}
    owner = None
    if run.owner_path.exists():
        try:
            owner = read_json(run.owner_path)
        except (OSError, json.JSONDecodeError):
            owner = "unreadable"
    alive = False
    if isinstance(owner, dict) and not owner.get("released_utc"):
        try:
            proc = psutil.Process(int(owner["pid"]))
            alive = proc.is_running() and abs(proc.create_time() - float(owner["create_time"])) < 1.0
        except (psutil.NoSuchProcess, psutil.AccessDenied, KeyError, ValueError):
            alive = False
    exit_status = read_json(run.dir / "exit_status.json") if (run.dir / "exit_status.json").exists() else None
    if alive:
        state = "RUNNING"
    elif exit_status and isinstance(owner, dict) and exit_status.get("utc", "") >= owner.get("acquired_utc", ""):
        state = f"EXITED({exit_status['exit_code']})"
    elif owner is None:
        state = "NOT_STARTED"
    else:
        state = "INTERRUPTED (resume with the run command)"
    out.update({"state": state, "owner": owner, "exit_status": exit_status})
    try:
        st = read_json(run.state_path) if run.state_path.exists() else {"stages": {}, "receipts": {}}
        out["stages"] = {k: v.get("status") for k, v in st["stages"].items()}
        counts = {}
        for rel in st["receipts"]:
            counts[rel.split("/")[0]] = counts.get(rel.split("/")[0], 0) + 1
        out["checkpoints"] = counts
    except (OSError, json.JSONDecodeError) as exc:
        out["state_error"] = repr(exc)
    if run.log_path.exists():
        with open(run.log_path, "rb") as handle:
            handle.seek(max(0, run.log_path.stat().st_size - 4000))
            tail = handle.read().decode("utf-8", "replace").strip().splitlines()[-3:]
        out["last_log"] = tail
    protocol_path = run.dir / "protocol_registered.json"
    if protocol_path.exists():
        out["deadlines"] = read_json(protocol_path).get("deadlines")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--init", action="store_true")
    ap.add_argument("--config")
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args(argv)
    run_dir = Path(args.run_dir).resolve()
    if args.status:
        print(json.dumps(status(run_dir), indent=1, default=str))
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
        _apply_runtime_limits()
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
