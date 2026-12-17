"""Matched release-frame comparisons with the parent study's frozen probe recipes."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import ctypes
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

sys.dont_write_bytecode = True
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent / "ego_pose_pass_ssl_20261203T051528Z"
PRIVATE = ROOT / "private" / "downstream"
sys.path.insert(0, str(PARENT))

import joblib
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from src import downstream_pipeline as dp
from src.skillcorner_io import load_or_build_match_cache, load_pass_events, sha256_file
from src.ssl_models import CausalBeliefSSLNet, extract_ssl_forecast_features

PROTOCOL = json.loads((ROOT / "protocol.json").read_text())
FIT = PROTOCOL["downstream_probe_fit"]
DEV = PROTOCOL["development"]
TEST = PROTOCOL["evaluation"]
TRUE_POSE = PROTOCOL["pose_evaluation_only"]
MOVEMENT = "movement_causal"
MEASURED = "head_causal_3d"
CANDIDATES = ["head", "torso", "head_wide"]
ARMS = ("cv_physics_hgb", "hybrid_ssl_rel_hgb")
HISTORIC = json.loads((PARENT / "results" / "freeze_manifest.json").read_text())


@contextmanager
def atomic_file(path):
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("wb") as stream:
        yield stream
    os.replace(temp, path)


def write_json(path, obj):
    with atomic_file(path) as stream:
        stream.write((json.dumps(obj, indent=2, allow_nan=False) + "\n").encode())


def models_for(mid):
    folder = PARENT / "private" / "checkpoints" / "ssl"
    prefix = f"fold{FIT.index(mid)}_{mid}" if mid in FIT else "full"
    models = []
    for seed in (11, 29, 47):
        name = f"ssl_relational_lane_s{seed}"
        ckpt = folder / f"{prefix}_{name}.pt"
        expected = json.loads(ckpt.with_suffix(".json").read_text())["sha256"]
        if prefix == "full" and expected != HISTORIC["full_ssl_checkpoint_sha256"][name]:
            raise ValueError(f"Historical freeze mismatch for {ckpt.name}")
        if sha256_file(ckpt) != expected:
            raise ValueError(f"Corrupt historical checkpoint {ckpt.name}")
        model = CausalBeliefSSLNet()
        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        models.append(model.eval())
    return models


def read_match(mid, modes):
    # A missing cache must not trigger a write in the original workspace.
    cached = PARENT / "private" / "cache"
    if not (cached / "matches" / f"{mid}.npz").is_file():
        raise FileNotFoundError(f"Missing read-only tracking cache for {mid}")
    meta, periods = load_or_build_match_cache(mid)
    if MEASURED in modes:
        with np.load(cached / "pose" / f"{mid}_pose.npz", allow_pickle=False) as archive:
            for k, period in periods.items():
                period.head_az_10hz = archive[f"p{k}_head_az_10hz"]
                period.torso_az_10hz = archive[f"p{k}_torso_az_10hz"]
    events, _ = load_pass_events(mid, meta, periods)
    return meta, periods, events


def extract(meta, periods, events, mode, predictions, models, include_options):
    """Keep parent-study feature and target rules and attach identities to each option."""
    from snapshot import snapshot

    available_options = {}
    event_by_cutoff = {}
    work_events = []
    for event in events:
        key = (event["period"], event["passer_idx"], event["fi"])
        event_by_cutoff.setdefault(key, []).append(event)
        work_events.append(event if include_options else {**event, "candidate_options": []})

    def provide_snapshot(meta, pt, actor_idx, fi, mode):
        pred = predictions.get(pt.period)
        snap = snapshot(meta, pt, actor_idx, fi, mode, prediction=pred)
        if include_options and mode != "privileged_full" and fi + 8 < pt.n_frames:
            for event in event_by_cutoff[(pt.period, actor_idx, fi)]:
                available_options[event["event_id"]] = tuple(
                    str(candidate["option_event_id"]) for candidate in event["candidate_options"]
                    if snap["known_now"][candidate["player_idx"]]
                    and np.isfinite(pt.xy[candidate["player_idx"], fi + 8]).all()
                )
        return snap

    # One sequential worker. The upstream extractor has no snapshot callback argument.
    with patch.object(dp, "build_causal_memory_snapshot", provide_snapshot):
        data = dp.extract_pass_rows_for_match(meta, periods, work_events, mode=mode)

    groups = data["option_groups"]
    n_pass = len(data["y"])
    parent_idx = np.concatenate([np.arange(n_pass)] + [
        np.full(len(g["safe"]), g["row_idx"], dtype=int) for g in groups
    ])
    def join(pass_key, opt_key):
        return np.concatenate([data[pass_key]] + [g[opt_key] for g in groups])

    xcv = join("x_cv", "x_cv")
    query = join("query", "queries")
    tpos = join("targ_pos", "tpos")
    tvel = join("targ_vel", "tvel")
    chunks = []
    for start in range(0, len(parent_idx), 512):
        window = slice(start, start + 512)
        rows = parent_idx[window]
        args = (data["seq"][rows], query[window], data["ego_pos"][rows], tpos[window],
                tvel[window], data["opp_cv04"][rows], data["opp_cv10"][rows], data["opp_valid"][rows])
        chunks.append(np.mean([extract_ssl_forecast_features(m, *args, include_relational_head=True)
                               for m in models], axis=0))

    menus = []
    for g in groups:
        i = g["row_idx"]
        event_id = data["event_ids"][i]
        ids = available_options[event_id]
        if len(ids) != len(g["safe"]):
            raise ValueError(f"Candidate identity mismatch for event {event_id}")
        menus.append((i, ids, g["safe"]))
    return {"cv": xcv, "ssl": np.concatenate(chunks), "menus": menus,
            "event": np.asarray(data["event_ids"]).astype(str), "y": data["y"], "blocks": data["blocks"],
            "pose": data["has_head_pose"], "mid": meta.match_id}


def features(mid, modes, limit=None):
    from scan_prior import load_model, predict_period
    cache = {mode: PRIVATE / f"{mid}_{mode}.joblib" for mode in modes}
    todo = [mode for mode in modes if not cache[mode].is_file() or limit]
    if todo:
        meta, periods, events = read_match(mid, modes)
        models = models_for(mid)
        pred = {}
        if any(m in CANDIDATES for m in todo):
            learned = load_model()
            pred = {p: predict_period(learned, meta, pt) for p, pt in periods.items()}
        for mode in todo:
            print(f"Extract {mid} {mode}" + (f" pilot={limit}" if limit else ""), flush=True)
            rows = extract(meta, periods, events[:limit], mode, pred, models, include_options=mid not in FIT or bool(limit))
            if limit:
                return rows
            with atomic_file(cache[mode]) as stream:
                joblib.dump(rows, stream)
    return {mode: joblib.load(path) for mode, path in cache.items()}


def arm_features(data, arm):
    if arm == ARMS[0]:
        return data["cv"]
    return np.column_stack((data["cv"], data["ssl"]))


def freeze_probes(fit):
    probes = {}
    selected = HISTORIC["selected_probes_and_temperatures"]
    for arm in ARMS:
        recipe = selected[arm] if arm == ARMS[0] else selected[arm]["ensemble_3seed"]
        clf = HistGradientBoostingClassifier(random_state=20261203, **recipe["selected_hgb"])
        clf.fit(np.concatenate([arm_features(d, arm)[:len(d["y"])] for d in fit]),
                np.concatenate([d["y"] for d in fit]))
        probes[arm] = clf, recipe["temperature"]
    path = PRIVATE / "probes.joblib"
    with atomic_file(path) as stream:
        joblib.dump(probes, stream)
    return probes


def score(data, probes):
    n = len(data["y"])
    result = {"mid": data["mid"], "event": data["event"], "blocks": data["blocks"],
              "y": data["y"], "pose": data["pose"], "menus": {}}
    for arm, (clf, temp) in probes.items():
        risks = dp.apply_temperature(clf.predict_proba(arm_features(data, arm))[:, 1], temp)
        result[arm] = risks[:n]
        menu = {}
        start = n
        for i, ids, safe in data["menus"]:
            risks_group = risks[start:start + len(ids)]
            menu[i] = (ids, tuple(safe.tolist()), int(safe[np.argmin(risks_group)]))
            start += len(ids)
        if start != len(risks):
            raise ValueError("Incomplete option groups")
        result["menus"][arm] = menu
    return result


def summarize(records):
    y = np.concatenate([row["y"] for row in records])
    return {arm: dp.evaluate_predictions(y, np.concatenate([row[arm] for row in records])) for arm in ARMS}


def group_indices(blocks):
    _, inverse = np.unique(blocks, return_inverse=True)
    return [np.flatnonzero(inverse == i) for i in range(1 + inverse.max())]


def samples(blocks, mids, repetitions=2000):
    # Keep each match represented in every replicate and whole minutes paired between arms.
    partitions = []
    for mid in np.unique(mids):
        indices = np.flatnonzero(mids == mid)
        partitions.append([indices[g] for g in group_indices(blocks[indices])])
    rng = np.random.default_rng(20261208)
    for _ in range(repetitions):
        yield np.concatenate([g[i] for g in partitions for i in rng.integers(len(g), size=len(g))])


def matched_summary(movement, alternate, restrict=None, bootstrap=True):
    pooled = {"blocks": [], "mids": [], "y": []}
    vals = {arm: {"base": [], "alt": [], "base_hit": [], "alt_hit": [], "blocks": [], "mids": []} for arm in ARMS}
    all_native = np.zeros(2, dtype=int)
    for a, b in zip(movement, alternate, strict=True):
        if a["mid"] != b["mid"] or not np.array_equal(a["event"], b["event"]) or not np.array_equal(a["y"], b["y"]):
            raise ValueError("Pass identity mismatch between comparison methods")
        take = np.ones(len(a["y"]), dtype=bool) if restrict is None else restrict[a["mid"]]
        pooled["blocks"].extend(a["blocks"][take])
        pooled["y"].extend(a["y"][take])
        pooled["mids"].extend([a["mid"]] * int(take.sum()))
        for arm in ARMS:
            v = vals[arm]
            v["base"].extend(a[arm][take])
            v["alt"].extend(b[arm][take])
            am, bm = a["menus"][arm], b["menus"][arm]
            if arm == ARMS[0]:
                all_native += [sum(take[i] for i in am), sum(take[i] for i in bm)]
            for i in sorted(am.keys() & bm.keys()):
                if not take[i] or am[i][:2] != bm[i][:2]:
                    continue
                v["base_hit"].append(am[i][2])
                v["alt_hit"].append(bm[i][2])
                v["blocks"].append(a["blocks"][i])
                v["mids"].append(a["mid"])
    y, blocks, mids = (np.asarray(pooled[k]) for k in ("y", "blocks", "mids"))
    rows = {}
    for arm in ARMS:
        v = {k: np.asarray(x) for k, x in vals[arm].items()}
        pa, pb = v["base"], v["alt"]
        base, alt = dp.evaluate_predictions(y, pa), dp.evaluate_predictions(y, pb)
        out = {"movement": base, "alternative": alt,
               "paired_delta": {k: alt[k] - base[k] for k in ("ap", "brier", "nll")}}
        opts = {"matched": len(v["base_hit"]), "movement_eligible": int(all_native[0]),
                "alternative_eligible": int(all_native[1])}
        if len(v["base_hit"]):
            opts.update(movement=float(np.mean(v["base_hit"])), alternative=float(np.mean(v["alt_hit"])),
                        delta=float(np.mean(v["alt_hit"] - v["base_hit"])))
        out["open_lane_top1"] = opts
        if bootstrap:
            brier = (y - pb) ** 2 - (y - pa) ** 2
            nll = np.where(y == 1, np.log(pa / pb), np.log((1 - pa) / (1 - pb)))
            diffs = []
            for idx in samples(blocks, mids):
                if np.unique(y[idx]).size < 2:
                    continue
                ad = average_precision_score(y[idx], pb[idx]) - average_precision_score(y[idx], pa[idx])
                diffs.append((ad, brier[idx].mean(), nll[idx].mean()))
            q = np.quantile(diffs, [.025, .975], axis=0)
            out["delta_ci95"] = {k: q[:, i].tolist() for i, k in enumerate(("ap", "brier", "nll"))}
            if opts["matched"]:
                hits = v["alt_hit"] - v["base_hit"]
                boots = [hits[idx].mean() for idx in samples(v["blocks"], v["mids"])]
                opts["delta_ci95"] = np.quantile(boots, [.025, .975]).tolist()
        rows[arm] = out
    return rows


def development():
    fit = [features(mid, [MOVEMENT])[MOVEMENT] for mid in FIT]
    probes = freeze_probes(fit)
    by_mode = {mode: [] for mode in [MOVEMENT, *CANDIDATES]}
    for mid in DEV:
        for mode, data in features(mid, by_mode).items():
            by_mode[mode].append(score(data, probes))
    metrics = {mode: summarize(rows) for mode, rows in by_mode.items()}
    chosen = min(CANDIDATES, key=lambda mode: metrics[mode][ARMS[1]]["nll"])
    output = {"selected_mode": chosen, "pooled": metrics,
              "matched_vs_movement": {m: matched_summary(by_mode[MOVEMENT], by_mode[m], bootstrap=False) for m in CANDIDATES},
              "historical_hgb_temperature_precision_decimals": 4,
              "probe_sha256": sha256_file(PRIVATE / "probes.joblib")}
    write_json(ROOT / "downstream_development.json", output)
    print("Development selected", chosen, flush=True)


def evaluate():
    from freeze_run import verify_freeze
    verify_freeze()
    freeze = json.loads((ROOT / "freeze.json").read_text())
    dev = json.loads((ROOT / "downstream_development.json").read_text())
    selected = freeze["selected_mode"]
    if selected != dev["selected_mode"] or selected not in CANDIDATES:
        raise ValueError("Selection mismatch")
    if sha256_file(PRIVATE / "probes.joblib") != dev["probe_sha256"]:
        raise ValueError("Frozen probe mismatch")
    probes = joblib.load(PRIVATE / "probes.joblib")
    by_mode = {MOVEMENT: [], selected: [], MEASURED: []}
    for mid in TEST:
        modes = [MOVEMENT, selected] + ([MEASURED] if mid == TRUE_POSE else [])
        for mode, data in features(mid, modes).items():
            by_mode[mode].append(score(data, probes))
    movement, learned = by_mode[MOVEMENT], by_mode[selected]
    measured = by_mode[MEASURED]
    true_idx = TEST.index(TRUE_POSE)
    restrict = {TRUE_POSE: measured[0]["pose"]}
    nonpose = [i for i, mid in enumerate(TEST) if mid != TRUE_POSE]
    print("Calculating paired endpoint intervals", flush=True)
    result = {"selected_mode": selected, "all": matched_summary(movement, learned),
              "nonpose": matched_summary([movement[i] for i in nonpose], [learned[i] for i in nonpose]),
              "by_match": {str(mid): matched_summary([movement[i]], [learned[i]], bootstrap=False) for i, mid in enumerate(TEST)},
              "pose_resolved_learned": matched_summary([movement[true_idx]], [learned[true_idx]], restrict),
              "pose_resolved_measured_head": matched_summary([movement[true_idx]], measured, restrict)}
    write_json(ROOT / "downstream_evaluation.json", result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["pilot", "movement", "development", "evaluate"])
    args = parser.parse_args()
    PRIVATE.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        if not kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x4000):
            raise OSError("Could not set BelowNormal CPU priority")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    lock = PRIVATE / "worker.pid"
    with lock.open("x") as stream:
        stream.write(str(os.getpid()))
    try:
        if args.stage == "pilot":
            # Fit-only fixture; check both the batched extractor and its predicted row count.
            rows = features(1925299, [MOVEMENT], limit=12)
            if len(rows["y"]) != 12 or not np.isfinite(rows["ssl"]).all():
                raise ValueError("Downstream pilot failed")
            print(f"Pilot passed with {len(rows['y'])} passes and {len(rows['menus'])} option groups.")
        elif args.stage == "movement":
            for mid in FIT + DEV:
                features(mid, [MOVEMENT])
        elif args.stage == "development":
            development()
        else:
            evaluate()
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
