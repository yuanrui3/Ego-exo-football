"""Estimate head and torso orientation at 10 Hz from tracking available at the current frame."""
from __future__ import annotations

import ctypes
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
HISTORICAL = ROOT.parent / "ego_pose_pass_ssl_20261203T051528Z"
MODEL_PATH = ROOT / "private" / "scan_prior.npz"
FIT_ID = 1925299
SEED = 20261204
BATCH = 32768
EPOCHS = 12
TRAIN_BATCH = 2048
FORMAT = 1


def _attack(meta, pt, players):
    signs = meta.attack_sign[pt.period]
    return np.asarray([signs[int(team)] for team in meta.team_ids], dtype=np.float32)[players]


def _reference(meta, pt, players, frames):
    xy = pt.xy[players, frames]
    sign = _attack(meta, pt, players)
    fallback = np.where(sign > 0, np.float32(0), np.float32(np.pi))
    ball = pt.ball_xyz[frames, :2] - xy
    has_ball = np.isfinite(ball).all(axis=1) & (np.hypot(ball[:, 0], ball[:, 1]) >= 0.25)
    bearing = np.where(has_ball, np.arctan2(ball[:, 1], ball[:, 0]), fallback)
    # The baseline picks the earliest available position in the past half second.
    prev = np.full_like(xy, np.nan)
    for lag in range(1, 6):
        index = frames - lag
        past = pt.xy[players, np.maximum(index, 0)]
        valid = (index >= 0) & np.isfinite(past).all(axis=1)
        prev[valid] = past[valid]
    move = xy - prev
    moving = np.isfinite(move).all(axis=1) & (np.hypot(move[:, 0], move[:, 1]) >= 0.50)
    return np.where(moving, np.arctan2(move[:, 1], move[:, 0]), bearing).astype(np.float32)


def movement_period(meta, pt):
    """Historical movement/ball/attack rule at present player-frames, in raw pitch radians."""
    out = np.full(pt.xy.shape[:2], np.nan, dtype=np.float32)
    players, frames = np.where(np.isfinite(pt.xy).all(axis=-1))
    for start in range(0, len(frames), BATCH):
        ids = slice(start, start + BATCH)
        out[players[ids], frames[ids]] = _reference(meta, pt, players[ids], frames[ids])
    return out


def _inputs(meta, pt, players, frames):
    ref = _reference(meta, pt, players, frames)
    cs, sn = np.cos(ref), np.sin(ref)
    current = pt.xy[players, frames]
    ball = pt.ball_xyz[frames, :2]
    columns = []

    def vector(vec, scale, direction=False):
        valid = np.isfinite(vec).all(axis=1)
        vec = np.where(valid[:, None], vec, np.float32(0))
        distance = np.hypot(vec[:, 0], vec[:, 1])
        u = vec[:, 0] * cs + vec[:, 1] * sn
        v = -vec[:, 0] * sn + vec[:, 1] * cs
        columns.extend((np.clip(u / scale, -4, 4), np.clip(v / scale, -4, 4), valid))
        if direction:
            divisor = np.maximum(distance, np.float32(0.2))
            columns.extend((u / divisor, v / divisor, np.log1p(distance) / 4))

    vector(ball - current, 25, direction=True)
    for lag in (2, 5, 10, 20):
        past = np.maximum(frames - lag, 0)
        elapsed = np.float32(lag / 10)
        past_player = np.where((frames >= lag)[:, None], pt.xy[players, past], np.nan)
        past_ball = np.where((frames >= lag)[:, None], pt.ball_xyz[past, :2], np.nan)
        vector((current - past_player) / elapsed, 5, direction=True)
        if lag in (2, 10):
            vector((ball - past_ball) / elapsed, 12, direction=True)
            vector(past_ball - past_player, 25, direction=True)

    # Pitch context in the same local frame; no player, team, event, pose or clock IDs.
    attack = _attack(meta, pt, players)
    vector(np.column_stack((attack * meta.pitch_length / 2, np.zeros_like(cs))) - current, 50)
    vector(-current, 40)
    columns.extend((attack * cs, -attack * sn))
    return np.column_stack(columns).astype(np.float32), ref


def _mlp(model, features):
    x = features
    for i in range(2):
        x = np.maximum(x @ model[f"w{i}"] + model[f"b{i}"], 0)
    return x @ model["w2"] + model["b2"]


def load_model(path=MODEL_PATH):
    """Load only numeric weights from the frozen fit."""
    with np.load(path, allow_pickle=False) as archive:
        if int(archive["format_version"]) != FORMAT or int(archive["fit_match"]) != FIT_ID:
            raise ValueError("Unrecognized scan-prior file or fit cohort")
        return {key: archive[key] for key in ("w0", "b0", "w1", "b1", "w2", "b2")}


def predict_period(model, meta, pt):
    """Return pitch-frame azimuth (rad) and native von Mises concentration for both targets."""
    out = {key: np.full(pt.xy.shape[:2], np.nan, dtype=np.float32)
           for key in ("head", "torso", "head_kappa", "torso_kappa", "movement")}
    players, frames = np.where(np.isfinite(pt.xy).all(axis=-1))
    for start in range(0, len(frames), BATCH):
        ids = slice(start, start + BATCH)
        p, f = players[ids], frames[ids]
        x, ref = _inputs(meta, pt, p, f)
        eta = _mlp(model, x)
        out["movement"][p, f] = ref
        for name, j in (("head", 0), ("torso", 2)):
            theta = ref + np.arctan2(eta[:, j + 1], eta[:, j])
            out[name][p, f] = np.arctan2(np.sin(theta), np.cos(theta))
            out[name + "_kappa"][p, f] = np.hypot(eta[:, j], eta[:, j + 1])
    return out


def _fit_rows(meta, periods):
    pose_path = HISTORICAL / "private" / "cache" / "pose" / f"{FIT_ID}_pose.npz"
    inputs, targets = [], []
    counts = {}
    with np.load(pose_path, allow_pickle=False) as pose:
        for period, pt in periods.items():
            head = pose[f"p{period}_head_az_10hz"]
            torso = pose[f"p{period}_torso_az_10hz"]
            valid = np.isfinite(head) & np.isfinite(torso) & np.isfinite(pt.xy).all(axis=-1)
            players, frames = np.where(valid)
            counts[period] = len(frames)
            for start in range(0, len(frames), BATCH):
                ids = slice(start, start + BATCH)
                p, f = players[ids], frames[ids]
                x, ref = _inputs(meta, pt, p, f)
                # Natural parameters point along the circular residual relative to the movement rule.
                h, t = head[p, f] - ref, torso[p, f] - ref
                y = np.column_stack((np.cos(h), np.sin(h), np.cos(t), np.sin(t)))
                inputs.append(x)
                targets.append(y.astype(np.float32))
    return np.concatenate(inputs), np.concatenate(targets), counts


def _train():
    import torch
    from torch import nn

    sys.path.insert(0, str(HISTORICAL))
    from src.skillcorner_io import load_or_build_match_cache

    # Require the historical dense cache to exist, so the loader cannot build or overwrite it.
    if not (HISTORICAL / "private" / "cache" / "matches" / f"{FIT_ID}.npz").is_file():
        raise FileNotFoundError(f"Tracking cache missing for {FIT_ID}")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    meta, periods = load_or_build_match_cache(FIT_ID)
    x_np, y_np, counts = _fit_rows(meta, periods)
    x, y = torch.from_numpy(x_np), torch.from_numpy(y_np).reshape(-1, 2, 2)
    net = nn.Sequential(nn.Linear(x.shape[1], 64), nn.ReLU(), nn.Linear(64, 32),
                        nn.ReLU(), nn.Linear(32, 4))
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.0001)
    losses = []
    for epoch in range(EPOCHS):
        if epoch == 8:
            for group in optimizer.param_groups:
                group["lr"] = 0.0007
        order = torch.randperm(len(x))
        total = 0.0
        for idx in order.split(TRAIN_BATCH):
            eta = net(x[idx]).reshape(-1, 2, 2)
            kappa = torch.linalg.vector_norm(eta, dim=2)
            # Stable exact von Mises NLL for head and torso jointly, sharing the two hidden layers.
            loss = (math.log(2 * math.pi) + torch.special.i0e(kappa).log() + kappa -
                    (eta * y[idx]).sum(dim=2)).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(idx)
        losses.append(total / len(x))
        print(f"epoch {epoch + 1}/{EPOCHS}: train circular NLL {losses[-1]:.4f}", flush=True)

    weights = {"format_version": FORMAT, "fit_match": FIT_ID}
    for i, layer in enumerate((net[0], net[2], net[4])):
        weights[f"w{i}"] = layer.weight.detach().numpy().T.copy()
        weights[f"b{i}"] = layer.bias.detach().numpy().copy()
    stats = {"fit_match": FIT_ID, "supervision": "causally aligned head and torso at 10 Hz",
             "rows_per_period": counts, "rows": len(x), "features": x.shape[1], "seed": SEED,
             "epochs": EPOCHS, "batch": TRAIN_BATCH, "hidden_widths": [64, 32],
             "objective": "mean head and torso von Mises negative log likelihood",
             "train_nll_per_epoch": losses, "uses_pass_events": False}
    temp = MODEL_PATH.with_suffix(".tmp.npz")
    np.savez_compressed(temp, **weights)
    meta_path = MODEL_PATH.with_name("scan_prior_fit.json")
    meta_tmp = meta_path.with_suffix(".tmp")
    meta_tmp.write_text(json.dumps(stats, indent=2), encoding="utf8")
    os.replace(meta_tmp, meta_path)
    os.replace(temp, MODEL_PATH)
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "2"
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    if os.name == "nt":
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        if not kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x4000):
            raise ctypes.WinError(ctypes.get_last_error())
    from threadpoolctl import threadpool_limits
    MODEL_PATH.parent.mkdir(exist_ok=True)
    lock = MODEL_PATH.with_suffix(".lock")
    with lock.open("x", encoding="ascii") as fh:
        fh.write(str(os.getpid()))
    try:
        if MODEL_PATH.exists():
            raise FileExistsError(f"Frozen fit exists: {MODEL_PATH}")
        with threadpool_limits(limits=2):
            _train()
    finally:
        lock.unlink(missing_ok=True)

