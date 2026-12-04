"""Deterministic parsers and dense caches for SkillCorner tracking, 3D pose, and dynamic events."""
from __future__ import annotations

from collections import Counter
import csv
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import zipfile

import numpy as np

ROOT = Path(os.environ.get("POSE_PASS_WORKSPACE", Path(__file__).resolve().parents[2] / "outputs" / "ego_pose_pass_ssl_work"))
DEFAULT_PROTOCOL_PATH = Path(__file__).resolve().parents[2] / "results" / "pose_pass_ssl_20261203" / "protocol.json"
RAW_DIR = ROOT / "private" / "raw"
CACHE_DIR = ROOT / "private" / "cache"
TRACK_FPS = 10
POSE_FPS = 25


@dataclass(frozen=True)
class MatchMeta:
    match_id: int
    home_team_id: int
    away_team_id: int
    pitch_length: float
    pitch_width: float
    # attack_sign[period][team_id] = +1.0 if attacking left_to_right (+x), -1.0 if right_to_left (-x)
    attack_sign: dict[int, dict[int, float]]
    period_bounds: dict[int, tuple[int, int]]
    player_ids: np.ndarray        # [P] int64
    team_ids: np.ndarray          # [P] int64
    is_gk: np.ndarray             # [P] bool
    role_acronyms: list[str]      # len P


@dataclass
class PeriodTrack:
    match_id: int
    period: int
    start_frame: int
    xy: np.ndarray                # [P, F, 2] float32, NaN if absent
    is_detected: np.ndarray       # [P, F] bool (in broadcast view)
    ball_xyz: np.ndarray          # [F, 3] float32, NaN if absent
    ball_detected: np.ndarray     # [F] bool
    possession_team: np.ndarray   # [F] int64 (team_id or 0)
    # Optional causal 10Hz pose headings [P, F] float32 (NaN when no recent causal pose)
    head_az_10hz: np.ndarray | None = None
    torso_az_10hz: np.ndarray | None = None

    @property
    def n_players(self) -> int:
        return int(self.xy.shape[0])

    @property
    def n_frames(self) -> int:
        return int(self.xy.shape[1])


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def load_match_meta(match_id: int, raw_dir: Path = RAW_DIR) -> MatchMeta:
    mpath = raw_dir / "matches" / str(match_id) / f"{match_id}_match.json"
    obj = json.loads(mpath.read_text(encoding="utf-8"))
    home_id = int(obj["home_team"]["id"])
    away_id = int(obj["away_team"]["id"])
    sides = obj["home_team_side"]
    if len(sides) < 2:
        raise ValueError(f"Match {match_id}: expected 2 period sides, got {sides}")
    attack_sign: dict[int, dict[int, float]] = {}
    for p_idx, period in enumerate((1, 2)):
        h_side = sides[p_idx]
        if h_side not in ("left_to_right", "right_to_left"):
            raise ValueError(f"Match {match_id} period {period}: invalid side {h_side!r}")
        h_sign = 1.0 if h_side == "left_to_right" else -1.0
        attack_sign[period] = {home_id: h_sign, away_id: -h_sign}

    period_bounds: dict[int, tuple[int, int]] = {}
    for mp in obj["match_periods"]:
        p = int(mp["period"])
        if p in (1, 2):
            period_bounds[p] = (int(mp["start_frame"]), int(mp["end_frame"]))
    if set(period_bounds) != {1, 2}:
        raise ValueError(f"Match {match_id}: missing period 1 or 2 bounds")

    players_sorted = sorted(obj["players"], key=lambda r: (int(r["team_id"]), int(r["id"])))
    player_ids = np.array([int(r["id"]) for r in players_sorted], dtype=np.int64)
    team_ids = np.array([int(r["team_id"]) for r in players_sorted], dtype=np.int64)
    acronyms = [str(r["player_role"]["acronym"]) for r in players_sorted]
    is_gk = np.array([a == "GK" for a in acronyms], dtype=bool)
    return MatchMeta(
        match_id=int(match_id),
        home_team_id=home_id,
        away_team_id=away_id,
        pitch_length=float(obj.get("pitch_length", 105.0)),
        pitch_width=float(obj.get("pitch_width", 68.0)),
        attack_sign=attack_sign,
        period_bounds=period_bounds,
        player_ids=player_ids,
        team_ids=team_ids,
        is_gk=is_gk,
        role_acronyms=acronyms,
    )


def load_or_build_match_cache(
    match_id: int, raw_dir: Path = RAW_DIR, cache_dir: Path = CACHE_DIR
) -> tuple[MatchMeta, dict[int, PeriodTrack]]:
    meta = load_match_meta(match_id, raw_dir=raw_dir)
    cpath = cache_dir / "matches" / f"{match_id}.npz"
    if cpath.is_file():
        data = np.load(cpath, allow_pickle=False)
        periods: dict[int, PeriodTrack] = {}
        for p in (1, 2):
            periods[p] = PeriodTrack(
                match_id=match_id,
                period=p,
                start_frame=int(data[f"p{p}_start_frame"]),
                xy=data[f"p{p}_xy"],
                is_detected=data[f"p{p}_is_detected"],
                ball_xyz=data[f"p{p}_ball_xyz"],
                ball_detected=data[f"p{p}_ball_detected"],
                possession_team=data[f"p{p}_possession_team"],
            )
        return meta, periods

    p_lookup = {int(pid): idx for idx, pid in enumerate(meta.player_ids)}
    n_players = len(meta.player_ids)
    arrays: dict[str, np.ndarray] = {}
    buffers: dict[int, dict[str, np.ndarray | int]] = {}
    for p in (1, 2):
        s_frame, e_frame = meta.period_bounds[p]
        n_f = e_frame - s_frame + 1
        buffers[p] = {
            "start_frame": s_frame,
            "xy": np.full((n_players, n_f, 2), np.nan, dtype=np.float32),
            "is_detected": np.zeros((n_players, n_f), dtype=bool),
            "ball_xyz": np.full((n_f, 3), np.nan, dtype=np.float32),
            "ball_detected": np.zeros(n_f, dtype=bool),
            "possession_team": np.zeros(n_f, dtype=np.int64),
        }

    tpath = raw_dir / "matches" / str(match_id) / f"{match_id}_tracking_extrapolated.jsonl"
    with tpath.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            p = rec.get("period")
            if p not in (1, 2):
                continue
            s_frame, e_frame = meta.period_bounds[p]
            frame = int(rec["frame"])
            if frame < s_frame or frame > e_frame:
                continue
            fi = frame - s_frame
            buf = buffers[p]
            bdata = rec.get("ball_data")
            if bdata and bdata.get("x") is not None and bdata.get("y") is not None:
                bz = bdata.get("z")
                buf["ball_xyz"][fi] = (
                    float(bdata["x"]),
                    float(bdata["y"]),
                    float(bz) if bz is not None else 0.0,
                )
                buf["ball_detected"][fi] = bool(bdata.get("is_detected", False))
            poss = rec.get("possession") or {}
            grp = poss.get("group")
            if grp == "home team":
                buf["possession_team"][fi] = meta.home_team_id
            elif grp == "away team":
                buf["possession_team"][fi] = meta.away_team_id
            for pd in rec.get("player_data") or []:
                pid = int(pd["player_id"])
                idx = p_lookup.get(pid)
                if idx is not None and pd.get("x") is not None and pd.get("y") is not None:
                    buf["xy"][idx, fi, 0] = float(pd["x"])
                    buf["xy"][idx, fi, 1] = float(pd["y"])
                    buf["is_detected"][idx, fi] = bool(pd.get("is_detected", False))

    periods = {}
    for p in (1, 2):
        buf = buffers[p]
        pt = PeriodTrack(
            match_id=match_id,
            period=p,
            start_frame=int(buf["start_frame"]),
            xy=buf["xy"],
            is_detected=buf["is_detected"],
            ball_xyz=buf["ball_xyz"],
            ball_detected=buf["ball_detected"],
            possession_team=buf["possession_team"],
        )
        # Sanity check: each team's active GK median x in first 300 frames must match defended goal side
        for tid in (meta.home_team_id, meta.away_team_id):
            gk_indices = np.flatnonzero((meta.team_ids == tid) & meta.is_gk)
            gk_xs = pt.xy[gk_indices, : min(600, pt.n_frames), 0]
            finite_xs = gk_xs[np.isfinite(gk_xs)]
            if len(finite_xs) == 0:
                raise ValueError(f"Match {match_id} period {p}: no tracked goalkeeper for team {tid}")
            med_x = float(np.median(finite_xs))
            # Attacking left_to_right (+1) means defending -x (med_x < 0)
            expected_def_sign = -meta.attack_sign[p][tid]
            if med_x * expected_def_sign <= 5.0:
                raise ValueError(
                    f"Match {match_id} period {p} team {tid}: GK median x={med_x:.2f} "
                    f"contradicts attack_sign={meta.attack_sign[p][tid]}"
                )
        periods[p] = pt
        arrays[f"p{p}_start_frame"] = np.array(pt.start_frame, dtype=np.int64)
        arrays[f"p{p}_xy"] = pt.xy
        arrays[f"p{p}_is_detected"] = pt.is_detected
        arrays[f"p{p}_ball_xyz"] = pt.ball_xyz
        arrays[f"p{p}_ball_detected"] = pt.ball_detected
        arrays[f"p{p}_possession_team"] = pt.possession_team

    cpath.parent.mkdir(parents=True, exist_ok=True)
    tmp = cpath.with_name(f"{cpath.name}.tmp.{os.getpid()}.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, cpath)
    return meta, periods


def compute_pose_angles_from_joints(joints: dict) -> tuple[float, float, float, float] | None:
    """Extract (head_az_rad, torso_az_rad, head_mae_cm, torso_mae_cm) in absolute pitch frame.

    Right-hand coordinate convention verified on 4,948 observations (99.94% head-torso agreement):
    - s = rShoulder - lShoulder; forward chest normal = (-s_y, +s_x)
    - head forward vector = 0.5 * (nose + 0.5 * (lEye + rEye)) - 0.5 * (lEar + rEar)
    """
    required = ("nose", "lEye", "rEye", "lEar", "rEar", "lShoulder", "rShoulder")
    for k in required:
        if k not in joints or joints[k] is None or "xyz" not in joints[k]:
            return None
    nose = joints["nose"]["xyz"]
    leye = joints["lEye"]["xyz"]
    reye = joints["rEye"]["xyz"]
    lear = joints["lEar"]["xyz"]
    rear = joints["rEar"]["xyz"]
    lsh = joints["lShoulder"]["xyz"]
    rsh = joints["rShoulder"]["xyz"]

    front_x = 0.5 * (float(nose[0]) + 0.5 * (float(leye[0]) + float(reye[0])))
    front_y = 0.5 * (float(nose[1]) + 0.5 * (float(leye[1]) + float(reye[1])))
    back_x = 0.5 * (float(lear[0]) + float(rear[0]))
    back_y = 0.5 * (float(lear[1]) + float(rear[1]))
    hx, hy = front_x - back_x, front_y - back_y

    sx = float(rsh[0]) - float(lsh[0])
    sy = float(rsh[1]) - float(lsh[1])
    tx, ty = -sy, sx

    if math.hypot(hx, hy) < 0.015 or math.hypot(tx, ty) < 0.04:
        return None
    head_az = math.atan2(hy, hx)
    torso_az = math.atan2(ty, tx)
    head_mae = sum(float(joints[k].get("p90_mae_cm", 0.0)) for k in ("nose", "lEye", "rEye", "lEar", "rEar")) / 5.0
    torso_mae = 0.5 * (float(joints["lShoulder"].get("p90_mae_cm", 0.0)) + float(joints["rShoulder"].get("p90_mae_cm", 0.0)))
    return head_az, torso_az, head_mae, torso_mae


def load_or_build_pose_cache(
    match_id: int,
    meta: MatchMeta,
    periods: dict[int, PeriodTrack],
    raw_dir: Path = RAW_DIR,
    cache_dir: Path = CACHE_DIR,
) -> dict[str, np.ndarray]:
    """Stream 25Hz 3D bodypose archive into compact 25Hz event table + strictly causal 10Hz lookup."""
    cpath = cache_dir / "pose" / f"{match_id}_pose.npz"
    if cpath.is_file():
        data = np.load(cpath, allow_pickle=False)
        out = {k: data[k] for k in data.files}
        for p in (1, 2):
            periods[p].head_az_10hz = out[f"p{p}_head_az_10hz"]
            periods[p].torso_az_10hz = out[f"p{p}_torso_az_10hz"]
        return out

    zpath = raw_dir / "bodypose" / f"{match_id}.jsonl.zip"
    if not zpath.is_file():
        raise FileNotFoundError(f"Bodypose archive missing: {zpath}")

    p_lookup = {int(pid): idx for idx, pid in enumerate(meta.player_ids)}
    n_players = len(meta.player_ids)

    # Dense 25Hz buffers per period so causal 10Hz alignment is exact and O(1)
    pose_dense: dict[int, dict[str, np.ndarray | int]] = {}
    for p in (1, 2):
        s10, e10 = meta.period_bounds[p]
        s25 = int(math.floor(s10 * 2.5))
        e25 = int(math.ceil(e10 * 2.5)) + 5
        n25 = e25 - s25 + 1
        pose_dense[p] = {
            "s25": s25,
            "n25": n25,
            "head_az": np.full((n_players, n25), np.nan, dtype=np.float32),
            "torso_az": np.full((n_players, n25), np.nan, dtype=np.float32),
            "head_mae": np.full((n_players, n25), np.nan, dtype=np.float32),
            "torso_mae": np.full((n_players, n25), np.nan, dtype=np.float32),
        }

    # Also retain flat arrays of resolved 25Hz observations for Gate 2 biomechanical audit
    obs_period, obs_frame25, obs_pidx = [], [], []
    obs_x, obs_y = [], []
    obs_head, obs_torso, obs_hmae, obs_tmae = [], [], [], []
    obs_ball_x, obs_ball_y, obs_ball_in_poss = [], [], []

    member_name = f"{match_id}.jsonl"
    with zipfile.ZipFile(zpath) as zf, zf.open(member_name) as fh:
        for raw_line in fh:
            if not raw_line.strip():
                continue
            rec = json.loads(raw_line)
            p = rec.get("period")
            if p not in (1, 2):
                continue
            f25 = int(rec["frame"])
            buf = pose_dense[p]
            s25, n25 = int(buf["s25"]), int(buf["n25"])
            idx25 = f25 - s25
            bdata = rec.get("ball_data") or {}
            bx = float(bdata["x"]) if bdata.get("x") is not None else float("nan")
            by = float(bdata["y"]) if bdata.get("y") is not None else float("nan")
            poss_pid = (rec.get("possession") or {}).get("player_id")
            poss_pid_int = int(poss_pid) if poss_pid is not None else -1

            for pd in rec.get("player_data") or []:
                joints = pd.get("joints")
                if not joints:
                    continue
                pid = int(pd["player_id"])
                pidx = p_lookup.get(pid)
                if pidx is None:
                    continue
                parsed = compute_pose_angles_from_joints(joints)
                if parsed is None:
                    continue
                h_az, t_az, h_mae, t_mae = parsed
                if 0 <= idx25 < n25:
                    buf["head_az"][pidx, idx25] = h_az
                    buf["torso_az"][pidx, idx25] = t_az
                    buf["head_mae"][pidx, idx25] = h_mae
                    buf["torso_mae"][pidx, idx25] = t_mae
                obs_period.append(p)
                obs_frame25.append(f25)
                obs_pidx.append(pidx)
                obs_x.append(float(pd["x"]) if pd.get("x") is not None else float("nan"))
                obs_y.append(float(pd["y"]) if pd.get("y") is not None else float("nan"))
                obs_head.append(h_az)
                obs_torso.append(t_az)
                obs_hmae.append(h_mae)
                obs_tmae.append(t_mae)
                obs_ball_x.append(bx)
                obs_ball_y.append(by)
                obs_ball_in_poss.append(pid == poss_pid_int)

    arrays: dict[str, np.ndarray] = {
        "obs_period": np.array(obs_period, dtype=np.int8),
        "obs_frame25": np.array(obs_frame25, dtype=np.int32),
        "obs_pidx": np.array(obs_pidx, dtype=np.int16),
        "obs_x": np.array(obs_x, dtype=np.float32),
        "obs_y": np.array(obs_y, dtype=np.float32),
        "obs_head_az": np.array(obs_head, dtype=np.float32),
        "obs_torso_az": np.array(obs_torso, dtype=np.float32),
        "obs_head_mae": np.array(obs_hmae, dtype=np.float32),
        "obs_torso_mae": np.array(obs_tmae, dtype=np.float32),
        "obs_ball_x": np.array(obs_ball_x, dtype=np.float32),
        "obs_ball_y": np.array(obs_ball_y, dtype=np.float32),
        "obs_is_carrier": np.array(obs_ball_in_poss, dtype=bool),
    }

    # Build strictly causal 10Hz lookup: at 10Hz frame f10, causal max pose frame is floor(2.5 * f10).
    # Allow causal carry-forward of up to 2 pose frames (0.08s) in the past, NEVER future frames.
    for p in (1, 2):
        pt = periods[p]
        buf = pose_dense[p]
        s25, n25 = int(buf["s25"]), int(buf["n25"])
        head25 = buf["head_az"]
        torso25 = buf["torso_az"]
        head10 = np.full((n_players, pt.n_frames), np.nan, dtype=np.float32)
        torso10 = np.full((n_players, pt.n_frames), np.nan, dtype=np.float32)
        f10_all = pt.start_frame + np.arange(pt.n_frames, dtype=np.int64)
        f25_causal = (f10_all * 5) // 2 - s25  # exact floor(2.5 * f10) - s25
        for lag in (2, 1, 0):  # overwrite older lag with fresher lag=0 when available
            idx = f25_causal - lag
            valid_col = (idx >= 0) & (idx < n25)
            cols = np.where(valid_col, idx, 0)
            h_slice = head25[:, cols]
            t_slice = torso25[:, cols]
            mask_h = valid_col[None, :] & np.isfinite(h_slice)
            mask_t = valid_col[None, :] & np.isfinite(t_slice)
            head10 = np.where(mask_h, h_slice, head10)
            torso10 = np.where(mask_t, t_slice, torso10)
        pt.head_az_10hz = head10
        pt.torso_az_10hz = torso10
        arrays[f"p{p}_head_az_10hz"] = head10
        arrays[f"p{p}_torso_az_10hz"] = torso10

    cpath.parent.mkdir(parents=True, exist_ok=True)
    tmp = cpath.with_name(f"{cpath.name}.tmp.{os.getpid()}.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, cpath)
    return arrays


def load_pass_events(
    match_id: int,
    meta: MatchMeta,
    periods: dict[int, PeriodTrack],
    min_prefix_frames: int = 10,
    raw_dir: Path = RAW_DIR,
) -> tuple[list[dict], dict[str, int]]:
    """Parse frame-synchronized pass possessions and evaluator-side option sets with attrition logging."""
    epath = raw_dir / "matches" / str(match_id) / f"{match_id}_dynamic_events.csv"
    p_lookup = {int(pid): idx for idx, pid in enumerate(meta.player_ids)}

    poss_rows = []
    options_by_poss: dict[str, list[dict]] = {}
    with epath.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            etype = row["event_type"]
            if etype == "player_possession" and row["end_type"] == "pass":
                poss_rows.append(row)
            elif etype == "passing_option":
                options_by_poss.setdefault(row["associated_player_possession_event_id"], []).append(row)

    attrition: Counter[str] = Counter()
    retained: list[dict] = []
    for row in poss_rows:
        attrition["total_pass_possessions"] += 1
        outcome = row["pass_outcome"]
        if outcome not in ("successful", "unsuccessful"):
            attrition["excluded_offside_or_other_outcome"] += 1
            continue
        if not row["player_id"] or not row["player_targeted_id"]:
            attrition["excluded_missing_passer_or_target_id"] += 1
            continue
        period = int(row["period"])
        pt = periods.get(period)
        if pt is None:
            attrition["excluded_invalid_period"] += 1
            continue
        frame_end = int(row["frame_end"])
        frame_start = int(row["frame_start"])
        fi = frame_end - pt.start_frame
        if fi < min_prefix_frames or fi >= pt.n_frames:
            attrition["excluded_insufficient_prefix_or_out_of_bounds"] += 1
            continue
        passer_id = int(row["player_id"])
        target_id = int(row["player_targeted_id"])
        passer_idx = p_lookup.get(passer_id)
        target_idx = p_lookup.get(target_id)
        if passer_idx is None or target_idx is None or passer_idx == target_idx:
            attrition["excluded_unmapped_passer_or_target"] += 1
            continue
        if meta.team_ids[passer_idx] != meta.team_ids[target_idx]:
            attrition["excluded_team_mismatch"] += 1
            continue
        if not (
            np.isfinite(pt.xy[passer_idx, fi]).all()
            and np.isfinite(pt.xy[target_idx, fi]).all()
        ):
            attrition["excluded_missing_tracking_at_release"] += 1
            continue

        # Evaluator-only simultaneous candidate options at pass moment
        cand_opts = []
        for opt in options_by_poss.get(row["event_id"], []):
            if opt.get("passing_option_at_pass_moment") != "True":
                continue
            if not opt.get("player_id"):
                continue
            oidx = p_lookup.get(int(opt["player_id"]))
            if oidx is None or oidx == passer_idx or meta.team_ids[oidx] != meta.team_ids[passer_idx]:
                continue
            if not np.isfinite(pt.xy[oidx, fi]).all():
                continue
            cand_opts.append({
                "option_event_id": opt["event_id"],
                "player_idx": oidx,
                "targeted": opt.get("targeted") == "True" or oidx == target_idx,
            })

        attrition["retained"] += 1
        retained.append({
            "match_id": match_id,
            "event_id": row["event_id"],
            "period": period,
            "frame_start": frame_start,
            "frame_end": frame_end,
            "fi": fi,
            "block_60s": f"{match_id}:P{period}:{fi // (60 * TRACK_FPS):03d}",
            "passer_idx": passer_idx,
            "target_idx": target_idx,
            "team_id": int(meta.team_ids[passer_idx]),
            "incomplete": int(outcome == "unsuccessful"),
            "high_pass": row.get("high_pass") == "True",
            "start_type": row.get("start_type", ""),
            "candidate_options": cand_opts,
        })

    return retained, dict(attrition)
