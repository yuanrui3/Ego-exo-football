"""Simulator factual-fidelity calibration and calibrated-simulator headroom probes.

The v2/v3 simulator moves the free ball at constant velocity and scores keeper
and attacker contact at 0.6 m, while the observed first involvement uses
1.0 m tracking proximity. On release scenes its factual replay agreed with
the observed first involvement less often than a cutoff-only time-to-ball
rule. This module adds, without modifying any v2/v3 module:

* an exponential-drag free-ball model v(t) = v0 exp(-k t) whose single
  parameter k is fitted by position least squares on fit-match free-ball
  onsets (no outcome or agreement enters the fit);
* parameterized copies of ``simulate_branch``, ``censor_time``,
  ``truth_outcomes``, ``factual_replay`` and ``tti_baseline`` that reproduce
  the v2 functions exactly for the v2 variant (drag 0, contact 0.6 m);
* a retrospective pre-release keeper-positioning ceiling (fixed realized pass).

Causality: ball drag is a physical constant fitted on fit matches. Every
planner/policy input (menu, TTB margin) is computed from the cutoff state as
in v2. Realized futures enter only evaluator quantities (attacker true path,
competing-player censoring, factual involvement).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import goalkeeper_real_geometry as rg
from . import goalkeeper_release_decision as rd
from . import goalkeeper_tracking_pilot as gk
from .goalkeeper_counterfactual import Config, Draws, Sample, evaluate

FPS = rg.FPS

BALL_FIT = {
    "matches": "fit roles only",
    "onset": "third consecutive free frame (no tracked player within 1 m, rd.contact_state) after a contact frame; "
             "ball live and finite throughout; z <= 1 m over the contact frame and the free frames; "
             "4 <= speed <= 40 m/s",
    "velocity": "backward 3-frame (0.12 s) finite difference at the onset (the release-detector estimate)",
    "segment": "onset to the last consecutive free, live, finite frame, at most 50 frames (2 s)",
    "min_free_frames": 9,
    "model": "exponential speed decay along the initial direction: x(t) = x0 + v0 (1 - exp(-k t)) / k",
    "grid": [0.0, 3.0, 0.05],
    "criterion": "pooled position RMSE over every post-onset segment frame; ties -> smaller k",
    "references": {"constant_velocity": "k = 0 (v2)", "constant_deceleration_grid": [0.0, 12.0, 0.25]},
}
POSITION = {"offsets_m": [[0.0, 0.0], [2.0, 0.0], [-2.0, 0.0], [0.0, 2.0], [0.0, -2.0]],
            "frame": "goal frame (x from the defended goal line toward the field, y lateral)",
            "rule": "keeper start shifted by each offset before the realized release (clipped to the pitch); "
                    "same pass, attacker true path, censoring and draws; menu recomputed at each start",
            "status": "retrospective fixed-pass ceiling; not a deployable policy"}


@dataclass(frozen=True)
class Variant:
    name: str
    drag: float               # 1/s; 0 = v2 constant-velocity ball
    contact_radius: float     # keeper/attacker contact in ``evaluate``; competing-player censoring stays 1.0 m

    def as_dict(self) -> dict:
        return {"name": self.name, "drag_per_s": self.drag, "contact_radius_m": self.contact_radius}


V2 = Variant("v2_baseline", 0.0, gk.CONTACT_RADIUS)


def variant_grid(drag: float) -> Tuple[Variant, ...]:
    """Registered replay variants in tie-break order (simpler first)."""
    return (V2, Variant("drag", float(drag), gk.CONTACT_RADIUS), Variant("radius_1m", 0.0, 1.0),
            Variant("drag_radius_1m", float(drag), 1.0))


# ------------------------------------------------------------ ball model

def travel(times, drag: float) -> np.ndarray:
    """Distance factor: x(t) = x0 + v0 * travel(t)."""
    times = np.asarray(times, float)
    return times if drag == 0 else -np.expm1(-drag * times) / drag


def ball_path(ball_pos, vel, times, drag: float) -> np.ndarray:
    return np.asarray(ball_pos, float) + np.outer(travel(times, drag), vel)


def free_ball_segments(d: rg.DenseSection) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """(onset position, onset velocity, positions from onset) for every registered free-ball onset."""
    near_any, _ = rd.contact_state(d)
    ball = d.ball.astype(np.float64)
    ok = (~near_any) & (d.status == 1) & np.isfinite(ball).all(axis=1)
    k = rd.RELEASE["free_frames"]
    out = []
    f, n = 1, d.frames
    while f < n:
        if not ok[f] or ok[f - 1]:
            f += 1
            continue
        g = f
        while g < n and ok[g]:
            g += 1
        if near_any[f - 1] and g - f >= BALL_FIT["min_free_frames"]:
            s = f + k - 1
            z = d.ball_z[f - 1:s + 1]
            if np.isfinite(z).all() and (z <= 1.0).all():
                v = (ball[s] - ball[s - k]) / (k / FPS)
                if 4.0 <= float(np.hypot(*v)) <= 40.0:
                    end = min(g - 1, s + 50)
                    out.append((ball[s].copy(), v, ball[s:end + 1].copy()))
        f = g
    return out


def _predict(p0, v0, n: int, model: str, a: float) -> np.ndarray:
    t = np.arange(n) / FPS
    if model == "const":
        sp = float(np.hypot(*v0))
        ts = np.minimum(t, sp / a) if a > 0 else t
        return p0[None] + np.outer(ts - 0.5 * a * ts ** 2 / sp, v0)
    return p0[None] + np.outer(travel(t, a), v0)


def _rmse(segments, model: str, a: float) -> float:
    err = np.concatenate([np.hypot(*(_predict(p0, v0, len(path), model, a) - path).T)[1:]
                          for p0, v0, path in segments])
    return float(np.sqrt(np.mean(err ** 2)))


def fit_drag(segments_by_match: Dict[str, list]) -> dict:
    """Pooled least-squares drag constant on fit-match free-ball onsets (physical fit, no outcomes)."""
    pooled = [s for segs in segments_by_match.values() for s in segs]
    if not pooled:
        raise ValueError("no free-ball segments to fit")
    lo, hi, step = BALL_FIT["grid"]
    grid = np.round(np.arange(lo, hi + step / 2, step), 6)
    table = [(float(k), _rmse(pooled, "exp", float(k))) for k in grid]
    best = min(table, key=lambda kv: (round(kv[1], 9), kv[0]))
    clo, chi, cstep = BALL_FIT["references"]["constant_deceleration_grid"]
    const = min(((float(a), _rmse(pooled, "const", float(a)))
                 for a in np.round(np.arange(clo, chi + cstep / 2, cstep), 6)), key=lambda kv: (round(kv[1], 9), kv[0]))
    per_match = {}
    for m, segs in segments_by_match.items():
        if segs:
            per_match[m] = {"n": len(segs), "rmse_cv_m": _rmse(segs, "exp", 0.0),
                            "rmse_drag_m": _rmse(segs, "exp", best[0]),
                            "best_k": min(((float(k), _rmse(segs, "exp", float(k))) for k in grid),
                                          key=lambda kv: (round(kv[1], 9), kv[0]))[0]}
    return {"drag_per_s": best[0], "rmse_drag_m": best[1], "rmse_cv_m": _rmse(pooled, "exp", 0.0),
            "const_decel_mps2": const[0], "rmse_const_m": const[1], "segments": len(pooled),
            "per_match": per_match, "grid_rmse": [[k, r] for k, r in table]}


# ------------------------------------------------------------ simulation

def simulate_branch(ball_pos, ball_vel, keeper_pos, keeper_speed: float, path: gk.Path2D, pursuit_speed: float,
                    model: gk.AttackerModel, config: Config, first_velocity: Tuple[float, float],
                    draws: Draws = Draws(), drag: float = 0.0) -> Tuple[Sample, ...]:
    """``rg.simulate_branch`` with an exponential-drag ball; ``drag == 0`` reproduces it sample-for-sample."""
    if drag < 0 or not math.isfinite(drag):
        raise ValueError("drag must be a finite non-negative rate")
    if not (gk._inside(ball_pos) and gk._inside(keeper_pos) and gk._inside(path.at(0.0))):
        raise ValueError("ball, keeper and attacker must start on the pitch")
    if not 0.0 <= keeper_speed <= 12.0:
        raise ValueError("keeper speed must be between 0 and 12 m/s")
    for name in ("first_interval", "horizon", "dt"):
        if not getattr(config, name) > 0:
            raise ValueError(f"invalid {name}")
    fvx, fvy = float(first_velocity[0]), float(first_velocity[1])
    end = (keeper_pos[0] + fvx * config.first_interval, keeper_pos[1] + fvy * config.first_interval)
    if not gk._inside(end):
        raise ValueError("first-interval action would leave the pitch")
    vx = float(ball_vel[0]) + float(draws.ball_velocity[0])
    vy = float(ball_vel[1]) + float(draws.ball_velocity[1])
    if math.hypot(vx, vy) > 50 + 1e-9:
        raise ValueError("ball speed exceeds 50 m/s")
    pursuit = min(12.0, max(0.0, pursuit_speed + draws.attacker_speed))
    b0x, b0y = float(ball_pos[0]), float(ball_pos[1])
    bx, by = b0x, b0y
    ax, ay = path.at(0.0)
    kx, ky = float(keeper_pos[0]), float(keeper_pos[1])
    triggered = False
    radius2 = model.reaction_radius * model.reaction_radius
    time = 0.0
    samples = [Sample(time, (bx, by), (ax, ay), (kx, ky))]
    while time < config.horizon:
        if len(samples) > 200_000:
            raise ValueError("simulation exceeds the 200000-step limit")
        boundary = config.first_interval if time < config.first_interval else config.horizon
        step = min(config.dt, boundary - time, config.horizon - time)
        if step <= 0 or time + step == time:
            raise ValueError("dt is too small to advance simulation time")
        if not triggered and (bx - ax) ** 2 + (by - ay) ** 2 <= radius2:
            triggered = True
        if triggered:
            tx, ty = bx, by
            awx, awy = ax - kx, ay - ky
            distance = math.hypot(awx, awy)
            if distance:
                tx += model.avoidance * awx / distance
                ty += model.avoidance * awy / distance
            nax, nay = gk._advance(ax, ay, tx, ty, pursuit, step)
        else:
            nax, nay = path.at(time + step)
        if time < config.first_interval:
            elapsed = min(time + step, config.first_interval)
            x = keeper_pos[0] + fvx * elapsed
            y = keeper_pos[1] + fvy * elapsed if fvy else ky
            nkx, nky = min(105.0, max(0.0, x)), min(34.0, max(-34.0, y))
        else:
            nkx, nky = gk._advance(kx, ky, bx, by, keeper_speed, step)
        if drag == 0:
            bx, by = bx + vx * step, by + vy * step
        else:
            factor = -math.expm1(-drag * min(boundary, time + step)) / drag
            bx, by = b0x + vx * factor, b0y + vy * factor
        ax, ay, kx, ky = nax, nay, nkx, nky
        time = min(boundary, time + step)
        samples.append(Sample(time, (bx, by), (ax, ay), (kx, ky)))
    return tuple(samples)


def censor_time(start: rg.Start, draw: Draws, drag: float = 0.0) -> Tuple[float, str]:
    """``rg.censor_time`` on the drag ball path (identical for ``drag == 0``)."""
    if start.others is None or not len(start.others):
        return math.inf, ""
    times = np.arange(0.0, gk.HORIZON + 1e-9, rg.CENSOR_GRID_DT)
    v = np.asarray(start.ball_vel, float) + np.asarray(draw.ball_velocity, float)
    ball = ball_path(start.ball_pos, v, times, drag)
    on_pitch = (ball[:, 0] >= 0) & (ball[:, 0] <= 105) & (np.abs(ball[:, 1]) <= 34)
    alive = np.cumprod(on_pitch).astype(bool)
    u = times * FPS
    i = np.minimum(u.astype(int), start.others.shape[1] - 2)
    frac = (u - i)[None, :, None]
    pos = start.others[:, i] + frac * (start.others[:, i + 1] - start.others[:, i])
    with np.errstate(invalid="ignore"):
        dist = np.hypot(pos[..., 0] - ball[None, :, 0], pos[..., 1] - ball[None, :, 1])
        hit = (dist <= rg.CENSOR_RADIUS) & alive[None]
    cols = np.flatnonzero(hit.any(axis=0))
    if not len(cols):
        return math.inf, ""
    c = int(cols[0])
    who = np.flatnonzero(hit[:, c])
    nearest = who[int(np.argmin(dist[who, c]))]
    return float(times[c]), start.other_labels[nearest]


def outcome(start: rg.Start, velocity, model: gk.AttackerModel, dt: float, draw: Draws, variant: Variant,
            censor: Tuple[float, str], keeper_pos=None) -> Tuple[str, float]:
    keeper = start.keeper_pos if keeper_pos is None else keeper_pos
    config = Config(dt=dt, contact_radius=variant.contact_radius)
    result = evaluate(simulate_branch(start.ball_pos, start.ball_vel, keeper, start.keeper_speed,
                                      start.true_path(), start.pursuit_true, model, config, velocity, draw,
                                      variant.drag), config)
    t_c, label = censor
    if result.time > t_c:
        return "censored_" + label, round(t_c, 6)
    return result.kind, round(result.time, 6)


def truth_outcomes(start: rg.Start, velocities: Dict[str, Tuple[float, float]], model: gk.AttackerModel,
                   dt: float, draws: Sequence[Draws], variant: Variant, keeper_pos=None,
                   censors: Optional[Sequence[Tuple[float, str]]] = None) -> Dict[str, List[Tuple[str, float]]]:
    """``rg.truth_outcomes`` under ``variant`` (identical for ``V2`` at the scene's own keeper position)."""
    if censors is None:
        censors = [censor_time(start, draw, variant.drag) for draw in draws]
    return {action: [outcome(start, velocity, model, dt, draw, variant, c, keeper_pos)
                     for draw, c in zip(draws, censors)]
            for action, velocity in velocities.items()}


def factual_replay(start: rg.Start, displacement: Tuple[float, float], seconds: float, variant: Variant,
                   dt: float = rg.PRIMARY_DT) -> dict:
    """``rg.factual_replay`` under ``variant`` (identical for ``V2``)."""
    if seconds <= 0:
        return {"class": "not_representable", "time": None}
    vx, vy = displacement[0] / seconds, displacement[1] / seconds
    end = (start.keeper_pos[0] + vx * rg.T1, start.keeper_pos[1] + vy * rg.T1)
    if not gk._inside(end):
        return {"class": "not_representable", "time": None}
    config = Config(dt=dt, contact_radius=variant.contact_radius)
    result = evaluate(simulate_branch(start.ball_pos, start.ball_vel, start.keeper_pos, start.keeper_speed,
                                      start.true_path(), start.pursuit_true, gk.NOMINAL_ATTACKER, config,
                                      (vx, vy), Draws(), variant.drag), config)
    t_c, label = censor_time(start, Draws(), variant.drag)
    kind, time = (("censored_" + label, t_c) if result.time > t_c else (result.kind, result.time))
    return {"class": rg.replay_class(kind, time), "time": float(time), "kind": kind}


def ball_path_reach(ball0, vel, start, speed, radius, horizon, grid_dt, drag: float = 0.0) -> float:
    times = np.arange(0.0, horizon + 1e-9, grid_dt)
    path = ball_path(ball0, vel, times, drag)
    on_pitch = (path[:, 0] >= 0) & (path[:, 0] <= 105) & (np.abs(path[:, 1]) <= 34)
    ok = (np.hypot(*(path - np.asarray(start, float)).T) - radius <= speed * times) & on_pitch
    return float(times[int(np.argmax(ok))]) if ok.any() else math.inf


def tti_baseline(start: rg.Start, drag: float = 0.0) -> str:
    """``rg.tti_baseline`` on the drag ball path (cutoff state only; identical for ``drag == 0``)."""
    reach = lambda p, s: ball_path_reach(start.ball_pos, start.ball_vel, p, s, gk.CONTACT_RADIUS,  # noqa: E731
                                         gk.HORIZON, 0.02, drag)
    best = (reach(start.keeper_pos, start.keeper_speed), "keeper")
    current = rg.observer_kinematics(start.hist, start.mask)[0]
    best = min(best, (reach(current, rg.ACTOR["v_max"]), "chosen_attacker"))
    if start.others is not None:
        for track, label in zip(start.others, start.other_labels):
            if np.isfinite(track[0]).all():
                best = min(best, (reach(track[0], rg.ACTOR["v_max"]),
                                  "defender" if label == "defender" else "other_attacker"))
    return best[1] if math.isfinite(best[0]) else "ball_exit"


# ------------------------------------------------------ scene evaluation

def _table(rows) -> dict:
    return {a: [[k, t] for k, t in r] for a, r in rows.items()}


def calibrated_scene(start: rg.Start, variant: Variant, *, stress: bool, sentinel: bool, fast: bool,
                     n_draws: int = rg.EVAL_DRAWS) -> dict:
    """Menu truth under ``variant`` with the v2 menu, draws, TTB inputs and scoring (no planner)."""
    import time as _time
    t0 = _time.perf_counter()
    velocities, info = rg.action_menu(start.ball_pos, start.ball_vel, start.keeper_pos, start.keeper_speed)
    draws = rg.eval_draws(start, n_draws)
    censors = [censor_time(start, d, variant.drag) for d in draws]
    margin, claim_x = rg.ttb_margin(start, np.asarray(start.mask, bool))
    truth = {"nominal": _table(truth_outcomes(start, velocities, gk.NOMINAL_ATTACKER, rg.PRIMARY_DT, draws,
                                              variant, censors=censors))}
    if stress:
        truth["stress"] = _table(truth_outcomes(start, velocities, gk.STRESS_ATTACKER, rg.PRIMARY_DT, draws,
                                                variant, censors=censors))
    record = {"sid": start.sid, "variant": variant.as_dict(), "feasible": list(velocities),
              "velocities": {a: [float(v[0]), float(v[1])] for a, v in velocities.items()},
              "menu": {"intercept_fallback": info["intercept_fallback"], "infeasible": info["infeasible"]},
              "keeper_pos": [float(start.keeper_pos[0]), float(start.keeper_pos[1])],
              "ttb": {"margin": rg.jnum(margin), "claim_x": claim_x}, "truth": truth,
              "censor_s": [rg.jnum(c[0]) for c in censors]}
    record["divergence"] = {"nominal": rd.divergence(truth["nominal"])}
    if fast:
        fv = rd.action_menu_fast(start.ball_pos, start.ball_vel, start.keeper_pos, start.keeper_speed)
        truth["fast"] = _table(truth_outcomes(start, fv, gk.NOMINAL_ATTACKER, rg.PRIMARY_DT, draws, variant,
                                              censors=censors))
        record["divergence"]["fast"] = rd.divergence(truth["fast"])
    if sentinel:
        record["sentinel"] = {"truth_fine": _table(truth_outcomes(start, velocities, gk.NOMINAL_ATTACKER,
                                                                  rg.SENTINEL_DT, draws, variant, censors=censors))}
    record["seconds"] = round(_time.perf_counter() - t0, 3)
    return record


def shifted_keeper(keeper_pos, offset) -> Tuple[float, float]:
    x = min(105.0, max(0.0, float(keeper_pos[0]) + float(offset[0])))
    y = min(34.0, max(-34.0, float(keeper_pos[1]) + float(offset[1])))
    return x, y


def positioning_scene(start: rg.Start, variant: Variant, n_draws: int = rg.EVAL_DRAWS) -> dict:
    """Retrospective pre-release positioning ceiling: nominal truth over offsets x menu (fixed realized pass)."""
    import time as _time
    t0 = _time.perf_counter()
    draws = rg.eval_draws(start, n_draws)
    censors = [censor_time(start, d, variant.drag) for d in draws]
    positions = []
    for offset in POSITION["offsets_m"]:
        kp = shifted_keeper(start.keeper_pos, offset)
        velocities, _ = rg.action_menu(start.ball_pos, start.ball_vel, kp, start.keeper_speed)
        moved = replace(start, keeper_pos=kp)
        table = _table(truth_outcomes(moved, velocities, gk.NOMINAL_ATTACKER, rg.PRIMARY_DT, draws, variant,
                                      censors=censors))
        best = rg.hindsight(table)
        positions.append({"offset": [float(offset[0]), float(offset[1])], "keeper_pos": [kp[0], kp[1]],
                          "feasible": list(velocities), "truth": table,
                          "hindsight_episode": best[0], "hindsight_action": best[2]})
    return {"sid": start.sid, "variant": variant.as_dict(), "positions": positions,
            "seconds": round(_time.perf_counter() - t0, 3)}
