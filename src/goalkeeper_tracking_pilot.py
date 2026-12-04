"""Tracking-driven goalkeeper decision pilot (semi-synthetic, exploratory).

Units are metres and seconds throughout. The scene frame is the frame used by
``goalkeeper_counterfactual``: the defended goal is on x=0, the pitch spans
x in [0, 105] and y in [-34, 34]. Attacker motion is a real DFL tracking run
(25 Hz, metres) moved rigidly (rotation plus translation, no scaling or
reflection) into that frame. Ball, keeper and pass geometry are synthetic.

Observation contract at the decision cutoff t0: attacker positions sampled at
5 Hz over [t0 - 6 s, t0] subject to an observation mask, plus the ball position
and velocity at t0 and the keeper position and speed. Realized future tracking
is used only (a) as self-supervised forecast targets, (b) by the privileged
scene generator that aims the pass, and (c) as the attacker's realized motion
in the independent branch simulations. It never enters a policy.

The realized attacker follows the recorded run until the ball is within a
reaction radius, then pursues the ball at a fixed speed (``simulate_run``).
With an infinite reaction radius this reproduces
``goalkeeper_counterfactual.simulate`` exactly. Branches are scored with the
unchanged ``goalkeeper_counterfactual.evaluate``.
"""

from __future__ import annotations

import hashlib
import json
import math
import xml.etree.ElementTree as ET
from array import array
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .goalkeeper_counterfactual import (
    ACTIONS, Ball, Config, Draws, Outcome, Player, Sample, State, evaluate,
    sample_draws,
)

FPS = 25
OBS_STRIDE = 5
OBS_DT = OBS_STRIDE / FPS
HIST_POINTS = 31
HIST_FRAMES = (HIST_POINTS - 1) * OBS_STRIDE
FUT_FRAMES = 100
TAUS = np.round(np.arange(21) * OBS_DT, 6)
HORIZON = 4.0
MIN_RUN_SPEED = 3.0
PURSUIT_SPEED_FLOOR = 5.0
CONTACT_RADIUS = 0.6
ADVERSE = frozenset({"attacker_touch", "goal"})
SECTIONS = ("firstHalf", "secondHalf")
FAMILY_SECONDS = 120
PITCH_LO = (0.0, -34.0)
PITCH_HI = (105.0, 34.0)
N_FEATURES = HIST_POINTS * 3 + 2
N_TARGETS = len(TAUS) * 2


# ---------------------------------------------------------------- DFL parsing

def parse_dfl_positions(path) -> Dict[str, dict]:
    """Stream a DFL positions XML into per-section ball and player arrays.

    Returns {section: {"ball_n", "ball_xy", "ball_status", "players": [...]}}
    where frame numbers ``N`` are 25 Hz indices and coordinates are metres in
    the DFL centre-origin frame. Only club players (TeamId ``DFL-CLU-*``) are
    retained as potential attackers.
    """
    sections: Dict[str, dict] = {}
    current = None
    for event, element in ET.iterparse(str(path), events=("start", "end")):
        tag = element.tag.rsplit("}", 1)[-1]
        if event == "start" and tag == "FrameSet":
            current = {
                "section": element.attrib.get("GameSection", ""),
                "team": element.attrib.get("TeamId", ""),
                "person": element.attrib.get("PersonId", ""),
                "n": array("i"), "x": array("f"), "y": array("f"),
                "status": array("b"), "ball": element.attrib.get("TeamId", "").upper() == "BALL",
            }
        elif event == "end" and tag == "Frame":
            if current is not None:
                attrs = element.attrib
                current["n"].append(int(attrs["N"]))
                current["x"].append(float(attrs["X"]))
                current["y"].append(float(attrs["Y"]))
                if "BallStatus" in attrs:
                    current["ball"] = True
                    current["status"].append(int(attrs["BallStatus"]))
            element.clear()
        elif event == "end" and tag == "FrameSet":
            if current is not None and current["section"] in SECTIONS and len(current["n"]):
                section = sections.setdefault(current["section"], {"players": []})
                n = np.frombuffer(current["n"], dtype=np.int32).copy()
                xy = np.column_stack((np.frombuffer(current["x"], dtype=np.float32),
                                      np.frombuffer(current["y"], dtype=np.float32)))
                order = np.argsort(n, kind="stable")
                n, xy = n[order], xy[order]
                if np.any(np.diff(n) <= 0):
                    raise ValueError(f"duplicate frame numbers in {current['person']}")
                if current["ball"]:
                    status = np.frombuffer(current["status"], dtype=np.int8).copy()
                    if len(status) != len(order):
                        raise ValueError("ball frames without BallStatus")
                    section["ball_n"], section["ball_xy"] = n, xy
                    section["ball_status"] = status[order]
                elif current["team"].startswith("DFL-CLU"):
                    section["players"].append((current["person"], current["team"], n, xy))
            current = None
            element.clear()
    for name, section in sections.items():
        if "ball_n" not in section:
            raise ValueError(f"section {name} has no ball frames")
    return sections


def save_match_cache(sections: Dict[str, dict], path) -> None:
    arrays = {}
    for name, section in sections.items():
        arrays[f"{name}__ball_n"] = section["ball_n"]
        arrays[f"{name}__ball_xy"] = section["ball_xy"]
        arrays[f"{name}__ball_status"] = section["ball_status"]
        players = section["players"]
        arrays[f"{name}__person"] = np.array([p[0] for p in players])
        arrays[f"{name}__team"] = np.array([p[1] for p in players])
        arrays[f"{name}__offsets"] = np.cumsum([0] + [len(p[2]) for p in players]).astype(np.int64)
        arrays[f"{name}__n"] = np.concatenate([p[2] for p in players]).astype(np.int32)
        arrays[f"{name}__xy"] = np.concatenate([p[3] for p in players]).astype(np.float32)
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)


def load_match_cache(path) -> Dict[str, dict]:
    data = np.load(path, allow_pickle=False)
    sections: Dict[str, dict] = {}
    for name in SECTIONS:
        if f"{name}__ball_n" not in data.files:
            continue
        offsets = data[f"{name}__offsets"]
        n_all, xy_all = data[f"{name}__n"], data[f"{name}__xy"]
        players = []
        for k, (person, team) in enumerate(zip(data[f"{name}__person"], data[f"{name}__team"])):
            lo, hi = offsets[k], offsets[k + 1]
            players.append((str(person), str(team), n_all[lo:hi], xy_all[lo:hi]))
        sections[name] = {"ball_n": data[f"{name}__ball_n"], "ball_xy": data[f"{name}__ball_xy"],
                          "ball_status": data[f"{name}__ball_status"], "players": players}
    return sections


# ------------------------------------------------------------ run windows

def _ball_alive(section: dict, frames: np.ndarray) -> np.ndarray:
    ball_n, status = section["ball_n"], section["ball_status"]
    pos = np.clip(np.searchsorted(ball_n, frames), 0, len(ball_n) - 1)
    return (ball_n[pos] == frames) & (status[pos] == 1)


def extract_windows(sections: Dict[str, dict], match: str, stride_frames: int = 10,
                    min_speed: float = MIN_RUN_SPEED, full_future: bool = False) -> dict:
    """Return eligible run windows with 5 Hz history and future positions.

    A window needs contiguous 25 Hz tracking over [t0 - 6 s, t0 + 4 s], live
    ball status at t0 and a clean causal speed (0.4 s finite difference) of at
    least ``min_speed``. Family = 120 s block of the section; windows whose
    history or future crosses a block edge are assigned family -1.
    """
    hists, futs, meta = [], [], []
    hist_offsets = np.arange(-HIST_FRAMES, 1, OBS_STRIDE)
    fut_offsets = np.arange(0, FUT_FRAMES + 1) if full_future else np.arange(0, FUT_FRAMES + 1, OBS_STRIDE)
    for s_idx, name in enumerate(SECTIONS):
        if name not in sections:
            continue
        section = sections[name]
        start = int(section["ball_n"][0])
        for p_idx, (person, team, n, xy) in enumerate(section["players"]):
            if len(n) <= HIST_FRAMES + FUT_FRAMES:
                continue
            idx = np.arange(HIST_FRAMES, len(n) - FUT_FRAMES)
            contiguous = (n[idx + FUT_FRAMES] - n[idx - HIST_FRAMES]) == HIST_FRAMES + FUT_FRAMES
            idx = idx[contiguous]
            idx = idx[(n[idx] - start) % stride_frames == 0]
            if not len(idx):
                continue
            frames = n[idx].astype(np.int64)
            idx = idx[_ball_alive(section, frames)]
            if not len(idx):
                continue
            speed = np.linalg.norm(xy[idx] - xy[idx - 2 * OBS_STRIDE], axis=1) / (2 * OBS_DT)
            idx = idx[speed >= min_speed]
            if not len(idx):
                continue
            hists.append(xy[idx[:, None] + hist_offsets[None, :]])
            futs.append(xy[idx[:, None] + fut_offsets[None, :]])
            rel = n[idx].astype(np.int64) - start
            block = rel // (FAMILY_SECONDS * FPS)
            within = rel - block * FAMILY_SECONDS * FPS
            family = np.where((within >= HIST_FRAMES) & (within <= FAMILY_SECONDS * FPS - 1 - FUT_FRAMES),
                              block, -1)
            meta.append(np.column_stack((np.full(len(idx), s_idx), np.full(len(idx), p_idx),
                                         n[idx], family)).astype(np.int64))
    if not hists:
        return {"hist": np.zeros((0, HIST_POINTS, 2), np.float32),
                "future": np.zeros((0, len(fut_offsets), 2), np.float32),
                "meta": np.zeros((0, 4), np.int64), "match": match}
    return {"hist": np.concatenate(hists).astype(np.float32),
            "future": np.concatenate(futs).astype(np.float32),
            "meta": np.concatenate(meta), "match": match}


# ------------------------------------------------- observation and encoding

def condition_mask(name: str, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Registered observation conditions over the 31 history points."""
    mask = np.ones(HIST_POINTS, dtype=bool)
    if name == "clean":
        pass
    elif name == "tail_0p4":
        mask[HIST_POINTS - 2:] = False
    elif name == "tail_1p0":
        mask[HIST_POINTS - 5:] = False
    elif name == "mid_reacq":
        mask[20:28] = False
    elif name == "dropout_30":
        if rng is None:
            raise ValueError("dropout requires an rng")
        mask = rng.random(HIST_POINTS) >= 0.3
        if mask.sum() < 2:
            mask[:] = False
            mask[[0, HIST_POINTS - 1]] = True
    else:
        raise ValueError(f"unknown observation condition {name!r}")
    return mask


OBS_CONDITIONS = ("clean", "tail_0p4", "tail_1p0", "mid_reacq", "dropout_30")


def training_mask(rng: np.random.Generator) -> np.ndarray:
    """Self-supervised masking: hide one contiguous block (or nothing)."""
    mask = np.ones(HIST_POINTS, dtype=bool)
    u = rng.random()
    if u < 0.3:
        return mask
    if u < 0.65:
        length = int(rng.integers(1, 7))
        mask[HIST_POINTS - length:] = False
    else:
        length = int(rng.integers(2, 11))
        start = int(rng.integers(0, HIST_POINTS - 1 - length + 1))
        mask[start:start + length] = False
    return mask


def observed_kinematics(hist: np.ndarray, mask: np.ndarray):
    """Last observed point, gap to the cutoff and finite-difference velocity."""
    observed = np.flatnonzero(mask)
    if observed.size == 0:
        raise ValueError("at least one observation is required")
    j = int(observed[-1])
    gap = (HIST_POINTS - 1 - j) * OBS_DT
    earlier = observed[observed <= j - 2]
    if not earlier.size:
        earlier = observed[observed < j]
    if earlier.size:
        i = int(earlier[-1])
        velocity = (hist[j].astype(float) - hist[i]) / ((j - i) * OBS_DT)
    else:
        velocity = np.zeros(2)
    return j, gap, velocity


def encode_history(hist: np.ndarray, mask: np.ndarray):
    """Features in a causal canonical frame plus decoding information.

    Origin is the last delivered observation, the x axis follows the observed
    velocity. Hidden points are zeroed so they cannot influence the features.
    Returns (features, origin, rotation, cv_local) with local = R @ (p - origin).
    """
    mask = np.asarray(mask, dtype=bool)
    hist = np.asarray(hist, dtype=float)
    j, gap, velocity = observed_kinematics(hist, mask)
    speed = float(np.hypot(*velocity))
    if speed > 0.2:
        u = velocity / speed
    else:
        first = int(np.flatnonzero(mask)[0])
        d = hist[j] - hist[first]
        norm = float(np.hypot(*d))
        u = d / norm if norm > 0.5 else np.array([1.0, 0.0])
    rotation = np.array([[u[0], u[1]], [-u[1], u[0]]])
    origin = hist[j].copy()
    local = (hist - origin) @ rotation.T
    local[~mask] = 0.0
    features = np.concatenate((local[:, 0] / 10.0, local[:, 1] / 10.0, mask.astype(float),
                               [gap, speed / 10.0]))
    cv_local = np.column_stack((speed * (gap + TAUS), np.zeros(len(TAUS))))
    return features, origin, rotation, cv_local


def encode_batch(hists: np.ndarray, masks: np.ndarray, futures: Optional[np.ndarray] = None):
    n = len(hists)
    features = np.zeros((n, N_FEATURES))
    origins = np.zeros((n, 2))
    rotations = np.zeros((n, 2, 2))
    cvs = np.zeros((n, len(TAUS), 2))
    targets = np.zeros((n, N_TARGETS)) if futures is not None else None
    for k in range(n):
        f, o, r, cv = encode_history(hists[k], masks[k])
        features[k], origins[k], rotations[k], cvs[k] = f, o, r, cv
        if futures is not None:
            local = (np.asarray(futures[k], float) - o) @ r.T
            targets[k] = (local - cv).ravel()
    return features, origins, rotations, cvs, targets


def decode(origin, rotation, cv_local, residual) -> np.ndarray:
    local = cv_local + np.asarray(residual).reshape(len(TAUS), 2)
    return origin + local @ rotation


# ------------------------------------------------------------- forecasters

class ConstantVelocity:
    name = "constant_velocity"

    def predict(self, features: np.ndarray) -> np.ndarray:
        return np.zeros((len(features), N_TARGETS))


class RidgeForecaster:
    def __init__(self, alpha: float):
        self.alpha = float(alpha)
        self.name = f"ridge_a{alpha:g}"
        self.mean = self.scale = self.weights = None

    def fit(self, features: np.ndarray, targets: np.ndarray) -> "RidgeForecaster":
        self.mean = features.mean(axis=0)
        self.scale = features.std(axis=0)
        self.scale[self.scale < 1e-8] = 1.0
        x = (features - self.mean) / self.scale
        x = np.column_stack((x, np.ones(len(x))))
        gram = x.T @ x
        penalty = self.alpha * np.eye(gram.shape[0])
        penalty[-1, -1] = 0.0
        self.weights = np.linalg.solve(gram + penalty, x.T @ targets)
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        x = (features - self.mean) / self.scale
        return np.column_stack((x, np.ones(len(x)))) @ self.weights

    def to_dict(self) -> dict:
        return {"kind": "ridge", "alpha": self.alpha, "mean": self.mean.tolist(),
                "scale": self.scale.tolist(), "weights": self.weights.tolist()}

    @classmethod
    def from_dict(cls, data: dict) -> "RidgeForecaster":
        model = cls(data["alpha"])
        model.mean = np.asarray(data["mean"])
        model.scale = np.asarray(data["scale"])
        model.weights = np.asarray(data["weights"])
        return model


class MLPForecaster:
    """Small residual MLP; torch is imported lazily and kept on CPU."""

    def __init__(self, seed: int, hidden: int = 128, epochs: int = 12, lr: float = 1e-3,
                 batch: int = 512, weight_decay: float = 1e-5):
        self.seed, self.hidden, self.epochs = int(seed), int(hidden), int(epochs)
        self.lr, self.batch, self.weight_decay = lr, int(batch), weight_decay
        self.name = f"mlp_h{hidden}_s{seed}"
        self.mean = self.scale = None
        self.state = None
        self.history: List[float] = []

    def _net(self):
        import torch
        return torch.nn.Sequential(
            torch.nn.Linear(N_FEATURES, self.hidden), torch.nn.GELU(),
            torch.nn.Linear(self.hidden, self.hidden), torch.nn.GELU(),
            torch.nn.Linear(self.hidden, N_TARGETS))

    def fit(self, features: np.ndarray, targets: np.ndarray, progress=None) -> "MLPForecaster":
        import torch
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.mean = features.mean(axis=0)
        self.scale = features.std(axis=0)
        self.scale[self.scale < 1e-8] = 1.0
        x = torch.tensor((features - self.mean) / self.scale, dtype=torch.float32)
        y = torch.tensor(targets, dtype=torch.float32)
        net = self._net()
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        steps = self.epochs * math.ceil(len(x) / self.batch)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr, total_steps=steps)
        for epoch in range(self.epochs):
            order = torch.from_numpy(rng.permutation(len(x)))
            total = 0.0
            for start in range(0, len(x), self.batch):
                batch = order[start:start + self.batch]
                opt.zero_grad()
                loss = torch.nn.functional.mse_loss(net(x[batch]), y[batch])
                loss.backward()
                opt.step()
                sched.step()
                total += loss.item() * len(batch)
            self.history.append(total / len(x))
            if progress:
                progress(epoch, self.history[-1])
        self.state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        import torch
        net = self._net()
        net.load_state_dict(self.state)
        net.eval()
        with torch.no_grad():
            x = torch.tensor((features - self.mean) / self.scale, dtype=torch.float32)
            return net(x).double().numpy()

    def save(self, path) -> None:
        import torch
        path = Path(path)
        tmp = path.with_name(path.name + ".tmp")
        torch.save({"seed": self.seed, "hidden": self.hidden, "epochs": self.epochs, "lr": self.lr,
                    "batch": self.batch, "weight_decay": self.weight_decay,
                    "mean": self.mean, "scale": self.scale, "state": self.state,
                    "history": self.history}, tmp)
        tmp.replace(path)

    @classmethod
    def load(cls, path) -> "MLPForecaster":
        import torch
        data = torch.load(path, weights_only=False)
        model = cls(data["seed"], data["hidden"], data["epochs"], data["lr"], data["batch"],
                    data["weight_decay"])
        model.mean, model.scale, model.state = data["mean"], data["scale"], data["state"]
        model.history = data["history"]
        return model


class EnsembleForecaster:
    def __init__(self, members: Sequence):
        self.members = list(members)
        self.name = "ens(" + ",".join(m.name for m in self.members) + ")"

    def predict(self, features: np.ndarray) -> np.ndarray:
        return np.mean([m.predict(features) for m in self.members], axis=0)


def forecast_paths(model, hists: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """World-frame forecast positions at TAUS for each history."""
    features, origins, rotations, cvs, _ = encode_batch(hists, masks)
    residual = model.predict(features)
    return np.stack([decode(origins[k], rotations[k], cvs[k], residual[k]) for k in range(len(hists))])


def forecast_errors(paths: np.ndarray, truth: np.ndarray) -> np.ndarray:
    return np.linalg.norm(paths - truth, axis=-1)


# --------------------------------------------------------------- geometry

def _clip_pitch(x: float, y: float) -> Tuple[float, float]:
    return min(105.0, max(0.0, x)), min(34.0, max(-34.0, y))


def _inside(p) -> bool:
    return 0.0 <= p[0] <= 105.0 and -34.0 <= p[1] <= 34.0


class Path2D:
    """Piecewise-linear path sampled every ``step`` seconds from t=0, clipped to the pitch."""

    def __init__(self, points: np.ndarray, step: float):
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2:
            raise ValueError("path needs at least two 2D points")
        self.xs = points[:, 0].tolist()
        self.ys = points[:, 1].tolist()
        self.step = float(step)
        self.last = len(points) - 1

    def at(self, t: float) -> Tuple[float, float]:
        u = max(0.0, t) / self.step
        i = int(u)
        if i >= self.last:
            return _clip_pitch(self.xs[-1], self.ys[-1])
        f = u - i
        return _clip_pitch(self.xs[i] + f * (self.xs[i + 1] - self.xs[i]),
                           self.ys[i] + f * (self.ys[i + 1] - self.ys[i]))


def _advance(px, py, tx, ty, speed, dt):
    tx, ty = _clip_pitch(tx, ty)
    dx, dy = tx - px, ty - py
    distance = math.hypot(dx, dy)
    if distance == 0:
        return px, py
    f = min(1.0, speed * dt / distance)
    return px + dx * f, py + dy * f


@dataclass(frozen=True)
class AttackerModel:
    reaction_radius: float = 3.0
    avoidance: float = 0.0


NOMINAL_ATTACKER = AttackerModel()
# PR action-responsive mechanism: aim away from the keeper, react earlier.
STRESS_ATTACKER = AttackerModel(reaction_radius=6.0, avoidance=1.0)


def simulate_run(ball_pos, ball_vel, keeper_pos, keeper_speed: float, path: Path2D,
                 pursuit_speed: float, model: AttackerModel, config: Config, action: str,
                 draws: Draws = Draws()) -> Tuple[Sample, ...]:
    """Mirror of ``goalkeeper_counterfactual.simulate`` with a scripted attacker run.

    The attacker follows ``path`` until the ball is within the reaction radius,
    then pursues the ball like the PR simulator (optionally aiming away from
    the keeper). Keeper and ball dynamics, the first-interval step, the
    boundary split and the pitch rejection rule are unchanged.
    """
    if action not in ACTIONS:
        raise ValueError(f"unknown keeper action: {action!r}")
    if not (_inside(ball_pos) and _inside(keeper_pos) and _inside(path.at(0.0))):
        raise ValueError("ball, keeper and attacker must start on the pitch")
    if not 0.0 <= keeper_speed <= 12.0:
        raise ValueError("keeper speed must be between 0 and 12 m/s")
    for name in ("first_interval", "horizon", "dt"):
        if not getattr(config, name) > 0:
            raise ValueError(f"invalid {name}")
    direction = {"hold": 0.0, "forward": 1.0, "retreat": -1.0}[action]
    step_speed = min(keeper_speed, 2.0, 1.0 / config.first_interval)
    end_x = keeper_pos[0] + direction * step_speed * config.first_interval
    if not 0.0 <= end_x <= 105.0:
        raise ValueError("first-interval action would leave the pitch")
    vx = float(ball_vel[0]) + float(draws.ball_velocity[0])
    vy = float(ball_vel[1]) + float(draws.ball_velocity[1])
    if math.hypot(vx, vy) > 50 + 1e-9:
        raise ValueError("ball speed exceeds 50 m/s")
    pursuit = min(12.0, max(0.0, pursuit_speed + draws.attacker_speed))
    bx, by = float(ball_pos[0]), float(ball_pos[1])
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
            nax, nay = _advance(ax, ay, tx, ty, pursuit, step)
        else:
            nax, nay = path.at(time + step)
        if time < config.first_interval:
            x = keeper_pos[0] + direction * step_speed * min(time + step, config.first_interval)
            nkx, nky = min(105.0, max(0.0, x)), ky
        else:
            nkx, nky = _advance(kx, ky, bx, by, keeper_speed, step)
        bx, by = bx + vx * step, by + vy * step
        ax, ay, kx, ky = nax, nay, nkx, nky
        time = min(boundary, time + step)
        samples.append(Sample(time, (bx, by), (ax, ay), (kx, ky)))
    return tuple(samples)


def adverse_score(outcome: Outcome) -> float:
    if outcome.kind in ADVERSE:
        return 1.0
    if outcome.kind == "contested":
        return 0.5
    return 0.0


# ------------------------------------------------------------------ scenes

@dataclass
class Scene:
    scene_id: str
    family: str
    match: str
    ball_pos: Tuple[float, float]
    ball_vel: Tuple[float, float]
    keeper_pos: Tuple[float, float]
    keeper_speed: float
    hist: np.ndarray
    future: np.ndarray
    clean_speed: float
    t_meet: float
    draw_seed: int

    @property
    def pursuit_nominal(self) -> float:
        return min(12.0, max(self.clean_speed, PURSUIT_SPEED_FLOOR))

    def true_path(self) -> Path2D:
        return Path2D(self.future, 1.0 / FPS)

    def draws(self, config: Config) -> Draws:
        state = State(Ball(self.ball_pos, self.ball_vel),
                      Player(_clip_pitch(*self.future[0]), self.pursuit_nominal),
                      Player(self.keeper_pos, self.keeper_speed))
        return sample_draws(state, config, self.draw_seed)


SCENE_NOISE = Config(ball_velocity_noise=0.5, attacker_speed_noise=0.2)


def _rot(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s], [s, c]])


def race_margin(scene: Scene, dt: float = 0.01) -> float:
    """Privileged noise-free race margin (s) used only to define the contested population.

    Simulates each action with nominal dynamics and no draws. Because the
    nominal attacker ignores the keeper, its first contact time is the same in
    every branch. Returns min over actions of |attacker first contact - keeper
    first legal claim|; +inf when either side never reaches the ball. Contact
    is checked at the simulation samples (selection statistic, not a scorer).
    """
    config = Config(dt=dt, contact_radius=CONTACT_RADIUS)
    path = scene.true_path()
    best = math.inf
    for action in ACTIONS:
        trajectory = simulate_run(scene.ball_pos, scene.ball_vel, scene.keeper_pos, scene.keeper_speed,
                                  path, scene.pursuit_nominal, NOMINAL_ATTACKER, config, action)
        times = np.array([s.time for s in trajectory])
        ball = np.array([s.ball for s in trajectory])
        on_pitch = (ball[:, 0] >= 0) & (ball[:, 0] <= 105) & (np.abs(ball[:, 1]) <= 34)
        in_box = (ball[:, 0] >= 0) & (ball[:, 0] <= 16.5) & (np.abs(ball[:, 1]) <= 20.16)
        alive = np.cumprod(on_pitch).astype(bool)
        a_ok = (np.linalg.norm(ball - np.array([s.attacker for s in trajectory]), axis=1)
                <= CONTACT_RADIUS) & alive
        k_ok = (np.linalg.norm(ball - np.array([s.keeper for s in trajectory]), axis=1)
                <= CONTACT_RADIUS) & in_box & alive
        if a_ok.any() and k_ok.any():
            best = min(best, abs(float(times[int(np.argmax(a_ok))] - times[int(np.argmax(k_ok))])))
    return best


def make_scene(hist_raw: np.ndarray, future_raw: np.ndarray, rng: np.random.Generator,
               scene_id: str, family: str, match: str, draw_seed: int,
               max_tries: int = 30, max_abs_margin: Optional[float] = None) -> Optional[Scene]:
    """Privileged generator: aim a synthetic pass at the run's true future point.

    ``future_raw`` is the 25 Hz run from the cutoff (101 points). The rigid
    transform points the clean cutoff heading toward the goal within +/-60 deg
    and puts the true position at ``t_meet`` inside the meet zone. With
    ``max_abs_margin`` the geometry is resampled until the privileged nominal
    race margin is within that bound (contested population).
    """
    hist_raw = np.asarray(hist_raw, float)
    future_raw = np.asarray(future_raw, float)
    p0 = future_raw[0]
    v0 = (hist_raw[-1] - hist_raw[-3]) / (2 * OBS_DT)
    speed = float(np.hypot(*v0))
    heading = math.atan2(v0[1], v0[0])
    for _ in range(max_tries):
        t_meet = float(rng.uniform(1.0, 2.2))
        approach = math.pi + float(rng.uniform(-math.pi / 3, math.pi / 3))
        rotation = _rot(approach - heading)
        meet = np.array((rng.uniform(4.0, 16.0), rng.uniform(-14.0, 14.0)))
        q = np.interp(t_meet * FPS, np.arange(len(future_raw)), future_raw[:, 0]) - p0[0], \
            np.interp(t_meet * FPS, np.arange(len(future_raw)), future_raw[:, 1]) - p0[1]
        start = meet - rotation @ np.array(q)
        world_future = start + (future_raw - p0) @ rotation.T
        reach = int(math.ceil(t_meet * FPS)) + 1
        head = world_future[:reach]
        if not (np.all(head[:, 0] >= 0.3) and np.all(head[:, 0] <= 104.7)
                and np.all(np.abs(head[:, 1]) <= 33.7)):
            continue
        aim = meet + rng.normal(0.0, 1.2, size=2)
        ball_speed = float(rng.uniform(11.0, 19.0))
        chi = float(rng.uniform(-math.radians(55), math.radians(55)))
        u = np.array((math.cos(chi), math.sin(chi)))
        ball0 = aim + ball_speed * t_meet * u
        if not (0.5 <= ball0[0] <= 104.5 and abs(ball0[1]) <= 33.5):
            continue
        keeper_dist = float(rng.uniform(2.0, 10.0))
        direction = ball0 / np.hypot(*ball0)
        keeper = keeper_dist * direction
        keeper[0] = max(keeper[0], 1.2)
        world_hist = start + (hist_raw - p0) @ rotation.T
        scene = Scene(scene_id, family, match, tuple(map(float, ball0)),
                      tuple(map(float, -ball_speed * u)), tuple(map(float, keeper)),
                      float(rng.uniform(5.5, 7.5)), world_hist, world_future, speed, t_meet,
                      int(draw_seed))
        if max_abs_margin is not None and not race_margin(scene) <= max_abs_margin:
            continue
        return scene
    return None


# ---------------------------------------------------------------- policies

PLANNER_CONFIG = Config(dt=0.02, contact_radius=CONTACT_RADIUS)
PLANNER_DRAWS = 16


def planner_draws(scene_id: str, n: int = PLANNER_DRAWS) -> Tuple[Draws, ...]:
    """Planner-only noise samples from the known noise model.

    Seeded from the scene label in a separate stream, so they are independent
    of the realized branch draws and shared by every forecast arm.
    """
    rng = np.random.default_rng(stable_seed("planner", scene_id))
    ball = rng.normal(0.0, SCENE_NOISE.ball_velocity_noise, size=(n, 2))
    speed = rng.normal(0.0, SCENE_NOISE.attacker_speed_noise, size=n)
    return tuple(Draws((float(b[0]), float(b[1])), float(s)) for b, s in zip(ball, speed))


def observed_attacker(scene: Scene, mask: np.ndarray):
    """Observer view: last delivered position, gap and velocity (no future)."""
    j, gap, velocity = observed_kinematics(scene.hist, mask)
    current = scene.hist[j] + velocity * gap
    speed = float(np.hypot(*velocity))
    return current, velocity, speed, min(12.0, max(speed, PURSUIT_SPEED_FLOOR))


def plan_action(scene: Scene, forecast: np.ndarray, pursuit_speed: float,
                draws: Sequence[Draws], config: Config = PLANNER_CONFIG) -> Tuple[str, dict]:
    """Shared planner: expected adverse score of each action under a forecast.

    The forecast is attacker positions at TAUS (0.2 s grid). The planner sees
    the nominal ball velocity and the nominal attacker response model and
    averages over its own noise samples (common across actions). Lowest
    expected adverse score wins; ties prefer hold, then the earlier mean
    keeper claim, then ACTIONS order.
    """
    path = Path2D(forecast, OBS_DT)
    scored = []
    for order, action in enumerate(ACTIONS):
        total, claims = 0.0, 0.0
        for draw in draws:
            trajectory = simulate_run(scene.ball_pos, scene.ball_vel, scene.keeper_pos,
                                      scene.keeper_speed, path, pursuit_speed, NOMINAL_ATTACKER,
                                      config, action, draw)
            outcome = evaluate(trajectory, config)
            total += adverse_score(outcome)
            claims += outcome.time if outcome.kind == "keeper_interception" else HORIZON + 1.0
        expected = total / len(draws)
        scored.append((round(expected, 9), 0 if action == "hold" else 1, claims, order, action))
    best = min(scored)
    return best[4], {item[4]: item[0] for item in scored}


def ttb_margin(scene: Scene, mask: np.ndarray, grid_dt: float = 0.02):
    """Time-to-ball race on the nominal ball path from observed quantities.

    Returns (margin, claim_x): attacker earliest reach minus keeper earliest
    legal claim (seconds, +inf when the attacker never reaches), and the
    ball x at the keeper's claim (None when no claim is possible).
    """
    current, _, _, attacker_speed = observed_attacker(scene, mask)
    times = np.arange(0.0, HORIZON + 1e-9, grid_dt)
    ball = np.asarray(scene.ball_pos) + np.outer(times, scene.ball_vel)
    on_pitch = (ball[:, 0] >= 0) & (ball[:, 0] <= 105) & (np.abs(ball[:, 1]) <= 34)
    in_box = (ball[:, 0] >= 0) & (ball[:, 0] <= 16.5) & (np.abs(ball[:, 1]) <= 20.16)
    keeper_ok = (np.linalg.norm(ball - scene.keeper_pos, axis=1) - CONTACT_RADIUS
                 <= scene.keeper_speed * times) & in_box
    attacker_ok = (np.linalg.norm(ball - current, axis=1) - CONTACT_RADIUS
                   <= attacker_speed * times) & on_pitch
    if not keeper_ok.any():
        return math.inf if not attacker_ok.any() else -math.inf, None
    k = int(np.argmax(keeper_ok))
    a = times[int(np.argmax(attacker_ok))] if attacker_ok.any() else math.inf
    return a - times[k], float(ball[k, 0])


def ttb_action(margin: float, claim_x: Optional[float], keeper_x: float, threshold: float) -> str:
    if claim_x is None or not margin <= threshold:
        return "hold"
    return "forward" if claim_x > keeper_x else "retreat"


# ------------------------------------------------------------ branch truth

def branch_outcomes(scene: Scene, model: AttackerModel, dt: float) -> Dict[str, Outcome]:
    """Fork the scene into all actions with identical start and draws."""
    config = Config(dt=dt, contact_radius=CONTACT_RADIUS)
    draws = scene.draws(SCENE_NOISE)
    path = scene.true_path()
    return {action: evaluate(simulate_run(scene.ball_pos, scene.ball_vel, scene.keeper_pos,
                                          scene.keeper_speed, path, scene.pursuit_nominal,
                                          model, config, action, draws), config)
            for action in ACTIONS}


# ----------------------------------------------------------------- metrics

def family_bootstrap(values: np.ndarray, families: Sequence[str], n_boot: int = 10_000,
                     seed: int = 20261127) -> dict:
    """Family-cluster bootstrap for a scene-mean (per 100 scenes)."""
    values = np.asarray(values, dtype=float)
    labels, inverse = np.unique(np.asarray(families), return_inverse=True)
    sums = np.bincount(inverse, weights=values, minlength=len(labels))
    counts = np.bincount(inverse, minlength=len(labels)).astype(float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(labels), size=(n_boot, len(labels)))
    boot = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return {"estimate_per_100": 100.0 * float(values.mean()) if len(values) else math.nan,
            "ci95_per_100": [100.0 * float(np.quantile(boot, 0.025)),
                             100.0 * float(np.quantile(boot, 0.975))],
            "families": int(len(labels)), "scenes": int(len(values)), "n_boot": int(n_boot)}


def family_name(match: str, meta_row) -> str:
    return f"{match}-H{int(meta_row[0]) + 1}-{int(meta_row[3]):02d}"


def select_anchors(meta: np.ndarray, rows: np.ndarray, k: int, rng: np.random.Generator) -> List[int]:
    """Random anchors inside one family; one person's windows never overlap."""
    chosen: List[int] = []
    for row in rng.permutation(rows):
        section, person, frame = meta[row, 0], meta[row, 1], meta[row, 2]
        if any(meta[c, 0] == section and meta[c, 1] == person
               and abs(meta[c, 2] - frame) < HIST_FRAMES + FUT_FRAMES for c in chosen):
            continue
        chosen.append(int(row))
        if len(chosen) == k:
            break
    return chosen


def stable_seed(*parts) -> int:
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return int.from_bytes(digest[:4], "little")


def scene_to_record(scene: Scene) -> dict:
    record = asdict(scene)
    record["hist"] = np.asarray(scene.hist).tolist()
    record["future"] = np.asarray(scene.future).tolist()
    return record


def scene_from_record(record: dict) -> Scene:
    data = dict(record)
    data["hist"] = np.asarray(data["hist"], float)
    data["future"] = np.asarray(data["future"], float)
    for key in ("ball_pos", "ball_vel", "keeper_pos"):
        data[key] = tuple(data[key])
    return Scene(**data)


def json_digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
