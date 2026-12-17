"""Offline factual labels for recorded passes only. No function here is a predictor.

The utility weights express coaching judgments. They are not an estimate of goals,
counterfactual utility, possession value or any provider-supplied value score. We
use the previous five-second continuation definition verbatim for comparability.
Each event has its own follow-up window. A second pass must leave within five
seconds of reception and may take up to five further seconds to be received.

Definitions
-----------
* retained: verified first reception followed by a shot, another verified
  completion (including a return), or continued receiver control beyond 5 s.
  This credits reaching a shot. It does not require possession after the shot.
* prompt_loss: uninterrupted next control belongs to the opposition within 5 s
  of an unsuccessful pass or receiver loss/clearance/foul. Same-team recovery,
  a known stoppage or an observed later control is neutral. Unlinked, overlapping
  and truncated sequences are censored. We never bridge a half or impute a restart.
* danger_loss: such a takeover occurs in the original side's defensive third.
  The position is the new controller's tracked location at first possession.
* Spatial labels at the first verified reception describe what happened to that
  pass. Switch crosses opposite outer thirds of pitch width. Pressure relief in
  metres is the receiver's nearest opponent gap minus the passer's gap at release.
  Support counts other teammates within 10 m including the original passer, and
  numerical advantage requires more such teammates than opponents within 10 m.
  Bypassed uses the earlier P2 goalmouth crossing count with matched defenders
  and ball endpoints within 2.5 m of each player. We never replace missing geometry
  with zeros, even on a recorded completion.
"""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))
from receiver_value.outcomes import WINDOW, continuation, possession_links, reception
from research_20261214.p2.bypass import bypass_count


WEIGHTS = {
    "reward": (0.60, 0.40, 1.00),
    "reward_attack": (0.80, 0.20, 0.50),
    "reward_safety": (0.40, 0.60, 1.50),
}
REASONS = {key: i for i, key in enumerate((
    "first_incomplete", "unlinked_first_reception", "invalid_control_interval",
    "slow_control", "shot", "other_action", "unknown_second_action",
    "second_incomplete", "unlinked_second_reception", "return_pass", "outside_half",
    "unmapped_player", "missing_position", "progressive_continuation",
    "short_of_progress", "unknown_first_pass",
))}
LOSS_REASONS = {key: i for i, key in enumerate((
    "retained", "interrupted", "late_control", "recovered", "opponent",
    "missing_adjacent_control", "invalid_interval", "missing_identity", "unresolved_action",
))}
_SPATIAL = ("bypassed", "switch", "pressure_relief", "support", "numerical_advantage",
            "first_gain_m", "receiver_gap_m", "numerical_margin")
_ACTION = ("shot", "third_player", "return_pass", "progressive", "retained",
           "prompt_loss", "danger_loss", "stoppage")


def _receipt_geometry(out, meta, pt, ids, first, receiver):
    start = int(first["frame_end"]) - pt.start_frame
    end = int(receiver["frame_start"]) - pt.start_frame
    passer = ids.get(first["player_id"])
    recipient = ids.get(receiver["player_id"])
    if passer is None or recipient is None or not 0 <= start < end < pt.n_frames:
        return
    team = int(first["team_id"])
    own = meta.team_ids == team
    if not own[passer] or not own[recipient]:
        return
    sign = meta.attack_sign[pt.period][team]
    a, b = (pt.xy[:, f].astype(float) * sign for f in (start, end))
    x0, x1 = a[passer], b[recipient]
    available_a = np.isfinite(a).all(axis=1)
    available_b = np.isfinite(b).all(axis=1)
    if not available_b[recipient]:
        return
    # Each endpoint retains its own denominator. Missing teammates, for instance,
    # need not exclude an otherwise measured receiver gap.
    defenders = available_b & ~own
    teammates = available_b & own
    if teammates.sum() == 11:
        teammates[recipient] = False
        out["support"] = int((np.linalg.norm(b[teammates] - x1, axis=1) <= 10).sum())
    if defenders.sum() == 11:
        gaps = np.linalg.norm(b[defenders] - x1, axis=1)
        out["receiver_gap_m"] = float(gaps.min())
        if out["support"] is not None:
            margin = out["support"] - int((gaps <= 10).sum())
            out.update(numerical_margin=margin, numerical_advantage=int(margin > 0))
    if not available_a[passer]:
        return
    out["first_gain_m"] = float(x1[0] - x0[0])
    out["switch"] = int(x0[1] * x1[1] < 0 and min(abs(x0[1]), abs(x1[1])) >= meta.pitch_width / 6)
    before = available_a & ~own
    if before.sum() != 11 or defenders.sum() != 11:
        return
    out["pressure_relief"] = out["receiver_gap_m"] - float(np.linalg.norm(a[before] - x0, axis=1).min())
    if not np.array_equal(before, defenders):
        return
    balls = pt.ball_xyz[[start, end], :2].astype(float) * sign
    if (np.isfinite(balls).all() and np.linalg.norm(balls[0] - x0) <= 2.5
            and np.linalg.norm(balls[1] - x1) <= 2.5):
        out["bypassed"] = int(bypass_count(balls[0], balls[1], a[before], b[defenders], meta.pitch_length))


def _loss(out, meta, pt, ids, action, following):
    def record(status, lost=None, danger=None, stopped=None):
        out.update(loss_reason=LOSS_REASONS[status], prompt_loss=lost, danger_loss=danger, stoppage=stopped)

    if action["game_interruption_after"]:
        return record("interrupted", 0, 0, 1)
    if following is None or following["period"] != action["period"]:
        return record("missing_adjacent_control")
    current = int(action["frame_end"]) - pt.start_frame
    takeover = int(following["frame_start"]) - pt.start_frame
    if not 0 <= current <= takeover < pt.n_frames:
        return record("invalid_interval")
    if following["game_interruption_before"]:
        return record("interrupted", 0, 0, 1)
    if takeover - current > WINDOW:
        return record("late_control", 0, 0, 0)
    actor = ids.get(following["player_id"])
    if actor is None or str(meta.team_ids[actor]) != following["team_id"]:
        return record("missing_identity", stopped=0)
    if following["team_id"] == action["team_id"]:
        return record("recovered", 0, 0, 0)
    sign = meta.attack_sign[pt.period][int(action["team_id"])]
    x = sign * float(pt.xy[actor, takeover, 0])
    danger = int(x <= -meta.pitch_length / 6) if np.isfinite(x) else None
    return record("opponent", 1, danger, 0)


def _label(link, meta, pt, ids):
    first, receiver, third = link
    productive, why = continuation(link, meta, pt)
    out = dict.fromkeys((*_SPATIAL, *_ACTION, *WEIGHTS))
    success = int(first["pass_outcome"] == "successful")
    out.update(first_complete=success, reception=None if success else 0, productive=productive,
               reason=REASONS[why], loss_reason=LOSS_REASONS["unresolved_action"])
    if success and reception(first, receiver):
        out["reception"] = 1
        _receipt_geometry(out, meta, pt, ids, first, receiver)
    if why in {"unlinked_first_reception", "invalid_control_interval", "unknown_second_action",
               "unlinked_second_reception", "unknown_first_pass"}:
        return out

    # A verified completion without usable tracking still establishes control,
    # even if we cannot decide whether the ball progressed the required distance.
    linked = why in {"progressive_continuation", "short_of_progress", "return_pass",
                     "missing_position", "outside_half", "unmapped_player"}
    shot = int(why == "shot")
    retained = int(linked or shot or why == "slow_control")
    out.update(shot=shot, retained=retained, third_player=int(linked and why != "return_pass"),
               return_pass=int(why == "return_pass"), progressive=None if productive is None else productive - shot)
    if retained:
        out.update(prompt_loss=0, danger_loss=0, stoppage=0, loss_reason=LOSS_REASONS["retained"])
    elif why == "first_incomplete":
        _loss(out, meta, pt, ids, first, receiver)
    elif why in {"other_action", "second_incomplete"}:
        _loss(out, meta, pt, ids, receiver, third)
    else:
        raise ValueError(f"Unexpected continuation status: {why}")
    if productive is not None and out["prompt_loss"] is not None:
        for key, (attack, keep, lose) in WEIGHTS.items():
            out[key] = attack * productive + keep * retained - lose * out["prompt_loss"]
    return out


def make_labels(path, meta, periods):
    """Map first-pass event ID to nullable Python numbers. Never use these as inputs."""
    ids = {str(pid): i for i, pid in enumerate(meta.player_ids)}
    result = {}
    for eid, link in possession_links(path).items():
        first = link[0]
        if (first["end_type"] != "pass" or first["pass_outcome"] not in {"successful", "unsuccessful"}
                or int(first["period"]) not in periods):
            continue
        pt = periods[int(first["period"])]
        result[eid] = _label(link, meta, pt, ids)
    return result
