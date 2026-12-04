"""Causal tracking alerts and a separate, retrospective provider-shot audit."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from . import goalkeeper_real_geometry as rg
from . import goalkeeper_release_decision as rd

FIT = ("M01", "M03", "M05", "M07")
DEV = ("M02",)
K = 3
LINK = 15
TARGET = ("SavedShot", "SuccessfulShot")


def paths_for(match: str, role: str, cache: Path, events: Path, box: Path, outside: Path) -> dict:
    if role not in ("fit", "development") or match not in (FIT if role == "fit" else DEV):
        raise ValueError(f"unpermitted match/role: {match!r}, {role!r}")
    return {"tracking": cache / f"{match}.npz", "sheet": cache / f"{match}_sheet.json",
            "events": events / match / "events.xml", "box": box / f"{match}.json",
            "outside": outside / f"{match}.json"}


def provider_rows(path: Path) -> list:
    rows = []
    for event in ET.parse(path).iter("Event"):
        for i, shot in enumerate(event.iter("ShotAtGoal")):
            frame = event.get("CalculatedFrame")
            rows.append({"id": f"{event.attrib['EventId']}:{i}", "frame": int(frame) if frame else None,
                         "shooter": shot.get("Player"), "team": shot.get("Team"),
                         "inside_box": shot.get("InsideBox"), "kind": shot.get("TypeOfShot"),
                         "outcome": shot[0].tag if len(shot) == 1 else "unknown"})
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("duplicate provider shot identifier")
    return rows


def _past(a: np.ndarray, k: int, fill=np.nan) -> np.ndarray:
    b = np.full(a.shape, fill, dtype=a.dtype)
    b[k:] = a[:-k]
    return b


def context(d, sheet, team):
    keepers = sheet["keepers"][team]
    if len(keepers) != 1 or keepers[0] not in d.persons:
        return None
    j = d.persons.index(keepers[0])
    start = d.xy[j, 0, 0]
    if d.teams[j] != team or not np.isfinite(start) or abs(start) < 16.5:
        return None
    return j, (1.0 if start < 0 else -1.0)


def causal_arrays(d, keeper, sign):
    """Full-array speedup: every row equals computation on its truncated prefix."""
    ball = np.column_stack((rg.to_goal_frame(d.ball, sign), d.ball_z))
    kp = rg.to_goal_frame(d.xy[keeper], sign)
    vel = (ball - _past(ball, K)) * (rg.FPS / K)
    kv = (kp - _past(kp, K)) * (rg.FPS / K)
    xyv = vel[:, :2]
    speed = np.linalg.norm(xyv, axis=1)
    impulse = np.linalg.norm(xyv - _past(xyv, K), axis=1)
    dx = ball[:, 0] - _past(ball[:, 0], 1)
    recent = rg._window_all(dx < -0.02, K)
    with np.errstate(divide="ignore", invalid="ignore"):
        end_y = ball[:, 1] - ball[:, 0] * vel[:, 1] / vel[:, 0]
    gates = {
        "ball_prefix_not_live_or_missing": rg._window_all((d.status == 1) & np.isfinite(ball).all(1), 2*K+1),
        "outside_engagement_area": (ball[:, 0] > 0) & (ball[:, 0] <= 40) & (np.abs(ball[:, 1]) <= 34),
        "no_goalward_strike_impulse": recent & (vel[:, 0] <= -3) & (speed >= 6) & (speed <= 45) & (impulse >= 3),
        "line_outside_engagement_corridor": np.abs(end_y) <= 10,
        "implausible_height": (ball[:, 2] >= 0) & (ball[:, 2] <= 8) & (np.abs(vel[:, 2]) <= 30),
        "keeper_prefix_missing_or_implausible": (
            rg._window_all(np.isfinite(kp).all(1), K+1) & (np.linalg.norm(kv, axis=1) <= 12)
            & (kp[:, 0] >= -0.5) & (kp[:, 0] <= 52.5) & (np.abs(kp[:, 1]) <= 34.5)),
    }
    return gates, {"ball": ball, "velocity": vel, "keeper": kp, "keeper_velocity": kv}


def legacy_gates(d, sign, team, near, nearest):
    """Ordered decomposition of the preserved inside-box release predicate."""
    b = rg.to_goal_frame(d.ball, sign)
    cfg = rd.RELEASE
    k = cfg["free_frames"]
    v = (b - _past(b, k)) * (rg.FPS / k)
    speed = np.linalg.norm(v, axis=1)
    inside = (b[:, 0] > 0) & (b[:, 0] <= rg.BOX_X) & (np.abs(b[:, 1]) <= rg.BOX_Y)
    p = _past(nearest, k, -1)
    return {
        "not_inside_at_origin_and_cutoff": inside & _past(inside, k, False),
        "no_attacking_last_contact": _past(near, k, False) & (p >= 0) & (np.asarray(d.teams)[p] != team),
        "not_free_three_frames": rg._window_all(~near, k),
        "not_live_one_second": rg._window_all(d.status == 1, cfg["live_frames"]),
        "not_low_ball": rg._window_all(d.ball_z <= cfg["low_ball_z_m"], k+1),
        "not_goalward_or_speed": (v[:, 0] < 0) & (speed >= cfg["min_ball_speed"]) & (speed <= cfg["max_ball_speed"]),
        "short_keeper_history_clock": np.arange(d.frames) >= cfg["history_frames"],
    }


def survivor_window(frames, gates):
    for reason, mask in gates.items():
        frames = frames[mask[frames]]
        if not len(frames):
            return frames, reason
    return frames, None


def build_stream(d, team, sheet, near, nearest):
    ctx = context(d, sheet, team)
    if ctx is None:
        return None
    j, sign = ctx
    gates, arrays = causal_arrays(d, j, sign)
    raw = np.flatnonzero(np.logical_and.reduce(list(gates.values())))
    alerts, last = {}, -10**9
    for f in map(int, raw):
        kept = f-last >= 20
        alerts[f] = "unmatched" if kept else "rearm"
        if kept:
            last = f
    return {"keeper": j, "sign": sign, "arrays": arrays, "gates": gates, "alerts": alerts,
            "legacy_gates": legacy_gates(d, sign, team, near, nearest)}


def state_at(stream, f):
    return {key: a[f].tolist() for key, a in stream["arrays"].items()}


def first_links(rows, field):
    """Reject ambiguous connected edges, rather than choosing a favourable nearest event."""
    usage = Counter(edge for row in rows for edge in row.get(field, []))
    return {r["id"]: edges[0] for r in rows if len(edges := r.get(field, [])) == 1 and usage[edges[0]] == 1}


def link_match(sections, sheet, shots, box_rows, outside_rows):
    streams = {}
    for name, d in sections.items():
        near, nearest = rd.contact_state(d)
        for team in sheet["keepers"]:
            streams[name, team] = build_stream(d, team, sheet, near, nearest)
    registries = [{(r["section"], r["team"], r["frame"]): r for r in rows}
                  for rows in (box_rows, outside_rows)]
    for (name, team), st in streams.items():
        if st is not None:
            box_cutoffs = rd.detect_release_cutoffs(np.logical_and.reduce(list(st["legacy_gates"].values())))
            expected = sorted(f for n, t, f in registries[0] if n == name and t == rg._short(team))
            if box_cutoffs != expected:
                raise ValueError(f"legacy box registry mismatch: {name}, {rg._short(team)}")
    rows = []
    for shot in shots:
        r = dict(shot)
        rows.append(r)
        fr = r["frame"]
        names = [name for name, d in sections.items() if fr is not None and d.start <= fr < d.start+d.frames]
        reason = None
        if fr is None:
            reason = "missing_calculated_frame"
        elif len(names) != 1:
            reason = "unknown_section"
        elif r["team"] not in sheet["keepers"] or len(sheet["keepers"]) != 2:
            reason = "unknown_team"
        if reason is None:
            name, = names
            d = sections[name]
            defence, = set(sheet["keepers"]) - {r["team"]}
            st = streams[name, defence]
            r.update(section=name, defence=defence)
            if st is None:
                reason = "keeper_identity_or_end_unknown"
            elif r["shooter"] not in d.persons or d.teams[d.persons.index(r["shooter"])] != r["team"]:
                reason = "shooter_unverified"
        if reason:
            r.update(reason=reason, legacy=reason, outside=reason)
            continue
        i = fr-d.start
        anchors = np.arange(max(0, i-LINK), min(d.frames, i+LINK+1))
        p = d.persons.index(r["shooter"])
        dist = np.linalg.norm(d.xy[p, anchors]-d.ball[anchors], axis=1)
        contacts = anchors[np.isfinite(dist) & (dist <= 1.5)]
        if not len(contacts):
            r.update(reason="no_verified_shooter_contact", legacy="no_verified_shooter_contact",
                     outside="no_verified_shooter_contact")
            continue
        # A proposed onset must be within 0.12 s of a shooter-ball contact.
        use = anchors[np.min(abs(anchors[:, None]-contacts), axis=1) <= K] + K
        use = use[use < d.frames]
        for field, ix in (("legacy", 0), ("outside", 1), ("reason", None)):
            klist = use
            if field != "outside":
                klist, why = survivor_window(use, st["legacy_gates" if ix == 0 else "gates"])
                if why:
                    r[field] = why
                    continue
            if ix is None:
                matches = [(name, defence, int(f)) for f in klist if st["alerts"].get(int(f)) == "unmatched"]
            else:
                matches = [(name, rg._short(defence), int(f)) for f in klist
                           if (name, rg._short(defence), int(f)) in registries[ix]]
            r[field+"_edges"] = matches
            r[field] = ("pending" if matches else
                        "outside_release_not_detected" if ix == 1 else "suppressed_by_rearm")
    for field, ix in (("reason", None), ("legacy", 0), ("outside", 1)):
        links = first_links(rows, field+"_edges")
        for r in rows:
            edges = r.pop(field+"_edges", [])
            if not edges:
                continue
            if r["id"] not in links:
                r[field] = "ambiguous_link"
                if ix is None:
                    for n,t,f in edges:
                        streams[n,t]["alerts"][f] = "ambiguous_link"
                continue
            edge = links[r["id"]]
            if ix is None:
                n,t,f = edge
                streams[n,t]["alerts"][f] = "provider_linked"
                r.update(reason="retained", cutoff=f, absolute_cutoff=sections[n].start+f,
                         block=f"{n}:{f//(120*rg.FPS)}")
            else:
                old = registries[ix][edge]
                r[field+"_id"] = old["episode_id"]
                if old["status"] != "eligible":
                    r[field] = old["status"]
                elif not old["future_ok"]:
                    r[field] = "incomplete_future"
                elif ix == 0 and not old["covered"]:
                    r[field] = "factual_uncovered"
                else:
                    r[field] = "covered" if ix == 0 else "eligible_with_future"
    return rows, streams
