"""Aggregate the locked World Cup comparisons. No event or player records are exported."""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "arrival_safety"), str(ROOT / "pass_research")]
from study_arrival import comparison, rate_interval, screen
import factual


TIMES = ("marker", "early")
ARMS = ("soft", "primary", "old_relative")
ENDPOINTS = ("clear", "chain25", "chain35")


def _ids(g):
    return g["ix"][g["decisions"]["first"]]


def _common(pair):
    """Align decisions by event, without shrinking their menus to common receivers."""
    a, b = (pair[t] for t in TIMES)
    if a["mid"] != b["mid"]:
        raise ValueError("Mismatched games")
    events = np.intersect1d(_ids(a), _ids(b))
    attempts = np.intersect1d(a["ix"][a["played"]], b["ix"][b["played"]])
    views = {}
    for key in TIMES:
        g = pair[key]
        ids = _ids(g)
        order = ids.argsort()
        take = order[np.searchsorted(ids[order], events)]
        choices = {arm: indices[take] for arm, indices in g["decisions"].items()}
        played = g["played"] & np.isin(g["ix"], attempts)
        views[key] = dict(g, decisions=choices, size=g["size"][take], played=played,
                          failure=np.where(played, g["failure"], np.nan),
                          status=dict(common_menus=len(events), common_attempts=len(attempts)))
    labels = [g["failure"][g["played"]][g["ix"][g["played"]].argsort()] for g in views.values()]
    if not np.array_equal(*labels):
        raise ValueError("Different recorded outcomes for the same attempts")
    return views


def _joint(g, arms):
    """Require every listed choice to be graded on that event, endpoint by endpoint."""
    rows = np.stack([g["decisions"][arm] for arm in ("first", *arms)])
    grades = {}
    for name, y in g["grades"].items():
        valid = np.isfinite(y[rows]).all(axis=0)
        z = np.full(y.shape, np.nan)
        good = rows[:, valid]
        z[good] = y[good]
        grades[name] = z
    return dict(g, grades=grades)


def _graded(g, arm, outcome):
    a, b = (g["decisions"][k] for k in ("first", arm))
    known = np.isfinite(g["grades"][outcome])
    return int(((a != b) & known[a] & known[b]).sum())


def _arm(games, arm):
    change = comparison(games, arm)
    result = dict(changed=change, all=comparison(games, arm, "all"), graded_by_match={})
    for suffix in ("", "_early", "_late"):
        keys = [name + suffix for name in ENDPOINTS]
        counts = {k: [_graded(g, arm, k) for g in games] for k in keys}
        result["graded_by_match"].update(counts)
        prefix = suffix[1:] + "_" if suffix else ""
        enough = (len(games) == 7 and min(change["by_match"]) >= 10
                  and all(min(counts[k]) >= 10 for k in keys))
        passed = enough and screen(change, suffix)
        result[prefix + "adequate"] = enough
        result[prefix + "screen"] = passed
        result[prefix + "status"] = ("descriptive" if len(games) == 1 else
                                      "inconclusive" if not enough else "passed" if passed else "failed")
    return result


def _block(games, detailed=True):
    support = {k: sum(g["status"].get(k, 0) for g in games)
               for k in sorted(set().union(*(g["status"] for g in games)))}
    old = [dict(g, decisions=dict(g["decisions"], primary=g["decisions"]["old_relative"]))
           for g in games]
    out = dict(matches=[g["mid"] for g in games], support=support,
               menus=sum(len(g["size"]) for g in games),
               eligible=sum(int((g["size"] > 1).sum()) for g in games),
               factual=factual.evaluate(games), old_relative_switches=factual.evaluate(old)["switches"],
               policies={arm: _arm(games, arm) for arm in ARMS},
               direct={scope: comparison(games, "primary", scope, base="old_relative")
                       for scope in ("changed", "all")})
    if detailed:
        for label, arms in (("joint", ("primary", "old_relative")), ("joint_all_policies", ARMS)):
            joint = [_joint(g, arms) for g in games]
            out[label] = {arm: comparison(joint, arm, "all") for arm in arms}
            out[label]["direct"] = comparison(joint, "primary", "all", base="old_relative")
    return out


def _timing_delta(pairs, arm, base):
    """Early minus marker policy effect on the same events with all four grades."""
    result = {}
    for endpoint in pairs[0]["marker"]["grades"]:
        differences, counts = [], []
        for pair in pairs:
            effects = []
            for t in TIMES:
                g = pair[t]
                y, c = g["grades"][endpoint], g["decisions"]
                effects.append(y[c[arm]].astype(float) - y[c[base]].astype(float))
            shift = effects[1] - effects[0]
            known = np.isfinite(shift)
            differences.append(int(shift[known].sum()))
            counts.append(int(known.sum()))
        n = sum(counts)
        result[endpoint] = dict(graded=n, by_match=counts,
                                delta_pp=100 * sum(differences) / n if n else None,
                                ci95_pp=rate_interval(differences, counts))
    return result


def _plain(value):
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def summarize(games):
    """Summarize one fixed cohort. Keep release timing distinct from travel-time shifts."""
    if not games or len({pair["marker"]["mid"] for pair in games}) != len(games):
        raise ValueError("Expected distinct matches")
    common = [_common(pair) for pair in games]
    result = {t: _block([pair[t] for pair in games]) for t in TIMES}
    result["by_game"] = {str(pair["marker"]["mid"]): {t: _block([pair[t]], False) for t in TIMES}
                         for pair in games}
    matched = {t: _block([pair[t] for pair in common]) for t in TIMES}
    shifts = {arm: _timing_delta(common, arm, "first") for arm in ARMS}
    shifts["direct"] = _timing_delta(common, "primary", "old_relative")
    matched["early_minus_marker_pp"] = shifts
    result["common"] = matched
    result["notes"] = [
        "Marker and early are separate release cutoffs. Endpoint suffixes early and late shift "
        "each projected trip by two frames at that cutoff.",
        "Geometry uses percentage points. Positive favors the named policy over minimum risk. "
        "Direct compares primary minus old_relative. Changed in direct means disagreements.",
        "Joint requires grades for minimum risk, primary and old_relative. Joint_all_policies "
        "also requires soft. Each endpoint has its own denominator.",
        "Screen requires seven games, ten switches and ten paired grades per game on each "
        "primary endpoint. One-game summaries are descriptive. Single-game bootstrap "
        "endpoints are degenerate and cannot quantify between-game uncertainty.",
        "Common matches multi-option events between release cutoffs, keeping each original "
        "menu intact. It matches recorded attempts independently. Timing deltas use all "
        "common decisions graded under both policies at both cutoffs.",
        "Factual rates are fractions. Factual switches refer to primary. Old_relative_switches "
        "uses the simple veto on the same proposals. Missing means no supported known attempt "
        "in that population. Recorded movements cannot establish unplayed pass outcomes.",
    ]
    return _plain(result)
