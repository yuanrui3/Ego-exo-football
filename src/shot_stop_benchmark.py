"""Fit/freeze/development runner. No learned component; provider data is evaluator-only."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from . import goalkeeper_real_geometry as rg
from . import shot_stop_extraction as ext
from . import shot_stop_physics as physics

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = {"base": {}, "reach_low": {"radius": 0.75}, "drag_low": {"drag": 0.25},
            "latency_high": {"latency": 0.24}, "half_step": {"dt": 0.005}}
ORDER = ("hold", "time_to_ball", "shot_line")
SUPPORT = {"fit_on_target": 30, "dev_on_target": 20, "dev_120s_blocks": 10,
           "replay_correct_fraction": 0.70, "min_oracle_gain_per_100": 3.0}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def get(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def put(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_suffix(".tmp")
    with tmp.open("x", encoding="utf-8") as f:
        json.dump(obj, f, allow_nan=False, sort_keys=True, indent=2)
    tmp.replace(path)


def code_hashes():
    files = ("shot_stop_extraction", "shot_stop_benchmark", "shot_stop_physics",
             "goalkeeper_real_geometry", "goalkeeper_release_decision", "goalkeeper_counterfactual",
             "goalkeeper_tracking_pilot", "player_centric_visibility")
    return {f: digest(ROOT / "src" / (f+".py")) for f in files}


def register(run, roots):
    put(run/"protocol.json", {
        "inputs": {k: str(v.resolve(strict=True)) for k,v in roots.items()},
        "source_sha256": code_hashes(), "fit": ext.FIT, "development": ext.DEV,
        "population": "all nested ShotAtGoal annotations; primary = SavedShot or SuccessfulShot",
        "online": "25 Hz, goal at x=0, finite 7-frame live ball/height prefix, "
                  "3-frame velocity innovation; extrapolated goal y within +/-10 m. Keeper and ball only; "
                  "other players entirely hidden at decision, not a reconstruction of actual keeper vision. "
                  "First satisfying end-of-window frame is the cutoff; 20-frame cooldown per defending team.",
        "association": "unique team/section; calculated frame +/-15 frames and onset within 3 frames of "
                       "verified shooter-ball distance <=1.5m. All conflicting links rejected. No time fallback.",
        "selection": "fewest goals with unresolved counted adverse on ALL linked on-target fit shots; "
                     "ties broken in listed order", "policy_order": ORDER,
        "simulation": "all policies and deterministic finite menu on same initial state; unresolved adverse primary "
                      "and nonadverse sensitivity. Observed-keeper replay uses only provider save/goal as truth; "
                      "off_target is NOT a correct save. No alternative move is factual.",
        "variants": VARIANTS, "gates": SUPPORT, "advancement": "all support and fidelity gates AND primary "
            "oracle gain >=3 per 100 with conditional block lower95 >0; never a deployment criterion.",
        "interval": "2000 paired resamples of within-match 120s blocks weighted by shots, seed 20261201; "
                    "conditional on reused M02, not across-match 95% inference; no interval for <2 blocks",
        "leak_check": "rebuild selection/state and recommendation from truncated data on every linked alert",
        "no_training": True})


def verify(run):
    p = get(run/"protocol.json")
    if p["source_sha256"] != code_hashes() or p["fit"] != list(ext.FIT) or p["development"] != list(ext.DEV):
        raise ValueError("protocol/source mismatch")
    return {k: Path(v) for k,v in p["inputs"].items()}


def score_match(match, role, paths):
    inputs = {k: digest(v) for k,v in paths.items()}
    denses = rg.densify(rg.load_cache(paths["tracking"]))
    sheet = get(paths["sheet"])
    box = get(paths["box"])["rows"]
    outside = get(paths["outside"])["episodes"]
    rows, streams = ext.link_match(denses, sheet, ext.provider_rows(paths["events"]), box, outside)
    old_links = {r["legacy_id"]: r for r in rows if "legacy_id" in r}
    old_audit = []
    for old in box:
        d = denses[old["section"]]
        t, = [team for team in sheet["keepers"] if rg._short(team) == old["team"]]
        j, sign = ext.context(d, sheet, t)
        ep = rg.Episode(old["episode_id"], match, d.name, old["team"], old["frame"], 0, old["status"])
        obs = rg.observed_involvement(d, ep, {"keeper_index": j, "sign": sign, "team": t})["class"]
        row = old_links.get(old["episode_id"], {})
        old_audit.append({"id":old["episode_id"], "class":obs, "status":old["status"],
                          "provider":row.get("outcome","unlinked"), "new":row.get("reason","unlinked")})
    alerts = [{"section": n, "team": rg._short(t), "frame": f, "status": status}
              for (n,t), st in streams.items() if st for f,status in st["alerts"].items()]
    for r in rows:
        if r["reason"] != "retained":
            continue
        d = denses[r["section"]]
        f = r["cutoff"]
        st = streams[r["section"],r["defence"]]
        state = ext.state_at(st, f)
        prefix = rg.DenseSection(d.name, d.start, d.ball[:f+1], d.ball_z[:f+1], d.status[:f+1],
                                 d.persons, d.teams, d.xy[:, :f+1])
        j, sign = ext.context(prefix, sheet, r["defence"])
        pg, pa = ext.causal_arrays(prefix, j, sign)
        rearmed = -10**9
        for ff in np.flatnonzero(np.logical_and.reduce(list(pg.values()))):
            if ff-rearmed >= 20:
                rearmed = int(ff)
        pstate = ext.state_at({"arrays": pa}, f)
        if rearmed != f or pstate != state or physics.recommend(pstate) != physics.recommend(state):
            raise AssertionError("policy or detection depends on future frames")
        # Evaluator-only measured keeper path; no measured ball future in the planner.
        path = rg.to_goal_frame(d.xy[j, f:f+51], sign)
        r["scores"] = {name: physics.evaluate(state, path, **params) for name,params in VARIANTS.items()}
        r["prefix_check"] = True
        r["onset_offset_frames"] = r["absolute_cutoff"]-ext.K-r["frame"]
    return {"match": match, "role": role, "input_sha256": inputs, "rows": rows, "alerts": alerts,
            "legacy_audit": old_audit,
            "minutes_live": sum(int((d.status == 1).sum()) for d in denses.values())/(rg.FPS*60),
            "legacy_inside_raw": dict(Counter(r["status"] for r in box)),
            "legacy_inside_covered": sum(r["covered"] for r in box)}


def subset(units):
    return [(u["match"], r) for u in units for r in u["rows"] if r["reason"] == "retained"
            and r["outcome"] in ext.TARGET]


def adverse(label, unresolved=True):
    if label not in ("goal", "off_target", "save", "unresolved"):
        raise ValueError(f"unknown simulated label {label!r}")
    return int(label == "goal" or (unresolved and label == "unresolved"))


def sim_label(s, policy):
    return s["actions"][s["policies"][policy]]


def select(units):
    rows = subset(units)
    if not rows:
        raise ValueError("no fit provider-on-target alerts; comparator selection unsupported")
    counts = {p: sum(adverse(sim_label(r["scores"]["base"], p)) for _, r in rows) for p in ORDER}
    return {"n": len(rows), "adverse": counts, "selected": min(ORDER, key=counts.__getitem__)}


def uncertainty(pairs):
    blocks = {}
    for block, delta in pairs:
        tot, n = blocks.get(block, (0,0))
        blocks[block] = (tot+delta,n+1)
    g = np.asarray(list(blocks.values()), dtype=float)
    if len(g) < 2:
        return None
    ix = np.random.default_rng(20261201).integers(len(g), size=(2000, len(g)))
    sums = g[ix].sum(axis=1)
    return (np.quantile(100*sums[:,0]/sums[:,1], [.025,.975])).tolist()


def diagnostics(units, comparator, variant="base", unresolved=True):
    rows = subset(units)
    hist = {p: Counter() for p in ORDER}
    confusion, pairs, mixed = Counter(), [], 0
    for m, r in rows:
        s = r["scores"][variant]
        confusion[(r["outcome"], s["replay"])] += 1
        for p in ORDER:
            hist[p][sim_label(s,p)] += 1
        costs = [adverse(v, unresolved) for v in s["actions"].values()]
        mixed += min(costs) != max(costs)
        pairs.append((m+":"+r["block"], adverse(sim_label(s,comparator), unresolved)-min(costs)))
    correct = confusion["SavedShot","save"] + confusion["SuccessfulShot","goal"]
    gain = sum(x for _,x in pairs)
    ref = sum(n*adverse(c, unresolved) for c,n in hist[comparator].items())
    return {"n": len(rows), "blocks": len({b for b,_ in pairs}), "policies": hist,
            "replay_confusion": {k+"->"+v: n for (k,v),n in confusion.items()}, "correct": correct,
            "mixed_actions": mixed, "best_simple_adverse": ref, "oracle_adverse": ref-gain,
            "gain_count": gain, "gain_per_100": 100*gain/len(rows) if rows else None,
            "ci95": uncertainty(pairs)}


def attrition(units):
    rows = [r for u in units for r in u["rows"]]
    alerts = Counter(a["status"] for u in units for a in u["alerts"])
    def counts(group):
        return {key: Counter(r[key] for r in group) for key in ("reason", "legacy", "outside", "outcome")}
    linked = [r for r in rows if r["reason"] == "retained"]
    offsets = [r["onset_offset_frames"] for r in linked]
    old = [a for u in units for a in u["legacy_audit"]]
    return {"n": len(rows), "all": counts(rows), "on_target": counts([r for r in rows if r["outcome"] in ext.TARGET]),
            "provider_inside": counts([r for r in rows if r["inside_box"] == "true"]),
            "linked_outcomes": Counter(r["outcome"] for r in linked), "alert_status": alerts,
            "legacy_x_new": Counter(r["legacy"]+" -> "+r["reason"] for r in rows),
            "minutes_live": sum(u["minutes_live"] for u in units),
            "onset_offset_frames_q0_q50_q100": np.quantile(offsets,[0,.5,1]).tolist() if offsets else None,
            "legacy_keeper_and_goal_proxies": Counter("|".join((a["status"], a["class"], a["provider"], a["new"]))
                                                      for a in old if a["class"] in ("keeper","goal")),
            "legacy_inside_covered": sum(u["legacy_inside_covered"] for u in units),
            "legacy_inside_raw": sum((Counter(u["legacy_inside_raw"]) for u in units), Counter())}


def stage(run, phase):
    roots = verify(run)
    freeze_path = run/"freeze.json"
    if phase == "development":
        frozen = get(freeze_path)
        if frozen["protocol_sha256"] != digest(run/"protocol.json") or any(
                digest(run/(m+".json")) != h for m,h in frozen["fit_sha256"].items()):
            raise ValueError("frozen receipt mismatch")
    matches = ext.FIT if phase == "fit" else ext.DEV
    units = []
    for m in matches:
        paths = ext.paths_for(m, phase, **roots)
        file = run/(m+".json")
        if file.exists():
            u = get(file)
            if u["input_sha256"] != {k: digest(v) for k,v in paths.items()} or u["protocol_sha256"] != digest(run/"protocol.json"):
                raise ValueError(f"stale checkpoint: {m}")
        else:
            u = score_match(m, phase, paths)
            u["protocol_sha256"] = digest(run/"protocol.json")
            put(file, u)
        units.append(u)
        print(m, "provider", len(u["rows"]), "linked", sum(r["reason"]=="retained" for r in u["rows"]),
              "primary", len(subset([u])), flush=True)
    if phase == "fit":
        selection = {**select(units), "protocol_sha256": digest(run/"protocol.json"),
                     "fit_sha256": {m: digest(run/(m+".json")) for m in matches}}
        if not freeze_path.exists():
            put(freeze_path, selection)
        elif get(freeze_path) != selection:
            raise ValueError("fit selection changed")
    else:
        fit = [get(run/(m+".json")) for m in ext.FIT]
        c = frozen["selected"]
        summary = {"comparator": frozen, "gates": SUPPORT, "protocol_sha256": digest(run/"protocol.json")}
        for k, us in [("fit",fit), ("development",units)] + [(u["match"],[u]) for u in fit+units]:
            summary[k] = {"attrition": attrition(us), "diagnostics": {v: diagnostics(us,c,v) for v in VARIANTS},
                          "unresolved_nonadverse": diagnostics(us,c,unresolved=False)}
        dest = run/"all_results_summary.json"
        if not dest.exists():
            put(dest, summary)
        elif get(dest) != summary:
            raise ValueError("result drift")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("register","fit","development"))
    parser.add_argument("--run", required=True, type=Path)
    for k in ("cache","events","box","outside"):
        parser.add_argument("--"+k, type=Path)
    args = parser.parse_args()
    if args.phase == "register":
        roots = {k: getattr(args,k) for k in ("cache","events","box","outside")}
        if not all(roots.values()) or args.run.exists():
            parser.error("registration requires four input directories and a new output directory")
        register(args.run, roots)
    else:
        stage(args.run, args.phase)


if __name__ == "__main__":
    main()
