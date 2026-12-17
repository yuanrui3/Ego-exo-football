"""Chronological receiver-choice comparison on the original six fit/three development games."""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "2"

import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "p2"))
from run import ARCHIVE, ROLE_GROUPS, observe, sha
from src.skillcorner_io import load_or_build_match_cache

CONFIG = json.loads((HERE / "protocol.json").read_text())
STAGES = [("pooled", 1.), ("role", 25.), ("team_role", 25.), ("player", 50.)]


def collect(mid, checksums, traits):
    directory = ARCHIVE / "private/raw/matches" / str(mid)
    event_file = directory / f"{mid}_dynamic_events.csv"
    cache = ARCHIVE / f"private/cache/matches/{mid}.npz"
    if not cache.is_file() or sha(event_file) != checksums["match_events_sha256"][str(mid)]:
        raise ValueError(f"Missing cached tracking or altered events for {mid}")
    match = json.loads((directory / f"{mid}_match.json").read_text(encoding="utf8"))
    roster = {p["id"]: p for p in match["players"]}
    meta, periods = load_or_build_match_cache(mid)
    lookup = {str(pid): j for j, pid in enumerate(meta.player_ids)}
    rows, counts = [], Counter()
    with event_file.open(encoding="utf8", newline="") as f:
        for ev in csv.DictReader(f):
            if ev["event_type"] != "player_possession" or ev["end_type"] != "pass":
                continue
            actor, target = lookup.get(ev["player_id"]), lookup.get(ev["player_targeted_id"])
            if actor is None:
                continue
            pid = int(meta.player_ids[actor])
            p = roster[pid]
            role = p["player_role"] or {}
            if role.get("position_group") not in ROLE_GROUPS or role.get("acronym") in ("GK","SUB","",None):
                continue
            period = int(ev["period"])
            if (target is None or target == actor or ev["pass_outcome"] not in ("successful","unsuccessful")
                    or meta.team_ids[actor] != meta.team_ids[target] or period not in periods):
                continue
            pt = periods[period]
            fi = int(ev["frame_end"]) - pt.start_frame
            if not 10 <= fi < pt.n_frames:
                continue
            counts["eligible"] += 1
            if not pt.is_detected[actor, fi] or not np.isfinite(pt.xy[actor, fi]).all():
                continue
            state = observe(meta, pt, actor, fi)
            team = meta.team_ids == meta.team_ids[actor]
            ids = np.flatnonzero(team & state["known_now"] & (np.arange(len(team)) != actor))
            if len(ids) < 2 or not np.any(~team & state["known_now"]):
                continue
            counts["issued"] += 1
            if target not in ids:
                continue
            counts["target_known"] += 1
            t = traits[pid]
            if p.get("birthday"):
                t["birthday"].add(p["birthday"])
            t["names"].add((p.get("first_name", ""), p.get("last_name", "")))
            t["roles"].add(role["position_group"])
            t["acronyms"].add(role["acronym"])
            t["teams"].add(p["team_id"])
            t["match_n"][mid] += 1
            origin = state["ego_pos"]
            age = state["age_s_now"][ids]
            estimated = state["last_xy"][ids] + state["last_vel"][ids] * age[:, None]
            delta = estimated - origin
            features = np.column_stack((np.linalg.norm(delta,axis=1)/20, delta[:,0]/20,
                                        np.abs(delta[:,1])/20, age/5, (estimated[:,1] * origin[1]) > 0))
            teamrole = (int(p["team_id"]), role["position_group"])
            ties = [hashlib.sha256(f"20261214/{mid}/{period}/{fi}/{meta.player_ids[j]}".encode()).digest() for j in ids]
            rows.append(dict(mid=mid, pooled=0, role=role["position_group"], team_role=teamrole, player=pid,
                             features=np.clip(features,-3,3), ties=np.argsort(np.asarray(ties, dtype="S32"), kind="stable"),
                             target=int(np.flatnonzero(ids==target)[0])))
    return rows, dict(date=match["date_time"], coverage=dict(counts))


def encode(rows):
    sizes = np.array([len(r["features"]) for r in rows])
    start = np.r_[0, np.cumsum(sizes[:-1])]
    targets = start + np.array([r["target"] for r in rows])
    return np.vstack([r["features"] for r in rows]), sizes, start, targets


def distribution(logits, sizes, start):
    maxima = np.maximum.reduceat(logits, start)
    exp = np.exp(logits-np.repeat(maxima,sizes))
    return exp / np.repeat(np.add.reduceat(exp,start),sizes)


def fit_stage(rows, stage, l2, prev, data):
    x, sizes, start, target = data
    keys = {key: i for i, key in enumerate(dict.fromkeys(r[stage] for r in rows))}
    group = np.repeat(np.array([keys[r[stage]] for r in rows]), sizes)
    def objective(flat):
        beta = flat.reshape(len(keys), x.shape[1])
        pred = distribution(prev + np.sum(x * beta[group],axis=1), sizes, start)
        loss = -np.sum(np.log(np.maximum(pred[target], 1e-300))) + .5*l2*(flat @ flat)
        residual = pred.copy()
        residual[target] -= 1
        grad = np.array([np.bincount(group,weights=residual*feature,minlength=len(keys)) for feature in x.T]).T
        return loss, grad.ravel()+l2*flat
    fit = minimize(objective, np.zeros(len(keys)*x.shape[1]), method="L-BFGS-B", jac=True,
                   options=dict(maxiter=200, ftol=1e-12))
    if not fit.success:
        raise ValueError(f"Optimizer {stage}: {fit.message}")
    weights = fit.x.reshape(len(keys), x.shape[1])
    return {key: weights[i] for key,i in keys.items()}


def add_stage(rows, stage, weights, data):
    x, sizes, _, _ = data
    zeros = np.zeros(x.shape[1])
    coeffs = np.vstack([weights.get(r[stage],zeros) for r in rows])
    return np.sum(x * np.repeat(coeffs,sizes,axis=0),axis=1)


def score(rows, data, logits):
    _, sizes, starts, targets = data
    loss = -np.log(distribution(logits,sizes,starts)[targets])
    values = []
    for r, start, size, nll in zip(rows,starts,sizes,loss,strict=True):
        ties = r["ties"]
        order = ties[np.argsort(-logits[start:start+size][ties], kind="stable")]
        rank = int(np.flatnonzero(order==r["target"])[0])+1
        values.append([float(rank == 1), 1./rank, float(nll)])
    return np.array(values)


def average(results, mask):
    if not np.any(mask):
        return {"n":0}
    return dict(n=int(np.sum(mask)), **{stage:dict(zip(("top1","mrr","nll"), arr[mask].mean(axis=0)))
                                      for stage, arr in results.items()})


def main():
    start = time.perf_counter()
    split = json.loads((ARCHIVE/"protocol.json").read_text())["cohort_split"]
    fit_ids, dev_ids = CONFIG["fit"], CONFIG["dev"]
    if fit_ids != split["fit"] or dev_ids != split["development"] or len(set(fit_ids+dev_ids)) != 9:
        raise ValueError("Unexpected split")
    checksums = json.loads((ARCHIVE/"results/source_checksums.json").read_text())
    traits = defaultdict(lambda: dict(birthday=set(), names=set(), roles=set(), acronyms=set(), teams=set(), match_n=Counter()))
    batches, matches = {}, {}
    for mid in fit_ids+dev_ids:
        batches[mid], matches[mid] = collect(mid, checksums, traits)
    if max(matches[m]["date"] for m in fit_ids) >= min(matches[m]["date"] for m in dev_ids):
        raise ValueError("Fit/dev dates overlap")
    if any(len(t["birthday"])>1 for t in traits.values()):
        raise ValueError("Conflicting birthdays attached to the same provider ID")
    fit = [r for m in fit_ids for r in batches[m]]
    dev = [r for m in dev_ids for r in batches[m]]
    fit_people = {r["player"] for r in fit}
    dev_people = {r["player"] for r in dev}
    if not fit_people & dev_people:
        raise ValueError("No repeated player to personalize")
    fit_data, dev_data = encode(fit), encode(dev)
    fit_logits, dev_logits = np.zeros(len(fit_data[0])), np.zeros(len(dev_data[0]))
    results = {}
    for stage, l2 in STAGES:
        coeffs = fit_stage(fit,stage,l2,fit_logits,fit_data)
        fit_logits += add_stage(fit,stage,coeffs,fit_data)
        dev_logits += add_stage(dev,stage,coeffs,dev_data)
        results[stage] = score(dev,dev_data,dev_logits)
    mid = np.array([r["mid"] for r in dev])
    player = np.array([r["player"] for r in dev])
    fit_games = {pid: sum(m in t["match_n"] for m in fit_ids) for pid,t in traits.items()}
    fit_n = {pid: sum(t["match_n"][m] for m in fit_ids) for pid,t in traits.items()}
    known = np.array([fit_games[p] for p in player])
    contexts = defaultdict(set)
    for r in fit:
        contexts[r["player"]].add(r["team_role"])
    same_context = np.array([r["team_role"] in contexts[r["player"]] for r in dev])
    sections = {"all": np.ones(len(dev),bool),"cold_player":known==0,"one_fit_game":known==1,
                "multi_fit_game":known>=2,"warm_any":known>0,"warm_same_team_role":same_context,
                "warm_new_team_role":(known>0)&~same_context}
    per_match = {m:average(results,mid==m) for m in dev_ids}
    changes = results["player"] - results["team_role"]
    match_boot = []
    for sample in itertools.product(dev_ids, repeat=len(dev_ids)):
        match_boot.append(np.concatenate([changes[mid==m] for m in sample]).mean(axis=0))
    per_player = []
    for i,pid in enumerate(sorted(traits),1):
        t = traits[pid]
        dev_games = [m for m in dev_ids if m in t["match_n"]]
        deltas = [float(changes[(mid==m)&(player==pid),1].mean()) for m in dev_games]
        per_player.append(dict(anonymous_player=i,fit_games=fit_games[pid],fit_choices=fit_n[pid],dev_games=len(dev_games),
                               dev_choices=int(np.sum(player==pid)),teams=len(t["teams"]),role_groups=len(t["roles"]),
                               positions=len(t["acronyms"]), dev_player_minus_team_role_mrr=
                               float(changes[player==pid,1].mean()) if dev_games else None,
                               observed_game_delta_range=[min(deltas),max(deltas)] if len(deltas)>1 else None))
    repeat = [t for t in traits.values() if len(t["match_n"])>1]
    identity = dict(players_fit=len(fit_people),players_dev=len(dev_people),warm_players=len(fit_people&dev_people),
                    cold_players=len(dev_people-fit_people),repeat_ids=len(repeat),cross_team=sum(len(t["teams"])>1 for t in repeat),
                    cross_role_group=sum(len(t["roles"])>1 for t in repeat),cross_position=sum(len(t["acronyms"])>1 for t in repeat),
                    missing_birthday=sum(not t["birthday"] for t in repeat),conflicting_birthdates=0,
                    name_spelling_variants=sum(len(t["names"])>1 for t in repeat))
    out = dict(fit=fit_ids,development=dev_ids,identity=identity,match_coverage=matches,per_match=per_match,
               subgroups={name:average(results,mask) for name,mask in sections.items()},
               paired_player_minus_team_role=dict(metrics=["top1","mrr","nll"],mean=changes.mean(axis=0).tolist(),
                                                  match_bootstrap_95=np.quantile(match_boot,[.025,.975],axis=0).tolist()),
               per_player=per_player,seconds=time.perf_counter()-start,protocol_sha256=sha(HERE/"protocol.json"))
    (HERE/"metrics.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
