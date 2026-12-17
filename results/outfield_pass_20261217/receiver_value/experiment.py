"""Development evaluation of attacking continuations and paired recommendation changes."""
from collections import Counter
from itertools import product
import json
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
from context_features import ENDS, FIELDS, HERE, SPEC, forecast, grade, np
from outcomes import continuation, possession_links
from run import ARCHIVE, ROLE_GROUPS, WORK, load_or_build_match_cache, sha
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SOURCE = WORK / "raw_margin_external"
sys.path.insert(0, str(SOURCE))
from summarize import read_lock, score_row

ARMS = ("frozen", "depth", *ENDS)
LOCK = json.loads((WORK / "research_20261214/p0/baseline_lock.json").read_bytes())["sha256_inventory"]


def check(path):
    key = path.relative_to(WORK).as_posix()
    if sha(path) != LOCK[key]["sha256"]:
        raise ValueError(f"Archived input changed: {key}")


def collect(mid):
    directory = ARCHIVE / f"private/raw/matches/{mid}"
    info = directory / f"{mid}_match.json"
    events = directory / f"{mid}_dynamic_events.csv"
    for path in (info, events, ARCHIVE / f"private/cache/matches/{mid}.npz"):
        check(path)
    meta, periods = load_or_build_match_cache(mid)
    links = possession_links(events)
    roles = {p["id"]: p["player_role"] or {} for p in json.loads(info.read_bytes())["players"]}
    lookup = {str(pid): j for j, pid in enumerate(meta.player_ids)}
    counts, reasons = Counter(), Counter()
    rows = []
    for link in links.values():
        row = link[0]
        if row["end_type"] != "pass" or row["player_id"] not in lookup:
            continue
        role = roles[int(row["player_id"])]
        if role.get("position_group") not in ROLE_GROUPS or role.get("acronym") in ("GK", "SUB", "", None):
            continue
        counts["outfield_attempts"] += 1
        if row["pass_outcome"] not in ("successful", "unsuccessful") or row["player_targeted_id"] not in lookup:
            counts["other_or_missing"] += 1
            continue
        pt = periods[int(row["period"])]
        actor, j = lookup[row["player_id"]], lookup[row["player_targeted_id"]]
        frame = int(row["frame_end"]) - pt.start_frame
        if not 10 <= frame < pt.n_frames or meta.team_ids[actor] != meta.team_ids[j] or actor == j:
            counts["invalid_prefix_or_team"] += 1
            continue
        features = forecast(meta, pt, actor, frame, [j])
        if j not in features:
            counts["unsupported"] += 1
            continue
        label, reason = continuation(link, meta, pt)
        reasons[reason] += 1
        if label is None:
            counts["unresolved"] += 1
            continue
        # This post-hoc diagnostic checks the usefulness of the geometric grade
        # on played passes. It never determines inclusion or enters fitting.
        observed = grade(meta, pt, actor, frame, j) if mid in SPEC["development"] else None
        rows.append((features[j], label, row["pass_outcome"] == "successful", observed))
    counts["labeled"] = len(rows)
    if sum(counts.values()) != 2 * counts["outfield_attempts"]:
        raise ValueError("Attempt attrition mismatch")
    return rows, dict(flow=counts, outcomes=reasons), (meta, periods, lookup)


def fit(rows):
    features, labels, _, _ = zip(*rows)
    x = np.stack(features)
    models = {}
    for name, end in ENDS.items():
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1, solver="lbfgs", max_iter=1000))
        model.fit(x[:, :end], labels)
        if model[-1].n_iter_.max() >= 1000:
            raise ValueError("Model failed to converge")
        models[name] = model
    return models


def predict(models, x):
    return {k: model.predict_proba(x[:, :ENDS[k]])[:, 1] for k, model in models.items()}


def factual(rows, models):
    features, labels, complete, observed = zip(*rows)
    opportunity = np.array([-1 if v is None else int(v["opportunity"]) for v in observed])
    return dict(y=np.array(labels), completed=np.array(complete), opportunity=opportunity,
                **predict(models, np.stack(features)))


def diagnostic(batches):
    """Post-hoc description of the same predictions, without policy selection."""
    y = np.concatenate([b["y"] for b in batches])
    completed = np.concatenate([b["completed"] for b in batches]).astype(bool)
    opportunity = np.concatenate([b["opportunity"] for b in batches])
    # A second pass cannot follow an incompletion. Check whether the original
    # rankings still discriminate on the successful subset, without refitting.
    out = {"completed_only": dict(n=int(completed.sum()), positive=int(y[completed].sum()),
                                  ap={k: float(average_precision_score(
                                      y[completed], np.concatenate([b[k] for b in batches])[completed]
                                  )) for k in ENDS})}
    for name, grade_value in (("with_opportunity", 1), ("without_opportunity", 0), ("ungraded", -1)):
        keep = opportunity == grade_value
        out[name] = dict(n=int(keep.sum()), positive=int(y[keep].sum()))
    for name in ENDS:
        ranked = Counter()
        for batch in batches:
            top = np.argsort(-batch[name], kind="stable")[:len(batch["y"]) // 5]
            ranked.update(n=len(top), productive=int(batch["y"][top].sum()),
                          first_completed=int(batch["completed"][top].sum()))
        out[name] = ranked
    return out


def factual_metrics(data):
    y = data["y"]
    scores = dict(n=len(y), positive=int(y.sum()), prevalence=float(y.mean()))
    for k in ENDS:
        scores[k] = dict(ap=float(average_precision_score(y, data[k])),
                         brier=float(np.mean((data[k] - y) ** 2)),
                         log_loss=float(log_loss(y, data[k], labels=[0, 1])))
    return scores


def choose(features, first, risks, projected, models):
    # No outcome, full tracking or provider-target information crosses this boundary.
    fallback = {k: first for k in ARMS}
    if first not in features:
        return fallback, "unsupported_first"
    other = [j for j in features if j != first]
    if not other:
        return fallback, "unsupported_others"
    clear = [j for j in other if projected[j] > SPEC["radius_m"]]
    if not clear:
        return fallback, "no_clear_alternative"
    ids = [first] + [j for j in clear if risks[j] <= risks[first] + SPEC["max_risk_delta"]]
    if len(ids) == 1:
        return fallback, "risk_gap"
    x = np.stack([features[j] for j in ids])
    scores = predict(models, x)
    scores["depth"] = x[:, FIELDS.index("receiver_x")]
    return dict(frozen=first, **{k: ids[int(np.argmax(v))] for k, v in scores.items()}), "comparable"


def replay(mid, data, lock, models):
    meta, periods, lookup = data
    path = SOURCE / f"private/{mid}.jsonl"
    check(path)
    flow, decisions = Counter(), []
    with path.open(encoding="utf8") as stream:
        for row in map(json.loads, stream):
            if not score_row(row, lock["cutoff_m"])["issued"]:
                continue
            flow["issued"] += 1
            if row["role_group"] != "outfield":
                continue
            flow["outfield"] += 1
            pt = periods[row["period"]]
            fi = row["frame"] - pt.start_frame
            actor = lookup[str(row["passer_id"])]
            menu = {lookup[str(o["player_id"])]: o for o in row["options"]}
            first = lookup[str(row["chosen_player_id"])]
            candidates = forecast(meta, pt, actor, fi, menu.keys())
            risks = {j: o["risk"] for j, o in menu.items()}
            projected = {j: o["clearance_cv_m"] for j, o in menu.items()}
            picks, status = choose(candidates, first, risks, projected, models)
            flow[status] += 1
            # Only evaluate after all arms have made a selection. Safety uses all 772
            # first-lane grades even when the second tracking horizon is incomplete.
            grades = {j: grade(meta, pt, actor, fi, j) for j in set(picks.values())}
            for j, g in grades.items():
                if menu[j]["blocked"] is None or (g is not None and g["clear"] == menu[j]["blocked"]):
                    raise ValueError("First-lane grade missing or inconsistent")
            common = all(g is not None for g in grades.values())
            flow["all_grades"] += int(common)
            decision = {}
            for arm, j in picks.items():
                decision[arm] = dict(pick=j, clear=not menu[j]["blocked"], risk=risks[j])
                if common:
                    decision[arm].update(grades[j])
            decisions.append(decision)
    if flow["issued"] != lock["by_match"][str(mid)]["issued"]:
        raise ValueError("Frozen count mismatch")
    return decisions, flow


def paired(rows, arm, base="frozen"):
    result = dict(n=len(rows))
    if not rows:
        return result
    common = [row for row in rows if "opportunity" in row[arm]]
    result["graded"] = len(common)
    for metric in ("clear", "opportunity", "outlet"):
        subset = rows if metric == "clear" else common
        if not subset:
            continue
        b = np.array([d[base][metric] for d in subset], bool)
        a = np.array([d[arm][metric] for d in subset], bool)
        result[metric] = dict(baseline=int(b.sum()), candidate=int(a.sum()),
                              gained=int((a & ~b).sum()), lost=int((b & ~a).sum()),
                              delta_pp=float(100 * (a.mean() - b.mean())))
    for k in ("risk", "depth_m", "space_m", "gap_lost_m"):
        subset = rows if k == "risk" else common
        if subset:
            result["mean_delta_" + k] = float(np.mean([r[arm][k] - r[base][k] for r in subset]))
    return result


def summaries(rows):
    result = {}
    for arm in ARMS[1:]:
        switches = [r for r in rows if r["frozen"]["pick"] != r[arm]["pick"]]
        result[arm] = dict(all=paired(rows, arm), changed=paired(switches, arm))
    result["full_vs_position"] = paired(rows, "full", "position")
    return result


def pooled_factual(batches):
    return factual_metrics({k: np.concatenate([b[k] for b in batches]) for k in batches[0]})


def resample(batches, decisions):
    values = {}
    for indices in product(range(3), repeat=3):
        f = pooled_factual([batches[i] for i in indices])
        rows = [r for i in indices for r in decisions[i]]
        changed = [r for r in rows if r["full"]["pick"] != r["frozen"]["pick"]]
        for metric in ("brier", "ap"):
            values.setdefault(metric + "_vs_position", []).append(f["full"][metric] - f["position"][metric])
        for label, subset, base, metric in [
            ("opportunity_pp", rows, "frozen", "opportunity"),
            ("opportunity_vs_position_pp", rows, "position", "opportunity"),
            ("clear_pp", rows, "frozen", "clear"),
            ("changed_clear_pp", changed, "frozen", "clear"),
            ("changed_opportunity_pp", changed, "frozen", "opportunity"),
        ]:
            summary = paired(subset, "full", base)
            if metric in summary:
                values.setdefault(label, []).append(summary[metric]["delta_pp"])
    return {k: dict(n=len(v), interval=np.percentile(v, [2.5, 97.5]).tolist()) for k, v in values.items()}


def main():
    started = time.perf_counter()
    check(ARCHIVE / "protocol.json")
    split = json.loads((ARCHIVE / "protocol.json").read_bytes())["cohort_split"]
    if any(SPEC[k] != split[k] for k in ("fit", "development")):
        raise ValueError("Unexpected split")
    check(SOURCE / "cutoff.json")
    lock, external = read_lock()
    if set(SPEC["development"]) & set(external) or set(map(int, lock["development_file_sha256"])) != set(SPEC["development"]):
        raise ValueError("Unexpected margin archive")
    training, games = [], {}
    for mid in SPEC["fit"]:
        rows, games[mid], _ = collect(mid)
        training.extend(rows)
    models = fit(training)
    print(f"Fitted four continuation models on {len(training)} attempted passes.", flush=True)
    batches, decisions, flow = [], [], Counter()
    for mid in SPEC["development"]:
        rows, record, data = collect(mid)
        batch = factual(rows, models)
        choices, counts = replay(mid, data, lock, models)
        batches.append(batch)
        decisions.append(choices)
        flow.update(counts)
        games[mid] = dict(**record, factual=factual_metrics(batch), screen=counts, policies=summaries(choices))
        print(f"{mid}: {len(rows)} linked attempts, {len(choices)} original recommendations", flush=True)
    if flow["outfield"] != 772:
        raise ValueError("Historical outfield population changed")
    f = pooled_factual(batches)
    policies = summaries([r for game in decisions for r in game])
    full = policies["full"]
    margin = -SPEC["max_clear_loss_pp"]
    gates = dict(factual_brier=f["full"]["brier"] < f["position"]["brier"],
                 factual_ap=f["full"]["ap"] > f["position"]["ap"],
                 more_opportunities=full["all"]["opportunity"]["delta_pp"] > 0,
                 beats_position=policies["full_vs_position"]["opportunity"]["delta_pp"] > 0,
                 sufficient_switches=all(games[mid]["policies"]["full"]["changed"]["n"] >=
                                         SPEC["min_switches_per_game"] for mid in SPEC["development"]),
                 clear_all=full["all"]["clear"]["delta_pp"] >= margin - 1e-10,
                 clear_changed=full["changed"].get("clear", {}).get("delta_pp", -100) >= margin - 1e-10)
    intervals = resample(batches, decisions)
    sources = [HERE / f for f in ("protocol.json", "context_features.py", "experiment.py", "outcomes.py")]
    sources.extend([WORK / "research_20261214/p2/run.py", SOURCE / "cutoff.json",
                    WORK / "research_20261214/p0/baseline_lock.json", WORK / "ego_scan_prior_20261208T040349Z/snapshot.py"])
    metrics = dict(train_n=len(training), train_positive=sum(row[1] for row in training),
                   frozen_cutoff_m=lock["cutoff_m"], factual=f, screen=flow, policies=policies,
                   posthoc_diagnostics=dict(pooled=diagnostic(batches),
                       by_game={mid: diagnostic([batch]) for mid, batch in zip(SPEC["development"], batches, strict=True)}),
                   checks=gates, advance=all(gates.values()), match_bootstrap_95=intervals, games=games,
                   sha256={str(p.relative_to(WORK).as_posix()): sha(p) for p in sources},
                   runtime_seconds=round(time.perf_counter() - started, 2))
    output = HERE / "metrics.json"
    temp = output.with_suffix(".json.tmp")
    temp.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf8")
    temp.replace(output)
    print(json.dumps(dict(factual=f, screen=flow, full=full, checks=gates), indent=2))


if __name__ == "__main__":
    main()
