"""Evaluate locked predictions. No fitting or ranker updates in this module."""
from collections import Counter
import json
from dataset import np, PRIVATE, HERE, SPEC, read, sha, validate, fingerprint
from models import VALUE, BINARY, COMPONENTS, UTIL, factual
from inference import equal_games
from sklearn.metrics import average_precision_score
import policy


def summarize(y, p, calibration=False):
    if not len(y):
        return dict(n=0, brier=None, ap=None)
    if not (np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()):
        raise ValueError("Invalid probabilities")
    q = np.clip(p, 1e-12, 1-1e-12)
    out = dict(n=len(y), positives=int(y.sum()), observed=y.mean(), predicted=p.mean(),
               brier=np.mean((y-p)**2), ap=average_precision_score(y, p) if y.sum() else None,
               log_loss=-np.mean(y*np.log(q)+(1-y)*np.log1p(-q)))
    if calibration:
        bins = []
        for j in range(10):
            use = np.minimum((p*10).astype(int), 9) == j
            if use.any():
                bins.append(dict(lower=j/10, n=int(use.sum()), predicted=p[use].mean(), observed=y[use].mean()))
        out.update(bins=bins, ece=sum(b["n"]*abs(b["observed"]-b["predicted"]) for b in bins)/len(y))
    return out


def select_top(game, available, score):
    """Select the highest fifth within each match, ties in event order."""
    top = np.zeros(len(game), bool)
    for mid in np.unique(game):
        idx = np.flatnonzero((game == mid) & available)
        top[idx[np.argsort(-score[idx], kind="stable")[:len(idx)//5]]] = True
    return top


def load(mid, info):
    d, receipt = read(mid)
    path = PRIVATE/f"scores_{mid}.npz"
    if info["games"][str(mid)] != dict(inputs=receipt["sha256"], scores=sha(path)):
        raise ValueError(f"Prediction mismatch for {mid}")
    with np.load(path, allow_pickle=False) as f:
        s = dict(f)
    # Only the choice function sees predictions for all options.
    col = {k: v for k, v in zip(d["columns"], d["x"].T)}
    choices = policy.choose(d["ix"], s["risk_frozen"], col["lane"], col["context_progress_m"],
                            s["reward_hard"], s["reward_full"])
    rows, ev = factual(d)
    assert len(rows) == receipt["flow"]["attempts"] and len(choices["first"]) == receipt["flow"]["menus"]
    labels = {k: d[k][ev] for k in ("incomplete", "high_pass", *UTIL, *COMPONENTS)}
    table = dict(mid=np.full(len(ev), mid), **labels, distance=col["distance"][rows], lane=col["lane"][rows],
                 risk_historical=s["historical"][ev], **{k:v[rows] for k,v in s.items() if k != "historical"})
    all_attempts = dict(y=d["incomplete"], p=s["historical"],
                        supported=np.isin(np.arange(len(d["incomplete"])), ev))
    return dict(table=table, all=all_attempts, policy=(choices, d["truth"]), flow=receipt["flow"])


def execution(t, all_attempts):
    y = t["incomplete"]
    risk = {k[5:]: v for k, v in t.items() if k.startswith("risk_")}
    long = t["distance"] > 25
    open_lane = t["lane"] > 1.8
    high = t["high_pass"].astype(bool)
    common = np.isfinite(t["early_full"])
    groups = dict(long=long, short=~long, high=high, other=~high, early_common=common)
    for name, band in (("long", long), ("short", ~long)):
        groups[name+"_open"] = band & open_lane
        groups[name+"_tight"] = band & ~open_lane
    subsets = {name: {k:summarize(y[mask], p[mask]) for k,p in risk.items()}
               for name, mask in groups.items()}
    subsets["early"] = {k[6:]:summarize(y[common], v[common]) for k,v in t.items() if k.startswith("early_")}
    missing = ~all_attempts["supported"]
    return dict(paired={k:summarize(y, v, True) for k,v in risk.items()}, **subsets,
                historical_all=summarize(all_attempts["y"], all_attempts["p"], True),
                unsupported=summarize(all_attempts["y"][missing], all_attempts["p"][missing]))


def shortlist(t, target, keep):
    known = keep & np.isfinite(t[target])
    out = dict(n=int(keep.sum()), scored=int(known.sum()), reward=t[target][known].mean(),
               incomplete=t["incomplete"][keep].mean())
    for k in ("productive", "retained", "third_player", "return_pass", "shot", "prompt_loss", "danger_loss"):
        obs = keep & np.isfinite(t[k])
        out[k] = t[k][obs].mean() if obs.any() else None
    return out


def value(t, info):
    out = {}
    for target in UTIL:
        y = t[target]
        ok = np.isfinite(y)
        models = {}
        for arm in VALUE:
            score = t[target+"_"+arm]
            top = select_top(t["mid"], ok, score)
            blind = select_top(t["mid"], np.ones(len(ok), bool), score)
            models[arm] = dict(mse=np.mean((y[ok]-score[ok])**2), top=shortlist(t, target, top),
                               before_censoring=shortlist(t, target, blind))
        out[target] = dict(n=int(ok.sum()), missing=int((~ok).sum()), mean=y[ok].mean(),
                           constant_mse=np.mean((y[ok]-info["targets"][target]["mean"])**2),
                           all=shortlist(t, target, ok), **models)
    components = {}
    for target in COMPONENTS:
        ok = np.isfinite(t[target])
        y = t[target][ok]
        arms = dict(constant=np.full(len(y), info["targets"][target]["mean"]),
                    hard=t[target+"_hard"][ok], full=t[target+"_full"][ok])
        components[target] = {k:(summarize(y, p) if target in BINARY else dict(
            n=len(y), observed=y.mean(), predicted=p.mean(), mae=np.mean(np.abs(y-p)), mse=np.mean((y-p)**2)))
            for k,p in arms.items()}
    return dict(**out, components=components)


def summarize_games(games, info):
    def stack(key):
        return {k:np.concatenate([g[key][k] for g in games]) for k in games[0][key]}
    t = stack("table")
    flow = dict(sum((Counter(g["flow"]) for g in games), Counter()))
    return dict(flow=flow, execution=execution(t, stack("all")), value=value(t, info),
                policy=policy.evaluate([g["policy"] for g in games]))


def contrast(results, pooled):
    def diff(get, arm, base):
        pairs = [(get(game, arm), get(game, base)) for game in results]
        return equal_games([a-b if a is not None and b is not None else None for a,b in pairs])

    def risk_diff(group, arm="full", base="frozen"):
        return {key:diff(lambda g,k:g["execution"][group][k][key], arm, base)
                for key in ("brier","ap","log_loss")}

    a = {group:risk_diff(group) for group in ("paired", "long", "short", "early_common", "early", "high", "other")}
    for base in ("refit", "ground", "raw", "historical", "continuous"):
        a["vs_"+base] = risk_diff("paired", "full", base)
    a["checks"] = dict(brier=a["paired"]["brier"]["ci"][1] < 0,
                       ap=a["paired"]["ap"]["delta"] >= 0,
                       long=a["long"]["brier"]["delta"] <= 0)
    a["supported"] = all(a["checks"].values())
    b = {}
    for target in UTIL:
        b[target] = {}
        for arm in ("full", "soft", "cv"):
            v = dict(mse=diff(lambda g,k:g["value"][target][k]["mse"], arm, "hard"))
            for selection in ("top", "before_censoring"):
                for key in ("reward", "incomplete", "productive", "retained", "prompt_loss"):
                    v[selection+"_"+key] = diff(
                        lambda g,k:g["value"][target][k][selection][key], arm, "hard")
            v["checks"] = dict(mse=v["mse"]["ci"][1] < 0, reward=v["top_reward"]["delta"] > 0,
                               risk=v["top_incomplete"]["delta"] <= SPEC["max_loss_pp"]/100)
            v["supported"] = all(v["checks"].values())
            b[target][arm] = v
    return dict(execution=a, value=b, policy=pooled["policy"]["full"]["advance"])


def main():
    validate()
    info = json.loads((PRIVATE/"fit.json").read_bytes())
    if info["source_sha256"] != sha(HERE/"models.py") or info["models_sha256"] != sha(PRIVATE/"models.joblib"):
        raise ValueError("Model or source changed")
    fitflows = {}
    for m in SPEC["fit"]:
        _, r = read(m)
        if r["sha256"] != info["fit_hashes"][str(m)]:
            raise ValueError("Changed training data")
        fitflows[m] = r["flow"]
    fit = {k:v for k,v in info.items() if k not in ("games", "fit_hashes")}
    fit["by_game"] = fitflows
    fit["flow"] = dict(sum(map(Counter, fitflows.values()), Counter()))
    games = {mid:load(mid, info) for mid in SPEC["development"]+SPEC["replay"]}
    by_game = {mid:summarize_games([game], info) for mid, game in games.items()}
    sources = {k:sha(HERE/k) for k in ("study.py","policy.py","inference.py","models.py","protocol.json")}
    out = dict(fit=fit, sources=sources, extraction=fingerprint(), by_game=by_game)
    for group, mids in (("development", SPEC["development"]), ("replay", SPEC["replay"]),
                        ("six_closed", [m for m in SPEC["replay"] if m != 1953632])):
        pooled = summarize_games([games[mid] for mid in mids], info)
        delta = contrast([by_game[mid] for mid in mids], pooled)
        out[group] = dict(matches=mids, pooled=pooled, comparison=delta)
        print(group, pooled["flow"], "execution", delta["execution"]["paired"]["brier"],
              "utility", delta["value"]["reward"]["full"]["mse"], "policy", delta["policy"], flush=True)
    data = json.dumps(out, indent=2, allow_nan=False, default=lambda n:n.item())
    (HERE/"metrics.json").write_text(data+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
