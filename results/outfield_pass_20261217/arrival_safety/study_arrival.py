"""Evaluate locked arrival filters on existing games with match-level inference."""
import json
from collections import Counter

from inputs import SPEC, HERE, CACHE, PREVIOUS, read, validate, sha, np
from filters import fit, predict, decide, MATCHED
from inference import ratio_ci, equal_games
from sklearn.metrics import roc_auc_score, average_precision_score
import factual


def rate_interval(values,counts):
    return [100*x if x is not None else None for x in ratio_ci(values,counts)]


def paired(records):
    """Per-match before and after arrays. Omit a pair only for a missing endpoint."""
    old, new, gained, lost, counts = 0,0,[],[],[]
    for a,b in records:
        ok = np.isfinite(a) & np.isfinite(b)
        a,b = a[ok],b[ok]
        old += int(a.sum())
        new += int(b.sum())
        gained.append(int((b>a).sum()))
        lost.append(int((a>b).sum()))
        counts.append(len(a))
    n = sum(counts)
    return dict(graded=n,missing=sum(len(a) for a,b in records)-n,reference=old,selected=new,
                gained=sum(gained),lost=sum(lost),delta_pp=100*(new-old)/n if n else None,
                ci95_pp=rate_interval(np.subtract(gained,lost), counts))


def comparison(games,arm,scope="changed",base="first"):
    items = []
    for g in games:
        c = g["decisions"]
        a,b = c[base],c[arm]
        if scope == "changed":
            use = a!=b
        elif scope == "all":
            use = np.ones(len(a),bool)
        elif scope == "vetoed":
            use = (c["soft"]!=c["first"]) & (c["primary"]==c["first"])
        else:
            raise ValueError("No such group")
        items.append((g,a[use],b[use]))
    count = [len(a) for _,a,b in items]
    result = dict(n=sum(count),by_match=count)
    for k in games[0]["grades"]:
        result[k] = paired([(g["grades"][k][a],g["grades"][k][b]) for g,a,b in items])
    for key in ("risk","value","distance","frames"):
        def get(g):
            return g[key] if key in g else g["x"][key]
        result[key+"_delta"] = (float(np.concatenate([get(g)[b]-get(g)[a] for g,a,b in items]).mean())
                                if sum(count) else None)
    return result


def screen(result,suffix=""):
    lower = result["clear"+suffix]["ci95_pp"][0]
    grades = [result[name+suffix] for name in ("chain25","chain35")]
    return bool(min(result["by_match"])>=10 and lower is not None and lower>=-5 and
                all(v["gained"]>v["lost"] for v in grades))


def coverage_comparison(games,arm):
    """Paired difference of two policy improvements per equal number of changes."""
    out = {}
    for k in ("clear","chain25","chain35","path07","path18"):
        values,counts,overlaps = [],[],[]
        for g in games:
            c = g["decisions"]
            a,b,r = c[arm],c["primary"],c["first"]
            union = (a!=r)|(b!=r)
            y = g["grades"][k]
            if not np.isfinite(y[np.r_[a[union],b[union],r[union]]]).all():
                raise ValueError("Coverage comparisons require complete paired grades")
            values.append(int((y[b[union]]-y[a[union]]).sum()))
            counts.append(int((a!=r).sum()))
            overlaps.append(int(((a==b)&(a!=r)).sum()))
        n = sum(counts)
        out[k] = dict(extra=sum(values),changes=n,overlap=sum(overlaps),
                      delta_pp=100*sum(values)/n if n else None,ci95_pp=rate_interval(values,counts))
    return out


def predictions(games,played):
    def block(g):
        good = np.isfinite(g["grades"]["clear"])
        if played:
            good &= g["played"]
        return np.column_stack([g["grades"]["clear"][good],g["p"]["static_model"][good],
                                g["p"]["timed_model"][good]])
    rows = [block(g) for g in games]
    y,static,timed = np.concatenate(rows).T
    def metrics(p):
        return dict(brier=np.mean((y-p)**2),mean=p.mean(),auc=roc_auc_score(y,p),
                    blocked_ap=average_precision_score(1-y,1-p))
    return dict(n=len(y),observed=y.mean(),static=metrics(static),timed=metrics(timed),
                brier_delta=equal_games([np.mean((a[:,2]-a[:,0])**2-(a[:,1]-a[:,0])**2) for a in rows]))


def summary(games,detailed=True):
    s = dict(matches=[g["mid"] for g in games],
             support=dict(sum((Counter(g["status"]) for g in games),Counter())),
             factual=factual.evaluate(games),
             geometry_prediction={k:predictions(games,k=="played") for k in ("all","played")})
    if "decisions" not in games[0]:
        return s
    s.update(menus=sum(len(g["size"]) for g in games),
             eligible=sum(int((g["size"]>1).sum()) for g in games),policies={})
    for arm in games[0]["decisions"]:
        if arm == "first":
            continue
        v = comparison(games,arm)
        safety = v["path07"]["ci95_pp"][0]
        item = dict(changed=v,screen=screen(v),early_screen=screen(v,"_early"),
                    late_screen=screen(v,"_late"),path_safety=safety is not None and safety>=-5)
        if detailed or arm in ("primary","soft"):
            item["all"] = comparison(games,arm,"all")
        s["policies"][arm] = item
    s["vetoed_proposals"] = comparison(games,"soft","vetoed")
    if detailed:
        s["equal_count_primary_minus_control"] = {k:coverage_comparison(games,k) for k in MATCHED}
        s["direct_primary_vs_soft"] = comparison(games,"primary",base="soft")
    return s


def make_game(mid,models):
    g = read(mid)
    g["p"] = predict(models,g["x"])
    c,size = decide(g["ix"],g["risk"],g["value"],g["x"],g["p"])
    g.update(decisions=c,size=size)
    if mid in SPEC["replay"]:
        ref = PREVIOUS["by_game"][str(mid)]["soft_vs_frozen"]["switched"]
        now = comparison([g],"soft")
        assert ref["n"] == now["n"]
        for k in ("clear","chain25","chain35"):
            for field in now[k]:
                assert ref[k][field] == now[k][field], (mid,k,field)
    return g


def main():
    validate()
    train = [read(mid) for mid in SPEC["fit"]]
    models,receipt = fit(train)
    for g in train:
        g["p"] = predict(models,g["x"])
    report = dict(model=receipt,fit=summary(train),by_game={})
    print("Fitted on",receipt["n"],"lanes",flush=True)
    for group in ("development","replay","six_closed"):
        if group=="six_closed":
            games = [g for g in games if g["mid"]!=1953632]
        else:
            games = [make_game(mid,models) for mid in SPEC[group]]
            for g in games:
                report["by_game"][g["mid"]] = summary([g],False)
                np.savez_compressed(CACHE/f"choices_{g['mid']}.npz",**g["decisions"],
                                    ix=g["ix"],recipients=g["receivers"],
                                    p_static=g["p"]["static_model"],p_timed=g["p"]["timed_model"])
        s = summary(games)
        report[group] = s
        primary = s["policies"]["primary"]
        change = primary["changed"]
        print(group,s["menus"],"soft",s["policies"]["soft"]["changed"]["n"],
              "primary",change["by_match"],change["clear"],"screen",primary["screen"],flush=True)
    report["pass_both"] = {k:all(report[t]["policies"][k]["screen"] for t in ("replay","six_closed"))
                           for k in report["replay"]["policies"]}
    report["sources"] = {k:sha(HERE/k) for k in ("protocol.json","inputs.py","projection.py",
                                                "grades.py","filters.py","factual.py","study_arrival.py")}
    report["cache_receipts"] = {p.stem:sha(p) for p in sorted(CACHE.glob("*.json")) if p.stem.isdigit()}
    data = json.dumps(report,indent=2,allow_nan=False,default=lambda v:v.item())+"\n"
    (HERE/"results.json").write_text(data, encoding="utf8")


if __name__ == "__main__":
    main()
