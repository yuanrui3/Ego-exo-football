"""Post-result checks using only the same games. No effect on the screen."""
from collections import defaultdict
from tables import diff,rate
from analysis3 import (DEV,VALID,HERE,collect,dump,verify,rw,np,stats,json,sha)
import argparse

K=("advance_keep","kept_or_shot","failed","progress","direct","onward","turnover","deep_loss")
def deletion(rows,ids,games):
    blocks=stats.centered(rows,ids,K)
    clubs=defaultdict(list)
    for m,g in games.items():
        for name in g['name'].split(' v '):
            clubs[name].append(m)
    cases={"all":[]}
    cases.update({str(mid):[mid] for mid in ids})
    cases.update({name:v for name,v in clubs.items() if len(v)>=2})
    w=np.array([[float(m not in omitted) for m in ids] for omitted in cases.values()])
    vals=stats.slopes(blocks,w)*100
    return {k:dict(omitted=cases[k],pp=dict(zip(K,v))) for k,v in zip(cases,vals)}

def strata(ids):
    games,rows=collect(ids)
    kept=rows["main"]
    veto=[r for r in rows["unfiltered"] if not r["simple"]]
    assert len(kept)+len(veto)==len(rows["unfiltered"])
    assert all(r["gap"][0]>r["gap"][1]>1.8 for r in veto)
    assert { (r["mid"],r["id"]) for r in kept }.isdisjoint({ (r["mid"],r["id"]) for r in veto })
    main=json.loads((HERE/("development.json" if ids==DEV else "validation.json")).read_bytes())
    assert main["lock"]==sha(HERE/"lock.json")
    weights=stats.draws(len(ids))
    out={}
    coefficients=[]
    for key,sample in [("main",kept),("veto",veto),("unfiltered",rows["unfiltered"])]:
        base=stats.estimates(sample,ids,K) if key=="veto" else main["comparisons"][key]
        both=stats.estimates(sample,ids,K,action=True)
        adjusted=stats.slopes(stats.centered(sample,ids,K),weights)
        np.testing.assert_allclose(adjusted[0]*100,[base[k]["adjusted"]["pp"] for k in K])
        coefficients.append(adjusted)
        # Full design with match indicators, independently of the cluster code.
        design=[stats.design(r)+[int(r['mid']==m) for m in ids] for r in sample]
        betas=np.linalg.lstsq(design,[[r[k] for k in K] for r in sample],rcond=None)[0][0]
        np.testing.assert_allclose(betas,adjusted[0],atol=1.e-9)
        out[key]=dict(n=len(sample),metrics={k:base[k] for k in K},action=both,
                   deletion=deletion(sample,ids,games),balance=stats.balance(sample))
    out['difference_veto_minus_main']={k:stats.interval((coefficients[1]-coefficients[0])[:,i]) for i,k in enumerate(K)}
    return out

def make(data):
    lines=["# What did the additional clearance rule exclude?","",
        "**Exploratory check after seeing the main result.** The policy and decision thresholds remain fixed. All proposals already passed the original risk budget and absolute clearance check. The additional comparison kept a proposal only if it had at least as much projected room as the original lane. The kept and vetoed subsets are disjoint. The final group combines them.","",
        "Every comparison is between observed attempts in different situations. The original and proposed columns show raw rates. Adjusted columns give differences in percentage points with 95% match bootstrap intervals. The final check also controls for chosen length and forward target displacement, which can be part of how a tactical pass works.",""]
    names=dict(main="Kept",veto="Vetoed",unfiltered="All proposals")
    labels=dict(advance_keep="Advance and keep or shoot",kept_or_shot="Keep or shoot",failed="Incomplete",
          progress="Advance",direct="Advance on receipt",onward="Next forward pass",turnover="Live loss",deep_loss="Deep loss")
    for split in ("validation","development"):
        z=data[split]
        lines+=["## "+split.capitalize(),"","| Proposals | Outcome | Original | Proposal | Adjusted | Also chosen geometry |",
         "|:---|:---|---:|---:|---:|---:|"]
        for key,name in names.items():
            s=z[key]
            for k in K:
                r=s["metrics"][k]
                lines.append(f"| {name} | {labels[k]} | {rate(r['reference'])} | {rate(r['proposed'])} | {diff(r['adjusted'])} | {diff(s['action'][k]['adjusted'])} |")
        gap=z['difference_veto_minus_main']['advance_keep']
        lines+=["",f"The estimated progress-with-possession difference for vetoed proposals minus the difference for kept ones is {diff(gap)} points. Resampling keeps both groups from a fixture together. This is an interaction between two observed groups, with separate situation adjustments. It cannot establish the effect of removing a rule.","",
             "### Influence of a game or a returning team","",
             "Ranges below are the smallest and largest adjusted point estimates when dropping one game at a time. The next column drops every fixture featuring each returning national team in turn. They show how sensitive the estimates are to the sample composition.","",
             "| Proposals | Outcome | All | Omit one fixture | Omit a returning team |","|:---|:---|---:|---:|---:|"]
        def rng(vals):
            return f"{min(vals):+.1f} to {max(vals):+.1f}" if len(vals) else "—"
        for key,name in names.items():
            deletes=z[key]["deletion"]
            for k in ("advance_keep","kept_or_shot","onward"):
                single=[r["pp"][k] for r in deletes.values() if len(r["omitted"])==1]
                team=[r["pp"][k] for r in deletes.values() if len(r["omitted"])>1]
                point=deletes["all"]["pp"][k]
                lines.append(f"| {name} | {labels[k]} | {point:+.1f} | {rng(single)} | {rng(team)} |")
        lines+=[""]
    return "\n".join(lines)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    verify()
    with rw.threadpool_limits(limits=1):
        data=dict(development=strata(DEV),validation=strata(VALID),status="Exploratory after primary analysis")
    dst=HERE/"diagnostics.json"
    if args.check:
        assert json.loads(dst.read_bytes())==json.loads(dump(data))
        assert (HERE/"diagnostics.md").read_text(encoding="utf8")==make(data)
    else:
        dst.write_text(dump(data),encoding="utf8")
        (HERE/"diagnostics.md").write_text(make(data),encoding="utf8")
    print("Aggregate slopes independently reproduced for both splits and all three subsets.")
