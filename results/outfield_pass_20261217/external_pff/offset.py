"""Exploratory one-frame PFF clock sensitivity, only for halves rejected on time.

The scoring frame never moves. For this diagnostic only, use the video marker if
all structurally matched outfield events in a half have the same one-frame offset
within 1 ms. No ball position, outcome, trajectory or score chooses an offset.
"""
import argparse
from unittest.mock import patch
from run_world import (HERE,PRIVATE,SPEC,TIMES,WEIGHTS,np,json,sha,adapter,joblib,
                       estimate,retrospective,validate,raw_paths,write_game,load_cached,
                       threadpool_limits)
from finalize import independent
from summary_world import summarize

DEST = PRIVATE/"sensitivity"
ORIGINAL = adapter._aligned


def offsets(mid,source,meta,idx,roles,periods,starts,clocks,markers,bad):
    args = (meta,idx,roles,periods,starts,clocks,markers,bad)
    standard,original = ORIGINAL(mid,source,*args)
    strict_ids = {e["event_id"] for e in standard}
    times = {}
    copies = []
    for row in source:
        eid = row.get("possessionEventId")
        if (row["possessionEvents"].get("possessionEventType")=="PA" and eid in markers
            and eid not in bad and row.get("eventTime") is not None):
            # Recover structurally matched events solely for classifying the clock
            # residual. Restore original residuals below. No source file is edited.
            times[str(eid)] = row["eventTime"]*1000
            copies.append(dict(row,eventTime=markers[eid][2]/1000))
        else:
            copies.append(row)
    aligned,_ = ORIGINAL(mid,copies,*args)
    extra,report = [],{}
    for half in (1,2):
        rows = [e for e in aligned if e["source_period"]==half]
        if not rows:
            continue
        delta = np.array([r["native_time_ms"]-times[r["event_id"]] for r in rows])
        frames = int(round(np.median(delta)/adapter.TICK_MS))
        error = np.abs(delta - frames*adapter.TICK_MS)
        eligible = abs(frames)==1 and error.max()<1.
        report[half]=dict(events=len(rows),min_ms=delta.min(),median_ms=np.median(delta),
            max_ms=delta.max(),offset_frames=frames,max_residual_ms=error.max(),added=len(rows) if eligible else 0)
        if eligible:
            if any(r["event_id"] in strict_ids for r in rows):
                raise ValueError("Overlap with strict cohort")
            extra.extend(rows)
    return extra, dict(strict=len(standard),half_offsets=report,
                       mismatch=original["exclusions"].get("time_mismatch",0),added=len(extra))


def path(mid,t):
    return DEST/f"{mid}_{t}.npz"


def add(mid):
    if mid not in SPEC["matches"]:
        raise ValueError("Outside sample")
    strict = PRIVATE/f"{mid}.json"
    if not json.loads(strict.read_bytes())["alignment"]["exclusions"].get("time_mismatch"):
        return
    out=DEST/f"{mid}.json"
    if out.exists():
        return
    with threadpool_limits(limits=1):
        with patch.object(adapter,"_aligned",offsets):
            meta,periods,events,report=adapter.load(mid,*raw_paths(mid))
        print(mid,report["half_offsets"],flush=True)
        report.update(strict_receipt=sha(strict),code=sha(HERE/"offset.py"))
        if events:
            models=joblib.load(WEIGHTS)
            anchors=[(e["period"],e["passer_idx"],e["fi"]) for e in events]
            for t,delay in TIMES:
                g=estimate(models,meta,periods,anchors,delay)
                retrospective(g,meta,periods,events,delay)
                independent(g)
                write_game(path(mid,t),g)
                report[t]=dict(status=g["status"],digest=sha(path(mid,t)))
        out.write_text(json.dumps(report,indent=2,allow_nan=False,default=lambda v:v.item())+"\n",encoding="utf8")


def combine(g,mid,t,info):
    if not info["added"]:
        return g
    p=path(mid,t)
    if info[t]["digest"]!=sha(p):
        raise ValueError("Mismatched offset cache")
    total=g["status"]["synchronized"]
    assert total==info["strict"]
    n=len(g["ix"])
    with np.load(p,allow_pickle=False) as z:
        for name in ("x","decisions","grades"):
            for field,arr in g[name].items():
                extra=z[name+"_"+field]
                g[name][field]=np.concatenate([arr,extra+n if name=="decisions" else extra])
        for name in ("ix","receivers","risk","value","played","failure","size"):
            extra=z[name]
            g[name]=np.concatenate([g[name],extra+total if name=="ix" else extra])
    for k,v in info[t]["status"].items():
        g["status"][k]=g["status"].get(k,0)+v
    independent(g)
    return g


def finish():
    pairs,receipts=[],{}
    for mid in SPEC["matches"]:
        games,rec=load_cached(mid)
        if rec["alignment"]["exclusions"].get("time_mismatch"):
            info=json.loads((DEST/f"{mid}.json").read_bytes())
            if info["code"]!=sha(HERE/"offset.py") or info["strict_receipt"]!=sha(PRIVATE/f"{mid}.json"):
                raise ValueError("Stale sensitivity results")
            receipts[mid]=info
            for t,_ in TIMES:
                games[t]=combine(games[t],mid,t,info)
        pairs.append(games)
    results=summarize(pairs)
    results["offset_audits"]=receipts
    results["purpose"]="Exploratory provider-frame sensitivity. Strict results remain primary. No changes to markers or observations."
    (HERE/"offset_results.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("ids",type=int,nargs="*")
    parser.add_argument("--finish",action="store_true")
    args=parser.parse_args()
    validate()
    DEST.mkdir(exist_ok=True)
    for mid in args.ids or SPEC["matches"]:
        add(mid)
    if args.finish:
        finish()
