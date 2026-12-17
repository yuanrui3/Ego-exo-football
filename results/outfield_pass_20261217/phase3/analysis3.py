"""Recreate the Phase 3 estimates. Stops on lock, raw-input or pass linkage discrepancies."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from bridge import HERE, PRIVATE, DEV, VALID, sha, checklock, rw, paths, outpath
import outcomes as oc
import estimate3 as stats

LOCK_SHA="16fc9975be90a793450bd67c21cd4984df8cd7a4b566e1c0ddb42c8af199540d"
VIEWS={"main":("marker","simple",False),"strict":("marker","simple",True),
       "early":("early","simple",False),"timed":("marker","timed",False),
       "unfiltered":("marker",None,False)}

def dump(x):
    return json.dumps(x,indent=2,allow_nan=False,default=lambda x:x.item())+"\n"

def release_displacement(e):
    start=oc.actor(e,1.)
    g=e['gameEvents']
    side="homePlayers" if g["homeTeam"] else "awayPlayers"
    pid=e["possessionEvents"]["targetPlayerId"]
    matches=[p["x"] for p in e[side] or [] if p["playerId"]==pid and p["x"] is not None]
    if len(matches)!=1 or not start:
        return None
    return (matches[0]-start[0])*{"R":1,"L":-1}[e["stadiumMetadata"]["teamAttackingDirection"]]

def verify():
    checklock()
    rw.validate()
    if sha(HERE/"lock.json")!=LOCK_SHA:
        raise ValueError("New lock")
    orig=json.loads((HERE/"lock.json").read_bytes())["development_menus"]
    assert all(orig[outpath(mid).name]==sha(outpath(mid)) for mid in DEV)

def records(mid):
    data=json.loads(outpath(mid).read_bytes())
    files=paths(mid)
    assert data['mid']==mid and data["code"]==sha(HERE/"bridge.py")
    assert data["raw"]==[sha(p) for p in files]
    audit=data["audit"]
    assert audit["event_sha256"]==data["raw"][0] and audit["tracking_sha256"]==data["raw"][1]
    events=json.loads(files[0].read_bytes())
    idx=oc.group_events(events)
    rows={}
    labels={}
    for timing,contents in data["data"].items():
        for r in contents["proposals"]:
            if not r["open"]:
                continue
            r.update(mid=mid)
            if r['played']<0:
                continue
            event=r['id']
            if event not in labels:
                e,groups,i=idx[event]
                assert e["gameId"]==mid and e["gameEvents"]["setpieceType"]=="O"
                assert e["possessionEvents"]["nonEvent"] is False
                assert str(e["possessionEventId"])==event
                label=oc.score(e,groups,i)
                label.update(team=e["gameEvents"]["teamId"],forward=release_displacement(e))
                assert label['advance_keep']<=min(label['kept_or_shot'],label['progress'])
                assert label['onward']<=label['third']<=label['progress']<=label['received']
                assert label['received']+label['failed']+label['unresolved']==1
                assert label['deep_loss']<=label['turnover']
                assert label['turnover']+label['kept_or_shot']<=1
                labels[event]=label
            r.update(labels[event])
            assert r["incomplete"]==r["failed"]
    flow={}
    for name,(time,arm,strict) in VIEWS.items():
        group=data["data"][time]["proposals"]
        choices=[r for r in group if (not arm or r[arm]) and (not strict or r["strict"])]
        opens=[r for r in choices if r["open"]]
        subset=[r for r in opens if r["played"]>=0]
        assert len(set(r['id'] for r in subset))==len(subset)
        rows[name]=subset
        byarm=[[r for r in subset if r["played"]==v] for v in (0,1)]
        flow[name]=dict(changes=len(choices),open=len(opens),outside=len(opens)-len(subset),
             reference=len(byarm[0]),proposed=len(byarm[1]),
             outcomes={k:[stats.rate(a,k) for a in byarm] for k in stats.ENDPOINTS})
    c=audit['clock']
    total=audit["source_outfield_passes"]
    excess=sum(v for k,v in audit["exclusions"].items() if k not in
               ("other_half","non_event_or_missing_status","unverified_passer","goalkeeper"))
    assert total==excess+c["strict"]
    rec=dict(name=f"{audit['home']} v {audit['away']}",outfield=total,
             strict=c["strict"],offset=c["added"],linked=c["strict"]+c["added"],
             missed_clock=c["mismatch"]-c["added"],excluded=excess-c["added"],
             unmatched_tracking=sum(audit["unknown_tracking_player_rows"].values()),
             missing_frames=sum(v["missing_frames"] for v in audit["timeline"].values()),
             marker_menus=data["data"]["marker"]["menus"],early_menus=data["data"]["early"]["menus"],
             by_condition=flow,raw=data["raw"],menu_sha=sha(outpath(mid)),halves=c["half_offsets"])
    return rec,rows

def collect(ids):
    records_by_game={}
    joined={name:[] for name in VIEWS}
    for mid in ids:
        rec,rows=records(mid)
        records_by_game[mid]=rec
        for k,v in rows.items():
            joined[k].extend(v)
    return records_by_game,joined

def add_flow(games):
    vals=("outfield","strict","offset","linked","missed_clock","excluded","unmatched_tracking",
          "missing_frames","marker_menus","early_menus")
    counts=("changes","open","outside","reference","proposed")
    base={k:sum(r[k] for r in games.values()) for k in vals}
    base["by_condition"]={key:{k:sum(r["by_condition"][key][k] for r in games.values()) for k in counts}
                           for key in VIEWS}
    return base

def analyze(ids):
    games,joined=collect(ids)
    flow=add_flow(games)
    if ids==DEV:
        assert flow['linked']==6598 and flow['marker_menus']==4092
        assert flow['by_condition']['main']['changes']==233
        assert flow['by_condition']['strict']['changes']==153
    estimates={k:stats.estimates(rows,ids) for k,rows in joined.items()}
    core=joined["main"]
    for k,v in estimates.items():
        for arm in ("reference","proposed"):
            assert v["advance_keep"][arm]["n"]==flow['by_condition'][k][arm]
    additional=dict(team=stats.estimates(core,ids,stats.BASIC,team=True),
                    chosen=stats.estimates(core,ids,stats.BASIC,action=True),
                    matched=stats.pairs(core,ids),balance=stats.balance(core))
    decisions=stats.decide(estimates["main"],ids) if ids==VALID else None
    return dict(split="validation" if ids==VALID else "development",ids=ids,screen=decisions,
                flow=flow,comparisons=estimates,diagnostics=additional,games=games,
                lock=LOCK_SHA,code={k:sha(HERE/k) for k in ("analysis3.py","estimate3.py")},
                replicates=stats.NBOOT,seed=stats.SEED)

def run(split,check=False):
    verify()
    with rw.threadpool_limits(limits=1):
        results=analyze(DEV if split=="dev" else VALID)
    result_path=HERE/("development.json" if split=="dev" else "validation.json")
    if check:
        assert json.loads(result_path.read_bytes())==json.loads(dump(results))
    else:
        result_path.write_text(dump(results),encoding="utf8")
    print(split,results["flow"]["by_condition"]["main"],results["screen"])
    for k in stats.BASIC:
        r=results["comparisons"]["main"][k]
        print(k,*(f"{r[x]['yes']}/{r[x]['n']}" for x in ("reference","proposed")),
              *[round(s,2) if s is not None else None for s in r["adjusted"].values()])

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=("dev","valid"))
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    run(a.split,a.check)
