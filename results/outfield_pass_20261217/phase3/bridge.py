"""Join immutable decisions to PFF event IDs. Only whole-match aggregates leave private/."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import sys
from unittest.mock import patch
import time

HERE = Path(__file__).resolve().parent
PRIVATE = HERE / "private"
sys.path.insert(0, str(HERE.parent / "external_pff"))
import run_world as rw
import offset
from run_world import np, sha, adapter

DEV = list(range(3813,3820))
SIZES = json.loads((HERE/"sizes.json").read_bytes())
VALID = [int(k.split(".")[0]) for k in SIZES if k.endswith(".json")]
assert VALID == [3820,3823,3827,3830,3833,3837,3840,3843,3847,3850,3853,3857,10502,10506,10510,10514]
assert DEV == rw.SPEC["matches"] and len(SIZES)==32

def paths(mid):
    if mid in DEV:
        return rw.raw_paths(mid)
    if mid not in VALID:
        raise ValueError("Outside Phase 3")
    ps = [PRIVATE/"raw"/f"{mid}.{ext}" for ext in ("json","jsonl.bz2")]
    for p in ps:
        if p.stat().st_size != SIZES[p.name]:
            raise ValueError(f"Invalid input {p.name}")
    return ps

def both(*args):
    events, rec = offset.ORIGINAL(*args)
    extra, check = offset.offsets(*args)
    assert check["strict"]==len(events)
    rec["clock"] = check
    return events+extra,rec

def cached(mid, audit):
    games, rec = rw.load_cached(mid)
    assert rec["alignment"]["matched_native_markers"]==audit["clock"]["strict"]
    if audit["clock"]["added"]:
        info = json.loads((offset.DEST/f"{mid}.json").read_bytes())
        assert info["code"]==sha(rw.HERE/"offset.py")
        assert info["strict_receipt"]==sha(rw.PRIVATE/f"{mid}.json")
        assert info["added"]==audit["clock"]["added"]
        for key in games:
            games[key] = offset.combine(games[key],mid,key,info)
    return games

def context(meta, periods, e, delay):
    t = e['fi']-delay
    i = e["passer_idx"]
    s = rw.ds.observe(meta, periods[e["period"]],i,t)
    ok = s["known_now"] & (s["age_s_now"] <= 1.) & (meta.team_ids!=meta.team_ids[i])
    d = s["last_xy"][ok] + s["last_vel"][ok]*s["age_s_now"][ok,None]
    xy = s["ego_pos"].astype(float)
    gap = np.linalg.norm(d-xy,axis=1)
    assert len(gap)>0
    return dict(x=xy[0],wide=abs(xy[1]),near=gap.min(),density=(gap<10.).sum(),
                ahead=(d[:,0]>xy[0]).sum(),known=len(d))

def compact(g,events,delay,meta,periods,strict):
    ix, ids, c = g["ix"],g["receivers"],g["decisions"]
    truth = np.array([e["incomplete"] for e in events])
    target = np.array([e["target_idx"] for e in events])
    played = (ids==target[ix]) & np.isfinite(truth[ix])
    if "played" in g:
        np.testing.assert_array_equal(played,g["played"])
        np.testing.assert_allclose(np.where(played,truth[ix],np.nan),g["failure"])
    assert g["status"]["synchronized"]==len(events)
    rows = []
    for m,a in enumerate(c["first"]):
        i = ix[a]
        e = events[i]
        b = c["soft"][m]
        assert ix[b]==i
        assert c["old_relative"][m]==(b if g["x"]["lane"][b]>=g["x"]["lane"][a] else a)
        assert c["primary"][m] in (a,b)
        if a==b:
            continue
        assert g["risk"][b] <= min(.2,g["risk"][a]+.05)
        assert g["x"]["lane"][b]>1.8 and g["value"][b]>=g["value"][a]
        ab = [a,b]
        rows.append(dict(id=e["event_id"],strict=i<strict,open=e["open_play"],
                  simple=bool(c["old_relative"][m]==b),timed=bool(c["primary"][m]==b),
                  played=int(played[b]) if played[a] or played[b] else -1,
                  incomplete=int(truth[i]) if np.isfinite(truth[i]) else None,
                  risk=g["risk"][ab].tolist(),length=g["x"]["distance"][ab].tolist(),
                  gap=g["x"]["lane"][ab].tolist(),value=g["value"][ab].tolist(),
                  **context(meta,periods,e,delay)))
    return dict(menus=len(c["first"]),supported=int(played.sum()),proposals=rows)

def checklock():
    lock = json.loads((HERE/"lock.json").read_bytes())
    for k,v in lock["sha256"].items():
        if sha(HERE/k)!=v:
            raise ValueError(f"Study source changed {k}")

def outpath(mid):
    return PRIVATE/"menus"/f"{mid}.json"

def process(mid):
    start=time.monotonic()
    if mid in VALID:
        checklock()
    pair=paths(mid)
    dst=outpath(mid)
    if dst.exists():
        r=json.loads(dst.read_bytes())
        assert r["code"]==sha(Path(__file__)) and r["raw"]==[sha(p) for p in pair]
        return f"{mid} verified"
    with rw.threadpool_limits(limits=1):
        with patch.object(adapter,"_aligned",both):
            meta,periods,events,audit=adapter.load(mid,*pair)
        count=audit["clock"]["strict"]
        assert len(set(e["event_id"] for e in events))==len(events)
        if mid in DEV:
            games=cached(mid,audit)
        else:
            models=rw.joblib.load(rw.WEIGHTS)
            anchors=[(e["period"],e["passer_idx"],e["fi"]) for e in events]
            games={key:rw.estimate(models,meta,periods,anchors,d) for key,d in rw.TIMES}
        data={k:compact(games[k],events,d,meta,periods,count) for k,d in rw.TIMES}
        r=dict(mid=mid,audit=audit,code=sha(Path(__file__)),raw=[sha(p) for p in pair],data=data)
        tmp=dst.with_suffix(".part")
        tmp.write_text(json.dumps(r,allow_nan=False,default=lambda x:x.item()),encoding="utf8")
        tmp.replace(dst)
    return f"{mid} {len(events)} aligned, {data['marker']['menus']} menus in {time.monotonic()-start:.1f}s"

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("split",choices=("dev","valid"))
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--stream",action="store_true")
    a=parser.parse_args()
    rw.validate()
    todo=(DEV if a.split=="dev" else VALID).copy()
    if a.split=="valid":
        checklock()
    (PRIVATE/"menus").mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        jobs=[]
        start=time.monotonic()
        while todo:
            for mid in todo.copy():
                if a.stream and not all((PRIVATE/"raw"/f"{mid}.{s}").exists() for s in ("json","jsonl.bz2")):
                    continue
                jobs.append(pool.submit(process,mid))
                todo.remove(mid)
            for j in jobs.copy():
                if j.done():
                    print(j.result(),flush=True)
                    jobs.remove(j)
            if not a.stream or time.monotonic()-start>1800:
                break
            if todo:
                time.sleep(3)
        for job in as_completed(jobs):
            print(job.result(),flush=True)
        if todo:
            raise ValueError(f"Missing {todo}")
