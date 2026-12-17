"""Frozen external replication. All individual records are kept in private/."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PRIVATE = HERE/"private"
RAW = PRIVATE/"raw"
PRIOR = ROOT/"arrival_safety"
sys.path.insert(0,str(PRIOR))
from inputs import np, ORIGINAL, ds, clock, sha, prefix, validate as original_checks
from models import frozen, joblib
import adapter
import grades
import projection
import filters
import isolate
from threadpoolctl import threadpool_limits

SPEC = json.loads((HERE/"protocol.json").read_bytes())
SIZES = json.loads((HERE/"sizes.json").read_bytes())
LOCK = json.loads((PRIOR/"results.json").read_bytes())
WEIGHTS = ORIGINAL/"private/models.joblib"
ARMS = ("first","soft","primary","old_relative")
TIMES = (("marker",0),("early",2))


def validate():
    if sha(HERE/"protocol.json") != "af20306e4e04c8e4b7bb57f606359542a9e275d2ecae892f27542b24191c1bed":
        raise ValueError("Changed external protocol")
    if sha(HERE/"sizes.json") != "a1ce301acf8f7cbaf4cf80d1bcb7797e2c0fc478885f950dada3ac32622f1bea":
        raise ValueError("Data manifest changed")
    original_checks()
    checks = [(PRIOR/"results.json","archive"),(WEIGHTS,"weights"),(ORIGINAL/"models.py","models")]
    if any(sha(p)!=SPEC["sources"][k] for p,k in checks):
        raise ValueError("Model lock changed")
    for key,val in LOCK["sources"].items():
        if sha(PRIOR/key)!=val:
            raise ValueError(f"Changed source {key}")
    if sha(PRIOR/"isolate.py")!="0891cb065adfe233fe66f31d75a3225499b3013136be3f192422ddbb613838b1":
        raise ValueError("Relative comparison changed")
    if ds.fingerprint() != json.loads((ORIGINAL/"metrics.json").read_bytes())["extraction"]:
        raise ValueError("Prior observer changed")


def raw_paths(mid):
    if mid not in SPEC["matches"]:
        raise ValueError("Outside external sample")
    paths = [RAW/f"{mid}.{ext}" for ext in ("json","jsonl.bz2")]
    for p in paths:
        if p.stat().st_size!=SIZES[p.name]:
            raise ValueError(f"Missing or truncated input {p.name}")
    return paths


def manifest(mid):
    names = ("run_world.py","adapter.py","protocol.json","sizes.json")
    paths = [HERE/k for k in names]+raw_paths(mid)
    return {p.name:sha(p) for p in paths}


def choose(x,ix,risk,value):
    # Reuse original interfaces. Neither primary policy uses logistic scores.
    p = {}
    for key in filters.MODELS:
        fit = LOCK["model"][key]
        z = (filters.matrix(x,key)-fit["means"])/fit["scales"]
        logit = z @ np.array(fit["coefficients"]) + fit["intercept"]
        p[key] = 1./(1.+np.exp(-logit))
    c, size = filters.decide(ix,risk,value,x,p)
    isolate.alternatives(x,c)
    return {k:c[k] for k in ARMS},size


def estimate(models,meta,periods,events,delay):
    """Produce decisions on the supplied frame, passer and period. No outcome or target arguments."""
    counts = Counter(synchronized=len(events))
    ix,receivers,mat,parts = [],[],[],[]
    for e,(phase,actor,t) in enumerate(events):
        pt,fi = periods[phase],t-delay
        if fi < 10:
            counts["short_prefix"]+=1
            continue
        rows,reason = ds.candidates(meta,pt,actor,fi)
        if not rows:
            counts["missing_"+reason]+=1
            continue
        ids = np.asarray(list(rows))
        x = projection.features(meta,pt,actor,fi,ids,clock)
        if counts["prefix"]<12:
            prefix(meta,pt,actor,fi,ids,x)
            ds.verify_prefix(meta,pt,actor,fi,rows)
            counts["prefix"]+=1
        for j,features in rows.items():
            if list(features)!=models["columns"]:
                raise ValueError("Frozen feature order")
            mat.append(list(features.values()))
            ix.append(e)
            receivers.append(j)
        parts.append(x)
        counts["observed_events"]+=1
        counts["singletons" if len(ids)==1 else "menus"]+=1
    if not parts:
        raise ValueError("No valid observation in match")
    mat,ix,receivers = np.asarray(mat),np.array(ix),np.array(receivers)
    x = {key:np.concatenate([p[key] for p in parts]) for key in parts[0]}
    np.testing.assert_allclose(mat[:,36],x["distance"],atol=1e-8,rtol=0.)
    np.testing.assert_allclose(mat[:,37],x["lane"],atol=1e-8,rtol=0.)
    risk = frozen(models,mat)
    idx,reg = models["value"]["reward_soft"]
    value = reg.predict(mat[:,idx])
    choices,size = choose(x,ix,risk,value)
    counts.update(lanes=len(ix),eligible=int((size>1).sum()))
    assert counts["menus"]==len(size)
    return dict(x=x,ix=ix,receivers=receivers,risk=risk,value=value,
                decisions=choices,size=size,status=dict(counts))


def retrospective(g,meta,periods,events,delay):
    """Freeze every choice before joining actual receivers and later trajectories."""
    ix,ids = g["ix"],g["receivers"]
    target = np.array([e["target_idx"] for e in events])
    truth = np.array([e["incomplete"] for e in events],float)
    played = (ids==target[ix]) & np.isfinite(truth[ix])
    if np.unique(ix[played]).size != played.sum():
        raise ValueError("Duplicate factual action")
    g["played"],g["failure"] = played,np.where(played,truth[ix],np.nan)
    g["status"].update(factual=int(played.sum()),failures=int(truth[ix[played]].sum()))
    # Only grade the union of all policy picks, never a condition for entering a menu.
    result = np.full((len(ix),len(grades.NAMES)+3),np.nan)
    selected = np.unique(np.concatenate(list(g["decisions"].values())))
    for i in selected:
        e = events[ix[i]]
        pt = periods[e["period"]]
        actor,fi = e["passer_idx"],e["fi"]-delay
        result[i,:-3] = grades.grade(meta,pt,actor,fi,ids[i],g["x"]["distance"][i],clock)
        result[i,-3:] = ds.retrospective(meta,pt,actor,fi,[ids[i]])[0]
    g["grades"] = dict(zip((*grades.NAMES,"fixed","fixed25","fixed35"),result.T,strict=True))
    g["status"].update(unique_selected=len(selected),first_graded=int(np.isfinite(result[:,0]).sum()),
                       chains_graded=int(np.isfinite(result[:,1]).sum()))
    return g


def write_game(path,g):
    payload = {k:v for k,v in g.items() if isinstance(v,np.ndarray)}
    for group in ("x","grades","decisions"):
        payload.update({group+"_"+k:v for k,v in g[group].items()})
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,**payload)
    tmp.replace(path)


def path_for(mid,name):
    return PRIVATE/f"{mid}_{name}.npz"


def load_cached(mid):
    rec = json.loads((PRIVATE/f"{mid}.json").read_bytes())
    if rec["manifest"]!=manifest(mid):
        raise ValueError(f"Unverified cache {mid}")
    games={}
    for key,_ in TIMES:
        path = path_for(mid,key)
        if rec[key]["sha256"]!=sha(path):
            raise ValueError(f"Damaged scores {mid}")
        with np.load(path,allow_pickle=False) as f:
            v = dict(f)
        g = dict(mid=mid,status=rec[key]["status"])
        for group in ("x","grades","decisions"):
            pre = group+"_"
            g[group] = {k[len(pre):]:v.pop(k) for k in list(v) if k.startswith(pre)}
        g.update(v)
        games[key] = g
    return games,rec


def process(mid):
    t0 = time.monotonic()
    receipt = PRIVATE/f"{mid}.json"
    if receipt.exists():
        load_cached(mid)
        return f"{mid} unchanged cache"
    with threadpool_limits(limits=1):
        rec = dict(manifest=manifest(mid))
        models = joblib.load(WEIGHTS)
        meta,periods,events,rec["alignment"] = adapter.load(mid,*raw_paths(mid))
        if not events:
            raise ValueError("No marker alignment")
        anchors = [(e["period"],e["passer_idx"],e["fi"]) for e in events]
        outputs = {key:estimate(models,meta,periods,anchors,delay) for key,delay in TIMES}
        for key,delay in TIMES:
            g = retrospective(outputs[key],meta,periods,events,delay)
            path = path_for(mid,key)
            write_game(path,g)
            rec[key] = dict(status=g["status"],sha256=sha(path))
        rec["seconds"]=round(time.monotonic()-t0,2)
        receipt.write_text(json.dumps(rec,indent=2,allow_nan=False,default=lambda v:v.item())+"\n",encoding="utf8")
    return f"{mid} {rec['seconds']}s {rec['marker']['status']}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ids",type=int,nargs="*")
    parser.add_argument("--workers",type=int,default=2)
    args = parser.parse_args()
    validate()
    ids = args.ids or SPEC["matches"]
    for mid in ids:
        raw_paths(mid)
    if args.workers==1:
        for mid in ids:
            print(process(mid),flush=True)
        return
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        jobs = [executor.submit(process,mid) for mid in ids]
        errors = []
        for mid,job in zip(ids,jobs):
            try:
                print(job.result(),flush=True)
            except Exception as exc:
                errors.append(mid)
                print(mid,repr(exc),flush=True)
        if errors:
            raise ValueError(f"Check unprocessed matches {errors}")


if __name__=="__main__":
    main()
