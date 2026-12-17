"""Build release projections and separate offline grades, without touching prior studies."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
CACHE = HERE / "private"
ORIGINAL = HERE.parent / "pass_research"
sys.path.insert(0, str(ORIGINAL))
import dataset as ds
from dataset import np, sha
from horizon_check import grade as snapshot_grade
import grades
import projection

SPEC = json.loads((HERE/"protocol.json").read_bytes())
PREVIOUS = json.loads((ORIGINAL/"horizon_check.json").read_bytes())
INFO = json.loads((ORIGINAL/"private/fit.json").read_bytes())
GROUPS = ("fit","development","replay")


def clock(d):
    line = PREVIOUS["fit"]
    return np.rint(10*(line["intercept_s"] + line["slope_s_per_m"]*d)).astype(int)


def validate():
    if sha(HERE/"protocol.json") != "a0e654cddfb7937385220d72e28fde3d4366f79658e2f856d278334b91ae3943":
        raise ValueError("Study specification changed")
    ds.validate()
    if sha(ORIGINAL/"horizon_check.json") != SPEC["source"]:
        raise ValueError("Horizon study receipt mismatch")
    for key, digest in PREVIOUS["sha256"].items():
        if sha(ORIGINAL/key) != digest:
            raise ValueError(f"Upstream change in {key}")
    for key in (*GROUPS,"closed"):
        if SPEC[key] != ds.SPEC[key]:
            raise ValueError("Unknown or overlapping games")
    if set(map(int,PREVIOUS["fit"]["by_game"])) != set(SPEC["fit"]):
        raise ValueError("Incorrect clock cohort")


def inputs(mid):
    if not any(mid in SPEC[k] for k in GROUPS):
        raise ValueError("Unauthorized match")
    d, receipt = ds.read(mid)
    manifest = {k:sha(HERE/k) for k in ("inputs.py","grades.py","projection.py","protocol.json")}
    manifest["original"] = receipt["sha256"]
    if mid in SPEC["fit"]:
        if INFO["fit_hashes"][str(mid)] != receipt["sha256"]:
            raise ValueError("Fit cache mismatch")
    else:
        manifest["original_scores"] = sha(ORIGINAL/f"private/scores_{mid}.npz")
        if INFO["games"][str(mid)] != dict(inputs=receipt["sha256"],scores=manifest["original_scores"]):
            raise ValueError("Frozen scores changed")
    return d, manifest


def eligible(meta,pt,actor,fi):
    # The original fitting extraction queried just the recorded teammate.
    # Rebuild the same menu blind to target identity, including other teammates.
    if not pt.is_detected[actor,fi] or not np.isfinite(pt.xy[actor,fi]).all():
        return np.array([],int)
    s = ds.observe(meta,pt,actor,fi)
    own = meta.team_ids == meta.team_ids[actor]
    recent = s["known_now"] & (s["age_s_now"] <= 1.)
    if not (recent & ~own).any():
        return np.array([],int)
    ids = np.flatnonzero(recent & own & (np.arange(len(own)) != actor))
    v = s["last_vel"][ids].astype(float)
    p = s["last_xy"][ids] + s["age_s_now"][ids,None]*v
    half = np.array([meta.pitch_length,meta.pitch_width])/2
    return ids[((np.abs(p)<=half) & (np.abs(p+.8*v)<=half)).all(axis=1)]


def prefix(meta, pt, actor, fi, ids, x):
    masked = SimpleNamespace(period=pt.period, xy=pt.xy[:,:fi+1].copy(),
        ball_xyz=pt.ball_xyz[:fi+1].copy(), is_detected=pt.is_detected[:,:fi+1],
        ball_detected=pt.ball_detected[:fi+1])
    masked.xy[~masked.is_detected] = 7777
    masked.ball_xyz[~masked.ball_detected] = 3333
    np.testing.assert_array_equal(eligible(meta,masked,actor,fi),ids)
    y = projection.features(meta,masked,actor,fi,ids,clock)
    for k in x:
        np.testing.assert_array_equal(x[k], y[k])


def prepare(mid):
    d, manifest = inputs(mid)
    out, log = CACHE/f"{mid}.npz", CACHE/f"{mid}.json"
    if log.exists() and out.exists():
        receipt = json.loads(log.read_bytes())
        if receipt["manifest"] == manifest and receipt["digest"] == sha(out):
            return f"{mid} verified cache"
    raw,cache,_ = ds.files(mid)
    meta, periods = ds.load_or_build_match_cache(mid, raw_dir=raw,cache_dir=cache)
    training = mid in SPEC["fit"]
    ix, receivers, pieces, checks = [], [], [], 0
    for e,actor in enumerate(d["passer_idx"]):
        pt,fi = periods[d["period"][e]],d["fi"][e]
        ids = eligible(meta,pt,actor,fi) if training else d["receivers"][d["ix"]==e]
        if not len(ids):
            continue
        x = projection.features(meta,pt,actor,fi,ids,clock)
        if checks < 12:
            prefix(meta,pt,actor,fi,ids,x)
            checks += 1
        pieces.append(x)
        ix.extend([e]*len(ids))
        receivers.extend(ids)
    ix,receivers = np.asarray(ix),np.asarray(receivers)
    x = {k:np.concatenate([p[k] for p in pieces]) for k in pieces[0]}
    played = d["target_idx"][ix] == receivers
    old = played if training else np.ones(len(ix),bool)
    np.testing.assert_array_equal(ix[old],d["ix"])
    np.testing.assert_array_equal(receivers[old],d["receivers"])
    for key in ("distance","lane"):
        archived = d["x"][:,d["columns"].tolist().index(key)]
        np.testing.assert_allclose(x[key][old],archived,rtol=0,atol=1e-8)
    if not training:
        np.testing.assert_array_equal(x["lane"]>1.8,archived>1.8)
    # Future data are used here exclusively to generate retrospective targets.
    y = np.full((len(ix),len(grades.NAMES)),np.nan)
    for i,(e,j) in enumerate(zip(ix,receivers)):
        args = (meta,periods[d["period"][e]],d["passer_idx"][e],d["fi"][e],j,x["distance"][i],clock)
        if training:
            y[i,0] = snapshot_grade(*args)[0]
        else:
            y[i] = grades.grade(*args)
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,ix=ix,receivers=receivers,**x,y=y)
    tmp.replace(out)
    status = dict(events=len(np.unique(ix)),lanes=len(ix),played=int(played.sum()),prefix=checks,
                  available=int(np.isfinite(y[:,0]).sum()))
    log.write_text(json.dumps(dict(manifest=manifest,digest=sha(out),status=status),indent=2)+"\n",encoding="utf8")
    return f"{mid} {status}"


def read(mid):
    d,manifest = inputs(mid)
    out = CACHE/f"{mid}.npz"
    receipt = json.loads((CACHE/f"{mid}.json").read_bytes())
    if receipt["digest"] != sha(out) or receipt["manifest"] != manifest:
        raise ValueError(f"Stale features {mid}")
    with np.load(out, allow_pickle=False) as f:
        x = dict(f)
    ix, ids, y = x.pop("ix"),x.pop("receivers"),x.pop("y")
    played = ids == d["target_idx"][ix]
    grades_by_name = dict(zip(grades.NAMES,y.T,strict=True))
    g = dict(mid=mid, ix=ix, receivers=ids, x=x, grades=grades_by_name, played=played,
             failure=np.where(played,d["incomplete"][ix],np.nan), status=receipt["status"])
    if mid not in SPEC["fit"]:
        g["grades"].update(dict(zip(("fixed","fixed25","fixed35"),d["truth"].T,strict=True)))
        with np.load(ORIGINAL/f"private/scores_{mid}.npz",allow_pickle=False) as z:
            g["risk"],g["value"] = z["risk_frozen"],z["reward_soft"]
    return g


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("groups",nargs="+",choices=GROUPS)
    parser.add_argument("--workers",type=int,default=3)
    args = parser.parse_args()
    validate()
    CACHE.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for group in dict.fromkeys(args.groups):
            for status in pool.map(prepare, SPEC[group]):
                print(group,status,flush=True)
