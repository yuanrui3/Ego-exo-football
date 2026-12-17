"""Read-only end-to-end checks on cached evidence and regenerated choices."""
import json
from inputs import SPEC, PREVIOUS, HERE, CACHE, read, np, validate, sha
from study_arrival import fit, predict, summary
import isolate


def plain(x):
    return json.loads(json.dumps(x,allow_nan=False,default=lambda v:v.item()))


def main():
    validate()
    baseline = json.loads((HERE/"results.json").read_bytes())
    extra = json.loads((HERE/"isolate.json").read_bytes())
    for name,digest in {**baseline["sources"],**extra["source_hashes"]}.items():
        if sha(HERE/name)!=digest:
            raise ValueError(f"Changed file {name}")
    for mid,digest in baseline["cache_receipts"].items():
        if sha(CACHE/f"{mid}.json")!=digest:
            raise ValueError(f"Changed receipt {mid}")
    train = [read(mid) for mid in SPEC["fit"]]
    models, info = fit(train)
    assert baseline["model"]==plain(info)
    for g in train:
        g["p"] = predict(models,g["x"])
    assert plain(summary(train))==baseline["fit"]
    games = {}
    for mid in SPEC["development"]+SPEC["replay"]:
        g = read(mid)
        x, ix, risk, value = g["x"],g["ix"],g["risk"],g["value"]
        p = predict(models,x)
        c,size = isolate.decide(ix,risk,value,x,p)
        with np.load(CACHE/f"choices_{mid}.npz") as saved:
            for key,arr in dict(**c,ix=ix,recipients=g["receivers"],p_static=p["static_model"],
                                p_timed=p["timed_model"]).items():
                np.testing.assert_array_equal(arr,saved[key])
        # Independent menu loop for the reference, original proposal and veto.
        counts = []
        for e in np.unique(ix):
            ids = np.flatnonzero(ix==e)
            if len(ids)<2:
                continue
            a = min(ids,key=lambda i:risk[i])
            candidates = [a]+[j for j in ids if j!=a and x["lane"][j]>1.8 and
                              risk[j]<=min(.2,risk[a]+.05)]
            b = max(candidates,key=lambda i:value[i])
            keep = x["arrival"][b]>1.8 and x["arrival"][b]>=x["arrival"][a]
            keep = keep and x["path"][b]>.7 and x["inside"][b]==1
            counts.append([a,b,b if keep else a])
        np.testing.assert_array_equal(counts,np.column_stack([c[k] for k in ("first","soft","primary")]))
        g.update(decisions=c,size=size,p=p)
        assert plain(summary([g],False))==baseline["by_game"][str(mid)]
        games[mid] = g
    groups = {k:[games[m] for m in baseline[k]["matches"]] for k in ("development","replay","six_closed")}
    for k,selected in groups.items():
        assert plain(summary(selected))==baseline[k]
    for g in games.values():
        isolate.alternatives(g["x"],g["decisions"])
    for k,selected in groups.items():
        assert plain(isolate.summary(selected))==extra[k]
    for key in ("clear","chain25","chain35"):
        old = PREVIOUS["replay"]["soft_vs_frozen"]["switched"][key]
        now = baseline["replay"]["policies"]["soft"]["changed"][key]
        assert all(old[k]==v for k,v in now.items())
    print("All sources, fitted models, saved choices, menu loops, group results and prior replay checked.")


if __name__ == "__main__":
    main()
