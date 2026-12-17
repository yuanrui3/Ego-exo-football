"""Verify the new study against its inputs and recompute decisions independently."""
from collections import Counter
import argparse
import json

from run_world import HERE, PRIVATE, SPEC, TIMES, load_cached, np, sha, validate
from summary_world import summarize


def independent(g):
    """A separate loop checks each rule on unchanged inputs before writing results."""
    ix,x,risk,value = g["ix"],g["x"],g["risk"],g["value"]
    c = g["decisions"]
    rows = []
    for e in np.unique(ix):
        ids = np.flatnonzero(ix==e)
        assert len(set(g["receivers"][ids]))==len(ids)
        assert g["played"][ids].sum()<=1
        if len(ids)<2:
            continue
        a = min(ids,key=lambda j:risk[j])
        challengers = [j for j in ids if j!=a and x["lane"][j]>1.8 and risk[j]<=min(.2,risk[a]+.05)]
        b = max([a]+challengers,key=lambda j:value[j])
        ok = (x["arrival"][b]>1.8 and x["arrival"][b]>=x["arrival"][a] and
              x["path"][b]>.7 and x["inside"][b])
        simple = x["lane"][b]>=x["lane"][a]
        rows.append([a,b,b if ok else a,b if simple else a,len(challengers)+1])
    np.testing.assert_array_equal(np.array(rows,dtype=int).reshape(-1,5),np.column_stack([
        c["first"],c["soft"],c["primary"],c["old_relative"],g["size"]]))
    for suff in ("","_early","_late"):
        y = g["grades"]
        pairs = [(y["chain25"+suff],y["chain35"+suff]),(y["chain35"+suff],y["clear"+suff]),
                 (y["path18"],y["path07"])]
        assert not any(np.any(a>b) for a,b in pairs)
    assert np.array_equal(g["played"],np.isfinite(g["failure"]))
    assert g["status"]["menus"]==len(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    validate()
    pairs,alignment = [],{}
    for mid in SPEC["matches"]:
        pair, receipt = load_cached(mid)
        for key,_ in TIMES:
            independent(pair[key])
        a = receipt["alignment"]
        assert a["match_id"]==mid
        assert a["event_sha256"]==receipt["manifest"][f"{mid}.json"]
        assert a["tracking_sha256"]==receipt["manifest"][f"{mid}.jsonl.bz2"]
        assert a["coverage"]["all"]["passes"]==a["matched_native_markers"]
        assert all(pair[k]["status"]["synchronized"]==a["matched_native_markers"] for k,_ in TIMES)
        if set(a["outcome_codes"])-set("BCDGIOS")-{"missing"}:
            raise ValueError(f"Unknown PA outcome in {mid}")
        shift = a["two_frame_shift_ms"]
        if not (200. <= shift["min"] <= shift["max"] <= 201.):
            raise ValueError(f"Verify native rate shift for {mid}")
        if a["marker_clock_error_ms"]["max"] > 1.0:
            raise ValueError("Clock threshold exceeded")
        alignment[mid] = a
        pairs.append(pair)
        print(mid,a["home"],a["away"],a["matched_native_markers"],flush=True)
    results = summarize(pairs)
    results["alignment"] = alignment
    results["alignment_total"] = {k:sum(a[k] for a in alignment.values()) for k in
                                  ("source_pa","source_outfield_passes","matched_native_markers")}
    for key in ("all","complete","incomplete"):
        results["alignment_total"][key] = dict(sum((Counter(a["coverage"].get(key,{})) for a in alignment.values()),Counter()))
    results["source_sha256"] = {name:sha(HERE/name) for name in
        ("adapter.py","protocol.json","run_world.py","summary_world.py","finalize.py","sizes.json")}
    results["pff_helpers_sha256"] = {name:sha(HERE.parent/"pff_match_check_3812"/name)
                                      for name in ("frozen_adapter.py","release_timing.py")}
    results["receipt_sha256"] = {m:sha(PRIVATE/f"{m}.json") for m in SPEC["matches"]}
    for key,_ in TIMES:
        b=results[key]
        for arm,stat in b["policies"].items():
            v=stat["changed"]
            print(key,arm,b["menus"],v["by_match"],stat["status"],
                  [(k,v[k]["graded"],v[k]["delta_pp"]) for k in ("clear","chain25","chain35")])
    doc = json.dumps(results,indent=2,allow_nan=False)+"\n"
    path = HERE/"results.json"
    if args.check:
        if doc!=path.read_text(encoding="utf8"):
            raise ValueError("Changed evidence")
        print("Aggregate tables reproduced exactly.")
    else:
        path.write_text(doc,encoding="utf8")


if __name__=="__main__":
    main()
