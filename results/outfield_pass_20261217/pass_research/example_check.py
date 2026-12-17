"""Replay the historical 165 curated pairs on identical timings to horizon_check.py."""
from collections import Counter
import json
from dataset import SPEC, WORK, HERE, PRIVATE, files, sha, validate, read, np, load_or_build_match_cache
from horizon_check import grade


def main():
    validate()
    horizon = json.loads((HERE/"horizon_check.json").read_bytes())
    dist = json.loads((HERE/"distance_audit.json").read_bytes())
    for root, hashes in ((WORK,dist["sha256"]),(HERE,horizon["sha256"])):
        for key, value in hashes.items():
            if sha(root/key) != value:
                raise ValueError(f"Evidence changed {key}")
    source = WORK/"safe_pass_pairs/private"
    old = json.loads((source/"replay.json").read_bytes())
    quiz = {(r["matchId"],r["event"]):i for i,r in enumerate(json.loads(
        (source/"quiz_data.json").read_bytes()),1)}
    assert len(quiz) == 5 and len(old) == 165
    fit = horizon["fit"]

    def varying(distance):
        return np.rint(10*(fit["intercept_s"] + fit["slope_s_per_m"]*distance)).astype(int)

    def fixed(distance):
        return np.full(np.shape(distance), 8)

    agg = {k:Counter() for k in ("all","unique","quiz")}
    cases = {}
    for mid in SPEC["replay"]:
        d, _ = read(mid)
        raw, cache, inputs = files(mid)
        meta, pts = load_or_build_match_cache(mid, raw_dir=raw, cache_dir=cache)
        names = {p["id"]:p["short_name"] for p in json.loads(inputs[0].read_bytes())["players"]}
        lookup = {pid:i for i,pid in enumerate(meta.player_ids)}
        for row in (r for r in old if r["match"] == mid):
            event, = np.flatnonzero(d["event_id"] == row["event"])
            question = quiz.get((mid,row["event"]))
            period, fi, actor = (d[k][event] for k in ("period","fi","passer_idx"))
            assert period == row["period"] and fi+pts[period].start_frame == row["frame"]
            assert actor == lookup[row["passer"]]
            saved = row["grade"]
            values = {}
            for tag, frames in (("fixed",fixed),("variable",varying)):
                pair = []
                for side in ("a","b"):
                    j = lookup[row[side]]
                    index, = np.flatnonzero((d["ix"] == event) & (d["receivers"] == j))
                    detail = {} if question else None
                    result = grade(meta, pts[period], actor, fi, j, d["x"][index,36], frames, detail)
                    if not np.isfinite(result).all():
                        raise ValueError("Missing paired grade")
                    if frames is fixed:
                        assert result[0] == saved["clear_"+side]
                        assert result[1] == (saved["clear_"+side] and saved["outlet_"+side])
                    pair.append(result)
                    if question:
                        detail["receiver"] = names[row[side]]
                        detail["grade"] = result.tolist()
                        for pid, route in detail["routes"].items():
                            route["name"] = names[pid]
                        cases.setdefault(question, {})[tag+"_"+side] = detail
                a,b = pair
                values[tag+"_both_clear"] = int(a[0] and b[0])
                for z, limit in ((1,25),(2,35)):
                    key = tag+str(limit)
                    values[key+"_unique_a"] = int(a[z] and b[0] and not b[z])
                    values[key+"_unique_b"] = int(b[z] and a[0] and not a[z])
                    values[key+"_both"] = int(a[z] and b[z])
                    values[key+"_neither_clear_route"] = int(a[0] and b[0] and not a[z] and not b[z])
            values["same_across_four"] = int(all(values[x+"_unique_a"] for x in
                                                ("fixed25","fixed35","variable25","variable35")))
            values["n"] = 1
            agg["all"].update(values)
            if values["fixed25_unique_a"]:
                agg["unique"].update(values)
            if question:
                agg["quiz"].update(values)
    for name, count in (("all",165),("unique",59),("quiz",5)):
        assert agg[name]["n"] == count
        print(name, {k:v for k,v in agg[name].items() if k.startswith("variable") or k=="same_across_four"})
    assert agg["unique"]["fixed35_unique_a"] == 29 and agg["quiz"]["fixed35_unique_a"] == 2
    out = dict(note="Post hoc geometry. A and B follow the original research order. Unique requires "
        "both first lanes clear. Four checks use fixed or distance-based arrivals at both length limits.",
        groups=agg)
    (HERE/"example_check.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
    (PRIVATE/"examples.json").write_text(json.dumps(cases,indent=2,default=lambda v:v.item())+"\n",encoding="utf8")


if __name__ == "__main__":
    main()
