"""Post hoc comparisons isolating the relative-gap rule from the new clock."""
import json

from inputs import HERE, CACHE, ORIGINAL, SPEC, read, np, sha, validate, ds
from study_arrival import comparison, coverage_comparison, screen
from filters import decide

ARMS = ("old_relative","old_relative_same_floor","timed_no_path","primary",
        "old_relative_matched","timed_relative_matched")


def alternatives(x,c):
    a,b = c["first"],c["soft"]
    moves = a!=b
    old = x["lane"][b]-x["lane"][a]
    new = x["arrival"][b]-x["arrival"][a]
    floor = (x["inside"][b]==1)&(x["arrival"][b]>1.8)
    joint = floor & (x["path"][b]>.7)
    np.testing.assert_array_equal(c["primary"],np.where(joint&(new>=0),b,a))
    c["old_relative"] = np.where(old>=0,b,a)
    c["old_relative_same_floor"] = np.where(joint&(old>=0),b,a)
    c["timed_no_path"] = np.where(floor&(new>=0),b,a)
    n = int((c["primary"]!=a).sum())
    candidates = np.flatnonzero(joint & moves)
    for key,score in (("old_relative_matched",old),("timed_relative_matched",new)):
        idx = candidates[np.argsort(-score[candidates],kind="stable")[:n]]
        out = a.copy()
        out[idx]=b[idx]
        c[key] = out
    np.testing.assert_array_equal(c["timed_relative_matched"],c["primary"])


def summary(games):
    report = {}
    for arm in ARMS:
        results = comparison(games,arm)
        report[arm] = dict(switched=results,screen=screen(results))
    report["matched_primary_minus_old_relative"] = coverage_comparison(games,"old_relative_matched")
    report["direct_primary_minus_old_relative"] = comparison(games,"primary",base="old_relative_same_floor")
    report["only_removed_by_path"] = comparison(games,"timed_no_path",base="primary")
    return report


def examples(g,items):
    mid = g["mid"]
    raw,cache,files = ds.files(mid)
    meta,_ = ds.load_or_build_match_cache(mid,raw_dir=raw,cache_dir=cache)
    names = {p["id"]:p["short_name"] for p in json.loads(files[0].read_bytes())["players"]}
    with np.load(ORIGINAL/f"private/{mid}.npz") as data:
        events = data["event_id"]
    for i,row in items:
        if row["matchId"] != mid:
            continue
        c = g["decisions"]
        k, = np.flatnonzero(events[g["ix"][c["first"]]] == row["event"])
        def detail(index):
            j = int(meta.player_ids[g["receivers"][index]])
            return dict(player=names[j],in_quiz=j in [z["id"] for z in row["choices"]],
                        **{key:float(g["x"][key][index]) for key in
                           ("distance","frames","lane","arrival","path","inside")})
        yield dict(question=i,**{key:detail(c[key][k]) for key in ("first","soft","primary")})


def main():
    validate()
    original = json.loads((HERE/"results.json").read_bytes())
    for f,digest in original["sources"].items():
        assert digest==sha(HERE/f)
    games,details = [],[]
    quiz = list(enumerate(json.loads((ORIGINAL.parent/"safe_pass_pairs/private/quiz_data.json").read_bytes()),1))
    for mid in SPEC["development"]+SPEC["replay"]:
        g = read(mid)
        with np.load(CACHE/f"choices_{mid}.npz") as disk:
            p = dict(static_model=disk["p_static"],timed_model=disk["p_timed"])
            c,_ = decide(g["ix"],g["risk"],g["value"],g["x"],p)
            for arm in c:
                np.testing.assert_array_equal(c[arm],disk[arm])
        alternatives(g["x"],c)
        g["decisions"] = c
        games.append(g)
        if mid in SPEC["replay"] and mid in {q["matchId"] for i,q in quiz}:
            details.extend(examples(g,quiz))
    assert len(details)==5
    (CACHE/"quiz.json").write_text(json.dumps(sorted(details,key=lambda q:q["question"]),indent=2)+"\n",encoding="utf8")
    out = dict(scope="Exploratory comparisons after seeing primary results. Holding nominal in-bounds, floor and "
         "path tests fixed, replace only the relative whole-lane comparison with its 0.8 s counterpart. "
         "Matched uses top k relative gaps among joint survivors per game, k from primary switch counts. "
         "Also old relative alone, without arrival, bounds or path checks beyond original eligibility.")
    for group in ("development","replay","six_closed"):
        part = [g for g in games if g["mid"] in original[group]["matches"]]
        out[group] = summary(part)
        assert out[group]["primary"]["switched"]==original[group]["policies"]["primary"]["changed"]
        print(group, out[group]["matched_primary_minus_old_relative"]["clear"])
    out["source_hashes"] = {f:sha(HERE/f) for f in ["results.json","isolate.py"]}
    (HERE/"isolate.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__ == "__main__":
    main()
