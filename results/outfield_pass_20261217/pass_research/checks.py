"""Post-protocol diagnostics. Does the richer policy beat the simpler one head-to-head?"""
import csv
from collections import Counter
import json

from dataset import SPEC, HERE, WORK, PRIVATE, read, files, np, validate, sha
from models import factual
from study import load, select_top
import policy


def flags(mid, d, rows):
    use = set(d["event_id"][rows].tolist())
    counts = Counter()
    with files(mid)[2][1].open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["event_id"] in use:
                counts[row["pass_outcome"]+"_"+(row.get("high_pass") or "missing")] += 1
    if sum(counts.values()) != len(use):
        raise ValueError("Provider event join")
    return counts


def audit(mid, info):
    game = load(mid, info)
    d, _ = read(mid)
    with np.load(PRIVATE/f"scores_{mid}.npz") as f:
        s = dict(f)
    choices, truth = game["policy"]
    col = {k:v for k,v in zip(d["columns"],d["x"].T)}
    second = policy.choose(d["ix"], s["risk_frozen"], col["lane"], col["context_progress_m"],
                           s["reward_soft"], s["reward_full"])
    for k in ("size","first","full"):
        assert np.array_equal(choices[k], second[k])
    choices["soft"] = second["hard"]
    for k in ("full","hard","soft","advanced"):
        assert np.array_equal(d["ix"][choices[k]], d["ix"][choices["first"]])
    if mid in SPEC["replay"]:
        path = WORK/f"outfield_remaining_20261208T045439Z/private/scores/{mid}.npz"
        with np.load(path) as f:
            mask = f["outfield"]
            assert mask.dtype == bool
            for key, target in (("event", d["event_id"]), ("y", d["incomplete"]),
                                ("movement_causal__cv_physics_hgb", s["historical"])):
                if not np.array_equal(f[key][mask], target):
                    raise ValueError("Archived replay scores do not match")
    _, ev = factual(d)
    t = game["table"]
    ok = np.isfinite(t["reward"])
    counts = Counter()
    for k in ("frozen","full"):
        top = select_top(t["mid"], np.ones(len(ok),bool), t["risk_"+k])
        counts[k+"_alerts"] = int(top.sum())
        counts[k+"_caught"] = int(t["incomplete"][top].sum())
    counts["failures"] = int(t["incomplete"].sum())
    counts["events"] = len(ok)
    left, right = [select_top(t["mid"], ok, t["reward_"+k]) for k in ("hard","full")]
    counts["top_n"] = int(left.sum())
    counts["top_overlap"] = int((left & right).sum())
    return dict(choices=choices, truth=truth, risk=s["risk_frozen"], high=flags(mid,d,ev), counts=counts)


def direct(games, before, after):
    pairs, changed, delta = [], [], []
    for g in games:
        a, b = (g["choices"][k] for k in (before,after))
        swap = a != b
        pairs.append((g["truth"][a],g["truth"][b]))
        changed.append((g["truth"][a[swap]], g["truth"][b[swap]]))
        delta.extend(g["risk"][b[swap]] - g["risk"][a[swap]])
    return dict(all=policy._compare(pairs), disagreements=policy._compare(changed),
                mean_risk_change_on_disagreements=float(np.mean(delta)) if delta else None)


def aggregate(games):
    return dict(flags=dict(sum((g["high"] for g in games),Counter())),
                ranking=dict(sum((g["counts"] for g in games),Counter())),
                full_vs_hard=direct(games,"hard","full"),
                soft_vs_hard=direct(games,"hard","soft"),
                soft_vs_frozen=direct(games,"first","soft"),
                full_vs_frozen=direct(games,"first","full"))


def main():
    validate()
    info = json.loads((PRIVATE/"fit.json").read_bytes())
    metrics = json.loads((HERE/"metrics.json").read_bytes())
    if info["models_sha256"] != metrics["fit"]["models_sha256"]:
        raise ValueError("Changed weights")
    for name, digest in metrics["sources"].items():
        if sha(HERE/name) != digest:
            raise ValueError("Changed source")
    games = {mid:audit(mid, info) for mid in SPEC["development"] + SPEC["replay"]}
    out = dict(note="Exploratory, after reviewing the primary findings. Same locked predictions. "
                    "Disagreements compare both choices on identical menus. No label enters a decision.",
               archived_parity_rows=sum(metrics["by_game"][str(k)]["flow"]["outfield"] for k in SPEC["replay"]),
               by_game={k:aggregate([v]) for k,v in games.items()})
    for split in ("development","replay","six_closed"):
        out[split] = aggregate([games[mid] for mid in metrics[split]["matches"]])
        assert out[split]["full_vs_frozen"]["disagreements"] == metrics[split]["pooled"]["policy"]["full"]["switched"]
        print(split, out[split]["flags"], out[split]["ranking"])
    (HERE/"checks.json").write_text(json.dumps(out, indent=2, allow_nan=False)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
