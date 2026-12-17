"""Generate readable paired tables from verified aggregate data only."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent
NAMES = dict(soft="Unfiltered proposal",primary="Arrival filter",old_relative="0.8 s relative")
KEYS = ("clear","chain25","chain35","path07")
GRADES = dict(clear="First clear",chain25="Two passes ≤25 m",chain35="Two passes ≤35 m",path07="Path >0.7 m")
TIMES = {"marker":"At the PFF marker","early":"Six native frames earlier"}


def signed(x):
    return "—" if x is None else f"{x:+.2f}"


def effect(v):
    lo,hi=v["ci95_pp"]
    return f"{signed(v['delta_pp'])} [{signed(lo)}, {signed(hi)}]"


def main():
    main=json.loads((ROOT/"results.json").read_bytes())
    offset=json.loads((ROOT/"offset_results.json").read_bytes())
    lines=["# PFF World Cup supporting tables","",
           "Positive changes favor the named policy against minimum frozen risk. Direct comparisons favor "
           "the arrival filter over the 0.8 s relative rule when positive. Effects are percentage points "
           "with 95% match intervals. Every entry uses the available paired grades for that endpoint. "
           "Two-pass grades require a clear first lane and a clear qualifying second pass within the stated limit.",
           ""]
    def row(*args):
        lines.append("| "+" | ".join(map(str,args))+" |")
    def table(*names):
        lines.append("")
        row(*names)
        row("---",*(["---:"]*(len(names)-1)))
    def title(s):
        lines.extend(["",s,""])
    def decision(t):
        table("Policy","Changes","Minimum graded¹","Screen",*(GRADES[k] for k in KEYS))
        for arm,label in NAMES.items():
            a=t["policies"][arm]
            z=a["changed"]
            row(label,z["n"],min(min(v) for k,v in a["graded_by_match"].items() if k in KEYS[:3]),
                a["status"],*[effect(z[k]) for k in KEYS])
        a=t["direct"]["changed"]
        row("Direct on disagreements",a["n"],"—","—",*[effect(a[k]) for k in KEYS])
        lines.extend(["","¹ Smallest number of paired, changed decisions across games and the three primary endpoints."])
    title("## Source alignment")
    table("Game","Outfield","Strictly linked","Failed","Target mapped on failures","Time mismatch",
          "Additional one-frame sensitivity","Median ball distance to passer (m)")
    for mid,a in main["alignment"].items():
        fail=a["coverage"]["incomplete"]
        row(a["home"]+" v "+a["away"],a["source_outfield_passes"],a["matched_native_markers"],fail["passes"],
            fail["mapped_target"],a["exclusions"].get("time_mismatch",0),
            offset["offset_audits"].get(mid,{}).get("added",0),a["ball_passer_gap_m"]["median"])
    for key,time in TIMES.items():
        t=main[key]
        title("## "+time)
        lines.append(f"{t['menus']:,} decisions with at least two options. {t['eligible']:,} had a challenger within the risk limits.")
        decision(t)
        title("### All decisions with joint grades")
        table("Policy","Endpoint","Paired","Reference","Selected","Difference")
        for arm,label in [("primary","Arrival filter"),("old_relative","0.8 s relative"),("direct","Arrival vs 0.8 s")]:
            for k in KEYS:
                v=t["joint"][arm][k]
                row(label,GRADES[k],v["graded"],v["reference"],v["selected"],effect(v))
        title("### By game on changed decisions")
        lines.append("Counts in the last three columns are gains minus losses against the reference on the same decisions.")
        table("Game","Policy","Decisions","Proposals","Kept","Graded first","Δ first","Δ 25 m","Δ 35 m")
        for mid,record in main["by_game"].items():
            b=record[key]
            a=main["alignment"][mid]
            for name in ("primary","old_relative"):
                v=b["policies"][name]["changed"]
                row(a["home"]+" v "+a["away"],NAMES[name],b["menus"],b["policies"]["soft"]["changed"]["n"],
                    v["n"],v["clear"]["graded"],*[v[k]["selected"]-v[k]["reference"] for k in KEYS[:3]])
        title("### Absolute warnings on recorded passes")
        t0=t["factual"]["all"]
        lines.append(f"{t0['attempts']:,} supported attempts included {t0['failures']:,} recorded failures. "
                     "Balanced accuracy is the mean of the true positive and true negative rates.")
        table("Warning","Failed flagged","Completed flagged","Balanced accuracy","Δ vs 0.8 s (pp)")
        for arm,name in (("lane","0.8 s"),("arrival","Arrival"),("path","Synchronized path"),("joint","Arrival or path")):
            v=t0[arm]
            row(name,v["tp"],v["fp"],f"{v['balanced_accuracy']:.1%}",f"{v['delta']*100:+.2f}")
        table("Policy", "Proposal","Changes","Played","Failed when played","Reference played","Other played","Target unavailable")
        for label,block in (("Arrival",t["factual"]["switches"]),("0.8 s relative",t["old_relative_switches"])):
            for key2 in ("kept","vetoed"):
                v=block[key2]
                row(label,key2,v["switches"],v["proposal"]["attempts"],v["proposal"]["failures"],
                    v["reference"]["attempts"],v["other"]["attempts"],v["missing"])
    title("## Same event population at both cutoffs")
    t=main["common"]
    lines.append(f"{t['marker']['menus']:,} multi-option events overlap. Separately, "
                 f"{t['marker']['factual']['all']['attempts']:,} recorded attempts were scoreable both times. "
                 "Early minus marker compares each policy’s advantage over the reference across all four known grades.")
    table("Policy",*(GRADES[k] for k in KEYS))
    for arm,label in NAMES.items():
        row(label,*[effect(t["early_minus_marker_pp"][arm][k]) for k in KEYS])
    title("## Exploratory one-frame sensitivity")
    lines.append("Same PFF marker and choices. Additional halves are accepted only for a consistent one-native-frame "
                 "clock offset. Each game remains one bootstrap unit. The strict analysis above is primary.")
    for key,time in TIMES.items():
        title("### "+time)
        decision(offset[key])
    (ROOT/"tables.md").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
