"""Make human-readable tables from the public aggregate files only."""
from pathlib import Path
import json
HERE=Path(__file__).resolve().parent

LABELS=dict(advance_keep="Advance ≥10 m and keep or shoot",kept_or_shot="Keep or shoot",failed="First pass incomplete",
  progress="Advance ≥10 m",direct="Advance on initial reception",onward="Qualifying next pass to a third player",
  third="Third player at least 10 m ahead",retained="Possession through five seconds",received="Intended receipt verified",
  visible_progress="Advance with both positions visible",shot="Shot",threat="Box entry or shot",turnover="Live opponent takes over",
  deep_loss="Live loss in own third",unresolved="Completion without verified intended receipt",
  redirected="Completion to different player",no_position="Missing position on a checked action",pressured="Pressure at release",
  free="Unpressured receipt",escape="Free after pressure at release",escape_P="Free after direct pressure at release")
VIEWS=dict(main="Simple at marker",strict="Strict clock only",early="0.2002 s earlier",timed="Arrival comparison",unfiltered="All utility switches")
NAMES=dict(x="Passer x (m)",wide="Absolute y (m)",near="Nearest defender (m, capped)",density="Defenders within 10 m",
  ahead="Known defenders ahead",reference_risk="Reference risk (fraction)",proposed_risk="Proposal risk (fraction)",
  original_length="Reference length (m)",proposal_length="Proposal length (m)",chosen_length="Chosen length (m)",
  forward="Chosen forward displacement (m)",pressured="Any pressure (fraction)")
def fmt(v,signed=False):
    if v is None:
        return "—"
    return ("{:+.1f}" if signed else "{:.1f}").format(v).replace("-","−")
def num(r):
    return f"{r['yes']}/{r['n']}" if r["n"] else "—"
def rate(r):
    return f"{num(r)} ({fmt(r['pct'])}%)" if r["n"] else "—"
def diff(v):
    if v["pp"] is None:
        return "—"
    if v["lo"] is None:
        return fmt(v["pp"],True)+" [insufficient draws]"
    return f"{fmt(v['pp'],True)} [{fmt(v['lo'],True)}, {fmt(v['hi'],True)}]"
def make(z):
    def table(head,rows):
        body.append("| "+" | ".join(head)+" |")
        body.append("|:---|"+"---:|"*(len(head)-1))
        for row in rows:
            body.append("| "+" | ".join(map(str,row))+" |")
        body.append("")
    c=z["comparisons"]
    f=z["flow"]
    d=z["diagnostics"]
    games=z["games"]
    body=[f"# Phase 3 · {z['split'].capitalize()} across {len(games)} games","",
       "[Decision and interpretation](report.md) · [Fixed protocol](protocol.md) · [Aggregate data]("+z['split']+".json)","",
       "Each contrast subtracts the original low-risk choice from the proposed choice. Positive differences favor the proposal for progress and retention. Negative differences favor it for failures and losses. Brackets show 95% intervals from 10,000 whole-match resamples. Columns with percentages are unadjusted. Intervals and differences use percentage points.","",
       "## Observed outcomes on the simple rule’s switches","",
       "Each attempt enters once per analysis. A different decision was made on each side of a comparison. Pressure subgroups include failed first passes. A shot ends the retention check. Box entry requires an action in the box after a release outside it. A turnover requires a live opposing takeover, so an interruption or an unconfirmed possession is not automatically a turnover.",""]
    table(["Outcome","Original","Proposal","Raw difference","Adjusted difference"],[
        [LABELS[k],rate(r["reference"]),rate(r["proposed"]),diff(r["crude"]),diff(r["adjusted"])] for k,r in c["main"].items()])
    body+=["## Coverage and sensitivity","",
      "An open-play switch outside the two choices means the recorded target was different or no factual match was possible. The earlier observations move the model cutoff while the recorded outcome window stays anchored to the pass. The timed and unfiltered rules differ in which switches they accept. Their samples overlap.",""]
    table(["Rule","All switches","Open play","Outside pair","Original","Proposal"],[
         [VIEWS[k],r["changes"],r["open"],r["outside"],r["reference"],r["proposed"]] for k,r in f["by_condition"].items()])
    keys=["advance_keep","kept_or_shot","failed","onward"]
    lines=[]
    for k,v in c.items():
        lines.append([VIEWS[k]]+[diff(v[y]["adjusted"]) for y in keys])
    for k,name in [("team","Within team and game"),("chosen","Also chosen length and direction")]:
        lines.append([name]+[diff(d[k][y]["adjusted"]) for y in keys])
    table(["Analysis","Advance and keep or shoot","Keep or shoot","Incomplete","Next pass"],lines)
    body+=["## Overlap and pre-pass context","",
           "The adjusted comparison uses match effects, position, defender pressure and structure, original estimated risk and both options’ lengths. The team check absorbs a separate intercept per team within each fixture. The additional length and direction check also conditions on which action was chosen. These adjustments cannot remove selection on unobserved information.","",
           f"The narrower comparison matched {d['matched']['pairs']} pairs in {d['matched']['games']} games. It required the same pressure class, a starting position within 20 m along the pitch, and original risks within five points. It then used proximity in field position, defender gap and risk without replacement. Matched estimates are raw within-pair differences.",""]
    table(["Outcome","Pairs","Original successes or events","Proposal successes or events","Paired difference"],
           [[LABELS[k],v["n"],v["reference"],v["proposed"],diff(v["crude"])] for k,v in d["matched"]["results"].items()])
    body+=["The last two columns use the difference in means divided by the pooled standard deviation. Large absolute values indicate that the groups still differ on that measure. The two chosen-action rows describe what happened and are excluded from the main adjustment.",""]
    def dp(v):
        return f"{v:.3f}" if v is not None else "—"
    table(["Context","Original","Proposal","Standardized gap","After matching"],
          [[NAMES[k],dp(v["reference"]),dp(v["proposed"]),dp(v["smd"]),dp(d["matched"]["balance"].get(k,{}).get("smd"))] for k,v in d["balance"].items()])
    body+=["## Per-match attempts","",
           "Counts list the original choice first and the proposal second. Advance requires a gain of 10 m and possession through second five or a shot. Next pass requires another 5 m from receipt and 10 m net to a third player.",""]
    def game_line(g):
        v=g["by_condition"]["main"]
        def cells(k):
            return " · ".join(num(a) for a in v["outcomes"][k])
        return [g["name"],v["open"],v["outside"]]+[cells(k) for k in keys]
    table(["Fixture","Open switches","Outside","Advance","Keep or shoot","Incomplete","Next pass"],[game_line(g) for g in games.values()])
    body+=["## Alignment audit","",
      "All counts refer to regulation periods. Added rows require an entire half with a single consistent one-frame offset, retaining the embedded marker. Clock exclusions are part of all exclusions. Menus require at least two observed options, independent of whether the recorded target is one of them.",""]
    def link_line(name,r):
        return [name]+[r[k] for k in ("outfield","strict","offset","excluded","missed_clock","linked","marker_menus")]
    table(["Fixture","Outfield","Strict","Added","All excluded","Clock excluded","Linked","Menus"],
          [link_line(str(mid)+" · "+r["name"],r) for mid,r in games.items()]+[link_line("Total",f)])
    body+=[f"There were {f['missing_frames']} missing native frames and {f['unmatched_tracking']} tracking player rows without a matched shirt. Each game remains one resampling unit even where only part passed the clock check.",""]
    return "\n".join(body)
if __name__=="__main__":
    for split in ("development","validation"):
        z=json.loads((HERE/(split+".json")).read_bytes())
        (HERE/(split+".md")).write_text(make(z),encoding="utf8")
