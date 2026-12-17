"""Build a portable, aggregate-only HTML comparison of unchanged choices."""
from pathlib import Path
import json
from html import escape

ROOT = Path(__file__).resolve().parent
MATCHES = {"replay": "All seven games", "six_closed":"Six confirmed games"}
PAIRS = {
    "soft_vs_frozen": ("Gradual vs safest", "Gradual distance weighting", "Minimum frozen risk"),
    "hard_vs_frozen": ("25 m vs safest", "25 m outlet model", "Minimum frozen risk"),
    "full_vs_frozen": ("Full vs safest", "Full tactical model", "Minimum frozen risk"),
    "soft_vs_hard": ("Gradual vs 25 m", "Gradual distance weighting", "25 m outlet model")
}
GRADES = {"clear":"First lane clear","chain25":"Clear route · 25 m","chain35":"Clear route · 35 m"}


def chart(title, table):
    rows = []
    for key, name in GRADES.items():
        v = table[key]
        delta = v["delta_pp"]
        left, width = 50+min(0., delta)*2.5, abs(delta)*2.5
        if left < 0 or left + width > 100:
            raise ValueError("Chart range exceeded")
        color = "positive" if delta >= 0 else "negative"
        lo,hi = v["ci95_pp"]
        rows.append(f"""<div class="row"><div>{name}<strong class="{color}">{delta:+.1f} pp</strong></div>
        <div class="track"><i class="{color}" style="left:{left:.3f}%;width:{width:.3f}%"></i></div>
        <small>{v['reference']} → {v['selected']} of {v['graded']}<span>95% interval [{lo:+.1f}, {hi:+.1f}]</span></small></div>""")
    return f"""<article><h3>{escape(title)}</h3><div class="axis"><span>−20 pp</span><span>0</span><span>+20 pp</span></div>
    {''.join(rows)}</article>"""


def build():
    results = json.loads((ROOT/"horizon_check.json").read_bytes())
    buttons, panels, css = [], [], []
    for group,items in (("games",MATCHES),("model",{k:v[0] for k,v in PAIRS.items()})):
        buttons.extend(f'<input type="radio" name="{group}" id="{k}" '+("checked " if i==0 else "")+
            f'><label for="{k}">{escape(v)}</label>' for i,(k,v) in enumerate(items.items()))
        buttons.append('<div class="break"></div>')
    for block in MATCHES:
        for key, (_,candidate,base) in PAIRS.items():
            a = results[block][key]["matched_timing"]
            n = a["fixed"]["n"]
            assert n == a["varying"]["n"] and all(t[k]["graded"] == n for k in GRADES for t in a.values())
            anchor = block+"_"+key
            css.append(f"#{block}:checked ~ #{key}:checked ~ #{anchor}{{display:block}}")
            panels.append(f"""<section id="{anchor}"><h2>{candidate} compared with {base.lower()}</h2>
            <p>They chose different receivers on <b>{n:,} of {results[block]['menus']:,}</b> decisions.
            Both charts grade only those {n:,}. Counts run from the reference to the candidate.</p>
            <div class="charts">{chart("Fixed at 0.8 s per pass",a["fixed"])}
            {chart("Time estimated from distance",a["varying"])}</div></section>""")
    page = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Passing decisions · When does the ball arrive?</title><style>
*{box-sizing:border-box}body{margin:0;background:#f3f4ee;color:#142f32;font:16px/1.5 system-ui, sans-serif}
main{margin:auto;max-width:1060px;padding:42px 5vw}header{font-size:.75rem;text-transform:uppercase;letter-spacing:.13em;font-weight:700;color:#216567}
h1{font:normal clamp(2rem,5vw,3.25rem)/1.07 Georgia,serif;letter-spacing:-.025em;margin:18px 0}
p{max-width:80ch;color:#40565a;margin:10px 0 19px}b{color:#143539}
input{position:absolute;opacity:0;width:1px;height:1px}label{display:inline-block;cursor:pointer;
background:#fcfcfa;border:1px solid #b9c9c3;border-radius:30px;padding:7px 14px;margin:0 7px 7px 0;font-size:.9rem}
input:focus-visible+label{outline:3px solid #235ecf;outline-offset:2px}
input:checked+label{color:white;background:#174847;border-color:#174847}
section{display:none;margin:20px 0}h2{font-size:1.23rem;margin-bottom:6px}h3{font-size:1.03rem;margin:0 0 12px}
.charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(325px,100%),1fr));gap:16px}
article{background:white;border:1px solid #dce2dc;border-radius:14px;padding:21px 24px;box-shadow:0 2px 4px #30513e08}
.axis,small{display:flex;flex-wrap:wrap;gap:3px;justify-content:space-between;color:#516669;font-size:.78rem}
.row{padding:12px 0 14px;border-top:1px solid #e4e9e7;font-variant-numeric:tabular-nums}
.row:last-child{padding-bottom:0}.track{height:14px;background:#edf1ee;margin:9px 0;position:relative}
.track:after{content:'';position:absolute;left:50%;height:22px;top:-4px;border-left:1px solid #34575a}
i{display:block;position:absolute;top:0;height:100%;background:currentColor}
.positive{color:#007667}.negative{color:#ba452d}strong{float:right}
footer{font-size:.89rem}summary{cursor:pointer;font-weight:650}a{color:#106255}
@media (max-width:490px){main{padding:24px 16px}article{padding:16px}.row{font-size:.9rem}label{font-size:.82rem}}
"""+"".join(css)+"""</style><main><header>Ego–Exo Football &nbsp; / &nbsp; A-League replay &nbsp; / &nbsp; 16 Dec 2026</header>
<h1>When does the ball arrive?</h1>
<p>Allow more time for longer passes and the safety verdict changes. Choose a comparison to see what happens to the <b>same decisions</b> under two timing assumptions.</p>
"""+"".join(buttons+panels)+"""
<footer><p>Gains point right. Losses point left. Differences are in percentage points (pp).
A clear route needs both a clear first lane and a clear forward pass within the stated distance.
These are positions from recorded play. They cannot establish what would have happened had the player chosen differently.</p>
<details><summary>How to read the comparison</summary>
<p>All options start with the lowest estimated failure risk. Challengers need projected clearance above 1.8 m and estimated risk at most 20% and within five points of that minimum.
The 25 m model uses a hard limit on the receiver’s next pass. Gradual weighting smooths distance, clearance and progress. The full model adds motion and tactical context.</p>
<p>Fixed timing checks defenders at 0.8 and 1.6 seconds. The exploratory alternative estimates each pass at 0.504 seconds plus 0.057 seconds per metre from tracked completions. Neither checks every point along the ball’s flight. The 95% intervals resample whole games. The six-game view excludes one inconsistent match status.</p></details>
<p><a href="report.md">Research report</a> &nbsp;·&nbsp; <a href="horizon_check.json">Source tables</a></p></footer></main></html>"""
    (ROOT/"compare.html").write_text(page, encoding="utf8")


if __name__ == "__main__":
    build()
