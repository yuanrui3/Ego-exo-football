# Outfield pass risk on an unused A-League match

**Melbourne Victory vs Central Coast Mariners, March 8, 2025.** Using predicted head orientation and a wider field of view when the model was uncertain raised average precision for incomplete passes from **0.4860 to 0.5348**. The paired gain was **4.88 points** (95% interval **−1.68 to +11.56**). This fresh match produced a gain in the same direction as the previous study, with an interval that includes zero.

## What was tested

Match `2006363` was the earliest completed fixture in SkillCorner’s pinned match catalog outside all twelve matches used for training, development and earlier evaluation. The fixture, comparator, primary outcome and success criterion were registered before downloading its tracking or events. Both methods scored the same passes using the same frozen downstream models. Only the rule for what a player could see changed. [Protocol](protocol.json) · [SkillCorner match files](https://github.com/SkillCorner/opendata/tree/4340d274572876239c154c90bc507a9b3250a656/data/matches/2006363)

Of 845 candidate pass possessions, 842 met the historical eligibility rules. The primary analysis included **801 outfield passes, 110 incomplete**. The other 41 eligible passes came from goalkeepers. The primary uncertainty estimate used 2,000 paired bootstrap samples of the 89 one-minute blocks containing outfield passes.

## Outfield results

| Frozen hybrid pass-risk scorer | Direction of travel | Predicted head and uncertainty | Change (paired 95% interval) |
|---|---:|---:|---:|
| Incomplete-pass average precision | 0.4860 | 0.5348 | +0.0488 [−0.0168, +0.1156] |
| Brier score, lower is better | 0.0898 | 0.0857 | −0.0041 [−0.0094, +0.0010] |
| Log loss, lower is better | 0.2898 | 0.2766 | −0.0131 [−0.0271, +0.0012] |
| Open-lane choices, same 254 possessions | 181/254 (71.3%) | 192/254 (75.6%) | +4.33 percentage points [−0.40, +9.52] |

The open-lane comparison uses identical candidate lists for both methods on possessions with at least one open and one blocked option. A lane counts as open if every defender is more than 1.8 m from its segment at the 0.8-second evaluation horizon.

With the simpler frozen scorer that extrapolates defenders at constant velocity, outfield AP rose from 0.4849 to 0.5404 (+0.0555, interval −0.0080 to +0.1227). Including all 842 passes, the hybrid scorer’s AP rose from 0.4797 to 0.5331. These are secondary comparisons. [Full results](results.json)

The registered threshold for declaring a replicated outfield AP improvement was a positive lower bound. This fixture fell short of that threshold. The evidence concerns recorded pass outcomes in one match from the same provider and league. Direct head-angle accuracy requires measured pose, which this fixture lacks. [Published pose inventory](https://huggingface.co/datasets/SkillCorner/opendata-bodypose/tree/main/raw)
