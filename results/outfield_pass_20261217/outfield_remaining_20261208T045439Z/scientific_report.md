# Outfield pass prediction across the seven remaining A-League matches

The frozen model ranked incomplete passes better with predicted head orientation in **five of seven matches**. Across **5,055 outfield passes, including 840 incomplete**, average precision rose from **0.4967 to 0.5214** when each game counted equally. The mean gain was **2.47 percentage points** (95% match-bootstrap interval **+0.17 to +4.70**). This met the prespecified criterion for a positive cross-game result. The first external game, scored separately, had shown a larger gain of 4.88 points. [Earlier single-match result](../outfield_fresh_match_20261208T044550Z/scientific_report.md)

## Results by match

Average precision (AP) measures how well the model ranks recorded incompletions toward the top of its pass-risk scores. Higher is better. The two AP columns use a 0–1 scale. Changes and intervals are in percentage points.

| Match | Passes | Incomplete | Travel AP | Head AP | Change | 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| Central Coast Mariners vs Melbourne City | 772 | 91 | 0.4672 | 0.5295 | +6.23 | +1.18 to +11.74 |
| Perth Glory vs Brisbane Roar | 716 | 106 | 0.5234 | 0.5769 | +5.36 | −0.42 to +10.90 |
| Auckland FC vs Central Coast Mariners | 805 | 135 | 0.4849 | 0.5133 | +2.83 | −1.35 to +7.68 |
| Melbourne City vs Central Coast Mariners | 780 | 113 | 0.4787 | 0.5309 | +5.22 | −1.28 to +10.76 |
| Wellington Phoenix vs Melbourne Victory | 607 | 123 | 0.4446 | 0.4490 | +0.45 | −3.66 to +5.13 |
| Western United vs Sydney FC | 708 | 148 | 0.5492 | 0.5451 | −0.42 | −5.83 to +5.40 |
| Western United vs Auckland FC | 667 | 124 | 0.5285 | 0.5050 | −2.35 | −7.91 to +3.71 |

The median gain was **+2.83 points**. Leaving out each match in turn gave mean gains from **+1.85 to +3.28 points**. The largest gain came in Central Coast Mariners vs Melbourne City. SkillCorner lists it as `not_started`, but its published files contain two halves of tracking and 772 eligible outfield passes. The protocol included it on those grounds. Across the six fixtures marked closed, four improved and the mean gain was **+1.85 points** (95% interval **−0.42 to +4.07**). That interval includes zero. [Match-by-match figure](outfield_pass_ap.png)

## What changed in the model

Both runs scored the same eligible passes at release with the same frozen hybrid pass-risk model. The baseline used the passer’s direction of travel to estimate where they could see. The alternative used predicted head orientation and widened the field of view when that estimate was uncertain. The observed effect applies to that combined rule. Direct head-angle measurements were unavailable for these fixtures.

The pinned SkillCorner A-League 2024/25 catalog contains 20 fixtures. Twelve had already been used in development, training or evaluation, and one more had been scored in the first external test. The protocol registered all seven remaining fixtures and the analysis before their events were inspected. All seven were scored with the original weights and thresholds. For the primary interval, we resampled whole games 20,000 times. For each match’s interval, we resampled paired 60-second blocks within the match 2,000 times. Repeated clubs and a single league, season and provider limit generalization. [Registered protocol](protocol.json) · [SkillCorner data release](https://github.com/SkillCorner/opendata/tree/4340d274572876239c154c90bc507a9b3250a656/data/matches) · [Verified input files](source_receipt.json)

## Secondary checks

- Pooling all passes gave AP of **0.4889 with travel and 0.5127 with predicted head orientation**, a gain of **+2.38 points** (95% interval **+0.09 to +4.70**, resampling blocks within each fixture).
- The hybrid scorer’s match-average Brier score fell from **0.1077 to 0.1042**, and its log loss fell from **0.3376 to 0.3286**. Both changes favor the head-orientation rule.
- On **1,607 possessions** where both rules evaluated identical candidate options and at least one lane was open and one blocked, open-lane selection rose from **75.54% to 78.22%**, a pooled gain of **+2.68 points** (95% interval **+1.03 to +4.37**).
- With the simpler frozen scorer that projects defenders at constant velocity, the match-average AP gain was **+3.23 points** (95% interval **+0.56 to +5.87**). [Full numerical results](summary.json)
