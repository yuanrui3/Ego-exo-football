# Frozen outfield pass-risk model on Senegal–Netherlands

The A-League head-orientation gain did not clearly replicate in this World Cup match. On the same **818 outfield passes**, including **153 incompletions**, the frozen hybrid model ranked incompletions slightly better with direction of travel at the annotation and slightly better with predicted head orientation 0.2 seconds earlier.

| Latest tracking available | Travel AP | Head-orientation AP | Head minus travel | Paired 95% interval |
|---|---:|---:|---:|---:|
| PFF pass annotation | 58.68% | 58.05% | −0.63 points | −5.52 to +4.67 |
| Six native frames earlier (0.2002 s) | 57.88% | 58.47% | +0.59 points | −3.67 to +4.97 |

AP is average precision for ranking the passes that ended incomplete. The earlier cutoff shifted the head-orientation effect by **+1.22 percentage points**, with a paired 95% interval of **−3.20 to +5.02**. This match is compatible with a modest benefit or a modest loss at either cutoff. In the previous seven A-League fixtures, the match-average gain was +2.47 points. [Previous seven-game results](../outfield_remaining_20261208T045439Z/scientific_report.md)

## Which passes and predictions went into the comparison?

All 821 non-flagged outfield pass attempts matched a PFF annotation frame. One intended receiver had no player track and two passes at the starts of halves had insufficient history. The other 818 had the passer and the intended receiver positioned at both cutoffs. Both rules scored the same attempted pass to that receiver. Crosses use a separate PFF event type and are outside this comparison.

The earlier cutoff removed six native frames. To score the exact frame at both cutoffs, we sampled every third native frame going backward within each half, yielding approximately 10 Hz. We used PFF’s raw coordinate fields, which include provider-estimated positions, and retained the archived handling of missing ball observations. Ball XY was missing on 46 scored passes at the annotation and 48 at the earlier cutoff. Input coverage alone did not determine the score.

The two rules use the same frozen risk model and weights. One estimates visibility from travel direction. The other predicts head orientation from tracking and widens the field of view when uncertain. Separate prefix checks physically removed all tracking after the cutoff for one open-play pass in each half. Both rules and both frozen scorers reproduced their original probabilities at both cutoffs. The event marker is PFF’s annotation and can follow physical contact. [Protocol](frozen_protocol.json) · [Scoring receipt](frozen_score_receipt.json) · [Release timing](release_timing.json)

## Supporting checks

- For the **743 open-play passes** (139 incomplete), the head-orientation AP gain was **+1.08 points** at the annotation (95% interval −4.44 to +6.91) and **+1.45 points** earlier (−3.11 to +6.21).
- The simpler constant-velocity scorer gave AP differences of **−0.32 points** at the annotation and **−0.54 points** earlier. The hybrid scorer’s match-wide Brier score and log loss were slightly worse under the head-orientation rule at both cutoffs.
- Uncertainty estimates used 2,000 paired resamples of occupied one-minute blocks within each half. Each draw kept all four predictions for a pass together. These intervals describe uncertainty within this fixture. [Full numerical results](frozen_summary.json)
