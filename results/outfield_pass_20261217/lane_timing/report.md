# Could the defender get there before the ball?

**Keep the existing quiz rule for general use.** The timing check distinguished completed and incomplete passes better in each of seven A-League games. On the separate Melbourne Victory–Central Coast fixture it missed three of the five incompletions, all of which the original check flagged.

## Test on actual passes

We compared rules on the same possessions where the player attempted the frozen model’s recommended receiver. A warning is scored against a recorded incompletion. The completion label includes events such as misplaced passes or balls going out of play. It cannot establish that a particular defender could intercept a particular ball.

- The existing check flags a defender within 1.8 m of the whole passing line at +0.8 s.
- The timing check asks whether any defender, starting from their tracked release position with an immediate 6.5 m/s maximum speed, could reach any **point** on the recorded ball path no later than the ball. There is no reaction delay, acceleration cost, or extra radius in the primary check. The maximum speed is inherited from the archived benchmark. We interpolated linearly between 0.1-second samples.
- The primary window ends at +0.8 s or the last usable sample before a new provider possession, a ball-track gap, the ball leaving the pitch, or the end of the half. The maximum speed and thresholds were fixed before scoring. Both comparisons use the same ground-pass proxy (provider did not flag the pass as high), complete release defender positions, and a release ball within 2.5 m of the passer. The time race uses post-release ball tracking and is available for the pass actually played. [Locked protocol](protocol.json) · [Geometry](geometry.py)

| Fixture | Paired passes | Incomplete | Incompletions flagged, static / timing | Completions flagged, static / timing | Balanced accuracy, static / timing |
|---|---:|---:|---:|---:|---:|
| Central Coast Mariners vs Melbourne City | 146 | 3 | 0 / 1 | 40 / 15 | 36.0% / 61.4% |
| Perth Glory vs Brisbane Roar | 122 | 5 | 3 / 4 | 36 / 13 | 64.6% / 84.4% |
| Auckland FC vs Central Coast Mariners | 125 | 6 | 4 / 6 | 33 / 15 | 69.5% / 93.7% |
| Melbourne City vs Central Coast Mariners | 159 | 4 | 3 / 4 | 45 / 26 | 73.0% / 91.6% |
| Wellington Phoenix vs Melbourne Victory | 75 | 6 | 3 / 4 | 28 / 9 | 54.7% / 76.8% |
| Western United vs Sydney FC | 100 | 8 | 8 / 6 | 36 / 12 | 80.4% / 81.0% |
| Western United vs Auckland FC | 107 | 5 | 5 / 4 | 36 / 10 | 82.4% / 85.1% |
| **Seven fixtures** | 834 | 37 | 26 / 29 | 254 / 100 | 69.2% / 82.9% |
| **Separate fixture** | 124 | 5 | 5 / 2 | 39 / 19 | 83.6% / 62.0% |

On the seven fixtures, sensitivity to incompletions rose from **70.3% to 78.4%**, and the share of completions left unflagged rose from **68.1% to 87.5%**. Balanced accuracy equally weights those two rates. Its paired gain was **13.7 percentage points** (95% match-bootstrap interval **+6.0 to +22.0**, 10,000 draws). Across all possible thresholds, AUROC rose from 0.736 to 0.899 and average precision from 0.095 to 0.337.

For plays the original rule called blocked, timing lifted the warning on **204 completed passes and three incompletions** in the seven games. It also raised new warnings on 50 completions and six incompletions. In the separate fixture it lifted 29 warnings on completions and three on incompletions, with nine new warnings on completions. That fixture had only five incompletions, so each changes sensitivity by 20 points. The written decision rule required an improvement on this fixture as well as across the seven. [Paired counts, intervals and decision criteria](results.json)

## Tracking coverage and alternative assumptions

The seven-game sample started with 930 attempts. Removing 14 provider-flagged high passes and 82 more for tracking or release alignment left 834. Nine incompletions were among the 82 excluded. In the separate fixture, two high passes and 12 tracking/alignment exclusions reduced 138 attempts to 124. Its five incompletions all remained. For a short flight the old +0.8 s measurement can be after another player has taken control. The full-window comparison below checks that asymmetry.

| Timing test | Seven games, paired passes | Balanced accuracy, static / timing | Separate fixture, paired passes | Balanced accuracy, static / timing |
|---|---:|---:|---:|---:|
| 1.8 m reach allowance | 834 | 69.2% / 80.3% | 124 | 83.6% / 57.3% |
| Longer recorded flight, point reach | 834 | 69.2% / 82.4% | 124 | 83.6% / 60.8% |
| Tracked ball and defender within 1.8 m simultaneously | 834 | 69.2% / 77.6% | 124 | 83.6% / 51.2% |
| Projected ball and remembered defenders at release | 834 | 69.2% / 59.7% | 124 | 83.6% / 75.8% |
| Point reach, every ball sample directly detected | 828 | 68.3% / 83.7% | 124 | 83.6% / 62.0% |
| Point reach, full 0.8 s available | 602 | 73.9% / 87.1% | 85 | 87.0% / 67.0% |

Allowing a defender to reach 1.8 m beyond their modeled run caught 36/37 incompletions in the seven games, while warnings on completed passes rose to 293 (254 with the original check). The outcome depends on the assumed reach as well as the timing.

The longer window stops before the first annotated subsequent control and caps elapsed time at 2.2 s. The synchronized check uses the defenders’ actual recorded movement and asks how close they came to the ball at the same instant. The release-only version assumes a straight ball at 14 m/s toward the projected receiver and starts defenders at their last-known positions extrapolated to release. Using only that information, timing flagged **10 of 37** incompletions across the seven and **3 of 5** in the separate game. The replay result supports describing how a particular recorded pass beat a defender. A verdict on another receiver would require knowing or separately modeling the ball the passer would have played.
