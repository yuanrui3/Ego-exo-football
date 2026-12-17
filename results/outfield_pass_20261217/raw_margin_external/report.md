# Fixed raw-margin cutoff on seven A-League matches

The frozen ranker recommended a pass on **1,971 of 3,948 decisions (49.92%)** with two or more eligible options. That amounts to **36.55%** of all 5,392 retained pass releases. Full tracking showed that 567 of the 1,971 recommended lanes (28.77%) were blocked. On the 1,977 eligible decisions below the cutoff, the ranker’s first choice was blocked 1,006 times (50.89%). Recommended lanes had the lower blocked rate in all seven games.

## Cutoff and scoring

I chose a target of 50% development coverage to carry forward the earlier top-half comparison. Pooling all 1,622 eligible decisions from the three development matches gave a median raw margin of 0.47465288696018776 m. The rule issues the original ranker’s first choice whenever its margin meets or exceeds this value. It issued on 811/1,622 (50.00%) in development. The cutoff used only the margins and was frozen before the seven-game replay. The same value applied to every match and role. These seven fixtures had appeared in an earlier heading study. [Protocol](protocol.json) · [Development cutoff](cutoff.json)

At release, the movement-based model ranks the annotated teammate options known to the passer’s visibility model. It uses the option with lowest predicted incompletion risk. For each lane, the clearance estimate is the shortest distance from a projected defender to the straight line from the passer to the projected teammate. The raw margin is the chosen lane’s estimated clearance minus the greatest such clearance among its alternatives. Projections use constant velocity out to 0.8 seconds after release. The original stale-sighting discount was dropped.

For grading, a lane is blocked if at least one defender is within 1.8 m of the line from the passer’s release position to the teammate’s tracked position 0.8 seconds later. This describes the geometry of the recommended pass, including when the passer actually chose someone else. Every recommended lane had enough tracking to grade it.

## Match results

| Match | Retained releases | Recommended / eligible | Blocked / recommended, graded | Blocked / withheld, graded |
|---|---:|---:|---:|---:|
| Central Coast Mariners vs Melbourne City | 855 | 328/623 (52.65%) | 68/328 (20.73%) | 126/295 (42.71%) |
| Perth Glory vs Brisbane Roar | 748 | 282/558 (50.54%) | 83/282 (29.43%) | 131/276 (47.46%) |
| Auckland FC vs Central Coast Mariners | 844 | 306/627 (48.80%) | 77/306 (25.16%) | 145/321 (45.17%) |
| Melbourne City vs Central Coast Mariners | 833 | 337/621 (54.27%) | 89/337 (26.41%) | 132/284 (46.48%) |
| Wellington Phoenix vs Melbourne Victory | 625 | 209/439 (47.61%) | 73/209 (34.93%) | 157/230 (68.26%) |
| Western United vs Sydney FC | 757 | 254/536 (47.39%) | 86/254 (33.86%) | 155/282 (54.96%) |
| Western United vs Auckland FC | 730 | 255/544 (46.88%) | 91/255 (35.69%) | 160/289 (55.36%) |
| **Seven matches** | 5,392 | 1,971/3,948 (49.92%) | 567/1,971 (28.77%) | 1,006/1,977 (50.89%) |

Eligibility requires at least two distinct same-team options annotated at the pass moment and known from release-time observations. The retained pass sample requires a recorded outcome, a valid intended target, and usable release tracking. It includes every eligible decision regardless of whether the options later proved all open, all blocked, or mixed. On 1,444 retained releases there were fewer than two eligible options.

## Other views at the same cutoff

| Group | Retained releases in group | Recommended / eligible | Blocked / recommended, graded | Blocked / withheld, graded |
|---|---:|---:|---:|---:|
| Confirmed outfield passers | 5,055 | 1,854/3,741 (49.56%) | 552/1,854 (29.77%) | 976/1,887 (51.72%) |
| Menus with both a blocked and an open option | 1,776 | 949/1,776 (53.43%) | 128/949 (13.49%) | 312/827 (37.73%) |
| Six fixtures marked closed in the source catalog | 4,537 | 1,643/3,325 (49.41%) | 499/1,643 (30.37%) | 880/1,682 (52.32%) |

Of the 567 blocked recommendations, 439 came on decisions where every eligible lane was blocked. The remaining 128 had an open alternative. A relative clearance advantage can therefore occur even when defenders cover all the available options. Issuing on every eligible decision would have produced 1,573 blocked picks out of 3,948 (39.84%).

The mixed-option subset uses future tracking for evaluation and is comparable in scope to the earlier three-match replay. Central Coast Mariners vs Melbourne City was included in the seven because it has tracking and recorded releases in both halves, despite its catalog status. All rates are descriptive of the observed fixtures. [Counts and rates](results.json)
