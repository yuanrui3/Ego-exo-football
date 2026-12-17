# When to abstain from a lane recommendation

**Drop the stale-defender discount.** Each rule kept the top half of the possessions in each match. The discount increased the blocked-pick rate in all three matches. Zero met the specified five-percentage-point reduction, against a requirement of at least two.

The raw clearance margin still separated the benchmark possessions. It retained **55 blocked picks out of 402 (13.68%)** and left **167 out of 402 (41.54%)** in the withheld half. With the discount the retained half contained **78 blocked picks (19.40%)**. The two lists shared 260 of 402 possessions.

## Same coverage in each match

A pick is blocked when the full-tracking lane clearance at +0.8 s is at most 1.8 m. Positive changes below mean the discount increased the error rate.

| Match | Eligible menus | Raw margin, blocked/kept | Discount, blocked/kept | Error change (pp) | Kept by both |
|---|---:|---:|---:|---:|---:|
| Sydney FC v Adelaide United | 318 | 22/159 (13.84%) | 29/159 (18.24%) | +4.40 | 101 |
| Western United v Adelaide United | 272 | 13/136 (9.56%) | 17/136 (12.50%) | +2.94 | 93 |
| Melbourne Victory v Auckland FC | 214 | 20/107 (18.69%) | 32/107 (29.91%) | +11.21 | 66 |

For the continuous ranking question, a pick also counts as wrong whenever an alternative had strictly greater reference clearance. For example, two lanes can both clear the 1.8 m threshold while one has more space. The discount increased this error rate in every match as well.

| Match | Raw margin, lower-clearance picks | Discount, lower-clearance picks | Error change (pp) |
|---|---:|---:|---:|
| Sydney FC v Adelaide United | 30/159 (18.87%) | 44/159 (27.67%) | +8.81 |
| Western United v Adelaide United | 14/136 (10.29%) | 26/136 (19.12%) | +8.82 |
| Melbourne Victory v Auckland FC | 27/107 (25.23%) | 42/107 (39.25%) | +14.02 |

## What the rules used

The archive contains 2,342 pass rows across three test matches. Its 804 discordant possessions each have at least one open lane and one blocked lane. Replaying the frozen movement-based constant-velocity ranker recovered 582/804 unblocked picks, or 72.39%. All 2,303 candidate feature rows, option identities, predicted risks and binary reference labels agreed with the saved data. The same player was recommended under both abstention rules. [Original benchmark](https://github.com/yuanrui3/Ego-exo-football/blob/23176a1626399934769db68029c2f87430c6ac73/results/pose_pass_ssl_20261203/scientific_report.md#61-simultaneous-multi-option-safe-choice-ranking-sealed-test) · [Replay receipt](recovery_receipt.json)

For each candidate, we projected the teammate and last-seen defenders forward to +0.8 s with their stored velocities. Lane clearance is the shortest defender distance to the segment from the passer’s release position to the projected teammate. The **raw margin** is the signed difference in metres between the frozen ranker’s chosen lane and the clearest alternative. The **discounted margin** subtracts 6.5 m/s times the sighting age of the closest projected defender on the chosen lane. The coefficient is the benchmark’s defender reach speed. We fixed this heuristic before comparing retained-set error rates. Each rule retained the largest half of its margins separately in each match. The reference used measured future teammate and defender positions. [Analysis specification](protocol.json) · [Numerical results](results.json)

These retrospective rankings use the whole match to set each cutoff. Full tracking determines which menus are discordant. The 13.68% retained error therefore describes this particular replay. For a finite 90% split-conformal cutoff under the proposed match-level design, three calibration matches give rank 4, beyond the three observed scores. Nine exchangeable calibration matches is the minimum at which the required rank exists. This replay makes no coverage claim. [Split conformal prediction](https://arxiv.org/abs/1604.04173) · [Grouped observations](https://arxiv.org/abs/1809.07441)
