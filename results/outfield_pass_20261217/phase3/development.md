# Phase 3 · Development across 7 games

[Decision and interpretation](report.md) · [Fixed protocol](protocol.md) · [Aggregate data](development.json)

Each contrast subtracts the original low-risk choice from the proposed choice. Positive differences favor the proposal for progress and retention. Negative differences favor it for failures and losses. Brackets show 95% intervals from 10,000 whole-match resamples. Columns with percentages are unadjusted. Intervals and differences use percentage points.

## Observed outcomes on the simple rule’s switches

Each attempt enters once per analysis. A different decision was made on each side of a comparison. Pressure subgroups include failed first passes. A shot ends the retention check. Box entry requires an action in the box after a release outside it. A turnover requires a live opposing takeover, so an interruption or an unconfirmed possession is not automatically a turnover.

| Outcome | Original | Proposal | Raw difference | Adjusted difference |
|:---|---:|---:|---:|---:|
| Advance ≥10 m and keep or shoot | 20/91 (22.0%) | 7/40 (17.5%) | −4.5 [−17.6, +8.5] | +1.0 [−17.8, +19.2] |
| Keep or shoot | 65/91 (71.4%) | 34/40 (85.0%) | +13.6 [+3.8, +27.4] | +12.9 [+2.8, +33.4] |
| First pass incomplete | 10/91 (11.0%) | 0/40 (0.0%) | −11.0 [−15.9, −5.7] | −14.5 [−24.4, −5.5] |
| Advance ≥10 m | 24/91 (26.4%) | 10/40 (25.0%) | −1.4 [−12.9, +9.6] | +7.5 [−6.2, +19.6] |
| Advance on initial reception | 14/91 (15.4%) | 1/40 (2.5%) | −12.9 [−22.2, −2.7] | −8.1 [−22.0, +0.8] |
| Qualifying next pass to a third player | 6/91 (6.6%) | 8/40 (20.0%) | +13.4 [+3.3, +24.2] | +18.2 [+6.2, +33.1] |
| Third player at least 10 m ahead | 14/91 (15.4%) | 8/40 (20.0%) | +4.6 [−6.4, +16.3] | +9.4 [−1.6, +24.9] |
| Possession through five seconds | 64/91 (70.3%) | 33/40 (82.5%) | +12.2 [+4.2, +23.7] | +11.2 [+0.8, +31.3] |
| Intended receipt verified | 80/91 (87.9%) | 40/40 (100.0%) | +12.1 [+6.0, +17.8] | +15.9 [+5.5, +28.5] |
| Advance with both positions visible | 24/91 (26.4%) | 8/40 (20.0%) | −6.4 [−17.7, +5.3] | +0.5 [−13.1, +15.2] |
| Shot | 1/91 (1.1%) | 1/40 (2.5%) | +1.4 [−2.8, +7.3] | +1.7 [−1.7, +7.1] |
| Box entry or shot | 2/91 (2.2%) | 1/40 (2.5%) | +0.3 [−4.3, +6.5] | +0.1 [−4.6, +6.1] |
| Live opponent takes over | 12/91 (13.2%) | 1/40 (2.5%) | −10.7 [−25.7, −1.5] | −12.2 [−25.5, −5.1] |
| Live loss in own third | 2/91 (2.2%) | 0/40 (0.0%) | −2.2 [−8.0, +0.0] | −1.2 [−4.3, +0.1] |
| Completion without verified intended receipt | 1/91 (1.1%) | 0/40 (0.0%) | −1.1 [−2.9, +0.0] | −1.4 [−4.3, +0.0] |
| Completion to different player | 1/91 (1.1%) | 0/40 (0.0%) | −1.1 [−2.9, +0.0] | −1.4 [−4.3, +0.0] |
| Missing position on a checked action | 0/91 (0.0%) | 0/40 (0.0%) | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |
| Pressure at release | 41/91 (45.1%) | 17/40 (42.5%) | −2.6 [−23.9, +23.3] | −14.0 [−34.7, +2.7] |
| Unpressured receipt | 59/91 (64.8%) | 38/40 (95.0%) | +30.2 [+24.3, +39.8] | +32.0 [+7.6, +45.0] |
| Free after pressure at release | 23/41 (56.1%) | 15/17 (88.2%) | +32.1 [+15.2, +51.4] | +41.5 [−45.5, +57.6] |
| Free after direct pressure at release | 14/27 (51.9%) | 11/13 (84.6%) | +32.8 [+7.6, +58.1] | +29.2 [−55.6, +68.2] |

## Coverage and sensitivity

An open-play switch outside the two choices means the recorded target was different or no factual match was possible. The earlier observations move the model cutoff while the recorded outcome window stays anchored to the pass. The timed and unfiltered rules differ in which switches they accept. Their samples overlap.

| Rule | All switches | Open play | Outside pair | Original | Proposal |
|:---|---:|---:|---:|---:|---:|
| Simple at marker | 233 | 226 | 95 | 91 | 40 |
| Strict clock only | 153 | 148 | 66 | 61 | 21 |
| 0.2002 s earlier | 220 | 212 | 91 | 81 | 40 |
| Arrival comparison | 197 | 192 | 78 | 74 | 40 |
| All utility switches | 674 | 652 | 222 | 288 | 142 |

| Analysis | Advance and keep or shoot | Keep or shoot | Incomplete | Next pass |
|:---|---:|---:|---:|---:|
| Simple at marker | +1.0 [−17.8, +19.2] | +12.9 [+2.8, +33.4] | −14.5 [−24.4, −5.5] | +18.2 [+6.2, +33.1] |
| Strict clock only | −3.0 [−15.9, +13.0] | +7.4 [−14.2, +45.7] | −10.3 [−27.8, −1.9] | +15.9 [−0.3, +37.7] |
| 0.2002 s earlier | −5.7 [−23.4, +15.8] | −9.4 [−20.7, +2.7] | +1.2 [−5.9, +12.0] | +2.5 [−9.6, +16.3] |
| Arrival comparison | −4.3 [−19.6, +11.7] | +2.0 [−9.1, +18.1] | −11.9 [−22.9, −3.2] | +10.1 [−1.5, +21.9] |
| All utility switches | +3.8 [−3.8, +9.8] | −1.9 [−8.5, +6.6] | −2.5 [−7.4, +1.8] | +6.6 [−0.5, +12.9] |
| Within team and game | +1.8 [−17.4, +20.6] | +10.5 [−2.2, +32.2] | −16.6 [−25.3, −6.3] | +19.9 [+6.2, +33.5] |
| Also chosen length and direction | +5.5 [−15.4, +37.9] | +11.3 [+2.3, +39.8] | −14.0 [−31.7, −5.5] | +16.9 [+4.6, +34.0] |

## Overlap and pre-pass context

The adjusted comparison uses match effects, position, defender pressure and structure, original estimated risk and both options’ lengths. The team check absorbs a separate intercept per team within each fixture. The additional length and direction check also conditions on which action was chosen. These adjustments cannot remove selection on unobserved information.

The narrower comparison matched 29 pairs in 7 games. It required the same pressure class, a starting position within 20 m along the pitch, and original risks within five points. It then used proximity in field position, defender gap and risk without replacement. Matched estimates are raw within-pair differences.

| Outcome | Pairs | Original successes or events | Proposal successes or events | Paired difference |
|:---|---:|---:|---:|---:|
| Advance ≥10 m and keep or shoot | 29 | 6 | 7 | +3.4 [−30.4, +36.0] |
| Keep or shoot | 29 | 24 | 26 | +6.9 [−6.7, +28.6] |
| First pass incomplete | 29 | 1 | 0 | −3.4 [−8.6, +0.0] |
| Advance ≥10 m | 29 | 8 | 8 | +0.0 [−27.6, +24.0] |
| Advance on initial reception | 29 | 3 | 0 | −10.3 [−23.8, −2.5] |
| Qualifying next pass to a third player | 29 | 2 | 7 | +17.2 [+0.0, +35.0] |
| Unpressured receipt | 29 | 25 | 28 | +10.3 [+0.0, +18.4] |
| Free after pressure at release | 10 | 8 | 9 | +10.0 [+0.0, +22.2] |

The last two columns use the difference in means divided by the pooled standard deviation. Large absolute values indicate that the groups still differ on that measure. The two chosen-action rows describe what happened and are excluded from the main adjustment.

| Context | Original | Proposal | Standardized gap | After matching |
|:---|---:|---:|---:|---:|
| Passer x (m) | -7.793 | -2.074 | 0.329 | 0.106 |
| Absolute y (m) | 16.193 | 15.356 | -0.095 | -0.174 |
| Nearest defender (m, capped) | 7.259 | 7.293 | 0.008 | 0.239 |
| Defenders within 10 m | 1.033 | 1.000 | -0.039 | -0.169 |
| Known defenders ahead | 4.418 | 3.125 | -0.442 | -0.597 |
| Reference risk (fraction) | 0.043 | 0.027 | -0.457 | -0.015 |
| Proposal risk (fraction) | 0.060 | 0.037 | -0.549 | -0.313 |
| Reference length (m) | 14.635 | 17.538 | 0.466 | 0.623 |
| Proposal length (m) | 19.761 | 12.740 | -0.875 | -0.993 |
| Chosen length (m) | 14.635 | 12.740 | -0.350 | -0.228 |
| Chosen forward displacement (m) | 0.597 | -3.510 | -0.492 | -0.338 |
| Any pressure (fraction) | 0.451 | 0.425 | -0.051 | 0.000 |

## Per-match attempts

Counts list the original choice first and the proposal second. Advance requires a gain of 10 m and possession through second five or a shot. Next pass requires another 5 m from receipt and 10 m net to a third player.

| Fixture | Open switches | Outside | Advance | Keep or shoot | Incomplete | Next pass |
|:---|---:|---:|---:|---:|---:|---:|
| England v Iran | 32 | 12 | 6/16 · 1/4 | 15/16 · 4/4 | 0/16 · 0/4 | 0/16 · 1/4 |
| Qatar v Ecuador | 30 | 11 | 3/12 · 0/7 | 10/12 · 6/7 | 1/12 · 0/7 | 1/12 · 0/7 |
| United States v Wales | 39 | 14 | 2/15 · 2/10 | 10/15 · 7/10 | 2/15 · 0/10 | 2/15 · 2/10 |
| Argentina v Saudi Arabia | 30 | 13 | 3/13 · 1/4 | 8/13 · 4/4 | 1/13 · 0/4 | 2/13 · 1/4 |
| Denmark v Tunisia | 27 | 15 | 2/8 · 0/4 | 3/8 · 3/4 | 2/8 · 0/4 | 0/8 · 1/4 |
| Mexico v Poland | 21 | 8 | 1/7 · 1/6 | 5/7 · 6/6 | 1/7 · 0/6 | 0/7 · 1/6 |
| France v Australia | 47 | 22 | 3/20 · 2/5 | 14/20 · 4/5 | 3/20 · 0/5 | 1/20 · 2/5 |

## Alignment audit

All counts refer to regulation periods. Added rows require an entire half with a single consistent one-frame offset, retaining the embedded marker. Clock exclusions are part of all exclusions. Menus require at least two observed options, independent of whether the recorded target is one of them.

| Fixture | Outfield | Strict | Added | All excluded | Clock excluded | Linked | Menus |
|:---|---:|---:|---:|---:|---:|---:|---:|
| 3813 · England v Iran | 1021 | 1021 | 0 | 0 | 0 | 1021 | 599 |
| 3814 · Qatar v Ecuador | 919 | 429 | 490 | 0 | 0 | 919 | 628 |
| 3815 · United States v Wales | 945 | 506 | 432 | 7 | 3 | 938 | 632 |
| 3816 · Argentina v Saudi Arabia | 848 | 847 | 0 | 1 | 0 | 847 | 467 |
| 3817 · Denmark v Tunisia | 959 | 467 | 490 | 2 | 2 | 957 | 426 |
| 3818 · Mexico v Poland | 781 | 427 | 354 | 0 | 0 | 781 | 516 |
| 3819 · France v Australia | 1136 | 583 | 552 | 1 | 1 | 1135 | 824 |
| Total | 6609 | 4280 | 2318 | 11 | 6 | 6598 | 4092 |

There were 0 missing native frames and 0 tracking player rows without a matched shirt. Each game remains one resampling unit even where only part passed the clock check.
