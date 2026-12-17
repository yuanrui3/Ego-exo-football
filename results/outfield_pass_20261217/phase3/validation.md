# Phase 3 · Validation across 16 games

[Decision and interpretation](report.md) · [Fixed protocol](protocol.md) · [Aggregate data](validation.json)

Each contrast subtracts the original low-risk choice from the proposed choice. Positive differences favor the proposal for progress and retention. Negative differences favor it for failures and losses. Brackets show 95% intervals from 10,000 whole-match resamples. Columns with percentages are unadjusted. Intervals and differences use percentage points.

## Observed outcomes on the simple rule’s switches

Each attempt enters once per analysis. A different decision was made on each side of a comparison. Pressure subgroups include failed first passes. A shot ends the retention check. Box entry requires an action in the box after a release outside it. A turnover requires a live opposing takeover, so an interruption or an unconfirmed possession is not automatically a turnover.

| Outcome | Original | Proposal | Raw difference | Adjusted difference |
|:---|---:|---:|---:|---:|
| Advance ≥10 m and keep or shoot | 25/163 (15.3%) | 20/98 (20.4%) | +5.1 [−7.5, +18.5] | +2.9 [−9.7, +14.9] |
| Keep or shoot | 112/163 (68.7%) | 76/98 (77.6%) | +8.8 [−1.5, +19.8] | +13.8 [+2.8, +25.4] |
| First pass incomplete | 11/163 (6.7%) | 5/98 (5.1%) | −1.6 [−6.6, +3.3] | −1.0 [−7.0, +5.1] |
| Advance ≥10 m | 39/163 (23.9%) | 24/98 (24.5%) | +0.6 [−10.8, +12.0] | −3.8 [−17.0, +8.2] |
| Advance on initial reception | 19/163 (11.7%) | 7/98 (7.1%) | −4.5 [−11.4, +2.3] | −9.8 [−18.8, −0.9] |
| Qualifying next pass to a third player | 12/163 (7.4%) | 15/98 (15.3%) | +7.9 [−0.3, +16.7] | +8.0 [−3.4, +17.5] |
| Third player at least 10 m ahead | 19/163 (11.7%) | 18/98 (18.4%) | +6.7 [−4.7, +19.1] | +7.5 [−5.2, +18.9] |
| Possession through five seconds | 111/163 (68.1%) | 75/98 (76.5%) | +8.4 [−1.3, +18.9] | +13.5 [+3.0, +25.4] |
| Intended receipt verified | 150/163 (92.0%) | 92/98 (93.9%) | +1.9 [−3.4, +7.3] | +1.7 [−5.4, +8.8] |
| Advance with both positions visible | 31/163 (19.0%) | 23/98 (23.5%) | +4.5 [−6.8, +14.9] | +0.7 [−13.5, +12.1] |
| Shot | 1/163 (0.6%) | 1/98 (1.0%) | +0.4 [−1.8, +2.9] | +0.3 [−2.6, +3.2] |
| Box entry or shot | 3/163 (1.8%) | 1/98 (1.0%) | −0.8 [−3.4, +2.3] | −2.2 [−6.2, +2.4] |
| Live opponent takes over | 25/163 (15.3%) | 17/98 (17.3%) | +2.0 [−4.3, +9.0] | −0.0 [−7.2, +9.3] |
| Live loss in own third | 3/163 (1.8%) | 1/98 (1.0%) | −0.8 [−4.0, +2.2] | +1.2 [−1.8, +4.8] |
| Completion without verified intended receipt | 2/163 (1.2%) | 1/98 (1.0%) | −0.2 [−2.6, +2.9] | −0.7 [−4.1, +2.5] |
| Completion to different player | 2/163 (1.2%) | 1/98 (1.0%) | −0.2 [−2.6, +2.9] | −0.7 [−4.1, +2.5] |
| Missing position on a checked action | 0/163 (0.0%) | 0/98 (0.0%) | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |
| Pressure at release | 69/163 (42.3%) | 43/98 (43.9%) | +1.5 [−7.2, +11.0] | +7.9 [−2.8, +17.4] |
| Unpressured receipt | 126/163 (77.3%) | 81/98 (82.7%) | +5.4 [−3.8, +15.3] | +5.2 [−4.0, +14.8] |
| Free after pressure at release | 49/69 (71.0%) | 32/43 (74.4%) | +3.4 [−8.1, +14.6] | +9.1 [−3.3, +20.6] |
| Free after direct pressure at release | 32/48 (66.7%) | 21/29 (72.4%) | +5.7 [−8.3, +21.1] | −8.2 [−40.7, +11.9] |

## Coverage and sensitivity

An open-play switch outside the two choices means the recorded target was different or no factual match was possible. The earlier observations move the model cutoff while the recorded outcome window stays anchored to the pass. The timed and unfiltered rules differ in which switches they accept. Their samples overlap.

| Rule | All switches | Open play | Outside pair | Original | Proposal |
|:---|---:|---:|---:|---:|---:|
| Simple at marker | 483 | 469 | 208 | 163 | 98 |
| Strict clock only | 391 | 379 | 169 | 132 | 78 |
| 0.2002 s earlier | 463 | 451 | 188 | 145 | 118 |
| Arrival comparison | 435 | 423 | 180 | 146 | 97 |
| All utility switches | 1371 | 1343 | 539 | 490 | 314 |

| Analysis | Advance and keep or shoot | Keep or shoot | Incomplete | Next pass |
|:---|---:|---:|---:|---:|
| Simple at marker | +2.9 [−9.7, +14.9] | +13.8 [+2.8, +25.4] | −1.0 [−7.0, +5.1] | +8.0 [−3.4, +17.5] |
| Strict clock only | +0.0 [−13.9, +15.1] | +8.0 [−5.9, +22.2] | −0.6 [−7.7, +6.3] | +5.3 [−8.4, +15.3] |
| 0.2002 s earlier | −3.2 [−13.8, +4.9] | +6.5 [−5.3, +18.6] | −6.6 [−12.0, −1.8] | +2.7 [−5.2, +10.5] |
| Arrival comparison | +10.6 [−2.9, +23.6] | +18.0 [+4.1, +30.7] | −6.1 [−12.4, +1.0] | +12.2 [−1.6, +24.9] |
| All utility switches | +9.4 [+2.8, +16.3] | +3.6 [−3.5, +10.6] | −0.1 [−3.1, +2.5] | +7.0 [+2.1, +12.5] |
| Within team and game | +1.5 [−12.6, +15.0] | +11.0 [−1.0, +22.0] | −0.2 [−7.3, +6.8] | +8.8 [−4.6, +20.1] |
| Also chosen length and direction | +3.7 [−9.1, +14.9] | +13.2 [+2.5, +24.4] | −0.5 [−6.2, +5.6] | +8.5 [−3.6, +17.9] |

## Overlap and pre-pass context

The adjusted comparison uses match effects, position, defender pressure and structure, original estimated risk and both options’ lengths. The team check absorbs a separate intercept per team within each fixture. The additional length and direction check also conditions on which action was chosen. These adjustments cannot remove selection on unobserved information.

The narrower comparison matched 71 pairs in 15 games. It required the same pressure class, a starting position within 20 m along the pitch, and original risks within five points. It then used proximity in field position, defender gap and risk without replacement. Matched estimates are raw within-pair differences.

| Outcome | Pairs | Original successes or events | Proposal successes or events | Paired difference |
|:---|---:|---:|---:|---:|
| Advance ≥10 m and keep or shoot | 71 | 10 | 17 | +9.9 [−6.6, +28.2] |
| Keep or shoot | 71 | 54 | 57 | +4.2 [−10.0, +21.1] |
| First pass incomplete | 71 | 3 | 3 | +0.0 [−7.5, +6.3] |
| Advance ≥10 m | 71 | 14 | 20 | +8.5 [−7.7, +25.0] |
| Advance on initial reception | 71 | 6 | 5 | −1.4 [−8.9, +6.9] |
| Qualifying next pass to a third player | 71 | 6 | 14 | +11.3 [−1.6, +24.7] |
| Unpressured receipt | 71 | 58 | 61 | +4.2 [−4.8, +16.1] |
| Free after pressure at release | 31 | 22 | 25 | +9.7 [−3.3, +25.9] |

The last two columns use the difference in means divided by the pooled standard deviation. Large absolute values indicate that the groups still differ on that measure. The two chosen-action rows describe what happened and are excluded from the main adjustment.

| Context | Original | Proposal | Standardized gap | After matching |
|:---|---:|---:|---:|---:|
| Passer x (m) | -5.436 | -2.804 | 0.143 | 0.079 |
| Absolute y (m) | 16.251 | 16.337 | 0.009 | -0.019 |
| Nearest defender (m, capped) | 6.690 | 7.733 | 0.267 | 0.158 |
| Defenders within 10 m | 1.135 | 1.102 | -0.037 | 0.049 |
| Known defenders ahead | 4.564 | 3.980 | -0.194 | -0.253 |
| Reference risk (fraction) | 0.037 | 0.040 | 0.078 | 0.206 |
| Proposal risk (fraction) | 0.052 | 0.051 | -0.017 | 0.076 |
| Reference length (m) | 13.732 | 17.753 | 0.582 | 0.689 |
| Proposal length (m) | 19.980 | 13.395 | -0.773 | -0.950 |
| Chosen length (m) | 13.732 | 13.395 | -0.055 | -0.001 |
| Chosen forward displacement (m) | -0.061 | 0.153 | 0.027 | 0.123 |
| Any pressure (fraction) | 0.423 | 0.439 | 0.031 | 0.000 |

## Per-match attempts

Counts list the original choice first and the proposal second. Advance requires a gain of 10 m and possession through second five or a shot. Next pass requires another 5 m from receipt and 10 m net to a third player.

| Fixture | Open switches | Outside | Advance | Keep or shoot | Incomplete | Next pass |
|:---|---:|---:|---:|---:|---:|---:|
| Morocco v Croatia | 31 | 17 | 1/8 · 2/6 | 5/8 · 5/6 | 1/8 · 0/6 | 1/8 · 1/6 |
| Belgium v Canada | 18 | 8 | 0/4 · 0/6 | 1/4 · 5/6 | 0/4 · 0/6 | 1/4 · 0/6 |
| Brazil v Serbia | 42 | 14 | 2/17 · 5/11 | 13/17 · 9/11 | 1/17 · 1/11 | 2/17 · 3/11 |
| Netherlands v Ecuador | 31 | 17 | 3/8 · 1/6 | 4/8 · 3/6 | 1/8 · 0/6 | 1/8 · 0/6 |
| Poland v Saudi Arabia | 21 | 10 | 0/5 · 1/6 | 2/5 · 6/6 | 0/5 · 0/6 | 0/5 · 1/6 |
| Belgium v Morocco | 29 | 15 | 1/9 · 1/5 | 8/9 · 4/5 | 0/9 · 1/5 | 0/9 · 0/5 |
| Cameroon v Serbia | 7 | 4 | 0/3 · — | 2/3 · — | 0/3 · — | 0/3 · — |
| Portugal v Uruguay | 31 | 18 | 2/9 · 0/4 | 5/9 · 0/4 | 2/9 · 0/4 | 1/9 · 0/4 |
| Iran v United States | 22 | 5 | 0/8 · 0/9 | 7/8 · 6/9 | 0/8 · 0/9 | 0/8 · 0/9 |
| Poland v Argentina | 51 | 16 | 6/22 · 2/13 | 17/22 · 11/13 | 1/22 · 1/13 | 3/22 · 3/13 |
| Canada v Morocco | 23 | 12 | 1/8 · 0/3 | 6/8 · 2/3 | 1/8 · 0/3 | 0/8 · 0/3 |
| South Korea v Portugal | 39 | 14 | 2/19 · 0/6 | 14/19 · 6/6 | 2/19 · 0/6 | 1/19 · 0/6 |
| Netherlands v United States | 23 | 13 | 2/7 · 0/3 | 3/7 · 3/3 | 0/7 · 0/3 | 0/7 · 0/3 |
| Japan v Croatia | 31 | 10 | 3/14 · 1/7 | 8/14 · 4/7 | 2/14 · 1/7 | 2/14 · 2/7 |
| Croatia v Brazil | 31 | 9 | 0/13 · 5/9 | 10/13 · 9/9 | 0/13 · 0/9 | 0/13 · 4/9 |
| Argentina v Croatia | 39 | 26 | 2/9 · 2/4 | 7/9 · 3/4 | 0/9 · 1/4 | 0/9 · 1/4 |

## Alignment audit

All counts refer to regulation periods. Added rows require an entire half with a single consistent one-frame offset, retaining the embedded marker. Clock exclusions are part of all exclusions. Menus require at least two observed options, independent of whether the recorded target is one of them.

| Fixture | Outfield | Strict | Added | All excluded | Clock excluded | Linked | Menus |
|:---|---:|---:|---:|---:|---:|---:|---:|
| 3820 · Morocco v Croatia | 992 | 987 | 0 | 5 | 5 | 987 | 637 |
| 3823 · Belgium v Canada | 914 | 472 | 0 | 442 | 441 | 472 | 303 |
| 3827 · Brazil v Serbia | 960 | 507 | 453 | 0 | 0 | 960 | 642 |
| 3830 · Netherlands v Ecuador | 919 | 494 | 424 | 1 | 1 | 918 | 539 |
| 3833 · Poland v Saudi Arabia | 824 | 421 | 403 | 0 | 0 | 824 | 485 |
| 3837 · Belgium v Morocco | 949 | 949 | 0 | 0 | 0 | 949 | 558 |
| 3840 · Cameroon v Serbia | 823 | 381 | 0 | 442 | 442 | 381 | 211 |
| 3843 · Portugal v Uruguay | 982 | 981 | 0 | 1 | 1 | 981 | 572 |
| 3847 · Iran v United States | 922 | 915 | 0 | 7 | 3 | 915 | 509 |
| 3850 · Poland v Argentina | 1168 | 1168 | 0 | 0 | 0 | 1168 | 853 |
| 3853 · Canada v Morocco | 875 | 442 | 432 | 1 | 1 | 874 | 500 |
| 3857 · South Korea v Portugal | 896 | 896 | 0 | 0 | 0 | 896 | 550 |
| 10502 · Netherlands v United States | 963 | 958 | 0 | 5 | 5 | 958 | 394 |
| 10506 · Japan v Croatia | 929 | 928 | 0 | 1 | 1 | 928 | 605 |
| 10510 · Croatia v Brazil | 1060 | 523 | 536 | 1 | 0 | 1059 | 601 |
| 10514 · Argentina v Croatia | 998 | 519 | 479 | 0 | 0 | 998 | 559 |
| Total | 15174 | 11541 | 2727 | 906 | 900 | 14268 | 8518 |

There were 0 missing native frames and 0 tracking player rows without a matched shirt. Each game remains one resampling unit even where only part passed the clock check.
