# Does comparing passing lanes work outside the A-League?

**Yes for lane geometry, with a modest effect across a full match.** In seven previously unused World Cup games, the simple 0.8-second comparison produced 14 extra clear first lanes and 16 extra clear two-pass routes within 25 m. The more complex arrival model produced 11 and 16 respectively. On the same decisions, there was no convincing overall advantage to modelling the clock.

**Recommendation** — Use the simpler relative comparison as the benchmark for further research. Keep the frozen model and current coaching quiz unchanged. There is too little evidence to claim that following either recommendation would increase actual completions.

[By-game and sensitivity tables](tables.md) · [Protocol fixed before scoring](protocol.json) · [Reproduce the study](README.md) · [Earlier A-League comparison](../arrival_safety/report.md)

## What was compared

The original model chooses the receiver with the lowest estimated failure risk. The tactical model proposes a different receiver only within the original risk budget and with enough projected space. A safety rule then decides whether to keep the proposal or return to the original choice.

- **Simple comparison** keeps a proposal when its projected distance from defenders at 0.8 seconds equals or exceeds the original choice’s distance.
- **Arrival filter** compares each lane at the estimated arrival time for its own length. It also requires an in-bounds receiver, more than 1.8 m of projected clearance and a moving-ball gap above 0.7 m.
- Both use the same frozen A-League risk, tactical utility and release observations. No World Cup data entered model fitting, calibration or threshold setting.

For evaluation, the first lane counts as clear when the tracked defenders at estimated reception are all more than 1.8 m from the segment. A clear two-pass route also requires an immediate clear onward pass to a third teammate gaining at least 5 m locally and 10 m net. The 25 m and 35 m limits apply to the second pass. Later positions are used only to evaluate choices.

## Main test at the event marker

Of 2,643 decisions with at least two observed options, 1,048 had an eligible challenger. The tactical model proposed 454 changes. Taking all of them lost 20 clear first lanes against the original model, even though it gained 33 clear routes within 25 m.

| Rule | Changed decisions | First clear, original → alternative | Clear 25 m route | Clear 35 m route |
|---|---:|---:|---:|---:|
| No further safety check | 454 | 363 → 343 | 158 → 191 | 265 → 269 |
| Simple comparison | 153 (5.8%) | 104 → 118 | 40 → 56 | 65 → 82 |
| Arrival filter | 126 (4.8%) | 84 → 95 | 33 → 49 | 52 → 68 |

Each row compares options on the decisions that rule changed. For the simple comparison, the first-lane improvement was **+9.15 percentage points** on switches (95% match interval +5.81 to +13.56). For the arrival filter it was **+8.73 points** (+4.29 to +15.09). Both improved or tied the reference in each of seven matches. Over all 2,642 jointly gradable first lanes, the gains were **+0.53 and +0.42 points** respectively. Both added +0.61 points on the 2,641 jointly graded 25 m routes.

### Which rule wins head-to-head?

They disagreed 71 times. The simple comparison produced 53 clear first lanes and the arrival rule produced 50. Both yielded 20 clear 25 m routes. For 35 m routes the counts were 35 and 34. For a hypothetical moving ball staying more than 0.7 m from all defenders the ordering reversed, 67 versus 70. All four paired intervals included zero. There is no established winner on the available sample.

## Can we make the decision earlier?

We ended the observations six native frames earlier (0.2002 seconds), moved the hypothetical release and grading clock together, and reran every decision. These remain event-anchored tests that assume the passer is known.

| Earlier cutoff | Changes out of 2,663 | First-clearance change, 95% interval | 25 m routes | 35 m routes |
|---|---:|---:|---:|---:|
| Simple comparison | 149 | +6.04 pp [−2.72, +15.62] | +2.68 pp | +8.05 pp |
| Arrival filter | 120 | +3.33 pp [−4.20, +10.26] | +5.83 pp | +7.50 pp |

Both cleared the predefined research requirement at both cutoffs. The rule required a lower 95% first-clearance bound of at least −5 points, positive point changes for both onward distances, and ten switches with paired grades per endpoint in each game. That tolerance permits a small loss. **Neither earlier first-clearance gain was conclusive.** With a wider 1.8 m moving-ball margin, the earlier arrival rule actually lost 5.83 points [−11.24, −1.53]. Its gain under the 0.7 m condition was uncertain.

There were 2,551 common multi-option events and 2,041 common supported attempts. In the common-event subset the earlier arrival rule had only nine changes in one game, below the required ten. The simple rule still passed. Changing the grading clock by ±0.2 seconds per leg also made the simple rule miss the screen in the earlier-cutoff, later-arrival condition.

## What did players actually do?

All 684 strictly linked incomplete passes had an identified intended teammate. The visibility constraints supported only 273 of those failures. The 2,201 supported attempts at the marker therefore describe a selected subset. Of the 126 accepted arrival changes, 23 were actually played. Of the 153 simple changes, 22 were actually played. All those recorded passes were completed. The groups overlap, the players chose the passes themselves, and at the earlier cutoff each group included two failures.

As a separate test on all 2,201 attempts, adding the absolute arrival and path warnings caught 12 more failures but also flagged 63 more completed passes. Balanced accuracy changed by just +0.56 points [−1.82, +3.31]. This does not establish better failure detection.

## Synchronization and limitations

The [PFF FC World Cup release](https://www.blog.fc.pff.com/blog/pff-fc-release-2022-world-cup-data) was available through the connected project data. We fixed IDs 3813–3819 in numeric order, excluding previously studied Senegal–Netherlands (3812). We retained outfield PA events and excluded separate cross events. We used only visible, unsmoothed coordinates for the observer and kept the 120° field of view, recent sightings and pre-existing frozen inputs. Rebuilding with truncated tracking and masked hidden coordinates reproduced all 168 sampled feature checks.

**Strict analysis** — Of 6,609 eligible outfield events, 4,280 satisfied the timestamp and identity checks. Five had invalid markers and 2,324 missed the 1 ms tolerance. In five fixtures the second half had a systematic one-native-frame discrepancy. The strict sample therefore covers seven games unevenly. There were no missing native frame numbers, unexpected cadence jumps or unknown tracking shirts. Even when identifiers and clocks align, a provider annotation can lag physical contact. Median ball-to-passer gaps ranged from 1.92 to 2.55 m. Two fixtures also had discrepancies between event-snapshot and tracked ball coordinates. The event snapshot was never a model input.

**Exploratory sensitivity** — We kept the embedded video markers fixed and added only entire halves with a consistent one-frame residual within 1 ms. This recovered 2,318 events, giving 6,598 linked outfield events and 4,092 decisions. At the marker, both rules still passed. The simple rule gained 7.73 points on 233 switches and the arrival rule gained 7.61 points on 197. In the earlier-cutoff sensitivity, arrival yielded nine additional 25 m routes over simple on 107 disagreements, with a positive interval. This advantage did not extend to 35 m routes or to first clearance. The stricter primary sample did not resolve a difference on that endpoint.

The seven matches are the uncertainty units. Paired intervals enumerate all 823,543 ordered draws with replacement. Repeated observations within a match stay together. Sensitivities are correlated and exploratory. Grading uses tracked player movements during actual play, including provider estimates off camera, and a straight hypothetical ground ball for the path test. Neither grading method observes how defenders would have reacted to a different pass. No original sealed match or prior benchmark was changed.
