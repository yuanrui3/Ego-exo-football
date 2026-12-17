# Does the receiver have a useful next pass?

**Keep the current recommendation rule.** Receiver context helped identify productive moves among passes players attempted. When used to change the suggested receiver, it sent the ball farther forward on paper while leaving the receiver less space. The new choices lost three clear first lanes and three opportunities to play forward again. Neither the player nor the model serves as an answer key.

This is a development study from December 16, 2026. The [protocol](protocol.json) fixed the primary comparisons and decision criteria before scoring. The original six fitting games supplied 2,621 labeled attempts, including 594 positives. Evaluation used the three original development games. The seven other matches were left out. No change was made to the archived scorer, margin or quiz.

## What happened on passes players attempted?

A productive move starts with a completed pass. Within five seconds of receiving it, the receiver must shoot or play a successful pass to a third teammate who receives at least 10 m upfield of the original passer's release position. That measures quick attacking progress. It gives no credit for a useful reset, a return pass or a longer build-up, and it does not measure goal probability.

Of 2,168 development attempts by outfield passers, 1,151 (53.1%) could be scored. There were 901 without sufficient observer support, 109 unresolved sequences, six missing or other outcomes or targets, and one invalid prefix or team pairing. The retained set included 170 first-pass failures and 245 productive moves, comprising 223 qualifying onward passes and 22 shots. For successful passes we required adjacent same-team receptions by the specified target in the same half, within five seconds and without an interruption. Unknown links were excluded. Selection limits how broadly the estimates apply.

| Cumulative inputs | Average precision ↑ | Brier score ↓ | Log loss ↓ |
|---|---:|---:|---:|
| Position and projected lane | 0.3230 | 0.1588 | 0.4877 |
| Add receiver space | 0.3370 | 0.1568 | 0.4832 |
| Add closing pressure | 0.3372 | 0.1565 | 0.4826 |
| Add onward passing options | **0.3764** | **0.1538** | **0.4764** |

Average precision rewards ranking productive moves near the top. The Brier score measures mean squared probability error. In this order, onward options gave the largest improvement in average precision (+3.91 points), followed by space (+1.40). Closing pressure added only 0.03 points. These increments depend on the order in which inputs were added.

| Development match | Productive / scored | Average precision, base → full | Brier score, base → full |
|---|---:|---:|---:|
| Western Sydney v Auckland | 89 / 395 | 0.3447 → 0.3752 | 0.1658 → 0.1609 |
| Auckland v Macarthur | 73 / 323 | 0.3678 → 0.4439 | 0.1626 → 0.1559 |
| Melbourne City v Macarthur | 83 / 433 | 0.2922 → 0.3438 | 0.1496 → 0.1457 |

## What if we change the receiver?

We replayed all 772 issued outfield recommendations at the frozen 0.47465288696018776 m margin. The first choice stayed in contention and won ties. Alternatives needed projected clearance over 1.8 m and a frozen incompletion score at most 0.05 higher than the first choice. This score filter alone cannot guarantee safety. Every reranking rule saw the same options. The original choice lacked enough recent observations in 311 cases. Another 91 lacked a supported alternative, 185 lacked one passing the clearance test and 103 failed the risk limit. Only 82 decisions had a qualifying alternative.

We used later tracking only to grade the choices. A clear first lane requires every defender to be more than 1.8 m from the segment between the passer at release and the receiver at +0.8 s. An attacking opportunity also requires a clear onward lane to a third teammate at +1.6 s, at least 5 m ahead of the receiver, within 25 m and at least 10 m ahead of the original passer. We required complete opponent tracks and a full team at the onward frame. All 772 decisions could be graded.

| Selection method | Changes from original | Clear first lane / 772 | Clear first and onward lanes / 772 |
|---|---:|---:|---:|
| Original frozen choice | 0 | **531** | **201** |
| Farthest forward | 73 | 525 | 194 |
| Position and lane model | 54 | 527 | 195 |
| Add receiver space | 54 | 528 | 196 |
| Add closing pressure | 55 | 526 | 197 |
| Add onward passing options | 52 | 528 | 198 |

**The 52 changes are the key comparison.** The full model chose receivers 9.12 m farther upfield on average at +0.8 s, with the nearest defender 3.47 m closer. The average frozen incompletion score rose by 1.95 percentage points. Without requiring a clear first lane, the number with a qualifying onward option stayed at 27.

| Match | Changes | Clear first lane, original → full | Clear first and onward lanes, original → full |
|---|---:|---:|---:|
| Western Sydney v Auckland | 18 | 16 → 16 | 12 → 8 |
| Auckland v Macarthur | 16 | 14 → 12 | 7 → 6 |
| Melbourne City v Macarthur | 18 | 16 → 15 | 8 → 10 |
| **Total** | **52** | **46 → 43** | **27 → 24** |

Four clear first lanes were lost and one gained. Clearance fell from 88.5% to 82.7%, a 5.77-point loss against a 5-point limit. Across all 772 the loss was only 0.39 points because 720 choices stayed unchanged. The full model gained eight attacking opportunities and lost eleven. It beat the position model by three opportunities but trailed the original by three. Those two misses, safety on changes and improvement over the original, rule out adoption despite meeting the prediction and minimum sample criteria.

The snapshots describe geometry along trajectories after the pass that was actually played. They cannot show how defenders would react to a different pass, how soon the ball would pass a defender, whether the next player was onside or whether the move would succeed. The recorded player may also have had different tactical priorities.

## Additional checks after the primary comparison

- Taking the top fifth of attempts in each game, rounded down, gave 229 attempts per model. The position model found 77 productive moves (33.6%) and 186 completed first passes. The full model found 86 (37.6%) and 207 completions. Among those shortlist completions the productive shares were nearly identical, 41.4% and 41.5%.
- Across **all 981 completed first passes**, the unchanged rankings improved average precision from 0.3942 to 0.4222, with gains in each game. This checks whether the ranking still helps once the first ball gets through. Completion status was never supplied at prediction time.
- Among the actual attempts, 92 of 254 with both lanes clear were productive (36.2%), compared with 153 of 897 without that combination (17.1%). Geometry was informative but missed 153 of the 245 productive moves. It cannot establish which unplayed pass was best.

With only three development games, a single changed decision moves the safety result by 1.92 points. The 2.5th–97.5th percentiles across all 27 ordered whole-match resamples were +3.69 to +7.47 average precision points, −10.88 to −1.20 points for first-lane clearance on changes and −19.03 to +7.64 points for both lanes on changes. These ranges describe sensitivity to the three games. They do not establish performance on new matches.

## Method and reproduction

The [earlier depth experiment](../pass_tradeoffs/report.md) used a different eligibility screen. Here the depth comparison uses the same screen as the new models. Each model was a standardized L2 logistic regression with C = 1, fit without tuning. The archived risk model already includes proximity information. The incremental input comparisons above are against a separately fitted position and lane model.

The [observer](../research_20261214/p2/run.py) uses detected tracks through release and a movement-based 120° field of view out to 50 m. This approximates visibility. Release times, passer identities, team roles and the archived recommendation menus are supplied. New features require a detected passer, at least one recent opponent and a receiver projected in bounds now and at +0.8 s. We extrapolate from sightings no older than one second using constant velocity.

Position features describe depth, width, pass displacement, distance, sighting age, lane clearance and observed player counts. Space uses the nearest opponent and the count within 5 m at +0.8 s. Pressure uses the change in nearest distance to +1.2 s and the fastest approach within 10 m. Onward features count projected clear forward passes at +1.6 s and measure their best net gain and how many reach +10 m. The original passer and receiver are excluded as onward targets. Actual receivers identify which attempts have outcomes. Their identity and post-release data do not enter the feature vector or the selection rule.

Run from the workspace root with the original local inputs. The script checks the split, archived input hashes, cutoff, recommendation counts and first-lane grades. The eight tests cover visibility and future masking, reversed attack direction, outlet geometry, missing tracks, selection safeguards and event linkage.

```powershell
& 'football_tactical_llm_starter_v2/.venv/Scripts/python.exe' -B -m unittest discover -s receiver_value
& 'football_tactical_llm_starter_v2/.venv/Scripts/python.exe' -B receiver_value/experiment.py
```

[Metrics and checks](metrics.json) · [Experiment](experiment.py) · [Observer features and retrospective grades](context_features.py) · [Outcome definitions](outcomes.py)
