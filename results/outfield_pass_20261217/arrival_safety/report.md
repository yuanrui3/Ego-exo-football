# When is it worth changing the pass?

**Keep the frozen recommendation. Carry forward a simple comparison between the proposed lane and the existing choice.** On seven previously used A-League games, filtering the tactical model’s suggestions produced 17 additional clear first lanes and 14 additional clear two-pass routes within 25 m. The changes affected only 4% of eligible decisions. A simpler check using the old 0.8 s projection also passed. This replay did not establish that a new clock or a more elaborate ball-flight calculation improves completion rates.

[Locked protocol](protocol.json) · [Full results](results.json) · [Timing comparison](isolate.json) · [Reproduction instructions](README.md)

## What the rule did

For every decision, the reference is the teammate with the lowest frozen estimate of incompletion risk. The previous tactical model preferred an alternative in **496 of 3,382** decisions with at least two recently observed teammates. Those proposals already had to be within five percentage points of the lowest predicted risk, at or below 20% risk and above 1.8 m projected clearance at 0.8 s. The model gives gradually less credit for longer onward passes.

The new filter keeps that proposal only if all three checks pass.

1. The receiver projects inside the pitch and the whole lane has more than 1.8 m of room at estimated reception.
2. The projected gap is at least as large as for the reference at its own estimated reception.
3. The ball stays more than 0.7 m from projected defender centres throughout a straight, constant-speed pass.

A failed check returns to the frozen choice. No third choice is introduced. These thresholds and the research test were fixed before scoring. The filter accepted 136 switches (27.4% of proposals, 4.0% of all decisions) and rejected 360. The remaining 2,886 decisions had no proposed switch.

## Matched results

The following table compares the two options on the **same 136 decisions**. A two-pass route needs a clear first lane and a clear onward pass to a third teammate, gaining at least 5 m locally and 10 m from the original passer. Only the second pass has the indicated length limit. Each route was graded offline against measured positions.

| Measure | Frozen | Accepted alternative | Change in percentage points | 95% match interval |
|---|---:|---:|---:|---:|
| Clear first lane at arrival | 89 (65.4%) | 106 (77.9%) | +12.5 | +6.0 to +21.4 |
| Clear route within 25 m | 31 (22.8%) | 45 (33.1%) | +10.3 | +2.5 to +20.8 |
| Clear route within 35 m | 48 (35.3%) | 74 (54.4%) | +19.1 | +10.8 to +29.2 |
| Moving ball stays >0.7 m from defenders | 129 (94.9%) | 132 (97.1%) | +2.2 | −1.5 to +7.7 |
| Moving ball stays >1.8 m from defenders | 102 (75.0%) | 104 (76.5%) | +1.5 | −2.8 to +6.5 |

The first-lane improvement came from 29 gains and 12 losses. Even after filtering, **30 of 136** proposed lanes failed the arrival check against full tracking. The stricter claim that defenders were less likely to reach a moving ball is unresolved. The arrival snapshot measures proximity to the entire segment, including places the ball would already have passed.

On the **360 rejected changes**, the original tactical proposals would have scored 238 clear first lanes versus 293 for frozen. Reverting those decisions avoided a net loss of 55 clear lanes. It also gave up 20 clear 25 m routes and recovered 28 clear 35 m routes. Forward options and first-pass safety can disagree.

| Across the entire replay | Frozen | Unfiltered proposals | With filter | Filtered change from frozen |
|---|---:|---:|---:|---:|
| First clear, 3,382 decisions | 2,094 | 2,056 | 2,111 | +0.50 pp |
| Two clear passes, 25 m, 3,381 graded | 903 | 937 | 917 | +0.41 pp |
| Two clear passes, 35 m, 3,381 graded | 1,349 | 1,347 | 1,375 | +0.77 pp |

The accepted alternatives were 2.44 m longer on average and had 1.68 percentage points more estimated failure risk. The filter kept the existing risk budget. These comparisons cannot show what would have happened if a different player had received the ball.

## Which part did the work?

The new evidence points toward **comparing two lanes directly**. Merely asking whether the alternative looks open produced many more switches but missed the safety requirement. Omitting the synchronized path test changed only eight decisions.

| Rule | Switches | First clearance Δ | 25 m route Δ | 35 m route Δ | Passes both research checks¹ |
|---|---:|---:|---:|---:|:---:|
| Original tactical proposal | 496 | −7.66 pp | +6.85 pp | −0.40 pp | No |
| In bounds and arrival gap above 1.8 m | 414 | −3.14 pp | +8.94 pp | +1.69 pp | No |
| Add synchronized path check | 399 | −3.01 pp | +9.02 pp | +1.25 pp | No |
| Compare arrival gaps, omit path check | 144 | +11.11 pp | +9.03 pp | +17.36 pp | Yes |
| **Primary filter** | **136** | **+12.50 pp** | **+10.29 pp** | **+19.12 pp** | **Yes** |
| Require all checks at nominal and ±0.2 s | 118 | +9.32 pp | +11.02 pp | +19.49 pp | Yes |
| Filter candidates before choosing highest value | 154 | +10.39 pp | +10.39 pp | +16.23 pp | Yes |
| Fitted static clearance model | 114 | +0.88 pp | +12.28 pp | +9.65 pp | No |
| Fitted timing clearance model | 106 | +8.49 pp | +7.55 pp | +8.49 pp | No |

¹ Each row compares its switches with the reference on those same decisions. Different rules change different sets. For a rule to advance to further testing, it needed at least ten switches in every game, a lower 95% match bound of at least −5 points on first clearance, and positive point changes for both onward limits. Require this in both the seven-game replay and the six-game sensitivity. These are research criteria chosen for this project.

### Equal numbers of changes

To separate the effect of filtering from making fewer changes, four controls selected exactly as many original proposals in each match as the primary filter. Controls used no outcomes. These are comparisons at a common coverage, since the final per-match totals are unavailable during play.

| How to choose the same 136 changes | Net additional first clears | Net additional 25 m routes | Net additional 35 m routes |
|---|---:|---:|---:|
| Smallest increase in frozen risk | −4 | +8 | +3 |
| Largest absolute 0.8 s gap | +1 | +16 | +4 |
| Shortest first pass | +15 | +19 | +14 |
| Largest advantage in arrival gap | +10 | +12 | +21 |
| **Primary filter** | **+17** | **+14** | **+26** |

Each gain is relative to leaving the frozen choice in place on the same menus. The primary filter and shortest-pass rule both picked 106 clear lanes. Their replaced choices were clear 89 and 91 times respectively. The first-clearance advantage over shortest was +1.47 points per 100 changes [−5.69, +9.63]. At 35 m the advantage was +8.82 points [+0.66, +17.36], but the interval included zero in the six-game analysis. The shorter-pass rule gained more 25 m routes.

### Does the clock itself help?

This was a follow-up after the primary results. We kept the in-bounds, arrival floor and synchronized path checks fixed. Among those candidates we compared relative gaps measured at estimated arrival with relative gaps at the old 0.8 s, at matched counts in every game. The rules agreed on 105 of 136 changes.

| Timing model minus old relative comparison | Net difference | Points per 100 changes | 95% match interval |
|---|---:|---:|---:|
| Clear first lane | −1 | −0.74 | −4.63 to +3.11 |
| Clear route within 25 m | −3 | −2.21 | −10.91 to +5.23 |
| Clear route within 35 m | +8 | +5.88 | −1.57 to +11.35 |

A simpler rule that only requires the proposed 0.8 s gap to equal or exceed the reference gap, on top of the original eligibility checks, kept 153 proposals and passed both research checks. It produced 13 additional clear first lanes, 18 extra 25 m routes and 20 extra 35 m routes. This is the most useful simple comparator for a future replication. Its selection was exploratory.

## What happened to actual passes?

Only **27 of the 136 accepted alternatives were actually played**. All 27 were recorded complete. Of 71 rejected proposals actually played, five were incomplete. Those are small, self-selected samples. In the accepted group, players chose the reference 51 times, another observable option 32 times, and an unsupported receiver 26 times. No outcome was assigned to an unplayed choice.

We also checked whether the absolute warning rules could identify incompletions on all **2,768 supported attempts**, including 377 failures. This tests a different claim from switching between receivers. There is no alternative-specific comparison in this diagnostic.

| Warning rule | Failures flagged / 377 | Completions flagged / 2,391 | Balanced accuracy |
|---|---:|---:|---:|
| Existing 0.8 s whole lane | 250 | 725 | 68.0% |
| Arrival or out of bounds | 243 | 787 | 65.8% |
| Moving path alone | 113 | 201 | 60.8% |
| Arrival or path | 258 | 837 | 66.7% |

Balanced accuracy averages sensitivity and specificity. The joint warning caught eight more failures at the cost of 112 more false alarms. The change from 0.8 s was −1.28 points [−5.31, +1.77]. On the 235 passes over 25 m, the joint rule scored 65.0% versus 65.3% for the old rule. The development gain of 2.34 points on all attempts did not hold.

The timed logistic regression improved Brier error for **geometric clearance** from .19750 to .19246 across 15,224 replay lanes. It improved in all seven games, with mean match difference −.00496 [−.00588, −.00401]. On just the 2,768 actually attempted lanes the interval included zero. The learned timing filter allowed as few as six switches in one game, failing the coverage requirement. Neither learned filter replaces the risk model.

## Replication and sensitivity

| Fixture | Menus | Proposals | Accepted | Net first clears | Net 25 m routes | Net 35 m routes |
|---|---:|---:|---:|---:|---:|---:|
| Central Coast v Melbourne City | 550 | 101 | 25 | +4 | −1 | +1 |
| Perth v Brisbane | 472 | 76 | 25 | 0 | +1 | +4 |
| Auckland v Central Coast | 574 | 99 | 22 | +2 | 0 | +4 |
| Melbourne City v Central Coast | 542 | 66 | 17 | +1 | +4 | +1 |
| Wellington v Melbourne Victory | 371 | 33 | 11 | +5 | +3 | +4 |
| Western United v Sydney | 450 | 68 | 19 | +2 | +2 | +5 |
| Western United v Auckland | 423 | 53 | 17 | +3 | +5 | +7 |

- On the three development games, 70 of 200 switches survived. The changes were +5.71, +11.43 and +15.71 points respectively. The development result failed the safety interval at the earlier grading time.
- Omitting the first fixture because of its inconsistent catalog status kept 111 of 395 switches. The corresponding changes were +11.71, +13.51 and +22.52 points. All six fixtures had at least 11 accepted switches.
- Holding the 136 choices fixed and grading each leg 0.2 s earlier or later gave first-clearance gains of +9.56 and +13.97 points. Both onward gains remained positive at both times. The later 25 m interval included zero. This varies the assumed receipt time, not the last observation available at release.
- Intervals enumerate all ordered match bootstrap draws, retaining all paired events within each match. They describe variation within a small, reused set of games and do not account for the choice of research question or multiple secondary tests.

## How to explain this to a player

The filter is conservative. It can decline to recommend a good attacking pass because another lane projects even more room. When both look viable, explain that trade-off. Avoid a tick or cross, a claim that one player made a mistake, or a guarantee of completion. The quiz and recommendations remain unchanged.

In the five original examples, only the second produced a tactical switch. The more attacking option projected 8.12 m of room at arrival versus 15.04 m for the reference. Its moving-ball gap was 6.10 m. The relative comparison alone rejected the switch despite ample projected room. A fair explanation would be “There’s space to play forward here. The shorter option gives you more margin if you want to settle possession.”

The fifth example illustrates the opposite limitation. The original choice projected only 0.47 m of room at the arrival snapshot, yet its synchronized path gap was 5.09 m. The rule never uses its checks to remove the original choice. Retaining the reference does not certify it as safe.

## Evidence boundaries and next step

The existing split was preserved. The six fitting games contributed 15,570 eligible lanes to two secondary logistic models. The existing clock was fitted on 2,292 clean completions from those six matches. The three development and seven replay fixtures did not enter fitting. No sealed game or separately excluded match was opened.

At release the observer uses detected tracking, a movement-based 120° field of view and 50 m range. First-pass projections use sightings at most one second old. A test on 192 cropped and masked histories reproduced the same features. The original menus, score hashes and 496 replay changes were checked. The estimated arrival time in seconds is 0.5044 + 0.05702 times release distance in metres, rounded to 10 Hz. It captures event timing as well as travel and was estimated from successful deliveries.

Only grading uses later tracked positions. At each arrival we require a complete lineup, check the lane against all defenders, and start the onward clock immediately. The path diagnostic uses a hypothetical straight ball to the receiver’s tracked endpoint with linear interpolation of opposing players between samples. Actual players reacted to the actual pass. Screens cannot recover the path, pass type, choice or opponent reaction that would have occurred with another decision.

**Next independent test** — Freeze the simple 0.8 s relative comparison and the arrival filter side by side before examining additional games. Compare first clearance, synchronized proximity, onward options and actual attempts separately. New evidence would require synchronized player and ball tracks, detection flags, event times and identified intended receivers on failed passes. No video subscription was required for this replay.
