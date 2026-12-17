# Outfield passing · execution and attacking value

**Decision on 16 December 2026** — Keep the frozen risk scorer and the current recommendation policy. The new model ranked failed passes better in all seven games, but its probabilities were less reliable for long passes. The added tactical features helped describe what the receiver could do. They did not establish a better overall choice. Once the arrival time varied with distance, **every alternative policy lost more than five points of first-lane clearance** on the decisions it changed.

[Explore the comparisons](compare.html) · [Locked protocol](protocol.json) · [All metrics by game](metrics.json) · [Additional checks](checks.json) · [Reproduce the study](README.md)

## What changes for a player?

Consider a receiver who can look up and find a teammate 26 m away in space. The old rule would leave that outlet off the list. It would credit a 24 m route with the same space. The evidence supports showing both for discussion. It does **not** establish that either pass would arrive or that playing forward is always preferable.

Regrading the same 165 earlier examples exposed how much the definition shaped the lesson. The first pass stayed fixed. Only the maximum length of the **next** pass changed. A means the receiver originally predicted to offer progression. Quiz buttons were shuffled.

| Maximum next pass | Clear two-pass routes via A vs B | Of 59 originally unique, still unique | Of five quiz cases |
|---|---:|---:|---:|
| 25 m | 106 vs 52 | 59 | 5 |
| 30 m | 117 vs 80 | 39 | 4 |
| 35 m | 119 vs 93 | 29 | 2 |
| No distance cap | 124 vs 104 | 20 | 1 |

All 165 original first-lane and onward flags reproduced at 25 m. In the uncapped check, only one quiz item kept a unique advancing route. Longer routes carry execution risk. A geometric check alone cannot settle whether the player could make them. The existing quiz was left intact. [Distance audit](distance_audit.json)

Varying how long the ball takes to arrive changed the judgment again. Of 59, just **12** kept the same unique forward option under all four combinations of a 25 or 35 m limit and fixed or distance-based arrival times. Only one item did so in the quiz. This is a retrospective check on curated examples. [Example stability](example_check.json)

## What was evaluated

Six fitting games, three development games and seven previously examined A-League games kept their existing roles. No original sealed match or previous single external match entered the study. The new models, calibration and timing regression used fitting matches only. The older model recipe had previously used development results. Development is descriptive and the seven are a research replay. No independent validation claim is made.

| Group | Outfield attempts | Attempted receiver supported | Usable tactical reward | Decisions with ≥2 options |
|---|---:|---:|---:|---:|
| Fit | 4,889 | 2,821 | 2,621 | Not reconstructed |
| Development | 2,161 | 1,260 | 1,150 | 1,533 |
| Replay | 5,055 | 2,768 | 2,546 | 3,382 |
| Replay excluding 1953632 | 4,283 | 2,340 | 2,150 | 2,832 |

The final row excludes the match whose archived catalog status was inconsistent with its available data. It is a sensitivity analysis within the seven. Model eligibility and choice eligibility differ. A player may have two observed teammates even if the actual recipient is missing.

- The same retained, identified pass events and confirmed outfield passers were used. The provider supplied release time and passer. Factual prediction asks about the attempted receiver. Selection constructs the menu independently of who actually received the ball.
- Movement-based field of view was 120° and 50 m. The restricted observer masks undetected samples. The passer must be detected, with a teammate and an opponent observed within 1 s. A receiver must be in bounds now and in the 0.8 s projection. Original constant-velocity (CV) features can retain known defenders for up to 15 s. The new geometry uses recent sightings only. No measured gaze is assumed.
- The 2,287 unsupported attempts included 1,358 missing eligible receivers, 796 without a recent opponent and 133 missing passers. Their incompletion rate was 20.2%, versus 13.6% on supported passes and 16.6% overall. These results describe the observable subset.
- Features reproduced exactly on 120 cropped sequences with undetected coordinates replaced. Future tracking, actual flight, high-pass tags, provider valuations, chosen-target flags and outcome labels were kept out of the models. The archived unrestricted movement predictions reproduced exactly on all 5,055 outfield attempts.
- Group differences below are paired, with each match weighted equally for predictive metrics. Tables of raw rates, errors and counts pool events unless stated. Intervals are 95% paired match bootstraps, enumerating every ordered draw with replacement. For policy comparisons the resampled statistic is the pooled paired rate. Seven matches give a fragile estimate of between-game variability. Intervals do not cover study selection or multiple comparisons.

## Phase 1 · Can we predict whether the pass arrives?

The target was recorded incompletion, which includes inaccuracies unrelated to interceptions. For each proposed receiver we modelled a moving target, reaction time, acceleration, maximum speed and contact radius. We compared four launch speeds for rolling and stylized lofted passes. Each scenario asks if a defender could get to the ball’s path in time. It never assumes the future pass type is known. Scenario counts are sensitivity features.

**Finding** — The full model ranked failures better in all seven replay games. Its probabilities did not improve reliably, and the longer passes got worse. Keep the frozen model for risk thresholds.

| Model on the same 2,768 attempts | Brier ↓ | Average precision ↑ | Log loss ↓ | Calibration gap ↓ |
|---|---:|---:|---:|---:|
| Distance only | .11619 | .227 | .395 | 3.27 pp |
| Length and binary distance / clearance flags | .10716 | .313 | .359 | 2.67 pp |
| Continuous length and space | .10533 | .338 | .345 | 2.42 pp |
| Historical observer and frozen model | .08944 | .477 | .289 | 1.50 pp |
| Restricted observer and frozen model | .09046 | .466 | .292 | 1.54 pp |
| Same restricted inputs, refitted CV | .09054 | .484 | .295 | 2.22 pp |
| CV, motion and rolling ball | .08995 | .498 | .294 | 2.40 pp |
| CV, motion, rolling and lofted ball | .09002 | .497 | .295 | 2.77 pp |
| Full before calibration | .09025 | .497 | .296 | 3.03 pp |

Brier is mean squared error of the predicted incompletion probability. Average precision measures how well failures rank ahead of completions. Calibration gap is the weighted absolute observed versus predicted difference in ten fixed bins. Historical predictions covered all 5,055, with Brier .10664 on that harder population. They are compared above only on the common attempts. The diagnostic binary model uses continuous length plus two indicators. The original first-pass scorer already used continuous information.

| Full minus restricted frozen, equal match weight | Development | Seven replay games | Six-game sensitivity |
|---|---:|---:|---:|
| Brier | −.00192 | −.00063 [−.00353, +.00176] | −.00078 [−.00408, +.00204] |
| Failure average precision | +.0362 | +.0274 [+.0129, +.0466] | +.0317 [+.0170, +.0514] |
| Brier beyond 25 m | −.01172 | +.00842 [−.00088, +.01894] | +.01093 [+.00101, +.02220] |

The decision required a Brier interval strictly below zero, nonnegative average precision change and no Brier deterioration over 25 m. Development passed. Replay failed two of three checks. Only three of seven games improved Brier. The rolling-only model was competitive. Adding loft yielded no clear further benefit. Full-model risk averaged 11.6% against 13.6% recorded. In the 10–20% prediction bin, 21.9% failed. In a secondary alert test, selecting the riskiest fifth in each game caught 232 of 377 failures versus 237 for frozen at 550 alerts each. A ranking gain need not improve a particular operating point.

### Where distance and space mattered

These are **first-pass** release estimates. Projected space is measured from the lane to the nearest recent defender at +0.8 s. A lane above 1.8 m counts as open for this breakdown.

| Length and projection | Incomplete / attempts | Incomplete | Frozen Brier | Full Brier |
|---|---:|---:|---:|---:|
| ≤25 m, open | 102 / 1,672 | 6.1% | .04775 | .04856 |
| ≤25 m, tight | 195 / 861 | 22.6% | .15323 | .14830 |
| >25 m, open | 25 / 121 | 20.7% | .11793 | .14240 |
| >25 m, tight | 55 / 114 | 48.2% | .21373 | .20226 |

Long open passes and shorter tight passes had similar observed failure rates. The full model struggled most on the longer open group relative to frozen. These are selected attempts by real players. They cannot identify how an unplayed longer pass would have ended.

**Timing sensitivity** — On 2,499 common attempts, moving the cutoff back 0.2 s changed the equal-game Brier difference from −.00008 to +.00007 [−.00144, +.00150]. Average precision changed by +.0143 [−.0015, +.0294] at the earlier cutoff. Neither difference was conclusive on this subset.

**Pass type limitation** — The source high-pass field was empty for every one of the 377 failed attempts. There were 134 flagged high completions, 2,169 explicitly non-high completions and 88 completions without the flag. The non-high-flagged remainder in the metrics includes missing values. A ground versus aerial failure comparison is unidentified. Tags were never model inputs.

### Ball tracking and contact timing

On the development games 1,526 of 1,814 outfield completions linked cleanly with detected ball and player endpoints, and 956 also met the observer restrictions. Among 929 without a high flag, the 12–24 m/s ground scenarios bracketed 53.1% of receipt times. All 436 misses arrived later in the event data. Coverage was only 37.3% for observed distances ≤15 m. Early and late speed measurements did not validate the assumed 2 m/s² slowing.

An exploratory line fitted to 2,292 supported, synchronized completions in the six fitting games estimated receipt time as **0.504 + 0.0570 × distance in metres**, in seconds. Development mean absolute error was 0.246 s, compared with 0.378 s for mean ground-scenario timing and 0.516 s for a fixed 0.8 s. The pooled advantage over mean ground timing survived shifting recorded receipts by one frame in either direction. It did not improve the 27 high-flagged passes. Simply dropping to a 10 m/s launch also made short-pass timing worse than 12 m/s. These are event intervals on successful deliveries, subject to annotation and contact timing error. [Flight checks](flight_audit.json) · [Timing sensitivity](timing_sensitivity.json)

## Phase 2 · What could the receiver do next?

The reward gives 0.6 for a productive continuation, 0.4 for retention and subtracts 1.0 for a prompt loss. A productive continuation is a shot or a verified pass to a third teammate gaining at least 10 m net from the original release. The next action must start within five seconds of the first reception. A second pass can take a further five seconds to arrive. Retention includes verified returns, shots and continued control through five seconds. Prompt loss requires linked opponent control within five seconds of a failed pass or receiver loss. Stoppages are neutral. These are coaching weights. They do not estimate goals or imply a professional’s chosen pass was optimal.

The full model added projected space and closing pressure, defender bypass, local numbers, switch width, support, reset and indirect routes, goal access and turnover exposure. The simpler models use the original 36 CV features with either three hard outlet summaries or their continuous versions. Continuous scoring weights distance by exp(−(length / 40)²) and smooths the clearance, local progress and net progress conditions together. Its effects cannot be attributed to length alone.

**Finding** — The full model had a more productive top fifth, with little difference in first-pass failure. It did not improve prediction error across all observed decisions. No change to the tactical scorer is justified yet.

| Recorded attempts, pooled | Reward MSE ↓ | Top-fifth reward ↑ | Productive | Retained | First incomplete | Prompt loss |
|---|---:|---:|---:|---:|---:|---:|
| CV alone | .35136 | .456 | 29.2% | 87.0% | 0.8% | 6.7% |
| CV and 25 m outlets | .35063 | .482 | 30.6% | 88.3% | 0.8% | 5.5% |
| CV and continuous outlets | .34983 | .487 | 32.8% | 88.3% | 1.2% | 6.3% |
| Full context | .35117 | .504 | 33.8% | 89.5% | 0.2% | 5.7% |

There were 2,546 gradeable actions and 506 in each top fifth, taking the floor separately by game. The full and hard shortlists overlapped on 404. Of the 222 ungradeable attempts, 220 were completed but lacked sufficient follow-up. Selecting before excluding these cases reduced the equal-game shortlist reward difference from +.0204 to +.0129.

| Full minus hard outlets, equal game weight | Development | Seven replay games | Six-game sensitivity |
|---|---:|---:|---:|
| Reward MSE | −.00517 | +.00079 [−.00300, +.00460] | +.00189 [−.00203, +.00557] |
| Top-fifth reward | −.0136 | +.0204 [−.0028, +.0401] | +.0153 [−.0071, +.0367] |
| Top-fifth incompletion | +0.43 pp | −0.52 pp [−1.17, 0.00] | −0.61 pp [−1.32, 0.00] |

Reward error improved in three games. Shortlist reward improved in six. The predeclared test required the MSE interval below zero, a positive shortlist gain and at most five points of extra incompletion. The MSE requirement failed. The continuous-only change also remained inconclusive at −.00081 [−.00247, +.00101] MSE. Giving attack more weight (.8/.2/−.5) or safety more weight (.4/.6/−1.5) left full-model replay MSE differences at +.00036 and +.00284 respectively.

### Which tactical details were predictable?

Separately fitted components on available outcomes show where extra context helped. Spatial measures require a verified reception and sufficient tracking. Bypassed counts defenders overtaken relative to goal. That is a proxy for breaking lines. A switch crosses opposite outside thirds. Local numerical advantage compares teammates to opponents within 10 m. Pressure relief is the change in nearest-opponent distance.

| Outcome | Supported | Metric | Hard | Full |
|---|---:|---|---:|---:|
| Productive | 2,550 | Average precision ↑ | .355 | .374 |
| Retained | 2,550 | Average precision ↑ | .860 | .864 |
| Third teammate | 2,550 | Average precision ↑ | .715 | .720 |
| Shot | 2,550 | Average precision ↑ | .159 | .185 |
| Prompt loss | 2,546 | Average precision ↑ | .410 | .404 |
| Loss in own third | 2,546 | Average precision ↑ | .201 | .188 |
| Local numerical advantage | 2,265 | Average precision ↑ | .200 | .385 |
| Switch | 2,265 | Average precision ↑ | .774 | .892 |
| Pressure relief | 2,265 | Mean absolute error ↓ | 1.93 m | 1.90 m |
| Defenders bypassed | 2,098 | Mean absolute error ↓ | .462 | .360 |
| Nearby support | 2,265 | Mean absolute error ↓ | .502 | .422 |

The model mostly improved descriptions of the receiving situation. Turnover prediction did not improve. Only 47 shots and 32 losses in the defensive third were observed in the component samples. These component checks are descriptive.

## What happens when we actually change the choice?

Out of 3,382 reconstructed decisions, 1,201 had an eligible challenger and 2,181 kept the minimum-risk option by default. A challenger needed estimated risk within five percentage points of the frozen minimum, no more than 20% risk and projected clearance above 1.8 m. The original choice was always allowed. These are estimates, with no guarantee two passes are equally safe.

We then measured the first lane at +0.8 s against tracked defenders. A two-pass route also needed a clear next pass at +1.6 s with ≥5 m local progress and ≥10 m net progress. The next pass was capped at 25 m or 35 m for evaluation. The model did not see those grades. Real trajectories followed the actual ball. These grades are geometric comparisons, never counterfactual completions.

| Comparison with minimum frozen risk | Changed decisions | Δ first clear | Δ clear route at 25 m | Δ clear route at 35 m |
|---|---:|---:|---:|---:|
| Most advanced eligible receiver | 872 | −1.03 pp | +7.91 pp | −3.33 pp |
| Hard outlet model | 456 | −1.97 pp | +17.54 pp | +7.89 pp |
| Full model | 509 | −2.55 pp | +15.91 pp | +8.64 pp |
| Continuous outlet model, exploratory | 496 | +1.21 pp | +17.34 pp | +9.48 pp |

The rows involve different decisions. On the 509 full-model changes, first clearance fell from 392 to 379, while clear two-pass routes rose from 144 to 225 at 25 m and 252 to 296 at 35 m. Over **all** decisions these differences were −0.38, +2.40 and +1.30 points. The switched safety interval was [−4.91, −0.53] points. The lower edge narrowly passed the five-point tolerance for further research. Excluding match 1953632 moved it to −5.56 points, failing the tolerance. The safety trade-off is real in this replay.

**Direct comparisons on identical decisions** were added after seeing the first results. On 272 disagreements with the hard model, the full model produced four fewer clear first lanes and just one extra 25 m route, or eight extra 35 m routes. All three intervals included zero. A safety-only baseline can make the added complexity look more valuable than it is.

The simpler continuous model merits a fresh test. On its 496 changes versus minimum risk there were six extra clear first lanes [−0.88, +4.84 pp], 86 extra clear 25 m routes [+14.69, +20.63 pp] and 47 extra clear 35 m routes [+6.45, +13.44 pp]. On 168 direct disagreements with the hard outlet model it gained 15, six and eleven respectively. The direct route intervals both included zero. Replacing the current model on these results would overstate the evidence.

## Why arrival time changes the decision

The strongest caution came from a second, exploratory grading pass. We held **every choice fixed** and varied only when each lane was measured. The first arrival used the fit-only timing line on the distance estimated at release. For each onward pass the clock restarted immediately, using the measured separation at first arrival. We checked against actual later tracked positions, requiring the same 22 players throughout. All 3,382 first lanes and 3,381 full decisions had complete grades per model. All disagreements below had both grades at both timings.

| Changed decisions only | Count | First clear, fixed → variable | Clear route ≤25 m, fixed → variable | Clear route ≤35 m, fixed → variable |
|---|---:|---:|---:|---:|
| Hard vs minimum risk | 456 | −1.97 → −9.21 pp | +17.54 → +4.39 pp | +7.89 → −3.73 pp |
| Full vs minimum risk | 509 | −2.55 → −8.45 pp | +15.91 → +2.55 pp | +8.64 → −3.14 pp |
| Continuous vs minimum risk | 496 | +1.21 → −7.66 pp | +17.34 → +6.85 pp | +9.48 → −0.40 pp |
| Continuous vs hard | 168 | +8.93 → +2.38 pp | +3.57 → +8.33 pp | +6.55 → +8.93 pp |

On the 496 continuous-model changes, first clearance fell from 382 to 344 [−11.57, −2.87 pp] at variable times. Clear routes at 25 m rose from 148 to 182 [+1.15, +12.87 pp]. At 35 m they moved from 263 to 261 [−4.33, +5.64 pp]. Excluding 1953632 still gave −8.10 points in first clearance. The full model lost 43 clear first lanes in 509 changes [−12.05, −4.07 pp].

Against the hard outlet model directly, the continuous model still found more routes under both length limits at variable times. Its first-clearance difference was uncertain [−4.52, +10.67 pp]. This is a reason to study continuous outlet scoring separately, while keeping the original first-pass risk choice. Both timing methods measure defender positions at snapshots along the factual timeline. Neither resolves interception throughout an alternative ball flight or a defender’s response to a different decision. [Timing replay](horizon_check.json)

## Replay by match

The first two differences compare full execution predictions with the restricted frozen model. The next two compare full tactical value with hard outlets. The last column shows the exploratory continuous model’s first-clearance change against minimum risk, with distance-based timing on changed choices.

| Fixture | Attempts | Δ Brier ↓ | Δ failure AP ↑ | Δ reward MSE ↓ | Δ shortlist reward ↑ | Δ first clear ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Central Coast v Melbourne City (1953632) | 428 | +.00024 | +.0019 | −.00579 | +.0506 | −5.94 pp |
| Perth v Brisbane | 390 | +.00060 | +.0242 | −.00555 | −.0351 | −15.79 pp |
| Auckland v Central Coast | 499 | −.00025 | +.0147 | +.00001 | +.0532 | −13.13 pp |
| Melbourne City v Central Coast | 444 | +.00229 | +.0197 | +.00828 | +.0148 | −4.55 pp |
| Wellington v Melbourne Victory | 319 | −.00815 | +.0782 | +.00477 | +.0109 | +3.03 pp |
| Western United v Sydney | 365 | −.00293 | +.0395 | −.00196 | +.0061 | −8.82 pp |
| Western United v Auckland | 323 | +.00377 | +.0139 | +.00578 | +.0421 | +1.89 pp |

## Decision and data needs

Keep the frozen scores and the original research split intact. Next, test whether a safety check that accounts for arrival time can reject risky switches before crediting a forward outlet. Fix it on training and development data before opening new games. Report actual failures and next actions separately from hypothetical geometry. A useful new match needs synchronized player and ball tracks, detection flags and linked events with intended receivers on failed passes. A reliable delivery-type field covering failures would unlock a separate aerial test. Video is optional for this analysis and could help resolve contact timing. No additional access was required to run either phase here.
