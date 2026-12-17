# Opponents bypassed on three A-League development matches

**Keep the count for replay. Drop this change to pass ranking.** Multiplying the frozen scorer’s estimated completion probability by the projected number of opponents bypassed more than doubled the number of opponents left behind on geometrically clear choices. It also selected a blocked lane on 71.0% of decisions, up from 37.7%. This deterioration occurred in all three games and failed the development gate. The experiment made no changes to the quiz or frozen models.

## Release-time comparison

The four scorers saw the same 15,497 teammate options across 2,085 of 2,161 eligible outfield releases (96.5%). Fifty releases lacked a detected passer and 26 had insufficient remembered options or opponents. Six additional offsides/other outcomes and one release without the minimum prefix were outside the eligible set. The intended receiver appeared in 1,860 of the 2,085 menus (89.2%). All issued menus could be graded from tracking at +0.8 s.

| Score maximized | Actual target picked, all menus | Top-1 when target known | MRR when target known | Picked lane blocked at +0.8 s | Mean bypass at +0.8 s | Mean bypass with blocked picks scored zero |
|---|---:|---:|---:|---:|---:|---:|
| Frozen HGB completion probability | 38.6% | 43.3% | 0.611 | 37.7% | 0.52 | 0.23 |
| CV minimum lane clearance | 23.1% | 25.9% | 0.471 | 37.8% | 1.08 | 0.46 |
| Projected bypass alone | 9.0% | 10.1% | 0.318 | 74.8% | 5.39 | 1.24 |
| Completion probability × projected bypass | 9.8% | 11.0% | 0.330 | 71.0% | 4.99 | 1.30 |

| Dev match | Decisions | Frozen → combined target agreement, all | Frozen → combined blocked | Frozen → combined bypass, blocked scored zero |
|---|---:|---:|---:|---:|
| 1986691 | 705 | 39.7% → 10.4% | 32.3% → 70.5% | 0.23 → 1.30 |
| 1996436 | 607 | 37.2% → 11.4% | 41.8% → 67.7% | 0.25 → 1.40 |
| 2006229 | 773 | 38.7% → 8.0% | 39.5% → 74.1% | 0.22 → 1.23 |

Compared with frozen risk alone, adding bypass increased the pooled blocked rate by 33.3 percentage points (paired match bootstrap 95% interval +28.1 to +37.4), reduced unconditional receiver agreement by 28.8 points (−30.4 to −26.7), and increased expected proxy yield by 1.07 opponents (+1.02 to +1.13). Intervals summarize all 27 ordered resamples of these three development matches. Only three distinct games contribute. Receiver agreement measures imitation. The +0.8 s lane grade measures defender distance to a straight segment, and the bypass proxy uses the hypothetical receiver’s tracked position at that horizon.

## Actual interceptions and completed passes

Actual outcomes exist only for passes the players attempted. Of the 805 frozen picks matching the actual receiver, 40 passes were incomplete, and 19 of 790 with an identifiable next possession within five seconds led directly to an opponent’s recorded pass interception. Corresponding counts were 40/481 incomplete and 23/470 intercepted for clearance, 87/188 and 59/166 for bypass, and 79/204 and 54/178 for the combined scorer. The four groups comprise different passes. These rates do not estimate what would happen if a coach assigned one policy. Among the 289 decisions for which the causal observer remembered 11 opponents, the release-position offside proxy flagged 1 frozen pick and 36 combined picks.

Of 1,814 recorded completions, 1,549 had a linked target reception, usable ball endpoints and identities for all 11 opponents. The other 265 comprised 115 without an adjacent target reception and 150 without verified ball endpoints. Across the graded completions 489 passes bypassed at least one opponent, with 1,156 opponents bypassed in total (mean 0.75). On the 1,363 graded completions with the actual target in the causal menu, the projected count’s mean absolute error was 0.48 opponents, versus 0.76 for predicting zero. This descriptive result is conditional on completion and successful endpoint verification.

## Geometry and information boundary

Hudl’s public description checks which opponents start closer than the ball to the nearest point on their own goal and end farther from it at completion. This implementation uses that identity-paired rule on the three existing SkillCorner games. It does not need commercial 360 data. The source does not specify every tie, offside or missingness rule. [Hudl Statsbomb, 2 December 2026](https://www.hudl.com/blog/players-bypassed-hudl-statsbomb-360)

- The retrospective count rotates both axes into the team’s attack direction and measures distance to the goal segment between the posts. It uses actual tracked ball positions within 2.5 m of the passer at release and the intended receiver at the next possession start. The goalkeeper participates. Ties within one micrometre do not count and a backwards pass adds zero. A missing opponent pair or unverified endpoint makes the pass ungraded.
- Prospective inputs use the frozen movement observer’s 120° field of view, 50 m range and 15 s memory after masking provider-undetected players and ball positions. At stationary moments ball bearing requires a detected ball within 2.5 m. The candidate list contains only remembered teammates excluding the passer. The provider’s simultaneous-option records, recorded target and outcome never choose a candidate or determine a feature. Recorded outfield role, event time and target availability define the retrospective population. Processing assumes that the vendor’s detected coordinates were available at that frame. Internal vendor smoothing cannot be certified.
- The projected count averages three fixed straight-ball speed scenarios (10, 14, 18 m/s). Each projects the known defenders and receiver by constant velocity to the first intercept time for that candidate, bounded to the archived model’s 0.2–2.2 s horizon. A projected off-pitch reception earns zero in its scenario. The count omits unseen defenders and assumes completion. Equal scenario weights are an engineering choice. The product uses the historical HGB probability without refitting or recalibration for the stricter observation stream.
- The original A-League option scorer predicts pass incompletion. These menus extend it to all remembered teammates. Historical figures conditioned on provider-defined options or future disagreement therefore answer a different question. The separate SoccerTrack receiver ranker uses another dataset and pseudo-label schema. No transfer of its weights or use of its validation games was required. A release-position offside proxy flags an attacking-half receiver beyond both the ball-origin proxy and the second-deepest remembered opponent. It estimates position only. No future offside call, team defensive line, provider expected pass score or provider bypass field enters the scorer.

## Reproduction

From the project workspace root in PowerShell, with the existing local development tracking caches and frozen probe. The runner verifies historical model/code and development input checksums before reading each game. It writes only aggregate metrics. Source data and player-level predictions remain local.

```powershell
.\football_tactical_llm_starter_v2\.venv\Scripts\python.exe -B -m unittest discover -s research_20261214/p2 -p test_bypass.py
.\football_tactical_llm_starter_v2\.venv\Scripts\python.exe -B research_20261214/p2/run.py
```

Five tests cover direction mirroring, opponent identity pairing, ties, backwards passes, missing players, the width of the goalmouth, moving receivers, pitch boundaries, and invariance to altered future frames and undetected coordinates. The run took 9.2 s after imports on CPU with two numerical threads. The historical HGB fit used seed 20261203. Equal ranking scores share a fixed player/decision tie-break with seed 20261214. The [protocol](protocol.json) records the decision rule and the [metrics](metrics.json) include per-game totals, attrition, pooled estimates and model/protocol hashes.
