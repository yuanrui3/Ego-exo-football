# What players gained by choosing a different pass

**The frozen model usually pointed farther back.** In 818 outfield decisions where both receivers were available and the choices differed, the model's receiver was 10.45 m less advanced on average. The model's lane met the clearance test more often in all seven games. The player's intended receiver was farther upfield on average in every game. A coach can discuss this trade-off without assuming either choice was optimal.

## Paired observations

The [frozen rule](../raw_margin_external/report.md) issued 1,971 recommendations. In 930, the player tried that receiver. Of the other 1,041, 192 intended receivers were outside the model's menu, leaving 849 comparable pairs. For confirmed outfield passers the same counts are 1,854 issued, 864 agreements, 172 absent and **818 pairs**. Every pair had both tracking grades. An absent receiver counts as a limitation of the available choices.

We measured how far upfield the two receivers stood at release along the attacking axis. A gap of 5 m is a descriptive choice adapted from the local practice exercise. The existing geometry test calls a lane clear when every defender is more than 1.8 m from the straight segment between the release position and the receiver's tracked position at +0.8 s. The snapshot uses the trajectories that followed the actual pass. A defender may reach the line after the ball has gone by.

| Lane grade at +0.8 s | Pairs | Player's target ≥5 m farther forward | Within 5 m | Model's target ≥5 m farther forward | Actual pass completed |
|---|---:|---:|---:|---:|---:|
| Only model clear | 340 | 261 | 69 | 10 | 233 |
| Only player clear | 29 | 15 | 9 | 5 | 20 |
| Both clear | 280 | 207 | 56 | 17 | 266 |
| Neither clear | 169 | 104 | 49 | 16 | 117 |
| **All outfield pairs** | **818** | **587** | **183** | **48** | **636** |

The model's lane graded clear on 620/818 (75.8%) and the player's on 309/818 (37.8%). In 261/340 cases where only the model lane graded clear, the player targeted someone at least 5 m farther forward. Even in this entire group of 340, players completed 233 passes (68.5%). In 207 other cases both lanes graded clear and the player targeted someone at least 5 m farther forward.

| Game | Pairs | Model clear | Player clear | Mean model minus player position, m |
|---|---:|---:|---:|---:|
| Central Coast Mariners v Melbourne City | 122 | 106 | 54 | −10.77 |
| Perth Glory v Brisbane Roar | 122 | 86 | 54 | −10.62 |
| Auckland v Central Coast Mariners | 146 | 112 | 64 | −10.71 |
| Melbourne City v Central Coast Mariners | 127 | 99 | 54 | −10.04 |
| Wellington Phoenix v Melbourne Victory | 98 | 72 | 26 | −8.86 |
| Western United v Sydney | 107 | 81 | 32 | −11.38 |
| Western United v Auckland | 96 | 64 | 25 | −10.59 |

Across 10,000 paired whole-match resamples (seed 20261216), the descriptive 95% percentile intervals were +33.0 to +43.2 percentage points for the clear-rate gap and −10.87 to −9.92 m for mean position difference. These seven games had already been examined. Among 510 pairs where both receivers were detected at release and the attempted pass had no high-ball flag, the gaps were +37.1 points and −7.87 m. Detection describes broadcast tracking. The passer's attention is unknown.

**Which moments warrant a second look?** In 39 of 340 model-only clear cases its receiver was at least level with the player's target. Requiring the same exclusive clearance at release and +0.8 s reduced that to 12/818. Players completed eight of the 12. In the reverse direction the same two checks identified one case. These counts describe space and field position. The passes could differ in angle, speed, receiving pressure and team purpose. An unplayed pass has no observed outcome.

## Development experiment on a second option

**Drop the proposed rule.** On the three original development games we kept the first choice and screened for a teammate at least 5 m farther upfield, projected clearance above 1.8 m and a predicted incompletion score within 0.05 of the first choice. We required a detected passer and two currently detected receivers inside the modeled view, with projected positions inside the pitch. We took the farthest advanced qualifying teammate. The 5-point score tolerance is an exploratory assumption. Only pre-release and release observations informed the comparison, conditional on the original supplied options and frozen predictions.

| Development game | Issued outfield | Pairs | Original clear | Alternative clear | Median forward difference at +0.8 s |
|---|---:|---:|---:|---:|---:|
| Western Sydney v Auckland | 274 | 15 | 15 | 13 | 11.23 m |
| Auckland v Macarthur | 201 | 9 | 8 | 8 | 10.39 m |
| Melbourne City v Macarthur | 297 | 11 | 11 | 8 | 11.68 m |
| **Total** | **772** | **35** | **34** | **29** | **11.11 m** |

Only 35/772 (4.5%) qualified. Sequential exclusions were 14 undetected passers, 343 first choices failing visibility, detection or pitch checks, 159 without a second qualifying receiver in view and on the pitch, 73 without sufficient forward gain, 91 without sufficient projected space and 57 over the risk tolerance.

The alternative kept its positional advantage but trailed in geometric clearance by 14.3 points. Five pairs lost clear status and none gained it. The descriptive percentile interval over 27 ordered match resamples was −23.6 to −3.9 points. This missed the [development criteria](alternative_protocol.json) of at most five points lost and at least ten pairs in every game. The model's score gap does not establish comparable completion probabilities for these counterfactual passes. Keep the original scorer for describing space. Treat the player's target as evidence of behavior and the outcome as evidence about execution of that pass.

## Reproduction

Run from the workspace root with the original local archives. Input hashes, frozen cutoff (0.47465288696018776 m), identities and lane grades are checked. A second join directly to the event files reproduced the four outfield cell counts and completions in every game. Truncating the observer's tracks at release and stripping the selection inputs down to scores and projected clearance reproduced the development totals across 758 detected passers. No new model was fitted. Scoring took about 2.0 s and 0.7 s respectively after imports.

```powershell
& 'football_tactical_llm_starter_v2/.venv/Scripts/python.exe' -B pass_tradeoffs/compare.py
& 'football_tactical_llm_starter_v2/.venv/Scripts/python.exe' -B pass_tradeoffs/alternative.py
```

[Paired metrics](results.json) · [Development metrics](alternative_results.json) · [Paired replay](compare.py) · [Alternative screen](alternative.py)
