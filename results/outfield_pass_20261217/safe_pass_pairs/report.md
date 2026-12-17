# Two safe-looking passes, different ways forward

**Use this screen to find moments for coaching review. Keep the automatic quiz verdict unchanged.** Across seven previously studied A-League games, the model flagged 165 of 3,741 eligible outfield decisions (4.4%). The two choices had identical first-lane clearance rates. The one with a projected forward outlet was twice as likely to have both lanes clear in later tracking. The forecast correctly singled out one receiver while both first lanes were clear in 59 of 165 cases (35.8%).

## How the comparison works

We fixed the [study rules](protocol.json) before scoring. Unlike the [earlier recommendation test](../receiver_value/report.md), this comparison can select any two options within the same decision. The old cutoff favors a single standout lane, so we kept decisions where it stayed silent. We chose at most one pair per release without looking at the actual pass, its outcome or later tracking.

Both first passes had to project more than 1.8 m of clearance under the archived estimate and the recent-observation estimate. Each predicted incompletion score had to be at most 20% and within five percentage points of the lowest score in the full menu. Among qualifying pairs we minimized the higher score, then the score gap, then used the original option order. The mean absolute gap in the seven games was 1.75 points.

- **A** had a projected forward outlet. **B** had none meeting the same criteria.
- An outlet must take the ball at least 5 m forward from the receiver, end at least 10 m beyond the original passer, cover at most 25 m and stay over 1.8 m from defenders. It must end on the pitch at a teammate other than the original passer or receiver.
- After selection, we measured the first lane from the passer at release to the receiver at +0.8 seconds, with defenders at +0.8. We measured the next lane to a teammate at +1.6 seconds, with defenders at +1.6. A **two-pass opportunity** requires both lanes to be clear. We scored all flagged pairs, including those where a first lane turned out to be blocked.

## Results

The same rule ran first on three development games and then on seven separate, previously analyzed games. No pair lacked tracking. All results below count decisions, with A listed before B.

| Game | Eligible | Pairs | First clear A / B | Both first lanes clear | Two-pass opportunity A / B |
|---|---:|---:|---:|---:|---:|
| Western Sydney v Auckland | 527 | 21 | 16 / 17 | 15 | 14 / 7 |
| Auckland v Macarthur | 449 | 22 | 18 / 17 | 16 | 15 / 6 |
| Melbourne City v Macarthur | 584 | 23 | 20 / 17 | 16 | 14 / 6 |
| **Development** | **1,560** | **66** | **54 / 51** | **47** | **43 / 19** |
| Central Coast Mariners v Melbourne City | 578 | 39 | 35 / 35 | 33 | 29 / 15 |
| Perth Glory v Brisbane Roar | 534 | 17 | 15 / 14 | 14 | 7 / 6 |
| Auckland v Central Coast Mariners | 606 | 40 | 33 / 32 | 32 | 28 / 12 |
| Melbourne City v Central Coast Mariners | 589 | 19 | 14 / 13 | 12 | 8 / 2 |
| Wellington Phoenix v Melbourne Victory | 427 | 8 | 5 / 8 | 5 | 4 / 2 |
| Western United v Sydney | 507 | 24 | 20 / 19 | 17 | 19 / 9 |
| Western United v Auckland | 500 | 18 | 14 / 15 | 13 | 11 / 6 |
| **Seven-game replay** | **3,741** | **165** | **136 / 136** | **126** | **106 / 52** |

**Attacking options.** In the replay A had a clear first lane and forward outlet on 64.2% of decisions versus 31.5% for B. The difference was +32.7 percentage points, above the 15-point threshold, and positive in all seven games. The whole-match 95% bootstrap interval was +22.9 to +38.1 points. A two-sided match sign-flip test gave p = 0.0156 (2 of 128 assignments). A was 1.98 m deeper on average at +0.8 seconds. In development the advantage was +36.4 points, with only three games and a two-sided p of 0.25.

**Safety.** Each side cleared the first lane 82.4% of the time. Both first lanes cleared in 126 cases (76.4%), only A in 10, only B in 10 and neither in 19. The 90% whole-match interval for the difference was −4.90 to +3.17 points, narrowly inside our ±5-point tolerance. Development was less certain, at −1.56 to +10.29 points. These data cannot establish equal completion probabilities.

**Why the rule stays out of automatic advice.** The seven-game replay passed all criteria except the minimum of ten pairs per game. Wellington had only eight pairs and A cleared five first lanes against B's eight. In a [follow-up sensitivity check](leave_one_out.json), omitting any one of the six other games pushed the lower safety bound past −5 points. The attacking advantage persisted each time. The evidence for similar safety is fragile.

## How often did the prediction hold within one decision?

| What tracking showed in the seven games | Count |
|---|---:|
| Both first lanes clear, only A had an outlet | **59** |
| Both first lanes clear, only B had an outlet | **8** |
| Both first lanes clear, both had outlets | 41 |
| Both first lanes clear, neither had an outlet | 18 |
| At least one first lane blocked | 39 |
| **All flagged** | **165** |

Among the 67 clear pairs that actually differed, A had the outlet in 59 (88.1%). This uses information learned later. At release the model could flag all 165 and could not identify those 67 in advance. In the development group the corresponding counts were 26 correct and three reversed among 66 total flags.

Of the 59 full confirmations, 51 retained a specific projected onward teammate. In 45 the same teammate also lay outside the original pair. A stricter check excluded all relays to the other candidate while keeping the 165 selections unchanged. A still had 94 two-pass opportunities against B's 51, a +26.1-point advantage.

| Secondary replay breakdown | Flags / eligible | First clear A / B | Two-pass opportunity A / B |
|---|---:|---:|---:|
| Original rule recommended a receiver | 82 / 1,854 | 70 / 72 | 59 / 30 |
| Original rule stayed silent | 83 / 1,887 | 66 / 64 | 47 / 22 |
| Projected lane clearance also within 0.475 m | 45 flags | 32 / 32 | 17 / 9 |

The last row overlaps the first two. Matching used the full precision cutoff of 0.47465288696018776 m for that diagnostic. The original ranker's first choice was A in 79 decisions, B in 68 and someone else in 18. The result describes a contrast within each pair. It does not test replacing the original recommendation.

## What happened when a player tried one of the passes?

This [secondary event check](played_protocol.json) was specified after the geometric analysis. It uses the [previous five-second definition](../receiver_value/outcomes.py) of a productive move. The receiver shoots or plays a successful pass to a third teammate who receives at least 10 m upfield of the initial release. A first-pass failure counts as zero. Broken links are excluded from the follow-up denominator.

| Seven-game choice | Completed / attempted | Productive / resolved | Unresolved |
|---|---:|---:|---:|
| A | 53 / 53 | 15 / 51 (29.4%) | 2 |
| B | 74 / 75 | 16 / 72 (22.2%) | 3 |
| Another receiver | 35 / 37 | 7 / 32 (21.9%) | 5 |

In development, A had 11 productive sequences in 27 resolved attempts and B had 5 in 28. Players chose which pass to attempt. These are different possessions with different pressures and tactical aims. Only one outcome is observable in each. Neither a player's choice nor the lane test identifies an optimal pass.

## Scope, checks and reproduction

Of 5,055 retained replay releases by outfield players, 3,741 had multiple eligible receivers. Sequentially, 1,836 lacked sufficient recent observations, 1,016 lacked two clear forecasts, 150 failed the risk ceiling and 272 failed the risk band. Of 467 remaining decisions, 227 projected no qualifying outlet for any safe candidate and 75 projected one for every safe candidate. The other 165 had a contrast.

We used the [detection-restricted observer](../receiver_value/context_features.py) for new forecasts. It estimates movement from sightings through release, keeping players seen within one second in the modeled 120° view out to 50 m. The [historical menus and scores](../research_20261214/p0/report.md) depend on supplied identities, release times and some provider-estimated positions. Actual gaze and physical contact time are unknown. Full tracking can include reconstructed locations and reflects movement following the pass actually made. It cannot simulate defensive reactions to an unplayed pass. The two snapshots do not test ball speed, interception timing, offside, carrying, shot quality or the tactical value of a reset.

We enumerated all 823,543 ordered seven-match bootstrap draws and 27 three-match draws with multiplicities. Each draw kept decisions paired within their games. The sign-flip test reverses the direction of the entire match's paired difference, assuming independent, symmetric match differences under the null. Repeated teams, prior use of these games and the small number of matches limit inference. The original sealed games were left untouched.

The [independent geometry check](verify_geometry.py) reconstructed projected targets from tracks truncated at release and separately calculated measured segment distances. Both first-lane grades also matched the archive. Source hashes, unique releases and event joins are checked. SkillCorner and PySport provided the local research data. Individual selections and the example diagrams stay under the local private directory.

Run from the workspace root with the existing archives.

```powershell
& 'football_tactical_llm_starter_v2/.venv/Scripts/python.exe' -B -m unittest discover -s safe_pass_pairs
& 'football_tactical_llm_starter_v2/.venv/Scripts/python.exe' -B safe_pass_pairs/pairs.py
& 'football_tactical_llm_starter_v2/.venv/Scripts/python.exe' -B safe_pass_pairs/played.py
& 'football_tactical_llm_starter_v2/.venv/Scripts/python.exe' -B safe_pass_pairs/audit.py
```

[Selection code](pairs.py) · [Statistics](pair_stats.py) · [Results by game](metrics.json) · [Observed actions](played.json)
