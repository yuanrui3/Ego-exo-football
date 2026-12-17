# Does memory help the model forecast what happens along a proposed lane?

**Keep the physics comparator for the quiz.** Giving the frozen learned forecaster its observation history improved its own lane choices in all three development games. After fitting equal-capacity scoring heads, that advantage shrank to five more open choices than the model using memory only in its scorer. The simple current-view physics rule found two more open lanes than the learned model.

## Same menus, same reference

We started with 2,161 retained outfield releases in the three original A-League development games. A detected passer, a visible opponent and at least two currently visible outfield teammates yielded 1,211 menus (56.0%). All could be graded, 754 contained both open and blocked options, and 787 contained the intended receiver. No provider option list was used. Only hindsight grading used the receiver ID and future tracking. For this particular learned head the target is defender distance at **one second**. A lane is open above 1.5 m. The quiz uses a different horizon, radius and menu.

| Method | Open picks on 754 mixed menus | Mean clearance lost on all 1,211 menus | Receiver top-1 on 787 | Receiver MRR |
|---|---:|---:|---:|---:|
| Current visible players with constant velocity | 635 (84.22%) | 0.259 m | 51.3% | 0.713 |
| Current and remembered players with constant velocity | 621 (82.36%) | 0.292 m | 51.0% | 0.708 |
| Frozen model, memory only in final scorer | 556 (73.74%) | 0.487 m | 52.6% | 0.724 |
| Frozen model, memory also in the forecaster | 600 (79.58%) | 0.331 m | 61.0% | 0.775 |
| Fit-only scoring head, memory only in final scorer | 628 (83.29%) | 0.271 m | 53.6% | 0.723 |
| Fit-only scoring head, memory also in the forecaster | 633 (83.95%) | 0.260 m | 55.9% | 0.740 |

Mean clearance lost is the difference in metres between the clearest eligible lane and the chosen lane on full tracking. Receiver agreement measures imitation. Neither endpoint identifies the outcome of an unplayed pass.

| Development game | Mixed menus | Open picks, fitted scorer only | Open picks, fitted scorer and forecaster | Open picks, current-view physics |
|---|---:|---:|---:|---:|
| 1986691 | 251 | 216 | 219 | 215 |
| 1996436 | 200 | 156 | 158 | 162 |
| 2006229 | 303 | 256 | 256 | 258 |

Across the three games weighted equally, the fitted full-memory advantage over fitted scorer-only was 0.73 percentage points. Against current-view physics it was −0.36 points. The descriptive 2.5th–97.5th percentiles over the 27 ordered whole-game resamples were +0.22 to +1.15 and −1.71 to +1.11 points respectively. The development adoption gate required beating both comparators in every game and lowering pooled regret. It failed. These games had already informed earlier model choices.

## What the experiment isolated

Both learned arms used the same three frozen candidate-conditioned SSL heads (seeds 11, 29, 47) and the same clearance computed from remembered defenders at decision time. The scorer-only arm gave the forecast head a single current packet containing directly visible players and their backward-estimated velocities. The other arm also gave it the archived observer’s six-second sequence and stale sightings up to 15 seconds old. The frozen comparison added the predicted change in clearance to current remembered clearance. Its encoder had originally been trained with history, which can disadvantage the masked arm. [Frozen protocol](protocol.json) · [Per-game metrics, position errors and runtimes](metrics.json)

The follow-up fitted two nine-feature ridge readouts of the same size with the same 8,497 lane targets from 2,603 menus in six fit matches, standardized inputs and fixed penalty. Both received remembered clearance and its constant-velocity projection. Only the seven predicted lane and receiver quantities differed. Fold-specific encoders excluded the example's match from gradient updates. Historically that fit match's geometric loss selected the stopping epoch, so strict independence of the fit features is unproven. The frozen full-data encoders had previously used the development cohort for model selection. These are development diagnostics. [Fit-only readout protocol](readout_protocol.json) · [Matched results](matched_metrics.json)

The observed inputs use detected player positions in a synthetic 120°, 50 m travel-direction field of view. All ball channels were withheld, including the stationary heading fallback. On a slow or stationary passer the fallback was the known attacking direction. Team and player identity and a supplied query time are assumed. Missing or undetected historical positions cannot enter the forecasts. Each candidate was scored with the same starting information under both paths. The future defender traces follow the match that actually occurred. A change in their behaviour in response to an alternative pass cannot be measured here.

On the +1 s target, defender position error rose strongly with age. For the 1,154 defender instances last sighted more than three seconds earlier, constant velocity missed by 18.24 m on average and the learned forecast missed by 8.86 m. A separate fit-only empirical 80% radius covered 80.8% of 7,134 development targets. The uncertainty head saturates at its lower bound. Tied fit quartiles yielded just two usable score groups, with radii 1.72 and 12.02 m and observed coverage of 79.5% and 84.3%. This measures marginal calibration on these matches. [Age and uncertainty metrics](matched_metrics.json)

## Reproduction

From the common workspace, using the archived CPU interpreter and existing match caches:

```powershell
.\football_tactical_llm_starter_v2\.venv\Scripts\python.exe -B research_20261214\p3\run.py
.\football_tactical_llm_starter_v2\.venv\Scripts\python.exe -B research_20261214\p3\matched_readout.py
.\football_tactical_llm_starter_v2\.venv\Scripts\python.exe -B -m unittest discover -s research_20261214/p3 -p test_routing.py
```

The three focused tests check the input cutoff, undetected-player and ball isolation, stale-slot removal, receiver-label isolation and tie behaviour. See the [natural disappearance study](../age/report.md) for estimates at a specified time after the last sighting.
