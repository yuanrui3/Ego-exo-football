# Frozen Metrica shot-stopping replication

## Result in brief

The three independent Metrica sample games yielded 68 provider shot events, 31 unique causal-alert links, and 15 linked provider-labelled saves/goals eligible for the frozen simulator comparison. The cutoff-only recommendation was reproduced from truncated tracking prefixes in all 15 evaluated scenes. On those 15 scenes, `shot_line` and `time_to_ball` each produced 1 simulated goal, 10 saves, and 4 off-target outcomes; the seven-action hindsight menu also had 1 adverse outcome. Thus the finite-menu hindsight diagnostic found **zero simulated headroom** over the frozen simple rule.

This is not evidence that the recommendation improves real goalkeeper outcomes. A ground-plane replay using the recorded keeper XY path matched the provider save/goal label in only 7/15 scenes. Metrica supplies no ball height, and the simulator fixes height and vertical velocity to zero. The result is a small, descriptive 2D replication—not a validated 3D counterfactual or a basis for model training.

## Frozen design and data handling

- Source: `metrica-sports/sample-data`, commit `e706dd506b360d69d9d123d5b8026e7294b13996`. All nine used files passed Git blob SHA-1 checks; SHA-256 receipts are in `private_results_final/reproducibility.json`.
- All three sample games were external evaluation matches. No training, model fitting, policy selection, or match-wise tuning was performed. The shot-line rule was carried over from the earlier permitted Ego–Exo development selection.
- Tracking is 25 Hz on a 105 × 68 m pitch. Normalized XY was mapped as `x=(x_norm-0.5)*105`, `y=(0.5-y_norm)*68`.
- The existing horizontal alert gates were applied to causal ball and keeper prefixes. Non-keeper tracking was not a policy input. Provider event frame, shooter identity, and shooter-ball contact were used only to associate and score alerts retrospectively.
- An event was linkable only with a unique alert within 15 frames of the event, tracked shooter-ball distance no greater than 1.5 m, and a cutoff from last verified contact through three following frames. Ambiguous links are not resolved by outcome.
- The frozen simple comparators were hold, time-to-ball, and shot-line. Hindsight is the best adverse label over the existing seven-action menu per scene; it is a ceiling diagnostic, not a deployable policy.
- All saved/goal scenes were checked by rebuilding the alert and recommendation from a truncated prefix ending at the cutoff. The recommendation matched in 15/15 checks.

## Candidate attrition

| Match | Shot events | Goals | Saves | Blocked | Other | Linked shot events | No causal alert near contact | No shooter-ball contact | Linked saves/goals evaluated |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Sample Game 1 | 24 | 3 | 7 | 1 | 13 | 13 | 11 | 0 | 6 (1 goal, 5 saves) |
| Sample Game 2 | 24 | 5 | 6 | 2 | 11 | 7 | 16 | 1 | 4 (3 goals, 1 save) |
| Sample Game 3 | 20 | 2 | 7 | 3 | 8 | 11 | 8 | 1 | 5 (1 goal, 4 saves) |
| **Total** | **68** | **10** | **20** | **6** | **32** | **31** | **35** | **2** | **15 (5 goals, 10 saves)** |

There were 30 provider-labelled saves/goals across the games; half (15) linked to a unique causal alert and had enough tracking for evaluation. The other 15 on-target labels had no alert near verified contact. The two contact failures were non-primary shot labels. Alert counts were 217, 109, and 176 qualifying alert frames for Games 1–3 respectively; these include rearm-frame entries and are not counts of independent shots.

## Factual-path replay and trajectory diagnostics

| Match | Ground-plane replay label agreement |
|---|---:|
| Sample Game 1 | 2/6 |
| Sample Game 2 | 2/4 |
| Sample Game 3 | 3/5 |
| **Total** | **7/15 (46.7%)** |

Replay uses measured keeper XY after the cutoff, but the simulated ball is XY-only with height fixed to zero. Agreement therefore measures consistency of this simplified replay with event labels; it is not validation of 3D save physics.

The frozen drag-constant-velocity ball path had the following 2D position-error norms against subsequent tracking. Counts differ because later horizons run beyond the available period tracking for some shots.

| Horizon | Evaluated scenes | Mean 2D position error |
|---|---:|---:|
| 0.4 s | 14 | 3.65 m |
| 1.0 s | 10 | 8.71 m |
| 2.0 s | 7 | 8.21 m |

These are trajectory diagnostics, not learned-forecast scores or outcome counterfactual validation.

## Simulated action comparison

| Action rule | Simulated goals | Saves | Off target | Unresolved | Adverse (goal + unresolved) |
|---|---:|---:|---:|---:|---:|
| Hold | 4 | 6 | 4 | 1 | 5/15 |
| Time-to-ball | 1 | 10 | 4 | 0 | 1/15 |
| Shot-line (frozen rule) | 1 | 10 | 4 | 0 | 1/15 |
| Hindsight best of seven actions | — | — | — | — | 1/15 |

The simulator gives the two simple moving rules fewer adverse outcomes than hold, but the hindsight menu does not improve on shot-line: observed gain is 0 per 100 scenes. The within-match time-block bootstrap intervals are `[0, 0]` in each match because no evaluated scene showed hindsight improvement. With three matches and 15 linked scenes, those degenerate intervals must not be interpreted as broad evidence of certainty. Time-to-ball and shot-line outcome tallies match, though this does not imply they selected the same action in every scene.

The counterfactual rows are hypothetical ground-plane rollouts from identical cutoff states. Factual-path replay and these alternative-action simulations are separate quantities. The low replay agreement is a substantial simulator/data-support warning; counterfactual action outcomes are not established real-world effects.

## Conclusion and evidence boundary

The sample is adequate to run the frozen pipeline and reveal its current bottlenecks, but **not sufficient to support future learned shot-stopping advice**. Half of annotated saves/goals did not link to an alert, only 15 opportunities entered the comparison, and simplified replay agreed with recorded event labels in fewer than half of those. In the scored simulator set, the finite action menu offered no improvement over shot-line. No forecast model was trained, and no held-out Ego–Exo match was accessed.

The next evidence-producing step should be a larger independent set with synchronized ball height and keeper/player 3D trajectories, plus a replay model that is calibrated on factual keeper motion before any counterfactual claim. Until then, a learned-model comparison would risk optimizing against an unsupported simulator rather than goalkeeper outcomes.

## Validation and deliverables

- Focused importer, coordinate, keeper-identity, and prefix-invariance tests: **4 passed**.
- Reused shot-stop benchmark, simulator, and real-geometry tests plus the importer tests: **47 passed**.
- Final end-to-end run: all three games parsed, linked, scored, and written successfully.
- Raw tracking, event-level ledgers, and private per-shot predictions remain local and are excluded from the handover ZIP.

See `handoff.md` for exact commands, outputs, source attribution, and archive contents.
