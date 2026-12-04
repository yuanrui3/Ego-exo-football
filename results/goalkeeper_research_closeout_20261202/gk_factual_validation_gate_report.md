# Goalkeeper factual-replay and data-availability gate

## Decision

**3D factual data are available locally, but the replay gate fails. Do not resume counterfactual first-move evaluation or train another adviser yet.**

The permitted Ego–Exo matches contain complete tracked ball height and keeper XY, plus provider shot/save/goal labels. The limitation is not missing local 3D data. It is factual simulator performance: the frozen shot-stop simulator exactly matched provider save/goal labels in only **6/28 fit cases (21.4%)** and **1/5 M02 development cases (20.0%)**, against the previously registered 70% replay threshold. The release-time replay also underperformed its simple observed-involvement rule on a different endpoint: fit **0.526 vs 0.560** (116 covered) and M02 **0.462 vs 0.654** (26 covered). These results do not support counterfactual policy claims.

## Open-match data availability

This audit read only the four permitted fit matches and M02 development. It used existing caches and provider annotations; it did not inspect M04/M06 or SoccerTrack.

| Match | Role | Shot events | Provider saves/goals | Primary events with calculated frame | All framed shots in tracking section with verified shooter/team/keeper | Ball-Z coverage | Keeper-XY coverage |
|---|---|---:|---:|---:|---:|---:|---:|
| M01 | Fit | 27 | 11 | 9/11 | 22/27 | 100% | 100% |
| M03 | Fit | 22 | 7 | 7/7 | 21/22 | 100% | 100% |
| M05 | Fit | 27 | 11 | 10/11 | 26/27 | 100% | 100% |
| M07 | Fit | 21 | 7 | 5/7 | 18/21 | 100% | 100% |
| M02 | Development, descriptive | 26 | 6 | 5/6 | 24/26 | 100% | 100% |
| **Total** |  | **123** | **42** | **36/42** | **111/123** | **100%** | **100%** |

All five matches have ball-Z coverage on every tracked frame and 100% XY coverage for the roster-designated keepers. Every one of the 111 shot records with a calculated frame inside a tracking section also had a roster-verifiable shooter and defending-keeper identity. Six of 42 provider save/goal records have no calculated frame. The previous frozen shot detector linked 28 fit and 5 development save/goal records; additional candidates were lost to its causal alert/link criteria, not because ball height or keeper tracks were absent.

The local cohort is technically suitable for *factual* replay tests but it is not fresh independent validation: M01/M03/M05/M07 were the prior fit set and M02 has already been repeatedly used for development. It must not be presented as a new confirmatory cohort.

## Replay evidence

| Endpoint | Split | Frozen simulator | Simple rule/reference | Coverage |
|---|---|---:|---:|---:|
| Provider save/goal class, measured keeper path | Fit | 6/28 exact (21.4%) | — | 28 |
| Provider save/goal class, measured keeper path | M02 development | 1/5 exact (20.0%) | — | 5 |
| First tracking-proximity involvement | Fit | 0.526 agreement | 0.560 time-to-ball | 116 |
| First tracking-proximity involvement | M02 development | 0.462 agreement | 0.654 time-to-ball | 26 |
| Independent Metrica ground-plane replay | Three sample games | 7/15 exact (46.7%) | — | 15 |

The event-class replay is the direct goalkeeper shot outcome check. The first-involvement result is a different proxy endpoint and must not be pooled with it. Metrica is genuinely separate data but supplies only 2D ball tracking; its ground-plane score does not validate the 3D simulator. The small M02 denominator is descriptive, not a stable estimate.

The Metrica replication also found no finite-action hindsight headroom over shot-line (1 adverse result each among 15 linked scenes). The earlier release-time study found 0/100 standard hindsight gain on M02 and only 1/30 decision-sensitive scenes. Taken together, there is neither a validated factual simulator nor demonstrated headroom warranting another forecast-model comparison.

## Roadmap decision

1. **Keep the model and counterfactual tracks paused.** Lower position error has not translated into action value. A frontier-model bakeoff would not repair a simulator that reproduces only about one fifth of provider shot outcomes.
2. **Do not tune on M02 again.** Treat it as exhausted development data. Keep M04/M06 closed under the existing split rules.
3. **Next prerequisite:** obtain a genuinely fresh, independently held 3D cohort with ball height, keeper motion, and provider-linked shot outcomes, or obtain explicit authorization to open a previously closed cohort. Freeze the replay protocol first. Validate ball-flight and keeper-contact predictions against factual trajectories/outcomes before scoring alternative keeper moves.
4. **Only after replay validation passes** should a different decision be considered. Pre-shot set-position is more plausible than another post-release first move, but it first needs an oracle-headroom check on fresh development data. Require the registered minimum of 3 prevented adverse outcomes per 100 with a positive lower bound before training or comparing forecasters.

This audit did not fit or tune any physics or forecasting model, rescore counterfactual actions, or modify any repository/previous run. The generated JSON contains aggregate counts and input/code hashes only; no event-level ledger, raw tracking, weights, or predictions are included.
