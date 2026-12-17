# Baseline lock, 14 December 2026

The frozen A-League conditional lane scorers and their match assignments can be reproduced from the local archive. The December 3 published aggregates, the December 8 restored probe bundle and the December 10 raw-margin gate agree. The approved unit for the next experiments is a development match. No fitting or model selection was performed here.

## Evidence and reproduction

The verification program read six published JSON artifacts from Git object `23176a1626399934769db68029c2f87430c6ac73` and matched them by parsed contents to the local December 3 archive. It hashed 138 inputs, including 12 raw event files, 12 raw tracking files, 12 fit/development/test dense tracking caches, 12 movement feature shards, 12 full-fit neural checkpoints, two body-pose archives, and raw tracking and scored menus from the seven other games. The saved inventory distinguishes the current file hashes from the historical hash checks in the program. Existing caches and models were read only. Output contains aggregate metrics, source hashes with local checkout details omitted.

| Role | Match IDs | Attempted / incomplete passes |
|---|---|---|
| Fit | 1874553, 1886347, 1899585, 1925299, 1927964, 1959846 | 5,130 / 729 |
| Development | 1986691, 1996436, 2006229 | 2,278 / 366 |
| December 3 sealed evaluation | 1996435, 2016236, 2017461 | 2,342 / 443 |
| Seven subsequently evaluated games | 1953632, 2007448, 2007721, 2010085, 2011166, 2013725, 2015213 | 5,392 retained releases |
| Additional previously evaluated game | 2006363 | Separate fixture |

The December 3 protocol closes DFL M04/M06 and SoccerTrack 118577/128058/117092/118578. The older six-match mirror-pair experiment used its own six allowed SoccerTrack IDs and reported an inconclusive primary effect of +0.82 pp on 12,021 discordant synthetic pairs. The older receiver benchmark also has its own source and split, including next-action pseudo-labels. None of those matches or labels are imported into the A-League comparison. The seven other A-League matches and separate fixture have already informed analyses and quiz wording. [Mirror-pair result](https://github.com/yuanrui3/Ego-exo-football/blob/23176a1626399934769db68029c2f87430c6ac73/results/outfield_ssl_202611/pass_lane_pair_choice_scientific_report.md)

| Frozen movement-heading replay | Physics HGB | Physics plus relational SSL |
|---|---:|---:|
| Development incompletion AP | 0.480712 | 0.502226 |
| Historical sealed incompletion AP | 0.526127 | 0.527977 |
| Sealed game 1996435, geometric open choice | 229/318 | 235/318 |
| Sealed game 2016236 | 207/272 | 207/272 |
| Sealed game 2017461 | 146/214 | 143/214 |
| Pooled open choice | 582/804 (72.39%) | 585/804 (72.76%) |

The archived paired 60-second block interval for the pooled +0.37 pp lane difference runs from −1.49 to +2.24 pp. The incompletion AP gain was +0.18 pp with interval −1.89 to +2.20 pp. These intervals describe the archived games. The median of 1,622 eligible development margins was 0.47465288696018776 m. Recounting the seven-game per-release export at that cutoff gives 1,971/3,948 recommendations, 36.55% of all 5,392 releases, and 567/1,971 geometrically blocked lanes.

## Leakage and observability audit

| Component | What the source permits |
|---|---|
| Event alignment and labels | The parser anchors a recorded possession ending in a pass at provider `frame_end`, and keeps successful/unsuccessful passes with mapped, tracked passer and intended teammate. First-frame stoppages, an intended player and a release annotation are retrospective context. No local reannotation established the physical kick frame. Offside/other outcomes are excluded. Use “retained pass releases” for this population. |
| Features and identities | Local code slices the period prefix to the cutoff, computes backward velocities of visible entities, caps speed at 11.5 m/s, and rotates using period side metadata. The source parser fills a missing ball height with zero when XY exists. It never locally smooths gaps across a future frame. Offline vendor identities, team membership, positions and possible reconstruction time dependencies remain assumptions. |
| FOV and memory | The implemented movement observer uses 120°, 50 m, a 0.5 s backward motion window and up to 15 s of visible sightings. Recent sequence states cover ~6 s. These details supersede the old 45 m study and the December protocol's less precise “current period” memory description. Visibility simulation assumes identity and knows whether each provider track falls inside the cone. A geometric cone models potential visibility. |
| Hidden provider inputs | The historical cone accepts estimated opponent coordinates even when broadcast detection is false. On 2,278 development releases, 1,911/8,305 in-cone opponent sightings used a provider-undetected location, spanning 950 releases. The frozen ball position and stationary-heading fallback use finite ball coordinates regardless of the player's cone. Of 2,278 finite release ball locations, 49 were provider-undetected and 595 fell outside the modeled cone. Head-pose calibration is available in just one fit and one historical evaluation fixture. |
| Candidate construction | Legacy receiver risk is conditional on querying an intended receiver. The historical simultaneous options came from provider-at-release annotations and required finite release tracking; the 804-group benchmark additionally required known options, future gradeability, and both open and blocked lanes. Thus its population depends on later information even though its scores use prefix features. The raw-margin replay split menu selection from grading and included uniformly open/blocked menus, still conditional on provider options. |
| Evaluation | Full tracking at +0.8 s measures distance to a segment between the release origin and the option's later location. The blocked threshold is ≤1.8 m. Hidden-threat strata, physical reach studies, future SSL targets and oracle features belong in labeled evaluator/supervision paths. Hypothetical pass completion has no factual label. |
| Fit and selection | Six fit games supplied gradient updates. Three development games selected hyperparameters, temperatures and full-fit encoder epochs. The fold encoder in the learned stack excluded its held fit match from gradients but used that same fit match's SSL target loss for epoch selection. This limits strict independence of those cross-fitted features. The physics comparator has no upstream neural checkpoint. Evaluation games were not used for this selection. |

Primary implementation evidence is in the December 3 archive's `src/skillcorner_io.py` (`load_pass_events`), `src/visibility_and_pose.py` (`build_causal_memory_snapshot`), `src/downstream_pipeline.py` (`extract_pass_rows_for_match`), `src/coordinator.py` (cross-fit loop), and `src/ssl_models.py` (`train_ssl_model`). The December 8 `freeze.json` fingerprints the restored probe bundle and original source. The December 10 `raw_margin_external/extract.py` documents the other menu rule. Their paths and digests are in the inventory.

## Commands

Run from the common workspace containing the archived studies. The first command rechecks the saved hash inventory while rerunning both downstream probes and the geometric count. The second executes the four existing synthetic tests, including future-prefix and hidden-track invariance. Both passed locally.

```powershell
.\football_tactical_llm_starter_v2\.venv\Scripts\python.exe -B research_20261214\p0\verify.py --check-lock research_20261214\p0\baseline_lock.json
Push-Location ego_pose_pass_ssl_20261203T051528Z
..\football_tactical_llm_starter_v2\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider tests/test_pose_pass_ssl.py
Pop-Location
```

The original study recorded CPU execution with two PyTorch threads, model seeds 11/29/47, probe seed 20261203, and 7 h 19 m 53 s between mission-state creation and last update. This audit used an Intel Core i9-11900K, 16 logical CPUs, Python 3.14.8, NumPy 2.5.4 and scikit-learn 1.9.1. Audit wall time is in `baseline_lock.json`. No old study files or Git branches were changed.
