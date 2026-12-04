# Supervised player re-association benchmark

## Executive result

This benchmark predicts continuity with the released SoccerTrack v2 `track_id` labels on annotation-blind tracking windows. It is not identity verification, a general re-identification result, or evidence that a link is semantically correct beyond the released labels.

- Primary retrospective match: **118575**, 70,556 eligible positive queries.
- Development-selected logistic pair scorer: C=10.0; three seeds 11, 29, 47.
- Primary mean expected correct-link coverage: 0.44456885310958666.
- Primary nearest-motion coverage: 0.25669680820908214.
- Learned-minus-motion primary coverage difference: 0.18787204490050452.
- Video supervision gate: **BLOCKED**. No new video inference was run.
- Tests: 9/9 passed.

The six match IDs were previously studied and are exploratory project data. Match 118575 is primary only within this frozen run protocol; 118576 is exploratory. Matches 118577 and 128058 remained protected and were not opened. Match 118578 remained excluded.

## Data and alignment

The source is the pinned SoccerTrack v2 v1.2 release, revision `325bd4c57ee8e135ab652f3921d274526ada496b`, under the locally documented CC BY 4.0 terms. The model uses 5 Hz samples of released pitch-coordinate positions with causal history. Pair-ranking rows are oracle-conditioned on the released track continuity used to reconstruct the target's causal pre-gap history; `track_id` is never a model feature or candidate-order key. The closed-loop replay uses labels only after assignment. `player_id` and jersey are not model features.

The selected source set contains 11 match-half assets and 348 frozen disjoint blocks. The data-alignment audit distinguishes valid empty frames, unlabeled frames, missing image rows, invalid coordinates, duplicates, identity reuse, team conflicts, role conflicts, and continuity jumps. Track-wide player identity reuse and player/goalkeeper role conflicts are label-quality exclusions only; row-level team features are never rewritten from future annotations. See `event_alignment.json` and `block_manifest.json`.

## Frozen comparison

Fit matches: 117093, 128057, 132831. Development: 132877. Primary retrospective evaluation: 118575. Exploratory retrospective evaluation: 118576. No model selection or threshold changes were made after held scoring began.

Every eligible positive query uses an observed causal anchor, a 1/2/3-second gap, and a common candidate gate. Candidate membership is not forced to include the true endpoint. A paired no-match row removes the true endpoint from the candidate pool. The threshold is chosen on development data for maximum expected correct-link coverage subject to at most five false links per 100 paired no-match queries. Candidate support and unsupported events are reported separately.

The conditional pair-ranking rows use the released track continuity only to reconstruct the target actor's causal history at the anchor; `track_id` is never an input feature or candidate-order key. The paired ranking score is therefore oracle-conditioned on the pre-gap tracklet, not a fully online detector. The separate closed-loop replay tests chronological assignment. The primary comparison includes constant-velocity nearest-neighbor and regularized logistic pair scoring. Logistic C is selected on development supported-query NLL across seeds 11, 29, and 47. See `frozen_decisions.json`, `development_trials.json`, `held_evaluation.json`, and `primary_comparison.csv` for all per-seed and per-match metrics, paired block intervals, no-match false-link rates, and calibration/coverage details.

## Closed-loop replay

Chronological one-to-one assignment uses the same candidate gate, a three-second expiry, and development-frozen thresholds. Results are evaluated against released `track_id` only after assignment. See `closed_loop_replay.json`; these are released-label continuity metrics, not identity truth.

## Video synchronization gate

The gate reused the previously frozen, annotation-blind detector outputs and compared image-space footpoints over every integer offset from -10 to +10 native frames. It ran synthetic sign, tie, and edge shift-invariance checks. The outcome is **BLOCKED**. The declared criteria were not met; supervised video evaluation remains blocked. This alignment check does not establish synchronized action semantics or support tracking identity claims.

## Reproducibility and limitations

- Pilot: 16.82s for one fit and one development block; measured annotation parsing throughput 12298 annotation rows/s.
- CPU-only execution, CUDA disabled; the GPU budget remained zero.
- One coordinator with a Windows file lock, atomic stage receipts, append-only progress, explicit PID/exit codes, below-normal priority, and at most two least-loaded logical CPUs.
- Split roles are retrospective and not pristine unseen tests; candidate support, coordinate annotation noise, and released-label limitations constrain interpretation.
- Synthetic/prediction caches and identity-level rows are kept local and excluded from the shareable archive.

## Recommended next step

Do not promote this benchmark to real-world identity re-identification or video-supervised training. The next step is a pre-registered independent match with a verified release and synchronization contract, followed by a distinct video-only test only if the clock gate passes.
