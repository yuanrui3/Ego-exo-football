# Scientific report: self-supervised lane occupancy

## Question and interpretation

Can a causal six-second player-observation history learn defender occupancy along hypothetical pass lanes, beyond future-position forecasting and simple kinematics? The target is geometric only: whether an opponent is within 1.5 m of a lane segment during a hypothetical pass. It is not a pass-intent, outcome, receiver-quality, or tactical label.

## Prior evidence

The prior DFL factual source-pass transfer run had 914 exploratory external events, including 109 incomplete-pass annotations. Its baseline AP was 0.2139, the physics arm 0.2264, and SSL seed AP ranged 0.2039–0.2165; all six paired match-seed intervals crossed zero. The earlier synthetic lane reachability work used SoccerTrack rather than this DFL cohort, and a separate mirror-pair study was inconclusive. These results motivated explicit kinematic controls and are context, not pooled evidence.

## Design and leakage controls

- Source: existing checksum-verified DFL/IDSSE tracking; 25 Hz source, 5 Hz observations.
- Roles remained fixed: fit M01/M03/M05/M07; development M02; exploratory external M04/M06. Both external matches were previously studied and are not independent confirmatory evidence.
- The launch point is forecast from the current observed self position and causal velocity. No post-query tracking enters model inputs. Future tracking is used only to construct training/evaluation geometry targets and position residual targets.
- The matched primary arms use the same GRU, fit rows, seeds, update budget, and frozen downstream probe: position-residual SSL alone versus position-residual plus lane-occupancy SSL. Probe fitting uses fit data; all temperatures for the probes, geometric controls, and direct lane heads are selected on development M02 only and then frozen.
- No tracking identity is passed to the encoder. Identity is used only for target joins and held diagnostics.

## Primary clean-condition results

| Match | Recipe | AP (mean over seeds) | Brier | NLL | Valid segments | Positive segments |
|---|---|---:|---:|---:|---:|---:|
| M04 | primary_position_only | 0.177 | 0.079 | 0.283 | 1513352 | 137441 |
| M04 | primary_position_plus_lane | 0.354 | 0.071 | 0.248 | 1513352 | 137441 |
| M06 | primary_position_only | 0.217 | 0.100 | 0.341 | 1194879 | 140934 |
| M06 | primary_position_plus_lane | 0.408 | 0.088 | 0.302 | 1194879 | 140934 |

Average precision is unconditional over all valid lane-segment rows. Per-match and per-seed contrasts, calibration and paired 60-second temporal-block intervals are in `all_results_summary.json`; row-level private predictions are excluded from the shareable archive.

| Match | Seed | Lane-SSL minus position-only AP | 95% block-bootstrap lower | 95% block-bootstrap upper |
|---|---:|---:|---:|---:|
| M04 | 11 | 0.156 | 0.142 | 0.171 |
| M04 | 29 | 0.198 | 0.177 | 0.220 |
| M04 | 47 | 0.176 | 0.156 | 0.194 |
| M06 | 11 | 0.171 | 0.155 | 0.185 |
| M06 | 29 | 0.209 | 0.195 | 0.222 |
| M06 | 47 | 0.191 | 0.174 | 0.207 |

## Missing-observation and delivery stress

| Match | Condition | Prevalence | Lane-SSL probe AP (mean over seeds) | Constant-velocity AP | Valid segments |
|---|---|---:|---:|---:|---:|
| M04 | short_burst | 0.091 | 0.350 | 0.454 | 1513352 |
| M04 | long_reacquisition | 0.091 | 0.346 | 0.440 | 1513352 |
| M04 | delayed_delivery | 0.091 | 0.236 | 0.355 | 1513352 |
| M06 | short_burst | 0.118 | 0.405 | 0.512 | 1194879 |
| M06 | long_reacquisition | 0.118 | 0.395 | 0.494 | 1194879 |
| M06 | delayed_delivery | 0.118 | 0.277 | 0.421 | 1194879 |

The same model recipes and evaluation row sets are used within each condition. Coverage and censored-target counts are reported alongside scores. Synthetic short gaps, long reacquisition intervals, and delayed packet delivery are stress tests, not claims about natural sensor failure distributions.

## Extension, falsification and gated diagnostic

- Extension: two- versus six-second histories with identical lane objective, match roles, seeds, and probe; see the per-seed rows in the result summary.
- Falsification: lane occupancy targets were shuffled within each fit match and lane/segment while preserving validity and prevalence. This breaks history-target correspondence while retaining marginal target structure.
- Early-ball-prefix diagnostic: **BLOCKED_TIMING_SUPPORT**. The predeclared M02 p90 alignment-support gate is `For a 0.8-second early-flight interpretation, development p90 absolute alignment offset must be <=0.4 seconds.`; observed p90 offset is 1.514 s. No early-flight result is claimed because the timing support fails.

## Pilot and resources

The causal-input pilot completed a full fit-to-development path over 480 fit and 240 development windows. It had 8118 valid lane-segment rows at pilot scale and observed 2 CPU threads with CUDA unavailable. The full cohort manifest lists 182905 fit windows across the generated fit profiles and 93442 development windows across the generated development profiles. Training receipts contain 10 frozen model recipes.

Device: CPU only; CUDA disabled. Threads: 2. Priority: BelowNormal. GPU use: none. Wall time from first inspection: 6.88 hours. Pilot-end host CPU: 19.2%; available memory: 32.69 GB. Fixed deadline: 2026-11-22T15:50:48.5580515Z; new compute cutoff: 2026-11-22T15:05:48.5580515Z. Final mission status: RESULTS_READY.

## Limitations

The external matches were previously studied and are exploratory. Each hypothetical lane family is synthetic; geometric occupancy is not evidence that a player intended, attempted, or could execute a pass. The 1.5 m target, range/view, launch delay, lane family and observation-gap schedules are protocol choices. Unobserved defenders and censored future tracking reduce target coverage; report denominators rather than interpreting only positive-scene ranking. The early-flight event comparison is blocked by development alignment uncertainty.
