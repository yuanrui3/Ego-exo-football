# Factual pass-transfer study

## Question and scope

Can a compact, fit-match-only self-supervised forecast of defender positions improve prediction of a released incomplete-pass annotation on two locked external matches?
The endpoint is the source annotation (`unsuccessful` versus `successfullyCompleted`) for flat, open-play passes. It is not a measure of latent pass quality, goalkeeper/action quality, or counterfactual value.

The source is the public DFL/IDSSE release (DOI `10.6084/m9.figshare.28196177.v1`, CC BY 4.0).
The four fit matches, one development match, and two external matches were assigned before held event outcomes were inspected. The one disclosed pre-lock metadata exposure was confined to a fit match.

## Protocol

- Causal anchor: 0.8 seconds before the development-selected tracking release time.
- Self-supervised input: 6.0-second causal history at 5 Hz.
- A single-layer GRU predicts residual defender positions at +0.4 s and +0.8 s over constant velocity; pretraining uses fit tracking only and no pass outcome labels.
- Outcome probes are identical-capacity HistGradientBoosting classifiers: current geometry/motion, current plus physics forecasts, current plus frozen SSL forecasts, and within-match-permuted SSL forecasts.
- Event/track IDs are used only for alignment, never as model inputs. No post-anchor tracking enters inference.
- Development alignment control gate: false-actor rate <= 10%, coverage >= 90%.

## Development-only alignment audit

On 603 development flat/open-play passes, true-actor acceptance was 89.6%; active same-team wrong-actor acceptance was 9.5% at 100% control coverage.
The frozen rule aligned 540 events; its event-time offset median/p90 was 0.386/1.514 s. This remains a heuristic event anchor, not exact physical release truth.

## Data and execution

- Fit: 1813 eligible causal rows, 185 incomplete annotations (10.2%); 12703 self-supervised tracking windows.
- Development: 536 eligible causal rows, 38 incomplete annotations (7.1%).
- External M06: 327 eligible rows, 44 incomplete annotations (13.5%).
- External M04: 587 eligible rows, 65 incomplete annotations (11.1%).
- Training device: CPU; 2 PyTorch threads; CUDA available: False.
- Pipeline wall time: 480.1 s (excludes acquisition and the preflight pilot).

## Pooled external results by seed

| Seed | Arm | n | Incomplete | Prevalence | AP | Brier | Log loss | Precision | Recall |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | baseline | 914 | 109 | 0.119 | 0.214 | 0.103 | 0.345 | 0.202 | 0.624 |
| 11 | physics | 914 | 109 | 0.119 | 0.226 | 0.101 | 0.343 | 0.208 | 0.688 |
| 11 | ssl | 914 | 109 | 0.119 | 0.215 | 0.103 | 0.344 | 0.211 | 0.486 |
| 11 | ssl_permuted | 914 | 109 | 0.119 | 0.212 | 0.103 | 0.350 | 0.192 | 0.642 |
| 29 | baseline | 914 | 109 | 0.119 | 0.214 | 0.103 | 0.345 | 0.202 | 0.624 |
| 29 | physics | 914 | 109 | 0.119 | 0.226 | 0.101 | 0.343 | 0.208 | 0.688 |
| 29 | ssl | 914 | 109 | 0.119 | 0.204 | 0.104 | 0.351 | 0.208 | 0.734 |
| 29 | ssl_permuted | 914 | 109 | 0.119 | 0.214 | 0.103 | 0.352 | 0.195 | 0.789 |
| 47 | baseline | 914 | 109 | 0.119 | 0.214 | 0.103 | 0.345 | 0.202 | 0.624 |
| 47 | physics | 914 | 109 | 0.119 | 0.226 | 0.101 | 0.343 | 0.208 | 0.688 |
| 47 | ssl | 914 | 109 | 0.119 | 0.217 | 0.103 | 0.347 | 0.220 | 0.596 |
| 47 | ssl_permuted | 914 | 109 | 0.119 | 0.205 | 0.103 | 0.348 | 0.233 | 0.477 |

The no-skill AP reference is the pooled positive prevalence shown above. Positive-only ranking or a pooled gain is not treated as sufficient evidence; per-match outcomes and calibration metrics are retained.

## Per-match and seed results

### M06

| Seed | Arm | AP | Brier | Log loss | Calibration intercept | Calibration slope |
|---:|---|---:|---:|---:|---:|---:|
| 11 | baseline | 0.231 | 0.116 | 0.385 | -0.371 | 0.594 |
| 11 | physics | 0.237 | 0.115 | 0.386 | -0.259 | 0.620 |
| 11 | ssl | 0.244 | 0.115 | 0.377 | -0.087 | 0.695 |
| 11 | ssl_permuted | 0.209 | 0.119 | 0.395 | -0.489 | 0.541 |
| 29 | baseline | 0.231 | 0.116 | 0.385 | -0.371 | 0.594 |
| 29 | physics | 0.237 | 0.115 | 0.386 | -0.259 | 0.620 |
| 29 | ssl | 0.230 | 0.117 | 0.394 | -0.416 | 0.556 |
| 29 | ssl_permuted | 0.215 | 0.117 | 0.396 | -0.502 | 0.534 |
| 47 | baseline | 0.231 | 0.116 | 0.385 | -0.371 | 0.594 |
| 47 | physics | 0.237 | 0.115 | 0.386 | -0.259 | 0.620 |
| 47 | ssl | 0.237 | 0.115 | 0.387 | -0.198 | 0.645 |
| 47 | ssl_permuted | 0.210 | 0.118 | 0.397 | -0.467 | 0.547 |

### M04

| Seed | Arm | AP | Brier | Log loss | Calibration intercept | Calibration slope |
|---:|---|---:|---:|---:|---:|---:|
| 11 | baseline | 0.211 | 0.095 | 0.322 | -0.302 | 0.704 |
| 11 | physics | 0.238 | 0.094 | 0.319 | -0.186 | 0.742 |
| 11 | ssl | 0.207 | 0.096 | 0.325 | -0.237 | 0.705 |
| 11 | ssl_permuted | 0.229 | 0.095 | 0.326 | -0.285 | 0.697 |
| 29 | baseline | 0.211 | 0.095 | 0.322 | -0.302 | 0.704 |
| 29 | physics | 0.238 | 0.094 | 0.319 | -0.186 | 0.742 |
| 29 | ssl | 0.198 | 0.097 | 0.327 | -0.282 | 0.690 |
| 29 | ssl_permuted | 0.221 | 0.096 | 0.328 | -0.365 | 0.666 |
| 47 | baseline | 0.211 | 0.095 | 0.322 | -0.302 | 0.704 |
| 47 | physics | 0.238 | 0.094 | 0.319 | -0.186 | 0.742 |
| 47 | ssl | 0.215 | 0.096 | 0.325 | -0.312 | 0.689 |
| 47 | ssl_permuted | 0.210 | 0.095 | 0.321 | -0.155 | 0.759 |

## Paired temporal-block uncertainty

The intervals below are paired 60-second temporal-block bootstrap intervals within each external match (2,000 replicates per seed). They are not independent-event intervals.

| Match | Seed | Contrast | AP difference | 95% block interval |
|---|---:|---|---:|---:|
| M06 | 11 | SSL - baseline | 0.012 | [-0.029, 0.047] |
| M06 | 29 | SSL - baseline | -0.001 | [-0.048, 0.051] |
| M06 | 47 | SSL - baseline | 0.005 | [-0.039, 0.051] |
| M04 | 11 | SSL - baseline | -0.004 | [-0.048, 0.042] |
| M04 | 29 | SSL - baseline | -0.013 | [-0.063, 0.025] |
| M04 | 47 | SSL - baseline | 0.005 | [-0.045, 0.059] |

## Interpretation

The paired SSL-minus-baseline AP differences were mixed; their mean across cells with supported AP was +0.001.
Use the per-match bootstrap intervals and Brier/log-loss results, not the pooled ranking table alone, to judge incremental utility.
The within-match-permuted SSL arm is a falsification control: it breaks row-level correspondence between predicted defender futures and pass outcomes while retaining the marginal forecast distribution.
Only two external matches were evaluated. Results are exploratory transfer evidence, not a population-wide certification.

## Reproducibility and privacy

- Frozen protocol: [`protocol.lock.json`](./protocol.lock.json).
- Pseudonymous cohort and checksum manifest: [`cohort_manifest.json`](./cohort_manifest.json).
- Per-match metrics and alignment aggregates: [`all_results_summary.json`](./all_results_summary.json).
- Exact source identifiers, raw XML, model weights, checkpoints, and per-event predictions remain local under `private/` and are excluded from the shareable ZIP.
- The archive is checked with `ZipFile.testzip()` and SHA-256; see [`archive_verification.json`](./archive_verification.json).
