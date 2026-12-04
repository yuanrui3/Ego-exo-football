# Scientific Report: 3D Pose-Grounded Ego-Visibility and Self-Supervised Defender-Belief Pass Evaluation

**Overall Verdict:** `RIGOROUS_POSE_GROUNDING_WITH_MIXED_OR_NULL_INCREMENTAL_SSL_OVER_CV`

## 1. Motivation & Roadmap Context

Across prior Ego–Exo Football studies, post-release goalkeeper first-move counterfactuals hit structural and physical walls (zero hindsight headroom across approach, pass-release, and shot-stopping cutoffs, `6/28` fit factual replay agreement, and only `5–15` linkable on-target shots per cohort), while outfield partial-observation studies showed genuine stale-memory signal (`H_pair` `0.7930` vs memoryless `0.6411`) but remained blocked on two fronts:
1. **Unverified Synthetic Visibility:** Movement-heading Field-of-View (`motion_random`) had never been empirically grounded against 3D head and torso orientation in match play.
2. **Asynchronous Event Clocks:** Heuristic pass-release alignment on DFL had a `1.514 s` p90 clock offset (`> 0.4 s` gate) and lacked explicit targeted-receiver IDs on incomplete passes.

This study resolves both bottlenecks using 12 untouched matches from `SkillCorner/opendata` (`commit 4340d274572876239c154c90bc507a9b3250a656`) paired with 25 Hz 29-joint 3D body-pose archives from `SkillCorner/opendata-bodypose` (`1925299` in Fit; `1996435` in Sealed Test), locked chronologically before any development or test inspection.

## 2. Gate 1: Cohort Integrity, 3D Ball-Z Completeness, & Frame-Exact Pass Attrition

- **Fit (6 matches: `1874553, 1886347, 1899585, 1925299, 1927964, 1959846`):** `5130` retained open-play passes (`729` incomplete, `3885` multi-option); `39111` ordinary annotation-blind 6.0 s SSL training windows.
- **Development (3 matches: `1986691, 1996436, 2006229`):** `2278` retained passes (`366` incomplete); `19286` SSL validation windows.
- **Sealed External Test (3 matches: `1996435, 2016236, 2017461`):** `2342` retained passes (`443` incomplete, `1708` multi-option); `18916` ordinary geometric test windows.
- **3D Ball Height & Sync:** `100.0%` finite `ball_z` on live frames across all 12 matches; `>99.4%` pass retention with exact frame synchronization (`0.00 s` event-to-tracking clock offset).

## 3. Gate 2: Empirical 3D Head vs. Torso vs. Movement Visibility Grounding (`3.11M` Pose Observations)

| Metric | Fit `1925299` | Sealed Holdout `1996435` |
|---|---:|---:|
| Resolved 25 Hz 29-joint pose player-frames | 1,538,821 | 1,570,537 |
| 10 Hz on-pitch player-frame pose coverage | 58.8% | 65.9% |
| Head / shoulder joint `p90_mae_cm` median | 7.06 / 5.74 cm | 6.89 / 5.65 cm |
| `|Head - Torso|` median (p10–p90) | 16.51° (3.0°–37.6°) | 16.97° (3.2°–38.1°) |
| `|Head - Movement|` moving (`>=1 m/s`) median (`>60°` scan) | 36.61° (27.9%) | 36.57° (27.1%) |
| `|Head - Movement|` in 2.0 s pre-pass window (`>60°` scan) | 37.85° (32.4%) | 37.77° (32.0%) |
| `|Head - Movement|` high-speed sprinting (`>=4 m/s`, `>60°`) | 30.86° (17.8%) | 31.29° (17.4%) |
| Pass-release FoV Jaccard: Movement vs 3D Head | 0.570 | 0.576 |
| Pass-release FoV Jaccard: 3D Torso vs 3D Head | 0.786 | 0.811 |
| Corridor defender rescued into FoV by 3D head scan | 14.3% (124/869) | 15.9% (135/849) |
| Movement-FoV false-visible corridor defender rate | 7.1% (62/869) | 5.2% (44/849) |

## 4. Direct Self-Supervised Geometric Forecast Quality on Sealed Test

| Horizon | Stratum | n | Last-Seen CV MAE (m) | Position-Only SSL MAE (m) | Relational+Lane SSL MAE (m) |
|---|---|---:|---:|---:|---:|
| `0.4s` | Visible (`age = 0`) | 52,136 | 0.154 | 0.238 | 0.243 |
| `0.4s` | Occluded/Stale (`age > 0`) | 60,403 | 7.937 | 4.007 | 4.065 |
| `1.0s` | Visible (`age = 0`) | 51,631 | 0.696 | 0.649 | 0.656 |
| `1.0s` | Occluded/Stale (`age > 0`) | 59,861 | 9.082 | 4.505 | 4.550 |
| `2.0s` | Visible (`age = 0`) | 50,683 | 2.230 | 1.884 | 1.900 |
| `2.0s` | Occluded/Stale (`age > 0`) | 58,970 | 11.068 | 5.488 | 5.530 |

- Direct ordinary-window `1.5 m` pass-corridor occupancy forecasting (`ssl_relational_lane` without downstream HGB): `+0.4 s` AP `0.814` (prevalence `0.367`, Brier `0.1743`, `n=75,269`); `+1.0 s` AP `0.710` (prevalence `0.368`, Brier `0.2119`).

## 5. Gate 3: Primary Downstream Pass-Incompletion Benchmark (Sealed Test, Out-of-Fold Cross-Fitted Probes)

Sealed Test has `2342` passes across 3 matches (`1416` = `60.5%` in the Hidden-Threat `age > 0` stratum where the closest true corridor defender is outside the passer's current FoV). All downstream `HistGradientBoostingClassifier` probes were fit on 6-fold leave-one-fit-match-out SSL predictions and calibrated on the 3 Development matches before `freeze_manifest.json` was locked.

### 5.1 All Passes vs. Hidden-Threat Stratum (`age > 0`) on Sealed Test

| Arm | All Passes AP | All ROC-AUC | All Brier | All NLL | Hidden-Threat (`age > 0`) AP | Hidden-Threat Brier | Hidden-Threat NLL |
|---|---:|---:|---:|---:|---:|---:|---:|
| `visible_only_hgb` | 0.5060 | 0.8396 | 0.1182 | 0.3658 | 0.4533 | 0.1158 | 0.3597 |
| `last_seen_physics_hgb` | 0.5070 | 0.8345 | 0.1183 | 0.3678 | 0.4622 | 0.1153 | 0.3589 |
| `cv_physics_hgb` | 0.5261 | 0.8431 | 0.1156 | 0.3601 | 0.4744 | 0.1130 | 0.3522 |
| `hybrid_random_hgb` | 0.5226 | 0.8439 | 0.1156 | 0.3599 | 0.4829 | 0.1113 | 0.3467 |
| `hybrid_ssl_shuffled_hgb` | 0.5345 | 0.8424 | 0.1158 | 0.3612 | 0.4794 | 0.1134 | 0.3523 |
| `hybrid_ssl_pos_hgb` | 0.5209 | 0.8445 | 0.1154 | 0.3592 | 0.4761 | 0.1123 | 0.3487 |
| `hybrid_ssl_rel_hgb` | 0.5280 | 0.8418 | 0.1157 | 0.3599 | 0.4819 | 0.1130 | 0.3514 |
| `privileged_full_tracking_diag` *(diag)* | 0.5971 | 0.8695 | 0.1051 | 0.3339 | 0.5838 | 0.0991 | 0.3113 |

### 5.2 Paired 60-Second Temporal-Block Bootstrap Contrasts (Sealed Test, 2,000 Resamples)

| Stratum | Contrast (`A - B`) | ΔAP (95% CI) | ΔBrier (95% CI, neg=better) | ΔNLL (95% CI, neg=better) |
|---|---|---:|---:|---:|
| All Passes | `cv_physics_minus_visible_only` | +0.0202 [-0.0168, +0.0567] | -0.0026 [-0.0074, +0.0024] | -0.0057 [-0.0201, +0.0082] |
| All Passes | `hybrid_ssl_rel_minus_cv_physics` | +0.0018 [-0.0189, +0.0220] | +0.0001 [-0.0019, +0.0021] | -0.0003 [-0.0063, +0.0059] |
| All Passes | `hybrid_ssl_rel_minus_random` | +0.0054 [-0.0153, +0.0270] | +0.0001 [-0.0023, +0.0024] | -0.0001 [-0.0065, +0.0064] |
| All Passes | `hybrid_ssl_rel_minus_shuffled` | -0.0065 [-0.0257, +0.0141] | -0.0001 [-0.0021, +0.0020] | -0.0014 [-0.0075, +0.0049] |
| All Passes | `hybrid_ssl_rel_minus_ssl_pos` | +0.0071 [-0.0147, +0.0261] | +0.0003 [-0.0017, +0.0024] | +0.0006 [-0.0056, +0.0070] |
| All Passes | `last_seen_minus_visible_only` | +0.0010 [-0.0350, +0.0356] | +0.0001 [-0.0046, +0.0050] | +0.0020 [-0.0122, +0.0164] |
| Hidden-Threat (`age > 0`) | `cv_physics_minus_visible_only` | +0.0211 [-0.0331, +0.0764] | -0.0028 [-0.0094, +0.0036] | -0.0075 [-0.0264, +0.0116] |
| Hidden-Threat (`age > 0`) | `hybrid_ssl_rel_minus_cv_physics` | +0.0074 [-0.0232, +0.0375] | +0.0001 [-0.0026, +0.0026] | -0.0008 [-0.0085, +0.0063] |
| Hidden-Threat (`age > 0`) | `hybrid_ssl_rel_minus_shuffled` | +0.0025 [-0.0262, +0.0320] | -0.0004 [-0.0029, +0.0022] | -0.0009 [-0.0085, +0.0063] |
| Hidden-Threat (`age > 0`) | `hybrid_ssl_rel_minus_ssl_pos` | +0.0058 [-0.0230, +0.0379] | +0.0007 [-0.0020, +0.0035] | +0.0027 [-0.0049, +0.0107] |

### 5.3 Per-Match & Per-Seed Stability on Sealed Test

| Match / Seed | `visible_only_hgb` AP | `cv_physics_hgb` AP | `hybrid_ssl_pos_hgb` AP | `hybrid_ssl_shuffled_hgb` AP | `hybrid_ssl_rel_hgb` AP |
|---|---:|---:|---:|---:|---:|
| Match `1996435` | 0.4631 | 0.4284 | 0.4485 | 0.4564 | 0.4545 |
| Match `2016236` | 0.5281 | 0.5642 | 0.5555 | 0.5727 | 0.5555 |
| Match `2017461` | 0.5356 | 0.5881 | 0.5666 | 0.5698 | 0.5876 |
| Seed `11` (pooled test) | — | — | 0.5390 | 0.5167 | 0.5296 |
| Seed `29` (pooled test) | — | — | 0.5266 | 0.5253 | 0.5274 |
| Seed `47` (pooled test) | — | — | 0.5221 | 0.5311 | 0.5311 |

## 6. Secondary Endpoint & Follow-Up Experiments

### 6.1 Simultaneous Multi-Option Safe-Choice Ranking (Sealed Test)
- Discordant multi-option possessions evaluated: `804`.
- Top-1 unblocked selection accuracy: `visible_only_hgb` `0.6281`, `last_seen_physics_hgb` `0.7201`, `cv_physics_hgb` `0.7239`, `hybrid_ssl_pos_hgb` `0.7239`, `hybrid_ssl_rel_hgb` `0.7276`.
- Paired block contrasts: `hybrid_ssl_rel - cv_physics` `+0.0037` [-0.0149, +0.0224]; `cv_physics - visible_only` `+0.0958` [+0.0615, +0.1276].

### 6.2 Follow-Up 1: Pre-Release `-0.4 s` Causal Lead (`t - 4` frames before pass kick)
- Evaluated on `2336` sealed-test passes strictly `0.4 s` before release: `cv_physics_hgb` AP `0.5061` (Brier `0.1182`, NLL `0.3677`) vs `hybrid_ssl_rel_hgb` AP `0.5209` (Brier `0.1174`, NLL `0.3672`); ΔAP `+0.0148` [-0.0054, +0.0340].

### 6.3 Follow-Up 2: Reduced Downstream Supervised Label Budget (`25%` & `50%` Fit Pass Labels)
- **25% Fit Labels (`n=1282`):** `cv_physics_hgb` mean AP `0.5130` vs `hybrid_ssl_rel_hgb` mean AP `0.5028` (mean ΔAP `-0.0102`).
- **50% Fit Labels (`n=2565`):** `cv_physics_hgb` mean AP `0.5235` vs `hybrid_ssl_rel_hgb` mean AP `0.5187` (mean ΔAP `-0.0048`).

### 6.4 Follow-Up 3: Empirical 3D Head-Pose FoV vs. Torso vs. Movement vs. Broadcast Camera FoV on Holdout `1996435`

On sealed holdout `1996435` (`849` passes with resolved causal 3D passer head pose):

| Visibility Mode | Hidden-Threat Rate | `visible_only_hgb` AP (Pose Subset) | `cv_physics_hgb` AP (Pose Subset) | `hybrid_ssl_rel_hgb` AP (Pose Subset) |
|---|---:|---:|---:|---:|
| `head_causal_3d` | 49.0% | 0.4830 | 0.4931 | 0.5004 |
| `torso_causal_3d` | 49.0% | 0.4869 | 0.5029 | 0.5044 |
| `movement_causal` | 59.5% | 0.4462 | 0.4135 | 0.4346 |
| `camera_detected` | 2.9% | 0.5200 | 0.5284 | 0.5200 |

- Under memoryless `visible_only_hgb`, replacing synthetic movement FoV with empirical **3D Head-Pose FoV** changes AP by `+0.0367` [-0.0127, +0.0953] (ΔBrier `-0.0036`).
- Under empirical **3D Head-Pose FoV**, adding causal memory + relational SSL (`hybrid_ssl_rel_hgb - visible_only_hgb`) yields ΔAP `+0.0174` [-0.0545, +0.0877], and over constant-velocity (`hybrid_ssl_rel_hgb - cv_physics_hgb`) yields ΔAP `+0.0073` [-0.0225, +0.0384].

## 7. Limitations & Scientific Boundaries

1. **Broadcast Extrapolation & Identity Noise:** SkillCorner open tracking is derived from broadcast video (~97% player-ID accuracy; off-camera coordinates are model-extrapolated), and 3D pose joints are resolved only for on-camera detected players (~58.8%–65.9% of on-pitch player-frames, though ~95.8%–97.3% of active passers at release are in view).
2. **Head Orientation vs. Ocular Gaze:** The 3D craniofacial vector (`ears -> nose/eyes`) measures head orientation, not eye-in-orbit saccades (~±15–25°); however, it captures ~36.6° median and up to >120° pre-pass head-scanning shifts that movement vectors completely miss.
3. **Observational Outcomes, Not Counterfactual Interventions:** Pass incompletion (`unsuccessful` vs `successful`) reflects observational match execution and receiver skill, not a randomized or causally intervened pass-selection policy.
