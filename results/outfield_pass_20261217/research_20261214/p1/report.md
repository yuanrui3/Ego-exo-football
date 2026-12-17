# P1. How timestamp changes affect the frozen models

The SoccerTrack receiver ranker gained four percentage points in top-1 agreement when it saw 400 ms more pre-kick history. A-League lane choices were less sensitive on average, although a 400 ms earlier cutoff changed the recommended player in 13.5% of comparable menus. Both studies use development data.

## A-League lane ranking and factual outcomes

The three December 3 development games supplied 2,278 labeled pass releases. The common comparison covered 2,268 factual passes (363 incomplete), 1,587 fully graded simultaneous menus and 724 menus containing both an open and a blocked lane. A lane counted as open if its realized clearance at release +0.8 s exceeded 1.8 m. The fixed probe used its archived calibrated probability of pass incompletion to order lanes. A separate physics rule picked the largest projected 0.8 s clearance. All percentages describing lane blockage refer to that geometric definition.

| Latest observed frame | Frozen probe chose open, mixed menus | Clearance rule chose open, mixed menus | Changed pick, all common menus | Issued under frozen margin | Issued lane blocked | Factual incompletion AP | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| Release | 74.45% | 78.04% | — | 791/1,587 | 238/791 (30.1%) | .4778 | .1029 |
| 100 ms earlier | 76.38% | 79.42% | 5.73% | 824/1,587 | 239/824 (29.0%) | .4724 | .1036 |
| 200 ms earlier | 75.00% | 77.35% | 9.33% | 819/1,587 | 248/819 (30.3%) | .4761 | .1036 |
| 400 ms earlier | 73.20% | 77.07% | 13.48% | 838/1,587 | 269/838 (32.1%) | .4698 | .1052 |

At −400 ms, the probe's open-pick rate decreased in two games and tied in one. Giving each game equal weight gave −1.32 points (descriptive paired match-bootstrap 95% interval −2.54 to −0.22). The factual Brier score worsened across all three games, by .00227 on average (.00168 to .00296). Three games allow only 27 equally likely with-replacement match bootstrap draws. At −100 ms the probe chose an open lane more often in each game. This exploratory timing sweep supplies no independently selected alternative cutoff.

The experiment reused the frozen `cv_physics_hgb` probe, its temperature, the 0.47465288696018776 m margin and original movement-based 120° synthetic view. Each feature snapshot used positions, last sightings, velocities and ball observations through the queried frame. Provider reconstruction may itself use offline information. The provider's release-time list of simultaneous passing options is supplied evaluator context, including at earlier frames. The scorer received a candidate only if the observer had a causal sighting. Outcomes, original release origin, +0.8 s grades and candidate IDs were fixed. A changed or unobservable candidate was handled as loss of support for the original menu. Release had 1,622 eligible menus. At −400 ms, 1,605 qualified under the native visibility rule and 1,588 retained their full release menu. Intersecting availability and grading across offsets left the 1,587 above. The probe's original factual probabilities and lane choices reproduced at release.

The 10 Hz source cannot distinguish every nominal offset. Flooring to the latest admissible frame made −40 ms equal to −100 ms. A positive offset at release was capped at release for each of +40, +100, +200 and +400 ms. Its realized shift is zero. The separate pre-kick experiment below has room to move in both directions. [Full per-match metrics, calibration, support and paired intervals](lane_metrics.json)

## SoccerTrack receiver ranking

Development game 132877 supplied 1,076 pass opportunities and 788 high-confidence next-event receiver proxies. Across every offset the same 782 opportunities qualified and retained the same candidate identities. This uses the historical source-identity mapping and a known roster, conditional on the annotated passer and pass event. Receiver agreement measures which next actor the original proxy assigned to the pass.

| Requested shift about 800 ms before kick | Frozen top-1 | MRR | NLL | Multiclass Brier | Nearest remembered teammate top-1 |
|---|---:|---:|---:|---:|---:|
| −400 ms | 34.83% | .5627 | 1.7613 | .7810 | 25.6% |
| −200 ms | 35.93% | .5713 | 1.7202 | .7664 | 26.5% |
| −100 ms | 36.70% | .5786 | 1.7087 | .7636 | 26.6% |
| −40 ms | 37.00% | .5827 | 1.6870 | .7579 | 26.3% |
| 0 ms | 37.89% | .5903 | 1.6714 | .7508 | 26.6% |
| +40 ms | 38.28% | .5931 | 1.6606 | .7462 | 26.9% |
| +100 ms | 38.19% | .5939 | 1.6464 | .7420 | 27.4% |
| +200 ms | 39.90% | .6078 | 1.6050 | .7295 | 27.1% |
| +400 ms | 41.86% | .6271 | 1.5561 | .7129 | 27.9% |

Top-1 changed by −3.07 points at −400 ms (within-game paired 95% interval −5.56 to −0.63) and +3.96 at +400 ms (+1.17 to +6.99). The intervals resample 60-second blocks within each half, average the three frozen seeds per event, and describe variation inside this match. Between-match uncertainty requires additional allowed development matches under this receiver protocol.

At each offset we recomputed the frozen six-second synthetic movement view, including its fixed heading fallback, and checked native rosters against the original tokens. Only positions tagged observed in the current identity segment entered the view. Receiver identity and next-event information were excluded from features. The rankers used the existing six-match fit, development-selected checkpoints for seeds 42, 137 and 901, and their original normalization. The nearest-teammate comparator used only visible or remembered positions, with unseen teammates ranked last. The historical feature grid is 5 Hz on a 25 Hz source. At −40 ms, 163 events moved one 200 ms sample earlier and 619 stayed put. At +40 ms, 152 moved one sample later and 630 stayed put. ±200 and ±400 ms moved every event by exactly the requested shift.

All frames fell at least 400 ms before the annotated kick. Positive shifts use information arriving after the nominal 800 ms pre-kick anchor and describe an offline diagnostic at later pre-kick decisions. Original zero-shift features, original zero-shift NLL and the previously reported +400 ms NLL all reproduced. The additional scored offsets, fixed-menu checks, calibration and nearest-teammate control extend the earlier NLL-only comparison. PFF's separately archived 200 ms sensitivity on Senegal–Netherlands tests a different model transfer question. [Per-seed scores, grid counts and paired intervals](receiver_metrics.json)

## ELASTIC timing audit

The authors publish three separately identified DFL games. The project's frozen manifest assigns J03WMX to M07 (fit), J03WPY to M02 (development) and J03WN1 to M06 (closed after earlier evaluation). We opened only the first two games' benchmark input and reference tables. Their original tracking, metadata and event XML were already present and passed archived checksum checks. None of the three is a new independent confirmation fixture. [ELASTIC source and benchmark description](https://github.com/hyunsungkim-ds/elastic/tree/682bc99a5e15819f28c202d5ad7a8ee9d8655003) · [DFL source dataset](https://doi.org/10.6084/m9.figshare.28196177.v1)

| DFL split | Benchmark pass rows | Exact original event IDs matched | Original time minus audited time, median | Median absolute offset | Within 400 ms |
|---|---:|---:|---:|---:|---:|
| M07, fit | 868 | 858 | +282 ms | 597 ms | 316/858 (36.8%) |
| M02, development | 789 | 753 | −557 ms | 1,096 ms | 131/753 (17.4%) |

Each matched pass paired the provider's original event UTC with the UTC of the re-annotated contact frame in its own tracking half. The benchmark authors aggregate three annotators and publish the two tables with shared event indices. We checked that period, player and action type agreed at every index, then required an exact UTC, actor and pass-type join to a unique original XML EventId. This also excludes inserted or altered records without an exact original correspondence. Ten M07 and 36 M02 benchmark pass rows failed that join. The table covers the benchmark's plain pass action type. Crosses, set pieces and reception timestamps were outside this measurement. Tracking is sampled every 40 ms. Millisecond offsets arise because the original event UTCs have finer clock representation. [Pinned benchmark construction](https://github.com/hyunsungkim-ds/elastic/blob/682bc99a5e15819f28c202d5ad7a8ee9d8655003/experiments/benchmark.py) · [Measured offsets and file digests](elastic_metrics.json)

**Decision.** Independently audit timing on A-League development footage before using any correction in the quiz. The DFL disagreement exceeds the tested 400 ms range for many passes and its signed median changes direction between games. A single constant correction lacks support. The A-League loader joins a provider possession's `frame_end` to the position cache. This verifies indexing within that feed. The same provider's ball-motion and control tags can flag questionable timing but do not supply independent physical-contact labels. The PFF Senegal–Netherlands dossier similarly verifies an event-marker join; for that game it previously found the marker may follow contact. No event timestamps, quiz rules or cohorts were replaced. ELASTIC uses the sequence of trajectories and events for retrospective alignment. Corrected times would belong in a separately versioned evaluation-label study. [A-League loader](../../../../src/pose_pass_ssl/skillcorner_io.py) · [PFF timing audit](../../pff_match_check_3812/frozen_match_report.md) · [Kim et al.](https://arxiv.org/abs/2608.30227)

This local audit used four per-match benchmark event tables (about 133 KB), downloaded to a temporary directory. The ELASTIC source is MPL-2.0. Its benchmark events adapt Bassek et al.'s Sportec data and are CC BY 4.0. The table above is an aggregate analysis of those published annotations. The synchronizer itself was not run. [Benchmark attribution and licensing](https://github.com/hyunsungkim-ds/elastic/tree/682bc99a5e15819f28c202d5ad7a8ee9d8655003#license-and-attribution)

## Reproduce

Run from the outer workspace. The scripts verify the historical input contracts before scoring and write aggregate metrics here. The A-League run took 32 seconds and the SoccerTrack run 25 seconds, running concurrently on CPU. Neither refits a model. The original development match IDs, checkpoint hashes and actual runtime appear in each metrics file.

```powershell
.\football_tactical_llm_starter_v2\.venv\Scripts\python.exe -B research_20261214\p1\lane_replay.py
.\football_tactical_llm_starter_v2\.venv\Scripts\python.exe -B research_20261214\p1\receiver_replay.py
$elasticCache = Join-Path ([System.IO.Path]::GetTempPath()) 'ego_elastic_682bc99a'
.\football_tactical_llm_starter_v2\.venv\Scripts\python.exe -B research_20261214\p1\elastic_audit.py $elasticCache --fetch
.\football_tactical_llm_starter_v2\.venv\Scripts\python.exe -B research_20261214\p1\verify.py
```
