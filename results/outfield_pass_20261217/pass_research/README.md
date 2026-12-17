# Reproducing the two outfield studies

Read the [findings](report.md) or open the [offline comparison](compare.html). No server, network, media subscription or new dependency was needed. This directory is alongside the earlier experiments. The existing Git checkout and quiz were left unchanged.

## Data and controls

Use the existing local Windows research workspace with the six fitting, three development and seven replay games in their archived locations. The model scripts depend on the frozen movement probe, the original player and event loader, the P2 restricted observer, the prior receiver outcome definitions and the original source lock. The curated examples require the archived pair and quiz files. Source hashes and match roles are checked. The original sealed games and previous single external match remain excluded.

[protocol.json](protocol.json) fixes the primary models, controls, comparisons and decision criteria. The primary results are in [metrics.json](metrics.json). The archived HGB model and its temperature are unchanged. All new boosted models use 100 iterations, maximum depth 3, 40 rows per leaf, L2 penalty 3, learning rate 0.05, seed 20261216 and no early stopping. New execution models use logistic calibration of held-out raw scores, leaving one fitting game out at a time. The value regressors train separately on known outcomes. Labels, high-pass flags and future geometry are absent from scoring inputs.

The cache and prediction files, weights, score receipts and worked examples stay in the ignored private directory. Keep these local. The table lists public scripts. The distance audit used local quiz identifiers and is provided as an aggregate only.

| Entry point | Purpose |
|---|---|
| dataset.py | Verify authorized match IDs, archived inputs and dependencies. Materialize causal features separately from grades. |
| models.py | Fit both experiments on fitting games and write private prediction arrays. |
| study.py | Compute the primary tables in metrics.json, using inference.py and policy.py. |
| flight_audit.py | Compare release-based scenarios with linked, detected completions on fit and development. |
| timing_sensitivity.py | Estimate a distance-based reception clock on fit, then evaluate on development. |
| checks.py | Confirm parity against historical scores. Compare policies head-to-head, audit delivery flags and test equal alert counts. |
| horizon_check.py | Regrade the locked policies under two timing assumptions on common support. |
| example_check.py | Check the original 165, 59 and five examples under both timing and length settings. |
| compare.py | Convert the paired horizon tables to a standalone aggregate HTML file. |
| verify.py | Refit in memory and verify all saved predictions, per-game results and group statistics. |

The last timing, direct-policy and example stability checks are exploratory. They do not alter the locked study, fit, weights or choices. In metrics.json, “frozen” means the old probe applied to the new restricted inputs. “historical” retains the original observer. “paired” uses supported release attempts. “early_common” and “early” use the same targets at release and 0.2 s earlier. The by-game phase 2 “top” entries use only gradeable events. “before_censoring” ranks all supported attempts first. All aggregate policy rates are proportions except fields ending in “pp”, which are percentage points.

## Run from the parent workspace

The recorded environment used Python 3.14.8, NumPy 2.5.4 and scikit-learn 1.9.1. To check the completed work without replacing saved models, run the following PowerShell commands.

```powershell
$studyPython = '.\football_tactical_llm_starter_v2\.venv\Scripts\python.exe'
& $studyPython -B -m unittest discover -s pass_research -p 'test_*.py'
& $studyPython -B pass_research/verify.py
```

To rebuild derived data and reports, run the commands below in order. These write only study outputs. Input caches are reused when receipts match. The final command checks all eight chart views in a temporary headless Chrome profile on Windows.

```powershell
& $studyPython -B pass_research/dataset.py fit development replay --workers 3
& $studyPython -B pass_research/models.py
& $studyPython -B pass_research/study.py
& $studyPython -B pass_research/flight_audit.py
& $studyPython -B pass_research/timing_sensitivity.py
& $studyPython -B pass_research/checks.py
& $studyPython -B pass_research/horizon_check.py
& $studyPython -B pass_research/example_check.py
& $studyPython -B pass_research/compare.py
& $studyPython -B pass_research/check_view.py
```

Keep the protocol and hashed inputs unchanged to reproduce this run. The written report interprets the results from 16 December. An independent replication should preserve these results and record its own match IDs, protocol and outcomes separately.
