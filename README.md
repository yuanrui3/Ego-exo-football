# Football Tactical LLM System

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24448785.svg)](https://doi.org/10.5281/zenodo.24448785)

## Start here: current supported baseline

The supported entry point is the **frozen tracking-based G1 + original v0.5
S4 backbone**. Video perception is a separate **experimental** input path:
the global video-to-pitch validation gate still fails. Overall historical
acceptance remains **PARTIAL**. Neither path recommends the best tactical action.

| Area | Entry point | Scope |
|---|---|---|
| Tracking release | [Baseline guide](results/tracking_backbone_release_baseline.md), [configuration](configs/backbone_release_baseline.json), [model/source manifest](configs/backbone_release_manifest.json) | Supported local tracking/external-metre observations; supplied actor/query times |
| Video prototype | [Same-match evidence](results/overnight_video_player_continuation_handoff_20261028.md), [cross-match evidence](results/video_player_cross_match_20261028_handoff.md) | Video detections, local tracks, experimental positions/attributes and actual G1/S4 calls; not validated pitch observations |
| Completion evidence | [Completion continuation](results/backbone_completion_20261022_handoff.md) | Full-half replay, lazy-window index and unsuccessful matched distillation |
| Perception and tolerance research | [October 30 research update](results/perception_identity_tolerance_20261030.md) | Stable GPU perception, negative identity-learning results, matched association audit and frozen-model sensitivity; no release-default changes |
| Codex takeover & Dec 2026 research | [AGENTS.md](AGENTS.md), [Codex takeover guide](docs/codex_takeover/CODEX_TAKEOVER.md), [3D pose & SSL report](results/pose_pass_ssl_20261203/scientific_report.md), [Goalkeeper closeout](results/goalkeeper_research_closeout_20261202/README.md) | Detailed agent handover, closed goalkeeper arc, and 12-match 3D pose/SSL study |
| Historical experiments | Remaining sections below and `results/` | Separate research protocols, not release defaults |

### Local run and verification

The commands below require the exact **local-only data and weights** listed in
the baseline guide and manifest. They do not download those prerequisites or
establish fresh-machine reproducibility.

```powershell
# Existing virtual environment, or install the baseline/test dependencies:
.\.venv\Scripts\python.exe -m pip install -r requirements-backbone.txt
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
.\.venv\Scripts\python.exe -m src.backbone.release_baseline `
  --output "outputs\release_demo_$stamp"
.\.venv\Scripts\python.exe -m src.backbone.verify_release_baseline `
  --output "outputs\release_verify_$stamp"
```

For optional detector/attribute experiments, use
`requirements-video-player.txt`; review Ultralytics' upstream license before
redistribution or deployment. The older `requirements.txt` remains the broader
LLM research environment. Installing video dependencies does not provide
footage, calibration, or trained weights. The tracked
[video protocol](configs/video_player_cross_match_protocol.json) is an unchanged
snapshot of the original pre-run setup, including its historical deadline and
initial status fields; measured results are in the experiment reports, not
those initial fields. The experimental CLI uses this protocol by default and
retains its original local output location. Always supply a new `--output`
directory for new work.

The fixture-only video regressions can run without the private datasets or
checkpoints (with the video dependencies installed):

```powershell
.\.venv\Scripts\python.exe -m pytest -q `
  tests\test_video_player_cross_match.py `
  tests\test_video_player_cross_match_replay.py `
  tests\test_regional_pitch_mapping.py `
  tests\test_video_player_overnight.py `
  tests\test_video_player_replay.py `
  tests\test_video_pitch_experimental.py
```

Publication verification on October 29, 2026: 99 selected backbone/video tests
passed locally, with one CUDA-only test skipped. The exact staged source copy
imported all 55 backbone modules and passed 22 video fixture tests plus the
pinned-configuration hash check without datasets or model weights. Importing
every historical module also used SciPy and scikit-learn from the broader
research dependencies. A fresh local baseline replay passed all four
mixed-action queries and browser Play/Pause, seeking and annotation-toggle
checks. These checks used installed dependencies, not a clean environment.
Git preserves the canonical configuration's exact bytes across checkouts so
its frozen manifest hash remains valid.

### Repository layout and evidence boundaries

- `src/backbone/`: observation adapters, causal memory, G1/S4 interfaces,
  release commands, and separately named experimental/video utilities.
- `configs/`: source-controlled configurations and model/source manifests;
  configuration paths may point to excluded local prerequisites.
- `tests/`: fixture-based regressions plus integration checks that require local
  checkpoints, caches or annotation indexes. The full release verification is
  a local-artifact check, not a clean-checkout-only test suite.
- `results/`: compact reports; links into `outputs/` identify local-only evidence
  and will not resolve in a source-only GitHub checkout.
- `data/`, `outputs/`, `weights/`: local datasets, annotations, footage,
  generated runs and model weights; excluded from publication.

G1 estimates **do not feed S4**. Visibility is simulated, ball/possession and
unsupported targets remain unknown, and the seven-class S4 model requires
supplied actor/event-query times. Scores are uncalibrated classification scores,
not tactical value. Experimental detector, robust and distilled checkpoints
must not silently replace the frozen defaults. The GNN queue remains paused.

### Latest perception and tolerance findings

The [research update](results/perception_identity_tolerance_20261030.md)
records the GPU numerical safeguards and detector continuation, fixed-actor
versus cohort replay, unsuccessful appearance-learning candidates, and the
subsequent controlled tolerance study. The production tracker was retained:
better same-kit crop retrieval did not translate into better online identity
continuity. Last-valid-feature retention fixed a synthetic edge case but
worsened real development tracking, so it remains experimental.

The frozen G1/original S4 study evaluated all 5,954 indexed queries across
three matches with 31 nonzero single-factor conditions and three seeds.
It reports availability separately from survivor accuracy. Focal continuity
was the next priority; these bounded-prefix, simulated-visibility results
do not certify real-video position accuracy or tactical usefulness.
Compact curves, the locked protocol and measured decision table are in
[the tolerance evidence directory](results/association_tolerance_20261030/).
Data, weights and dense predictions remain local-only. Historical run
deadlines are not reusable authorizations for new training.

## Original event-classification pipeline

This repository contains our football tactical modeling pipeline for turning SoccerTrack event annotations and game-state snapshots into a supervised fine-tuning dataset for a tactical action model.

Pipeline:

`SoccerTrack BAS + GSR -> canonical decision JSONL -> structured text -> match-level SFT split -> baselines -> Qwen3-4B LoRA -> classification metrics`

## System overview

Our system is designed to:

- ingest BAS event annotations and GSR state data from SoccerTrack-v2
- align events to the correct frame using the BAS `frame` field with a ±1-frame tolerance
- create canonical decision records that capture the action, actor context, and player state
- validate data quality before training
- build train/validation datasets across multiple matches
- compare against a majority baseline
- fine-tune a Qwen3-4B model with LoRA adapters
- evaluate the model using task-relevant classification metrics instead of raw language loss

## Action-general backbone roadmap

The project target is a shared, action-agnostic exo-to-ego backbone by **October 31, 2026**, followed by an integrated prototype covering **all major football actions** by **December 31, 2026**. The existing event-classification and PASS-receiver experiments are separate evidence streams; neither defines the complete system or ranks the best action.

The shared backbone should expose player/source observations, causal memory, uncertainty, ball position and possession status (`observed`, `estimated`, or `unknown`), actor/context, provenance, and an action-general output contract. The selected player is not presumed to possess the ball. Action prediction, restart context, and eventual outcome are separate. Event/action annotations may be absent; absence means unknown/unannotated, not a negative or “no action” label.

The v0.4 offline prototype connects a checkpoint-backed S4 seven-class event-conditioned action classifier to the general action-output contract (`football.action-output.0.1`). It reports action type and uncalibrated class scores; target, location/direction, timing, and confidence remain unset unless independently supported. The classifier is not a continuous detector or best-action recommender. Unsupported action branches are explicit. Receiver ranking and Gaussian passing-lane geometry are optional passing-specific modules, not required backbone outputs. Do not compare different action branches' scores as if they identify the best action without a separately defined, calibrated decision layer.

The v0.4 corpus, split, training, replay, and video-pilot evidence is summarized in the [backbone v0.4 handoff](results/backbone_v0_4_handoff.md). Its integration tests require the completed local corpus and pilot outputs; the source tracking caches, initial checkpoint, and match footage are not committed. The [v0.2 handoff](results/backbone_v0_2_handoff.md) documents earlier adapter boundaries. Pixel detections still do not establish camera-to-pitch projection, physical synchronization, athlete identity continuity, or measured player visibility.

The v0.4 end-to-end reproduction commands and exact local prerequisites are in the handoff. Training consumes the explicitly indexed, match-split corpus and an existing six-fitting-match checkpoint; it does not download source footage. Evaluation matches were used in earlier research and are retrospective diagnostics, not a newly unseen test set.

The [2026-10-22 completion continuation](results/backbone_completion_20261022_handoff.md)
adds an executed three-fold match-excluded teacher/student path, two complete
tracking-half replays (93.45 source minutes, 112,140 actor-steps), and a compact
100,000-window fitting-only lazy index. The original S4 remains the default:
the matched distillation candidate degraded accuracy. The narrow video-to-pitch
attempt also failed validation, so the overall acceptance is **PARTIAL** and
video-based action inference remains unsupported. The handoff separates actual
outputs, blocked requirements, fixture/local-artifact tests, and exact native
Python commands for execution and verification from Windows PowerShell.

The separately scoped [tracking-based release baseline](results/tracking_backbone_release_baseline.md)
freezes original S4 plus G1, documents all local checkpoint/source prerequisites,
and provides fresh-output run and verification commands. It passed its scoped
regressions, source-only import check, and mixed-action browser demo. This does
not change the earlier PARTIAL acceptance or unblock video-to-pitch observations.

The [cross-match video-to-player experiment](results/video_player_cross_match_20261028_handoff.md)
records video-derived detections, local tracking and experimental G1/S4 replays.
Global pitch calibration remains blocked; the frozen release checkpoints and
defaults are unchanged.

## Why this repository exists

The extractor supports the released SoccerTrack-v2 BAS format, where events are stored in an `actions` array with uppercase labels, as well as annotation-style BAS files. It also handles GSR files in SoccerNet-COCO-style format and aligns events to the BAS `frame` field with a ±1-frame tolerance.

## Project structure

- `src/extract_soccertrack_events.py` — builds canonical decision records from BAS + GSR inputs
- `src/inspect_dataset.py` — inspects the generated JSONL dataset
- `src/serialize_state.py` — serializes decision records into state-aware structured text
- `src/make_sft_dataset.py` — creates train/validation splits for supervised fine-tuning
- `src/make_temporal_sft_dataset.py` — builds a separate, temporally aligned anonymous SFT dataset
- `src/majority_baseline.py` — establishes a simple baseline for comparison
- `train/train_lora_qwen.py` — fine-tunes a Qwen3-4B model with LoRA
- `src/evaluate_action_model.py` — evaluates model predictions with classification metrics
- `src/audit_pass_receivers.py` — audits event-sequence receiver candidates without changing datasets
- `src/build_pass_receiver_dataset.py` — builds separate high-confidence PASS-receiver datasets and geometric baselines
- `train/train_pass_receiver_qwen.py` — trains a fresh, unbalanced temporal receiver model
- `src/evaluate_pass_receiver_model.py` — ranks all ten receiver candidates by conditional token scores
- `results/` — compact, verified experiment summaries; no datasets or model weights
- `data/` — stores extracted and prepared datasets
- `outputs/` — stores trained adapters and evaluation artifacts

## Synthetic goalkeeper pilot: incomplete

This is a separate, synthetic-only research path, not part of the tracking
release or a recommendation for goalkeeper action. The masked-motion fixture
uses generated lateral attacker histories and the repository's causal
visibility helper; its ridge model predicts the residual over a
constant-velocity next-position forecast. The independent counterfactual
component models simplified rolling-ball, attacker and keeper trajectories
and resolves first contacts or a goal. It is not yet connected to the
forecast or to a policy comparison.

With Python and NumPy (already listed in `requirements.txt`), from a fresh
checkout:

```sh
python -m unittest tests.test_synthetic_goalkeeper_pilot tests.test_goalkeeper_counterfactual -v
python -m src.synthetic_goalkeeper_pilot --checkpoint /tmp/goalkeeper-pilot/checkpoint.json
```

The second command is a deterministic pretraining **fixture**, not a full
pilot run. It writes its checkpoint outside the checkout; rerun the same
command to resume at a completed family. Keep the checkpoint to avoid
recomputing training; if the ephemeral `/tmp` directory is lost, the command
starts that fixture again. Use an isolated, private artifact directory in an
environment where `/tmp` is shared. A changed source or protocol requires a
new checkpoint. The command requests two CPU threads before importing NumPy;
the active BLAS limit is not independently verified. It has no accelerator
or external data dependency.

The local fixture run completed 48 training families (576 generated histories,
2,304 masked next-position examples) and 12 separate development families
(120 histories, 480 examples). Its development next-position MSE was
0.2428 in the synthetic coordinate units; this is not an action-outcome score.
An interrupted three-family run resumed to the same stage. The two invocations
took approximately 0.11 and 0.65 seconds respectively; this is not the
requested overnight evaluation. The receipt is ephemeral at
`/tmp/goalkeeper-pilot-95f2af83/checkpoint.json` in the session environment.
Its pretraining receipt SHA-256 is
`cbc837ab8fee8fbcf7408b49836e6b26fd014bae4b27deccbc25ba74bd6420a0`.
To resume that particular checkpoint while it remains available, run
`python -m src.synthetic_goalkeeper_pilot --checkpoint /tmp/goalkeeper-pilot-95f2af83/checkpoint.json`
from the checkout. The pretraining fixture passed 10 tests and the independent
simulator passed 8, including causal/masked input, interrupted resume,
identical-action, branch-order, illegal-action and timestep-convergence
checks. These fixtures do not establish numerical convergence across a held
scenario population.

No held outcome has been accessed. The family generator, action planner,
development comparator selection, held protocol, paired uncertainty, practical
gate and registered robustness runs still need to be integrated and frozen
before held evaluation. Consequently there is **no result** about whether a
forecast prevents adverse outcomes, no outcome scores, uncertainty intervals,
baseline wins or held failure examples to report, and no basis for a controlled
drill.

## Raw-player trajectory forecasting

The independent movement-forecasting experiment does not use SFT prompts, receiver
labels, ball reconstructions, or human review answers. It reads local raw GSR files,
caches compact identity-matched tracks, and predicts metric displacements at
0.4, 1, 2, and 3 seconds. Selection uses match 132877; final fitting and validation
retain the frozen seven/two match split.

```powershell
py -m unittest tests.test_trajectory_forecasting -v
py train\run_trajectory_forecasting.py --smoke
py train\run_trajectory_forecasting.py --output outputs\trajectory_forecasting_20261016
```

Use the same output directory and configuration to resume. The single orchestrator
retains optimizer/RNG/batch checkpoints, skips completed fits and evaluations, and
enforces a total 14-hour wall-clock budget from its initial launch. It requires
CUDA rather than silently falling back to CPU. It does not modify power settings.
Run it from a terminal/process that will survive closing the editor if needed.

Configuration: [configs/trajectory_forecasting.json](configs/trajectory_forecasting.json).
Durable progress/logs/checkpoints/charts are under the ignored experiment directory.
The orchestrator publishes provisional and final summaries to
`results/trajectory_forecasting_report.md` and `results/trajectory_forecasting_metrics.json`.
These files explicitly distinguish pending experiments from completed measurements.
Local tracking is spatially quantized; results do not establish pass feasibility,
verified interception timing, or improved tactical decision-making.

## Cross-fitted forecast features for PASS receiver prediction

The isolated integration queue preserves the legacy matched-frame receiver
benchmark, generates match-excluded movement forecasts and compares base/CV/social
features with matched development selection. It also queues independent forecasts,
feature ablations and a separate BAS-as-of-time sensitivity. Receiver labels remain
next-annotated-actor pseudo-labels, not verified pass intent or completion.

```powershell
py -m unittest tests.test_receiver_forecast_integration -v
py train\run_receiver_forecast_integration.py --smoke
py train\run_receiver_forecast_integration.py
```

Use the same command/output/configuration to resume; completed fits and forecast
caches are reused. The default output is
`outputs/receiver_forecast_integration_20261016`, with progress, logs, per-fold
provenance, checkpoints, predictions and charts. The single CUDA process has no
wall-clock cap by default (set `max_hours` to a positive value up to 12 for a
bounded run), four CPU threads, no loader workers and a bounded GPU allocator.
It requires the verified local trajectory caches and association
sidecars from the preceding audit; no new downloads or video processing occur.
The primary timing is 20--60 ms after BAS event time and is not strictly pre-pass.
Upstream architecture selection reused development match 132877, but every new
OOF fit and inner stopping partition excludes its forecasted match.

Configuration: [receiver integration](configs/receiver_forecast_integration.json).
The queue publishes provisional/final
`results/receiver_forecast_integration_report.md` and
`results/receiver_forecast_integration_metrics.json`; their existence does not
imply the experiment is complete.

## Python dependencies

Install the Python dependencies:

```powershell
py -m pip install -r requirements.txt
```

The project depends on:

- PyTorch
- Transformers
- Datasets
- PEFT
- Accelerate
- ijson
- NumPy
- scikit-learn

## Quick start

### 1) Extract a match decision dataset

```powershell
py src\extract_soccertrack_events.py `
  --bas "D:\SoccerTrack\BAS\117093\117093_12_class_events.json" `
  --gsr "D:\SoccerTrack\GSR\117093\117093_1st.json" `
  --match-id 117093 `
  --period 1 `
  --output data\117093_1st_decisions.jsonl
```

This creates a per-event decision file that includes:

- match and period metadata
- frame and timestamp information
- matched GSR state
- event label
- player and team context (possession is unknown and left unset)

### 2) Check dataset quality before training

```powershell
py src\inspect_dataset.py --decisions data\117093_1st_decisions.jsonl
py src\serialize_state.py data\117093_1st_decisions.jsonl --mode anonymous
```

Before any training run, verify the key quality signals:

- `state match rate`
- `actor-presence rate`

If these rates are weak, the extracted dataset should be reviewed before model training.

### 3) Combine multiple matches and build the SFT split

```powershell
py src\make_sft_dataset.py `
  --input data\all_decisions.jsonl `
  --train data\train.jsonl `
  --val data\val.jsonl
```

The split is match-level and preserves the existing train/validation assignment. Anonymous serialization is the default for SFT generation, and records without a valid actor state are excluded. Extraction also excludes events whose actor is missing from the matched GSR frame by default. Use `--include-actor-missing` on extraction only when retaining such records for diagnostics.

### 4) Run the reference baseline

```powershell
py src\majority_baseline.py --train data\train.jsonl --val data\val.jsonl
```

### 5) Fine-tune the tactical model

```powershell
py train\train_lora_qwen.py `
  --train data\train.jsonl `
  --val data\val.jsonl `
  --output outputs\qwen3_4b_football
```

This uses Qwen3-4B with LoRA adaptation for the tactical action classification task.

### 6) Evaluate the trained adapter

```powershell
py src\evaluate_action_model.py `
  --val data\val.jsonl `
  --adapter outputs\qwen3_4b_football `
  --predictions outputs\qwen3_4b_football\val_predictions.jsonl
```

### Optional: build the short-history temporal experiment

This creates separate temporal JSONL files while reusing the existing match-level
train/validation assignment. GSR is streamed and states are taken only from
exact frames `t-10`, `t-5`, and `t`; no adjacent-frame fallback or future frame
is used. Decisions missing any required frame are skipped. Anonymous player
labels are assigned at event time and held fixed across all three states.

```powershell
py src\make_temporal_sft_dataset.py `
  --decisions data\all_decisions.jsonl `
  --train-reference data\train.jsonl `
  --val-reference data\val.jsonl `
  --gsr-dir data `
  --train data\train_temporal.jsonl `
  --val data\val_temporal.jsonl

py train\train_lora_qwen.py `
  --train data\train_temporal.jsonl `
  --val data\val_temporal.jsonl `
  --output outputs\qwen3_4b_football_temporal `
  --epochs 1

py src\evaluate_action_model.py `
  --val data\val_temporal.jsonl `
  --adapter outputs\qwen3_4b_football_temporal `
  --predictions outputs\qwen3_4b_football_temporal\val_predictions.jsonl
```

An optional mild-balancing screen can continue from that trained adapter using
inverse-square-root class sampling for half an epoch. This is a screening run,
not a clean comparison against training with balancing from initialization.
It writes a separate adapter and does not alter the temporal baseline:

```powershell
py train\train_temporal_mild_balance.py `
  --train data\train_temporal.jsonl `
  --val data\val_temporal.jsonl `
  --start-adapter outputs\qwen3_4b_football_temporal `
  --output outputs\qwen3_4b_football_temporal_mildbalance `
  --examples 7568 `
  --lr 2e-4
```

### Clean 7-class temporal + mild-balance run

Direct-action labels only (PASS, HIGH_PASS, DRIVE, CROSS, SHOT, HEADER,
DEFENSIVE_INTERVENTION = Block + Tackle). Out, Goal, Throw In and Free Kick are
excluded. The original label is kept as `source_label` metadata.

```powershell
py src\recode_primary_actions.py

# Fresh run from Qwen/Qwen3-4B-Base (no adapter), 1 epoch, seed 42,
# replacement sampling with weight = 1/sqrt(N_class); validation unbalanced.
py train\train_temporal_7class_mild_balance.py `
  --train data\train_temporal_7class.jsonl `
  --val data\val_temporal_7class.jsonl `
  --output outputs\qwen3_4b_football_temporal_7class_mildbalance

# Labels are inferred from the validation file (or pass --labels A,B,...).
py src\evaluate_action_model.py `
  --val data\val_temporal_7class.jsonl `
  --adapter outputs\qwen3_4b_football_temporal_7class_mildbalance `
  --predictions outputs\qwen3_4b_football_temporal_7class_mildbalance\val_predictions.jsonl
```

The run writes `run_config.json` (config, seed, class/sampled counts, dataset sizes,
Git SHA and dirty flag, dataset SHA256 hashes, library/CUDA/GPU versions). It saves a
checkpoint every 200 optimizer steps (latest 2 kept) and refuses a non-empty output
directory. To resume an interrupted run:

```powershell
py train\train_temporal_7class_mild_balance.py `
  --train data\train_temporal_7class.jsonl `
  --val data\val_temporal_7class.jsonl `
  --output outputs\qwen3_4b_football_temporal_7class_mildbalance `
  --resume-from-checkpoint outputs\qwen3_4b_football_temporal_7class_mildbalance\checkpoint-NNN
```

Run tests with `py -m unittest discover -s tests -v`.

## PASS-receiver modeling

This separate task predicts `TEAMMATE_1` through `TEAMMATE_10` from anonymous
player states at `t-10`, `t-5`, and `t` frames. Entity identities are held fixed
over the three states. It does not change the action-classification datasets.

Labels are **high-confidence pseudo-labels, not verified intended-pass ground
truth**: the next same-team direct action must be by a different player within
50 frames (2 seconds), without an intervening opponent action, restart, outcome,
block, tackle, or other ambiguity. The receiver must map to a teammate present
at pass time. Future events construct targets only; prompts contain no future
event information or permanent player IDs. HIGH_PASS, CROSS, and reconstructed
ball coordinates are not used by the receiver dataset or model.

The fixed match split is:

- Train: 117092, 117093, 118576, 118578, 128057, 132831, 132877 (4,799 examples).
- Validation: 118577, 128058 (1,224 examples).

With the original per-half decision, BAS, and GSR files available locally, build
the receiver data once. This command refuses to overwrite its output files;
do not rerun it to change labels during an experiment. Create the report directory
first if it does not exist:

```powershell
New-Item -ItemType Directory -Force analysis | Out-Null
py src\build_pass_receiver_dataset.py --data-dir data
```

Train from `Qwen/Qwen3-4B-Base`, not an existing adapter:

```powershell
New-Item -ItemType Directory -Force outputs | Out-Null
py train\train_pass_receiver_qwen.py `
  --output outputs\qwen3_4b_pass_receiver `
  --seed 42 2>&1 |
  Tee-Object -FilePath outputs\qwen3_4b_pass_receiver_training.log
```

Defaults match the validated temporal LoRA configuration: one epoch, natural
unbalanced targets, learning rate `2e-4`, batch size 1, gradient accumulation 16,
maximum length 2048, LoRA rank 16 / alpha 32 / dropout 0.05. Loss is computed
only on response tokens plus EOS. Checkpoints are saved every 100 optimizer
steps, retaining the latest two. Non-empty output directories are rejected unless
resuming. Resume an interrupted run without restarting from scratch:

```powershell
py train\train_pass_receiver_qwen.py `
  --output outputs\qwen3_4b_pass_receiver `
  --seed 42 `
  --resume-from-checkpoint outputs\qwen3_4b_pass_receiver\checkpoint-NNN
```

Use a new output directory and `--seed 7` or `--seed 123` for fresh replicas.
Each run records its configuration, dataset SHA256 hashes, Git state, environment,
target counts, and training metrics in `run_config.json`.

```powershell
py src\evaluate_pass_receiver_model.py `
  --adapter outputs\qwen3_4b_pass_receiver `
  --val data\val_pass_receiver.jsonl
```

The primary evaluation scores all ten candidates, using **mean conditional
log-probability over candidate tokens plus EOS**, not prompt-token loss or
generated text alone. This normalizes for the different token length of
`TEAMMATE_10`. The evaluator writes `val_predictions.jsonl` and `val_metrics.json`
inside the adapter directory. It also checks generated text on the first 20
examples; generation agreement is diagnostic, not the ranking metric.

### Verified results

The clean 7-class mildly balanced action run reached **52.13% accuracy** and
**0.4715 macro-F1**, with no invalid generations on 3,800 validation examples.
This is a different task from receiver prediction and is not directly comparable
to receiver metrics.

Receiver validation on the same 1,224 examples for every seed:

| Model / baseline | Top-1 | Top-3 | Top-5 | MRR | Macro-F1 |
|---|---:|---:|---:|---:|---:|
| Geometric distance ranking | 35.78% | 79.82% | 95.10% | 0.5914 | - |
| Qwen receiver, seed 42 | 55.07% | 88.48% | 97.63% | 0.7247 | 0.2780 |
| Qwen receiver, seed 7 | 55.07% | 88.40% | 97.55% | 0.7234 | 0.2958 |
| Qwen receiver, seed 123 | 51.88% | 87.99% | 97.06% | 0.7033 | 0.2521 |

All three seeds beat geometric top-1 and MRR. This supports continuing
PASS-receiver modeling, not claiming ground-truth intended-pass accuracy.
Ranks 8-10 have only nine validation examples combined and no top-1 predictions.
See the [experiment report](results/pass_receiver_experiment.md) for limitations,
per-target results, provenance, and three-seed variability, and the
[machine-readable record](results/pass_receiver_experiment.json) for exact metrics.

Only source, tests, documentation, and compact result summaries belong in Git.
Datasets, per-example predictions, logs, adapters, and checkpoints remain local.

### Compact Entity Transformer control

The structured baseline reads the existing receiver JSONL prompts without
rebuilding labels or changing text. Its parser produces `[3, 22, 8]` tensors:
normalized x/y, observed mask, actor/teammate/opponent indicators, and
goalkeeper/player indicators. Anonymous labels fix slots across time; absent
slots and NA coordinates are masked. Match IDs are used only to split data,
never as model features. Missing candidate slots receive a finite low logit.

The fixed model has 128-dimensional feature, time, slot, and relation
embeddings, three Transformer encoder layers with four heads and feed-forward
size 256, and dropout 0.1. A shared MLP scores each current teammate using the
contextual actor/teammate representations plus relative x/y and distance.
Training uses AdamW (learning rate `1e-3`, weight decay `1e-4`), batch size 64,
gradient clipping 1.0, and natural unbalanced targets.

```powershell
py train\train_entity_transformer_receiver.py 2>&1 |
  Tee-Object -FilePath outputs\entity_transformer_receiver_training.log
```

This runs seed 42 for 50 epochs on six training matches, selecting the earliest
epoch with the highest MRR on development match **132877** (788 examples).
It then retrains fresh models on all 4,799 training examples for exactly that
duration at seeds 42, 7, and 123. The two final validation matches are not used
for epoch selection. Each final model is evaluated once on all 1,224 validation
examples using the same ranking-metric function as Qwen. A separate,
evaluation-only seed-42 ablation shuffles complete x/y pairs among observed
entities independently within each state, preserving missing masks.

The script refuses to overwrite an existing experiment. Outputs are
`outputs/entity_transformer_receiver_development` and
`outputs/entity_transformer_receiver_seed42`, `..._seed7`, `..._seed123`.
They contain weights, run metadata, training histories, metrics, and predictions.
The seed-42 directory also contains shuffle metrics/predictions. The combined
`outputs/entity_transformer_receiver_summary.json` records per-seed results and
mean/population standard deviation. Final-fit `best_model.pt` equals
`final_model.pt`: no final-validation checkpoint selection is performed.

The initial fixed-architecture control selected **epoch 49** on match 132877.
Across seeds 42/7/123 it achieved mean top-1 **36.85%**, top-3 **80.23%**, top-5
**95.32%**, MRR **0.5984**, and macro-F1 **0.0778**. This slightly exceeds
distance ranking but is substantially below Qwen's mean 54.00% top-1 / 0.7171 MRR.
Shuffling coordinates at seed 42 reduced top-1 from 38.07% to 14.46% and MRR
from 0.6068 to 0.3381. It is geometry-sensitive but heavily predicts TEAMMATE_1.
This is one compact configuration, not proof that pretraining or model scale
alone causes Qwen's advantage. See the committed
[v1 result report](results/entity_transformer_receiver_v1.md) for protocol,
per-seed metrics, target behavior, shuffle results, and provenance. The longer
local report is `outputs/entity_transformer_receiver_report.md`; no further
validation tuning was performed.

## Football-feature candidate ranker v2

The v2 control adds explicit actor/candidate relative geometry at all three
frozen times, displacement and velocity over each 0.2 s interval and the full
0.4 s interval, distance changes, opponent proximity/counts, current teammate
distance rank, goalkeeper status, and observed/feature-validity masks.
A shared 256 -> 128 candidate MLP is combined with current contextual actor
and candidate tokens and a masked mean-pooled scene representation from the
same 128-dimensional, three-layer/four-head scene encoder architecture.
No IDs, future events, or ball inputs are features.

Continuous candidate features and scene coordinates are standardized using
only fitting-partition statistics. Selection uses six training matches;
normalization is refitted on all seven matches for fresh final fits.
Missing features stay zero after standardization, with explicit validity masks.

```powershell
py train\train_candidate_ranker_receiver.py 2>&1 |
  Tee-Object -FilePath outputs\candidate_ranker_receiver_training.log
```

Seed 42 selects alpha from `0`, `0.25`, `0.5` and epoch using development-match
132877 MRR only (maximum 100 epochs per alpha, early-stopping patience 15).
Ties prefer lower alpha, then earlier epoch. Each alpha starts fresh.
The training-only adjustment subtracts alpha times log target frequency
from logits before cross-entropy; inference and selection use raw model
logits, with no correction added at inference. Frequencies come from the
fitting partition only. AdamW uses batch 64, learning rate `1e-3`, weight decay
`1e-4`, and gradient clipping 1.0, without resampling.

Fresh final seeds 42/7/123 use the selected alpha and exact epoch count on all
4,799 training examples. Only then are held-out prompts/targets opened for
one evaluation per seed. Seed-42 coordinate shuffling recomputes every
engineered feature from shuffled pairs, using the unchanged training
normalization. It disrupts trajectories as well as geometry.
Outputs stay under `outputs/candidate_ranker_receiver_*`; the script refuses
to overwrite existing runs. The summary includes all per-target metrics,
prediction counts, mean/population SD, provenance, and shuffle results.

The first v2 experiment selected **alpha 0.0, epoch 21**. Final three-seed means
were **64.30% top-1**, **92.57% top-3**, **98.53% top-5**, **0.7869 MRR**,
and **36.56% macro-F1**, exceeding the recorded Qwen means on this frozen
pseudo-label benchmark. TEAMMATE_1 prediction share fell to approximately 40%
(true share 35.70%), versus 85-93% for v1. Seed-42 coordinate shuffling reduced
top-1 from 64.22% to 10.29% and MRR from 0.7863 to 0.2953.
All 63 tests passed; selection and three final fits/evaluations took about
224 seconds on the RTX A5000. These are descriptive results on two held-out
matches, not verified intended-receiver accuracy or proof of feature causality.
The full local report is `outputs/candidate_ranker_receiver_report.md`.
The compact archived [v2 result report](results/candidate_ranker_receiver_v2.md)
records the frozen configuration, selection, three-seed metrics, and provenance.

### Fixed v2 feature ablations

```powershell
py train\run_candidate_ranker_ablation.py 2>&1 |
  Tee-Object -FilePath outputs\candidate_ranker_ablation_training.log
```

This separate runner leaves the full-v2 implementation/configuration unchanged.
It reuses verified existing full-model results, then fits six ablations at
21 epochs, alpha 0.0, seeds 42/7/123 without retuning. Removed engineered
features also lose their validity inputs. No-distance-rank retains raw geometry
and contextual slot identity; no-pressure retains opponent positions in context.
No-temporal removes historical inputs from both feature MLP and scene attention
(22 current tokens only), with current-only training scene statistics.
Engineered-only and simple-spatial-only have no scene encoder. Entity-only
has no engineered-feature MLP. Simple-spatial uses only current dx/dy/distance,
rank, goalkeeper and candidate observed indicators, plus feature validity.

All new fits finish before validation evaluation. Weights and predictions stay
in `outputs/candidate_ranker_ablation`; requested aggregate/per-seed reports are
`analysis/candidate_ranker_ablation.json` and `.md`. Existing paths are never
overwritten. Comparisons measure conditional contributions, not additive
causal feature importance; raw geometry and correlated features may recover
information removed from explicit feature vectors.

## Evaluation standards

We treat language-model loss as a secondary signal, not the main product metric.

The evaluation should report:

- action accuracy
- macro-F1
- per-class F1
- invalid-generation rate

These metrics reflect the actual system objective: tactical classification quality in context.

## Recommended workflow

For a production-quality run, the sequence should be:

1. extract one or more matches
2. inspect frame-state alignment and actor presence
3. aggregate at least 6 matches before model training
4. build the SFT split
5. establish the majority baseline
6. train the LoRA adapter
7. evaluate against the baseline using classification metrics

## Notes

This project is intended as a starter pipeline for tactical action modeling in football. It is built to be extended as needed for richer player context, stronger event representation, more complex labels, or additional downstream evaluation tasks.
