# AGENTS.md — Codex & Autonomous Agent Instructions (`yuanrui3/Ego-exo-football`)

Welcome to **Ego–Exo Football**. Read this file first before running commands, modifying code, or launching experiments.

For the full multi-month research ledger, directory map, Git/PR audit, and ready-to-run next tasks, read **[`docs/codex_takeover/CODEX_TAKEOVER.md`](docs/codex_takeover/CODEX_TAKEOVER.md)** and **[`docs/codex_takeover/manifests/study_verdicts_ledger.csv`](docs/codex_takeover/manifests/study_verdicts_ledger.csv)**.

---

## 1. Fast Day-One Verification (Works on Cloud Linux/macOS & Windows Lab Desktop)

From the repository root:

```bash
# 1. Verify frozen baseline manifest hash, published study ledgers, and takeover integrity (<3s, no private data needed)
python docs/codex_takeover/verify_takeover_state.py

# 2. Run the standalone 3D pose, causal stale-memory, & matched SSL regression tests (<20s, no private data needed)
pytest -q tests/test_pose_pass_ssl.py

# 3. (Optional, if ultralytics/opencv video dependencies are installed) Run fixture-only video regressions
pytest -q tests/test_video_player_cross_match.py tests/test_video_player_cross_match_replay.py tests/test_regional_pitch_mapping.py tests/test_video_pitch_experimental.py
```

*Note on Lab Desktop (`C:\Users\flexadmin\Downloads\football_tactical_llm_starter_v2`):*
- Use the existing virtual environment: `C:\Users\flexadmin\Downloads\football_tactical_llm_starter_v2\football_tactical_llm_starter_v2\.venv\Scripts\python.exe` (`Python 3.14.8`, `torch 2.11.0+cu128`, `numpy 2.5.4`, `scipy 1.18.1`, `scikit-learn 1.9.1`).
- When `verify_takeover_state.py` detects the lab desktop sibling folders, it automatically verifies all **15 historical shareable handover ZIPs**, Git refs, and patches as well.

---

## 2. Repository Map & Entry Points

| Path | Status | Purpose |
|---|---|---|
| `src/backbone/` + `configs/backbone_release_*.json` | **Frozen Supported Baseline** | Tracking-based `G1` hidden-player estimator + original `v0.5 S4` 7-class action scorer (`G1` does not feed `S4`; requires supplied query times). Never alter `configs/backbone_release_baseline.json` bytes (`SHA-256` pinned in `configs/backbone_release_manifest.json`). |
| `src/pose_pass_ssl/` + `tests/test_pose_pass_ssl.py` | **Active Flagship Research Module** | Cross-platform 12-match SkillCorner 3D Pose-Grounded Ego-Visibility, Causal Stale-State Memory, & Self-Supervised Defender-Belief Pass Pipeline (`results/pose_pass_ssl_20261203/`). |
| `results/pose_pass_ssl_20261203/` | **Verified Public Evidence** | Gate 1 (12-match 3D `ball_z` & `0.00s` frame-sync audit), Gate 2 (`3.11M` 25 Hz 3D body-pose scanning audit), Gate 3 (`2,342` sealed-test pass & `804` multi-option evaluations + `freeze_manifest.json`). |
| `results/goalkeeper_research_closeout_20261202/` | **Closed Negative Arc** | Complete reports & aggregate tables across `gk_v2` (approach), `gk_v3` (pass-release), `gk_shot` (DFL shot-stopping), `gk_metrica` (Metrica 2D external), and `gk_factual_validation_gate`. Full cumulative isolated code/tests (`87` passing focused tests) are in `docs/codex_takeover/patches/gk_cumulative_vs_34c9d20.patch` and on branch `codex/goalkeeper-and-pose-ssl-complete`. |
| `results/outfield_ssl_202611/` | **Completed November SSL Evidence** | `ssl_lane_occupancy`, `factual_pass_transfer`, `pass_lane_pair_choice`, and `supervised_reassociation` reports & comparison CSVs. |
| `docs/codex_takeover/` | **Codex Handover Hub** | `CODEX_TAKEOVER.md`, `CODEX_STARTER_PROMPT.txt`, `verify_takeover_state.py`, `manifests/`, `patches/`, and standalone Metrica/gate audit scripts. |

---

## 3. Strict Scientific, Split-Hygiene, & Privacy Guardrails

1. **Strict Causality (Zero Future Leakage):**
   - Every visibility mask, heading estimate, stale-memory velocity, baseline input, and learned feature at decision frame `t` must be computed strictly from causal prefixes `<= t` (verify via array truncation tests where frames `> t` are overwritten with `NaN`/sentinel values).
   - Future tracking (`tau > t`) is allowed **only** to construct self-supervised pretraining targets on fit matches or evaluator-side ground-truth targets/strata.
2. **Observational vs. Counterfactual Honesty:**
   - Never claim real-world counterfactual action value from observational classification scores or from uncalibrated simulators whose factual replay agreement fails. Always report factual replay fidelity in a separate table from hypothetical counterfactual rollouts.
3. **Locked Dataset Splits (Never Leak or Retune on Sealed Splits):**
   - **SkillCorner OpenData (`commit 4340d274572876239c154c90bc507a9b3250a656` + `SkillCorner/opendata-bodypose`):**
     - `fit` (`6`): `1874553, 1886347, 1899585, 1925299 (3D pose fit), 1927964, 1959846`
     - `development` (`3`): `1986691, 1996436, 2006229` (checkpoint/hyperparameter/temperature selection only)
     - `sealed_test` (`3`, already scored once): `1996435 (3D pose holdout), 2016236, 2017461` — **do not tune models or thresholds against `sealed_test`**. (7 additional `closed` matches exist in `matches.json` if an untouched expansion cohort is ever registered.)
   - **DFL / IDSSE (`DOI 10.6084/m9.figshare.28196177.v1`):**
     - `fit`: `M01, M03, M05, M07`; `development` (exhausted): `M02`; `M04, M06`: **strictly closed** for goalkeeper studies.
   - **SoccerTrack v2:**
     - Keep `118577, 128058, 117092, 118578` closed for training/selection.
4. **Privacy & Git Cleanliness:**
   - Never commit or package raw tracking (`*.jsonl`, `*.xml`, tracking `*.csv`/`*.txt`), 3D pose archives (`*.jsonl.zip`, `*.jsonl.gz`), model weights (`*.pt`), cached arrays (`*.npz`, `*.npy`), `*.zip` archives, `.env` files, or per-row predictions/human-label rows (`results/pass_proxy_human_agreement.json`, `private/`).
5. **Execution Discipline:**
   - Test one complete end-to-end pilot path (`--pilot`) and focused unit tests before long runs.
   - Use single-worker PID locks, atomic file writes (`tmp` + `os.replace`), SHA-256 checkpoint receipts, and paired temporal-block bootstrap intervals (`60s` or `120s` blocks).
   - On the shared Windows lab desktop: keep the original dirty checkout `football_tactical_llm_starter_v2` read-only unless explicitly instructed; run new work in isolated sibling folders or ignored `outputs/<new_timestamped_run>/`; default to CPU-only (`CUDA_VISIBLE_DEVICES=-1`), `2` threads, and `BelowNormal` priority (`0x00004000`). Human annotation/video review remains paused.

---

## 4. What Not to Repeat vs. Where to Push Next

### Do NOT Repeat (Settled / Closed Findings)
- **Post-release goalkeeper first-move counterfactuals (`gk_v1`–`gk_v3`, `gk_shot`, `Metrica`):** Closed (`0.00/100` hindsight headroom across approach, pass-release, and shot-stopping cutoffs; `6/28 = 21.4%` fit 3D cylinder replay agreement; only `5–15` linkable on-target shots per cohort).
- **Generic appearance crop ReID (`R1/R2`) & uncalibrated global video homography:** Both failed development/validation gates vs production motion/HSV tracking.

### Verified Positive Foundations to Build Upon
1. **Empirical 3D Scanning Law (`3.11M` 25 Hz 29-joint poses across `1925299` & `1996435`):**
   - Moving players decouple 3D head orientation from movement heading by **`36.61°` / `36.57°` median** (`32.4%` / `32.0%` active scanning `>60°` in the 2 s before pass release), rescuing corridor-defender visibility on **`14.3%` / `15.9%`** of passes.
   - On holdout `1996435` (`n=849` pose-resolved passes), **replacing synthetic movement FoV with empirical 3D head/torso FoV without retraining** cuts false hidden-threat exposure from **`59.5% -> 49.0%`** and lifts downstream pass-risk AP by **`+6.6` to `+8.0` points** (`cv_physics_hgb`: `0.4135 -> 0.4931`; `hybrid_ssl_rel_hgb`: `0.4346 -> 0.5004` head / `0.5044` torso).
2. **Causal Stale-State Memory & Occluded-Defender SSL Belief Updating:**
   - Causal memory + kinematics lifts discordant multi-option safe-choice accuracy by **`+9.58%` (`[+6.15%, +12.76%]`, `62.81% -> 72.39%`, `72.76%` with SSL)** on Sealed Test (`n=804`).
   - Self-supervised belief learning cuts future position MAE on occluded defenders (`age > 0`, `n ~ 60,000`) by **50%** (`9.08 -> 4.55 m` at `+1.0 s`; `11.07 -> 5.53 m` at `+2.0 s`), though at exact release `t=0` observational pass-outcome AP ties `cv_physics_hgb` (`0.5280` vs `0.5261`, `ΔAP = +0.0018 [-0.0189, +0.0220]`; stronger directional gain `+0.0148 [-0.0054, +0.0340]` at pre-release `t - 0.4 s`).

### Priority Next Roadmap Task for Codex (`ego_scan_prior`)
Train a strictly causal **2D-Kinematics + Ball-Bearing -> 3D Head/Torso Orientation & Active-Scan Uncertainty Prior** on Fit match `1925299` (`1.54M` 3D poses, zero pass labels):
1. Predict `(cos Δθ_head, sin Δθ_head, κ)` from causal player velocity, acceleration, body deceleration/turn rate, and ball bearing so matches *without* 3D pose cameras no longer rely on naive movement-heading FoV.
2. Select FoV/uncertainty parameters on Development (`1986691, 1996436, 2006229`).
3. Evaluate on Sealed Holdout `1996435` (measuring angular error, FoV Jaccard recovery above `0.576` movement baseline toward `1.000` true 3D head FoV, and downstream pass-risk AP recovery from `0.4346` toward `0.5004`) plus the non-pose matches!
   - *Cloud execution:* Run `python -m src.pose_pass_ssl.acquire_and_verify --workspace /tmp/ego_pose_pass_ssl_work` to fetch & SHA-256-verify the public SkillCorner datasets directly.
   - *Lab desktop execution:* Read existing verified caches read-only from `C:\Users\flexadmin\Downloads\football_tactical_llm_starter_v2\ego_pose_pass_ssl_20261203T051528Z\private\cache\`.
