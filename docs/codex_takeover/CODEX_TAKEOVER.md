# Codex Takeover Manual — Ego–Exo Football (`yuanrui3/Ego-exo-football`)

**Updated UTC:** `2026-12-04T05:35:00Z`  
**Quick Start:** Read [`../../AGENTS.md`](../../AGENTS.md) first, then use this manual for complete context across **both** Cloud/GitHub checkouts and the Windows Lab Desktop.

---

## 1. Dual-Environment Onboarding (Cloud Checkout vs. Windows Lab Desktop)

### Mode A: Codex Cloud / Fresh GitHub Clone (Linux / macOS / Clean Environment)
1. **Verify checkout integrity & unit tests (no private data required):**
   ```bash
   python docs/codex_takeover/verify_takeover_state.py
   pytest -q tests/test_pose_pass_ssl.py
   ```
2. **Acquire public SkillCorner tracking, frame-synced events, & 3D 29-joint pose archives (when running new experiments):**
   ```bash
   export POSE_PASS_WORKSPACE=/tmp/ego_pose_pass_ssl_work
   export PYTHONDONTWRITEBYTECODE=1
   export CUDA_VISIBLE_DEVICES=-1
   export OMP_NUM_THREADS=2
   export MKL_NUM_THREADS=2
   export OPENBLAS_NUM_THREADS=2

   python -u -m src.pose_pass_ssl.acquire_and_verify
   python -u -m src.pose_pass_ssl.coordinator --pilot
   ```
   Every downloaded tracking JSONL, dynamic-event CSV, and HuggingFace 3D body-pose archive (`1925299.jsonl.zip`, `1996435.jsonl.zip`) is automatically verified against the pinned commit `4340d274572876239c154c90bc507a9b3250a656` and SHA-256 receipts in [`../../results/pose_pass_ssl_20261203/source_checksums.json`](../../results/pose_pass_ssl_20261203/source_checksums.json).
3. **Inspect or run the complete isolated Goalkeeper Benchmark suite (87 focused tests):**
   - Check out companion branch `origin/codex/goalkeeper-and-pose-ssl-complete` (which unpacks PR `#5` `34c9d20` + [`patches/gk_cumulative_vs_34c9d20.patch`](./patches/gk_cumulative_vs_34c9d20.patch) directly into `src/` and `tests/`), and run:
     ```bash
     pytest -q tests/test_synthetic_goalkeeper_pilot.py tests/test_goalkeeper_counterfactual.py \
       tests/test_goalkeeper_tracking_pilot.py tests/test_goalkeeper_real_geometry.py \
       tests/test_goalkeeper_release_decision.py tests/test_shot_stop_physics.py \
       tests/test_shot_stop_benchmark.py tests/test_pose_pass_ssl.py
     ```

### Mode B: Codex CLI / Local Agent on the Windows Lab Desktop
- **Lab Root:** `C:\Users\flexadmin\Downloads\football_tactical_llm_starter_v2`
- **Virtual Environment:** `C:\Users\flexadmin\Downloads\football_tactical_llm_starter_v2\football_tactical_llm_starter_v2\.venv\Scripts\python.exe` (`Python 3.14.8`, `torch 2.11.0+cu128`, `numpy 2.5.4`, `scipy 1.18.1`, `scikit-learn 1.9.1`).
- **Pre-built Checksummed Caches (Read-Only):**
  - SkillCorner 12-match `.npz` tracking + 25 Hz/10 Hz 3D body-pose caches + 84 SSL checkpoints: `C:\Users\flexadmin\Downloads\football_tactical_llm_starter_v2\ego_pose_pass_ssl_20261203T051528Z\private\`
  - DFL open-match caches (`M01, M02, M03, M05, M07`): `C:\Users\flexadmin\Downloads\football_tactical_llm_starter_v2\gk_v2_20261129T190323Z\private_run\cache\`
- **Local Desktop Rules:**
  - Keep the original dirty worktree `C:\Users\flexadmin\Downloads\football_tactical_llm_starter_v2\football_tactical_llm_starter_v2` (checked out on `backbone-v0-4-integration` at `0dba2ab` with local `outputs/`) and all completed sibling workspaces read-only unless explicitly instructed.
  - Create a new timestamped sibling directory under `C:\Users\flexadmin\Downloads\football_tactical_llm_starter_v2\` for new runs.
  - Run CPU-only (`CUDA_VISIBLE_DEVICES=-1`), `2` threads, `BelowNormal` priority (`0x00004000`, using 64-bit `c_void_p` handle in `ctypes` on Windows).
  - Run `verify_takeover_state.py` to confirm all 15 local handover ZIPs pass CRC & SHA-256 verification.

---

## 2. Non-Negotiable Data-Split & Privacy Firewalls

1. **SkillCorner OpenData 12-Match Split (`results/pose_pass_ssl_20261203/protocol.json`):**
   - `fit` (`6`): `1874553, 1886347, 1899585, 1925299 (3D pose fit), 1927964, 1959846`
   - `development` (`3`): `1986691, 1996436, 2006229` (selection & calibration only)
   - `sealed_test` (`3`, already scored once after `freeze_manifest.json`): `1996435 (3D pose holdout), 2016236, 2017461` — **never tune models or thresholds on `sealed_test`**.
   - *(Note: 7 additional `closed` 2024/2025 A-League matches exist in `SkillCorner/opendata` `data/matches.json` — `1953632` is `not_started` and excluded — if an untouched confirmatory expansion cohort is needed later.)*
2. **DFL / IDSSE 7-Match Split (`DOI 10.6084/m9.figshare.28196177.v1`):**
   - `fit`: `M01, M03, M05, M07`; `development` (exhausted): `M02`; `M04, M06`: **strictly closed** for goalkeeper studies (previously evaluated only as exploratory external matches in outfield pass/lane SSL studies).
3. **SoccerTrack v2 Protected Matches:**
   - Keep `118577, 128058, 117092, 118578` closed for training/selection (`118577` first-half is pinned only for the frozen `src.backbone.release_baseline` demo).
4. **Strict Git & Archive Privacy Exclusions:**
   - Never commit or include in shareable ZIPs: raw tracking (`*.jsonl`, `*.xml`, tracking `*.csv`/`*.txt`), 3D pose archives (`*.jsonl.zip`, `*.jsonl.gz`), weights (`*.pt`), cached arrays (`*.npz`, `*.npy`), `*.zip` bundles, `.env` files, or per-row predictions/human-label rows (`results/pass_proxy_human_agreement.json`, `private_results.json`, `private/`).
   - Never alter `configs/backbone_release_baseline.json` bytes (`SHA-256` pinned in `configs/backbone_release_manifest.json`).

---

## 3. Complete Scientific State Across All Research Tracks

Full tabular metrics and archive hashes are in [`manifests/study_verdicts_ledger.csv`](./manifests/study_verdicts_ledger.csv).

### Track 1: Supported Tracking Backbone & Perception/Video Bridge
- **Supported Release (`src/backbone/release_baseline.py`):** Frozen `G1` + original `v0.5 S4` checkpoints. `G1` coordinates do not feed `S4`; `S4` scores 7 classes only at supplied actor/query times (`PARTIAL` historical acceptance).
- **Video Homography & Appearance ReID (`BLOCKED` / Negative):** Global video-to-pitch calibration failed its landmark gate (`>=50` landmarks, median `<=2 m`, p90 `<=5 m`). Appearance ReID (`R1/R2`, [`../../results/perception_identity_tolerance_20261030.md`](../../results/perception_identity_tolerance_20261030.md)) raised crop retrieval (`18% -> 75%`) but increased online identity switches (`108,923` vs `30,532` production baseline). Supervised re-association ([`../../results/outfield_ssl_202611/supervised_reassociation_roadmap_delta.md`](../../results/outfield_ssl_202611/supervised_reassociation_roadmap_delta.md)) remains gated on native video-clock synchronization.

### Track 2: Outfield Partial-Observation & Relational SSL (SoccerTrack & DFL)
- **Opponent Context (`next_touch`):** Adding opponent/full spatial context raised 1–2 s annotated-action macro-AP from `0.1963` to `0.2346` (`+19.5%` relative, improving all 6 held folds; [`../../results/evidence_grounded_forecasting_20261103.md`](../../results/evidence_grounded_forecasting_20261103.md)).
- **Stale-State Memory (`pass_lane_pair_choice`):** On `12,021` discordant mirror pairs, causal memory (`H_pair` `0.7930`) decisively beat memoryless ego-view (`NOMEM` `0.6411`) and shuffled memory (`0.7646`, `+0.0284 [+0.0190, +0.0375]`), while tying last-seen physics (`0.7848`, `+0.0082 [-0.0003, +0.0166]`; [`../../results/outfield_ssl_202611/pass_lane_pair_choice_scientific_report.md`](../../results/outfield_ssl_202611/pass_lane_pair_choice_scientific_report.md)).
- **Lane-Occupancy SSL (`ssl_lane_occupancy`):** Task-aligned lane-SSL nearly doubled probe AP over position-only SSL (`0.354 vs 0.177` on M04; `0.408 vs 0.217` on M06), yet trailed constant-velocity extrapolation (`0.459 / 0.516`), and early-flight pass alignment on DFL was blocked by a `1.514 s` p90 clock offset ([`../../results/outfield_ssl_202611/ssl_lane_occupancy_scientific_report.md`](../../results/outfield_ssl_202611/ssl_lane_occupancy_scientific_report.md)).

### Track 3: Post-Release Goalkeeper First-Move Advice (`CLOSED` — [`../../results/goalkeeper_research_closeout_20261202/README.md`](../../results/goalkeeper_research_closeout_20261202/README.md))
- **Why it is closed:**
  1. *Approach cutoff (`gk_v2`):* Learned attacker ADE dropped `33%` (`2.63 vs 3.91 m`), but decision gain was `0.00/100` on real M02 and `-0.004/100 [-0.022, +0.011]` on `1,679` held semi-synthetic scenes (`99.1%` identical action to CV; median touch `0.35 s` inside `0.50 s` first move).
  2. *Pass-release cutoff (`gk_v3`):* `+0.00/100` M02 hindsight headroom (`1/30` dev scenes decision-sensitive).
  3. *Dedicated Shot-Stopping (`gk_shot` on DFL + `gk_metrica` on Metrica Games 1–3 + `gk_factual_validation_gate`):* Decoupling from reachable-attacker recovered shot detection (`22/26` M02 shots, `5/6` saves/goals), and open DFL matches had `100%` ball-Z and keeper-XY coverage. However, per-match save/goal counts are tiny (`5–15`), finite-menu hindsight headroom over `shot_line` was **`0.0/100`** on both DFL M02 and Metrica, and exact 3D replay matched only **`6/28` (`21.4%`) fit** and **`1/5` (`20.0%`) M02** due to (i) 3-frame backward velocity straddling foot impact, (ii) `0.65/s` low-pass linear drag halting shots before `x=0`, and (iii) speed-blind `1.0 m x 2.40 m` cylinder reach turning `5/11` real fit goals into simulated saves.

### Track 4: 12-Match 3D Pose-Grounded Visibility & Self-Supervised Defender-Belief Study ([`../../results/pose_pass_ssl_20261203/scientific_report.md`](../../results/pose_pass_ssl_20261203/scientific_report.md))
- **Cohort & Sync:** `9,750` frame-exact passes (`0.00 s` clock offset, `100%` live `ball_z`) + `3,109,358` resolved 25 Hz 29-joint 3D player poses (`1925299` fit, `1996435` holdout) + `84` SHA-256-verified SSL checkpoints (`12` full-fit + `72` 6-fold leave-one-fit-match-out models).
- **Finding 1 — Empirical Scanning Law (`0.04°` Cross-Match Replication):**
  - Moving players decouple 3D head orientation from movement heading by **`36.61°` / `36.57°` median** (`58.0% / 58.1% > 30°`).
  - Active side/shoulder scanning (`>60°`) peaks in the **2.0 s pre-pass window** at **`32.4% / 32.0%`** (`p90 = 127.1°`) vs **`17.8% / 17.4%`** when sprinting (`>=4 m/s`), rescuing the closest corridor defender into FoV on **`14.3%` (`124/869`)** and **`15.9%` (`135/849`)** of passes.
- **Finding 2 — 50% Occluded-Defender Geometric Error Cut:**
  - On ~`60,000` occluded defender instances (`age > 0`) in Sealed Test, SSL cuts MAE vs CV across all horizons: `7.937 -> 4.065 m` (`+0.4 s`), `9.082 -> 4.550 m` (`+1.0 s`), `11.068 -> 5.530 m` (`+2.0 s`), with `0.814` / `0.710` direct `1.5 m` lane-occupancy AP.
- **Finding 3 — Causal Memory & 3D Pose Grounding vs. Post-Hoc Neural Complexity:**
  - On `804` discordant multi-option scenes in Sealed Test, causal stale memory + physics lifts Top-1 safe-option choice from **`62.81% -> 72.39%`** (`+9.58% [+6.15%, +12.76%]`; `72.76%` with SSL).
  - At exact release `t=0` (`n=2,342`), cross-fitted `hybrid_ssl_rel_hgb` (`0.5280` AP) ties `cv_physics_hgb` (`0.5261` AP, `ΔAP = +0.0018 [-0.0189, +0.0220]`; stronger directional gain `+0.0148 [-0.0054, +0.0340]` at pre-release `t - 0.4 s`).
  - On holdout `1996435` (`n=849` pose-resolved passes), **substituting empirical 3D head/torso FoV for synthetic movement FoV without retraining** cuts false hidden-threat exposure from **`59.5% -> 49.0%`** and lifts downstream AP by **`+6.6` to `+8.0` points** (`cv_physics_hgb`: `0.4135 -> 0.4931`; `hybrid_ssl_rel_hgb`: `0.4346 -> 0.5004` head / `0.5044` torso).

---

## 4. Git Branches & Open Pull Requests

Full details in [`manifests/git_and_pr_audit.json`](./manifests/git_and_pr_audit.json):
- **`main`:** Canonical default branch containing the frozen tracking release, `AGENTS.md`, `src/pose_pass_ssl/`, `tests/test_pose_pass_ssl.py`, `docs/codex_takeover/`, and all public evidence summaries under `results/`. Verified conflict-free (`git merge-tree`) with both open draft PRs `#3` and `#5`.
- **`codex/goalkeeper-and-pose-ssl-complete`:** Companion branch containing `main` + PR `#5` (`34c9d20`) + `patches/gk_cumulative_vs_34c9d20.patch` unpacked directly in `src/` and `tests/` (`91` combined focused tests passing).
- **Draft PR `#3` (`docs/researcher-handover-nov-2026`):** Earlier researcher tutorial draft; left untouched as instructed.
- **Draft PR `#5` (`copilot/run-goalkeeper-action-comparison`):** Earlier cloud synthetic goalkeeper foundation (`34c9d20`); left untouched as instructed.
- **`backbone-v0-4-integration` (`0dba2ab`):** Historical integration branch tracking `127` files in `outputs/`; do not merge blindly into `main`.

---

## 5. Actionable Next Roadmap Priority for Codex

### Task 1: Learned Causal Kinematic-to-3D-Scan Orientation Prior (`src/pose_pass_ssl/scan_prior.py`)
1. **Scientific Question:** Can a lightweight causal model predict a player's 3D torso normal and head-scanning distribution `(μ_head, κ_head)` from 2D trajectory kinematics (speed, deceleration, turn rate) + ball geometry, recovering the `+6.6` to `+8.0` AP visibility-grounding advantage on matches **without** 3D pose cameras?
2. **Strict Split Protocol:**
   - **Train:** Fit match `1925299` ONLY (`1,538,821` resolved 25 Hz 3D pose observations, zero pass outcome labels).
   - **Calibrate / Select FoV Model:** Development matches `1986691, 1996436, 2006229` (comparing naive `movement_causal` FoV vs `predicted_torso_fov` vs `predicted_scan_probabilistic_fov` using frozen `cv_physics_hgb` / `hybrid_ssl_rel_hgb` or refit OOF probes).
   - **Evaluate Once:**
     1. Biomechanical & FoV Jaccard recovery on Sealed Holdout `1996435` (`1,570,537` 3D poses, benchmarked against `0.576` movement Jaccard and `0.5004` true-3D-head downstream AP),
     2. Downstream pass-incompletion AP/Brier/NLL & multi-option choice accuracy across the non-pose test matches (`2016236, 2017461`) — or register a fresh untouched cohort from the remaining 7 closed A-League matches in `SkillCorner/opendata`!
