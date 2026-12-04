# Ego–Exo Football Roadmap Update

## Closed / Completed Branches
- **Post-Release Goalkeeper First-Move Simulation (`gk_v1`–`gk_v3`, `gk_shot`, `Metrica`, `factual_validation_gate`):** Closed as a verified negative/simulator-limited finding. Post-release first moves lack hindsight headroom (`0.00/100` on M02 and Metrica), per-match save/goal counts are too small (`5–15`), and ballistic cylinder replay (`21.4%` fit) is unsuitable for counterfactual claims. Held-out DFL `M04/M06` and protected SoccerTrack matches remain untouched.
- **Visibility Grounding & Event-Clock Synchronization Blockers:** Resolved via `SkillCorner/opendata` (12 matches, 100% 3D `ball_z`, `0.00 s` frame-synchronized `dynamic_events`) and `SkillCorner/opendata-bodypose` (`3.11M` 25 Hz 3D 29-joint player poses across `1925299` & `1996435`).

## New Verified Findings Added to the Roadmap
1. **Empirical Scanning Law (`1925299` Fit -> `1996435` Holdout):** Moving football players decouple 3D head orientation from movement heading by a median of `36.61°` / `36.57°`, with active scanning (`>60°`) peaking at `32.4%` / `32.0%` in the 2 s before pass release and rescuing corridor-defender visibility on `14.3%` / `15.9%` of passes.
2. **Self-Supervised Stale-Defender Belief Correction:** On occluded defenders (`age > 0`) in Sealed Test, `ssl_relational_lane` cuts opponent position forecast error vs constant velocity across all horizons (`+1.0 s`: `4.550 m` vs `9.082 m`; `+2.0 s`: `5.530 m` vs `11.068 m`).
3. **Downstream Frame-Synchronized Pass Risk (`n=2342` Sealed Test):** Causal memory + kinematics (`cv_physics_hgb` AP `0.5261`) substantially outperforms memoryless ego-view (`visible_only_hgb` AP `0.5060`), and `hybrid_ssl_rel_hgb` reaches AP `0.5280` (`ΔAP = +0.0018` [-0.0189, +0.0220] overall; `+0.0074` [-0.0232, +0.0375] on hidden threats).

## Next Recommended Step
1. **Learn Causal Pose-Scan Priors When Pose Is Unobserved:** Train a lightweight causal head-orientation / active-scanning predictor from trajectory kinematics + ball bearing on `1925299` so matches without 3D pose cameras inherit realistic pre-pass scanning FoV rather than naive movement-heading FoV.
2. **Consolidate Publication & Researcher Handover:** Merge the clean handover documentation and standalone summary tables once branch/PR integration is approved.
