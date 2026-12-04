# Goalkeeper First-Move Research Closeout (Nov?Dec 2026)

This directory archives the public aggregate reports and tables across the complete post-release goalkeeper research arc:

1. **Real-Geometry Approach Cutoff (`gk_v2_real_geometry_addendum.md`):** `0.00/100` real M02 hindsight headroom; `-0.004 [-0.022, +0.011]` per 100 learned vs CV on `1,679` held semi-synthetic scenes.
2. **Earlier Pass-Release Cutoff (`gk_v3_release_time_report.md`):** `+0.00/100` M02 hindsight headroom (`1/30` dev scenes decision-sensitive).
3. **Dedicated DFL Shot-Stopping Benchmark (`gk_shot_stopping_*`):** Linked `22/26` M02 shots (`5/6` saves/goals), but exact 3D cylinder replay matched `6/28` (`21.4%`) fit and `1/5` (`20.0%`) M02 outcomes, with `0.0/100` hindsight headroom over `shot_line`.
4. **Metrica 3-Game External Replication (`gk_metrica_external_*`):** `15` linked saves/goals across 3 games; `7/15` 2D ground-plane replay match and `0.0/100` hindsight headroom over `shot_line`.
5. **3D Factual-Validation Gate (`gk_factual_validation_gate_*`):** Confirmed `100%` ball-Z and keeper-XY coverage on open DFL matches (`M01/M02/M03/M05/M07`; `M04/M06` kept strictly closed), proving simulator physics rather than missing 3D coordinates blocked counterfactual evaluation.

Reusable isolated source and tests (`87` passing focused tests) are preserved in `../../docs/codex_takeover/patches/gk_cumulative_vs_34c9d20.patch` and unpacked on branch `codex/goalkeeper-and-pose-ssl-complete`.
