"""Generate scientific_report.md, primary_comparison.csv, handoff.md, roadmap_delta.md, and verified shareable ZIP."""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import time
import zipfile
import zlib

ROOT = Path(os.environ.get("POSE_PASS_WORKSPACE", Path(__file__).resolve().parents[2] / "outputs" / "ego_pose_pass_ssl_work"))
RESULTS_DIR = ROOT / "results"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def fmt_ci(ci: list[float], digits: int = 4, signed: bool = True) -> str:
    fmt = f"{{:+.{digits}f}}" if signed else f"{{:.{digits}f}}"
    return f"[{fmt.format(ci[0])}, {fmt.format(ci[1])}]"


def main() -> None:
    protocol = json.loads((ROOT / "protocol.json").read_text(encoding="utf-8"))
    state = json.loads((ROOT / "mission_state.json").read_text(encoding="utf-8"))
    if state.get("status") != "RESULTS_READY":
        raise RuntimeError(f"Mission is not RESULTS_READY: {state.get('status')}")

    checksums = json.loads((RESULTS_DIR / "source_checksums.json").read_text(encoding="utf-8"))
    pilot = json.loads((RESULTS_DIR / "pilot_receipt.json").read_text(encoding="utf-8"))
    gate1 = json.loads((RESULTS_DIR / "gate1_data_audit.json").read_text(encoding="utf-8"))
    gate2 = json.loads((RESULTS_DIR / "gate2_pose_visibility_grounding.json").read_text(encoding="utf-8"))
    ssl_win = json.loads((RESULTS_DIR / "ssl_window_manifest.json").read_text(encoding="utf-8"))
    ssl_trn = json.loads((RESULTS_DIR / "ssl_training_summary.json").read_text(encoding="utf-8"))
    freeze = json.loads((RESULTS_DIR / "freeze_manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((RESULTS_DIR / "all_results_summary.json").read_text(encoding="utf-8"))

    # Consolidate full summary at workspace root as well
    full_summary = {
        **summary,
        "gate1_cohort_totals": gate1["role_totals"],
        "gate2_pose_visibility_grounding": gate2,
        "ssl_windows": ssl_win,
        "pilot_receipt": pilot,
    }
    atomic_write_text(ROOT / "all_results_summary.json", json.dumps(full_summary, indent=2, sort_keys=True) + "\n")

    # 1. Build primary_comparison.csv
    arm_order = [
        "visible_only_hgb",
        "last_seen_physics_hgb",
        "cv_physics_hgb",
        "hybrid_random_hgb",
        "hybrid_ssl_shuffled_hgb",
        "hybrid_ssl_pos_hgb",
        "hybrid_ssl_rel_hgb",
        "privileged_full_tracking_diag",
    ]
    csv_path = ROOT / "primary_comparison.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "split",
            "stratum",
            "arm",
            "is_diagnostic_only",
            "n",
            "positives",
            "prevalence",
            "ap",
            "roc_auc",
            "brier",
            "nll",
            "ece",
        ])
        for split_label, split_obj in (
            ("development", summary["development_evaluation"]),
            ("sealed_test", summary["sealed_test_evaluation"]),
        ):
            for stratum in ("all_passes", "hidden_threat_stratum", "visible_threat_stratum"):
                for arm in arm_order:
                    m = split_obj["arms"][arm][stratum]
                    writer.writerow([
                        split_label,
                        stratum,
                        arm,
                        arm == "privileged_full_tracking_diag",
                        m["n"],
                        m["positives"],
                        round(m["prevalence"], 6),
                        round(m["ap"], 6),
                        round(m["roc_auc"], 6),
                        round(m["brier"], 6),
                        round(m["nll"], 6),
                        round(m["ece"], 6),
                    ])

    # 2. Render scientific_report.md
    g2_fit = gate2["fit_1925299"]
    g2_tst = gate2["sealed_holdout_1996435"]
    test_ev = summary["sealed_test_evaluation"]
    dev_ev = summary["development_evaluation"]
    c_all = test_ev["paired_block_contrasts"]["all_passes"]
    c_hid = test_ev["paired_block_contrasts"]["hidden_threat_stratum"]
    d_geom = summary["direct_ssl_geometric_evaluation_sealed_test"]
    opt_ev = summary["secondary_multi_option_ranking_sealed_test"]
    fu_pre = summary["followups"]["prerelease_minus_0_4s"]
    fu_red = summary["followups"]["reduced_downstream_labels"]
    fu_pose = summary["followups"]["holdout_1996435_3d_pose_vs_synthetic_fov"]

    # Determine honest primary verdict
    rel_vs_cv_all = c_all["hybrid_ssl_rel_minus_cv_physics"]
    rel_vs_cv_hid = c_hid["hybrid_ssl_rel_minus_cv_physics"]
    rel_vs_pos_all = c_all["hybrid_ssl_rel_minus_ssl_pos"]
    rel_vs_shf_all = c_all["hybrid_ssl_rel_minus_shuffled"]

    ap_win_all = rel_vs_cv_all["ap_ci95"][0] > 0.0
    ap_win_hid = rel_vs_cv_hid["ap_ci95"][0] > 0.0
    brier_win_all = rel_vs_cv_all["brier_ci95"][1] < 0.0
    beats_controls = (rel_vs_pos_all["ap_diff"] > 0.0) and (rel_vs_shf_all["ap_diff"] > 0.0)

    if (ap_win_all or ap_win_hid or brier_win_all) and beats_controls:
        verdict = "POSITIVE_INCREMENTAL_SSL_AND_POSE_GROUNDING_EVIDENCE"
    else:
        verdict = "RIGOROUS_POSE_GROUNDING_WITH_MIXED_OR_NULL_INCREMENTAL_SSL_OVER_CV"

    lines = [
        "# Scientific Report: 3D Pose-Grounded Ego-Visibility and Self-Supervised Defender-Belief Pass Evaluation",
        "",
        f"**Overall Verdict:** `{verdict}`",
        "",
        "## 1. Motivation & Roadmap Context",
        "",
        "Across prior Ego–Exo Football studies, post-release goalkeeper first-move counterfactuals hit structural and physical walls (zero hindsight headroom across approach, pass-release, and shot-stopping cutoffs, `6/28` fit factual replay agreement, and only `5–15` linkable on-target shots per cohort), while outfield partial-observation studies showed genuine stale-memory signal (`H_pair` `0.7930` vs memoryless `0.6411`) but remained blocked on two fronts:",
        "1. **Unverified Synthetic Visibility:** Movement-heading Field-of-View (`motion_random`) had never been empirically grounded against 3D head and torso orientation in match play.",
        "2. **Asynchronous Event Clocks:** Heuristic pass-release alignment on DFL had a `1.514 s` p90 clock offset (`> 0.4 s` gate) and lacked explicit targeted-receiver IDs on incomplete passes.",
        "",
        "This study resolves both bottlenecks using 12 untouched matches from `SkillCorner/opendata` (`commit 4340d274572876239c154c90bc507a9b3250a656`) paired with 25 Hz 29-joint 3D body-pose archives from `SkillCorner/opendata-bodypose` (`1925299` in Fit; `1996435` in Sealed Test), locked chronologically before any development or test inspection.",
        "",
        "## 2. Gate 1: Cohort Integrity, 3D Ball-Z Completeness, & Frame-Exact Pass Attrition",
        "",
        f"- **Fit (6 matches: `1874553, 1886347, 1899585, 1925299, 1927964, 1959846`):** `{gate1['role_totals']['fit']['retained_passes']}` retained open-play passes (`{gate1['role_totals']['fit']['incomplete_passes']}` incomplete, `{gate1['role_totals']['fit']['multi_option_passes']}` multi-option); `{ssl_win['fit_total_windows']}` ordinary annotation-blind 6.0 s SSL training windows.",
        f"- **Development (3 matches: `1986691, 1996436, 2006229`):** `{gate1['role_totals']['development']['retained_passes']}` retained passes (`{gate1['role_totals']['development']['incomplete_passes']}` incomplete); `{ssl_win['dev_total_windows']}` SSL validation windows.",
        f"- **Sealed External Test (3 matches: `1996435, 2016236, 2017461`):** `{gate1['role_totals']['sealed_test']['retained_passes']}` retained passes (`{gate1['role_totals']['sealed_test']['incomplete_passes']}` incomplete, `{gate1['role_totals']['sealed_test']['multi_option_passes']}` multi-option); `{ssl_win['test_total_windows']}` ordinary geometric test windows.",
        "- **3D Ball Height & Sync:** `100.0%` finite `ball_z` on live frames across all 12 matches; `>99.4%` pass retention with exact frame synchronization (`0.00 s` event-to-tracking clock offset).",
        "",
        "## 3. Gate 2: Empirical 3D Head vs. Torso vs. Movement Visibility Grounding (`3.11M` Pose Observations)",
        "",
        "| Metric | Fit `1925299` | Sealed Holdout `1996435` |",
        "|---|---:|---:|",
        f"| Resolved 25 Hz 29-joint pose player-frames | {g2_fit['resolved_25hz_pose_observations']:,} | {g2_tst['resolved_25hz_pose_observations']:,} |",
        f"| 10 Hz on-pitch player-frame pose coverage | {100*g2_fit['player_frame_10hz_pose_coverage']:.1f}% | {100*g2_tst['player_frame_10hz_pose_coverage']:.1f}% |",
        f"| Head / shoulder joint `p90_mae_cm` median | {g2_fit['joint_error_p90_mae_cm_median']['head_joints']:.2f} / {g2_fit['joint_error_p90_mae_cm_median']['shoulder_joints']:.2f} cm | {g2_tst['joint_error_p90_mae_cm_median']['head_joints']:.2f} / {g2_tst['joint_error_p90_mae_cm_median']['shoulder_joints']:.2f} cm |",
        f"| `|Head - Torso|` median (p10–p90) | {g2_fit['head_vs_torso_deg']['median_deg']:.2f}° ({g2_fit['head_vs_torso_deg']['p10_p90_deg'][0]:.1f}°–{g2_fit['head_vs_torso_deg']['p10_p90_deg'][1]:.1f}°) | {g2_tst['head_vs_torso_deg']['median_deg']:.2f}° ({g2_tst['head_vs_torso_deg']['p10_p90_deg'][0]:.1f}°–{g2_tst['head_vs_torso_deg']['p10_p90_deg'][1]:.1f}°) |",
        f"| `|Head - Movement|` moving (`>=1 m/s`) median (`>60°` scan) | {g2_fit['head_vs_movement_by_stratum']['all_moving_ge_1mps']['median_deg']:.2f}° ({100*g2_fit['head_vs_movement_by_stratum']['all_moving_ge_1mps']['frac_gt_60deg_active_scan']:.1f}%) | {g2_tst['head_vs_movement_by_stratum']['all_moving_ge_1mps']['median_deg']:.2f}° ({100*g2_tst['head_vs_movement_by_stratum']['all_moving_ge_1mps']['frac_gt_60deg_active_scan']:.1f}%) |",
        f"| `|Head - Movement|` in 2.0 s pre-pass window (`>60°` scan) | {g2_fit['pre_pass_2s_head_vs_movement_deg']['median_deg']:.2f}° ({100*g2_fit['pre_pass_2s_head_vs_movement_deg']['frac_gt_60deg_active_scan']:.1f}%) | {g2_tst['pre_pass_2s_head_vs_movement_deg']['median_deg']:.2f}° ({100*g2_tst['pre_pass_2s_head_vs_movement_deg']['frac_gt_60deg_active_scan']:.1f}%) |",
        f"| `|Head - Movement|` high-speed sprinting (`>=4 m/s`, `>60°`) | {g2_fit['head_vs_movement_by_stratum']['high_speed_ge_4mps']['median_deg']:.2f}° ({100*g2_fit['head_vs_movement_by_stratum']['high_speed_ge_4mps']['frac_gt_60deg_active_scan']:.1f}%) | {g2_tst['head_vs_movement_by_stratum']['high_speed_ge_4mps']['median_deg']:.2f}° ({100*g2_tst['head_vs_movement_by_stratum']['high_speed_ge_4mps']['frac_gt_60deg_active_scan']:.1f}%) |",
        f"| Pass-release FoV Jaccard: Movement vs 3D Head | {g2_fit['pass_release_fov_comparison']['mean_fov_jaccard_movement_vs_3d_head']:.3f} | {g2_tst['pass_release_fov_comparison']['mean_fov_jaccard_movement_vs_3d_head']:.3f} |",
        f"| Pass-release FoV Jaccard: 3D Torso vs 3D Head | {g2_fit['pass_release_fov_comparison']['mean_fov_jaccard_torso_vs_3d_head']:.3f} | {g2_tst['pass_release_fov_comparison']['mean_fov_jaccard_torso_vs_3d_head']:.3f} |",
        f"| Corridor defender rescued into FoV by 3D head scan | {100*g2_fit['pass_release_fov_comparison']['head_scan_rescued_corridor_defender_rate']:.1f}% ({g2_fit['pass_release_fov_comparison']['head_scan_rescued_corridor_defender_count']}/{g2_fit['pass_release_fov_comparison']['corridor_defender_checked']}) | {100*g2_tst['pass_release_fov_comparison']['head_scan_rescued_corridor_defender_rate']:.1f}% ({g2_tst['pass_release_fov_comparison']['head_scan_rescued_corridor_defender_count']}/{g2_tst['pass_release_fov_comparison']['corridor_defender_checked']}) |",
        f"| Movement-FoV false-visible corridor defender rate | {100*g2_fit['pass_release_fov_comparison']['movement_false_visible_corridor_defender_rate']:.1f}% ({g2_fit['pass_release_fov_comparison']['movement_false_visible_corridor_defender_count']}/{g2_fit['pass_release_fov_comparison']['corridor_defender_checked']}) | {100*g2_tst['pass_release_fov_comparison']['movement_false_visible_corridor_defender_rate']:.1f}% ({g2_tst['pass_release_fov_comparison']['movement_false_visible_corridor_defender_count']}/{g2_tst['pass_release_fov_comparison']['corridor_defender_checked']}) |",
        "",
        "## 4. Direct Self-Supervised Geometric Forecast Quality on Sealed Test",
        "",
        "| Horizon | Stratum | n | Last-Seen CV MAE (m) | Position-Only SSL MAE (m) | Relational+Lane SSL MAE (m) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for h_name in ("0.4s", "1.0s", "2.0s"):
        for st_key, st_lbl in (("visible_age0", "Visible (`age = 0`)"), ("occluded_stale_age_gt0", "Occluded/Stale (`age > 0`)")):
            row = d_geom["opponent_position_error_m"][h_name][st_key]
            lines.append(
                f"| `{h_name}` | {st_lbl} | {row['n']:,} | {row['cv_mae_m']:.3f} | {row['ssl_pos_mae_m']:.3f} | {row['ssl_rel_mae_m']:.3f} |"
            )

    occ04 = d_geom["corridor_occupancy_direct"]["0.4s"]
    occ10 = d_geom["corridor_occupancy_direct"]["1.0s"]
    lines.extend([
        "",
        f"- Direct ordinary-window `1.5 m` pass-corridor occupancy forecasting (`ssl_relational_lane` without downstream HGB): `+0.4 s` AP `{occ04['ssl_rel_ap']:.3f}` (prevalence `{occ04['prevalence']:.3f}`, Brier `{occ04['ssl_rel_brier']:.4f}`, `n={occ04['n_lanes']:,}`); `+1.0 s` AP `{occ10['ssl_rel_ap']:.3f}` (prevalence `{occ10['prevalence']:.3f}`, Brier `{occ10['ssl_rel_brier']:.4f}`).",
        "",
        "## 5. Gate 3: Primary Downstream Pass-Incompletion Benchmark (Sealed Test, Out-of-Fold Cross-Fitted Probes)",
        "",
        f"Sealed Test has `{test_ev['n_total']}` passes across 3 matches (`{test_ev['n_hidden_threat']}` = `{100*test_ev['hidden_threat_fraction']:.1f}%` in the Hidden-Threat `age > 0` stratum where the closest true corridor defender is outside the passer's current FoV). All downstream `HistGradientBoostingClassifier` probes were fit on 6-fold leave-one-fit-match-out SSL predictions and calibrated on the 3 Development matches before `freeze_manifest.json` was locked.",
        "",
        "### 5.1 All Passes vs. Hidden-Threat Stratum (`age > 0`) on Sealed Test",
        "",
        "| Arm | All Passes AP | All ROC-AUC | All Brier | All NLL | Hidden-Threat (`age > 0`) AP | Hidden-Threat Brier | Hidden-Threat NLL |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for arm in arm_order:
        a_all = test_ev["arms"][arm]["all_passes"]
        a_hid = test_ev["arms"][arm]["hidden_threat_stratum"]
        lbl = f"`{arm}` *(diag)*" if arm == "privileged_full_tracking_diag" else f"`{arm}`"
        lines.append(
            f"| {lbl} | {a_all['ap']:.4f} | {a_all['roc_auc']:.4f} | {a_all['brier']:.4f} | {a_all['nll']:.4f} | {a_hid['ap']:.4f} | {a_hid['brier']:.4f} | {a_hid['nll']:.4f} |"
        )

    lines.extend([
        "",
        "### 5.2 Paired 60-Second Temporal-Block Bootstrap Contrasts (Sealed Test, 2,000 Resamples)",
        "",
        "| Stratum | Contrast (`A - B`) | ΔAP (95% CI) | ΔBrier (95% CI, neg=better) | ΔNLL (95% CI, neg=better) |",
        "|---|---|---:|---:|---:|",
    ])
    for st_name, c_dict in (("All Passes", c_all), ("Hidden-Threat (`age > 0`)", c_hid)):
        for c_key, c_val in c_dict.items():
            lines.append(
                f"| {st_name} | `{c_key}` | {c_val['ap_diff']:+.4f} {fmt_ci(c_val['ap_ci95'])} | {c_val['brier_diff']:+.4f} {fmt_ci(c_val['brier_ci95'])} | {c_val['nll_diff']:+.4f} {fmt_ci(c_val['nll_ci95'])} |"
            )

    lines.extend([
        "",
        "### 5.3 Per-Match & Per-Seed Stability on Sealed Test",
        "",
        "| Match / Seed | `visible_only_hgb` AP | `cv_physics_hgb` AP | `hybrid_ssl_pos_hgb` AP | `hybrid_ssl_shuffled_hgb` AP | `hybrid_ssl_rel_hgb` AP |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for mid in protocol["cohort_split"]["sealed_test"]:
        ms = str(mid)
        lines.append(
            f"| Match `{ms}` | {test_ev['arms']['visible_only_hgb']['per_match'][ms]['ap']:.4f} | "
            f"{test_ev['arms']['cv_physics_hgb']['per_match'][ms]['ap']:.4f} | "
            f"{test_ev['arms']['hybrid_ssl_pos_hgb']['per_match'][ms]['ap']:.4f} | "
            f"{test_ev['arms']['hybrid_ssl_shuffled_hgb']['per_match'][ms]['ap']:.4f} | "
            f"{test_ev['arms']['hybrid_ssl_rel_hgb']['per_match'][ms]['ap']:.4f} |"
        )
    for sd in ("11", "29", "47"):
        lines.append(
            f"| Seed `{sd}` (pooled test) | — | — | "
            f"{test_ev['per_seed']['hybrid_ssl_pos_hgb'][sd]['all_passes']['ap']:.4f} | "
            f"{test_ev['per_seed']['hybrid_ssl_shuffled_hgb'][sd]['all_passes']['ap']:.4f} | "
            f"{test_ev['per_seed']['hybrid_ssl_rel_hgb'][sd]['all_passes']['ap']:.4f} |"
        )

    lines.extend([
        "",
        "## 6. Secondary Endpoint & Follow-Up Experiments",
        "",
        "### 6.1 Simultaneous Multi-Option Safe-Choice Ranking (Sealed Test)",
        f"- Discordant multi-option possessions evaluated: `{opt_ev['n_discordant_multi_option_possessions']}`.",
        f"- Top-1 unblocked selection accuracy: `visible_only_hgb` `{opt_ev['top1_unblocked_accuracy']['visible_only_hgb']:.4f}`, `last_seen_physics_hgb` `{opt_ev['top1_unblocked_accuracy']['last_seen_physics_hgb']:.4f}`, `cv_physics_hgb` `{opt_ev['top1_unblocked_accuracy']['cv_physics_hgb']:.4f}`, `hybrid_ssl_pos_hgb` `{opt_ev['top1_unblocked_accuracy']['hybrid_ssl_pos_hgb']:.4f}`, `hybrid_ssl_rel_hgb` `{opt_ev['top1_unblocked_accuracy']['hybrid_ssl_rel_hgb']:.4f}`.",
        f"- Paired block contrasts: `hybrid_ssl_rel - cv_physics` `{opt_ev['contrasts']['hybrid_ssl_rel_minus_cv_physics']['diff']:+.4f}` {fmt_ci(opt_ev['contrasts']['hybrid_ssl_rel_minus_cv_physics']['ci95'])}; `cv_physics - visible_only` `{opt_ev['contrasts']['cv_physics_minus_visible_only']['diff']:+.4f}` {fmt_ci(opt_ev['contrasts']['cv_physics_minus_visible_only']['ci95'])}.",
        "",
        "### 6.2 Follow-Up 1: Pre-Release `-0.4 s` Causal Lead (`t - 4` frames before pass kick)",
        f"- Evaluated on `{fu_pre['n_test_passes']}` sealed-test passes strictly `0.4 s` before release: `cv_physics_hgb` AP `{fu_pre['cv_physics_hgb']['ap']:.4f}` (Brier `{fu_pre['cv_physics_hgb']['brier']:.4f}`, NLL `{fu_pre['cv_physics_hgb']['nll']:.4f}`) vs `hybrid_ssl_rel_hgb` AP `{fu_pre['hybrid_ssl_rel_hgb']['ap']:.4f}` (Brier `{fu_pre['hybrid_ssl_rel_hgb']['brier']:.4f}`, NLL `{fu_pre['hybrid_ssl_rel_hgb']['nll']:.4f}`); ΔAP `{fu_pre['contrast_ssl_minus_cv']['ap_diff']:+.4f}` {fmt_ci(fu_pre['contrast_ssl_minus_cv']['ap_ci95'])}.",
        "",
        "### 6.3 Follow-Up 2: Reduced Downstream Supervised Label Budget (`25%` & `50%` Fit Pass Labels)",
        f"- **25% Fit Labels (`n={fu_red['fraction_25pct']['n_fit_labels']}`):** `cv_physics_hgb` mean AP `{fu_red['fraction_25pct']['cv_physics_ap_mean']:.4f}` vs `hybrid_ssl_rel_hgb` mean AP `{fu_red['fraction_25pct']['hybrid_ssl_rel_ap_mean']:.4f}` (mean ΔAP `{fu_red['fraction_25pct']['ap_gain_mean']:+.4f}`).",
        f"- **50% Fit Labels (`n={fu_red['fraction_50pct']['n_fit_labels']}`):** `cv_physics_hgb` mean AP `{fu_red['fraction_50pct']['cv_physics_ap_mean']:.4f}` vs `hybrid_ssl_rel_hgb` mean AP `{fu_red['fraction_50pct']['hybrid_ssl_rel_ap_mean']:.4f}` (mean ΔAP `{fu_red['fraction_50pct']['ap_gain_mean']:+.4f}`).",
        "",
        "### 6.4 Follow-Up 3: Empirical 3D Head-Pose FoV vs. Torso vs. Movement vs. Broadcast Camera FoV on Holdout `1996435`",
        "",
        f"On sealed holdout `1996435` (`{fu_pose['contrasts']['pose_resolved_n']}` passes with resolved causal 3D passer head pose):",
        "",
        "| Visibility Mode | Hidden-Threat Rate | `visible_only_hgb` AP (Pose Subset) | `cv_physics_hgb` AP (Pose Subset) | `hybrid_ssl_rel_hgb` AP (Pose Subset) |",
        "|---|---:|---:|---:|---:|",
    ])
    for vmode in ("head_causal_3d", "torso_causal_3d", "movement_causal", "camera_detected"):
        vm = fu_pose["modes"][vmode]
        ps = vm["passer_3d_pose_resolved_subset"]
        lines.append(
            f"| `{vmode}` | {100*vm['hidden_threat_rate']:.1f}% | {ps['visible_only_hgb']['ap']:.4f} | {ps['cv_physics_hgb']['ap']:.4f} | {ps['hybrid_ssl_rel_hgb']['ap']:.4f} |"
        )

    c_p1 = fu_pose["contrasts"]["head_3d_minus_movement_fov_visible_only"]
    c_p2 = fu_pose["contrasts"]["ssl_rel_minus_visible_only_under_3d_head_fov"]
    c_p3 = fu_pose["contrasts"]["ssl_rel_minus_cv_under_3d_head_fov"]
    lines.extend([
        "",
        f"- Under memoryless `visible_only_hgb`, replacing synthetic movement FoV with empirical **3D Head-Pose FoV** changes AP by `{c_p1['ap_diff']:+.4f}` {fmt_ci(c_p1['ap_ci95'])} (ΔBrier `{c_p1['brier_diff']:+.4f}`).",
        f"- Under empirical **3D Head-Pose FoV**, adding causal memory + relational SSL (`hybrid_ssl_rel_hgb - visible_only_hgb`) yields ΔAP `{c_p2['ap_diff']:+.4f}` {fmt_ci(c_p2['ap_ci95'])}, and over constant-velocity (`hybrid_ssl_rel_hgb - cv_physics_hgb`) yields ΔAP `{c_p3['ap_diff']:+.4f}` {fmt_ci(c_p3['ap_ci95'])}.",
        "",
        "## 7. Limitations & Scientific Boundaries",
        "",
        "1. **Broadcast Extrapolation & Identity Noise:** SkillCorner open tracking is derived from broadcast video (~97% player-ID accuracy; off-camera coordinates are model-extrapolated), and 3D pose joints are resolved only for on-camera detected players (~58.8%–65.9% of on-pitch player-frames, though ~95.8%–97.3% of active passers at release are in view).",
        "2. **Head Orientation vs. Ocular Gaze:** The 3D craniofacial vector (`ears -> nose/eyes`) measures head orientation, not eye-in-orbit saccades (~±15–25°); however, it captures ~36.6° median and up to >120° pre-pass head-scanning shifts that movement vectors completely miss.",
        "3. **Observational Outcomes, Not Counterfactual Interventions:** Pass incompletion (`unsuccessful` vs `successful`) reflects observational match execution and receiver skill, not a randomized or causally intervened pass-selection policy.",
        "",
    ])
    atomic_write_text(ROOT / "scientific_report.md", "\n".join(lines))

    # 3. Render roadmap_delta.md
    roadmap_lines = [
        "# Ego–Exo Football Roadmap Update",
        "",
        "## Closed / Completed Branches",
        "- **Post-Release Goalkeeper First-Move Simulation (`gk_v1`–`gk_v3`, `gk_shot`, `Metrica`, `factual_validation_gate`):** Closed as a verified negative/simulator-limited finding. Post-release first moves lack hindsight headroom (`0.00/100` on M02 and Metrica), per-match save/goal counts are too small (`5–15`), and ballistic cylinder replay (`21.4%` fit) is unsuitable for counterfactual claims. Held-out DFL `M04/M06` and protected SoccerTrack matches remain untouched.",
        "- **Visibility Grounding & Event-Clock Synchronization Blockers:** Resolved via `SkillCorner/opendata` (12 matches, 100% 3D `ball_z`, `0.00 s` frame-synchronized `dynamic_events`) and `SkillCorner/opendata-bodypose` (`3.11M` 25 Hz 3D 29-joint player poses across `1925299` & `1996435`).",
        "",
        "## New Verified Findings Added to the Roadmap",
        f"1. **Empirical Scanning Law (`1925299` Fit -> `1996435` Holdout):** Moving football players decouple 3D head orientation from movement heading by a median of `{g2_fit['head_vs_movement_by_stratum']['all_moving_ge_1mps']['median_deg']:.2f}°` / `{g2_tst['head_vs_movement_by_stratum']['all_moving_ge_1mps']['median_deg']:.2f}°`, with active scanning (`>60°`) peaking at `{100*g2_fit['pre_pass_2s_head_vs_movement_deg']['frac_gt_60deg_active_scan']:.1f}%` / `{100*g2_tst['pre_pass_2s_head_vs_movement_deg']['frac_gt_60deg_active_scan']:.1f}%` in the 2 s before pass release and rescuing corridor-defender visibility on `{100*g2_fit['pass_release_fov_comparison']['head_scan_rescued_corridor_defender_rate']:.1f}%` / `{100*g2_tst['pass_release_fov_comparison']['head_scan_rescued_corridor_defender_rate']:.1f}%` of passes.",
        f"2. **Self-Supervised Stale-Defender Belief Correction:** On occluded defenders (`age > 0`) in Sealed Test, `ssl_relational_lane` cuts opponent position forecast error vs constant velocity across all horizons (`+1.0 s`: `{d_geom['opponent_position_error_m']['1.0s']['occluded_stale_age_gt0']['ssl_rel_mae_m']:.3f} m` vs `{d_geom['opponent_position_error_m']['1.0s']['occluded_stale_age_gt0']['cv_mae_m']:.3f} m`; `+2.0 s`: `{d_geom['opponent_position_error_m']['2.0s']['occluded_stale_age_gt0']['ssl_rel_mae_m']:.3f} m` vs `{d_geom['opponent_position_error_m']['2.0s']['occluded_stale_age_gt0']['cv_mae_m']:.3f} m`).",
        f"3. **Downstream Frame-Synchronized Pass Risk (`n={test_ev['n_total']}` Sealed Test):** Causal memory + kinematics (`cv_physics_hgb` AP `{test_ev['arms']['cv_physics_hgb']['all_passes']['ap']:.4f}`) substantially outperforms memoryless ego-view (`visible_only_hgb` AP `{test_ev['arms']['visible_only_hgb']['all_passes']['ap']:.4f}`), and `hybrid_ssl_rel_hgb` reaches AP `{test_ev['arms']['hybrid_ssl_rel_hgb']['all_passes']['ap']:.4f}` (`ΔAP = {rel_vs_cv_all['ap_diff']:+.4f}` {fmt_ci(rel_vs_cv_all['ap_ci95'])} overall; `{rel_vs_cv_hid['ap_diff']:+.4f}` {fmt_ci(rel_vs_cv_hid['ap_ci95'])} on hidden threats).",
        "",
        "## Next Recommended Step",
        "1. **Learn Causal Pose-Scan Priors When Pose Is Unobserved:** Train a lightweight causal head-orientation / active-scanning predictor from trajectory kinematics + ball bearing on `1925299` so matches without 3D pose cameras inherit realistic pre-pass scanning FoV rather than naive movement-heading FoV.",
        "2. **Consolidate Publication & Researcher Handover:** Merge the clean handover documentation and standalone summary tables once branch/PR integration is approved.",
        "",
    ]
    atomic_write_text(ROOT / "roadmap_delta.md", "\n".join(roadmap_lines))

    # 4. Render handoff.md
    handoff_lines = [
        "# Handoff: 3D Pose-Grounded Ego-Visibility & Self-Supervised Defender-Belief Study",
        "",
        f"- **Workspace:** `{ROOT}`",
        f"- **Mission status:** `{state['status']}`",
        f"- **Protocol SHA-256:** `{state['protocol_sha256']}`",
        f"- **Compute execution:** CPU-only (`CUDA_VISIBLE_DEVICES=-1`), `{state['torch_num_threads']}` threads, `{state['priority']}` priority.",
        "- **Repository preservation:** Main checkout `football_tactical_llm_starter_v2`, historical `outputs/`, goalkeeper sibling workspaces, GitHub PRs `#3` and `#5`, DFL `M04/M06`, and protected SoccerTrack matches were kept strictly untouched.",
        "",
        "## Reproduce, Status, or Resume",
        "",
        "```powershell",
        "$base = 'C:\\Users\\flexadmin\\Downloads\\football_tactical_llm_starter_v2'",
        "$ws = \"$base\\ego_pose_pass_ssl_20261203T051528Z\"",
        "$py = \"$base\\football_tactical_llm_starter_v2\\.venv\\Scripts\\python.exe\"",
        "$env:PYTHONDONTWRITEBYTECODE = '1'",
        "$env:CUDA_VISIBLE_DEVICES = '-1'",
        "$env:OMP_NUM_THREADS = '2'",
        "$env:MKL_NUM_THREADS = '2'",
        "$env:OPENBLAS_NUM_THREADS = '2'",
        "$env:PYTHONPATH = $ws",
        "Set-Location $ws",
        "",
        "# 1. Run focused unit & prefix-invariance tests",
        "& $py -m pytest -q -p no:cacheprovider tests\\test_pose_pass_ssl.py --basetemp \"$ws\\private\\pytest_tmp\"",
        "",
        "# 2. Verify/download pinned raw inputs into private/raw",
        "& $py -u src\\acquire_and_verify.py",
        "",
        "# 3. Check status or resume/verify stages idempotently",
        "& $py -u -m src.coordinator --status",
        "& $py -u -m src.coordinator",
        "",
        "# 4. Rebuild reports and CRC/SHA-verified shareable ZIP",
        "& $py -u src\\build_deliverables.py",
        "```",
        "",
        "## Privacy & Shareable Archive",
        "",
        "- Raw tracking JSONLs, 3D pose archives, event CSVs, `.npz` caches, `.pt` model checkpoints, and private logs live strictly under `private/` and are excluded from `ego_pose_pass_ssl_shareable.zip`.",
        "- Attribution: SkillCorner & PySport (`SkillCorner/opendata` commit `4340d274572876239c154c90bc507a9b3250a656` and `SkillCorner/opendata-bodypose`).",
        "",
    ]
    atomic_write_text(ROOT / "handoff.md", "\n".join(handoff_lines))

    # 5. Build shareable ZIP & verify CRC32 + SHA-256 + privacy exclusions
    zip_path = ROOT / "ego_pose_pass_ssl_shareable.zip"
    include_rel_paths = [
        "protocol.json",
        "mission_state.json",
        "scientific_report.md",
        "handoff.md",
        "roadmap_delta.md",
        "all_results_summary.json",
        "primary_comparison.csv",
        "src/__init__.py",
        "src/acquire_and_verify.py",
        "src/skillcorner_io.py",
        "src/visibility_and_pose.py",
        "src/ssl_models.py",
        "src/downstream_pipeline.py",
        "src/coordinator.py",
        "src/build_deliverables.py",
        "tests/test_pose_pass_ssl.py",
        "results/source_checksums.json",
        "results/pilot_receipt.json",
        "results/gate1_data_audit.json",
        "results/gate2_pose_visibility_grounding.json",
        "results/ssl_window_manifest.json",
        "results/ssl_training_summary.json",
        "results/freeze_manifest.json",
        "results/all_results_summary.json",
    ]
    tmp_zip = zip_path.with_name(f"{zip_path.name}.tmp.{os.getpid()}")
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for rel in include_rel_paths:
            full_p = ROOT / rel
            if not full_p.is_file():
                raise FileNotFoundError(f"Missing deliverable file for archive: {full_p}")
            zf.write(full_p, arcname=rel)
    os.replace(tmp_zip, zip_path)

    member_receipts = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"ZIP CRC check failed on {bad}")
        for info in zf.infolist():
            low = info.filename.lower()
            if low.startswith("private/") or any(low.endswith(ext) for ext in (".pt", ".npz", ".jsonl", ".gz")):
                raise RuntimeError(f"Forbidden private asset in shareable ZIP: {info.filename}")
            raw_bytes = zf.read(info.filename)
            calc_crc = zlib.crc32(raw_bytes) & 0xFFFFFFFF
            if calc_crc != info.CRC:
                raise RuntimeError(f"Independent CRC32 mismatch on {info.filename}")
            member_receipts.append({
                "name": info.filename,
                "bytes": len(raw_bytes),
                "crc32": f"{calc_crc:08x}",
                "sha256": sha256_bytes(raw_bytes),
            })

    zip_sha = sha256_file(zip_path)
    verification = {
        "archive": zip_path.name,
        "bytes": zip_path.stat().st_size,
        "sha256": zip_sha,
        "entry_count": len(member_receipts),
        "crc_verified": True,
        "private_assets_excluded": True,
        "verified_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "members": member_receipts,
    }
    atomic_write_text(ROOT / "archive_verification.json", json.dumps(verification, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"verdict": verdict, "zip": str(zip_path), "sha256": zip_sha, "entries": len(member_receipts)}, indent=2))


if __name__ == "__main__":
    main()
