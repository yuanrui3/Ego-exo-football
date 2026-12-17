# Outfield passing research · 8–17 December 2026

**Can a pass open up the next move without giving the ball away?** In 16 new World Cup games the proposed receiver was associated with more possession after five seconds. The main test of attacking progress remained inconclusive. The supported tracking baseline and coaching verdict stay unchanged.

[Phase 3 report](phase3/report.md) · [Validation by game](phase3/validation.md) · [Development](phase3/development.md) · [What the safety rule excluded](phase3/diagnostics.md) · [Protocol](phase3/protocol.md)

## What the player did

In 469 open-play decisions where the two rules disagreed, the passer tried the original low-risk option 163 times, the tactical alternative 98 times and another teammate 208 times. The comparison uses the first two groups. Every observed outcome belongs to the pass that was actually attempted.

| Outcome in validation | Original | Alternative | Adjusted difference in percentage points, 95% interval |
|---|---:|---:|---:|
| Gained at least 10 m and retained possession or shot | 25/163 | 20/98 | +2.9 [−9.7, +14.9] |
| Retained possession or shot | 112/163 | 76/98 | +13.8 [+2.8, +25.4] |
| First pass incomplete | 11/163 | 5/98 | −1.0 [−7.0, +5.1] |
| Receiver completed a qualifying onward pass | 12/163 | 15/98 | +8.0 [−3.4, +17.5] |

The adjustments use match, pitch position, defender pressure and structure, original risk and both option lengths. The possession finding weakened with stricter synchronization or an earlier cutoff. The upper uncertainty bound for extra incomplete passes narrowly exceeded the five-point tolerance. Two fixtures lost a half to timestamp inconsistencies. These are observational estimates, and the outcome of an unplayed pass remains unknown.

**Next research question.** Does the tactical score predict a completed forward pass to a third player beyond the information in pass length and forward direction? No new test of that question is included here.

## Evidence leading to Phase 3

| Question | What we learned |
|---|---|
| Can 2D tracking recover head direction? | [Pose evaluation](ego_scan_prior_20261208T040349Z/scientific_report.md) reduced median moving-player error from 36.57° to 13.39° on one pose holdout. The estimate remains a proxy for where players look. |
| Does predicted head direction help rank incompletions? | After [one external fixture](outfield_fresh_match_20261208T044550Z/scientific_report.md), the [next seven A-League matches](outfield_remaining_20261208T045439Z/scientific_report.md) gained 2.47 average-precision points on average. [Senegal–Netherlands](pff_match_check_3812/frozen_match_report.md) did not confirm a gain at either cutoff. |
| When should the model stay quiet? | [Discounting older observations](stale_lane_replay/report.md) failed. The [raw margin rule](raw_margin_external/report.md) issued 1,971 recommendations in 3,948 decisions. See the [single fixture](raw_margin_match_2006363/report.md), [same-decision ranking](raw_margin_external/quiz_wording_replay.md) and [actual attempts](raw_margin_external/observed_passes.md). |
| Is the defender there before the ball? | [Ball timing](lane_timing/report.md) improved discrimination across seven games and missed the separate fixture criterion. A [24-pass timing check](contact_audit_2006229/ball_timing.json) estimated 20 contacts from tracking. No contact was independently verified on video. |
| What do memory and pressure add? | The [December 14 audit](research_20261214/report.md) checked model provenance, observation timing, defender memory and receiver selection. [Receiver context](receiver_value/report.md) and [pass tradeoffs](pass_tradeoffs/report.md) showed how seeking progression can reduce immediate clearance. |
| What happens when two lanes look equally safe? | [Comparing pairs](safe_pass_pairs/report.md) yielded 59 examples with a unique forward route. In [length and arrival sensitivity tests](pass_research/report.md), only 12 of those 59 retained that distinction across four definitions. |
| Does the geometry transfer to other matches? | The [A-League safety study](arrival_safety/report.md) and [seven World Cup games](external_pff/report.md) supported the simpler 0.8-second comparison for lane geometry. Phase 3 then tested recorded outcomes. |

## Split history

- The [December 3 release](../pose_pass_ssl_20261203/scientific_report.md) retains its original six fitting, three development and three previously scored test matches. The later one-plus-seven A-League fixtures have now been used. Subsequent analyses on them are replays.
- PFF 3812 served as the initial transfer check. The seven fixtures 3813–3819 were external for lane geometry and development for Phase 3. The 16 [validation matches](phase3/sizes.json) were selected before examining those outcomes. Match IDs and digest checks are recorded in the [study lock](phase3/lock.json) and [results](phase3/validation.json).
- As of this snapshot 40 World Cup games remain untouched. The proposed allocation is 16 for a subsequent study and 24 for final evaluation. Neither group has been opened for this work.

## Check the publication without match files

From the repository root, run the following commands with Python 3.11 or later. The first uses the standard library. The tests also require NumPy.

```sh
python results/outfield_pass_20261217/verify_public.py
python tests/test_outfield_pass_public.py
```

The verifier checks the public orientation and Phase 3 source digests, sample separation, match-level counts, raw contrasts, decision criteria and tables. The tests exercise synthetic possession sequences, timing boundaries and clustered adjustment. Re-estimating adjusted effects or confidence intervals requires private attempt records.

To run 68 synthetic checks across the older studies and Phase 3, use the research dependencies including pytest, NumPy, SciPy, scikit-learn, joblib and PyTorch.

```sh
python results/outfield_pass_20261217/check_methods.py
```

This runner creates a temporary copy of the original directory layout using the repository's pose code and public split specification. It runs two batches to isolate modules with the same names. No match downloads, model checkpoints or GPU are required.

## What is included

The folder preserves the relative names of the research directories and the original source bytes used by locked checks. Historical scripts are independent experiments. Several use identically named modules or load local archives on import. Run each from its own study environment. The [Phase 3 reproduction notes](phase3/README.md) and earlier commands describe the original research workspace and its existing prerequisites.

The public snapshot includes analysis code, aggregate tables, protocols and integrity receipts. It excludes raw data, tracking trajectories, pass-level exports, individual examples, participant responses, model files, fitted parameter arrays and the authenticated download utilities. Selected older summaries omit individual records, fitted parameters or workstation metadata. Their published files cannot substitute for original local artifacts in hash-locked replay commands. Original digests are retained for provenance. The [pose pipeline](../../src/pose_pass_ssl/) supplies the earlier observation and scoring code.

Source data came from SkillCorner, PySport and PFF FC. See the [PFF study notes](external_pff/README.md) for the release and specifications. No new release model was trained for Phase 3.
