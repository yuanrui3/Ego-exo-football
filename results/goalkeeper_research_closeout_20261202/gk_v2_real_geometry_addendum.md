# Morning addendum (written after the coordinator exited)

Run `run_20261129T200437Z`, exit code 0, all registered stages done. `results/report.md` is the frozen
one-page report. This addendum interprets it and adds facts that did not exist when the run started:
a system-clock correction and the closing checkout comparison. No recipe, cohort, comparator or gate was
changed. The package was rebuilt from the existing checkpoints by re-entering the same coordinator.
No experiment was re-run.

## What ran

| Stage | Result |
|---|---|
| Episode registry | 7 matches (fit M01/M03/M05/M07, dev M02, held M04/M06) |
| Factual replay | fit, dev and held |
| M02 development | real and semi-synthetic comparisons |
| Freeze | before any held access |
| Held parse and registry | M04/M06 |
| Held semi-synthetic batch | 96/96 blocks, 1,679 scenes |
| Held real policy comparison | **not run**: the frozen gate requires an M02 hindsight gain of at least 3 per 100, and M02 measured 0.00 |

Outcomes were simulated with 16 evaluation draws per scene.

## The three questions

**1. Real goalkeeper opportunities verified from tracking prefixes:** 216 eligible episodes out of 694
detected approaches. All 216 have the full 4 s of future. The other 478 approaches had no reachable opponent.

| Role | Eligible episodes |
|---|---|
| Fit | 123 (M01 30, M03 26, M05 30, M07 37) |
| Development | 27 (M02) |
| Held | 66 (M04 35, M06 31) |

The held count (66) is below the registered 100-episode planning floor. The per-match and per-block floors
were met: 35 and 31 episodes against 25, and 24 and 25 blocks against 10. A held real policy verdict would
therefore have been under-supported even if the gate had opened.

**2. How well the simulator reproduced observed plays:** factual replay used the observed keeper motion for
the first 0.5 s. The simulator was compared on who first became involved with the ball.

| Group | Covered | Simulator agreement | Simple time-to-ball rule (no simulation) | Median timing error on agreements |
|---|---|---|---|---|
| Fit | 115/123 | 0.643 | 0.739 | 0.093 s |
| Development | 23/27 | 0.696 | 0.913 | 0.095 s |
| Held | 61/66 | 0.508 | 0.689 | 0.100 s |

The simple rule reproduced observed first involvement better than the simulator in every group. The
simulator dropped to about half agreement on held matches. Observed involvement is a tracking-proximity proxy,
not provider event data.

**3. Did the learned forecast improve the simulated action choice over constant velocity (CV)?** No.
Values are adverse outcomes prevented per 100 (learned minus CV), with paired 95% intervals.

| Population | Forecast error (ADE), learned vs CV | Decision effect | Same action chosen |
|---|---|---|---|
| Real dev M02 (27) | 3.49 vs 5.41 m | 0.00 [0.00, 0.00] | 96.3% |
| Semi dev M02 (384) | 2.63 vs 3.75 m | +0.05 [0.00, +0.15] | 99.2% |
| Semi held M04/M06 (1,679) | 2.63 vs 3.91 m | −0.004 [−0.022, +0.011] | 99.1% |

In the held semi-synthetic batch, the stress test gave +0.02 [−0.004, +0.055] and the pessimistic coding gave
−0.01 [−0.048, +0.026]. All verdicts were INCONCLUSIVE, and no learning was attributed.

## Where the evidence runs out

1. **On real geometry no first move changes any outcome.** On M02, all 27 scenes × 16 draws produced the same
   outcome class under every action. Event times differed in 2 scenes, so the keeper's move does reach the
   simulator. Every fixed policy, the planners and both oracles scored exactly 41.67 adverse outcomes per 100.
2. **The decision moment is detected too late.** The attacker's touch comes a median 0.35 s after the cutoff
   (10th–90th percentile 0.20–0.74 s). That is inside the keeper's 0.5 s first move. Simulated keeper
   interceptions arrive at about 1.7 s. Keepers start 2.2–10.9 m from the goal centre (median 5.5 m).
3. **Many plays end without a resolved outcome.** Of the nominal draws, 28% were censored at an interaction
   with a defender, and 24% were unresolved at the horizon. This rule was fixed for all arms.
4. **Semi-synthetic headroom is far below the gate.** The total spread between actions is small. In the held
   batch, fixed moves range from 33.68 to 34.75 adverse per 100 and CV gives 33.55. Feeding the true attacker
   path through the same planner gains 0.00 [−0.019, +0.015] per 100. Even the best branch chosen with the
   outcome known gains only 0.19 [0.13, 0.26] per 100. A better forecast cannot clear 3 per 100 in this
   setting, whatever its error.
5. **Missing-observation tests.** With 30% scattered dropout, the learned forecaster's error advantage almost
   disappears (4.03 vs 4.10 m). With a 0.4 s tail loss it keeps part of the advantage (3.45 vs 4.67 m).
   Neither test moves the decision effect: −0.015 [−0.045, +0.008] and +0.019 [−0.015, +0.060] per 100.
6. **Numerical checks.** The finer-solver sentinels were stable for the semi-synthetic batches. On real dev
   they were "unresolved" because only 8 sentinel scenes exist and the rule requires 16. This is a count
   rule, not a numerical failure.

Measured from tracking: the episode registry, keeper identities and ends, observed first involvement,
keeper displacement over 0.5 s, and forecast error. Simulated: every policy outcome, the factual replay
classes, and both oracle references.

## System clock correction

At 22:32:08Z true UTC, the Windows Time service synchronised with time.windows.com. It moved the system clock
from 2026-11-30T03:32:08Z back to 2026-11-29T22:32:08Z, a delta of −17,999.8 s. This is recorded as System log
event 1 from Kernel-General, process svchost PID 25868. The clock had been 5.0 h fast since before the mission
started.

**True timeline**

| Event | True UTC |
|---|---|
| First inspection | 14:03:23Z |
| Launch | 15:05:01Z |
| Exit | 23:35:38Z |

- Useful elapsed compute: **8.51 h**. The intended 16 h hard stop was 06:03:23Z (Nov 30).
- The registered deadline strings lie 5 h late in true time. They gated nothing, because the queue finished in
  full.
- Affected outputs:
  - `results/timing.csv` held_semi row: one block was logged at −17,734.5 s.
  - `mean_block_seconds` for held_semi: logged as 73.4 s; the true value is 260.9 s.
  - Every timestamp before the sync is 5 h fast.
- Corrected values are in `timing_corrected.csv` and `clock_correction.json`. Held semi-synthetic scenes took
  14.91 s each and 25,042 s in total; dev semi-synthetic scenes took 11.77 s each.
- Not affected: simulated outcomes, seeds, plans and intervals. Per-scene timings use `perf_counter`, which the
  sync did not change.

The run finished in 8.5 h rather than the planned 10–14 h because the registered queue completed. Nothing was
added after held access.

## Checkout comparison

Opening snapshot: 19:05:55Z on the fast clock (14:05:55Z true). Closing snapshot: 23:40:50Z true. Details are
in `closing_comparison.json`.

- **Original lab checkout:** unchanged. The comparison covered branch (backbone-v0-4-integration), HEAD
  (0dba2abf), refs, worktrees, stash, the index file hash, staged and unstaged diffs, the 1 modified and 101
  untracked files, and the size and modification time of all 210,276 files.
- **v1 pilot clone:** unchanged, all 214 files.
- **v1 pilot run:** the handover ZIP and patch hashes match the opening inventory.

No commit, push, stash, merge or cloud task was made, and both GitHub PRs were left untouched.

## Next roadmap decision

Stop forecast-model work for the keeper's first move at this decision moment. Before spending more on any
forecaster, choose one of two options:

- move the decision point earlier, to pass release or the start of ball flight, so that a keeper action can
  change who reaches the ball first; or
- change the decision being advised.

Either option must first show at least 3 per 100 of hindsight headroom on development data. Expanding real
opportunities alone will not help while every action gives the same outcome.
