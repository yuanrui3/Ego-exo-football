# Phase 3 · What happened after the pass?

[Research decision](report.md) · [Seven-game development](development.md) · [Sixteen-game validation](validation.md) · [Protocol](protocol.md) · [Source lock](lock.json)

The study uses the PFF FC World Cup [event and tracking release](https://www.blog.fc.pff.com/blog/pff-fc-release-2022-world-cup-data), [event definitions v2.5](https://drive.google.com/file/d/1Q5Wg-q2lOdFreqyZqfmWKBXLPE8HJopt/view?usp=drivesdk) and [tracking definitions v2.2](https://drive.google.com/file/d/17kl9XOlA932IU_K6969VYDYntYJt3Pan/view?usp=drivesdk). Reuse the existing [frozen A-League and PFF setup](../external_pff/README.md). Original input data, weights and individual decisions remain private. No new training or application changes.

## Data and chronology

1. The seven PFF fixtures used in external_pff are development for this endpoint. Keep their original pairs, decision archives and sensitivity caches intact. The bridge checks the prior model and file hashes, reconstructs the same ordered pass IDs and compares every candidate's factual indicator and outcome to the saved arrays. It only extracts additional controls at that cutoff.
2. Sixteen new fixture IDs were selected from the available file inventory. The [manifest](sizes.json) lists only the selected pairs. Put the authorized individual JSON and compressed JSONL.BZ2 files in private/raw. Data retrieval used an authenticated local transfer utility excluded from this snapshot. No tokens are stored. SHA-256 checksums of materialized inputs are in the aggregate outputs.
3. The pre-validation lock covers the cohort, model adapter, label construction, statistical specification and seven existing decision extracts. The statistical implementation was completed during retrieval and scoring, before the validation comparison. No model fitting or thresholds use validation. The study used local checksums and had no external preregistration.
4. Do not add unused games when a half is excluded. The script never changes an event's marker. Knockout extra time and shootouts stay outside the cohort. The original 20 A-League games, previously used PFF 3812 and 40 remaining PFF fixtures do not supply new observations here.

## Reproduction

Run in PowerShell from the shared workspace root, with the same sibling study directories and Python environment. The script verifies the original dependencies before it processes inputs. Use the supplied lock. A fresh reconstruction must use byte-identical inputs and a compatible environment for the recorded menu hashes.

```powershell
$python = 'football_tactical_llm_starter_v2/.venv/Scripts/python.exe'
& $python -B phase3/test_phase3.py
& $python -B phase3/bridge.py dev --workers 4
& $python -B phase3/analysis3.py dev --check
& $python -B phase3/bridge.py valid --workers 4
& $python -B phase3/analysis3.py valid --check
& $python -B phase3/tables.py
& $python -B phase3/diagnostics.py --check
& $python -B phase3/audit.py
```

Use the analysis commands without `--check` to write aggregate JSON for an initial run. The validation bridge also accepts `--stream` to start each game as soon as its two files are complete. Each run checks the direct source and raw-file digests before reusing a cached extraction. The final reports contain no individual player rows.

## Reading the estimates

- [bridge.py](bridge.py) supplies only cutoff-limited observations to the model. All controls in the primary adjustment use the same restricted history. [outcomes.py](outcomes.py) reconstructs event groups in source periods and checks the next live receipt, possession sequence and action times. The release pressure tag and event snapshots are for evaluation. The chosen displacement uses the intended teammate at release and appears only in a sensitivity check.
- [estimate3.py](estimate3.py) implements within-match adjustment using centered cross-products. Each resample weights entire matches. For a clustered draw with an unidentified coefficient, it drops that draw and suppresses the interval when fewer than 95% of draws are estimable. Rows with different pressure endpoints use their own eligible subsets. A narrow interval on an extremely rare event can be misleading. No multiplicity correction is applied to descriptive checks.
- [analysis3.py](analysis3.py) keeps the two cohorts separate, verifies denominators, runs the locked screen and exports [development](development.json) and [validation](validation.json) aggregates. [tables.py](tables.py) renders readable tables. The tests include an independent regression check with explicit match indicators and repeated clusters.
- [diagnostics.py](diagnostics.py) adds the [post-result breakdown](diagnostics.md) of kept and vetoed proposals, sensitivity to the geometry of the chosen pass and influence of individual games and returning teams. It independently checks the estimated differences with explicit match indicators. [audit.py](audit.py) reads source rows directly and checks a subset of outcomes without using the event-grouping code.
- The horizon is measured from the provider pass timestamp. A successful pass in flight at second five can only establish retention if the recorded recipient starts the next same-sequence group by second eight. A shot is a separate successful end to the play. Actions after second five never supply progress. This estimates recorded possession continuity. Ambiguous links, deflections to a different teammate and dead balls can deny credit even if the team later regains the ball.
- The alternative and the reference are recorded in different situations. Matching and adjustment help describe the differences. A player can have information and objectives the model does not observe, so there is no individual counterfactual conclusion.
