# Arrival safety study

[Read the findings](report.md) · [Primary protocol](protocol.json) · [Results](results.json) · [Exploratory comparison](isolate.json)

This study is a sibling of the existing pass_research archive. It reads that archive, its model scores, the original match caches and pre-existing locks. All new match-level arrays, choices, quiz checks and input receipts are local to the ignored private subdirectory. The fit-only clock and published reference predictions are unchanged. The original quiz, upstream studies, splits and Git checkout are untouched.

## Reproduce on this workspace

Run in PowerShell from the parent folder. The existing environment contains the required packages. To run synthetic checks and independently verify the saved evidence without replacing the derived study files, use the following commands.

```powershell
$studyPython = '.\football_tactical_llm_starter_v2\.venv\Scripts\python.exe'
& $studyPython -B -m unittest discover -s arrival_safety -p 'test_*.py'
& $studyPython -B arrival_safety/verify_study.py
```

To regenerate the derived study, run these in order. The extraction reuses unchanged caches after verifying input hashes.

```powershell
& $studyPython -B arrival_safety/inputs.py fit development replay --workers 3
& $studyPython -B arrival_safety/study_arrival.py
& $studyPython -B arrival_safety/isolate.py
& $studyPython -B arrival_safety/verify_study.py
```

## Evidence map

| File | Scope |
|---|---|
| inputs.py | Checks the locked study, archive and match fingerprints. Reconstructs fitting menus and verifies each supported played receiver. Reuses exact evaluation menus. |
| projection.py | Builds release-only estimates, including the synchronized closest approach and ±2 frame timing perturbations. |
| grades.py | Offline tracking grades for whole-lane clearance, two-pass chains and defender proximity to a hypothetical ground pass. |
| filters.py | Fits the two secondary regressions on fitting games. Computes release-only policy choices and retrospective matched-count controls. |
| factual.py | Scores absolute warning rules against recorded outcomes and counts actual attempts in the changed menus. |
| study_arrival.py | Writes results.json, paired match intervals, sensitivity screens, per-game totals and private choices. |
| isolate.py | Writes the post hoc clock comparisons in isolate.json and a private check of the five old examples. |
| verify_study.py | Refits the secondary models, verifies predictions and source hashes, independently reconstructs the primary choice per menu and compares aggregate results. |

Under replay.policies.primary, changed covers accepted switches and all covers every menu. The reference and selected fields are positive counts. Differences are percentage points when named delta_pp. Other rates use fractions. For matched-count controls, contrasts compare the two policies’ net gains over the shared frozen reference per 100 switches. Controls can change different decisions. The factual switch analysis counts only the original tactical proposal and never imputes a completion for an unplayed option.

Matched comparisons rely on the whole game’s proposal count. They are evaluation controls. The primary filter needs no future proposal count. Neither the test-time outcome nor the actual receiver is passed to the choice function. Unknown endpoints stay ungraded.
