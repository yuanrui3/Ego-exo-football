# Handoff: 3D Pose-Grounded Ego-Visibility & Self-Supervised Defender-Belief Study

- **Workspace:** `C:\Users\flexadmin\Downloads\football_tactical_llm_starter_v2\ego_pose_pass_ssl_20261203T051528Z`
- **Mission status:** `RESULTS_READY`
- **Protocol SHA-256:** `196536f6a7682d5cf3849481b6a85c2472adc1c0d0a9f059ee3c2e3ae411ca26`
- **Compute execution:** CPU-only (`CUDA_VISIBLE_DEVICES=-1`), `2` threads, `BelowNormal` priority.
- **Repository preservation:** Main checkout `football_tactical_llm_starter_v2`, historical `outputs/`, goalkeeper sibling workspaces, GitHub PRs `#3` and `#5`, DFL `M04/M06`, and protected SoccerTrack matches were kept strictly untouched.

## Reproduce, Status, or Resume

```powershell
$base = 'C:\Users\flexadmin\Downloads\football_tactical_llm_starter_v2'
$ws = "$base\ego_pose_pass_ssl_20261203T051528Z"
$py = "$base\football_tactical_llm_starter_v2\.venv\Scripts\python.exe"
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'
$env:PYTHONPATH = $ws
Set-Location $ws

# 1. Run focused unit & prefix-invariance tests
& $py -m pytest -q -p no:cacheprovider tests\test_pose_pass_ssl.py --basetemp "$ws\private\pytest_tmp"

# 2. Verify/download pinned raw inputs into private/raw
& $py -u src\acquire_and_verify.py

# 3. Check status or resume/verify stages idempotently
& $py -u -m src.coordinator --status
& $py -u -m src.coordinator

# 4. Rebuild reports and CRC/SHA-verified shareable ZIP
& $py -u src\build_deliverables.py
```

## Privacy & Shareable Archive

- Raw tracking JSONLs, 3D pose archives, event CSVs, `.npz` caches, `.pt` model checkpoints, and private logs live strictly under `private/` and are excluded from `ego_pose_pass_ssl_shareable.zip`.
- Attribution: SkillCorner & PySport (`SkillCorner/opendata` commit `4340d274572876239c154c90bc507a9b3250a656` and `SkillCorner/opendata-bodypose`).
