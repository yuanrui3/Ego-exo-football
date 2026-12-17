# Comparing the two quiz verdicts

The reviewer works from `blind_samples.csv` and the source video. Log the video identifier, video timestamp or frame interval, and the local clock alignment in review notes before scoring. Calibrate each period's footage to the tracking clock with independently recognizable events outside the sampled passes. Check for broadcast cuts or replay inserts and account for residual alignment error. An on-screen whole-second clock alone cannot distinguish a one-frame tracking offset.

The review CSV needs the following columns:

```csv
sample_id,status,contact_lo_ms,contact_hi_ms,review_source,alignment_reference
```

Use one row per sample ID. `marked` means the footage supports a ball-contact interval. Give both ends in **milliseconds since the first tracking frame of that period**, including uncertainty from video frames and clock alignment. The lower and upper bounds are inclusive. Use `unclear` if the available pictures or synchronization do not resolve the event. Use `unavailable` if the requisite footage is absent. Leave timing fields empty for both. Keep the video frame or timestamp and the evidence for the conversion in the referenced notes.

From the workspace root run:

```powershell
.\football_tactical_llm_starter_v2\.venv\Scripts\python.exe -B contact_audit_2006229\score.py --verify-provider
.\football_tactical_llm_starter_v2\.venv\Scripts\python.exe -B -m unittest discover -s contact_audit_2006229 -p test_score.py
.\football_tactical_llm_starter_v2\.venv\Scripts\python.exe -B contact_audit_2006229\score.py --annotations contact_audit_2006229\review.csv
```

The verification command emits a count only. The scoring command verifies the archived release-time advice, then scores the **same displayed options** using the frozen decision rule and each tracking frame compatible with the contact interval. It takes the last frame available at each candidate contact time on the 10 Hz grid. The model ranks choices by calibrated risk and recommends its first choice when its clearance margin is at least 0.47465288696018776 m. A menu losing a required remembered teammate is recorded separately from the model staying quiet. Option membership is inherited evaluator context. Each snapshot takes position history only through its own cutoff. The provider-anchored comparator may itself include footage-time information after physical contact when its event marker is late.

The primary count requires the quiz comparison category to be identical for the whole timing interval. The result records same advice (including quiet at both times), a different named target, or a switch between a named target and quiet. It reports lost support, unresolved timing and missing footage separately, with both a complete-case rate and bounds over all 24. It also records the verdict at the earliest admissible bound, which always excludes frames later than any plausible contact. Each other candidate frame is a sensitivity check conditional on its hypothesized contact time. This comparison measures changes in advice for a supplied menu. It does not infer whether an unplayed pass would succeed.
