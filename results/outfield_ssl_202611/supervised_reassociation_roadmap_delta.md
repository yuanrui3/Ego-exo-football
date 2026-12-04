# Roadmap delta

- Completed a frozen, annotation-blind supervised link benchmark using SoccerTrack v2 released track IDs and disjoint within-match temporal blocks.
- Preserved fit/development/primary/exploratory roles; protected 118577 and 128058 and excluded 118578.
- Ran paired no-match threshold selection, three-seed logistic comparison, grouped block uncertainty, and chronological one-to-one replay.
- Re-audited the frozen video prediction caches on a dense native-frame grid. Gate status: **BLOCKED**; no new model inference or video training was run.
- Interpretation remains prediction of released annotation continuity, not identity verification.
- Next: obtain an authorized, genuinely unseen match with explicit identity and synchronization provenance; do not expand video supervision unless the gate passes.
