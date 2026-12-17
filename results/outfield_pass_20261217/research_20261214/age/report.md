# How stale does a remembered defender's location become?

Copying a sighting preserved its exact coordinates through four seconds. On 4,172 uninterrupted out-of-view spells that lasted that long, the defender had moved a mean 8.63 m. A constant-velocity projection missed the defender's current position by 7.77 m. It performed better in all three development games. The projected point itself ended 8.66 m from the last sighting. A discrepancy from an old position can therefore grow even when an estimate improves on simply remembering it.

| Time since last sighting | Gradeable spells | Defender movement / last-seen error to current (m) | CV distance to last sighting (m) | CV error to current (m) | Same 4,172 spells, last-seen / CV error to current (m) |
|---|---:|---:|---:|---:|---:|
| 0.2 s | 11,214 | 0.44 | 0.42 | 0.07 | 0.45 / 0.07 |
| 0.3 s | 10,961 | 0.65 | 0.63 | 0.12 | 0.68 / 0.12 |
| 0.5 s | 10,480 | 1.10 | 1.05 | 0.27 | 1.14 / 0.28 |
| 1.0 s | 9,336 | 2.20 | 2.10 | 0.88 | 2.28 / 0.90 |
| 2.0 s | 7,249 | 4.44 | 4.26 | 2.78 | 4.53 / 2.83 |
| 4.0 s | 4,172 | 8.63 | 8.66 | 7.77 | 8.63 / 7.77 |

Distances are means of two-dimensional Euclidean errors. Every row compares the same defenders at the same frames. The source runs at 10 Hz. The two rows at 0.2 and 0.3 s bracket the requested quarter-second observation. On the fixed four-second cohort both methods' current-location errors rose with age. The last-seen memory's error against its stored sighting is exactly zero at every age by construction. This exercise measures staleness and extrapolation error. It does not estimate a human forgetting curve, recognition accuracy or the memory of a real player.

## Frozen learned forecast at its native horizons

The archived three-seed relational model can predict a defender's future coordinates at +0.4, +1 and +2 s. At each last sighting the analysis recorded the model's six opponent slots, then compared all three rules on the targets included in those slots. A separate fixed forecast from the last visible frame was graded at each native horizon.

| Horizon | Paired spells | Last seen to current | CV to current | Learned to current | Learned minus CV by game, in m¹ |
|---|---:|---:|---:|---:|---|
| 0.4 s | 8,482 | 0.92 m | 0.20 m | 0.29 m | +0.085, +0.090, +0.080 |
| 1.0 s | 7,460 | 2.31 m | 0.94 m | 0.88 m | −0.070, −0.066, −0.063 |
| 2.0 s | 5,862 | 4.65 m | 2.98 m | 2.55 m | −0.438, −0.437, −0.405 |

¹ Game order is 1986691, 1996436 and 2006229. Short-horizon projection favored constant velocity. At 2 s the learned estimates were more accurate in all three games. These games helped select the historical models, and the test used detector-restricted observations with the ball removed. Pass choice, human recall and quiz accuracy are separate endpoints.

## Coverage and method

Of 2,278 retained development releases, 2,161 were made by outfield players and 1,919 contained a qualifying loss of sight in the six-second run-up. Across overlapping run-ups there were 11,824 observed transitions, or 11,491 unique last sightings. A sighting required both players to be directly camera-detected and the defender to lie inside the focal player's synthetic 120°, 50 m cone. On the next frame the defender had to be outside it with both players still tracked. Heading used past detected movement and the team's attacking direction when motion gave no heading. The ball was withheld. Nominal player IDs are assumed. Source release/target eligibility was inherited; the target ID and pass outcome played no part in these forecasts.

Only the prefix ending at the last sighting supplied predictions, with a maximum 15 s memory and the frozen 11.5 m/s velocity cap. Future out-of-cone coordinates were used solely to grade the forecast and ascertain continued lack of sightings. At the first camera gap or cone re-entry the spell stopped for every model. By four seconds, 5,560 spells had ended with a re-sighting and 1,759 with loss of direct camera support, leaving 36.3% gradeable. Left/right direction, cropping limits and native residual scaling were inherited from the archived model. Even directly detected broadcast coordinates can be vendor-processed.

Long, continuously tracked gaps and players near the broadcast action receive particular weight here. The fixed-survivor column shows how much of the change persists if exactly the same spells are followed. The metrics file also contains per-game results, terminal reasons, mean reference and current errors for each model, and descriptive paired equal-game intervals over all 27 resamples of three matches. For the four-second CV-minus-last-seen difference the interval was −0.92 to −0.79 m. Three development matches provide limited evidence about other competitions.

## Reproduction

Run these commands from the common study workspace. They read the three cached development games and the frozen six-fit-match checkpoint ensemble (seeds 11, 29, 47). The study used two CPU threads, zero fitting updates and 8.58 s for replay after startup. Three synthetic tests check distance interpretation, censoring, duplicate episodes and future-frame invariance.

```powershell
.\football_tactical_llm_starter_v2\.venv\Scripts\python.exe -B research_20261214\age\run.py
.\football_tactical_llm_starter_v2\.venv\Scripts\python.exe -B research_20261214\age\test_age.py
```
