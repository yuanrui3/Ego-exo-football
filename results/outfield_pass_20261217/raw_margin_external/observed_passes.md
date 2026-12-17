# What happened when the passer chose the recommended receiver?

In seven A-League fixtures the passer attempted 930 of the 1,971 passes the frozen rule recommended (47.2%). Tracking graded 308 of these actual passing lanes as blocked at +0.8 s. **The passer completed 279 of the 308 (90.6%)**. Of the other 622 attempts, which the same geometric rule graded clear, 605 (97.3%) were completed. A defender near the passing line at this one instant often coexisted with a successful pass.

The sample includes only cases where the recorded intended receiver matched the recommended player. For the remaining 1,041 recommendations, the passer chose someone else. Completion rates here describe the passes players elected to try. The model assesses the straight passing lane. The provider marked 14 of the 930 real passes as high. Among the 300 blocked-lane attempts without that flag, 271 were completed (90.3%).

| Fixture | Attempted recommended receiver / all recommendations | Completed / attempted on clear lanes | Completed / attempted on blocked lanes |
|---|---:|---:|---:|
| Central Coast Mariners vs Melbourne City | 166/328 | 118/121 (97.5%) | 44/45 (97.8%) |
| Perth Glory vs Brisbane Roar | 134/282 | 89/93 (95.7%) | 38/41 (92.7%) |
| Auckland FC vs Central Coast Mariners | 133/306 | 92/95 (96.8%) | 34/38 (89.5%) |
| Melbourne City vs Central Coast Mariners | 173/337 | 119/121 (98.3%) | 49/52 (94.2%) |
| Wellington Phoenix vs Melbourne Victory | 89/209 | 46/50 (92.0%) | 35/39 (89.7%) |
| Western United vs Sydney FC | 113/254 | 65/65 (100.0%) | 39/48 (81.3%) |
| Western United vs Auckland FC | 122/255 | 76/77 (98.7%) | 40/45 (88.9%) |
| **Seven matches** | 930/1,971 | 605/622 (97.3%) | 279/308 (90.6%) |

We joined the retained match, possession, period, release frame, passer and intended receiver identities to the frozen recommendation at its original 0.47465 m raw-margin cutoff. Both successful and unsuccessful passes count. Every attempted recommendation could be graded. Independent checks reproduced the recorded outcomes against the earlier pass-score archive and both target indicators in the event data. [Counts](attempted_picks.json)

## Where was the ball at the check?

For each of the 279 completed passes graded blocked, we measured distance along the segment from the passer’s release position to the receiver’s tracked position 0.8 seconds later. We found the point on that segment closest to any defender. We projected the recorded ball onto the same axis and measured its distance from the segment.

In **235 of 279 cases (84.2%)**, the ball was still within 1.8 m of the segment and was already farther along it than the nearest point to that defender. The provider marked the ball as detected on all 235 frames. This describes one instant of ball travel and one defender. The timing of a possible interception anywhere else on the trajectory would require a separate test.

The same check on Melbourne Victory v Central Coast Mariners gave a similar result. Of 138 recommendations the passer actually attempted, 88/88 graded clear and 45/50 graded blocked were completed. In 36 of those 45 blocked completions, the ball was near the segment and farther along than the point nearest to the defender. This fixture is reported separately from the seven. [Separate match outcomes](../raw_margin_match_2006363/observed_passes.json)

## Pitch boundaries

Across the full 1,971 recommendations, 78 receiver projections (4.0%) fell outside that fixture’s marked pitch. Tracking graded 36 of those 78 lanes blocked (46.2%), compared with 531 of 1,893 projected on or inside the pitch (28.1%). Nineteen tracked receiver positions also lay beyond the marked lines at +0.8 s. The retrospective comparison describes a limitation of the projection. The quiz flags the affected position in its method note and uses the same frozen rule. [Pitch-boundary audit](pitch_boundary.json)
