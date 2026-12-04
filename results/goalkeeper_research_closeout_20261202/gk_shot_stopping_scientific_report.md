# Can these open matches support a goalkeeper shot-stopping benchmark?

**Decision: keep the extractor; do not train a goalkeeper adviser on this benchmark yet.** The new rule recognized 22 of 26 annotated shots in the development match, including the save and goal that the old inside-box filter discarded. But only six shots in the match were annotated as saved or scored. Five were linkable, and replay with the actual keeper path reproduced only one of those five outcomes. In the primary simulator, even choosing the best tested action after seeing its outcome did not improve on a simple positioning rule.

## What was measured

These are three different questions with different denominators:

1. **Recognition:** does a tracking-only alert match an independently annotated shot? All provider `ShotAtGoal` records, including nested penalties, are counted. Saved and successful shots form the primary keeper-outcome subset. Blocked, wide, woodwork and other shots are kept in the ledger, not scored as saves.
2. **Factual agreement:** starting from the decision state, simulate the ball and give the simulator the keeper's *measured subsequent path*. Does it predict the exact provider class (save or goal)? An off-target or unresolved prediction is not a correct save. This is not a replay of the measured ball flight.
3. **Counterfactual headroom:** simulate the same shot with different keeper first moves. No alternative move has an observed outcome. The hindsight minimum is an optimistic ceiling over seven actions **inside this simulator**, not an achievable policy or a bound on human performance.

M01/M03/M05/M07 were used for fitting-stage diagnostics and simple-rule selection only; M02 was the single, previously used development match. No forecast model was fit or tuned. No held-out or SoccerTrack match was accessed. The protocol and source hashes preceded development scoring; the four fitting checkpoints and chosen comparator were recorded in [freeze.json](./freeze.json).

## Recognition and attrition

| Match | Previous inside-box releases: raw / definite | Provider shots | New unique links | Provider inside box: linked / total | Provider saves + goals: linked / total | Emitted alerts |
|---|---:|---:|---:|---:|---:|---:|
| M01 fit | 12 / 2 | 27 | 17 | 10 / 17 | 9 / 11 | 115 |
| M03 fit | 12 / 4 | 22 | 19 | 12 / 14 | 7 / 7 | 129 |
| M05 fit | 10 / 6 | 27 | 23 | 12 / 15 | 9 / 11 | 134 |
| M07 fit | 9 / 1 | 21 | 12 | 10 / 18 | 3 / 7 | 205 |
| **Fit** | **43 / 13** | **97** | **71** | **44 / 64** | **28 / 36** | **583** |
| **M02 development** | **9 / 5** | **26** | **22** | **11 / 14** | **5 / 6** | **138** |

The old definite cases were graded on first tracking involvement, **not** annotated shots. Comparing 5 old cases with 22 new cases as if they were the same endpoint would be wrong. Under the same event-linkage test, the old inside-box *covered* rows matched **0/97 fit and 0/26 dev** annotated shots, versus 71 and 22 new links. On provider-inside shots alone, it was **0/64 vs 44/64** and **0/14 vs 11/14**. The preserved outside-box release pipeline admitted 6/97 and 1/26 annotated shots with a reachable opponent and a tracked future, including 1/36 and **0/6** annotated saves/goals.

**New detector, first-failure accounting:**

| Successive stage | Fit: lost / remaining | M02: lost / remaining |
|---|---:|---:|
| All annotations | 0 / 97 | 0 / 26 |
| Missing calculated frame | 10 / 87 | 2 / 24 |
| No qualifying goalward strike impulse | 8 / 79 | 1 / 23 |
| Extrapolated line outside engagement corridor | 6 / 73 | 1 / 22 |
| Alert suppressed by cooldown | 2 / 71 | 0 / 22 |
| Linked but not provider save/goal | 43 / **28** | 17 / **5** |

All other registered linkage/quality stages dropped zero in these cohorts. Of the 36 fit saves/goals, 5 lacked frames, 2 failed the strike condition and 1 missed the corridor. Of the six development saves/goals, just one lacked a calculated frame. There was no wall-clock substitution. Development recognized 4/5 provider saves and 1/1 goal; it also linked 7 blocked and 10 wide attempts. That broader recognition is useful for finding footage, not 22 verified opportunities to prevent a goal.

**Old inside-box first-failure counts**, fit / dev, on the same all-shot denominator: missing frame 10/2; not inside both at contact and cutoff 24/7; no qualifying attacking contact 11/4; not free for three frames 25/9; not low 12/1; direction/speed 1/0; cooldown 2/0; no reachable opponent 12/3. No eligible rows remained. In the original tracking-only release population (different denominator), fit was 43 raw → 14 eligible → 13 definite, dev 9 → 5 → 5. All 29 fit and 4 dev raw ineligibilities were `no_reachable_opponent`.

The new stream recovered 11/12 fit and 3/3 dev provider-linked releases excluded for reachability. Crucially, the M02 tracking-proxy crossing linked to a provider goal and the keeper-proximity case to a provider save; **both were recovered**. On fit, the three old crossing proxies linked to goals, all recovered. Of four fit keeper-proximity proxies, one linked to a goal and three were unlinked: proximity was not a provider save label.

**Old outside-box first-failure counts**, fit / dev: missing frame 10/2; outside required origin zone 51/11; no attacking contact 6/0; not free 10/8; not live for one second 2/0; not low 8/3; direction/speed 1/0; no reachable opponent 3/1. This leaves 6/1. [attrition.csv](./attrition.csv) gives entering, excluded and remaining counts including zero-loss gates for every match, both splits and all three cohorts. First-failure attribution is ordered; it does not mean each excluded shot violated only one condition.

**Alert burden:** only 71/583 fit alerts (12.2%) and 22/138 dev alerts (15.9%) linked to any provider shot. In M02, just **5/138 (3.6%)** linked to a save or goal. The 116 unlinked M02 alerts are not all verified false positives: annotation completeness, association tolerance, passes and clearances matter. There were 54.31 live minutes in M02 (2.54 alerts/live minute). Another 236 qualifying dev frames and 1,067 fit frames were suppressed by cooldown, not counted as separate alerts.

## Timing, units and visibility

- Positions are metres, 25 Hz, rotated so the defended goal is at x=0. Keeper identity uses the roster and the first frame of the half, never future median position. The idealized keeper sees the ball and own motion; **all other players are masked**. This is not video, gaze or empirically measured visibility.
- The stream uses a finite seven-frame live ball prefix. The cutoff is the first frame with three consecutive x displacements toward goal, backward 0.12 s velocity, horizontal speed 6–45 m/s, goalward component at least 3 m/s, and horizontal velocity change at least 3 m/s from the preceding window. Ball distance to the goal line is (0,40] m, projected goal-plane y within ±10 m; height, vertical speed and keeper-track quality are checked. Cooldown is 0.8 s per defending team. The keeper does **not** act at the inferred earlier onset.
- Only the evaluator sees the provider team, shooter, calculated frame and outcome. In the matching section and team, the inferred onset must be within ±15 frames of the provider frame and within 3 frames of a tracked shooter-ball proximity ≤1.5 m. Duplicate/conflicting links are rejected. Proximity verifies association, not the precise physical instant of contact. The signed estimated-onset minus provider-frame range was −12 to +2 fit and −4 to 0 dev; median −2 frames on both. All **93/93** linked alerts, states and recommendations were unchanged when the data ended at the cutoff. The legacy cutoff reconstruction agreed with its saved registries across all 20 defender/half contexts.

## Factual agreement: measured keeper path

| Provider class | Fit: simulated save / goal / off target / unresolved | M02: same order |
|---|---:|---:|
| Saved | 4 / 2 / 5 / 6 | 1 / 1 / 0 / 2 |
| Goal | 5 / 2 / 2 / 2 | 0 / 0 / 1 / 0 |
| **Exact** | **6/28 (21.4%)** | **1/5 (20.0%)** |

Two development replays were unresolved; two resolved but were wrong. Even ignoring the unresolved cases gives only 1/3 exact. A trivial always-predict-save reference is 4/5 on this skewed dev subset. With the keeper removed, just two of these five known on-target flights reached the simulated goal mouth; two never reached the plane in 2 s and one went off target. Keeper decisions are therefore not the only failure. The modeled ball starts from a noisy short prefix, uses horizontal drag, gravity and inelastic ground contact; it has no spin, second-player deflections or rebounds. Legal contact is a fixed horizontal radius and 2.40 m vertical reach, not a model of diving or catching. Previous low-ball drag calibration does not validate shot physics.

## Simulated alternative first moves

The rule was chosen once on fit: fewest simulated goals **plus unresolved plays**, with a fixed tie order. All actions share the initial ball/keeper state, initial velocity, reaction delay, acceleration limit and recovery controller. There are no independent random draws for a hindsight chooser to exploit. The menu is hold, advance, retreat, CV intercept, lateral left, lateral right and shot-line positioning. A missing CV intercept maps to hold. The shot-line rule moves laterally toward where the cutoff velocity projects the ball into the keeper's current x-plane.

| Rule | Fit: goal / unresolved / adverse (of 28) | M02: goal / unresolved / adverse (of 5) |
|---|---:|---:|
| Hold first move | 4 / 7 / 11 | 1 / 2 / 3 |
| CV time-to-ball interception | 3 / 5 / 8 | 1 / 2 / 3 |
| **Shot-line positioning, frozen** | **2 / 4 / 6** | **0 / 1 / 1** |
| Best tested move in hindsight | 5 adverse | 1 adverse |

On M02 the frozen rule improved the simulated classification versus both simpler rules in two paired cases and worsened none. That is not evidence that it would have saved two real shots. In two cases the action could change simulated adverse status, but the frozen rule already attained the minimum. The hindsight gain was **0/5 = 0.0 fewer adverse per 100** in M02, and **1/28 = 3.57 per 100** in fit. Fit is a selection cohort, not a performance estimate. With unresolved counted nonadverse instead, M02 is 0 goals for both rule and oracle.

| Prespecified variant | M02 rule → oracle adverse | M02 gain per 100 [descriptive paired block interval] | Fit gain per 100 |
|---|---:|---:|---:|
| Base: drag 0.65/s, reach 1 m, delay 0.12 s, dt 0.01 s | 1 → 1 | 0 [0, 0] | 3.57 |
| Half solver step | 1 → 1 | 0 [0, 0] | 3.57 |
| Reach 0.75 m | 2 → 2 | 0 [0, 0] | 0 |
| Delay 0.24 s | 1 → 1 | 0 [0, 0] | 0 |
| Drag 0.25/s | 1 → 0 | 20 [0, 60] | 7.14 |

All 33 primary action vectors were identical under step halving. Reduced drag creates headroom on **one** dev shot but still reproduces only **1/5** factual outcomes. This was a sensitivity check, not a new selected simulator. Intervals use 2,000 paired 120 s block resamples. Five blocks in one previously seen dev match do not estimate match-to-match variability; [0,0] just means every observed base difference was zero. [primary_comparison.csv](./primary_comparison.csv) contains per-match outcomes, harms and sensitivities; [all_results_summary.json](./all_results_summary.json) contains the detailed confusion and all simulation results.

## Verdict and roadmap

The preregistered support thresholds were 30 linked fit saves/goals, 20 dev, and 10 dev blocks: actual **28, 5 and 5**. The dev exact-replay threshold was 70%: actual **20%**. The minimum primary oracle gain was 3/100 with positive lower bound: actual **0**. Even perfect extraction cannot turn M02's six annotated on-target shots into 20.

1. Acquire or authorize **additional independent open development matches** with verifiable shot frames, saves and goals. Do not repurpose the closed matches to fill this shortfall.
2. Validate ball flight against measured pre-contact trajectories and keeper reach against independent save/goal outcomes before scoring new counterfactuals. Retain unresolved and deflected plays in the accounting. Validate the alert burden independently of simulation.
3. Only reconsider adviser training when both support and factual agreement are sufficient and the same frozen simple rule leaves robust headroom across plausible dynamics. No evidence here justifies more attacker-forecast training.

**Independent check:** runtime-identified Claude Opus 5 and GPT-6.2 Astra separately recomputed the dev rates from aggregate counts and reached the same no-training conclusion, with no row data supplied for that review. Distinct shot links were independently reconciled against emitted alert keys. This is an arithmetic/methods cross-check, not statistical replication on a second match.
