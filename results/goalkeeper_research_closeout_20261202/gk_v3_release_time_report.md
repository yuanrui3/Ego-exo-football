# v3 release-time goalkeeper headroom (development only)

Verdict: **NO_DEMONSTRATED_HEADROOM_DEV** — point < 3

Development M02: 30 release scenes in 22 blocks. Comparator (selected on these scenes): `always_hold` at 15.83 adverse per 100; CV planner 15.83; oracle path 15.83; hindsight (episode) 15.83; hindsight (draw) 15.83.

| Contrast (adverse per 100, positive = second arm better) | Development | Fit (supporting) |
|---|---|---|
| hindsight_episode_vs_comparator | +0.00 [+0.00, +0.00] (n=30, helps 0, harms 0) | +0.62 [+0.00, +1.63] (n=125, helps 3, harms 0) |
| hindsight_draw_vs_comparator | +0.00 [+0.00, +0.00] (n=30, helps 0, harms 0) | +0.62 [+0.00, +1.63] (n=125, helps 3, harms 0) |
| oracle_path_vs_comparator | +0.00 [+0.00, +0.00] (n=30, helps 0, harms 0) | +0.62 [+0.00, +1.63] (n=125, helps 3, harms 0) |
| hindsight_episode_vs_cv | +0.00 [+0.00, +0.00] (n=30, helps 0, harms 0) | +0.00 [+0.00, +0.00] (n=125, helps 0, harms 0) |
| oracle_path_vs_cv | +0.00 [+0.00, +0.00] (n=30, helps 0, harms 0) | +0.00 [+0.00, +0.00] (n=125, helps 0, harms 0) |
| comparator_minus_cv | +0.00 [+0.00, +0.00] (n=30, helps 0, harms 0) | +0.62 [+0.00, +1.63] (n=125, helps 3, harms 0) |
| pessimistic_hindsight_vs_comparator | +0.62 [+0.00, +1.17] (n=30, helps 3, harms 0) | +1.51 [+0.45, +2.74] (n=125, helps 7, harms 0) |
| stress_hindsight_vs_comparator | +0.00 [+0.00, +0.00] (n=30, helps 0, harms 0) | +0.80 [+0.14, +1.77] (n=125, helps 6, harms 0) |
| fast_menu_hindsight_vs_comparator | +0.00 [+0.00, +0.00] (n=30, helps 0, harms 0) | +0.93 [+0.16, +1.99] (n=125, helps 5, harms 0) |
| release headroom − headroom 0.4 s later | +0.00 [+0.00, +0.00] (n=27, helps 0, harms 0) | +0.66 [+0.00, +1.73] (n=122, helps 3, harms 0) |

Numerics (fine-dt sentinel, all dev scenes): stable (drift 0.0).
Decision-sensitive scenes (any draw where actions differ in score), standard menu: dev 1/30, fit 4/125; fast menu: dev 1/30, fit 5/125.

## Support and timing at the release cutoff

| Match | Role | Scenes | Blocks | First contact median s | Keeper CV reach median s | Contact < T1 | Keeper reach before contact | v2 fires same flight (median lag s) |
|---|---|---|---|---|---|---|---|---|
| M01 | fit | 27 | 18 | 0.68 | 1.6600000000000001 | 9 | 1 | 17 (0.12) |
| M03 | fit | 28 | 21 | 0.66 | 2.04 | 10 | 0 | 15 (0.12) |
| M05 | fit | 34 | 25 | 0.56 | 1.6400000000000001 | 10 | 2 | 22 (0.12) |
| M07 | fit | 36 | 25 | 0.5800000000000001 | 1.6 | 13 | 2 | 20 (0.12) |
| M02 | development | 30 | 22 | 0.56 | 1.68 | 8 | 1 | 13 (0.12) |

Factual replay (observed first tracking-proximity involvement vs simulator / time-to-ball rule): fit: simulator 0.526, rule 0.560 (covered 116); development: simulator 0.462, rule 0.654 (covered 26)

Measured: tracking positions up to each cutoff, the next tracked contact and the keeper's observed next 0.5 s. Simulated: every alternative first move and its outcome (v2 simulator, unchanged).
Hindsight headroom is an upper bound on what any adviser could gain at this decision moment in this simulator.
