# Estimating football players’ head orientation from 2D tracking

On a held-out A-League match, estimating head direction from past player and ball movement reduced moving players’ median angular error by **63%**, from **36.57° to 13.39°**. The estimate also placed other players in the passer’s head-based field of view more accurately.

## Direct comparison with measured 3D pose

The evaluator matched each 25 Hz pose observation in match `1996435` to the latest available 10 Hz tracking frame. The moving subset required at least 1 m/s over the preceding half second. Error is the smaller angle between the estimated direction and the measured 3D direction projected onto the pitch.

| Measure | Direction of travel | Learned orientation | Improvement (95% interval for mean differences) |
|---|---:|---:|---|
| Median head error, moving | 36.57° | 13.39° | 23.17° difference in medians |
| Mean head error, moving | 46.71° | 20.33° | 26.38° [25.21, 27.59] |
| Mean head error, all eligible observations | 43.37° | 21.56° | 21.80° [20.70, 22.82] |
| Mean torso error, moving | 32.87° | 19.02° | 13.85° [12.90, 14.77] |
| Pass-release visibility overlap, fixed 120° cone | 0.577 | 0.704 | +0.127 [0.105, 0.148] |
| Pass-release visibility overlap, development-selected cone | 0.576 | 0.709 | +0.133 [0.110, 0.156] |

The moving subset contains 1,263,375 player-frames. The model identified 57.7% of measured head turns greater than 60° away from travel. Of the turns it identified, 82.9% were confirmed by pose. Atypical individual scans therefore remain a source of error.

Visibility overlap is the intersection divided by the union of the two sets of visible players, excluding the passer. A value of 1 means exact agreement with the cone centered on the measured head. Of 849 passes with measured passer orientation, the comparison was defined for both methods on 841 passes with a fixed cone and 842 with the selected cone. Comparing the same passes within each row accounts for the small difference in the movement baseline. Within-match intervals use 2,000 paired resamples of 60-second blocks, stratified by half. [Geometry results](results/geometry_1996435.json)

## Fitting and selection

The orientation model saw only match `1925299`. Its 616,568 training examples were player-frames with tracked position and both head and torso labels, aligned at 10 Hz. A small neural network with two hidden layers predicted a mean direction and concentration for each body part using a von Mises loss. Its 62 inputs summarized current and trailing player motion, ball motion and bearing, and pitch geometry. Training used zero pass outcomes. The archived travel baseline used displacement over the previous half second, with ball bearing as a fallback for slow players.

The pass-risk probes used the original six fit matches and the archived trained defender encoders. The probes were fit once on travel-based visibility, then held fixed across all visibility comparisons. Three separate development matches supplied 2,278 passes for choosing a visibility rule. Hybrid pass-incompletion log loss was 0.3218 for travel, 0.3119 for predicted head, 0.3156 for predicted torso, and **0.3083 for predicted head with uncertainty-dependent widening**. Lower is better. The selected cone had a 50 m range and half-width of `60° + 30° / (1 + κ)`, where κ is the model’s predicted head concentration. The model weights, selection and evaluation code were frozen before scoring the three evaluation matches. [Protocol](protocol.json) · [Development scores](downstream_development.json) · [Freeze record](freeze.json)

## Pass-risk and open-lane results

Across 2,342 held-out passes, 443 were incomplete. With the same hybrid pass-risk scorer, the selected visibility rule raised average precision (AP) by **4.44 points**. Both probability-error measures improved. The largest gain came from the match with the 3D pose reference.

| Hybrid pass-risk scorer | Passes | Travel AP | Learned AP | AP change, paired 95% interval |
|---|---:|---:|---:|---|
| All three evaluation matches | 2,342 | 0.5280 | 0.5723 | +0.0444 [+0.0164, +0.0703] |
| Two matches without a pose reference | 1,469 | 0.5617 | 0.5787 | +0.0171 [−0.0146, +0.0489] |
| Passes with a measured head angle in match 1996435 | 849 | 0.4346 | 0.5415 | +0.1070 [+0.0553, +0.1541] |

On all three matches, hybrid Brier score fell from 0.1157 to 0.1090 and log loss fell from 0.3599 to 0.3412. With a simpler pass-risk scorer that extrapolates defenders at constant velocity, AP also rose, from 0.5261 to 0.5693. In individual matches, hybrid AP went from 0.4545 to 0.5574 on `1996435`, 0.5555 to 0.5582 on `2016236`, and 0.5876 to 0.6270 on `2017461`.

On 754 possessions with identical candidate options and a mix of open and blocked lanes, the hybrid scorer picked an open lane **75.33%** of the time with the learned rule and **72.28%** with travel. The paired gain was **3.05 percentage points** [0.96, 5.45]. The study labels a lane open when every defender is more than 1.8 m from the pass segment at the 0.8-second evaluation horizon. These intervals use 2,000 paired resamples of 60-second blocks within each match. [Downstream results](downstream_evaluation.json)

## Interpretation and scope

The fixed-cone geometry comparison isolates the change in estimated head direction. The selected pass-risk comparison changes both the heading and the width of the cone. On the 849 pose-resolved passes, the original fixed-width cone centered on the measured head produced 0.5004 hybrid AP. The learned, widened cone produced 0.5415. That ordering describes the pass scorer’s sensitivity to its inputs. The angular and field-of-view measurements above provide the direct evidence about orientation.

Only one fit match and one held-out match supplied measured head and torso pose. The intervals on angular error describe variation within the held-out game. Player-frames are repeated observations of the same players. Pose was available on roughly 66% of tracked player-frames in that game and 97% of passers at release. The 3D head direction is a proxy for the player’s viewing direction. The two matches without pose support a separate check on transfer of pass-risk prediction, where the AP interval includes zero. The three evaluation matches had previously been scored in Copilot’s study.

Nine focused tests passed. Checks covered future-frame perturbations, archived travel-rule equivalence, field-of-view geometry, uncertainty-dependent widening, and equivalence of the faster memory calculation. The development and evaluation travel baselines and the measured-head pass-risk reference reproduced the archived scores to published precision. Tracking and body-pose data were provided by SkillCorner. All example-level caches and learned weights are local to the experiment’s private directory.
