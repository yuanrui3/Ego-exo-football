# What the quiz can say about a passing lane

**Use projection-based feedback with the original raw-margin cutoff.** In seven A-League games, the flagged lane ended up strictly clearest on 76.7% of decisions. Each game cleared the proposed 70% minimum, while the pooled rate fell short of 80%. The proposed 1.8 m floor gave a small improvement at equal coverage, but it beat one shared margin cutoff in only five games. The proposed adoption rule required six.

> At release, we projected the most room along this lane out of the options shown. In these seven games, about 7 in 10 lanes flagged this way were clear 0.8 seconds later.

Use “options shown” when the displayed options match the ones evaluated. Full tracking found 1,404 of 1,971 recommended lanes clear at the 0.8-second check. The study measures the distance from a defender to the passing lane at that instant. Pass completion and the time course of clearance are separate outcomes.

## Did the recommended lane have the most room?

Each comparison uses the same decision and every eligible teammate on it. A strict win requires the chosen lane’s measured defender distance at +0.8 seconds to exceed every alternative’s. Shared first place uses exact ties in the saved distances. The cutoff stayed frozen at 0.47465288696018776 m. All alternatives on the 1,971 flagged decisions could be graded. The suggested wording thresholds were supplied after the pooled strict-win rate was already known. They serve as editorial criteria here.

| Match | Strictly clearest | Tied for clearest | Another lane clearer | Mean 1 / options |
|---|---:|---:|---:|---:|
| Central Coast Mariners vs Melbourne City | 264/328 (80.5%) | 8 | 56 | 43.5% |
| Perth Glory vs Brisbane Roar | 208/282 (73.8%) | 7 | 67 | 43.2% |
| Auckland FC vs Central Coast Mariners | 239/306 (78.1%) | 13 | 54 | 42.9% |
| Melbourne City vs Central Coast Mariners | 259/337 (76.9%) | 12 | 66 | 43.1% |
| Wellington Phoenix vs Melbourne Victory | 157/209 (75.1%) | 2 | 50 | 42.6% |
| Western United vs Sydney FC | 194/254 (76.4%) | 12 | 48 | 43.0% |
| Western United vs Auckland FC | 191/255 (74.9%) | 8 | 56 | 42.4% |
| **Seven matches** | 1512/1971 (76.7%) | 62 | 397 | 43.0% |

The requested uniform-choice benchmark averages 1 divided by the number of options in each decision. Its pooled value is 43.0%. Counting tied maxima as zero possible strict wins gives a tie-adjusted random-pick rate of 41.7%. Crediting the model for shared first would give 79.86% (1,574/1,971).

| Lane situation at +0.8 s | Strictly clearest | Tied for clearest | Another lane clearer | Mean 1 / options |
|---|---:|---:|---:|---:|
| Every lane open | 500/583 (85.8%) | 22 | 61 | 46.6% |
| Mixed, recommended lane open | 774/821 (94.3%) | 11 | 36 | 39.7% |
| Mixed, recommended lane blocked | 0/128 (0.0%) | 0 | 128 | 42.9% |
| Every lane blocked | 238/439 (54.2%) | 29 | 172 | 44.4% |

The two mixed rows group decisions by the model’s own choice and its realized outcome. Their 1 / options values describe the option counts. Even where the chosen lane was strictly clearest, it could be covered by a defender. This happened in 238 decisions where every lane was blocked. [Ranking replay results](ranking_replay.json)

## Does the 1.8 m projected-clearance floor add anything?

The floor issues the frozen pick only when the original margin passes and the chosen lane has projected clearance greater than 1.8 m. No flagged lane was exactly on that boundary. This exploratory rule arose from inspecting the same games.

The floor issued 1,842 recommendations across 3,948 eligible decisions (46.7%), covering 34.2% of all 5,392 retained releases. At that overall coverage, the floor had 490 blocked picks and the margin-only comparison had 514, a 1.3 percentage-point difference. The original cutoff issued on 49.9% of eligible decisions with 28.8% blocked. Adding the floor removed 129 recommendations, including 77 blocked lanes. It caught 69 of the 439 cases where all options were blocked.

The single margin-only cutoff was 0.6747008516941269 m, chosen to match 1,842 recommendations pooled across the seven games. It gives the same overall coverage and one threshold across fixtures. As a second comparison, matching the number of recommendations within each fixture requires a different margin cutoff in each game. Both comparisons use margins to set coverage, before counting blocked picks.

| Match | Blocked / issued with floor | Blocked / issued at a single higher margin | Blocked / issued matching count within match |
|---|---:|---:|---:|
| Central Coast Mariners vs Melbourne City | 64/308 (20.8%) | 61/306 (19.9%) | 61/308 (19.8%) |
| Perth Glory vs Brisbane Roar | 70/260 (26.9%) | 72/263 (27.4%) | 72/260 (27.7%) |
| Auckland FC vs Central Coast Mariners | 71/298 (23.8%) | 76/294 (25.9%) | 76/298 (25.5%) |
| Melbourne City vs Central Coast Mariners | 67/306 (21.9%) | 79/308 (25.6%) | 78/306 (25.5%) |
| Wellington Phoenix vs Melbourne Victory | 65/196 (33.2%) | 73/205 (35.6%) | 69/196 (35.2%) |
| Western United vs Sydney FC | 77/239 (32.2%) | 74/231 (32.0%) | 79/239 (33.1%) |
| Western United vs Auckland FC | 76/235 (32.3%) | 79/235 (33.6%) | 79/235 (33.6%) |
| **Seven matches** | 490/1842 (26.6%) | 514/1842 (27.9%) | 514/1842 (27.9%) |

The floor had the lower blocked rate in five of seven games against the single higher cutoff, and six of seven when matching counts separately in each game. Its benefit under a single rule would need confirmation on fresh matches before changing the quiz. [Floor replay results](floor_replay.json) · [Original seven-game results](report.md)

## When a player chooses a different teammate

Use “too close to call” only after comparing that player’s chosen lane with the projected leader. Of 1,977 eligible decisions where the frozen rule stayed quiet, 705 had a projected leader ahead of the runner-up by at least the full margin cutoff. On those decisions, the risk model preferred another teammate. On a genuinely close pair the quiz could say, “Your lane and the other option had about the same projected room at release.”
