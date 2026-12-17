# Does player identity improve receiver preference estimates?

**Stop at team and role for now.** Adding a player-specific adjustment to the team/role policy produced one additional correct first choice in 1,860 development decisions. Mean reciprocal rank (MRR) improved by 0.00028, with a paired three-match bootstrap interval from −0.00040 to +0.00116. One game improved, one declined and the third had only previously unseen passers. Mean negative log likelihood increased by 0.00036. The prespecified consistency gate failed.

## Who repeated?

Six original fit games ran from November 23, 2024 through January 10, 2025. They supplied 4,166 target-present choices by 140 outfield passers. The three unchanged development matches ran from January 26 through March 7, 2025. The causal menu covered 2,085 of 2,161 eligible development releases, with the actual intended target present in 1,860. The same target-availability rule applied to fit and evaluation. Each method saw the identical menu, including incomplete passes.

| Exposure before development | Dev passers | Dev choices | Team/role MRR | With player adjustment |
|---|---:|---:|---:|---:|
| No fit game | 39 | 995 | 0.62424 | 0.62424 |
| One fit game | 18 | 456 | 0.60240 | 0.59997 |
| Two fit games | 8 | 409 | 0.61599 | 0.61998 |

Across all nine games, 59 IDs occurred in two or more fixtures. All repeated IDs had consistent recorded birth dates. One had a name-spelling variation. Just one repeated ID changed team, 14 changed broad role group and 37 changed the narrower position acronym. Among the 865 choices by development passers seen in fit, 709 came in a previously seen team/role combination and 156 in a different combination. Player adjustments changed MRR on these subsets by −0.00001 and +0.00341 respectively. Player, team and role effects remain difficult to disentangle.

## Receiver-choice results

| Policy | Dev top-1 | Dev MRR | Dev negative log likelihood |
|---|---:|---:|---:|
| Pooled geometry and visibility | 40.65% | 0.60819 | 1.66767 |
| Add passer role | 41.29% | 0.61572 | 1.64242 |
| Add team within role | 41.61% | 0.61707 | 1.64276 |
| Add passer-specific adjustment | 41.67% | 0.61736 | 1.64312 |

| Development match | Choices | Team/role MRR | With player adjustment |
|---|---:|---:|---:|
| 1986691 | 623 | 0.60600 | 0.60548 |
| 1996436 | 549 | 0.61215 | 0.61369 |
| 2006229 | 688 | 0.63103 | 0.63103 |

These figures describe agreement with the intended receiver. The benchmark provides no verified gaze, individual execution-skill estimates or optimal-action labels. No personalized coaching verdict follows from the small improvement on the eight passers with two fit games.

## Model and reproducibility

The option set, observer and detected-only coordinates reuse P2’s causal implementation. This experiment fits a new receiver-choice policy using each teammate’s estimated distance and direction, lateral separation, last-seen age and whether they are on the passer’s flank. The target ID enters only the evaluated/trained choice label. Only the group adjustment uses passer identity, team and match-listed role. Operational use would require that role to be known at release. Team/role metadata carries no future position, score or pass outcome. All candidates compete within the same release using a conditional logistic model. Each successive stage fits a shrunken residual with earlier scores fixed and gives unseen groups a zero adjustment. The fixed penalties in the [protocol](protocol.json) use no development selection. The model is small and tests one form of individual preference.

The [machine-readable results](metrics.json) include only aggregated counts and comparisons. Of the 65 development passers, 42 appeared in a single development game and 23 appeared in two. Within-player cross-game uncertainty is unidentifiable for the former. Published summaries contain no player names, provider IDs or pass-level records.

Run from the workspace root using the installed environment and the original nine local tracking/event files. The study checks source event hashes, cache presence, split identity, date ordering and repeated-ID consistency. CPU execution took 7.6 s after imports with two numerical threads. Fitting is deterministic. Score ties reuse seed 20261214. The two synthetic tests check directional shrinkage, zero adjustment for unseen groups, per-menu probability sums and tie handling.

```powershell
.\football_tactical_llm_starter_v2\.venv\Scripts\python.exe -B -m unittest discover -s research_20261214/p4 -p test_preferences.py
.\football_tactical_llm_starter_v2\.venv\Scripts\python.exe -B research_20261214/p4/run_preferences.py
```
