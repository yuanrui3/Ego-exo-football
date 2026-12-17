# What did the additional clearance rule exclude?

**Exploratory check after seeing the main result.** The policy and decision thresholds remain fixed. All proposals already passed the original risk budget and absolute clearance check. The additional comparison kept a proposal only if it had at least as much projected room as the original lane. The kept and vetoed subsets are disjoint. The final group combines them.

Every comparison is between observed attempts in different situations. The original and proposed columns show raw rates. Adjusted columns give differences in percentage points with 95% match bootstrap intervals. The final check also controls for chosen length and forward target displacement, which can be part of how a tactical pass works.

## Validation

| Proposals | Outcome | Original | Proposal | Adjusted | Also chosen geometry |
|:---|:---|---:|---:|---:|---:|
| Kept | Advance and keep or shoot | 25/163 (15.3%) | 20/98 (20.4%) | +2.9 [−9.7, +14.9] | +3.7 [−9.1, +14.9] |
| Kept | Keep or shoot | 112/163 (68.7%) | 76/98 (77.6%) | +13.8 [+2.8, +25.4] | +13.2 [+2.5, +24.4] |
| Kept | Incomplete | 11/163 (6.7%) | 5/98 (5.1%) | −1.0 [−7.0, +5.1] | −0.5 [−6.2, +5.6] |
| Kept | Advance | 39/163 (23.9%) | 24/98 (24.5%) | −3.8 [−17.0, +8.2] | −1.6 [−14.9, +8.6] |
| Kept | Advance on receipt | 19/163 (11.7%) | 7/98 (7.1%) | −9.8 [−18.8, −0.9] | −8.0 [−16.5, −0.0] |
| Kept | Next forward pass | 12/163 (7.4%) | 15/98 (15.3%) | +8.0 [−3.4, +17.5] | +8.5 [−3.6, +17.9] |
| Kept | Live loss | 25/163 (15.3%) | 17/98 (17.3%) | −0.0 [−7.2, +9.3] | +0.4 [−6.3, +9.6] |
| Kept | Deep loss | 3/163 (1.8%) | 1/98 (1.0%) | +1.2 [−1.8, +4.8] | +1.2 [−2.0, +5.4] |
| Vetoed | Advance and keep or shoot | 56/327 (17.1%) | 69/216 (31.9%) | +12.0 [+5.1, +20.7] | −0.5 [−9.8, +10.0] |
| Vetoed | Keep or shoot | 284/327 (86.9%) | 183/216 (84.7%) | −2.2 [−9.0, +4.6] | +1.4 [−7.0, +9.6] |
| Vetoed | Incomplete | 5/327 (1.5%) | 7/216 (3.2%) | +0.8 [−2.9, +3.6] | +0.1 [−3.8, +3.3] |
| Vetoed | Advance | 66/327 (20.2%) | 80/216 (37.0%) | +14.1 [+7.3, +21.7] | −1.3 [−9.8, +7.3] |
| Vetoed | Advance on receipt | 11/327 (3.4%) | 27/216 (12.5%) | +9.0 [+2.7, +14.9] | −1.5 [−6.8, +4.1] |
| Vetoed | Next forward pass | 42/327 (12.8%) | 46/216 (21.3%) | +5.2 [+0.1, +11.5] | +3.5 [−3.8, +11.1] |
| Vetoed | Live loss | 20/327 (6.1%) | 15/216 (6.9%) | −0.5 [−6.1, +4.8] | −2.2 [−9.2, +4.3] |
| Vetoed | Deep loss | 1/327 (0.3%) | 0/216 (0.0%) | −0.3 [−0.8, +0.0] | +0.0 [−0.3, +0.6] |
| All proposals | Advance and keep or shoot | 81/490 (16.5%) | 89/314 (28.3%) | +9.4 [+2.8, +16.3] | +3.6 [−3.9, +11.6] |
| All proposals | Keep or shoot | 396/490 (80.8%) | 259/314 (82.5%) | +3.6 [−3.5, +10.6] | +6.7 [−0.9, +14.5] |
| All proposals | Incomplete | 16/490 (3.3%) | 12/314 (3.8%) | −0.1 [−3.1, +2.5] | −1.3 [−4.9, +2.0] |
| All proposals | Advance | 105/490 (21.4%) | 104/314 (33.1%) | +8.2 [+2.7, +13.4] | −0.9 [−7.1, +5.5] |
| All proposals | Advance on receipt | 30/490 (6.1%) | 34/314 (10.8%) | +2.4 [−2.9, +7.2] | −5.0 [−9.5, −0.6] |
| All proposals | Next forward pass | 54/490 (11.0%) | 61/314 (19.4%) | +7.0 [+2.1, +12.5] | +6.2 [+0.1, +12.8] |
| All proposals | Live loss | 45/490 (9.2%) | 32/314 (10.2%) | −1.3 [−5.4, +2.4] | −2.3 [−6.3, +1.4] |
| All proposals | Deep loss | 4/490 (0.8%) | 1/314 (0.3%) | +0.4 [−0.4, +1.2] | +0.6 [+0.0, +1.1] |

The estimated progress-with-possession difference for vetoed proposals minus the difference for kept ones is +9.1 [−2.3, +21.8] points. Resampling keeps both groups from a fixture together. This is an interaction between two observed groups, with separate situation adjustments. It cannot establish the effect of removing a rule.

### Influence of a game or a returning team

Ranges below are the smallest and largest adjusted point estimates when dropping one game at a time. The next column drops every fixture featuring each returning national team in turn. They show how sensitive the estimates are to the sample composition.

| Proposals | Outcome | All | Omit one fixture | Omit a returning team |
|:---|:---|---:|---:|---:|
| Kept | Advance and keep or shoot | +2.9 | -1.2 to +5.1 | -5.8 to +7.6 |
| Kept | Keep or shoot | +13.8 | +10.8 to +16.3 | +10.2 to +16.9 |
| Kept | Next forward pass | +8.0 | +5.0 to +10.4 | +0.9 to +11.0 |
| Vetoed | Advance and keep or shoot | +12.0 | +8.8 to +13.3 | +8.9 to +15.0 |
| Vetoed | Keep or shoot | -2.2 | -3.5 to +0.2 | -5.7 to +0.5 |
| Vetoed | Next forward pass | +5.2 | +3.3 to +6.6 | +1.1 to +6.9 |
| All proposals | Advance and keep or shoot | +9.4 | +7.8 to +10.6 | +6.0 to +11.6 |
| All proposals | Keep or shoot | +3.6 | +2.1 to +5.4 | +0.8 to +6.2 |
| All proposals | Next forward pass | +7.0 | +5.2 to +8.2 | +2.6 to +8.6 |

## Development

| Proposals | Outcome | Original | Proposal | Adjusted | Also chosen geometry |
|:---|:---|---:|---:|---:|---:|
| Kept | Advance and keep or shoot | 20/91 (22.0%) | 7/40 (17.5%) | +1.0 [−17.8, +19.2] | +5.5 [−15.4, +37.9] |
| Kept | Keep or shoot | 65/91 (71.4%) | 34/40 (85.0%) | +12.9 [+2.8, +33.4] | +11.3 [+2.3, +39.8] |
| Kept | Incomplete | 10/91 (11.0%) | 0/40 (0.0%) | −14.5 [−24.4, −5.5] | −14.0 [−31.7, −5.5] |
| Kept | Advance | 24/91 (26.4%) | 10/40 (25.0%) | +7.5 [−6.2, +19.6] | +13.7 [−3.8, +39.1] |
| Kept | Advance on receipt | 14/91 (15.4%) | 1/40 (2.5%) | −8.1 [−22.0, +0.8] | −1.1 [−9.5, +10.4] |
| Kept | Next forward pass | 6/91 (6.6%) | 8/40 (20.0%) | +18.2 [+6.2, +33.1] | +16.9 [+4.6, +34.0] |
| Kept | Live loss | 12/91 (13.2%) | 1/40 (2.5%) | −12.2 [−25.5, −5.1] | −10.0 [−32.1, −4.3] |
| Kept | Deep loss | 2/91 (2.2%) | 0/40 (0.0%) | −1.2 [−4.3, +0.1] | −1.3 [−8.3, +0.0] |
| Vetoed | Advance and keep or shoot | 28/197 (14.2%) | 26/102 (25.5%) | +9.1 [+0.8, +14.1] | +3.3 [−10.0, +18.4] |
| Vetoed | Keep or shoot | 170/197 (86.3%) | 77/102 (75.5%) | −5.7 [−14.9, +4.0] | −10.5 [−22.8, +8.7] |
| Vetoed | Incomplete | 1/197 (0.5%) | 3/102 (2.9%) | +2.3 [−1.1, +5.1] | +4.2 [−1.1, +7.8] |
| Vetoed | Advance | 32/197 (16.2%) | 30/102 (29.4%) | +9.8 [+0.3, +16.1] | +6.3 [−12.3, +22.5] |
| Vetoed | Advance on receipt | 5/197 (2.5%) | 12/102 (11.8%) | +8.5 [+2.2, +14.0] | +0.2 [−5.6, +5.7] |
| Vetoed | Next forward pass | 18/197 (9.1%) | 14/102 (13.7%) | +4.2 [−4.8, +11.2] | +2.8 [−12.2, +16.4] |
| Vetoed | Live loss | 8/197 (4.1%) | 8/102 (7.8%) | −0.9 [−12.4, +6.4] | +1.8 [−14.3, +11.0] |
| Vetoed | Deep loss | 1/197 (0.5%) | 3/102 (2.9%) | +1.2 [−2.8, +5.4] | +4.0 [−2.5, +11.2] |
| All proposals | Advance and keep or shoot | 48/288 (16.7%) | 33/142 (23.2%) | +3.8 [−3.8, +9.8] | +1.6 [−7.8, +11.4] |
| All proposals | Keep or shoot | 235/288 (81.6%) | 111/142 (78.2%) | −1.9 [−8.5, +6.6] | −1.8 [−9.5, +8.4] |
| All proposals | Incomplete | 11/288 (3.8%) | 3/142 (2.1%) | −2.5 [−7.4, +1.8] | −3.4 [−9.8, +2.2] |
| All proposals | Advance | 56/288 (19.4%) | 40/142 (28.2%) | +6.1 [−3.4, +12.2] | +4.9 [−5.0, +13.6] |
| All proposals | Advance on receipt | 19/288 (6.6%) | 13/142 (9.2%) | +1.6 [−3.5, +7.1] | −3.5 [−8.1, +1.9] |
| All proposals | Next forward pass | 24/288 (8.3%) | 22/142 (15.5%) | +6.6 [−0.5, +12.9] | +7.7 [−2.3, +16.0] |
| All proposals | Live loss | 20/288 (6.9%) | 9/142 (6.3%) | −2.8 [−12.1, +3.9] | −2.8 [−13.7, +5.3] |
| All proposals | Deep loss | 3/288 (1.0%) | 3/142 (2.1%) | +1.1 [−2.6, +5.3] | +2.3 [−2.4, +7.5] |

The estimated progress-with-possession difference for vetoed proposals minus the difference for kept ones is +8.1 [−15.3, +29.2] points. Resampling keeps both groups from a fixture together. This is an interaction between two observed groups, with separate situation adjustments. It cannot establish the effect of removing a rule.

### Influence of a game or a returning team

Ranges below are the smallest and largest adjusted point estimates when dropping one game at a time. The next column drops every fixture featuring each returning national team in turn. They show how sensitive the estimates are to the sample composition.

| Proposals | Outcome | All | Omit one fixture | Omit a returning team |
|:---|:---|---:|---:|---:|
| Kept | Advance and keep or shoot | +1.0 | -3.9 to +7.1 | — |
| Kept | Keep or shoot | +12.9 | +8.8 to +19.4 | — |
| Kept | Next forward pass | +18.2 | +15.9 to +24.6 | — |
| Vetoed | Advance and keep or shoot | +9.1 | +7.3 to +12.6 | — |
| Vetoed | Keep or shoot | -5.7 | -8.7 to -2.5 | — |
| Vetoed | Next forward pass | +4.2 | +1.8 to +7.7 | — |
| All proposals | Advance and keep or shoot | +3.8 | +1.5 to +5.6 | — |
| All proposals | Keep or shoot | -1.9 | -4.6 to +0.5 | — |
| All proposals | Next forward pass | +6.6 | +4.2 to +9.3 | — |
