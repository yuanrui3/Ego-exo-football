# Phase 3 · Can the receiver turn a pass into an attack?

**Decision on 17 December 2026 — Keep the model and quiz unchanged.** Across 16 fresh World Cup matches, players who chose the suggested alternative more often kept the ball or got a shot away. The evidence for advancing at least 10 m while doing so was inconclusive. We cannot tell a player that taking the other option would have worked better.

[Validation tables](validation.md) · [Development tables](development.md) · [What the safety check excluded](diagnostics.md) · [Fixed protocol](protocol.md) · [Reproduction](README.md)

## What counted

The original rule selects the teammate with the lowest predicted failure risk. The tactical rule looks for a useful onward option within five percentage points of that risk, with estimated risk at most 20% and more than 1.8 m of projected clearance. The **simple comparison** keeps the change only if the projected lane at 0.8 seconds is at least as clear as the original. This was the benchmark from the [previous geometry study](../external_pff/report.md).

We looked at situations where those rules disagreed. Players decided which pass to try. We assigned an outcome only to their actual attempt, including incomplete passes. The main test asked whether a recorded action gained at least 10 m toward goal within five seconds of release and the team still had possession through second five or took a shot during that window. It required a verified receipt by the intended player and an uninterrupted sequence. A team could briefly gain 10 m and recycle the ball. A shot alone did not meet the progress requirement.

## Seven games to develop the test

We reused the frozen choices for 3813–3819 and recovered their pass identities. Of 226 open-play switches, players tried the proposed pass 40 times and the original 91 times. They targeted someone else 95 times.

The receiver played a qualifying forward pass to a third player 8/40 times after the proposal and 6/91 after the original. The proposal also had zero recorded first-pass failures against 10/91. Yet the main outcome was 7/40 versus 20/91, an adjusted difference of **+1.0 percentage point** with a 95% interval of −17.8 to +19.2. These observations informed the test design. They have no weight in the validation estimates.

## Sixteen fresh matches

The rules disagreed in 483 of 8,518 decisions with at least two options. Of 469 open-play disagreements, **98** attempts went to the proposed teammate, **163** to the original and **208** to someone else. Both choices were observed in 15 games. The comparison uses 261 attempts across different situations. Both groups satisfied the minimum sample requirement.

| What happened within five seconds | Original | Proposal | Adjusted difference, 95% interval |
|:---|---:|---:|---:|
| **Advanced ≥10 m and kept possession or shot** | **25/163 (15.3%)** | **20/98 (20.4%)** | **+2.9 pp [−9.7, +14.9]** |
| Kept possession or shot | 112/163 (68.7%) | 76/98 (77.6%) | +13.8 pp [+2.8, +25.4] |
| First pass incomplete | 11/163 (6.7%) | 5/98 (5.1%) | −1.0 pp [−7.0, +5.1] |
| Advanced ≥10 m on initial receipt | 19/163 (11.7%) | 7/98 (7.1%) | −9.8 pp [−18.8, −0.9] |
| Receiver made a qualifying onward pass | 12/163 (7.4%) | 15/98 (15.3%) | +8.0 pp [−3.4, +17.5] |
| Unpressured reception after pressure at release | 49/69 (71.0%) | 32/43 (74.4%) | +9.1 pp [−3.3, +20.6] |
| Box entry or shot | 3/163 (1.8%) | 1/98 (1.0%) | −2.2 pp [−6.2, +2.4] |
| Live turnover in own third | 3/163 (1.8%) | 1/98 (1.0%) | +1.2 pp [−1.8, +4.8] |

Percentages are observed rates. Differences compare proposal minus original after adjustment for match, passer position, observed defenders, reference risk and both available pass lengths. Intervals resample 16 whole games 10,000 times. A qualifying onward pass goes to a third player, gains at least 5 m from receipt and reaches at least 10 m beyond the original passer. There is no 25 m ceiling. Pressure includes PFF pressure on the player, attempted pressure and lane pressure. Rare shots and deep losses are too sparse for a reliable verdict.

**Two of three evidence requirements failed.** The progress interval includes zero. The upper bound on extra first-pass failures was +5.077 points, just above the preset +5 tolerance. This is uncertainty about safety, with a lower observed failure rate for the proposal. The lower bound on keeping possession or shooting cleared the −5 threshold. This last result was sensitive to the analysis. Its raw difference was +8.8 points [−1.5, +19.8], and the adjusted interval included zero under strict alignment and within-team comparisons.

## How stable is the conclusion?

- With observations ending **0.2002 seconds earlier**, the primary difference was −3.2 points [−13.8, +4.9]. The initial failure difference favored the proposal at −6.6 points [−12.0, −1.8]. Moving the observation cutoff also changes which proposals are made.
- With only sub-millisecond clock agreement the primary difference was approximately zero [−13.9, +15.1]. The prior arrival-time rule gave +10.6 [−2.9, +23.6]. These are overlapping subsets. Their point estimates cannot rank policies.
- In 71 pairs matched for similar circumstances in 15 games the proposal reached the main outcome 17 times versus 10, a difference of +9.9 points [−6.6, +28.2]. The option lengths were still quite different across groups. Within the same team and game the adjusted difference was +1.5 points [−12.6, +15.0].
- Removing Croatia–Brazil changed the main estimate from +2.9 to −1.2 points. Dropping each returning national team in turn yielded estimates from −5.8 to +7.6. Repeated teams limit how independently the matches represent football more broadly.

## What the extra comparison may be screening out

The prespecified broader comparison kept the risk limits and absolute clearance floor while allowing a lane narrower than the original. On 804 actual attempts, progress with retention or a shot occurred on **89/314 (28.3%)** proposed passes versus **81/490 (16.5%)** original choices. The adjusted difference was **+9.4 points [+2.8, +16.3]**. Its point estimate stayed positive when each game was omitted. This secondary result suggests a research direction. The earlier geometry study also found fewer clear first lanes when accepting all proposals.

We then examined the 543 attempts in the subset the simple comparison would veto. This was exploratory. The proposed passes that players attempted averaged 18.4 m with targets 2.5 m ahead, while the original choices averaged 13.6 m with targets 2.8 m behind. Their adjusted advantage of +12.0 points [+5.1, +20.7] shrank to −0.5 [−9.8, +10.0] when we also accounted for the chosen pass length and forward displacement. Going forward may be part of how the rule works. This check asks what information remains beyond that direction. The difference between the vetoed and accepted groups was itself uncertain.

Across all proposals, the qualifying onward-pass association remained +6.2 points [+0.1, +12.8] after that extra adjustment. This is a secondary, exploratory result among multiple checks. It is the clearest reason to study the receiver's next move separately.

## What to do next

Test the tactical score against a simple distance-and-direction benchmark on attempts with similar estimated risk. Make the receiver's completed forward pass to a third player the primary outcome and retain first-pass failure and possession safeguards. Develop that comparison on existing records and lock it before opening any of the **40 untouched matches**. For coaching, show what each receiver could do next and leave the verdict open when the evidence cannot separate the options.

## Data quality and limits

- Twelve group fixtures and four knockout fixtures were selected by ID. Only periods one and two were used. Of 15,174 eligible outfield passes, 11,541 met the strict clock check and 2,727 more belonged to entire halves with a verified uniform one-frame offset. The marker never moved. We excluded 906 attempts, including 900 clock failures. Belgium–Canada and Cameroon–Serbia each lost a half. No replacements were used.
- The analysis kept the prior frozen A-League models and their observation limits. Later events and receiver identities entered only after scoring. Three validation completions went to a different receiver and could not earn intended-receipt credit. Event snapshots can contain estimated positions. The [tables](validation.md) include a visible-position check. A pass in flight at second five could be confirmed by second eight, with no additional progress credited.
- Only 55.7% of open-play disagreements led to one of the two passes. Players may see options, instructions or risks the model misses. The groups differ in which passes were available. The findings are associations on observed attempts. They do not measure the outcome of an unplayed pass, assume players choose optimally or establish that changing the recommendation improves match results.
