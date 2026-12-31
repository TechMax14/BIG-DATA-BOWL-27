# Built to Protect: A Big Ugly Evaluation

*Exploring pass protection through Combine and NFL player tracking.*

![Built to Protect](../visuals/thumbnails/Built_to_Protect_Midnight.png)

What movements help make an NFL pass protector effective? Is it how quickly a lineman gets out of his stance, how smoothly he moves laterally, or how well he adjusts when a defender changes direction? And can the NFL Scouting Combine help us identify those capabilities before a prospect ever plays an NFL snap?

Athletic ability is only part of the equation. Centers, guards and tackles face different assignments, defenders and protection schemes. Moving quickly is valuable, but moving effectively within an assignment is what matters on Sundays.

Using tracking from 66 offensive linemen across the 2023–2025 draft classes, we investigate three questions:

- Which early movement patterns are associated with more or less pressure in NFL pass-protection?
- What can tracking data from three existing OL Combine drills tell us about prospects?
- How reliably do those measurements translate to NFL movement and effectiveness, and how might the Combine improve evaluation?

Tracking data reveals how a player moves, but not necessarily why. Blocking assignments, hand placement, full defender interactions, and coaching cues during drills were unavailable in our analysis.

So, rather than explaining an entire protection assignment, we focus on one pivital moment: **the first second after the snap.**

## 1 | What Makes an NFL Pass Protector?

Consider two pass-protection plays by LA Chargers tackle Joe Alt against Denver in 2024. Same player, same game, similar quarterback dropback durations, but two distinctly different first seconds.

On one play, Alt moves quickly laterally with almost no retreat. No pressure is attributed to him. On the other, he retreats nearly two yards with less lateral movement. Pressure is attributed to him 2.7 seconds after the snap.

**F01 | Two first seconds by Joe Alt**
![](../visuals/animations/F01_Joe_Alt_replay_Kaggle.gif)
*Two selected opportunities. Movement is observed from the snap; pressure attribution occurs later. Both tracks share a snap-relative coordinate system.*

Was one movement pattern more effective? A slide protection can emphasize lateral movement over depth; a designed rollout can shift the pocket. Without the protection call, assignment, or complete defender and teammate interactions, we cannot tell from these plays alone.

But across thousands of opportunities, do these movement differences reveal a broader pattern?

We examined 47,587 first-second pre-pressure pass-protection opportunities involving 66 linemen across 688 NFL games. This window retains over 99% of initially eligible opportunities, compared with approximately 81% for two seconds.

Two measurements describe these movements:

- **Retreat depth:** How far backward a lineman moves from his starting position.
- **Lateral speed:** How quickly he moves from side to side.

We classified these measurements relative to each player's position on the play.

**F02 | Early movement and pressure**
![](../visuals/figures/F02_movement_pressure.png)
*All nine relative movement profiles and observed support. Model-estimated pressure rates, not raw cell rates; the three context checks preserve the focal contrast.*

After accounting for position, formation, and season, relatively low retreat depth and high lateral speed corresponded to an estimated pressure rate of 3.08%, compared with 14.51% for high retreat depth and low lateral speed.

That represents an 11.44 percentage-point difference (95% interval: 9.71–13.17). The association persists with additional context adjustments and across one- and two-second windows on a common sample.

This does not mean a tackle should abandon his depth against an edge rusher, or that a guard should always prioritize lateral speed. Football requires linemen to execute their assigned protections, not simply reproduce a particular movement profile.

**What our research establishes is that early movement contains meaningful information about NFL pass protection.**

*Can the Combine capture the movement capabilities involved in that first second of NFL pass protection?*

## 2 | What Big Uglies Do in Indy

An offensive lineman's Combine evaluation goes beyond his 40-yard dash and bench press. Position-specific drills let scouts and coaches observe movements associated with his on-field responsibilities.

We extracted 32 measurements across these three existing offensive-line drills to understand how prospects move, not simply how quickly they finish.

### Pass Rush Drop — Establish the pocket

From a football stance, a lineman kicks backward and outward into a pass set, simulating how he establishes position against a pass rusher. Coaches observe his set angle, footwork, balance, and depth.

**What we measure:** Early retreat depth, movement speed, and the balance between backward and lateral movement.

### Five-Yard Wave — Change direction

The athlete rises from the ground and responds to coaching directions, moving forward, backward, and laterally before typically finishing with a short sprint. Coaches observe how he controls his momentum through changes of direction.

**What we measure:** Initial movement, directional changes, braking and reacceleration.

### Pass Protection Mirror — Stay in front

From a pass-protection stance, the athlete mirrors a coach or partner laterally while maintaining balance, body control, and a stable blocking position.

**What we measure:** Lateral speed, distance traveled, and consistency of longitudinal positioning.

**F03 | Three drills, three movement tasks**
![](../visuals/figures/F03_three_drills.png)
*Guyton’s four recorded examples. The existing drill paths are shown on their original scales and in drill-specific phases; estimated onset is not a logged cue.*

Consider 2024 first-round tackle Tyler Guyton. His two Pass Rush Drop attempts produced first-second retreat depths of 1.37 and 1.63 yards. The Wave and Mirror reveal directional changes and lateral movement.

Rather than reducing a prospect to a single drill time, tracking data offers a more detailed movement profile. These measurements describe movement, not necessarily blocking technique, and limited repetitions make it difficult to determine how consistently prospects reproduce those movements.

**The next question is whether these capabilities translate from Indianapolis to Sundays.**

## 3 | From Combine to NFL

At the Combine, 2024 first-round tackles Tyler Guyton and J.C. Latham demonstrated nearly identical first-second Pass Rush Drop depths: 1.50 and 1.53 yards, respectively.

Yet their typical NFL retreat depths in the first second were 1.06 and 1.47 yards. Although the middle 50% of their NFL depths overlap, similar Combine measurements do not guarantee similar movement on Sundays.

Across our small cohort, none of the five tested movement relationships demonstrated reliable translation from the Combine to the NFL.

But can Combine tracking help us evaluate pass-protection effectiveness?

We developed two player-level measurements:

- **Pressure Over Expected (POE):** How much more or less pressure is attributed to a lineman than our model expects from his playing context.
- **Movement Profile Balance (MPB):** The percentage-point difference in how often a lineman exhibits movement profiles associated with lower versus higher pressure.

We tested whether tracking could improve predictions beyond traditional Combine results.

**F04 | Does Combine movement translate?**
![](../visuals/figures/F04_combine_to_nfl.png)
*Top: Guyton–Latham comparison. Bottom left: all five correlation intervals include zero. Bottom right: neither prediction error change establishes reliable improvement; lower error is better.*

We trained models on two draft classes and tested on the third, rotating through all three. Adding tracking reduced average POE prediction error from 2.35 to 2.28 percentage points, a small, uncertain, and inconsistent improvement. MPB prediction error increased.

Our results do not establish that Combine tracking reliably predicts NFL pass-protection effectiveness. That does not mean the existing drills lack value.

Instead, our findings highlight an important distinction: gaining depth, moving laterally, and changing direction are measurable capabilities. Applying them against an NFL defender within an assigned protection scheme is a different challenge.

*Rather than using these measurements to grade prospects, could we use them to guide a better scouting evaluation?*

## 4 | Scouting Beyond the Stopwatch

Consider Zach Frazier and Cooper Beebe, two 2024 interior offensive line prospects. Both played center on every eligible NFL pass-protection opportunity in our sample.

Their Combine tracking reveals nearly identical Mirror lateral speeds, but differences in pass-set depth, braking, and reacceleration.

**F05 | Scouting through a movement profile**
![](../visuals/figures/F05_scouting_review.png)

Both allowed less pressure than our context model expected: Frazier by 2.11 percentage points and Beebe by 0.90. Beebe recorded larger values in three out of four measured Combine traits, yet Frazier’s POE was 1.21 percentage points lower at the next level.

But even without reliable NFL predictions, tracking offers scouts a new way to compare prospects:

**F05b | Player vs. player**
![](../visuals/figures/F05b_player_comparison.png)
*Derived metrics are ranked among 11 available interior-line prospects from their draft class; not graded on overall ability or NFL potential.*

Rather than ranking athletes, these measurements can guide a scout’s film review. A shallower Combine set could prompt a closer look at college plays requiring greater depth. Scouts might ask:

- **Pass set:** Can he establish appropriate depth and maintain leverage against different rushers?
- **Lateral movement:** Can he mirror a defender without opening a lane to the quarterback?
- **Braking and redirection:** Can he counter a change of direction while maintaining his balance and protecting his assigned space?

Larger measurements are not necessarily better, and these NFL outcomes are retrospective, not Combine predictions.

**Tracking can help scouts identify what to look for. Film can help explain how those movements are applied on the field.**

*What if the Combine could evaluate these movement capabilities together, in a task designed for pass protection?*

## 5 | Built to Protect, Designed to Evaluate

A tackle protecting the pocket’s edge faces different responsibilities from a guard or center inside. Should the Combine evaluate their movements identically?

In the first second of NFL pass protection, tackles exhibited greater median retreat depth than guards, while typical lateral speeds were similar across positions.

**F06 | Three positions, overlapping demands**
![](../visuals/figures/F06_position_demands.png)
*Actual center, guard and tackle alignments. Equal player weights; ranges show observed movement, not confidence intervals. The 95% contrast interval is separate. The 63–70% overlap describes shared depth-and-speed distributions between position pairs, not the proportion of players.*

Despite considerable overlap, these distributions motivate a shared task adapted to each position's responsibilities.

### Introducing the Adaptive Pass Protection Test (APP)

What if we combined the Pass Rush Drop, Five-Yard Wave and Pass Protection Mirror into one drill that mimics NFL pass pro movements?

Rather than simply measuring speed, APP would evaluate pass sets, cue responses, directional changes, and control of assigned space.

**F07 | The Adaptive Pass Protection Test**
![](../visuals/animations/F07_APP_position_demo.gif)
*Proposed non-contact task; illustrative left and right assignments and adjustable depth bands. Paths, widths and timing are not measured or validated; the center straight-set option is a candidate third task.*

**F07b | APP protocol and position-specific assignments**
![](../visuals/figures/F07_APP_position_protocol.png)
Four stages:
- **Set:** From a position-appropriate stance, acquire an assigned pass-set depth.
- **Respond:** On a coach's cue, move laterally while maintaining that depth.
- **Brake:** On a second cue, slow down and change direction.
- **Recover:** Reaccelerate in the opposite direction while remaining within the assigned protection area.

Tackles would perform a deeper, angled pass set; guards, a shallower, straight set. Centers would begin over a football. Coaches would pilot dimensions rather than prescribing them from NFL averages.

Tackles and guards would complete mandatory left/right reps, with an optional third attempt on their preferred side. Centers would pair left and right slides with a straight-back set.

Synchronized start signals and directional cues would let us measure set depth, response time, lateral speed, braking, redirection, recovery, and adherence to assigned space. Retaining every attempt would assess consistency, not just best performance.

Before implementation, athletes would repeat balanced trials across sessions to assess the drill's practicality and measurement consistency. Independent future draft classes would test whether APP adds useful information beyond existing drills and traditional Combine measurements.

APP is a non-contact evaluation proposal. It cannot independently assess hand technique, anchor strength, pass rush recognition, or overall blocking ability. **Its purpose is to investigate whether measuring movement within a more football-specific task can improve prospect evaluation.**

*The objective is not simply to find the fastest-moving Big Boys, but to better understand how they might apply their movement capabilities in NFL pass protection.*

## The Takeaway

Successful pass protection requires offensive linemen to apply their athletic abilities within the demands of a football assignment.

Our research identifies meaningful associations between early NFL movement and pressure, and demonstrates the challenges of translating Combine measurements into reliable NFL evaluations.

APP represents a proposed next step toward evaluating these movement capabilities together, in a more football-specific setting. Run-blocking could also be evaluated with a similar approach with modified analysis.

**For the offensive line prospects of the future, perhaps the next evolution of the Combine lies not simply in measuring how fast they move, but in understanding how they are *built to protect*.**
