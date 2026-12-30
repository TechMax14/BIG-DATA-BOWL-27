# Built to Protect: A Big Ugly Appendix
## Scientific evidence, methods and reproducibility

*NFL Big Data Bowl 2027 · Open Track*

The main writeup tells the football story. This companion provides the evidence behind the figures, definitions of the measurements, research limitations, and instructions for reproducing the principal empirical analyses. It is written to be read without running code.

**Contents**

1. Study population and window sensitivity
2. NFL movement and pressure (F01–F02)
3. Combine drill measurements (F03)
4. Movement translation and retrospective prediction (F04)
5. Scouting comparison (F05)
6. Position-specific movement demands (F06)
7. Adaptive Pass Protection Test pilot (F07)
8. Exploratory evidence and measurement dictionary
9. Sources and reproducibility

**Scientific boundary:** Early NFL movement is associated with pressure in this cohort. Combine tracking did not demonstrate reliable prediction of NFL pass-protection effectiveness. APP is a proposed drill, not a validated evaluation.

## 1. Study population and window sensitivity

The study uses the NFL Big Data Bowl tracking, player-play, player, game and Combine data to investigate NFL pass protection and prospect movement. The 66-player cohort requires relevant Wave/Mirror coverage and at least 100 NFL pass-protection evaluations after cohort filtering; Drop coverage is 65. Of 47,877 evaluated opportunities, 47,587 enter the primary sample with 4,020 attributed pressures. These are selected drafted linemen with sufficient exposure, not all entrants or all NFL linemen.

The analysis defines both 1.0 s (primary) and 2.0 s (secondary) windows; 47,587/47,877 (99.39%) versus 39,008/47,877 (81.48%) complete pre-pressure opportunities, with 4,020 and 3,581 attributed pressures respectively.

Window eligibility requires valid contiguous tracked frames, recorded dropback duration and end-event support; a pressure-tagged opportunity also needs valid pressure timing strictly after the window. Ten 0.1-second displacement intervals support the 1 s lateral P90.

The 2 s sample has 8,579 fewer opportunities (18.03% relative to the 1 s sample); differing eligibility can change the population and estimates. Sensitivity calculations reuse the verified movement cache; they are not an independent validation of the raw tracking. The 2 s population is entirely nested in the 1 s population. The primary 1 s model reproduces all nine standardized probabilities, support and contrast interval when replayed.

On the common 39,008 opportunities, applying original 1 s bins gives a 10.36 pp gap (95% CI 8.53–12.20); rebinning 1 s within alignment on the common sample gives 10.22 pp (8.29–12.16); analogous 2 s bins give 8.67 pp (6.26–11.07). All nine cells meet the existing support gates in all four models.

The context model uses actual position, formation (pooling frozen from the full primary sample) and season. Conditional clustered intervals are not intervals for paired differences across windows.

The analysis does not evaluate 0.5 or 1.5 s windows and does not establish an optimal duration. Longer-window cohorts exclude short and early-pressure plays; the common-subset analysis answers a different conditional question.

### Window eligibility

| Window | Eligible opportunities | Pre-pressure sample | Coverage | Attributed pressures |
| --- | --- | --- | --- | --- |
| 1 s | 47,877 | 47,587 | 99.39% | 4,020 |
| 2 s | 47,877 | 39,008 | 81.48% | 3,581 |

The same 39,008 opportunities are used in the three common-sample rows below.

### Window sensitivity — estimated pressure contrast

| Window and bin definition | Opportunities | Low depth / high lateral | High depth / low lateral | Gap (pp) | 95% interval (pp) |
| --- | --- | --- | --- | --- | --- |
| 1s full — primary sample | 47,587 | 3.08% | 14.51% | 11.44 | 9.71 to 13.17 |
| 1s common — original bins | 39,008 | 4.06% | 14.42% | 10.36 | 8.53 to 12.20 |
| 1s common — re-binned | 39,008 | 4.20% | 14.43% | 10.22 | 8.29 to 12.16 |
| 2s common — re-binned | 39,008 | 3.74% | 12.41% | 8.67 | 6.26 to 11.07 |

Replayed on Kaggle against the approved evidence tables, including all four model estimates and support. Conditional intervals are not intervals for differences between windows.

## 2. NFL movement and pressure (F01–F02)

Joint categories are defined by actual C/G/T alignment (outer fifths, central three fifths). The primary model uses saturated joint categories and additive position, formation and season, standardized on the observed context mix. The conditional 95% intervals use two-way player/game-cluster sandwich covariance with finite-cluster corrections and a normal delta-method contrast.

Low-depth/high-lateral versus high-depth/low-lateral: 3.08% vs 14.51%, difference 11.44 pp (9.71–13.17). Added pre-snap context: 3.20% vs 13.78%, difference 10.58 pp (8.88–12.28). Added context, one recorded rusher: 3.46% vs 13.79%, difference 10.33 pp (8.49–12.17), 44,258 opportunities. The subgroup has its own standardization mix; one recorded rusher is not necessarily an isolated one-on-one block.

These are estimated probabilities, not observed cell rates, causal effects or optimal movement targets.

Alt: 2024 week 16, LAC–DEN, plays 1222 and 1868; shotgun and one recorded rusher each, different down/distance. Recorded dropback durations 2.452 and 2.653 s from the recorded NFL play context, not inferred from the replay or used as proof of comparable assignments. Eleven observed positions per play at 0.1-second increments; no invented defender or quarterback positions, no interpolated NFL paths. Signed retreat −0.05 vs +1.90 yd; lateral absolute-velocity P90 2.31 vs 0.50 yd/s. Pressure on the second play at 2.7 s. Cases are illustrations, including same-profile opposite-outcome counterexamples.

### All nine movement profiles (F02)

| Depth | Lateral speed | Opportunities | Observed pressures | Estimated pressure | 95% interval |
| --- | --- | --- | --- | --- | --- |
| Low | Low | 1,048 | 50 | 4.79% | 3.43–6.16% |
| Low | Middle | 3,375 | 143 | 4.21% | 3.59–4.84% |
| Low | High | 5,114 | 164 | 3.08% | 2.51–3.65% |
| Middle | Low | 6,887 | 619 | 9.07% | 8.24–9.90% |
| Middle | Middle | 17,719 | 1,649 | 9.35% | 8.81–9.90% |
| Middle | High | 3,962 | 228 | 5.69% | 4.79–6.58% |
| High | Low | 1,798 | 260 | 14.51% | 12.78–16.25% |
| High | Middle | 7,268 | 864 | 12.01% | 11.11–12.91% |
| High | High | 416 | 43 | 10.94% | 7.90–13.99% |

The estimated rates are standardized on the observed context mix; the counts show observed support, not the denominators of a raw conditional rate calculation.

## 3. Combine drill measurements (F03)

32 descriptive features (10 Drop, 12 Wave, 10 Mirror) from tracking, not independent skills. Guyton’s four recordings use plots of the measured trajectories, not reconstructed coordinates. Drop uses estimated onset (bounded endpoint interpolation in the original); Wave and Mirror use different phase definitions. Wave median lateral braking 2.92 yd/s² and reacceleration 3.03 yd/s² from three detected lateral reversals; Mirror lateral P90 3.00 yd/s. Acceleration, cue response and body position are not direct measurements of foot placement, force or technique.

## 4. Movement translation and retrospective prediction (F04)

### Movement translation

Five prespecified player-level adjusted rank correlations (draft class and pre-draft position) have pointwise 95% player-bootstrap intervals crossing zero. Largest positive point estimate: Drop depth, +0.205 (−0.049, +0.420). Guyton and Latham NFL opportunity support is 775 and 1,081; Combine support is two and one Drop recordings respectively. NFL IQRs are observed spread, not uncertainty intervals.

### Retrospective prediction

Six model blocks, three held-out draft classes, fold-specific target construction and preprocessing.

Conventional Combine (M2) versus conventional plus tracking (M4): POE MAE 2.346 → 2.281 pp; population-mean baseline 2.304 pp. Gain 0.065 pp (paired conditional player-bootstrap 95% interval −0.006 to +0.139 pp), 2.78% relative improvement in MAE. 35 players improved, 31 worsened.

Only 5/10 repeated player-CV runs improved POE error; all six pooled POE R² values were negative.

Adding tracking worsened movement-profile-balance holdout MAE by 2.78% (9.899 → 10.174 pp; training-mean baseline 8.870 pp; paired gain −0.275 pp, interval −1.263 to +0.754 pp).

Zero of 192 primary adjusted feature-to-effectiveness associations survived family-specific false discovery rate correction.

These results do not establish reliable effectiveness prediction or prove the Combine useless. Repeated CV and fixed descriptive targets are sensitivity analyses, not independent prospective validation.

### Model comparison — draft-class holdout

| Held-out target | Conventional Combine (M2) MAE | Conventional + tracking (M4) MAE | Mean-only baseline MAE |
| --- | ---: | ---: | ---: |
| Pressure over expected | 2.346 pp | 2.281 pp | 2.304 pp |
| Movement-profile balance | 9.899 pp | 10.174 pp | 8.870 pp |

Adding tracking reduced POE error only slightly and increased MPB error. Repeated-player CV is a within-cohort sensitivity test, not an independent prospective test.

### Target definitions and movement-profile thresholds

POE = 100 × mean(observed pressure indicator − context-model expected probability).

MPB = percentage of opportunities classified low-depth/high-lateral minus percentage classified high-depth/low-lateral. Its position-relative tertile thresholds use approximately the lower and upper thirds, not the outer fifths used for the F02 nine-cell visualization.

Threshold equality conventions are specified in the target-construction code; descriptive targets and held-out model targets are distinct. Predictive target construction fits thresholds and context models using training data, not held-out draft-class data.

MPB summarizes a movement pattern, not an independent measure of protection quality. An illustrative MPB of +10 pp could mean 25% favorable-profile and 15% unfavorable-profile opportunities; it does not mean 10% fewer pressures. The F02 extreme-bin visualization and MPB target construction therefore answer related but distinct questions.

## 5. Selected scouting comparison (F05)

Frazier and Beebe are two selected 2024 IOL prospects; both played center in all eligible NFL opportunities in the sample. NFL outcomes refer only to the observed opportunities, not entire careers. Frazier: depth 1.05 yd, Mirror P90 2.33 yd/s, Wave brake/reaccelerate 2.22/3.33 yd/s². Beebe: 1.28 yd, 2.33 yd/s, 3.15/4.05 yd/s². Two Drop attempts each, one Wave and Mirror each; three versus two lateral reversal events. The 11-player reference group percentiles are midpoint magnitude ranks, not grades, calculated relative to the 11 measured prospects. Pressure over expected comes from the retrospective context model and is not a Combine prediction.

### Combine movement magnitude and rank

| Trait | Unit | Frazier | Rank | Beebe | Rank |
| --- | --- | --- | --- | --- | --- |
| Drop · first-second depth | yd | 1.05 | 8/11 | 1.28 | 1/11 |
| Mirror · fast lateral speed | yd/s | 2.33 | 9/11 | 2.33 | 9/11 |
| Wave · lateral braking | yd/s² | 2.22 | 11/11 | 3.15 | 4/11 |
| Wave · lateral reacceleration | yd/s² | 3.33 | 9/11 | 4.05 | 2/11 |

Rank 1 = largest measured magnitude, not best technique or highest prospect grade. Frozen comparison evidence; the F05 visualization is presented in the main writeup.

## 6. Position-specific movement demands (F06)

Exact player-play context join; 6,213 center observations/11 players, 21,511 guard/41 players, 19,863 tackle/31 players. Player counts overlap across positions; 290 of 47,877 initial opportunities excluded from primary.

Player-balanced signed depth medians C 1.04, G 0.82, T 1.25 yd. Lateral P90 medians C 0.93, G 0.90, T 0.91 yd/s.

Median depth contrasts (B−A): C→G −0.22 (−0.47, 0.04), C→T +0.21 (0.03, 0.55), G→T +0.43 (0.33, 0.61); all lateral contrasts have conditional intervals spanning zero.

1,000 bootstrap replicates; descriptive comparisons not joint context adjustments. Observed ranges are not confidence intervals.

Joint overlap of 62.9–70.1% means shared probability mass in a fixed 0.5 yd × 0.5 yd/s grid, not a percentage of players; bin-dependent. Substantial within-player variation and positional overlap argue against fixed geometry inferred from medians. Not evidence of position equivalence, optimal depth, differing corridor width or causal effects.

### Player-balanced estimates

| Actual NFL alignment | Players | Opportunities | Median depth (yd) | Median lateral P90 (yd/s) |
| --- | ---: | ---: | ---: | ---: |
| Center | 11 | 6,213 | 1.04 | 0.93 |
| Guard | 41 | 21,511 | 0.82 | 0.90 |
| Tackle | 31 | 19,863 | 1.25 | 0.91 |

### Median contrasts (B − A)

| Comparison | Depth difference (yd) | 95% interval | Lateral P90 difference (yd/s) | 95% interval |
| --- | ---: | --- | ---: | --- |
| C → G | −0.22 | −0.47 to 0.04 | −0.03 | −0.30 to 0.19 |
| C → T | +0.21 | 0.03 to 0.55 | −0.02 | −0.29 to 0.20 |
| G → T | +0.43 | 0.33 to 0.61 | +0.01 | −0.10 to 0.121 |

Player-balanced joint overlap on the 0.5 yd × 0.5 yd/s grid: C–G 66.9%, C–T 70.1%, G–T 62.9%. Positional estimates, contrasts and overlap were reproduced from the Kaggle movement cache, at the displayed precision. They are descriptive distributions, not task geometry recommendations.

## 7. Adaptive Pass Protection Test pilot (F07)

The position schematic uses an angled/deeper tackle path, shallower guard path and ball-start center path; these are constructed examples, not trajectories extracted from tracking or claims about universal pass-set technique.

The schematic holds corridor width constant and illustrates a slightly taller tackle depth band as a candidate tolerance to pilot, not a validated allowance. Neither target depth nor band size is calibrated from empirical medians; deeper sets alone do not establish a need for wider depth tolerance.

A coach chooses stance and assigned set; first lateral direction is prescribed, the cue is logged after readiness, counter-cue timing is unannounced within matched pilot conditions, and stop is logged. Direction accuracy and cue-to-motion delay do not establish choice reaction time because the direction is known. A randomized-direction variant is a distinct test.

Candidate measurements: signed depth at 1 s from start, cue-to-motion latency, direction accuracy, lateral P90, braking, time to reverse, reacceleration and adherence/exits after acquisition; event and measurement rules must be piloted.

Guard/tackle two required mirrored assignments counterbalanced, plus same-side athlete-choice repeat retained separately. Center candidate third straight-back ball-start set uses assigned, balanced first lateral side; this is a distinct task, not a retest or part of a common composite score. Retain all trials, invalid attempts and protocol deviations; no best-per-feature selection. No forward sprint in core test; optional exit can be assessed separately.

Establish feasibility, cue synchrony, balanced repetitions and repeat-session reliability before operationalizing a three-attempt proposal.

Future independent preregistered class comparison against conventional and existing tracking measures plus assignment/defender-aware film analysis is necessary before effectiveness claims. No calibrated task dimensions, thresholds, timing, score or predictive effect; animation timing is illustrative.

### Why a combined task?

F02 motivates studying depth and lateral movement together without prescribing a universally optimal set; F03 supplies measurable capabilities and exposes the missing cue-time limitation; F04 shows why a new task needs incremental validation; F05 illustrates the value of trait-specific film questions, and F06 motivates testing position-aware candidate set geometry while holding lateral demands comparable. Neither braking nor redirection has been established as an independent NFL performance predictor here.

### Administration

Coaches establish safe, position-appropriate stances and candidate set depths. Record a synchronized start signal, readiness and first lateral cue, subsequent counter-cue, and stop. Prescribe the first side in advance, standardize cue timing rules and counterbalance sides/order; log actual timestamps. Counter-cue timing can be unannounced within matched pilot conditions. Do not vary difficulty between prospects without recording it. End the core task in the assigned protection area rather than rewarding an unrelated forward sprint.

### Measurement

Track signed depth at 1 s, time to acquire the set, cue-to-motion latency, direction accuracy, lateral P90, braking magnitude, reversal latency, post-reversal reacceleration and time outside the assigned depth/space band. Candidate event and adherence definitions require pilot calibration. A known first direction is a response-to-cue test, not choice reaction. Record missed cues, corridor exits, invalid trials, protocol deviations, and raw trajectories. No composite prospect grade or predetermined cutoffs.

### Attempt policy

Operational proposal: tackle/guard mandatory mirrored left and right attempts, counterbalanced; optional third attempt repeating the preferred side. A preferred repeat may reveal a best demonstrated capacity or motivate film questions, but introduces selection, practice and fatigue bias.

Preserve all attempts; report the optional result and side separately, never use it to replace a required attempt or select separate best values across features. The center third straight-back ball-start set is a distinct candidate task with balanced assigned first lateral side; not a repeatability estimate.

In the reliability pilot, collect balanced repetitions per side and task and repeat sessions under comparable cue conditions and rest. Compare within-athlete variability, measurement error, agreement and reliability intervals; examine feasibility and invalid-trial rates by position.

Only later evaluate independent classes with preregistered held-out outcomes and baseline comparison; seek assignment-aware film and defender context where feasible.

## 8. Additional exploratory evidence and measurement dictionary

Exploratory analyses examined later NFL movement, short-window reversals and an augmented prediction benchmark. On the 39,008 two-second eligible opportunities, additional retreat, lateral travel and countertravel were associated with pressure, but split-game player-level effectiveness relationships were not reliable. Short-window reversal recovery had 4,427 observed event opportunities; 83.47% of event peaks fell at the window boundary and repeatability missed the prespecified gate. The retrospective conventional + NGS benchmark MAE was 2.1950 pp versus 2.2069 pp after adding tracking; the conditional interval included zero gain. These exploratory results reuse the study cohort and are not independent validation; NGS pre-draft availability was not independently established. They do not establish a more reliable Combine-to-NFL relationship.

### Measurement dictionary

| Term | Meaning in this study |
| --- | --- |
| Eligible opportunity | An evaluated, non-nullified regular-season pass-protection player-play satisfying the cohort and alignment filters. |
| Pre-pressure window | Complete valid window; for a pressure-tagged play, recorded pressure timing must be strictly after its end. |
| Signed depth gain | Backward displacement relative to the snap (NFL) or estimated drill onset (Combine Drop), expressed in yards. |
| Lateral P90 | 90th percentile of absolute side-to-side velocity in the specified window or drill phase (yd/s). |
| Lateral travel | Cumulative distance traveled on the lateral axis, rather than net displacement. |
| Braking magnitude | How rapidly lateral speed decreases during detected reversal events (yd/s²). |
| Reacceleration | How rapidly lateral speed increases after a reversal (yd/s²). |
| POE | Pressure over expected: observed minus context-model expected pressure, averaged over opportunities and expressed in percentage points. Negative means below expected. |
| MPB | Movement-profile balance: low-depth/high-lateral opportunity share minus high-depth/low-lateral share, in percentage points. Not a pressure-rate difference. |
| MAE | Mean absolute error, the average magnitude of prediction error in the target's units. |
| Midpoint percentile | (Ascending average rank − 0.5) / sample size; a magnitude comparison, not a grade. |
| Player-balanced | Weighting that gives each player equal total weight within the compared position/slice. |
| IOL | Interior offensive line (center and guard), using the prospect's listed pre-draft position for Combine comparisons. |
| Actual alignment | Center, guard or tackle on the specific NFL play; distinct from pre-draft listed position. |
| APP | Adaptive Pass Protection Test, a proposed position-aware movement-response drill requiring pilot testing and independent validation. |

## 9. Sources and reproducibility

**Terminology — Big Uglies.** An affectionate football nickname for offensive and defensive linemen, the players battling in the trenches. The phrase is closely associated with longtime college football broadcaster Keith Jackson, whose familiar expressions included “big uglies.” This study focuses on offensive linemen and pass protection (ESPN Press Room, 2018; additional terminology references below).

Traditional drill mechanics are contextual explanations, not recovered cue scripts for the supplied recordings. The pass-set description draws on the 2014 Behind the Steel Curtain offensive drill explainer; the coach-directed Mirror variant is described by the Rams 2020 Combine primer (older mirror versions used a partner); the Wave description draws on Fran Duffy’s PHNX position-group preview. Exact instructions may vary by year; the measured quantities and boundaries come from our verified pipeline.

### External sources and visual credits

Supplemental prospect height, weight, college and pre-draft listed position are from the NFL 2024 draft tracker; testing results are from USA TODAY and Draft Scout (links below). Frazier has no recorded Combine 40 in the listed results; 5.24 s is a pro-day result and is explicitly labeled as such. Bench at 225 lb: 30 and 20 reps respectively. These external descriptors contextualize the card and do not replace the frozen model input data. Midpoint percentile p = (ascending average rank − 0.5)/n; descending average rank = n + 0.5 − n*p, with p expressed as a proportion. Rank 1 means largest observed magnitude, not best; ties are averaged. The displayed ranks are the algebraic largest-first equivalent of the underlying midpoint percentiles, with ties averaged.

**Terminology references:** [ESPN Press Room, ESPN Remembers Keith Jackson (2018)](https://espnpressroom.com/feature/espn-remembers-keith-jackson/) · [American Football Database, Big Uglies](https://americanfootballdatabase.fandom.com/wiki/Big_Uglies) · [Shmoop, Big Uglies](https://www.shmoop.com/finance-glossary/big-uglies.html).

**Photo sources:** NFL Draft Buzz — [Zach Frazier, West Virginia](https://www.nfldraftbuzz.com/Player/Zach-Frazier-OL-WestVirginia) · [Cooper Beebe, Kansas State](https://www.nfldraftbuzz.com/Player/Cooper-Beebe-OL-KansasState).

F05 conventional metadata sources: [NFL draft tracker, Frazier](https://www.nfl.com/draft/tracker/2024/rounds/2) · [NFL draft tracker, Beebe](https://www.nfl.com/draft/tracker/2024/rounds/3) · [USA TODAY, Frazier Combine and pro-day results](https://sports.yahoo.com/pittsburgh-steelers-pick-west-virginia-003542017.html) · [Draft Scout, Beebe testing](https://draftscout.com/dsprofile.php?DraftYear=2024&PlayerId=1047640).

Drill background: [Pass-set and older mirror drills (2014)](https://www.behindthesteelcurtain.com/2014/2/21/5432788/2014-nfl-combine-offensive-position-drills-explained) · [Rams Combine primer (2020)](https://www.therams.com/news/what-to-watch-for-at-the-nfl-scouting-combine) · [Fran Duffy Wave description](https://gophnx.com/cardinals/fran-duffys-position-by-position-nfl-scouting-combine-preview-offense/).

**Portrait credits:** The companion does not embed player portraits. NFL Draft Buzz is the source of the college headshots used in the historical review; public-use permissions for those portraits must be established separately before public use. Photographs do not contribute to the empirical analysis.

### Reproduction record

| Evidence | Verified research checkpoints |
| --- | --- |
| Cohort and eligibility | Original count anchors reproduced |
| Combine drill measurements | Feature extraction and integration checks passed |
| NFL movement | Movement/profile construction and coverage anchors passed |
| Movement translation | Five primary correlations and historical intervals matched the configured checkpoints |
| Direct associations and targets | Original checks passed using the original numerical dependency versions |
| Predictive modeling | Holdout, evaluation and repeated validation checks passed |
| Window sensitivity (F02) | Four approved tables compared; estimates, support and model ordering checked |
| Positional demands (F06) | Displayed medians, contrasts and joint overlap reproduced |

The verification above used the official competition inputs in a private Kaggle session and in a separate local repository running Python 3.13.1 with all seven original dependency versions. The principal empirical stages, predictive validation, and F02/F06 supporting checks passed in both environments. Historical row-level output comparisons were not performed. Selected case illustrations, exploratory analyses and publication graphics are archived evidence; this replay does not independently regenerate every historical output, refit the historical publication-only analyses or establish prospective predictive validity.

The approved HTML report is identified by SHA-256:

`a20750d6191c2adb554c47ef611ee615e6e077a92ba90b1fe9a68c1680d42fa9`

The approved HTML was independently regenerated byte-for-byte in the local repository. The fingerprint identifies that historical HTML, not the Kaggle writeup. The accompanying code contains unchanged original scientific modules, an orchestration script and aggregate window evidence. The optional execution path below uses temporary storage, with no competition tracking data copied into the source package or notebook outputs. Follow the competition's data-access and sharing requirements.

### Code and repository resources

The [project repository](../README.md) is currently private (owner access only). It contains the local pipeline, original source code, documentation and private presentation files. See the [reproduction guide](../docs/Reproduction.md) for the local workflow. These repository links are not a prerequisite for running the Kaggle notebook; an authorized public release link can replace them once available.

For local execution, install the recorded dependencies in a dedicated Python environment and independently obtain the [official competition data](https://www.kaggle.com/competitions/nfl-big-data-bowl-2027/data). From the repository root:

```bash
python main.py --mode check --data-dir data/competition
python main.py --mode analysis --data-dir data/competition
```

The data directory can be replaced with any authorized location containing the nine source CSVs. The analysis recreates the principal empirical outputs; the historical interactive HTML is separately assembled from the frozen approved publication sources.

### Optional Kaggle execution

This appendix is readable without running code. For reproducibility, attach two Kaggle inputs:

1. The official **NFL Big Data Bowl 2027** competition data (not a redistributed copy).
2. The **Built to Protect — Source Archive** dataset containing the single file `Built_to_Protect_Source_Archive.json`. It preserves the original ZIP, source manifest and four aggregate reference tables without altering their paths or bytes; it contains no raw tracking files or portraits.

The final cell in the [Kaggle-compatible notebook](../notebooks/Built_to_Protect_A_Big_Ugly_Appendix.ipynb) defaults to an input and source integrity check. It verifies the source archive SHA-256, restores the original folders in temporary storage and verifies all 87 registered source/evidence fingerprints and nine required competition inputs. The saved private Kaggle notebook passed those checks and exports the verified companion ZIP as a downloadable notebook output. It reads no raw tracking rows unless `RUN_FULL_REPRODUCTION` is explicitly set to `True`. The full empirical run requires substantial compute and package access for four pinned numerical dependencies. The individual analyses and supporting checks passed in Kaggle and locally, but the integrated Kaggle companion has passed input and source preflight in a fresh notebook; its complete empirical run has not been repeated as a single invocation. Historical row-level parity was not checked.

The full run uses temporary storage for derived data and does not recreate the historical HTML. Source sharing and notebook visibility must comply with the competition rules.
