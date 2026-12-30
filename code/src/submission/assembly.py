"""Step 10: deterministic, offline editorial assembly of frozen 09A–09G evidence.

No new models, outcomes, player selection, photos, or drill geometry.
"""
from pathlib import Path
import base64
import csv
import html
import io
import json
import shutil

import numpy as np
import pandas as pd

from src.analysis.translation_stages import load_passed_manifest
from src.analysis.direct_effectiveness_stages import versions
from src.features.combine.stages import sha256_file
from src.modeling.predictive_validation_stages import read_exact_artifact
from src.visualization.story_stages import verify_09f, MANIFEST as STORY_MANIFEST
from src.visualization.story_figures import validate_f02, validate_f06
from src.visualization.nfl_figures import F01, F02
from src.visualization.combine_figures import F03, F04
from src.visualization.predictive_figures import F05, POE, MPB
from src.visualization.trait_figures import F06
from src.visualization.protocol_figures import F07, proposal_tables
from src.visualization.story_stages import same_table
from src.visualization import story_figures as story

MANIFEST = "submission_manifest_10.json"
TITLE = "The First Second"
SUBTITLE = "Rethinking how the Combine measures offensive line movement"
# Main flow starts with the full heatmap; original and alternative figures
# retain their scientific IDs and are copied, never re-rendered.
FIGURES = [
    ("F02", F02, "09a", "main", "The complete movement-pressure heatmap"),
    ("F01", F01, "09a", "main", "Two first seconds by the same blocker"),
    ("F03", F03, "09b", "main", "Three drills, three movement tasks"),
    ("F04", F04, "09b", "main", "Direct translation is uncertain"),
    ("F05", F05, "09c", "main", "Incremental prediction is limited"),
    ("F06", story.F06, "09g", "main", "A scouting comparison, not a grade"),
    ("F07", story.F07, "09g", "main", "Adaptive Pass Protection Test (APP)"),
    ("F02-alt", story.F02, "09g", "companion", "Football-first pressure explainer and robustness"),
    ("F06-original", F06, "09d", "appendix", "Original percentile and outcome profile"),
    ("F07-original", F07, "09e", "appendix", "Original protocol schematic"),
]

TABLES = {
    "F01_play_context.csv":"09a",
    "F02_plot_data.csv":"09a", "F02_position_sensitivity.csv":"09a",
    "F03_cohort_feature_coverage.csv":"09b", "F04_primary_intervals.csv":"09b",
    "F04_case_summary.csv":"09b", "F04_case_drop_attempts.csv":"09b",
    "F05_exploratory_associations.csv":"09c","F05_poe_model_performance.csv":"09c",
    "F05_poe_class_deltas.csv":"09c","F05_paired_evidence.csv":"09c",
    "F05_repeated_cv.csv":"09c","F05_validation_sensitivity.csv":"09c",
    "F06_trait_profile.csv":"09d","F06_recording_measurements.csv":"09d",
    "F06_nfl_context.csv":"09d","F06_reference_group.csv":"09d",
    "F07_candidate_measurements.csv":"09e","F07_schematic_landmarks.csv":"09e",
    "F07_protocol_design.csv":"09e",
    "F02_robustness_contrasts.csv":"09f","F02_robustness_cells.csv":"09f",
    "F02_case_counterexamples.csv":"09f","F02_context_coverage.csv":"09f",
    "F02_robustness_diagnostics.csv":"09f",
}

def stage_folder(output_dir, stage):
    root = output_dir / "figures"
    return root / {"09f":"robustness","09g":"storytelling"}[stage] if stage in ("09f","09g") else root

def stage_path(output_dir, stage):
    names = {"09f":"figure_robustness_manifest_09f.json","09g":STORY_MANIFEST}
    return stage_folder(output_dir,stage) / names.get(stage,f"figure_manifest_{stage}.json")

def verify_story(data_dir, output_dir):
    """Replay upstream verification, then require pristine 09G artifacts."""
    _, parent = verify_09f(data_dir,output_dir)
    path=stage_path(output_dir,"09g")
    h=sha256_file(path); m=load_passed_manifest(path)
    if (m.get("stage")!="09G" or m.get("previous_robustness_manifest_sha256")!=parent
        or m.get("style")!=story.STORY_STYLE or set(m.get("figures",[]))!={"F02","F06","F07"}
        or m.get("original_figures_modified") is not False
        or m.get("new_empirical_analysis") is not False
        or m.get("proposal_empirically_validated") is not False):
        raise ValueError("09G lineage or interpretation changed.")
    for name,digest in m["source_sha256"].items():
        if sha256_file(output_dir/name)!=digest:
            raise ValueError(f"09G source changed: {name}")
    for name,digest in m["output_sha256"].items():
        if sha256_file(path.parent/name)!=digest:
            raise ValueError(f"09G output changed: {name}")
    if sha256_file(path)!=h:
        raise ValueError("09G manifest changed during verification.")
    return h

def safe_path(folder, name):
    p=folder/name
    # Never follow a symlink (including a child directory).
    for a in (p,*p.parents):
        if a==folder.parent: break
        if a.is_symlink(): raise ValueError(f"Unsafe submission output: {a}")
    if not p.resolve().is_relative_to(folder.resolve()):
        raise ValueError(f"Submission output escapes target: {name}")
    return p

def write(folder,name,content):
    p=safe_path(folder,name); p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(content,encoding="utf-8")
    return sha256_file(p)

def copy_exact(folder,relative,source,expected):
    p=safe_path(folder,relative); p.parent.mkdir(parents=True,exist_ok=True)
    if sha256_file(source)!=expected: raise ValueError(f"Changed publication input: {source}")
    shutil.copyfile(source,p)
    if sha256_file(p)!=expected or sha256_file(source)!=expected:
        raise ValueError(f"Copy verification failed: {source}")
    return expected

def one(df, label):
    if len(df)!=1: raise ValueError(f"Expected one row: {label}")
    return df.iloc[0]

def evidence(t):
    """Small, explicit rendering anchors; meaningful claims must match the tables."""
    c=validate_f02(t["F02_plot_data.csv"],t["F02_robustness_contrasts.csv"])
    original=c.iloc[0]
    if not c.ci_lower_pp.gt(0).all():
        raise ValueError("Context robustness direction/interval changed; review narrative.")
    f1=t["F01_play_context.csv"]
    if len(f1)!=2 or set(f1.side)!={"clean","pressure"} or set(f1.display_name)!={"Joe Alt"}:
        raise ValueError("F01 approved case changed.")
    if not f1.nfl_id.nunique()==f1.game_id.nunique()==1 or not f1.pass_rushers_encountered.eq(1).all():
        raise ValueError("F01 matched context changed.")
    clean=one(f1.loc[f1.side.eq("clean")],"F01 clean")
    press=one(f1.loc[f1.side.eq("pressure")],"F01 pressure")
    if int(clean.pressure_flag)!=0 or int(press.pressure_flag)!=1: raise ValueError("F01 outcome changed.")
    coverage=t["F03_cohort_feature_coverage.csv"].set_index("source_drill").features
    if coverage.to_dict()!={"Five-Yard Wave":12,"Pass Rush Drop":10,"PassPro Mirror":10}: raise ValueError("Combine features changed.")
    trans=t["F04_primary_intervals.csv"].sort_values("relationship_id")
    if len(trans)!=5 or trans.ci_excludes_zero.any() or trans.relationship_id.tolist()!=list(range(1,6)):
        raise ValueError("Primary translation evidence changed.")
    p=t["F05_paired_evidence.csv"].set_index("target")
    perf=t["F05_poe_model_performance.csv"].set_index("model_id")
    rep=t["F05_repeated_cv.csv"].set_index("target")
    if set(p.index)!={POE,MPB} or not p.players.eq(66).all() or set(perf.index)!={f"M{i}" for i in range(6)}:
        raise ValueError("Prediction cohort/models changed.")
    poe=p.loc[POE]; mpb=p.loc[MPB]
    if not perf.r2.lt(0).all() or not (poe.bootstrap_ci_lower <= 0 <= poe.bootstrap_ci_upper):
        raise ValueError("Prediction interpretation changed.")
    if not np.isclose(poe.reference_mae-poe.comparison_mae,poe.mean_improvement_pp):
        raise ValueError("Prediction arithmetic changed.")
    if not np.isclose(100*poe.mean_improvement_pp/poe.reference_mae,poe.relative_improvement_pct):
        raise ValueError("Prediction relative change differs.")
    if not (poe.relative_improvement_pct>0 and mpb.relative_improvement_pct<0 and rep.loc[POE,"positive_repeats"]==5 and rep.loc[POE,"repeats"]==10):
        raise ValueError("Predictive evidence changed; review narrative.")
    family=t["combine_effectiveness_associations.csv"]
    family=family.loc[family.target_family.eq("Primary") &
        ((family.population.eq("All") & family.model.eq("Year + Combine position adjusted")) |
         (family.population.isin(["IOL","T"]) & family.model.eq("Draft year adjusted")))]
    if len(family)!=192 or not family.groupby("population").size().eq(64).all() or family.fdr_significant.any():
        raise ValueError("The complete primary adjusted association family changed.")
    assoc=t["F05_exploratory_associations.csv"]
    if len(assoc)!=2 or not assoc.q_value.gt(.05).all():
        raise ValueError("Approved exploratory examples changed.")
    points,context=validate_f06(t["F06_trait_profile.csv"],t["F06_recording_measurements.csv"],t["F06_nfl_context.csv"])
    f=t["F06_nfl_context.csv"].set_index("display_name")
    if set(f.index)!={"Zach Frazier","Cooper Beebe"} or not f.pressure_over_expected_pp.lt(0).all():
        raise ValueError("F06 descriptive context changed.")
    for a,b,name in zip([t["F07_candidate_measurements.csv"],t["F07_schematic_landmarks.csv"],t["F07_protocol_design.csv"]],
                         proposal_tables(),["measurements","landmarks","design"]):
        same_table(a,b,name)
    exceptions=t["F02_case_counterexamples.csv"]
    exceptions=exceptions.loc[exceptions.disposition.eq("counterexample")]
    if set(exceptions.display_name)!={"Jackson Powers-Johnson","Tanor Bortolini"} or len(exceptions)!=4:
        raise ValueError("Counterexamples changed.")
    for _,g in exceptions.groupby("display_name"):
        if g.joint_profile.nunique()!=1 or set(g.pressure_flag)!={0,1}:
            raise ValueError("Counterexample must retain same bin, opposite result.")
    return dict(contrasts=c,original=original,clean=clean,press=press,coverage=coverage,trans=trans,
                poe=poe,mpb=mpb,perf=perf,rep=rep.loc[POE],profiles=f,
                exceptions=exceptions)

def article(t):
    """Article blocks shared by Markdown and accessible offline HTML."""
    from config import COHORT_ANCHORS
    v=evidence(t); r=v["original"]; cs=v["contrasts"]
    p=v["poe"]; m=v["mpb"]; z=v["profiles"].loc["Zach Frazier"]; b=v["profiles"].loc["Cooper Beebe"]
    tr=v["trans"].iloc[0]; a=v["clean"]; q=v["press"]
    n=int(r.opportunities); total=COHORT_ANCHORS["primary_opportunities"]
    parts=[]; claims=[]
    def h(s): parts.append(("heading",s))
    def para(s): parts.append(("paragraph",s))
    def fig(key,caption): parts.append(("figure",(key,caption)))
    def call(s): parts.append(("callout",s))
    def table(headers,rows): parts.append(("table",(headers,rows)))
    def claim(cid,kind,statement,files,limit,figure):
        claims.append(dict(claim_id=cid,evidence_type=kind,claim=statement,source_tables="; ".join(files),boundary=limit,figure_id=figure))
        para(statement)
    para("A pass protector’s job is not to win a footrace. It is to keep the quarterback protected while responding to a defender and executing an assignment. Can tracking at the Combine tell us something useful about how an offensive lineman moves in that job?")
    call("The central result: early NFL movement patterns are associated with very different pressure probabilities. Current Combine tracking can describe movement, but it has not established reliable NFL effectiveness prediction in this cohort. We propose a better-controlled test of movement within an assigned task.")
    para(f"We followed {int(r.players)} eligible linemen from the 2023–2025 draft classes across {int(r.games)} regular-season games. Of {total:,} pass-protection evaluations, {n:,} had an eligible complete first-second, pre-pressure window. This is a selected cohort with sufficient NFL opportunities, not all prospects.")
    h("1. What happens in the first second?")
    claim("E01","observation / adjusted model",f"Two early movement characteristics stand out together: retreat depth (signed backward displacement) and side-to-side speed (the 90th percentile of absolute lateral velocity). The estimated pressure rate was {r.low_depth_high_lateral_pct:.2f}% for low retreat/high lateral speed and {r.high_depth_low_lateral_pct:.2f}% for high retreat/low lateral speed. The difference was {r.joint_profile_spread_pp:.2f} percentage points (95% interval {r.ci_lower_pp:.2f}–{r.ci_upper_pp:.2f}).",
          ["F02_plot_data.csv","F02_robustness_contrasts.csv"],"Position-relative groups. Standardized probabilities, conditional intervals; association not a protection rule.","F02")
    fig("F02","The core result. All nine movement combinations are shown, with observed cell support. Read across a row for lateral speed and down a column for retreat depth. Rates are model estimates over a common context mix, not raw cell proportions. The original figure predates the 09F contrast intervals shown in the text and table below.")
    para("Low and high mean the outer fifths of the observed C/G/T alignment distributions; middle means the central three fifths. These are relative magnitudes, not universal movement targets. The pattern is not a simple rule that every additional lateral movement or every inch of retreat changes pressure probability.")
    h("Does the result survive more football context?")
    table(["Model","Opportunities","Low depth / high lateral","High depth / low lateral","Difference (95% interval)"],
          [[str(x.model),f"{int(x.opportunities):,}",f"{x.low_depth_high_lateral_pct:.2f}%",f"{x.high_depth_low_lateral_pct:.2f}%",f"{x.joint_profile_spread_pp:.2f} pp ({x.ci_lower_pp:.2f}–{x.ci_upper_pp:.2f})"] for x in cs.itertuples()])
    claim("E02","sensitivity analysis",f"Adding down, distance and receiver alignment left a {cs.iloc[1].joint_profile_spread_pp:.2f} pp contrast. Restricting to one recorded rusher left a {cs.iloc[2].joint_profile_spread_pp:.2f} pp contrast. The direction persisted in these particular checks.",
          ["F02_robustness_contrasts.csv","F02_context_coverage.csv","F02_robustness_diagnostics.csv","F02_position_sensitivity.csv"],"Different subgroup mix; no scheme/assignment label; uncertainty conditional on fitted model and bins.","F02-alt")
    para("The primary model adjusts for actual alignment, formation and season. The extra controls help address observed differences in context, but neither the adjustment nor a single recorded rusher tells us which protection was called, what the defender did, or what the blocker was asked to do. This is not evidence that slide protection is superior or that tackles should minimize set depth.")
    fig("F01",f"Joe Alt, same game, two selected shotgun opportunities with one recorded rusher each. The clean opportunity had {a.nfl_1s_depth_gain:+.2f} yd retreat and {a.nfl_1s_lateral_p90_abs_velocity:.2f} yd/s lateral P90; the pressure opportunity had {q.nfl_1s_depth_gain:+.2f} yd and {q.nfl_1s_lateral_p90_abs_velocity:.2f} yd/s. The observed paths are snap-relative, not the field or the line of scrimmage.")
    claim("E03","illustration / counterexamples","The same player can move differently on different plays. Conversely, selected plays by Jackson Powers-Johnson and Tanor Bortolini retain the same movement group while yielding opposite pressure outcomes. A movement profile alone is not a judgment of technique or assignment success.",
          ["F01_play_context.csv","F02_case_counterexamples.csv"],"Selected examples, not independent samples or causal comparisons. Protection assignments cannot be established from these tracking records.","F01")
    h("2. What can Combine tracking actually measure?")
    claim("E04","measurement",f"The study extracts {int(v['coverage'].sum())} movement features from Pass Rush Drop (10), Five-Yard Wave (12) and Pass Protection Mirror (10). The drills expose different aspects of movement: early depth, direction changes, braking, reacceleration and lateral speed.",
          ["F03_cohort_feature_coverage.csv"],"Tracked body position, not foot placement, force, anchor, reaction to a known cue or 32 independent skills.","F03")
    fig("F03","Tyler Guyton’s four available drill recordings illustrate the measurement windows: first second of the Drop, multidirectional Wave phase and lateral Mirror phase. Estimated onset is not a logged coaching cue.")
    para("The attraction is not another overall athleticism number. A scout can identify movement characteristics to investigate on film. The catch: a drill result may reflect the prompted task, recording boundary, direction or effort as well as individual capability; one or two attempts are not a reliability study.")
    h("3. Does the movement translate to the NFL?")
    claim("E05","player-level association",f"None of the five prespecified direct movement comparisons had a pointwise 95% interval excluding zero after draft-class and pre-draft position adjustment. Early Drop depth had the largest positive estimate among these five (rank correlation {tr.fully_adjusted_rho:+.3f}, interval {tr.ci_lower:+.3f} to {tr.ci_upper:+.3f}). Direct translation remains uncertain; this does not prove it is absent.",
          ["F04_primary_intervals.csv","F04_case_summary.csv","F04_case_drop_attempts.csv"],"65–66 players; onset versus snap and different tasks; intervals pointwise; selected case descriptive.","F04")
    fig("F04","The five comparisons are shown in full, alongside the selected Guyton/Latham depth contrast. Similar measured drill depth can coexist with different typical NFL depth. NFL whiskers are the middle 50% of opportunities, not confidence intervals.")
    h("4. Can tracking improve prediction?")
    para("We tested whether tracking adds value beyond conventional Combine measurements when predicting later player-level pressure over expected (POE): observed pressure percentage minus the model’s context-expected percentage. Negative POE means fewer attributed pressures than expected on the modeled context, not a comprehensive pass-blocking grade.")
    claim("E06","retrospective held-out prediction",f"Across 66 held-out players, conventional Combine predictions had a POE mean absolute error of {p.reference_mae:.3f} pp; adding tracking reduced it to {p.comparison_mae:.3f} pp. That is a {p.relative_improvement_pct:.2f}% relative reduction, but the paired gain ({p.mean_improvement_pp:.3f} pp; conditional 95% interval {p.bootstrap_ci_lower:+.3f} to {p.bootstrap_ci_upper:+.3f} pp) includes zero. Only {int(v['rep'].positive_repeats)}/{int(v['rep'].repeats)} repeated player-CV runs improved. All six pooled POE R² values were negative, and adding tracking worsened movement-profile-balance holdout MAE by {abs(m.relative_improvement_pct):.2f}%.",
          ["F05_poe_model_performance.csv","F05_paired_evidence.csv","F05_poe_class_deltas.csv","F05_repeated_cv.csv","F05_validation_sensitivity.csv","combine_effectiveness_associations.csv"],"Three retrospective held-out classes, overlapping training sets; bootstrap fixed predictions, not retrained; no prospective prediction claim.","F05")
    para("No primary adjusted feature-to-effectiveness association survived false-discovery-rate correction (0 of 192 comparisons across the predeclared families). The two exploratory examples in the figure are leads for later work, not validated prospect traits. The relative gain in prediction accuracy is not a percentage-point fall in pressure rates.")
    fig("F05","Tracking’s incremental impact is small and uncertain, even when compared with the conventional baseline using held-out players. Read MAE as prediction error in pressure percentage points; lower is better. These are retrospective validation results.")
    call("The honest conclusion is not that the Combine fails. It is that our existing drill measurements did not reliably predict NFL effectiveness in this small, selected cohort. A better test should isolate capabilities, not disguise uncertain predictions as prospect grades.")
    h("5. What would a scout do with this information?")
    claim("E07","selected descriptive comparison",f"Zach Frazier and Cooper Beebe recorded different early depth and direction-change measurements but the same Mirror P90 to the displayed precision. Both later played center in all eligible opportunities and had below-expected pressure: Frazier {abs(z.pressure_over_expected_pp):.2f} pp below ({int(z.opportunities):,} opportunities), Beebe {abs(b.pressure_over_expected_pp):.2f} pp below ({int(b.opportunities):,}).",
          ["F06_trait_profile.csv","F06_recording_measurements.csv","F06_nfl_context.csv","F06_reference_group.csv"],"Selected pair, only 11 players in class/IOL reference, sparse Wave events, no inferential comparison or grade.","F06")
    fig("F06","A scouting lens: raw measured values and questions for film review, followed separately by retrospective NFL outcomes. Different measurements are prompts to investigate, not verdicts about ability.")
    para("For either player, ask whether the set matches his assignment, whether he can mirror without opening a lane, and whether he can stop and redirect while protecting the pocket. Film and coaching context remain essential; the tracker cannot answer those questions on its own.")
    h("6. A proposal: Adaptive Pass Protection Test (APP)")
    claim("E08","untested proposal","Combine measurement could become more task-specific: ask a lineman to acquire an assigned depth, respond to a randomized lateral cue, brake on a counter-cue, and redirect while maintaining the prescribed movement corridor. Log actual cue timestamps and repeat trials in both directions.",
          ["F07_candidate_measurements.csv","F07_protocol_design.csv","F07_schematic_landmarks.csv","F02_robustness_contrasts.csv","F04_primary_intervals.csv","F05_paired_evidence.csv"],"Motivated by observed movement associations and measurement gaps, not empirically tested; no adopted geometry, grade or effect estimate.","F07")
    fig("F07","Proposed non-contact test. Paths and corridor dimensions are illustrative, not measured or calibrated. A pilot must establish suitable tasks before defining any score.")
    table(["Candidate setup","Interior OL","Tackle"],
          [["Initial set","Shallower candidate corridor","Deeper, wider candidate corridor"],
           ["Lateral direction","Balanced randomized cues and repeated trials","Balanced randomized cues and repeated trials"],
           ["Movement task","Redirect while staying within assigned shallower zone","Redirect while staying within assigned deeper/wider zone"],
           ["What to measure","Depth adherence, cue latency, lateral speed, brake/recover, consistency","Same measures relative to tackle task geometry"]])
    para("These are candidate differences to test with coaches, not findings that specific depth or width is optimal. The same measurement definitions should apply to both position-specific tasks. Non-contact data alone still cannot assess hand usage, contact force or protection assignments.")
    h("What would convince us that APP is better?")
    table(["Next research question","Evidence needed"],
        [["Do NFL movement demands differ by position and context?","Describe actual C/G/T depth and lateral distributions with within-player/game support, stratified by observable context; report overlap and sparse cells. Use as motivation, not prescription."],
         ["Can candidates complete repeatable tasks?","Coach-led pilot with registered candidate corridors, balanced left/right trials, logged cue times, compliance and test–retest reliability; report failed/invalid trials."],
         ["Does the new task add scouting value?","Pre-register features and compare with conventional Combine baselines on a future independent class; use the same outcome construction and report uncertainty and calibration."],
         ["Is it actually better pass protection?","Collect assignment- and defender-aware film or tracking labels. Non-contact movement alone is insufficient."]])
    para("The proposal is actionable because it addresses specific measurement gaps: depth appropriate to the task, timed response, redirection under constraints and repeatability. No existing output demonstrates that APP predicts NFL performance better. That is the next research question, not a result from this study.")
    h("Conclusion")
    call("Measure movement in context. Use tracking to ask better scouting questions. Test whether an assigned, repeatable task adds information before using it to rank prospects.")
    para("Early NFL movement provides a useful lens on pass protection, but context and assignment matter. Combine traits offer a descriptive scouting tool; their effectiveness-prediction value remains uncertain here. APP turns that gap into a testable proposal.")
    h("Methods and limitations")
    para(f"Source: NFL Big Data Bowl 2027 supplied Combine and regular-season NFL tracking, player-play, player, game and Combine results data. Cohort: 66 linemen with both Wave/Mirror coverage and at least 100 evaluated NFL pass-protection opportunities after cohort filtering. Drop coverage is 65 of 66. The primary first-second sample has {n:,} opportunities and {int(r.pressures):,} attributed pressures. This is not a league-wide or all-entrant sample. Tracking is snap-relative in NFL plays and estimated-onset/phase-relative in Combine drills.")
    para("NFL model: saturated joint categories with additive actual position, formation and season; standardized on the observed context mix. The 09F interval uses a two-way player/game-cluster sandwich covariance with finite-cluster corrections and a normal delta-method contrast, conditional on observed categories/standardization mix. Extra pre-snap categories are down, yards-to-go groups and receiver alignment; the one-rusher subgroup has its own standardization mix. Opponent, assignment and pressure exposure remain partly unobserved.")
    para("Combine translation uses player-level rank associations with adjustment for draft class and pre-draft position; player bootstrap intervals are pointwise. Prediction: six model blocks, three held-out draft classes; target construction and preprocessing within folds; player-level paired bootstrap conditions on the existing held-out predictions. Repeated player CV and fixed descriptive targets are sensitivity analyses, not independent validation. Association testing and selected cases are exploratory where marked. The sample excludes prospects without adequate NFL observations and has unequal career exposure.")
    para("Case choices were approved before the final figure rendering using explicit candidate tables; they are illustrations and counterexamples, not independent validation. The focal Alt paths do not establish coordinated offensive-line movement or protection scheme. No causal claim, optimal set depth, technique classification, calibrated APP grade or prospective draft prediction is made.")
    return parts,claims

CSS = """
:root{--ink:#152836;--teal:#127679;--muted:#4e6370;--paper:#fff;--panel:#f0f4f4}
*{box-sizing:border-box}body{margin:0;color:var(--ink);background:#e9eeee;font:17px/1.62 system-ui,-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif}
header{background:var(--ink);color:#fff;padding:clamp(32px,6vw,78px) max(20px,calc((100vw - 1060px)/2))}
header p{color:#d5e6e1;margin:.5em 0}header h1{font-size:clamp(46px,8vw,88px);line-height:1.04;margin:.15em 0 .12em;letter-spacing:-.055em}
header .sub{font-size:clamp(20px,3vw,30px);line-height:1.2;font-weight:600}
main{max-width:1150px;margin:auto;background:white;padding:clamp(18px,4.6vw,54px)}
article>p,article>h2,.callout{max-width:850px;margin-left:auto;margin-right:auto}
h2{font-size:clamp(24px,3.1vw,36px);line-height:1.16;margin-top:2em;margin-bottom:.5em;letter-spacing:-.025em}
p{margin:1em 0}.callout{padding:18px 22px;background:#e6f1ee;border-left:5px solid var(--teal);font-weight:650;margin-top:1.6em;margin-bottom:1.6em}
figure{margin:1.6em 0 2em;padding:12px 0;border-top:1px solid #d4dedf;border-bottom:1px solid #d4dedf;break-inside:avoid}
figure img{display:block;width:100%;height:auto}figcaption{max-width:900px;margin:.8em auto;font-size:.91em;color:var(--muted)}
.assetlink{font-size:.85em;margin-left:.6em}a{color:#076b70;text-underline-offset:3px}
.tablewrap{overflow-x:auto;margin:1.4em auto;max-width:100%}table{width:100%;border-collapse:collapse;font-size:.91em}
th,td{padding:12px 14px;border-bottom:1px solid #dbe3e4;text-align:left;vertical-align:top}th{background:#eaf2f1;font-weight:700}
tr:nth-child(even) td{background:#f7f9f9}
details{margin:1em 0;border:1px solid #d4dedf;border-radius:6px;padding:12px 16px}summary{font-weight:bold;cursor:pointer}
footer{max-width:850px;margin:2em auto 0;border-top:1px solid #d4dedf;color:var(--muted);padding-top:1em;font-size:.88em}
@media print{body{background:white;font-size:11pt}header{padding:20px;background:white;color:#152836}header p{color:#4e6370}main{padding:0}.assetlink,details{display:none}h2{break-after:avoid}figure{break-inside:avoid}header h1{font-size:38pt}}
"""

def render(parts,folder, inventory):
    """Same text/data in HTML and Markdown; PNGs embedded offline in HTML."""
    byid={row["figure_id"]:row for row in inventory}
    h=html.escape
    md=[f"# {TITLE}",f"## {SUBTITLE}","NFL Big Data Bowl 2027 · V1 review draft"]
    out=[f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>{h(TITLE)} — V1</title><style>{CSS}</style></head><body><header><p>NFL BIG DATA BOWL 2027 · OFFENSIVE LINE ANALYTICS · V1 REVIEW DRAFT</p><h1>{h(TITLE)}</h1><p class="sub">{h(SUBTITLE)}</p></header><main><article>']
    def image_block(key, caption):
        r=byid[key]
        png=r["png"]; pdf=r["pdf"]; alt=r["title"]
        data=base64.b64encode((folder/png).read_bytes()).decode("ascii")
        return (f'<figure id="{h(key)}"><img src="data:image/png;base64,{data}" alt="{h(alt)}"><figcaption><strong>{h(key)}.</strong> {h(caption)} <a class="assetlink" href="{h(pdf)}">PDF</a></figcaption></figure>',
                f"![{alt}]({png})\n\n*{key}. {caption}* [PDF]({pdf})")
    def cell(v): return str(v).replace("|","\\|").replace("\n"," ")
    for kind,value in parts:
        if kind=="heading": out.append(f"<h2>{h(value)}</h2>");md.append("## "+value)
        elif kind=="paragraph":out.append(f"<p>{h(value)}</p>");md.append(value)
        elif kind=="callout":out.append(f'<aside class="callout">{h(value)}</aside>');md.append("> "+value)
        elif kind=="figure":
            a,b=image_block(*value);out.append(a);md.append(b)
        elif kind=="table":
            head,rows=value
            out.append('<div class="tablewrap"><table><thead><tr>'+''.join(f'<th scope="col">{h(str(x))}</th>' for x in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{h(str(x))}</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>')
            md.append("\n".join(["| "+" | ".join(map(cell,head))+" |","| "+" | ".join(["---"]*len(head))+" |",*["| "+" | ".join(map(cell,row))+" |" for row in rows]]))
        else: raise ValueError(f"Unknown article block {kind}")
    out.append("</article><h2>Companion figures and original scientific profiles</h2>")
    md.append("## Companion figures and original scientific profiles")
    for key,caption in [
        ("F02-alt","Companion explanation: schematic movement paths, rounded estimates per 100 opportunities, original heatmap and additional context checks."),
        ("F06-original","Original scientific trait percentiles and retrospective outcome cards; percentiles are descriptive magnitudes, not grades."),
        ("F07-original","Original position-aware Mirror proposal, not an observed trajectory or calibrated test.")]:
        a,b=image_block(key,caption)
        out.append(f'<details><summary>{h(byid[key]["title"])}</summary>{a}</details>');md.append(b)
    out.append('<footer>V1 internal review draft. Supporting files: <a href="submission_claims.csv">claim-to-evidence ledger</a>, <a href="submission_figure_inventory.csv">figure inventory</a>, <a href="submission_review_checklist.md">review checklist</a>, <a href="submission_manifest_10.json">assembly manifest</a>. The article and images render offline; PDF/data links require the accompanying folder.</footer></main></body></html>')
    md.append("Supporting files: [claim ledger](submission_claims.csv), [figure inventory](submission_figure_inventory.csv), [review checklist](submission_review_checklist.md), [manifest](submission_manifest_10.json). V1 internal review draft; competition formatting and image rights are not yet reviewed.")
    return "\n".join(out)+"\n","\n\n".join(md)+"\n"

REVIEW = """# V1 review: The First Second

This is a decision checklist, not a completed external review or rating.

## Fan — Is the football point instantly clear?
- [ ] After the opening and heatmap, can a reader explain the finding in one sentence without needing P90 or a regression definition?
- [ ] Can they distinguish a pressure rate from a percentage-point difference?
- [ ] Does the Joe Alt example illuminate the pattern without implying that the play proves a technique rule?
- [ ] Are the later figures readable at normal laptop/mobile size? Decide where simplifying labels or splitting dense figures would help.
- [ ] Keep the full heatmap primary; test whether the companion F02 should be condensed or split.

## Scout — Can I use this tomorrow?
- [ ] Do the Frazier/Beebe cards tell me what to look for on film, without suggesting a validated grade or future Pro Bowl status?
- [ ] Decide whether a context-relative magnitude reference or reliability indicator should be brought into the scouting cards.
- [ ] Add actual player photos only after selecting accurate, permitted, attributable images (no fabricated likenesses or implied endorsement). Photos are deliberately not in V1.
- [ ] Separate observed NFL outcomes from pre-draft traits and verify rep support.

## Coach — Is APP a real football task?
- [ ] Test whether the proposed corridor and randomized lateral/counter cues make football sense; establish separate IOL and tackle instructions, not only a bigger box.
- [ ] Before choosing dimensions, examine NFL actual C/G/T movement distributions by pre-snap context, support, and within-player variability; distinguish descriptive geometry from assigned technique.
- [ ] Draft coach-led non-contact pilot: specify starting alignment, initial set target, allowed footwork per coach, cue type and timing, balanced directions, invalid trial rules, repeat session.
- [ ] Record cue logs, tracking quality, zone adherence and repeat reliability. Do not score, claim predictive benefit, or prescribe low retreat until tested.
- [ ] Seek assignment/defender-aware labels for later football validation.

## Judge — Is every material claim defended?
- [ ] Verify F02 is standardized, not observed cell risk; 11.44 pp is computed from unrounded estimates.
- [ ] Verify context sensitivity and clustered intervals; retain missing scheme limitation and same-profile counterexamples.
- [ ] State selection, unequal exposure, 66 independent player profiles, multiple comparisons, and validation limits.
- [ ] Explain negative POE R², 0/192 discoveries, and uncertainty on incremental benefit without presenting a failed prediction as a validated tool.
- [ ] Compare APP against existing tests and future independent data only after preregistration; distinguish an evidence-motivated proposal from an evidence-validated one.
- [ ] In a separate pass, check current contest rules and relevant winning submissions; adapt length, format, citations, licensing and narrative without cherry-picking.

## Decisions for V2
1. Heatmap hierarchy and F02 companion split.
2. F06 image rights, portrait assets, more actionable film prompts and reference usability.
3. Focused APP evidence audit: position/context-specific movement demands, candidate task geometry and reliability plan. No retrospective claim that the unperformed drill predicts success.
4. Streamline F03–F05 for readers, retaining all scientific figures as supplemental materials.
5. Competition-rule and benchmark review; then freeze final claims, figures, code, and submission format.
"""

def csv_text(rows):
    s=io.StringIO(newline="")
    w=csv.DictWriter(s,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows);return s.getvalue()

def run_submission(data_dir,output_dir,folder):
    expected=output_dir/"submission/v1"
    if folder.resolve()!=expected.resolve() or expected.is_symlink() or expected.parent.is_symlink():
        raise ValueError("Step 10 writes only to the separate submission/v1 directory.")
    folder=folder.resolve()
    write(folder,MANIFEST,json.dumps({"stage":"10","passed":False})+"\n")
    story_hash=verify_story(data_dir,output_dir)
    print("[PASS] Complete 09A–09G scientific and storytelling lineage; no refits.")
    metas={stage:load_passed_manifest(stage_path(output_dir,stage)) for stage in ["09a","09b","09c","09d","09e","09f","09g"]}
    sources={stage_path(output_dir,k).relative_to(output_dir).as_posix():sha256_file(stage_path(output_dir,k)) for k in metas}
    if sources[stage_path(output_dir,"09g").relative_to(output_dir).as_posix()]!=story_hash:
        raise ValueError("09G manifest changed before assembly.")
    outputs={}; tables={}
    for name,stage in TABLES.items():
        source=stage_folder(output_dir,stage)/name
        m=metas[stage]
        tables[name]=read_exact_artifact(source.parent,m,name)
        digest=m["output_sha256"][name];sources[source.relative_to(output_dir).as_posix()]=digest
        outputs["evidence/"+name]=copy_exact(folder,"evidence/"+name,source,digest)
    # The 09C stage verified the entire family, not just its two display examples.
    name="combine_effectiveness_associations.csv"
    rel="analysis/combine_effectiveness/"+name
    digest=metas["09c"]["source_sha256"][rel]
    source=output_dir/rel
    tables[name]=read_exact_artifact(source.parent,{"output_sha256":{name:digest}},name)
    sources[rel]=digest
    outputs["evidence/"+name]=copy_exact(folder,"evidence/"+name,source,digest)
    parts,claims=article(tables)
    print(f"[PASS] {len(claims)} material claim groups replayed against verified evidence tables.")
    inventory=[]
    for key,name,stage,role,title in FIGURES:
        item=dict(figure_id=key,title=title,role=role,source_stage=stage.upper())
        for ext in ("png","pdf"):
            file=name+"."+ext; source=stage_folder(output_dir,stage)/file
            digest=metas[stage]["output_sha256"][file]
            rel="figures/"+file
            sources[source.relative_to(output_dir).as_posix()]=digest
            outputs[rel]=copy_exact(folder,rel,source,digest)
            item[ext]=rel
            item[ext+"_sha256"]=digest
        inventory.append(item)
    if len({x["figure_id"] for x in inventory})!=10:
        raise ValueError("Repeated figure ID.")
    print("[PASS] Seven primary figures and three companion/original alternatives copied byte-for-byte.")
    page,md=render(parts,folder,inventory)
    for name,value in {"the_first_second_v1.html":page,"the_first_second_v1.md":md,
        "submission_claims.csv":csv_text(claims),"submission_figure_inventory.csv":csv_text(inventory),
        "submission_review_checklist.md":REVIEW}.items():
        outputs[name]=write(folder,name,value)
    if any(sha256_file(output_dir/k)!=h for k,h in sources.items()) or verify_story(data_dir,output_dir)!=story_hash:
        raise ValueError("Upstream artifacts changed during submission assembly.")
    if any(sha256_file(folder/k)!=h for k,h in outputs.items()):
        raise ValueError("Submission output changed during assembly.")
    write(folder,MANIFEST,json.dumps(dict(stage="10",passed=True,version="V1 internal review",
        versions=versions(),previous_story_manifest_sha256=story_hash,source_sha256=sources,output_sha256=outputs,
        new_empirical_analysis=False,original_figures_modified=False,proposal_empirically_validated=False,
        format_reviewed_against_competition_rules=False,player_photos_included=False,primary_figure="F02",
        main_figure_order=[x[0] for x in FIGURES if x[3]=="main"]),indent=2)+"\n")
    print("[PASS] Offline HTML, Markdown, evidence snapshots, figure inventory, claims and review checklist.")
    print(f"Exports: {folder}\nPASS: Step 10. V1 assembly complete; review before competition formatting and V2 research.")
    return True
