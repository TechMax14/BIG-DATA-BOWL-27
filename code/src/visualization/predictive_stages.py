"""Stage 09C: verified evidence for publication figure F05 (no refits)."""
import json
import pandas as pd

from config import (
    PUBLICATION_STYLE, PREDICTIVE_MODEL_CONFIG, PREDICTIVE_TARGET_CONFIG,
    PREDICTIVE_EVALUATION_CONFIG, PREDICTIVE_EVALUATION_COMPARISONS,
    PREDICTIVE_ROBUSTNESS_CONFIG,
)
from src.analysis.translation_stages import load_passed_manifest
from src.analysis.direct_effectiveness_stages import versions
from src.case_studies.final_selection import PARENTS
from src.features.combine.stages import sha256_file
from src.modeling.predictive_validation_stages import read_exact_artifact
from src.modeling.predictive_inputs import PREDICTOR_BLOCKS
from src.visualization.combine_stages import verify_prior_figures, MANIFEST as COMBINE_MANIFEST
from src.visualization.nfl_stages import _write_csv, _require_checks
from src.visualization.predictive_figures import F05, POE, MPB, build_f05_data, plot_f05
from src.visualization.style import export_figure

MANIFEST = "figure_manifest_09c.json"


def run_predictive_figures(data_dir, output_dir, folder):
    """Read production artifacts only and verify their dependency chain."""
    for prior in ("case_studies", "analysis", "features", "modeling"):
        p=output_dir/prior
        if folder.resolve().is_relative_to(p.resolve()) or p.resolve().is_relative_to(folder.resolve()):
            raise ValueError("Figures must not overlap prior pipeline outputs.")
    path=folder/MANIFEST
    if path.is_symlink():
        raise ValueError("Refusing to write through symlink.")
    path.write_text(json.dumps({"passed":False,"stage":"09C"}),encoding="utf-8")
    previous=verify_prior_figures(output_dir,folder)
    combine_path=folder/COMBINE_MANIFEST
    combine_hash=sha256_file(combine_path)
    combine=load_passed_manifest(combine_path)
    if (combine.get("stage")!="09B" or combine.get("style")!=PUBLICATION_STYLE
        or combine.get("previous_figure_manifest_sha256")!=previous or set(combine["figures"])!={"F03","F04"}):
        raise ValueError("09B figure lineage differs; rebuild figures-combine.")
    for name,digest in combine["output_sha256"].items():
        if sha256_file(folder/name)!=digest:
            raise ValueError(f"09B output changed: {name}")
    for name,digest in combine["source_sha256"].items():
        if sha256_file(output_dir/name)!=digest:
            raise ValueError(f"09B source changed: {name}")
    print("[PASS] F01–F04 source and output fingerprints and shared style.")
    src={}
    def manifest(relative):
        p=output_dir/relative
        src[relative]=sha256_file(p)
        return load_passed_manifest(p)
    def table(relative,m,name):
        p=output_dir/relative/name
        result=read_exact_artifact(p.parent,m,name)
        src[f"{relative}/{name}"]=m["output_sha256"][name]
        return result
    selected=manifest("case_studies/selection/case_selection_manifest.json")
    lineage=selected["source_lineage"]
    keys=["combine_integration_manifest_sha256","combine_preparation_manifest_sha256",
          "nfl_profile_manifest_sha256","nfl_base_manifest_sha256","nfl_base_feature_sha256",
          "direct_targets_manifest_sha256"]
    for key in keys:
        relative=PARENTS[key]
        digest=sha256_file(output_dir/relative)
        if digest!=lineage[key]:
            raise ValueError(f"Approved analysis parent changed: {relative}")
        src[relative]=digest
    upstream={k:lineage[k] for k in keys}
    d="analysis/combine_effectiveness"
    direct_relative=f"{d}/direct_effectiveness_manifest.json"
    direct=manifest(direct_relative)
    if src[direct_relative]!=lineage["direct_effectiveness_manifest_sha256"] or direct["source_lineage"]!=upstream:
        raise ValueError("Direct effectiveness lineage changed.")
    handoff="research_handoff/predictive_player_handoff.csv"
    handoff_path=output_dir/d/handoff
    handoff_hash=sha256_file(handoff_path)
    if direct["output_sha256"][handoff]!=handoff_hash:
        raise ValueError("Predictive player handoff changed.")
    src[f"{d}/{handoff}"]=handoff_hash
    raw_hash=sha256_file(data_dir/"combine_results.csv")
    upstream |= {"direct_effectiveness_manifest_sha256":src[direct_relative],
                 "predictive_player_handoff_sha256":handoff_hash,"combine_results_sha256":raw_hash}
    p="modeling/prepared"; m="modeling/primary"; e="modeling/evaluation"; r="modeling/robustness"
    prep_relative=f"{p}/predictive_preparation_manifest.json"
    model_relative=f"{m}/predictive_model_manifest.json"
    eval_relative=f"{e}/predictive_evaluation_manifest.json"
    rob_relative=f"{r}/predictive_robustness_manifest.json"
    prep=manifest(prep_relative); model=manifest(model_relative)
    evaluation=manifest(eval_relative); robustness=manifest(rob_relative)
    for a in (prep,model):
        if (a["source_lineage"]!=upstream or a["target_config"]!=PREDICTIVE_TARGET_CONFIG
            or a["model_config"]!=PREDICTIVE_MODEL_CONFIG or a["predictor_blocks"]!=PREDICTOR_BLOCKS):
            raise ValueError("Prediction configuration or source lineage changed.")
    if model["preparation_manifest_sha256"]!=src[prep_relative]:
        raise ValueError("Primary prediction preparation changed.")
    model_lineage=upstream | {"preparation_manifest_sha256":src[prep_relative],
                             "primary_model_manifest_sha256":src[model_relative]}
    if (evaluation["source_lineage"]!=model_lineage or evaluation["evaluation_config"]!=PREDICTIVE_EVALUATION_CONFIG
        or evaluation["comparisons"]!=[list(x) for x in PREDICTIVE_EVALUATION_COMPARISONS]):
        raise ValueError("Predictive evaluation lineage or configuration changed.")
    if (robustness["source_lineage"]!=model_lineage | {"evaluation_manifest_sha256":src[eval_relative]}
        or robustness["robustness_config"]!=PREDICTIVE_ROBUSTNESS_CONFIG):
        raise ValueError("Predictive robustness lineage or configuration changed.")
    for relative,meta,prefix in [(d,direct,"direct_effectiveness"),(p,prep,"predictive_preparation"),
        (m,model,"predictive_model"),(e,evaluation,"predictive_evaluation"),(r,robustness,"predictive_robustness")]:
        _require_checks(table(relative,meta,f"{prefix}_parity_counts.csv"),f"{prefix} anchors")
    print("[PASS] Direct effectiveness and predictive preparation/model/evaluation/robustness lineage and anchors.")
    inputs=[(d,direct,"combine_effectiveness_associations.csv"),(d,direct,"association_robustness_summary.csv"),
            (m,model,"predictive_oof_predictions.csv"),(m,model,"predictive_overall_performance.csv"),
            (m,model,"predictive_class_performance.csv"),(e,evaluation,"primary_predictive_evidence.csv"),
            (e,evaluation,"paired_player_prediction_errors.csv"),(r,robustness,"repeated_cv_incremental_summary.csv"),
            (r,robustness,"repeated_cv_performance.csv"),(r,robustness,"predictive_validation_sensitivity.csv")]
    assoc,perf,classes,paired,repeated,sensitivity=build_f05_data(*[table(*i) for i in inputs])
    print("[PASS] F05 complete association family, selected pointwise intervals, 792 held-out predictions, MAE and repeat replay.")
    print(assoc[["feature","players","rho","ci_lower","ci_upper","q_value"]].round(3).to_string(index=False))
    print(classes.round(3).to_string(index=False))
    print(paired[["target","mean_improvement_pp","relative_improvement_pct","bootstrap_ci_lower","bootstrap_ci_upper"]].round(3).to_string(index=False))
    outputs={"F05_exploratory_associations.csv":assoc,"F05_poe_model_performance.csv":perf,
             "F05_poe_class_deltas.csv":classes,"F05_paired_evidence.csv":paired,"F05_repeated_cv.csv":repeated,
             "F05_validation_sensitivity.csv":sensitivity}
    hashes=export_figure(plot_f05(assoc,perf,classes,paired,repeated),folder,F05)
    for name,df in outputs.items():
        hashes[name]=_write_csv(folder,name,df)
    caption=pd.DataFrame([{"figure_id":"F05","evidence_id":"E05; E06","title":"Tracking adds limited predictive value",
        "png":F05+".png","pdf":F05+".pdf","module":"src.visualization.predictive_figures:plot_f05",
        "source_data":"; ".join(outputs),
        "caption_notes":"Two selected exploratory pooled POE associations adjusted for draft year and pre-draft C/G/T; 0/192 primary adjusted associations significant after BH within population/model/target family. Pointwise bootstrap intervals are not simultaneous. Wave longitudinal reacceleration has class and sparse reversal support concerns. All six POE models shown for 66 held-out players: negative pooled R². M2 versus M4 is the incremental tracking comparison; positive MAE improvement favors M4. Three held-out draft classes have disjoint test players but overlapping training cohorts. Pooled uncertainty conditions on existing predictions; no model retraining. Repeated CV and fixed descriptive targets are sensitivity analyses, not independent external validation. MPB is movement profile balance, not pressure over expected.",
        "units":"rank correlation; MAE in percentage points; relative MAE reduction in percent",
        "uncertainty":"Pointwise player bootstrap association intervals; conditional paired-player bootstrap prediction interval; no prospective or causal claim."}])
    hashes["figure_inventory_09c.csv"]=_write_csv(folder,"figure_inventory_09c.csv",caption)
    if (any(sha256_file(output_dir/k)!=v for k,v in src.items())
        or sha256_file(combine_path)!=combine_hash or verify_prior_figures(output_dir,folder)!=previous
        or sha256_file(data_dir/"combine_results.csv")!=raw_hash):
        raise ValueError("F05 sources changed during rendering.")
    path.write_text(json.dumps({"passed":True,"stage":"09C","style":PUBLICATION_STYLE,"versions":versions(),
        "previous_figure_manifest_sha256":combine_hash,"source_sha256":src,"combine_results_sha256":raw_hash,
        "figures":{"F05":{"evidence_id":"E05; E06","outputs":[F05+".png",F05+".pdf",*outputs]}},
        "output_sha256":hashes,"limitation":"No new model fits or feature selection; retrospective estimates, selected exploratory associations."},indent=2)+"\n",encoding="utf-8")
    print(f"\n[PASS] F05 PNG + PDF, plot data, caption notes and fingerprints.\nExports: {folder}\nPASS: Step 09C. Review F05 before F06.")
    return True
