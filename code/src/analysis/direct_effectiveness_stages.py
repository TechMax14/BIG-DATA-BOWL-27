"""Production stages and provenance gates for direct Combine-to-NFL effectiveness."""
import json
import sys

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import spearmanr

from config import (DIRECT_TARGET_CONFIG, DIRECT_READINESS_CONFIG, DIRECT_ASSOCIATION_CONFIG,
                    DIRECT_ROBUSTNESS_CONFIG, DIRECT_COUNT_ANCHORS, DIRECT_PRIMARY_TARGETS,
                    INTEGRATION_FEATURE_GROUPS)
from src.data_validation import compare_keyed_tables
from src.features.nfl.stages import anchor_table, write_tables
from src.features.combine.stages import sha256_file
from src.features.combine.integration_stages import read_verified_table
from src.analysis.translation_stages import load_passed_manifest, load_translation_inputs
from src.analysis.direct_targets import build_direct_targets
from src.analysis.direct_associations import (link_player_profiles, build_readiness, build_association_tables, COMBINE_FEATURES)
from src.analysis.direct_association_robustness import build_robustness_tables

TARGET_MANIFEST = "direct_targets_manifest.json"
DIRECT_MANIFEST = "direct_effectiveness_manifest.json"
TABLE_KEYS = {
    "combine_effectiveness_player_profiles.csv": ["nfl_id"],
    "combine_effectiveness_feature_readiness.csv": ["feature"],
    "combine_effectiveness_group_coverage.csv": ["grouping","group","feature"],
    "combine_effectiveness_associations.csv": ["population","model","feature","target"],
    "combine_effectiveness_primary_adjusted.csv": ["population","model","feature","target"],
    "combine_effectiveness_adjustment_comparison.csv": ["feature","target"],
    "combine_effectiveness_joint_targets.csv": ["feature"],
    "combine_effectiveness_position_associations.csv": ["population","model","feature","target"],
    "combine_effectiveness_position_comparison.csv": ["feature","target"],
    "combine_effectiveness_association_summary.csv": ["population","model","target_family"],
    "association_bootstrap_validation.csv": ["population","feature","target"],
    "association_player_exclusion_sensitivity.csv": ["population","feature","target","excluded_nfl_id"],
    "association_draft_year_sensitivity.csv": ["population","feature","target","excluded_draft_year"],
    "association_robustness_summary.csv": ["population","feature","target"],
    "association_position_difference_validation.csv": ["feature","target"],
    "research_handoff/final_association_evidence.csv": ["population","feature","target"],
    "research_handoff/stable_exploratory_associations.csv": ["population","feature","target"],
    "research_handoff/final_position_evidence.csv": ["feature","target"],
    "research_handoff/notable_position_contrasts.csv": ["feature","target"],
    "research_handoff/predictive_player_handoff.csv": ["nfl_id"],
    "research_handoff/predictive_feature_inventory.csv": ["feature"],
}


def versions():
    return {"python":sys.version.split()[0],"pandas":pd.__version__,"numpy":np.__version__,
            "scipy":scipy.__version__,"scikit-learn":sklearn.__version__}


def base_lineage(base_folder):
    path = base_folder / "nfl_movement_cache_manifest.json"
    if not path.is_file():
        raise ValueError("Rebuild NFL movement with --stage nfl-profiles to obtain verified base provenance.")
    return {"nfl_base_manifest_sha256":sha256_file(path),
            "nfl_base_feature_sha256":sha256_file(base_folder/"nfl_movement_opportunity_features.csv")}


def read_reference(path, skip=False):
    return None if skip or not path.is_file() else pd.read_csv(path,low_memory=False,float_precision="round_trip")


def report_parity(parity):
    for name,g in parity.groupby("dataset",sort=False):
        status="MISMATCH" if g["status"].eq("MISMATCH").any() else "NOT_CHECKED" if g["status"].eq("NOT_CHECKED").any() else "PASS"
        print(f"[{status}] {name}: {g['status'].eq('PASS').sum()}/{len(g)} checks passed")
        if status=="MISMATCH":
            print(g.loc[g["status"].eq("MISMATCH"),["check","mismatches","max_abs_diff"]].to_string(index=False))


def write_stage(folder,tables,configs,manifest_name,manifest):
    """Prevent writes via symlinks, including within the handoff subdirectory."""
    for name in [*tables,*configs,manifest_name]:
        path=folder/name
        if path.is_symlink() or (path.parent != folder and path.parent.is_symlink()):
            raise ValueError(f"Refusing to write through symlink: {path}")
        path.parent.mkdir(parents=True,exist_ok=True)
    # Invalidate any previous successful run before writing a new set.
    (folder/manifest_name).write_text(json.dumps({"passed":False},indent=2),encoding="utf-8")
    write_tables(folder,tables)
    for name,cfg in configs.items():
        (folder/name).write_text(json.dumps(cfg,indent=2)+"\n",encoding="utf-8")
    manifest["output_sha256"]={name:sha256_file(folder/name) for name in [*tables,*configs]}
    (folder/manifest_name).write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")


def run_direct_targets(features, base_folder, folder, reference, skip_reference=False):
    lineage=base_lineage(base_folder)
    print("Building strict-tertile profiles and five game-grouped expected-pressure folds...",flush=True)
    tables=build_direct_targets(features)
    target=tables["player_effectiveness_profiles.csv"]
    predictions=tables["direct_opportunity_predictions.csv"]
    alignment=tables["direct_actual_alignment.csv"]
    counts={"players":len(target),"opportunities":int(target["opportunities"].sum()),
            "games":predictions["game_id"].nunique(),"pressures":int(target["pressures"].sum()),
            "actual_iol":int(alignment["nfl_alignment_group"].eq("IOL").sum()),
            "actual_t":int(alignment["nfl_alignment_group"].eq("T").sum()),
            "favorable_opportunities":int(predictions["favorable_profile"].sum()),
            "unfavorable_opportunities":int(predictions["unfavorable_profile"].sum())}
    expected={k:DIRECT_COUNT_ANCHORS[k] for k in counts if k in DIRECT_COUNT_ANCHORS}
    expected.update(favorable_opportunities=9106,unfavorable_opportunities=5616)
    anchors=anchor_table(counts,expected)
    rho=float(spearmanr(target[DIRECT_PRIMARY_TARGETS[0]],target[DIRECT_PRIMARY_TARGETS[1]]).statistic)
    original=DIRECT_TARGET_CONFIG["reference_mpb_poe_rho"]
    status="PASS" if np.isfinite(rho) and abs(rho-original)<=.002 else "MISMATCH"
    print(f"[{status}] original direct-association MPB–POE rho: {rho:.6f} (historical {original:.4f})")
    anchors=pd.concat([anchors,pd.DataFrame([dict(metric="mpb_poe_rho",reproduced=rho,original=original,status=status)])],ignore_index=True)
    print("\nGame-grouped context model folds")
    print(tables["direct_context_folds.csv"].round(3).to_string(index=False))
    ref=read_reference(reference/"player_effectiveness_profiles.csv",skip_reference)
    p,d=compare_keyed_tables(target,ref,"player_effectiveness_profiles.csv",["nfl_id"],skip=skip_reference,strict_schema=True)
    align_ref=read_reference(reference/"robustness_player_profiles.csv",skip_reference)
    if align_ref is not None:
        align_ref=align_ref[["nfl_id","alignment_group"]].rename(columns={"alignment_group":"nfl_alignment_group"})
    p2,d2=compare_keyed_tables(alignment,align_ref,"actual_alignment (robustness profile)",["nfl_id"],skip=skip_reference,strict_schema=True)
    parity=pd.concat([p,p2],ignore_index=True)
    differences=pd.concat([d,d2],ignore_index=True)
    report_parity(parity)
    tables.update({"direct_target_parity_counts.csv":anchors,"direct_target_reference_parity.csv":parity,
                   "direct_target_reference_differences.csv":differences})
    ok=not anchors["status"].eq("MISMATCH").any() and not parity["status"].eq("MISMATCH").any()
    manifest={"source_notebook":"08_nfl_movement_effectiveness.ipynb","source_cells":[6,7],
        "source_lineage":lineage,"versions":versions(),"target_config":DIRECT_TARGET_CONFIG,
        "metric_definition":"Strict outer tertiles; formation OTHER collapses missing/UNKNOWN and WILDCAT; game-grouped cross-fit POE; dominant actual alignment from primary opportunities.",
        "interpretation":"Retrospective, outcome-informed MPB; distinct from final player robustness profiles.",
        "historical_reference_checks":parity["status"].value_counts().to_dict(),"passed":bool(ok)}
    write_stage(folder,tables,{"direct_target_config.json":DIRECT_TARGET_CONFIG},TARGET_MANIFEST,manifest)
    print(f"\nDirect target exports: {folder}")
    print(f"{'PASS' if ok else 'MISMATCH'}: direct-association player targets.")
    return ok


def build_handoff(linked, robustness):
    evidence=robustness["association_robustness_summary.csv"].copy()
    evidence["evidence_classification"]=np.select([evidence["stable_exploratory_candidate"],evidence["ci_excludes_zero"]],
        ["Stable exploratory association","Pointwise association"],default="Limited exploratory evidence")
    evidence["independently_validated"]=False
    evidence["confirmatory_evidence"]=False
    evidence=evidence.sort_values(["population","absolute_rho"],ascending=[True,False]).reset_index(drop=True)
    stable=evidence.loc[evidence["stable_exploratory_candidate"]].copy()
    position=robustness["association_position_difference_validation.csv"].copy()
    position["evidence_classification"]=np.where(position["ci_excludes_zero"],"Exploratory positional contrast","Uncertain positional contrast")
    position["confirmatory_evidence"]=False
    notable=position.loc[position["ci_excludes_zero"]].sort_values("absolute_position_difference",ascending=False).copy()
    from src.analysis.direct_associations import FEATURE_TO_DRILL
    inventory=pd.DataFrame([dict(feature=f,drill=FEATURE_TO_DRILL[f],feature_source="Combine tracking",
        valid_players=int(linked[f].notna().sum()),coverage_pct=100*linked[f].notna().mean(),available_pre_draft=True,
        eligible_for_predictive_evaluation=True,requires_training_fold_preprocessing=True) for f in COMBINE_FEATURES])
    handoff=linked[["nfl_id","display_name","draft_year","nfl_position","combine_position_group","nfl_alignment_group",
        "opportunities",*COMBINE_FEATURES,*DIRECT_PRIMARY_TARGETS]].copy()
    config={"notebook":"09_combine_to_nfl_effectiveness","players":len(linked),"movement_features":len(COMBINE_FEATURES),
        "primary_targets":DIRECT_PRIMARY_TARGETS,"association_comparisons":len(evidence),
        "stable_exploratory_associations":len(stable),"notable_position_contrasts":len(notable),
        "alternative_profile_validation_completed":False,"confirmatory_associations_established":False,
        "predictive_validity_established":False,"next_notebook":"10_predictive_evaluation",
        "predictive_position_input":"nfl_position","retrospective_position_group":"nfl_alignment_group",
        "validation_unit":"player","retain_all_eligible_movement_features":True,
        "training_fold_preprocessing_required":True,"target_construction_audit_required":True}
    return {"research_handoff/final_association_evidence.csv":evidence,
            "research_handoff/stable_exploratory_associations.csv":stable,
            "research_handoff/final_position_evidence.csv":position,
            "research_handoff/notable_position_contrasts.csv":notable,
            "research_handoff/predictive_player_handoff.csv":handoff,
            "research_handoff/predictive_feature_inventory.csv":inventory},config


def compare_direct_references(tables,configs,reference,skip_reference):
    checks=[]; diffs=[]
    for name,keys in TABLE_KEYS.items():
        p,d=compare_keyed_tables(tables[name],read_reference(reference/name,skip_reference),name,keys,
                                 skip=skip_reference,strict_schema=True)
        checks.extend(p.to_dict("records")); diffs.extend(d.to_dict("records"))
    for name,cfg in configs.items():
        path=reference/name
        if skip_reference or not path.is_file():
            checks.append(dict(dataset=name,check="reference_file",status="NOT_CHECKED",mismatches=None,
                               detail="Skipped" if skip_reference else "Historical export unavailable"))
            continue
        original=json.loads(path.read_text(encoding="utf-8"))
        for field in sorted(set(original)|set(cfg)):
            equal=field in original and field in cfg and original[field]==cfg[field]
            checks.append(dict(dataset=name,check=field,status="PASS" if equal else "MISMATCH",
                               mismatches=int(not equal),detail=""))
            if not equal:
                diffs.append(dict(dataset=name,key="configuration",field=field,reference=str(original.get(field)),reproduced=str(cfg.get(field))))
    return pd.DataFrame(checks),pd.DataFrame(diffs,columns=["dataset","key","field","reference","reproduced"])


def run_direct_effectiveness(data_dir, output_dir, primary, base_folder, features, targets_folder, folder, reference, skip_reference=False):
    target_path=targets_folder/TARGET_MANIFEST
    target_manifest=load_passed_manifest(target_path)
    lineage=base_lineage(base_folder)
    if target_manifest.get("source_lineage")!=lineage or target_manifest.get("target_config")!=DIRECT_TARGET_CONFIG:
        raise ValueError("Direct targets are stale; rerun --stage direct-targets.")
    if not skip_reference and target_manifest.get("historical_reference_checks",{}).get("NOT_CHECKED",0):
        raise ValueError("Direct target references were not fully checked; rerun --stage direct-targets with references.")
    targets=read_verified_table(targets_folder,target_manifest,"player_effectiveness_profiles.csv")
    alignment=read_verified_table(targets_folder,target_manifest,"direct_actual_alignment.csv")
    # Reuse the existing verified integration boundary; NFL reversal profiles are
    # verified here for consistency with the preceding translation checkpoint, not used as predictors.
    full,_,_,_,_,source_lineage=load_translation_inputs(data_dir,output_dir,primary,base_folder,features)
    source_lineage["direct_targets_manifest_sha256"]=sha256_file(target_path)
    linked=link_player_profiles(full,targets,alignment)
    readiness,coverage,eligible=build_readiness(linked)
    if eligible!=COMBINE_FEATURES:
        raise ValueError(f"Unexpected feature readiness: {len(eligible)} of {len(COMBINE_FEATURES)}.")
    tables={"combine_effectiveness_player_profiles.csv":linked,"combine_effectiveness_feature_readiness.csv":readiness,
            "combine_effectiveness_group_coverage.csv":coverage}
    configs={"combine_effectiveness_readiness_config.json":DIRECT_READINESS_CONFIG | {
        "combine_features":COMBINE_FEATURES,"eligible_combine_features":eligible,"feature_families":INTEGRATION_FEATURE_GROUPS,
        "nfl_alignment_ready":True,"primary_outcome_source":"player_effectiveness_profiles.csv","player_weighting":"equal"},
        "combine_effectiveness_association_config.json":DIRECT_ASSOCIATION_CONFIG,
        "association_robustness_config.json":DIRECT_ROBUSTNESS_CONFIG}
    tables.update(build_association_tables(linked,eligible))
    print("\nPlayer bootstrap and sensitivity checks (2,000 resamples per comparison)",flush=True)
    robust=build_robustness_tables(linked)
    tables.update(robust)
    handoff,handoff_config=build_handoff(linked,robust)
    tables.update(handoff)
    configs["research_handoff/predictive_handoff_config.json"]=handoff_config
    adjusted=tables["combine_effectiveness_primary_adjusted.csv"]
    counts={"players":len(linked),"opportunities":int(linked["opportunities"].sum()),"games":features.loc[features["nfl_1s_pre_pressure_valid"].eq(True),"game_id"].nunique(),
        "pressures":int(linked["pressures"].sum()),"linked_columns":linked.shape[1],"eligible_features":len(eligible),
        "actual_iol":int(linked["nfl_alignment_group"].eq("IOL").sum()),"actual_t":int(linked["nfl_alignment_group"].eq("T").sum()),
        "associations":len(tables["combine_effectiveness_associations.csv"]),"primary_adjusted":len(adjusted),
        "primary_fdr_significant":int(adjusted["fdr_significant"].sum()),
        "joint_exploratory_signals":int(tables["combine_effectiveness_joint_targets.csv"]["joint_exploratory_signal"].sum()),
        "robustness_comparisons":len(robust["association_robustness_summary.csv"]),
        "player_exclusions":len(robust["association_player_exclusion_sensitivity.csv"]),
        "draft_year_exclusions":len(robust["association_draft_year_sensitivity.csv"]),
        "position_contrasts":len(robust["association_position_difference_validation.csv"]),
        "stable_exploratory":handoff_config["stable_exploratory_associations"],"notable_position_contrasts":handoff_config["notable_position_contrasts"]}
    print("\nE05: direct Combine-to-NFL effectiveness parity")
    anchors=anchor_table(counts,DIRECT_COUNT_ANCHORS)
    print("\nNotable pointwise positional contrasts (not multiplicity-corrected)")
    print(handoff["research_handoff/notable_position_contrasts.csv"][["feature","target","iol_players","tackle_players","iol_rho","tackle_rho","ci_lower","ci_upper"]].round(3).to_string(index=False))
    p,d=compare_direct_references(tables,configs,reference,skip_reference)
    report_parity(p)
    tables.update({"direct_effectiveness_parity_counts.csv":anchors,"direct_effectiveness_reference_parity.csv":p,
                   "direct_effectiveness_reference_differences.csv":d})
    ok=not anchors["status"].eq("MISMATCH").any() and not p["status"].eq("MISMATCH").any()
    manifest={"source_notebook":"09_combine_to_nfl_effectiveness.ipynb","source_cells":[2,3,4,5],
        "source_lineage":source_lineage,"versions":versions(),"historical_reference_checks":p["status"].value_counts().to_dict(),
        "uncertainty":"Equal-weight players, BH within population/model/target family; bootstrap intervals pointwise only; repeat exclusions do not establish independent validation.",
        "position_scope":"Pooled controls use Combine metadata C/G/T; subgroup comparisons use dominant actual NFL alignment; predictive inputs must use pre-draft metadata.",
        "alternative_profile_validation_completed":False,"passed":bool(ok)}
    write_stage(folder,tables,configs,DIRECT_MANIFEST,manifest)
    print(f"\nDirect Combine-to-NFL effectiveness exports: {folder}")
    print(f"{'PASS' if ok else 'MISMATCH'}: direct effectiveness associations and handoff.")
    return ok
