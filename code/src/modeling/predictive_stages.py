"""Production entry points, source provenance and primary predictive parity."""
import json
import numpy as np
import pandas as pd

from config import (PREDICTIVE_PREP_ANCHORS, PREDICTIVE_MODEL_ANCHORS, PREDICTIVE_MAE_ANCHORS,
                    PREDICTIVE_TARGET_CONFIG, PREDICTIVE_MODEL_CONFIG, PREDICTIVE_FORBIDDEN,
                    DIRECT_PRIMARY_TARGETS)
from src.data_validation import compare_keyed_tables
from src.features.nfl.stages import anchor_table
from src.features.combine.stages import sha256_file
from src.features.combine.integration_stages import read_verified_table
from src.analysis.translation_stages import load_translation_inputs, load_passed_manifest
from src.analysis.direct_effectiveness_stages import (DIRECT_MANIFEST, TARGET_MANIFEST, versions,
    read_reference, report_parity, write_stage)
from src.modeling.predictive_inputs import (build_predictive_inputs, PREDICTOR_BLOCKS,
    PHYSICAL_FEATURES, ATHLETIC_FEATURES, MOVEMENT_FEATURES)
from src.modeling.predictive_targets import (prepare_target_population, fit_target_movement_thresholds,
    apply_target_movement_thresholds, crossfit_target_expected_pressure, aggregate_player_targets, construct_fold_targets)
from src.modeling.predictive_models import (prepare_outer_folds, fit_primary_models, summarize_primary_models, validate_fold_targets)

PREP_MANIFEST="predictive_preparation_manifest.json"
MODEL_MANIFEST="predictive_model_manifest.json"
PREP_KEYS={
    "predictive_integrated_players.csv":["nfl_id"],
    "traditional_measurement_mapping.csv":["predictor"],
    "traditional_conversion_review.csv":["predictor"],
    "predictor_block_inventory.csv":["model_id"],
    "traditional_feature_readiness.csv":["feature"],
    "traditional_year_coverage.csv":["index"],
    "traditional_position_coverage.csv":["index"],
}
MODEL_KEYS={
    "predictive_fold_integrity.csv":["held_out_draft_class"],
    "predictive_oof_predictions.csv":["nfl_id","target","model_id"],
    "predictive_selected_parameters.csv":["held_out_draft_class","target","model_id"],
    "predictive_tuning_results.csv":["held_out_draft_class","target","model_id","alpha"],
    "predictive_overall_performance.csv":["target","model_id"],
    "predictive_class_performance.csv":["target","model_id","held_out_draft_class"],
    "predictive_incremental_comparisons.csv":["target","comparison"],
}
RUNTIME_FIELDS={"predictive_fold_integrity.csv":["preparation_seconds"],"predictive_selected_parameters.csv":["runtime_seconds"]}


def load_predictive_handoff(data_dir, output_dir, primary, base_folder, features):
    """Use only raw-derived production parents and validate their current lineage."""
    _,raw,_,_,_,lineage=load_translation_inputs(data_dir,output_dir,primary,base_folder,features)
    direct_folder=output_dir/"analysis/combine_effectiveness"
    direct_path=direct_folder/DIRECT_MANIFEST
    direct=load_passed_manifest(direct_path)
    target_path=output_dir/"analysis/effectiveness/direct_targets"/TARGET_MANIFEST
    load_passed_manifest(target_path)
    lineage["direct_targets_manifest_sha256"]=sha256_file(target_path)
    if direct.get("source_lineage")!=lineage:
        raise ValueError("Direct effectiveness handoff is stale; rebuild --stage combine-effectiveness.")
    handoff=read_verified_table(direct_folder,direct,"research_handoff/predictive_player_handoff.csv")
    names=["nfl_id","display_name","draft_year","nfl_position",*MOVEMENT_FEATURES]
    a=handoff[names].sort_values("nfl_id").reset_index(drop=True)
    b=raw[names].sort_values("nfl_id").reset_index(drop=True)
    if not a[names[:4]].equals(b[names[:4]].astype(a[names[:4]].dtypes.to_dict())) or not np.allclose(
        a[MOVEMENT_FEATURES].to_numpy(dtype=float),b[MOVEMENT_FEATURES].to_numpy(dtype=float),atol=1e-7,rtol=1e-9,equal_nan=True
    ):
        raise ValueError("Prediction handoff differs from verified Combine features.")
    lineage["direct_effectiveness_manifest_sha256"]=sha256_file(direct_path)
    lineage["predictive_player_handoff_sha256"]=sha256_file(direct_folder/"research_handoff/predictive_player_handoff.csv")
    lineage["combine_results_sha256"]=sha256_file(data_dir/"combine_results.csv")
    return handoff,lineage


def compare_references(tables,keys,reference,skip_reference):
    reports=[]; differences=[]
    for name,key in keys.items():
        ref=read_reference(reference/name,skip_reference)
        actual=tables[name]
        # Wall clock time is measured for each run, not scientific parity.
        excluded=RUNTIME_FIELDS.get(name,[])
        if excluded:
            actual=actual.drop(columns=excluded)
            if ref is not None:
                ref=ref.drop(columns=excluded)
        p,d=compare_keyed_tables(actual,ref,name,key,skip=skip_reference,strict_schema=True)
        reports.append(p); differences.append(d)
        if excluded and ref is not None:
            reports.append(pd.DataFrame([dict(dataset=name+" (runtime diagnostic)",check=f,status="NOT_CHECKED",mismatches=None,
                detail="Run-dependent timing; not a numerical evidence field.") for f in excluded]))
    return (pd.DataFrame([r for t in reports for r in t.to_dict("records")]),
            pd.DataFrame([r for t in differences for r in t.to_dict("records")],
                         columns=["dataset","key","field","reference","reproduced"]))


def compare_config_fields(config,reference,skip_reference):
    name="predictive_config.json"
    path=reference/name
    if skip_reference or not path.is_file():
        return (pd.DataFrame([dict(dataset=name,check="reference_file",status="NOT_CHECKED",mismatches=None,
                                  detail="Skipped" if skip_reference else "Historical export unavailable")]),
                pd.DataFrame(columns=["dataset","key","field","reference","reproduced"]))
    old=json.loads(path.read_text(encoding="utf-8")); checks=[]; diff=[]
    for field,value in config.items():
        equal=field in old and old[field]==value
        checks.append(dict(dataset=name,check=field,status="PASS" if equal else "MISMATCH",mismatches=int(not equal),detail=""))
        if not equal:
            diff.append(dict(dataset=name,key="configuration",field=field,reference=str(old.get(field)),reproduced=str(value)))
    return pd.DataFrame(checks),pd.DataFrame(diff,columns=["dataset","key","field","reference","reproduced"])


def build_prediction_preparation(handoff,raw_combine,features):
    tables=build_predictive_inputs(handoff,raw_combine)
    players=tables["predictive_integrated_players.csv"]
    population=prepare_target_population(features)
    if set(population["nfl_id"])!=set(players["nfl_id"]):
        raise ValueError("Predictive NFL and Combine player sets differ.")
    support=population.groupby("nfl_id").size()
    if not players["opportunities"].eq(players["nfl_id"].map(support)).all():
        raise ValueError("Predictive player opportunity support differs from direct target handoff.")
    counts={"players":len(players),"integrated_columns":players.shape[1],"physical_features":len(PHYSICAL_FEATURES),
        "athletic_features":len(ATHLETIC_FEATURES),"movement_features":len(MOVEMENT_FEATURES),
        "primary_targets":len(DIRECT_PRIMARY_TARGETS),"candidate_models":len(PREDICTOR_BLOCKS),
        "target_opportunities":len(population),"target_games":population["game_id"].nunique(),
        "target_pressures":int(population["pressure_flag"].sum()),
        **{f"draft_{year}_players":int(players["draft_year"].eq(year).sum()) for year in (2023,2024,2025)}}
    # Reproduce Cell 3's descriptive reference and smoke test. Neither is used as
    # the primary training label. Only the old direct handoff will be used later
    # in the explicitly retrospective fixed-target sensitivity.
    thresholds=fit_target_movement_thresholds(population)
    descriptive=apply_target_movement_thresholds(population,thresholds)
    descriptive["expected_pressure"],descriptive["context_fold"]=crossfit_target_expected_pressure(descriptive,return_folds=True)
    profiles=aggregate_player_targets(descriptive)
    if not profiles["sufficient_support"].all():
        raise ValueError("Insufficient descriptive target support.")
    ids=np.random.default_rng(PREDICTIVE_TARGET_CONFIG["random_state"]).permutation(np.sort(profiles["nfl_id"].unique()))
    test_n=max(1,int(np.ceil(.20*len(ids))))
    test,train=ids[:test_n],ids[test_n:]
    smoke=construct_fold_targets(population,train,test)
    audit=validate_fold_targets(smoke,train,test)
    counts.update({f"smoke_{k}":audit[k] for k in ("training_players","testing_players","training_opportunities","testing_opportunities")})
    summary=[]
    for name,role in [("Training","training"),("Held-out","testing")]:
        t=smoke[f"{role}_targets"]
        summary.append(dict(population=name,players=len(t),opportunities=int(t["opportunities"].sum()),
            mean_mpb=t[DIRECT_PRIMARY_TARGETS[0]].mean(),mean_poe=t[DIRECT_PRIMARY_TARGETS[1]].mean()))
    tables.update({"predictive_descriptive_targets.csv":profiles,
        "predictive_descriptive_thresholds.csv":thresholds.reset_index(),
        "predictive_smoke_test_summary.csv":pd.DataFrame(summary),
        "predictive_smoke_test_audit.csv":pd.DataFrame([audit]),
        "predictive_smoke_test_thresholds.csv":smoke["movement_thresholds"].reset_index(),
        "predictive_smoke_test_player_targets.csv":pd.concat([smoke[f"{r}_targets"].assign(role=r) for r in ("training","testing")],ignore_index=True)})
    return tables,population,counts


def run_predictive_preparation(data_dir, output_dir, primary, base_folder, features, folder, reference, skip_reference=False):
    handoff,lineage=load_predictive_handoff(data_dir,output_dir,primary,base_folder,features)
    raw_combine=pd.read_csv(data_dir/"combine_results.csv")
    if sha256_file(data_dir/"combine_results.csv")!=lineage["combine_results_sha256"]:
        raise ValueError("Conventional Combine source changed during read.")
    tables,population,counts=build_prediction_preparation(handoff,raw_combine,features)
    print("\nPREDICTIVE PREPARATION PARITY")
    anchors=anchor_table(counts,PREDICTIVE_PREP_ANCHORS)
    print(tables["predictor_block_inventory.csv"].to_string(index=False))
    print("\nTraining-only target construction smoke test")
    print(tables["predictive_smoke_test_summary.csv"].round(3).to_string(index=False))
    config_fields={"random_seed":42,"primary_targets":DIRECT_PRIMARY_TARGETS,"movement_features":MOVEMENT_FEATURES,
        "position_column":"combine_position_group","physical_features":PHYSICAL_FEATURES,"athletic_features":ATHLETIC_FEATURES,
        "predictor_blocks":PREDICTOR_BLOCKS,"validation_unit":"player","primary_validation":"leave_one_draft_class_out",
        "ridge_alpha_candidates":PREDICTIVE_MODEL_CONFIG["ridge_alphas"],"primary_error_metric":"MAE",
        "forbidden_predictive_inputs":PREDICTIVE_FORBIDDEN[:-1], # draft_year is separately forbidden in original notebook.
        "modeling_configuration":PREDICTIVE_MODEL_CONFIG,"outer_fold_reference_estimation_training_only":True,
        "historical_target_development_independent":False,"inner_fold_target_reconstruction":True}
    p,d=compare_references(tables,PREP_KEYS,reference,skip_reference)
    p2,d2=compare_config_fields(config_fields,reference,skip_reference)
    parity=pd.concat([p,p2],ignore_index=True); diffs=pd.concat([d,d2],ignore_index=True)
    report_parity(parity)
    players=tables["predictive_integrated_players.csv"]
    tables.update({"predictive_preparation_parity_counts.csv":anchors,"predictive_preparation_reference_parity.csv":parity,
        "predictive_preparation_reference_differences.csv":diffs})
    ok=not anchors["status"].eq("MISMATCH").any() and not parity["status"].eq("MISMATCH").any()
    manifest={"source_notebook":"10_predictive_evaluation.ipynb","source_cells":[1,2,3],
        "source_lineage":lineage,"versions":versions(),"historical_reference_checks":parity["status"].value_counts().to_dict(),
        "target_config":PREDICTIVE_TARGET_CONFIG,"model_config":PREDICTIVE_MODEL_CONFIG,"predictor_blocks":PREDICTOR_BLOCKS,
        "interpretation":"Prospect-level retrospective cohort; full-cohort historical targets are retained only for descriptive/fixed-target sensitivity.",
        "passed":bool(ok)}
    write_stage(folder,tables,{"predictive_preparation_config.json":config_fields | {"target_construction":PREDICTIVE_TARGET_CONFIG,
        "actual_forbidden_predictors":PREDICTIVE_FORBIDDEN}},PREP_MANIFEST,manifest)
    print(f"\nPredictive preparation exports: {folder}")
    print(f"{'PASS' if ok else 'MISMATCH'}: predictive preparation and target construction.")
    return ok,players,population


def run_primary_prediction(players,population,prep_folder,folder,reference,skip_reference=False):
    prep_path=prep_folder/PREP_MANIFEST
    prep=load_passed_manifest(prep_path)
    if prep["target_config"]!=PREDICTIVE_TARGET_CONFIG or prep["model_config"]!=PREDICTIVE_MODEL_CONFIG or prep["predictor_blocks"]!=PREDICTOR_BLOCKS:
        raise ValueError("Predictive configuration changed; rebuild preparation.")
    # Fresh in-memory preparation from the verified parents was passed in.
    # Avoid a second CSV parse before modeling; check the written artifact too.
    read_verified_table(prep_folder,prep,"predictive_integrated_players.csv")
    print("\nPreparing nested player targets")
    cache,audit=prepare_outer_folds(players,population)
    tables={**audit,**fit_primary_models(cache)}
    tables.update(summarize_primary_models(tables["predictive_oof_predictions.csv"]))
    counts={"outer_folds":len(cache),"inner_folds":sum(len(x["inner_folds"]) for x in cache.values()),
        "oof_predictions":len(tables["predictive_oof_predictions.csv"]),
        "selected_parameter_rows":len(tables["predictive_selected_parameters.csv"]),"tuning_rows":len(tables["predictive_tuning_results.csv"]),
        "overall_performance_rows":len(tables["predictive_overall_performance.csv"]),"class_performance_rows":len(tables["predictive_class_performance.csv"]),
        "incremental_comparisons":len(tables["predictive_incremental_comparisons.csv"])}
    print("\nPRIMARY PREDICTIVE PARITY")
    anchors=anchor_table(counts,PREDICTIVE_MODEL_ANCHORS)
    performance=tables["predictive_overall_performance.csv"].set_index(["target","model_id"])
    values={}
    for short,target in zip(("mpb","poe"),DIRECT_PRIMARY_TARGETS):
        for model in ("M0","M2","M4"):
            values[f"{short}_{model.lower()}_mae"]=float(performance.loc[(target,model),"mae"])
        values[f"{short}_m2_vs_m4_improvement_pp"]=values[f"{short}_m2_mae"]-values[f"{short}_m4_mae"]
    rows=[]
    for metric,expected in PREDICTIVE_MAE_ANCHORS.items():
        value=values[metric]
        status="PASS" if np.isfinite(value) and round(value,3)==expected else "MISMATCH"
        print(f"[{status}] {metric}: {value:.6f} (historical rounded {expected:.3f})")
        rows.append(dict(metric=metric,reproduced=value,original=expected,status=status))
    anchors=pd.concat([anchors,pd.DataFrame(rows)],ignore_index=True)
    print("\nM2 versus M4 — primary draft-class holdout")
    print(tables["predictive_incremental_comparisons.csv"].query("reference_model == 'M2' and comparison_model == 'M4'").round(4).to_string(index=False))
    parity,diffs=compare_references(tables,MODEL_KEYS,reference,skip_reference)
    report_parity(parity)
    tables.update({"predictive_model_parity_counts.csv":anchors,"predictive_model_reference_parity.csv":parity,
        "predictive_model_reference_differences.csv":diffs})
    ok=not anchors["status"].eq("MISMATCH").any() and not parity["status"].eq("MISMATCH").any()
    manifest={"source_notebook":"10_predictive_evaluation.ipynb","source_cells":[3,4],
        "preparation_manifest_sha256":sha256_file(prep_path),"source_lineage":prep["source_lineage"],
        "versions":versions(),"historical_reference_checks":parity["status"].value_counts().to_dict(),
        "target_config":PREDICTIVE_TARGET_CONFIG,"model_config":PREDICTIVE_MODEL_CONFIG,"predictor_blocks":PREDICTOR_BLOCKS,
        "validation_unit":"player","outer_fold_reference_estimation_training_only":True,"inner_fold_target_reconstruction":True,
        "historical_target_development_independent":False,"independent_external_validation":False,
        "interpretation":"Retrospective draft-class holdout, not chronological forecasting. Shared NFL games may involve different players in outer roles; training context cross-fitting separates games within training. MPB profile directions are outcome-informed.",
        "passed":bool(ok)}
    write_stage(folder,tables,{"predictive_model_config.json":PREDICTIVE_MODEL_CONFIG},MODEL_MANIFEST,manifest)
    print(f"\nPredictive model exports: {folder}")
    print(f"{'PASS' if ok else 'MISMATCH'}: primary predictive modeling.")
    return ok
