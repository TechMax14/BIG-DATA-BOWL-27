"""Step 08A: verify existing evidence, then generate review-only case candidates."""
import numpy as np
import pandas as pd

from config import (CASE_STUDY_CONFIG, DIRECT_TARGET_CONFIG, THRESHOLD_DEFINITIONS,
                    WINDOW_ANCHORS, PLAYER_PLAY_KEYS)
from src.analysis.translation_stages import load_translation_inputs, load_passed_manifest
from src.analysis.direct_effectiveness_stages import (
    TARGET_MANIFEST, DIRECT_MANIFEST, base_lineage, versions, write_stage)
from src.analysis.nfl_joint import prepare_primary, prepare_joint, observed_profiles
from src.analysis.player_effectiveness import (
    fit_movement_thresholds, assign_movement_profiles, dominant_alignment,
    add_alignment, build_player_profiles)
from src.modeling.context_pressure import crossfit_expected_pressure
from src.features.combine.stages import sha256_file
from src.features.combine.integration_stages import read_verified_table
from src.case_studies.candidate_selection import build_case_tables, PRIMARY_MAPPINGS, prepare_play_pool, PLAY_FIELDS
from src.data_validation import compare_keyed_tables, require_unique_keys

MANIFEST="case_candidates_manifest.json"


def rebuild_e02_profiles(features):
    """Reproduce only the original descriptive E02 point-estimate inputs.

    No new bootstrap, model search, threshold optimization, or inference.
    Stage 04 predates hashed manifests; reconstruct instead of trusting a CSV.
    """
    data=prepare_primary(features).reset_index(drop=True)
    data["offense_formation"]=data["offense_formation"].fillna("UNKNOWN").astype(str)
    data["alignment_group"]=np.where(data["lined_up_position"].eq("T"),"T","IOL")
    alignment=dominant_alignment(data)
    data["expected_pressure"],data["context_fold"]=crossfit_expected_pressure(data)
    thresholds=fit_movement_thresholds(data,*THRESHOLD_DEFINITIONS["Primary"])
    result=assign_movement_profiles(data,thresholds)
    profiles=add_alignment(build_player_profiles(result),alignment)
    return profiles


def _verify_against_production(actual,path,keys):
    """Verify an unmanifested Stage 04 table from reconstructed inputs."""
    digest=sha256_file(path)
    saved=pd.read_csv(path,low_memory=False,float_precision="round_trip")
    report,diff=compare_keyed_tables(actual,saved,path.name,keys,strict_schema=True)
    if sha256_file(path)!=digest:
        raise ValueError(f"Production reference changed during read: {path}")
    if not report["status"].eq("PASS").all():
        print(report.loc[report["status"].ne("PASS")].to_string(index=False))
        print(diff.head(10).to_string(index=False))
        raise ValueError(f"Current Stage 04 evidence differs from reconstructed {path.name}; check dependencies and rerun --stage effectiveness --reuse-movement.")
    print(f"[PASS] Reconstructed {path.name}: {len(report)}/{len(report)} checks")
    return digest,report


def load_case_inputs(data_dir,output_dir,primary,base_folder,features):
    """Read raw-derived production parents; never read historical notebook exports."""
    combine,_,nfl,_,_,lineage=load_translation_inputs(data_dir,output_dir,primary,base_folder,features)
    # Require the verified primary translation definition and direct linkage
    # lineage; no model predictions are inputs to candidate ranking.
    translation_folder=output_dir/"analysis/translation"
    translation_path=translation_folder/"translation_manifest.json"
    translation=load_passed_manifest(translation_path)
    if translation.get("source_lineage")!=lineage:
        raise ValueError("Translation evidence is stale; rerun --stage translation.")
    mapping=read_verified_table(translation_folder,translation,"combine_nfl_analysis_mapping.csv")
    actual=set(mapping.loc[mapping["analysis_priority"].eq("primary"),["combine_feature","nfl_feature","comparison_domain"]].itertuples(index=False,name=None))
    if actual!=set(PRIMARY_MAPPINGS):
        raise ValueError("Primary translation mapping changed.")
    target_folder=output_dir/"analysis/effectiveness/direct_targets"
    target_path=target_folder/TARGET_MANIFEST
    target=load_passed_manifest(target_path)
    if target.get("source_lineage")!=base_lineage(base_folder) or target.get("target_config")!=DIRECT_TARGET_CONFIG:
        raise ValueError("Direct effectiveness targets are stale; rerun --stage direct-targets.")
    direct=read_verified_table(target_folder,target,"player_effectiveness_profiles.csv")
    align=read_verified_table(target_folder,target,"direct_actual_alignment.csv")
    lineage["direct_targets_manifest_sha256"]=sha256_file(target_path)
    direct_path=output_dir/"analysis/combine_effectiveness"/DIRECT_MANIFEST
    direct_manifest=load_passed_manifest(direct_path)
    if direct_manifest.get("source_lineage")!=lineage:
        raise ValueError("Direct Combine-to-NFL effectiveness evidence is stale.")
    lineage.update(translation_manifest_sha256=sha256_file(translation_path),
                   direct_effectiveness_manifest_sha256=sha256_file(direct_path))
    # Stage 04 lacks a hashed manifest, so recompute E01 observed support and
    # E02 player point estimates from the currently verified movement CSV.
    effect_folder=output_dir/"analysis/effectiveness"
    population=prepare_primary(features)
    expected=(WINDOW_ANCHORS["primary_1s_opportunities"],WINDOW_ANCHORS["primary_1s_pressures"],
              WINDOW_ANCHORS["primary_1s_players"],WINDOW_ANCHORS["primary_1s_games"])
    actual=(len(population),int(population["pressure_flag"].sum()),population["nfl_id"].nunique(),population["game_id"].nunique())
    if actual!=expected:
        raise ValueError(f"Case primary population differs: {actual} vs {expected}")
    require_unique_keys(population,PLAYER_PLAY_KEYS,"case primary opportunities")
    observed=observed_profiles(prepare_joint(population))
    digest,p1=_verify_against_production(observed,effect_folder/"joint_movement_observed_profiles.csv",
                                       ["position","depth_group","lateral_group"])
    lineage["e01_observed_profiles_sha256"]=digest
    print("Reconstructing inclusive E02 player profiles (game-grouped context model)...",flush=True)
    robust=rebuild_e02_profiles(features)
    digest,p2=_verify_against_production(robust,effect_folder/"robustness_player_profiles.csv",["nfl_id"])
    lineage["e02_player_profiles_sha256"]=digest
    # Check actual alignment agrees across historical definitions, not that it
    # agrees with prospect metadata (which legitimately differs).
    require_unique_keys(align,["nfl_id"],"direct actual alignment")
    a=robust.set_index("nfl_id")["alignment_group"].sort_index()
    b=align.set_index("nfl_id")["nfl_alignment_group"].sort_index()
    if not a.equals(b.astype(a.dtype)):
        raise ValueError("E02 and direct-target dominant alignment differ.")
    return combine,nfl,robust,direct,lineage,pd.concat([p1,p2],ignore_index=True)


def validate_case_tables(tables, features=None):
    """Check key integrity and that declared selection/matching rules are obeyed."""
    plays=tables["case_nfl_play_pairs.csv"]
    players=tables["case_player_profiles.csv"]
    require_unique_keys(players,["nfl_id"],"case player profiles")
    names=["case_nfl_play_pairs.csv","case_combine_trait_pairs.csv","case_translation_pairs.csv",
           "case_effectiveness_counterexample_pairs.csv"]
    all_ids=[]
    for name in names:
        table=tables[name]
        require_unique_keys(table,["candidate_id"],name)
        all_ids.extend(table["candidate_id"].tolist())
    if len(all_ids)!=len(set(all_ids)):
        raise ValueError("Duplicate case candidate IDs.")
    if not plays.empty:
        if (not plays["clean_pressure_flag"].eq(0).all() or not plays["pressure_pressure_flag"].eq(1).all()
            or not plays["pass_rushers_encountered"].eq(CASE_STUDY_CONFIG["play_rusher_count"]).all()
            or not plays["pressure_time_to_pressure_allowed"].gt(CASE_STUDY_CONFIG["play_window_seconds"]).all()
            or ((plays["clean_game_id"]==plays["pressure_game_id"])&(plays["clean_play_id"]==plays["pressure_play_id"])).any()
            or plays.duplicated(["case","lined_up_position","nfl_id"]).any()):
            raise ValueError("NFL play candidate pairing rule violated.")
        for spec in CASE_STUDY_CONFIG["play_cases"]:
            sample=plays.loc[plays["case"].eq(spec["case"])]
            if not sample["clean_joint_profile"].eq(spec["clean_profile"]).all() or not sample["pressure_joint_profile"].eq(spec["pressure_profile"]).all():
                raise ValueError("Incorrect joint-profile condition.")
    if features is not None and not plays.empty:
        # Check candidate references against original eligible player-play keys
        # and recomputed E01 cell labels, not just candidate table self-consistency.
        _, pool, _ = prepare_play_pool(features)
        source=pool.set_index(PLAYER_PLAY_KEYS)
        for row in plays.to_dict("records"):
            for side in ("clean","pressure"):
                key=(row[f"{side}_game_id"],row[f"{side}_play_id"],row["nfl_id"])
                if key not in source.index:
                    raise ValueError("Candidate references a noneligible player-play.")
                actual=source.loc[key]
                for col in CASE_STUDY_CONFIG["play_match_columns"]:
                    if col!="nfl_id" and actual[col]!=row[col]:
                        raise ValueError("Candidate matching context differs from source.")
                for col in PLAY_FIELDS:
                    if col in ("game_id","play_id"):
                        continue
                    a,b=actual[col],row[f"{side}_{col}"]
                    if pd.isna(a) and pd.isna(b):
                        continue
                    if pd.isna(a) or pd.isna(b):
                        raise ValueError(f"Candidate source field missing: {col}")
                    equal=np.isclose(a,b,atol=1e-10,rtol=1e-10) if isinstance(a,(int,float,np.number)) else a==b
                    if not equal:
                        raise ValueError(f"Candidate source field differs: {col}")
    index=players.set_index("nfl_id")
    for name in names[1:]:
        table=tables[name]
        for side in ("a","b"):
            if not set(table[f"{side}_nfl_id"]).issubset(index.index):
                raise ValueError("Candidate outside verified player cohort.")
            for col in ("draft_year","combine_position_group"):
                if not table[col].eq(table[f"{side}_nfl_id"].map(index[col])).all():
                    raise ValueError("Candidate player pair across different class/pre-draft position.")
        if table["a_nfl_id"].eq(table["b_nfl_id"]).any():
            raise ValueError("Player paired with self.")
    traits=tables["case_combine_trait_pairs.csv"]
    if not traits.empty and not traits["contrasting_dimensions"].ge(CASE_STUDY_CONFIG["trait_min_contrasting_dimensions"]).all():
        raise ValueError("Insufficient trait contrast.")
    for name in names[2:]:
        table=tables[name]
        if not table.empty and not (
            table["a_y_pctile"].le(CASE_STUDY_CONFIG["player_low_percentile"]).all()
            and table["b_y_pctile"].ge(CASE_STUDY_CONFIG["player_high_percentile"]).all()):
            raise ValueError("Linked candidate NFL percentile rule violated.")
        for band, group in table.groupby("x_band"):
            for side in ("a","b"):
                ranks=group[f"{side}_x_pctile"]
                if not (ranks.le(CASE_STUDY_CONFIG["player_low_percentile"]).all() if band=="Low"
                        else ranks.ge(CASE_STUDY_CONFIG["player_high_percentile"]).all()):
                    raise ValueError("Linked candidate Combine/MPB percentile rule violated.")


def run_case_candidates(data_dir,output_dir,primary,base_folder,features,folder):
    combine,nfl,robust,direct,lineage,parity=load_case_inputs(data_dir,output_dir,primary,base_folder,features)
    print("Selecting same-player NFL play pairs and same-class player comparisons...",flush=True)
    tables=build_case_tables(features,combine,nfl,robust,direct)
    validate_case_tables(tables, features)
    tables["case_upstream_reconstruction_parity.csv"]=parity
    counts={name:len(tables[name]) for name in [
        "case_nfl_play_pairs.csv","case_combine_trait_pairs.csv","case_translation_pairs.csv",
        "case_effectiveness_counterexample_pairs.csv","case_player_profiles.csv"]}
    print("\nPLAY CANDIDATE SUPPORT (no forced matches)")
    print(tables["case_play_match_coverage.csv"].to_string(index=False))
    print("\nPLAYER TRAIT CANDIDATE SUPPORT")
    print(tables["case_trait_pair_coverage.csv"].to_string(index=False))
    # Show compact preliminary rows in the terminal; full context in the CSVs.
    plays=tables["case_nfl_play_pairs.csv"]
    print("\nTOP JOINT-CONTRAST CANDIDATES (not selected)")
    print(plays.loc[plays["case"].eq("joint_contrast")&plays["rank"].le(2),
                    ["candidate_id","display_name","same_game","clean_game_id","clean_play_id","pressure_game_id","pressure_play_id"]].to_string(index=False))
    traits=tables["case_combine_trait_pairs.csv"]
    print("\nTOP COMBINE TRAIT CARD CANDIDATES (NFL outcomes not ranked)")
    print(traits.loc[traits["rank"].eq(1),["candidate_id","a_display_name","b_display_name","contrasting_dimensions",
                                         "mean_absolute_trait_percentile_gap"]].round(3).to_string(index=False))
    print("\nCANDIDATE COUNTS (not historical parity targets)")
    for name,count in counts.items():
        print(f"  {name}: {count:,}")
    manifest={"passed":True,"stage":"08A","versions":versions(),"source_lineage":lineage,
              "candidate_config":CASE_STUDY_CONFIG,"candidate_counts":counts,"final_selection":False,
              "trajectory_extraction_performed":False,"outcome_conditioned_illustrations":True,
              "interpretation":"Descriptive candidates only; no causal or predictive validation. E01 play bins are outer quintiles; E02 player MPB inclusive tertiles; direct-association MPB strict tertiles. Player trait ranking uses Combine features only after sample support screening.",
              "limitations":"No inferred rusher identity, assignment, technique, body/foot placement, or film claims. Matching uses available metadata; play outcomes and later player profiles are descriptive."}
    write_stage(folder,tables,{"case_candidate_config.json":CASE_STUDY_CONFIG},MANIFEST,manifest)
    print(f"\nExports: {folder}")
    print("PASS: case candidate generation. Review candidates before extracting or selecting trajectories.")
    return True
