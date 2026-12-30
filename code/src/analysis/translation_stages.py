"""Verified production inputs and parity boundary for Combine-to-NFL movement translation."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    CORRELATION_CONFIG, ADJUSTMENT_CONFIG, SITUATIONAL_CONFIG,
    SITUATIONAL_RELATIONSHIPS, TRANSLATION_COUNT_ANCHORS, TRANSLATION_ROUNDED_ANCHORS,
    COMBINE_METADATA_COLS,
)
from src.data_validation import compare_keyed_tables, require_unique_keys
from src.features.combine.integration_stages import read_verified_table
from src.features.combine.stages import sha256_file
from src.features.nfl.stages import write_tables, anchor_table
from src.analysis.movement_translation import build_translation_tables
from src.analysis.situational_translation import build_situational_tables

REFERENCE_KEYS = {
    "combine_nfl_analysis_player_profiles.csv":["nfl_id"],
    "combine_nfl_analysis_mapping.csv":["combine_feature","nfl_feature"],
    "combine_nfl_relationship_coverage.csv":["combine_feature","nfl_feature"],
    "combine_nfl_initial_relationships.csv":["relationship_id"],
    "combine_nfl_adjusted_relationships.csv":["relationship_id"],
    "combine_nfl_position_relationships.csv":["relationship_id","position_group"],
    "situational_population_coverage.csv":["population"],
    "situational_player_profiles.csv":["nfl_id","population","relationship_id"],
    "situational_player_support.csv":["relationship_id","population"],
    "situational_movement_relationships.csv":["relationship_id","population"],
    "situational_matched_context.csv":["relationship_id","statistic"],
    "situational_analytical_summary.csv":["population"],
}

CONFIGS = {"combine_nfl_correlation_config.json": CORRELATION_CONFIG,
           "combine_nfl_adjustment_config.json": ADJUSTMENT_CONFIG}


def load_passed_manifest(path):
    if not path.is_file():
        raise ValueError(f"Required production stage missing: {path}. Run its prerequisite command first.")
    manifest=json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("passed") is not True:
        raise ValueError(f"Upstream stage has not passed: {path}")
    return manifest


def load_translation_inputs(data_dir,output_dir,primary,base_folder,opportunities):
    """Reject stale/modified outputs before linkage; no original research CSV inputs."""
    preparation=output_dir/"features/combine/prepared"
    integrated=output_dir/"features/combine/integrated"
    nfl_folder=base_folder/"profiles"
    prep_path=preparation/"combine_preparation_manifest.json"
    combine_path=integrated/"combine_integration_manifest.json"
    nfl_path=nfl_folder/"nfl_profile_manifest.json"
    prep=load_passed_manifest(prep_path); c=load_passed_manifest(combine_path); n=load_passed_manifest(nfl_path)
    prep_hash=sha256_file(prep_path)
    if c.get("source_lineage",{}).get("preparation_manifest_sha256")!=prep_hash:
        raise ValueError("Integrated Combine profiles are stale; rerun --stage combine-integrated.")
    for name,digest in prep["source_sha256"].items():
        if sha256_file(data_dir/name)!=digest:
            raise ValueError(f"Combine raw source changed: {name}; rebuild Combine profiles.")
    base_manifest=base_folder/"nfl_movement_cache_manifest.json"
    if (not base_manifest.is_file() or sha256_file(base_manifest)!=n.get("base_manifest_sha256") or
            sha256_file(base_folder/"nfl_movement_opportunity_features.csv")!=n.get("base_feature_sha256")):
        raise ValueError("NFL movement profiles no longer match the base run; rerun --stage nfl-profiles.")
    full=read_verified_table(integrated,c,"combine_integrated_player_profiles.csv")
    raw=read_verified_table(integrated,c,"combine_movement_features.csv")
    metadata=primary[COMBINE_METADATA_COLS]
    for table in (full,raw):
        require_unique_keys(table,["nfl_id"],"verified Combine profile")
        a=table[COMBINE_METADATA_COLS].sort_values("nfl_id").reset_index(drop=True)
        b=metadata.sort_values("nfl_id").reset_index(drop=True)
        if not a.equals(b.astype(a.dtypes.to_dict())):
            raise ValueError("Combine profile metadata differs from current eligibility audit.")
    if not full[raw.columns].equals(raw):
        raise ValueError("Combine raw movement features differ from the integrated player table.")
    nfl=read_verified_table(nfl_folder,n,"nfl_movement_player_profiles.csv")
    mapping=read_verified_table(nfl_folder,n,"combine_nfl_movement_mapping.csv")
    reliability=read_verified_table(nfl_folder,n,"nfl_movement_feature_reliability.csv")
    require_unique_keys(nfl,["nfl_id"],"verified NFL movement profile")
    expected=opportunities.groupby("nfl_id").size().rename("expected")
    observed=nfl.set_index("nfl_id")["nfl_total_opportunities"].reindex(expected.index)
    if set(nfl["nfl_id"])!=set(expected.index) or not observed.eq(expected).all():
        raise ValueError("NFL profile opportunity support differs from current base opportunities.")
    for w in (1,2):
        expected=opportunities.loc[opportunities[f"nfl_{w}s_pre_pressure_valid"].eq(True)].groupby("nfl_id").size()
        got=nfl.set_index("nfl_id")[f"nfl_{w}s_pre_pressure_opportunities"]
        if not got.eq(expected.reindex(got.index,fill_value=0)).all():
            raise ValueError(f"NFL profile {w}s pre-pressure support changed.")
    lineage={"combine_integration_manifest_sha256":sha256_file(combine_path),
             "combine_preparation_manifest_sha256":prep_hash,
             "nfl_profile_manifest_sha256":sha256_file(nfl_path),
             "nfl_base_manifest_sha256":sha256_file(base_manifest),
             "nfl_base_feature_sha256":n["base_feature_sha256"]}
    return full,raw,nfl,mapping,reliability,lineage


def build_translation_analysis(full,raw,nfl,mapping,reliability,opportunities):
    print("\nUnadjusted and position/class-adjusted player-level translation")
    tables=build_translation_tables(full,nfl,mapping)
    print("\nSituational translation: median vs P90, matched shotgun and actual NFL alignment (paired player bootstrap)",flush=True)
    tables.update(build_situational_tables(raw,opportunities))
    initial=tables["combine_nfl_initial_relationships.csv"]
    adjusted=tables["combine_nfl_adjusted_relationships.csv"]
    situational=tables["situational_movement_relationships.csv"]
    support=tables["situational_player_profiles.csv"]
    summary=tables["situational_analytical_summary.csv"].set_index("population")
    adj=adjusted.set_index("relationship_id")
    situ=situational.set_index(["relationship_id","population"])
    rel=reliability.set_index(["feature","position_group"])
    counts={"players":len(full),"linked_columns":tables["combine_nfl_analysis_player_profiles.csv"].shape[1],
            "relationships":len(initial),"primary_relationships":int(initial["priority"].eq("primary").sum()),
            "secondary_relationships":int(initial["priority"].eq("secondary").sum()),
            "exploratory_relationships":int(initial["priority"].eq("exploratory").sum()),
            "position_comparisons":len(tables["combine_nfl_position_relationships.csv"]),
            "primary_unadjusted_ci_excluding_zero":int(initial.loc[initial["priority"].eq("primary"),"ci_excludes_zero"].sum()),
            "primary_adjusted_ci_excluding_zero":int(adjusted.loc[adjusted["priority"].eq("primary"),"ci_excludes_zero"].sum()),
            "primary_holm_significant":int(initial.loc[initial["priority"].eq("primary"),"holm_p_below_0p05"].sum()),
            "situational_populations":situational["population"].nunique(),"situational_comparisons":len(situational),
            "situational_player_profiles":len(support),"matched_context_comparisons":len(tables["situational_matched_context.csv"]),
            "paired_p90_difference_ci_excluding_zero":int(situational["difference_ci_excludes_zero"].sum())}
    values={"early_depth_unadjusted":adj.loc[1,"unadjusted_rho"],"early_depth_adjusted":adj.loc[1,"fully_adjusted_rho"],
            "shotgun_iol_initial_movement":situ.loc[(2,"Shotgun IOL"),"median_adjusted_rho"],
            "shotgun_t_initial_movement":situ.loc[(2,"Shotgun T"),"median_adjusted_rho"],
            "all_mean_absolute_median_rho":summary.loc["All opportunities","median_mean_absolute_rho"],
            "shotgun_mean_absolute_median_rho":summary.loc["Shotgun","median_mean_absolute_rho"],
            "wave_reacceleration_adjusted":adj.loc[8,"fully_adjusted_rho"],
            "mirror_reacceleration_adjusted":adj.loc[9,"fully_adjusted_rho"],
            "nfl_reacceleration_split_half":rel.loc[("reacceleration_rate","All"),"split_half_spearman"]}
    # Numeric evidence is generated from results; no hard-coded narrative CSV.
    tables["translation_evidence_summary.csv"]=pd.DataFrame(
        [{"metric":k,"value":v} for k,v in {**counts,**values}.items()])
    return tables,counts,values


def compare_translation_references(tables,reference,*,skip=False):
    checks,differences=[],[]
    for name,keys in REFERENCE_KEYS.items():
        path=reference/name
        ref=None if skip or not path.is_file() else pd.read_csv(path,low_memory=False,float_precision="round_trip")
        report,diff=compare_keyed_tables(tables[name],ref,name,keys,skip=skip,strict_schema=True)
        checks.extend(report.to_dict("records")); differences.extend(diff.to_dict("records"))
    for name,config in CONFIGS.items():
        path=reference/name
        if skip or not path.is_file():
            checks.append({"dataset":name,"check":"reference_file","status":"NOT_CHECKED","mismatches":None,
                           "detail":"Skipped" if skip else "Historical export unavailable"})
            continue
        original=json.loads(path.read_text(encoding="utf-8"))
        for field in sorted(set(original)|set(config)):
            x,y=config.get(field),original.get(field)
            equal=field in config and field in original and x==y
            checks.append({"dataset":name,"check":field,"status":"PASS" if equal else "MISMATCH",
                           "mismatches":int(not equal),"detail":""})
            if not equal:
                differences.append({"dataset":name,"key":"configuration","field":field,"reference":str(y),"reproduced":str(x)})
    return pd.DataFrame(checks),pd.DataFrame(differences,columns=["dataset","key","field","reference","reproduced"])


def run_translation(data_dir,output_dir,primary,base_folder,opportunities,folder: Path,reference: Path,skip_reference=False):
    full,raw,nfl,mapping,reliability,lineage=load_translation_inputs(data_dir,output_dir,primary,base_folder,opportunities)
    tables,counts,values=build_translation_analysis(full,raw,nfl,mapping,reliability,opportunities)
    print("\nMOVEMENT TRANSLATION PARITY")
    anchors=anchor_table(counts,TRANSLATION_COUNT_ANCHORS)
    rounded=[]
    print("\nE04: original translation/sensitivity evidence")
    for metric,expected in TRANSLATION_ROUNDED_ANCHORS.items():
        actual=float(values[metric])
        status="PASS" if np.isfinite(actual) and round(actual,3)==expected else "MISMATCH"
        print(f"[{status}] {metric}: {actual:.6f} (original rounded {expected:.3f})")
        rounded.append({"metric":metric,"reproduced":actual,"original":expected,"status":status})
    anchors=pd.concat([anchors,pd.DataFrame(rounded)],ignore_index=True)
    print("\nAdjusted movement relationships (player-level, pointwise intervals)")
    print(tables["combine_nfl_adjusted_relationships.csv"][["comparison_domain","priority","players","fully_adjusted_rho",
                                                          "ci_lower","ci_upper"]].round(3).to_string(index=False))
    parity,diff=compare_translation_references(tables,reference,skip=skip_reference)
    print("\nHISTORICAL ROW-LEVEL AND CONFIGURATION CHECKS")
    for name,g in parity.groupby("dataset",sort=False):
        status="MISMATCH" if g["status"].eq("MISMATCH").any() else "NOT_CHECKED" if g["status"].eq("NOT_CHECKED").any() else "PASS"
        print(f"[{status}] {name}: {g['status'].eq('PASS').sum()}/{len(g)} checks passed")
        if status=="MISMATCH":
            print(g.loc[g["status"].eq("MISMATCH"),["check","mismatches"]].to_string(index=False))
    tables.update({"translation_parity_counts.csv":anchors,"translation_reference_parity.csv":parity,
                   "translation_reference_differences.csv":diff})
    manifest_name="translation_manifest.json"
    for name in [*tables,*CONFIGS,manifest_name]:
        if (folder/name).is_symlink():
            raise ValueError(f"Refusing to write through symlink: {folder/name}")
    write_tables(folder,tables)
    for name,config in CONFIGS.items():
        (folder/name).write_text(json.dumps(config,indent=2)+"\n",encoding="utf-8")
    ok=not anchors["status"].eq("MISMATCH").any() and not parity["status"].eq("MISMATCH").any()
    manifest={"source_notebook":"07_combine_to_nfl_movement_analysis.ipynb","source_cells":[1,2,3,4],
              "source_lineage":lineage,"versions":{"python":sys.version.split()[0],"pandas":pd.__version__,"numpy":np.__version__},
              "correlation_config":CORRELATION_CONFIG,"adjustment_config":ADJUSTMENT_CONFIG,
              "situational_config":SITUATIONAL_CONFIG,"situational_relationships":SITUATIONAL_RELATIONSHIPS,
              "position_scope":"Overall adjustment: Combine metadata IOL/T; situational restriction: actual NFL alignment; situational adjustment: Combine metadata C/G/T and draft class",
              "uncertainty":"Player-level pointwise bootstrap intervals; Holm p-values within priority; exploratory subgroup/situational comparisons are not confirmatory",
              "output_sha256":{name:sha256_file(folder/name) for name in [*tables,*CONFIGS]},
              "historical_reference_checks":parity["status"].value_counts().to_dict(),"passed":bool(ok)}
    (folder/manifest_name).write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    print(f"\nMovement translation exports: {folder}")
    if parity["status"].eq("NOT_CHECKED").any():
        print("Some historical references not checked; see parity CSV.")
    print(f"{'PASS' if ok else 'MISMATCH'}: Combine-to-NFL movement translation.")
    return ok
