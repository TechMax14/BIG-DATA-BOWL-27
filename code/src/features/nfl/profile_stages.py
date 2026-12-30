"""Complete audited NFL movement profiles from raw-derived windows and events."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    NFL_PROFILE_ANCHORS, NFL_REVERSAL_CONFIG, NFL_RELIABILITY_CONFIG,
    NFL_PROFILE_MIN_BASE, NFL_PROFILE_MIN_REVERSAL, NFL_WINDOWS, PLAYER_PLAY_KEYS,
)
from src.data_validation import compare_keyed_tables, require_unique_keys
from src.features.nfl.reversals import summarize_reversal_events
from src.features.nfl.player_profiles import (
    PROFILE_GROUPS, build_nfl_feature_dictionary, calculate_movement_reliability, build_profile_tables,
)
from src.features.nfl.stages import write_tables, anchor_table, _file_sha256

EVENT_KEYS = PLAYER_PLAY_KEYS + ["velocity_threshold", "event_start_s"]
REFERENCE_KEYS = {
    **PROFILE_GROUPS,
    "nfl_movement_primary_reversal_events.csv": EVENT_KEYS,
    "nfl_movement_pre_pressure_reversal_events.csv": EVENT_KEYS,
    "nfl_reversal_threshold_summary.csv": ["velocity_threshold"],
    "nfl_reversal_player_support.csv": ["nfl_id"],
    "nfl_movement_feature_reliability.csv": ["feature", "position_group"],
    "nfl_reversal_metric_sensitivity.csv": ["feature", "alternative_threshold"],
    "nfl_movement_reliability_game_splits.csv": ["nfl_id", "season", "game_id"],
    "nfl_movement_feature_dictionary.csv": ["feature"],
    "nfl_movement_final_feature_coverage.csv": ["feature"],
    "combine_nfl_movement_mapping.csv": ["combine_feature", "nfl_feature"],
}


def build_nfl_profile_analysis(features, all_events):
    require_unique_keys(features, PLAYER_PLAY_KEYS, "NFL movement opportunities")
    primary, before, threshold, support = summarize_reversal_events(features, all_events)
    print("\nNFL movement feature split-half reliability (alternating games within player-season)")
    reliability, sensitivity, splits = calculate_movement_reliability(features, all_events, primary)
    dictionary = build_nfl_feature_dictionary(reliability, sensitivity)
    tables = build_profile_tables(features, before, dictionary)
    player = tables["nfl_movement_player_profiles.csv"]
    tables.update({
        "nfl_movement_primary_reversal_events.csv": primary,
        "nfl_movement_pre_pressure_reversal_events.csv": before,
        "nfl_movement_all_threshold_reversal_events.csv": all_events,
        "nfl_reversal_threshold_summary.csv": threshold,
        "nfl_reversal_player_support.csv": support,
        "nfl_movement_feature_reliability.csv": reliability,
        "nfl_reversal_metric_sensitivity.csv": sensitivity,
        "nfl_movement_reliability_game_splits.csv": splits,
        "nfl_movement_feature_dictionary.csv": dictionary,
    })
    original_config = {
        "eligible_players": len(player), "base_opportunities": len(features),
        "pre_pressure_reversal_events": len(before), "observation_windows_s": list(NFL_WINDOWS),
        "primary_reversal_threshold": NFL_REVERSAL_CONFIG["primary_threshold"],
        "minimum_base_profile_observations": NFL_PROFILE_MIN_BASE,
        "minimum_reversal_profile_events": NFL_PROFILE_MIN_REVERSAL,
        "profile_aggregation": "median",
        "feature_priorities": dictionary.groupby("priority")["profile_feature"].apply(list).to_dict(),
        "composite_scores_constructed": False, "outcome_based_feature_selection": False,
    }
    counts = {"players":len(player), "base_opportunities":len(features),
              "valid_2s_opportunities":int(features["nfl_2s_window_valid"].sum()),
              "events_all_thresholds":len(all_events), "pre_pressure_events":len(before),
              "feature_dictionary_rows":len(dictionary), "reliability_rows":len(reliability),
              "threshold_sensitivity_rows":len(sensitivity), "profile_columns":player.shape[1],
              "movement_mappings":len(tables["combine_nfl_movement_mapping.csv"])}
    for row in threshold.itertuples(index=False):
        counts[f"events_threshold_{row.velocity_threshold}"] = row.events
    for minimum, key in [(1,"players_1_event"),(5,"players_5_events"),(10,"players_10_events"),
                         (20,"players_20_events"),(50,"players_50_events")]:
        counts[key] = int(support["pre_pressure_reversal_events"].ge(minimum).sum())
    return tables, counts, original_config


def compare_profile_references(tables, config, reference, *, skip=False):
    checks, differences = [], []
    for name, keys in REFERENCE_KEYS.items():
        path = reference / name
        ref = None if skip or not path.is_file() else pd.read_csv(path, low_memory=False, float_precision="round_trip")
        # Series exported by the exploration notebook has a named player index.
        if ref is not None and name == "nfl_reversal_player_support.csv" and "nfl_id" not in ref:
            ref = ref.rename(columns={ref.columns[0]:"nfl_id"})
        check, diff = compare_keyed_tables(tables[name], ref, name, keys, skip=skip, strict_schema=True)
        checks.extend(check.to_dict("records"))
        differences.extend(diff.to_dict("records"))
    name = "nfl_movement_final_config.json"
    path = reference / name
    if skip or not path.is_file():
        checks.append({"dataset":name,"check":"reference_file","status":"NOT_CHECKED","mismatches":None,
                       "detail":"Skipped" if skip else "Historical export unavailable"})
    else:
        original = json.loads(path.read_text(encoding="utf-8"))
        for field in sorted(set(original)|set(config)):
            x,y = config.get(field),original.get(field)
            same = field in original and field in config and x==y
            checks.append({"dataset":name,"check":field,"status":"PASS" if same else "MISMATCH",
                           "mismatches":int(not same),"detail":""})
            if not same:
                differences.append({"dataset":name,"key":"configuration","field":field,
                                    "reference":str(y),"reproduced":str(x)})
    return pd.DataFrame(checks),pd.DataFrame(differences,columns=["dataset","key","field","reference","reproduced"])


def run_nfl_profiles(features, event_parts, base_folder: Path, folder: Path, reference: Path, skip_reference=False):
    """Validate all player profiles and persist lineage to the successful base run."""
    events = pd.concat(event_parts, ignore_index=True)
    tables, counts, config = build_nfl_profile_analysis(features, events)
    print("\nNFL REVERSAL AND PLAYER PROFILE PARITY")
    anchors = anchor_table(counts, NFL_PROFILE_ANCHORS)
    print("\nThreshold support")
    print(tables["nfl_reversal_threshold_summary.csv"].round(3).to_string(index=False))
    print("\nNFL player feature reliability (actual NFL alignment)")
    print(tables["nfl_movement_feature_dictionary.csv"][[
        "profile_feature","reliability_all","reliability_iol","reliability_t","minimum_threshold_spearman"
    ]].round(3).to_string(index=False))
    parity, diff = compare_profile_references(tables,config,reference,skip=skip_reference)
    print("\nHISTORICAL ROW-LEVEL AND CONFIGURATION CHECKS")
    for name,g in parity.groupby("dataset",sort=False):
        status = "MISMATCH" if g["status"].eq("MISMATCH").any() else "NOT_CHECKED" if g["status"].eq("NOT_CHECKED").any() else "PASS"
        print(f"[{status}] {name}: {g['status'].eq('PASS').sum()}/{len(g)} checks passed")
        if status == "MISMATCH":
            print(g.loc[g["status"].eq("MISMATCH"),["check","mismatches"]].to_string(index=False))
    tables.update({"nfl_profile_parity_counts.csv":anchors,"nfl_profile_reference_parity.csv":parity,
                   "nfl_profile_reference_differences.csv":diff})
    config_name = "nfl_movement_final_config.json"
    manifest_name = "nfl_profile_manifest.json"
    for name in [*tables,config_name,manifest_name]:
        if (folder/name).is_symlink():
            raise ValueError(f"Refusing to write through symlink: {folder/name}")
    write_tables(folder,tables)
    (folder/config_name).write_text(json.dumps(config,indent=2)+"\n",encoding="utf-8")
    ok = not anchors["status"].eq("MISMATCH").any() and not parity["status"].eq("MISMATCH").any()
    parent = base_folder / "nfl_movement_cache_manifest.json"
    parent_manifest = json.loads(parent.read_text(encoding="utf-8"))
    base_name = "nfl_movement_opportunity_features.csv"
    base_hash = _file_sha256(base_folder/base_name)
    if parent_manifest.get("feature_csv_sha256")!=base_hash:
        raise ValueError("Base movement artifacts changed before NFL profile finalization.")
    manifest = {"source_notebook":"06_nfl_movement_exploration.ipynb","source_cells":[7,8,9],
                "versions":{"python":sys.version.split()[0],"pandas":pd.__version__,"numpy":np.__version__},
                "base_manifest_sha256":_file_sha256(parent), "base_feature_sha256":base_hash,
                "reversal_config":NFL_REVERSAL_CONFIG,"reliability_config":NFL_RELIABILITY_CONFIG,
                "position_scope":"actual NFL alignment for split-half reliability",
                "output_sha256":{name:_file_sha256(folder/name) for name in [*tables,config_name]},
                "historical_reference_checks":parity["status"].value_counts().to_dict(),
                "passed":bool(ok)}
    (folder/manifest_name).write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    print(f"\nNFL player profile exports: {folder}")
    if parity["status"].eq("NOT_CHECKED").any():
        print("Some historical references not checked; see parity CSV.")
    print(f"{'PASS' if ok else 'MISMATCH'}: NFL player movement profiles.")
    return ok
