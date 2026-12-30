"""Run PassPro Mirror from shared Combine frames and audit the original exports."""

import json
from pathlib import Path

import pandas as pd

from config import (
    MIRROR_CONFIG, MIRROR_FEATURE_CONFIG, MIRROR_VALIDATION_CONFIG,
    MIRROR_CANDIDATE_FEATURES, MIRROR_SELECTED_FEATURES, MIRROR_SELECTED_LIBRARY,
    MIRROR_SCENARIOS, MIRROR_ANCHORS,
)
from src.data_validation import compare_keyed_tables, require_unique_keys
from src.features.combine.passpro_mirror import (
    prepare_mirror_phases, segment_mirror_recordings, extract_mirror_recording_features,
)
from src.features.combine.mirror_validation import (
    summarize_mirror_candidates, compute_mirror_onset_sensitivity, compute_mirror_sensitivity,
    build_mirror_feature_validation, build_mirror_dictionary, build_mirror_player_exports,
    build_selected_scenario_profiles,
)
from src.features.combine.stages import sha256_file

REFERENCE_KEYS = {
    "passpro_mirror_recording_features.csv": ["recording_id"],
    "passpro_mirror_player_features.csv": ["nfl_id"],
    "passpro_mirror_feature_dictionary.csv": ["feature"],
    "passpro_mirror_onset_sensitivity.csv": ["feature", "alternative"],
    "passpro_mirror_feature_sensitivity.csv": ["scenario", "feature"],
    "passpro_mirror_scenario_summary.csv": ["scenario"],
    "passpro_mirror_selected_scenario_profiles.csv": ["recording_id", "scenario"],
    "passpro_mirror_segments.csv": ["recording_id"],
    "passpro_mirror_candidate_summary.csv": ["feature"],
    "passpro_mirror_quality_summary.csv": ["index"],
    "passpro_mirror_year_coverage.csv": ["index"],
    # Additional independent references available in the original local output tree.
    "passpro_mirror_player_year_percentiles.csv": ["nfl_id"],
    "passpro_mirror_lateral_runs.csv": ["recording_id", "start_idx"],
    "passpro_mirror_reversal_events.csv": ["recording_id", "transition_time_s"],
    "passpro_mirror_feature_validation.csv": ["feature"],
    "passpro_mirror_position_coverage.csv": ["index"],
}


def build_mirror_tables(movement):
    """Reproduce original phase/event features and the nine prespecified scenarios."""
    phase_frames = prepare_mirror_phases(movement)
    frames, segments = segment_mirror_recordings(phase_frames)
    features, runs, events = extract_mirror_recording_features(frames, segments)
    if events.empty:
        raise ValueError("No Mirror lateral reversals detected; inspect source tracking.")
    require_unique_keys(features, ["nfl_id"], "Mirror player population")
    profiles, sensitivity, scenario_summary = compute_mirror_sensitivity(phase_frames, segments, features, events)
    validation = build_mirror_feature_validation(features, sensitivity)
    dictionary = build_mirror_dictionary(validation)
    player, percentiles, quality = build_mirror_player_exports(features, dictionary)
    selected_scenarios = build_selected_scenario_profiles(profiles, features)
    require_unique_keys(player, ["nfl_id"], "Mirror player export")
    require_unique_keys(selected_scenarios, ["recording_id", "scenario"], "Mirror scenario profiles")
    if set(player["nfl_id"]) != set(features["nfl_id"]):
        raise ValueError("Mirror player export changed recording membership.")
    if len(selected_scenarios) != len(features) * len(MIRROR_SCENARIOS):
        raise ValueError("Mirror scenario profiles changed recording membership.")
    exported = dictionary["exported_column"].tolist()
    counts = {
        "players": len(player), "recordings": len(features), "frames": len(frames),
        "valid_segmentations": int(features["valid_segmentation"].sum()),
        "recording_feature_columns": features.shape[1],
        "candidate_features": len(MIRROR_CANDIDATE_FEATURES),
        "selected_features": len(MIRROR_SELECTED_FEATURES),
        "lateral_runs": len(runs), "reversal_events": len(events),
        "onset_sensitive_players": int(player["mirror_onset_sensitive_flag"].sum()),
        "terminal_sensitive_players": int(player["mirror_terminal_sensitive_flag"].sum()),
        "low_event_support_players": int(player["mirror_low_event_support_flag"].sum()),
        "finish_not_reached_players": int(player["mirror_finish_not_reached_flag"].sum()),
        "long_recording_players": int(player["mirror_long_recording_flag"].sum()),
        "invalid_segmentation_players": int(player["mirror_invalid_segmentation_flag"].sum()),
        "low_motion_coverage_players": int(player["mirror_low_motion_coverage_flag"].sum()),
        "complete_selected_players": int(player[exported].notna().all(axis=1).sum()),
        "sensitivity_scenarios": len(scenario_summary), "sensitivity_rows": len(sensitivity),
        "selected_scenario_rows": len(selected_scenarios),
    }
    onset = compute_mirror_onset_sensitivity(features)
    counts["onset_sensitivity_rows"] = len(onset)
    year_coverage = features.groupby("draft_year")[MIRROR_SELECTED_FEATURES].count().T.reset_index()
    year_coverage.columns = year_coverage.columns.map(str)
    position_coverage = features.groupby("nfl_position")[MIRROR_SELECTED_FEATURES].count().T.reset_index()
    tables = {
        "passpro_mirror_segmented_frames.csv": frames,
        "passpro_mirror_segments.csv": segments,
        "passpro_mirror_lateral_runs.csv": runs,
        "passpro_mirror_reversal_events.csv": events,
        "passpro_mirror_recording_features.csv": features,
        "passpro_mirror_player_features.csv": player,
        "passpro_mirror_player_year_percentiles.csv": percentiles,
        "passpro_mirror_feature_dictionary.csv": dictionary,
        "passpro_mirror_candidate_summary.csv": summarize_mirror_candidates(features),
        "passpro_mirror_feature_validation.csv": validation,
        "passpro_mirror_onset_sensitivity.csv": onset,
        "passpro_mirror_feature_sensitivity.csv": sensitivity,
        "passpro_mirror_scenario_summary.csv": scenario_summary,
        "passpro_mirror_selected_scenario_profiles.csv": selected_scenarios,
        "passpro_mirror_year_coverage.csv": year_coverage,
        "passpro_mirror_position_coverage.csv": position_coverage,
        "passpro_mirror_quality_summary.csv": quality,
    }
    return tables, counts


def build_mirror_config(dictionary, eligible_players):
    """Preserve the original documented configuration and selection metadata."""
    return {
        "drill": "PassPro Mirror",
        # Original metadata field (actual source notebook filename in the stage manifest).
        "notebook": "04_passpro_mirror_features.ipynb",
        "eligible_players": int(eligible_players),
        "segmentation_config": MIRROR_CONFIG, "feature_config": MIRROR_FEATURE_CONFIG,
        "validation_config": MIRROR_VALIDATION_CONFIG, "sensitivity_scenarios": MIRROR_SCENARIOS,
        "selected_feature_library": MIRROR_SELECTED_LIBRARY,
        "selected_feature_rename_map": dict(zip(dictionary["feature"], dictionary["exported_column"])),
        "primary_features": dictionary.loc[dictionary["priority"].eq("primary"), "exported_column"].tolist(),
        "secondary_features": dictionary.loc[dictionary["priority"].eq("secondary"), "exported_column"].tolist(),
        "excluded_candidate_features": [f for f in MIRROR_CANDIDATE_FEATURES if f not in MIRROR_SELECTED_FEATURES],
        "interpretation_notes": [
            "Feature selection is independent of NFL outcomes.",
            "Longitudinal control is an observed movement characteristic, not a technique grade.",
            "Reversal timing is not reaction time.",
            "Directional imbalance is not confirmed physical asymmetry.",
            "Sensitivity testing does not establish test-retest reliability.",
            "Within-year percentiles are descriptive and must not introduce held-out information during predictive evaluation.",
            "Reacceleration is a provisional primary feature because of borderline within-class sensitivity.",
        ],
    }


def compare_mirror_references(tables, feature_config, reference, *, skip=False):
    checks, differences = [], []
    for name, keys in REFERENCE_KEYS.items():
        path = reference / name
        ref = None if skip or not path.is_file() else pd.read_csv(path, low_memory=False, float_precision="round_trip")
        report, diff = compare_keyed_tables(tables[name], ref, name, keys, skip=skip, strict_schema=True)
        checks.extend(report.to_dict("records"))
        differences.extend(diff.to_dict("records"))
    name = "passpro_mirror_feature_config.json"
    path = reference / name
    if skip or not path.is_file():
        checks.append({"dataset": name, "check": "reference_file", "status": "NOT_CHECKED",
                       "mismatches": None, "detail": "Skipped" if skip else "Historical export unavailable"})
    else:
        original = json.loads(path.read_text(encoding="utf-8"))
        for field in sorted(set(original) | set(feature_config)):
            actual, expected = feature_config.get(field), original.get(field)
            equal = field in original and field in feature_config and actual == expected
            checks.append({"dataset": name, "check": field, "status": "PASS" if equal else "MISMATCH",
                           "mismatches": int(not equal), "detail": ""})
            if not equal:
                differences.append({"dataset": name, "key": "configuration", "field": field,
                                    "reference": str(expected), "reproduced": str(actual)})
    return pd.DataFrame(checks), pd.DataFrame(
        differences, columns=["dataset", "key", "field", "reference", "reproduced"],
    )


def run_passpro_mirror(movement, folder: Path, reference: Path, prep_manifest: Path, *, skip_reference=False):
    tables, counts = build_mirror_tables(movement)
    dictionary = tables["passpro_mirror_feature_dictionary.csv"]
    feature_config = build_mirror_config(dictionary, movement["nfl_id"].nunique())
    print("\nPASSPRO MIRROR PARITY")
    anchors = []
    for name, expected in MIRROR_ANCHORS.items():
        actual = counts[name]
        status = "PASS" if actual == expected else "MISMATCH"
        print(f"[{status}] {name}: {actual:,} (original {expected:,})")
        anchors.append({"metric": name, "reproduced": actual, "original": expected, "status": status})
    print("\nSelected feature coverage and sensitivity")
    print(dictionary[["feature", "priority", "valid_players", "reversal_minimum_within_year_rho",
                      "boundary_minimum_within_year_rho"]].round(3).to_string(index=False))
    parity, diff = compare_mirror_references(tables, feature_config, reference, skip=skip_reference)
    print("\nHISTORICAL ROW-LEVEL AND CONFIGURATION CHECKS")
    for name, group in parity.groupby("dataset", sort=False):
        status = "MISMATCH" if group["status"].eq("MISMATCH").any() else (
            "NOT_CHECKED" if group["status"].eq("NOT_CHECKED").any() else "PASS"
        )
        print(f"[{status}] {name}: {group['status'].eq('PASS').sum()}/{len(group)} checks passed")
    anchor_table = pd.DataFrame(anchors)
    tables.update({
        "passpro_mirror_parity_counts.csv": anchor_table,
        "passpro_mirror_reference_parity.csv": parity,
        "passpro_mirror_reference_differences.csv": diff,
    })
    config_name = "passpro_mirror_feature_config.json"
    for name in [*tables, config_name, "passpro_mirror_manifest.json"]:
        if (folder / name).is_symlink():
            raise ValueError(f"Refusing to write through symlink: {folder / name}")
    for name, table in tables.items():
        table.to_csv(folder / name, index=False)
    (folder / config_name).write_text(json.dumps(feature_config, indent=2) + "\n", encoding="utf-8")
    ok = not anchor_table["status"].eq("MISMATCH").any() and not parity["status"].eq("MISMATCH").any()
    manifest = {
        "source_notebook": "04_pass_pro_mirror_features.ipynb",
        "source_cells": [2, 3, 4, 5],
        "preparation_manifest_sha256": sha256_file(prep_manifest),
        "segment_config": MIRROR_CONFIG, "feature_config": MIRROR_FEATURE_CONFIG,
        "validation_config": MIRROR_VALIDATION_CONFIG, "sensitivity_scenarios": MIRROR_SCENARIOS,
        "output_sha256": {name: sha256_file(folder / name) for name in [*tables, config_name]},
        "historical_reference_checks": parity["status"].value_counts().to_dict(),
        "passed": bool(ok),
    }
    (folder / "passpro_mirror_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\nPassPro Mirror exports: {folder}")
    if parity["status"].eq("NOT_CHECKED").any():
        print("Some historical references not checked; see parity CSV.")
    print(f"{'PASS' if ok else 'MISMATCH'}: PassPro Mirror features.")
    return ok
