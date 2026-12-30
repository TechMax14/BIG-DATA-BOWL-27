"""Run Five-Yard Wave from shared Combine frames; independently audit archived exports."""

import json
from pathlib import Path

import pandas as pd

from config import (
    WAVE_CONFIG, WAVE_SEGMENT_CONFIG, WAVE_FEATURE_CONFIG, WAVE_VALIDATION_CONFIG,
    WAVE_CANDIDATE_FEATURES, WAVE_SELECTED_FEATURES, WAVE_ANCHORS, WAVE_REVERSAL_SCENARIOS,
)
from src.data_validation import compare_keyed_tables, require_unique_keys
from src.features.combine.five_yard_wave import (
    prepare_wave_phases, segment_wave_recordings, extract_wave_events,
    attach_reversal_counts, extract_wave_recording_features,
)
from src.features.combine.wave_validation import (
    compute_onset_sensitivity, compute_reversal_sensitivity, compute_sprint_sensitivity,
    build_wave_feature_validation, build_wave_dictionary, build_wave_player_exports,
)
from src.features.combine.stages import sha256_file

REFERENCE_KEYS = {
    "five_yard_wave_recording_features.csv": ["recording_id"],
    "five_yard_wave_player_features.csv": ["nfl_id"],
    "five_yard_wave_feature_dictionary.csv": ["feature"],
    "five_yard_wave_onset_sensitivity.csv": ["feature", "alternative", "subset"],
    "five_yard_wave_reversal_sensitivity.csv": ["scenario", "feature"],
    "five_yard_wave_sprint_sensitivity.csv": ["backtrack_threshold", "feature"],
    # Available locally in the original Wave output tree; optional independent checks.
    "five_yard_wave_player_year_percentiles.csv": ["nfl_id"],
    "five_yard_wave_segments.csv": ["recording_id"],
    "five_yard_wave_axis_runs.csv": ["recording_id", "axis", "start_idx"],
    "five_yard_wave_reversal_events.csv": ["recording_id", "axis", "transition_time_s"],
    "five_yard_wave_sprint_scenarios.csv": ["recording_id", "backtrack_threshold"],
    "five_yard_wave_feature_validation.csv": ["feature"],
    "five_yard_wave_year_coverage.csv": ["feature"],
    "five_yard_wave_position_coverage.csv": ["feature"],
}


def build_wave_tables(movement):
    """Preserve all Wave recordings; derive phases, events, features and sensitivity."""
    phase_frames, phase_summary = prepare_wave_phases(movement)
    frames, segments = segment_wave_recordings(phase_frames, phase_summary)
    runs, events = extract_wave_events(frames)
    if events.empty:
        raise ValueError("No Wave directional reversals detected; inspect raw movement.")
    segments = attach_reversal_counts(segments, events)
    features = extract_wave_recording_features(frames, segments, events)
    require_unique_keys(features, ["nfl_id"], "Wave player population")
    if len(frames) != len(phase_frames) or set(features["recording_id"]) != set(phase_summary["recording_id"]):
        raise ValueError("Wave segmentation changed frame or recording population.")
    onset = compute_onset_sensitivity(features)
    reversal, reversal_stability = compute_reversal_sensitivity(frames, features)
    sprint_scenarios, sprint = compute_sprint_sensitivity(phase_frames, segments)
    validation = build_wave_feature_validation(features, reversal_stability)
    dictionary = build_wave_dictionary(validation, sprint)
    player, percentiles = build_wave_player_exports(features, sprint_scenarios)
    require_unique_keys(player, ["nfl_id"], "Wave player export")
    if set(player["nfl_id"]) != set(features["nfl_id"]):
        raise ValueError("Wave player export changed cohort membership.")
    counts = {
        "players": len(player), "recordings": len(features), "frames": len(frames),
        "valid_segmentations": int(features["valid_segmentation"].sum()),
        "recording_feature_columns": features.shape[1],
        "candidate_features": len(WAVE_CANDIDATE_FEATURES),
        "selected_features": len(WAVE_SELECTED_FEATURES),
        "axis_runs": len(runs), "reversal_events": len(events),
        "lateral_reversal_events": int(events["axis"].eq("lateral").sum()),
        "longitudinal_reversal_events": int(events["axis"].eq("longitudinal").sum()),
        "onset_sensitive_players": int(player["wave_onset_sensitive_flag"].sum()),
        "lateral_low_event_support_players": int(player["wave_lateral_low_event_support"].sum()),
        "longitudinal_low_event_support_players": int(player["wave_longitudinal_low_event_support"].sum()),
        "sprint_boundary_sensitive_players": int(player["wave_sprint_boundary_sensitive_flag"].sum()),
        "longitudinal_braking_valid_players": int(player["wave_longitudinal_braking_rate_median"].notna().sum()),
        "longitudinal_reacceleration_valid_players": int(player["wave_longitudinal_reacceleration_rate_median"].notna().sum()),
        "reversal_sensitivity_rows": len(reversal), "onset_sensitivity_rows": len(onset),
        "sprint_sensitivity_rows": len(sprint), "sprint_scenario_rows": len(sprint_scenarios),
    }
    year_coverage = features.groupby("draft_year")[WAVE_SELECTED_FEATURES].count().T.rename_axis("feature").reset_index()
    year_coverage.columns = year_coverage.columns.map(str)
    position_coverage = features.groupby("nfl_position")[WAVE_SELECTED_FEATURES].count().T.rename_axis("feature").reset_index()
    tables = {
        "five_yard_wave_segmented_frames.csv": frames,
        "five_yard_wave_segments.csv": segments,
        "five_yard_wave_axis_runs.csv": runs,
        "five_yard_wave_reversal_events.csv": events,
        "five_yard_wave_recording_features.csv": features,
        "five_yard_wave_player_features.csv": player,
        "five_yard_wave_player_year_percentiles.csv": percentiles,
        "five_yard_wave_feature_dictionary.csv": dictionary,
        "five_yard_wave_onset_sensitivity.csv": onset,
        "five_yard_wave_reversal_sensitivity.csv": reversal,
        "five_yard_wave_sprint_sensitivity.csv": sprint,
        "five_yard_wave_sprint_scenarios.csv": sprint_scenarios,
        "five_yard_wave_feature_validation.csv": validation,
        "five_yard_wave_year_coverage.csv": year_coverage,
        "five_yard_wave_position_coverage.csv": position_coverage,
    }
    return tables, counts


def build_wave_config(player, dictionary):
    """Original export configuration built from the fixed definition and actual support."""
    return {
        "drill": "5Yard Wave", "players": int(player["nfl_id"].nunique()), "recordings": len(player),
        "candidate_features": WAVE_CANDIDATE_FEATURES, "selected_features": WAVE_SELECTED_FEATURES,
        "primary_features": dictionary.loc[dictionary["priority"].eq("primary"), "feature"].tolist(),
        "secondary_features": dictionary.loc[dictionary["priority"].eq("secondary"), "feature"].tolist(),
        "segmentation_config": WAVE_SEGMENT_CONFIG, "feature_config": WAVE_FEATURE_CONFIG,
        "validation_config": WAVE_VALIDATION_CONFIG,
        "quality_flag_thresholds": {"minimum_axis_events": 2, "sprint_boundary_range_s": 0.5},
        "methodological_notes": [
            "One recording per player.",
            "No players or recordings excluded.",
            "No missing feature values imputed.",
            "No NFL outcomes used for candidate selection.",
            "Percentiles describe relative standing within draft class.",
            "Higher percentile means higher raw value, not necessarily better.",
            "Within-class normalization does not guarantee comparable conditions.",
            "Reversal frequency is not direct reaction time.",
            "Recording-relative movement is not confirmed get-up ability.",
            "Sensitivity tests do not establish test-retest reliability.",
            "Reversal and sprint boundary sensitivity tested separately.",
            "Candidate selections remain provisional until integration.",
        ],
    }


def compare_wave_references(tables, feature_config, reference, *, skip=False):
    checks, differences = [], []
    for name, keys in REFERENCE_KEYS.items():
        path = reference / name
        ref = None if skip or not path.is_file() else pd.read_csv(path, low_memory=False, float_precision="round_trip")
        report, diff = compare_keyed_tables(tables[name], ref, name, keys, skip=skip, strict_schema=True)
        checks.extend(report.to_dict("records"))
        differences.extend(diff.to_dict("records"))
    name = "five_yard_wave_feature_config.json"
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


def run_five_yard_wave(movement, folder: Path, reference: Path, prep_manifest: Path, *, skip_reference=False):
    tables, counts = build_wave_tables(movement)
    dictionary = tables["five_yard_wave_feature_dictionary.csv"]
    feature_config = build_wave_config(tables["five_yard_wave_player_features.csv"], dictionary)
    print("\nFIVE-YARD WAVE PARITY")
    anchors = []
    for name, expected in WAVE_ANCHORS.items():
        actual = counts[name]
        status = "PASS" if actual == expected else "MISMATCH"
        print(f"[{status}] {name}: {actual:,} (original {expected:,})")
        anchors.append({"metric": name, "reproduced": actual, "original": expected, "status": status})
    print("\nSelected feature coverage and sensitivity")
    print(dictionary[["feature", "priority", "valid_players", "minimum_spearman",
                      "sprint_boundary_minimum_spearman"]].round(3).to_string(index=False))
    parity, diff = compare_wave_references(tables, feature_config, reference, skip=skip_reference)
    print("\nHISTORICAL ROW-LEVEL AND CONFIGURATION CHECKS")
    for name, group in parity.groupby("dataset", sort=False):
        status = "MISMATCH" if group["status"].eq("MISMATCH").any() else (
            "NOT_CHECKED" if group["status"].eq("NOT_CHECKED").any() else "PASS"
        )
        print(f"[{status}] {name}: {group['status'].eq('PASS').sum()}/{len(group)} checks passed")
    anchor_table = pd.DataFrame(anchors)
    tables.update({
        "five_yard_wave_parity_counts.csv": anchor_table,
        "five_yard_wave_reference_parity.csv": parity,
        "five_yard_wave_reference_differences.csv": diff,
    })
    config_name = "five_yard_wave_feature_config.json"
    for name in [*tables, config_name, "five_yard_wave_manifest.json"]:
        if (folder / name).is_symlink():
            raise ValueError(f"Refusing to write through symlink: {folder / name}")
    for name, table in tables.items():
        table.to_csv(folder / name, index=False)
    (folder / config_name).write_text(json.dumps(feature_config, indent=2) + "\n", encoding="utf-8")
    ok = not anchor_table["status"].eq("MISMATCH").any() and not parity["status"].eq("MISMATCH").any()
    manifest = {
        "source_notebook": "03_five_yard_wave_features.ipynb",
        "source_cells": [2, 3, 4, 5, 6],
        "preparation_manifest_sha256": sha256_file(prep_manifest),
        "phase_config": WAVE_CONFIG,
        "segment_config": WAVE_SEGMENT_CONFIG,
        "feature_config": WAVE_FEATURE_CONFIG,
        "validation_config": WAVE_VALIDATION_CONFIG,
        "reversal_scenarios": WAVE_REVERSAL_SCENARIOS,
        "output_sha256": {name: sha256_file(folder / name) for name in [*tables, config_name]},
        "historical_reference_checks": parity["status"].value_counts().to_dict(),
        "passed": bool(ok),
    }
    (folder / "five_yard_wave_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\nFive-Yard Wave exports: {folder}")
    if parity["status"].eq("NOT_CHECKED").any():
        print("Some historical references not checked; see parity CSV.")
    print(f"{'PASS' if ok else 'MISMATCH'}: Five-Yard Wave features.")
    return ok
