"""Run Pass Rush Drop on freshly prepared Combine frames and compare archived outputs."""

import json
from pathlib import Path

import pandas as pd

from config import (
    DROP_ALIGNMENT_CONFIG, DROP_FEATURE_CONFIG, DROP_FINAL_CANDIDATES,
    DROP_PRIMARY_FEATURES, DROP_SECONDARY_FEATURES, DROP_ALTERNATIVE_FEATURES,
    DROP_DIRECTION_METHODS, DROP_ANCHORS,
)
from src.data_validation import compare_keyed_tables, require_unique_keys
from src.features.combine.drop_review import reconstruct_inspection_review, attach_review_flags
from src.features.combine.pass_rush_drop import (
    align_drop_recordings, extract_drop_recording_features, classify_direction_consensus,
    aggregate_drop_profiles, summarize_direction_methods, build_drop_feature_dictionary,
)
from src.features.combine.stages import sha256_file

REFERENCE_KEYS = {
    "pass_rush_drop_recording_features.csv": ["recording_id"],
    "pass_rush_drop_player_features.csv": ["nfl_id"],
    "pass_rush_drop_player_features_sensitivity.csv": ["nfl_id"],
    "pass_rush_drop_directional_features.csv": ["nfl_id", "direction_method", "direction", "subset"],
    "pass_rush_drop_direction_method_summary.csv": ["method", "draft_year"],
    "pass_rush_drop_recording_review.csv": ["recording_id"],
    "pass_rush_drop_feature_dictionary.csv": ["feature"],
}


def build_drop_tables(movement):
    """Extract raw-derived movement, apply original annotations, aggregate without imputation."""
    aligned, alignment = align_drop_recordings(movement)
    features = extract_drop_recording_features(aligned, alignment)
    review = reconstruct_inspection_review(aligned)
    records = attach_review_flags(features, review)
    records["direction_consensus"] = records.apply(classify_direction_consensus, axis=1)
    require_unique_keys(records, ["recording_id"], "Drop recording export")
    primary, sensitivity, directional = aggregate_drop_profiles(records)
    if len(primary) != records["nfl_id"].nunique() or not primary["nfl_id"].equals(sensitivity["nfl_id"]):
        raise ValueError("Drop aggregation changed player membership.")
    if primary["drop_n_recordings"].sum() != len(records):
        raise ValueError("Drop aggregation changed primary recording count.")
    if sensitivity["drop_n_recordings"].sum() != (~records["sensitivity_flag"]).sum():
        raise ValueError("Drop sensitivity recording count inconsistent.")
    counts = {
        "players": len(primary),
        "recordings": len(records),
        "frames": len(aligned),
        "recording_feature_columns": records.shape[1],
        "candidate_features": len(DROP_FINAL_CANDIDATES),
        "reviewed_recordings": int(records["reviewed_flag"].sum()),
        "onset_sensitive_recordings": int(records["onset_sensitive_flag"].sum()),
        "inspection_sensitive_recordings": int(records["inspection_sensitive_flag"].sum()),
        "sensitivity_flagged_recordings": int(records["sensitivity_flag"].sum()),
        "sensitivity_recordings": int(sensitivity["drop_n_recordings"].sum()),
        "sensitivity_players_with_recordings": int(sensitivity["drop_n_recordings"].gt(0).sum()),
        "directional_rows": len(directional),
        "late_segment_primary_players": int(primary["drop_segment_4to10yd_mean_depth_velocity"].notna().sum()),
        "late_segment_sensitivity_players": int(sensitivity["drop_segment_4to10yd_mean_depth_velocity"].notna().sum()),
    }
    tables = {
        "pass_rush_drop_aligned_frames.csv": aligned,
        "pass_rush_drop_recording_features.csv": records,
        "pass_rush_drop_player_features.csv": primary,
        "pass_rush_drop_player_features_sensitivity.csv": sensitivity,
        "pass_rush_drop_directional_features.csv": directional,
        "pass_rush_drop_direction_method_summary.csv": summarize_direction_methods(records),
        "pass_rush_drop_recording_review.csv": review,
        "pass_rush_drop_feature_dictionary.csv": build_drop_feature_dictionary(primary, sensitivity),
    }
    return tables, counts


def build_feature_config(counts):
    """Reproduce original export config; actual coverage comes from calculated data."""
    return {
        "drill": "Pass Rush Drop",
        "status": "provisional_exploratory_features",
        "players": counts["players"],
        "recordings": counts["recordings"],
        "sensitivity_recordings": counts["sensitivity_recordings"],
        "aggregation": "median",
        "feature_prefix": "drop_",
        "primary_features": DROP_PRIMARY_FEATURES,
        "secondary_features": DROP_SECONDARY_FEATURES,
        "alternative_features": DROP_ALTERNATIVE_FEATURES,
        "missing_value_policy": "preserve",
        "direction_methods": DROP_DIRECTION_METHODS,
        "sensitivity_policy": "Omit onset-sensitive recordings and recordings flagged for sensitivity during targeted inspection",
        "limitations": [
            "Observed coordinate directions are not verified anatomical movement directions.",
            "Pooled features combine different drill conditions.",
            "Movement onset and recording boundaries vary.",
            "Landmarks represent recording-relative depth.",
            "Later movement features have incomplete coverage.",
            "Sensitivity agreement is not test-retest reliability.",
            "No NFL outcomes used for feature selection.",
        ],
    }


def compare_drop_references(tables, feature_config, reference, *, skip=False):
    checks, differences = [], []
    for name, keys in REFERENCE_KEYS.items():
        path = reference / name
        ref = None if skip or not path.is_file() else pd.read_csv(
            path, low_memory=False, float_precision="round_trip",
        )
        report, diff = compare_keyed_tables(tables[name], ref, name, keys, skip=skip, strict_schema=True)
        checks.extend(report.to_dict("records"))
        differences.extend(diff.to_dict("records"))
    # Historical configuration is compared only, never loaded as feature settings.
    name = "pass_rush_drop_feature_config.json"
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


def run_pass_rush_drop(movement, folder: Path, reference: Path, prep_manifest: Path, *, skip_reference=False):
    tables, counts = build_drop_tables(movement)
    feature_config = build_feature_config(counts)
    anchors = []
    print("\nPASS RUSH DROP PARITY")
    for name, expected in DROP_ANCHORS.items():
        actual = counts[name]
        status = "PASS" if actual == expected else "MISMATCH"
        anchors.append({"metric": name, "reproduced": actual, "original": expected, "status": status})
        print(f"[{status}] {name}: {actual:,} (original {expected:,})")
    print("\nCandidate feature coverage and sensitivity")
    dictionary = tables["pass_rush_drop_feature_dictionary.csv"]
    print(dictionary[["feature", "priority", "primary_players", "sensitivity_players",
                      "sensitivity_spearman"]].round(3).to_string(index=False))
    parity, diff = compare_drop_references(tables, feature_config, reference, skip=skip_reference)
    print("\nHISTORICAL ROW-LEVEL AND CONFIGURATION CHECKS")
    for name, group in parity.groupby("dataset", sort=False):
        status = "MISMATCH" if group["status"].eq("MISMATCH").any() else (
            "NOT_CHECKED" if group["status"].eq("NOT_CHECKED").any() else "PASS"
        )
        print(f"[{status}] {name}: {group['status'].eq('PASS').sum()}/{len(group)} checks passed")
    anchor_table = pd.DataFrame(anchors)
    tables.update({
        "pass_rush_drop_parity_counts.csv": anchor_table,
        "pass_rush_drop_reference_parity.csv": parity,
        "pass_rush_drop_reference_differences.csv": diff,
    })
    configs = {
        "pass_rush_drop_feature_config.json": feature_config,
    }
    for name in [*tables, *configs, "pass_rush_drop_manifest.json"]:
        if (folder / name).is_symlink():
            raise ValueError(f"Refusing to write through symlink: {folder / name}")
    for name, table in tables.items():
        table.to_csv(folder / name, index=False)
    for name, obj in configs.items():
        (folder / name).write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    ok = not anchor_table["status"].eq("MISMATCH").any() and not parity["status"].eq("MISMATCH").any()
    manifest = {
        "source_notebook": "02_pass_rush_drop_features.ipynb",
        "source_cells": ["5", "6", "7", "8", "8B", "9", "12", "13"],
        "preparation_manifest_sha256": sha256_file(prep_manifest),
        "alignment_config": DROP_ALIGNMENT_CONFIG,
        "feature_config": DROP_FEATURE_CONFIG,
        "manual_annotation_source": "drop_review.py; original notebook Cells 8 and 8B; guarded recording/player/year/attempt identities",
        "manual_annotation_code_sha256": sha256_file(Path(__file__).with_name("drop_review.py")),
        "output_sha256": {name: sha256_file(folder / name) for name in [*tables, *configs]},
        "historical_reference_checks": parity["status"].value_counts().to_dict(),
        "passed": bool(ok),
    }
    (folder / "pass_rush_drop_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\nPass Rush Drop exports: {folder}")
    if parity["status"].eq("NOT_CHECKED").any():
        print("Some historical references not checked; see parity CSV.")
    print(f"{'PASS' if ok else 'MISMATCH'}: Pass Rush Drop features.")
    return ok
