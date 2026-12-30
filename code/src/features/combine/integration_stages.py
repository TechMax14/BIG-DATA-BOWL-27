"""Run Combine integration from freshly written, verified production stage outputs."""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    COMBINE_METADATA_COLS, INTEGRATION_DRILL_SOURCES, INTEGRATION_CONFIG,
    INTEGRATION_ANCHORS, INTEGRATION_CLASS_REVIEW_THRESHOLD,
    INTEGRATION_MIN_CLASS_PAIR_PLAYERS,
)
from src.data_validation import compare_keyed_tables
from src.features.combine.integration import build_integrated_tables
from src.features.combine.stages import sha256_file

REFERENCE_KEYS = {
    "combine_integrated_player_profiles.csv": ["nfl_id"],
    "combine_movement_features.csv": ["nfl_id"],
    "combine_movement_year_percentiles.csv": ["nfl_id"],
    "combine_movement_feature_dictionary.csv": ["integrated_feature"],
    "combine_nfl_exploration_shortlist.csv": ["integrated_feature"],
    "combine_nfl_shortlist_player_profiles.csv": ["nfl_id"],
    "combine_movement_coverage_summary.csv": ["source_drill"],
    "combine_movement_cohort_summary.csv": ["draft_year", "nfl_position"],
    "combine_movement_position_medians.csv": ["integrated_feature"],
    "combine_movement_position_percentiles.csv": ["integrated_feature"],
    "combine_movement_class_review.csv": ["integrated_feature"],
    "combine_feature_relationships.csv": ["feature_a", "feature_b"],
    "combine_targeted_relationships.csv": ["comparison"],
    "combine_source_validation.csv": ["integrated_feature"],
}


def read_verified_table(folder, manifest, filename):
    """Validate a generated artifact before using the original CSV parsing method."""
    path = folder / filename
    expected = manifest.get("output_sha256", {}).get(filename)
    if not expected or sha256_file(path) != expected:
        raise ValueError(f"Production artifact fingerprint mismatch: {path}")
    # The integration notebook used default pandas CSV float parsing. Near-tied
    # floating-point values can rank differently with float_precision='round_trip'.
    table = pd.read_csv(path)
    if sha256_file(path) != expected:
        raise ValueError(f"Production artifact changed during read: {path}")
    return table


def load_production_inputs(prep_folder, drill_folders):
    """Require successful preparation and all three drills with matching provenance."""
    prep_path = prep_folder / "combine_preparation_manifest.json"
    prep_hash = sha256_file(prep_path)
    prep = json.loads(prep_path.read_text(encoding="utf-8"))
    if prep.get("passed") is not True:
        raise ValueError("Combine preparation has not passed the parity gate.")
    profiles = read_verified_table(prep_folder, prep, "ol_profiles.csv")
    members = profiles[["nfl_id", "draft_year"]].sort_values(["nfl_id", "draft_year"]).astype(int).values.tolist()
    if members != prep.get("cohort_members"):
        raise ValueError("Prepared profile membership differs from its manifest.")
    players, dictionaries, lineage = {}, {}, {}
    for prefix, cfg in INTEGRATION_DRILL_SOURCES.items():
        folder = drill_folders[prefix]
        stem = cfg["file_prefix"]
        path = folder / f"{stem}_manifest.json"
        digest = sha256_file(path)
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest.get("passed") is not True or manifest.get("preparation_manifest_sha256") != prep_hash:
            raise ValueError(f"{prefix}: failed or stale Combine drill manifest.")
        player_name = f"{stem}_player_features.csv"
        dictionary_name = f"{stem}_feature_dictionary.csv"
        players[prefix] = read_verified_table(folder, manifest, player_name)
        dictionaries[prefix] = read_verified_table(folder, manifest, dictionary_name)
        if sha256_file(path) != digest:
            raise ValueError(f"{prefix}: drill manifest changed during read.")
        lineage[prefix] = {
            "manifest_sha256": digest,
            "player_table_sha256": manifest["output_sha256"][player_name],
            "dictionary_sha256": manifest["output_sha256"][dictionary_name],
            "historical_reference_checks": manifest.get("historical_reference_checks"),
        }
    if sha256_file(prep_path) != prep_hash:
        raise ValueError("Preparation manifest changed during integration.")
    return profiles, players, dictionaries, {
        "preparation_manifest_sha256": prep_hash,
        "prepared_profile_sha256": prep["output_sha256"]["ol_profiles.csv"],
        "drills": lineage,
    }


def build_integration_config(tables):
    """Original analytical metadata, with production source paths and current timestamp."""
    raw = tables["combine_movement_features.csv"]
    dictionary = tables["combine_movement_feature_dictionary.csv"]
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "research_stage": "combine_movement_integration_complete",
        "players": len(raw),
        "draft_classes": sorted(raw["draft_year"].astype(int).unique().tolist()),
        "position_counts": {str(p): int(n) for p, n in raw["nfl_position"].value_counts().items()},
        "feature_count": len(dictionary),
        "feature_columns": dictionary["integrated_feature"].tolist(),
        "initial_nfl_exploration_features": tables["combine_nfl_exploration_shortlist.csv"]["integrated_feature"].tolist(),
        "class_review_features": tables["combine_movement_class_review.csv"]["integrated_feature"].tolist(),
        "identifier_columns": COMBINE_METADATA_COLS,
        "research_framework": ["Combine movement capacity", "NFL movement behavior", "NFL pass-protection performance", "Scouting implications"],
        "source_directories": {
            cfg["file_prefix"]: f"features/combine/{cfg['directory']}"
            for cfg in INTEGRATION_DRILL_SOURCES.values()
        },
        "methodological_limitations": [
            "Small player-level cohort of 66 prospects.",
            "Repeated NFL plays are not independent player observations.",
            "Wave drill measurements exhibit substantial draft-class effects.",
            "Pass Rush Drop attempts represent different movement conditions.",
            "Official right/left attempt mapping is unavailable.",
            "Coach stimulus timing is unavailable.",
            "Horizontal tracking does not directly measure footwork or stance.",
            "Movement reversal duration is not reaction time.",
            "Movement magnitude is not inherently beneficial.",
            "Within-class percentiles are descriptive.",
            "NFL movement translation remains unvalidated.",
            "Traditional Combine baseline requires separate verification.",
        ],
        "analytical_decisions": {
            "missing_values_imputed": False, "composite_scores_created": False,
            "outcome_based_feature_selection": False, "all_movement_features_retained": True,
            "shortlist_is_provisional": True, "predictive_preprocessing": "Deferred to model validation",
        },
        # The original export manifest lists only the fourteen historical tables.
        # The production manifest separately fingerprints every generated artifact.
        "exported_datasets": [
            {"file": name, "rows": len(tables[name]), "columns": tables[name].shape[1]}
            for name in REFERENCE_KEYS
        ],
    }


def compare_integration_references(tables, config, reference, *, skip=False):
    checks, differences = [], []
    for name, keys in REFERENCE_KEYS.items():
        path = reference / name
        historic = None if skip or not path.is_file() else pd.read_csv(path, low_memory=False, float_precision="round_trip")
        report, diff = compare_keyed_tables(tables[name], historic, name, keys, skip=skip, strict_schema=True)
        checks.extend(report.to_dict("records"))
        differences.extend(diff.to_dict("records"))
    name = "combine_movement_integration_config.json"
    path = reference / name
    if skip or not path.is_file():
        checks.append({"dataset": name, "check": "reference_file", "status": "NOT_CHECKED",
                       "mismatches": None, "detail": "Skipped" if skip else "Historical export unavailable"})
    else:
        original = json.loads(path.read_text(encoding="utf-8"))
        for field in sorted(set(original) | set(config)):
            # These are deliberate run-specific metadata differences, not analytical checks.
            if field in ("created_utc", "source_directories") and field in original and field in config:
                checks.append({"dataset": name, "check": field, "status": "NOT_APPLICABLE",
                               "mismatches": None, "detail": "Run timestamp or production-relative source paths"})
                continue
            actual, expected = config.get(field), original.get(field)
            if field == "exported_datasets":
                actual = sorted(actual, key=lambda x: x["file"]) if isinstance(actual, list) else actual
                expected = sorted(expected, key=lambda x: x["file"]) if isinstance(expected, list) else expected
            equal = field in original and field in config and actual == expected
            checks.append({"dataset": name, "check": field, "status": "PASS" if equal else "MISMATCH",
                           "mismatches": int(not equal), "detail": ""})
            if not equal:
                differences.append({"dataset": name, "key": "configuration", "field": field,
                                    "reference": str(expected), "reproduced": str(actual)})
    return pd.DataFrame(checks), pd.DataFrame(differences, columns=["dataset", "key", "field", "reference", "reproduced"])


def run_combine_integration(prep_folder, drill_folders, folder: Path, reference: Path, *, skip_reference=False):
    profiles, player_tables, dictionaries, lineage = load_production_inputs(prep_folder, drill_folders)
    tables, counts = build_integrated_tables(profiles, player_tables, dictionaries)
    config = build_integration_config(tables)
    print("\nINTEGRATED COMBINE PARITY")
    anchors = []
    for metric, original in INTEGRATION_ANCHORS.items():
        actual = counts[metric]
        status = "PASS" if actual == original else "MISMATCH"
        print(f"[{status}] {metric}: {actual:,} (original {original:,})")
        anchors.append({"metric": metric, "reproduced": actual, "original": original, "status": status})
    print("\nFeature coverage and class review")
    print(tables["combine_movement_coverage_summary.csv"].round(3).to_string(index=False))
    print("\nE03: cross-drill relationships (descriptive within-class rank correlations)")
    print(tables["combine_cross_drill_summary.csv"].round(3).to_string(index=False))
    parity, differences = compare_integration_references(tables, config, reference, skip=skip_reference)
    print("\nHISTORICAL ROW-LEVEL AND CONFIGURATION CHECKS")
    for name, group in parity.groupby("dataset", sort=False):
        status = "MISMATCH" if group["status"].eq("MISMATCH").any() else (
            "NOT_CHECKED" if group["status"].eq("NOT_CHECKED").any() else "PASS")
        applicable = group.loc[~group["status"].eq("NOT_APPLICABLE")]
        print(f"[{status}] {name}: {applicable['status'].eq('PASS').sum()}/{len(applicable)} applicable checks passed")
    anchor_table = pd.DataFrame(anchors)
    tables.update({
        "combine_integration_parity_counts.csv": anchor_table,
        "combine_integration_reference_parity.csv": parity,
        "combine_integration_reference_differences.csv": differences,
    })
    config_name = "combine_movement_integration_config.json"
    manifest_name = "combine_integration_manifest.json"
    for name in [*tables, config_name, manifest_name]:
        if (folder / name).is_symlink():
            raise ValueError(f"Refusing to write through symlink: {folder / name}")
    for name, table in tables.items():
        table.to_csv(folder / name, index=False)
    (folder / config_name).write_text(json.dumps(config, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    ok = not anchor_table["status"].eq("MISMATCH").any() and not parity["status"].eq("MISMATCH").any()
    manifest = {
        "source_notebook": "05_combine_movement_integration.ipynb",
        "source_cells": [1, 2, 3, 4, 5],
        "source_lineage": lineage,
        "versions": {"python": sys.version.split()[0], "pandas": pd.__version__, "numpy": np.__version__},
        "analytical_config": INTEGRATION_CONFIG,
        "class_review_threshold": INTEGRATION_CLASS_REVIEW_THRESHOLD,
        "minimum_targeted_class_players": INTEGRATION_MIN_CLASS_PAIR_PLAYERS,
        "csv_parser": "pandas.read_csv default floating-point parser, matching original integration",
        "position_scope": "player metadata position, not observed per-opportunity NFL alignment",
        "rank_scope": "descriptive full-class ranks; not held-out predictive inputs",
        "output_sha256": {name: sha256_file(folder / name) for name in [*tables, config_name]},
        "historical_reference_checks": parity["status"].value_counts().to_dict(),
        "passed": bool(ok),
    }
    (folder / manifest_name).write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
    print(f"\nIntegrated Combine exports: {folder}")
    if parity["status"].eq("NOT_CHECKED").any():
        print("Some historical references not checked; see parity CSV.")
    print(f"{'PASS' if ok else 'MISMATCH'}: integrated Combine movement profiles.")
    return ok
