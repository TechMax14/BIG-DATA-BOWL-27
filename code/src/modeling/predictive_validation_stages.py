"""Production paired evaluation and repeated-validation stage entry points."""
import math
import pandas as pd

from config import (PREDICTIVE_EVALUATION_CONFIG, PREDICTIVE_EVALUATION_COMPARISONS,
                    PREDICTIVE_ROBUSTNESS_CONFIG, PREDICTIVE_MODEL_CONFIG, PREDICTIVE_TARGET_CONFIG,
                    DIRECT_PRIMARY_TARGETS, PREDICTIVE_PAIRED_COUNT_ANCHORS,
                    PREDICTIVE_ROBUSTNESS_COUNT_ANCHORS, PREDICTIVE_PAIRED_ROUNDED_ANCHORS,
                    PREDICTIVE_ROBUSTNESS_ROUNDED_ANCHORS)
from src.analysis.direct_effectiveness_stages import report_parity, write_stage, versions
from src.analysis.translation_stages import load_passed_manifest
from src.features.combine.stages import sha256_file
from src.data_validation import compare_keyed_tables
from src.features.nfl.stages import anchor_table
from src.modeling.predictive_stages import (PREP_MANIFEST, MODEL_MANIFEST, load_predictive_handoff,
    compare_references, compare_config_fields)
from src.modeling.predictive_inputs import build_predictive_inputs, PREDICTOR_BLOCKS
from src.modeling.predictive_targets import prepare_target_population
from src.modeling.predictive_models import summarize_primary_models
from src.modeling.predictive_evaluation import evaluate_primary_predictions
from src.modeling.predictive_robustness import run_repeated_predictions, run_fixed_predictions, summarize_robustness

EVALUATION_MANIFEST = "predictive_evaluation_manifest.json"
ROBUSTNESS_MANIFEST = "predictive_robustness_manifest.json"
EVALUATION_KEYS = {
    "paired_player_prediction_errors.csv": ["nfl_id", "target", "comparison"],
    "predictive_paired_evidence.csv": ["target", "comparison"],
    "predictive_subgroup_evidence.csv": ["target", "comparison", "subgroup_type", "subgroup"],
    "predictive_class_rankings.csv": ["target", "model_id", "draft_year"],
    "predictive_ranking_summary.csv": ["target", "model_id"],
    "primary_predictive_evidence.csv": ["target", "comparison"],
}
ROBUSTNESS_KEYS = {
    "repeated_cv_predictions.csv": ["repeat", "nfl_id", "target", "model_id"],
    "repeated_cv_performance.csv": ["repeat", "target", "model_id"],
    "repeated_cv_summary.csv": ["target", "model_id"],
    "repeated_cv_comparisons.csv": ["repeat", "target", "comparison"],
    "repeated_cv_incremental_summary.csv": ["target", "comparison"],
    "fixed_target_predictions.csv": ["nfl_id", "target", "model_id"],
    "fixed_target_performance.csv": ["target", "model_id"],
    "target_sensitivity_summary.csv": ["target", "model_id"],
    "predictive_availability_sensitivity.csv": ["target", "comparison", "testing_availability_group"],
    "predictive_position_contrasts.csv": ["target", "comparison"],
    "predictive_validation_sensitivity.csv": ["target", "comparison", "validation_strategy"],
}


def read_exact_artifact(folder, manifest, name):
    """Recover serialized prediction floats, preserving ties and ranks."""
    path = folder / name
    expected = manifest.get("output_sha256", {}).get(name)
    if not expected or sha256_file(path) != expected:
        raise ValueError(f"Production artifact fingerprint mismatch: {path}")
    data = pd.read_csv(path, float_precision="round_trip", low_memory=False)
    if sha256_file(path) != expected:
        raise ValueError(f"Production artifact changed during read: {path}")
    return data


def load_primary_evidence(data_dir, output_dir, primary, base_folder, features):
    """Verify raw-derived lineage, configurations, preparation and OOF artifacts.

    Do not re-run preparation or primary modeling: that would invalidate the
    already verified primary model's preparation-manifest dependency.
    """
    handoff, lineage = load_predictive_handoff(data_dir, output_dir, primary, base_folder, features)
    prep_folder = output_dir / "modeling/prepared"
    model_folder = output_dir / "modeling/primary"
    prep_path = prep_folder / PREP_MANIFEST
    model_path = model_folder / MODEL_MANIFEST
    prep = load_passed_manifest(prep_path)
    model = load_passed_manifest(model_path)
    prep_hash = sha256_file(prep_path)
    model_hash = sha256_file(model_path)
    if model.get("preparation_manifest_sha256") != prep_hash:
        raise ValueError("Primary prediction preparation is stale; rebuild --stage predictive-models.")
    for manifest in (prep, model):
        if manifest.get("source_lineage") != lineage:
            raise ValueError("Predictive source lineage changed; rebuild --stage predictive-models.")
        if (manifest.get("model_config") != PREDICTIVE_MODEL_CONFIG
            or manifest.get("target_config") != PREDICTIVE_TARGET_CONFIG
            or manifest.get("predictor_blocks") != PREDICTOR_BLOCKS):
            raise ValueError("Predictive configuration changed; rebuild --stage predictive-models.")
    raw = pd.read_csv(data_dir / "combine_results.csv")
    if sha256_file(data_dir / "combine_results.csv") != lineage["combine_results_sha256"]:
        raise ValueError("Combine results changed during read.")
    # Reconstruct exact predictors with the original parsing method. Verify against
    # the prior integrated player table; only production parents supply labels.
    players = build_predictive_inputs(handoff, raw)["predictive_integrated_players.csv"]
    saved = read_exact_artifact(prep_folder, prep, "predictive_integrated_players.csv")
    check, _ = compare_keyed_tables(players, saved, "Production integrated players", ["nfl_id"], strict_schema=True)
    if not check["status"].eq("PASS").all():
        raise ValueError("Rebuilt predictors differ from verified preparation.")
    predictions = read_exact_artifact(model_folder, model, "predictive_oof_predictions.csv")
    performance = read_exact_artifact(model_folder, model, "predictive_overall_performance.csv")
    check, _ = compare_keyed_tables(summarize_primary_models(predictions)["predictive_overall_performance.csv"],
                                    performance, "Production model performance", ["target", "model_id"], strict_schema=True)
    if not check["status"].eq("PASS").all():
        raise ValueError("OOF predictions disagree with verified primary performance.")
    metadata = ["nfl_id", "display_name", "draft_year", "combine_position_group", "opportunities", "athletic_tests_available"]
    check, _ = compare_keyed_tables(predictions[metadata].drop_duplicates(), players[metadata],
                                    "Prediction player metadata", ["nfl_id"], strict_schema=True)
    if not check["status"].eq("PASS").all():
        raise ValueError("OOF metadata disagrees with integrated player metadata.")
    if sha256_file(prep_path) != prep_hash or sha256_file(model_path) != model_hash:
        raise ValueError("Production manifests changed during read.")
    verified_lineage = lineage | {"preparation_manifest_sha256": prep_hash, "primary_model_manifest_sha256": model_hash}
    return players, predictions, performance, verified_lineage


def _rounded_anchors(values, expected):
    rows = []
    for metric, original in expected.items():
        actual = float(values[metric])
        status = "PASS" if math.isfinite(actual) and round(actual, 3) == original else "MISMATCH"
        print(f"[{status}] {metric}: {actual:.6f} (historical rounded {original})")
        rows.append(dict(metric=metric, reproduced=actual, original=original, status=status))
    return pd.DataFrame(rows)


def _finish(folder, tables, keys, reference, skip_reference, config_fields,
            counts, expected, numeric, numeric_expected, prefix, name, manifest):
    anchors = pd.concat([anchor_table(counts, expected), _rounded_anchors(numeric, numeric_expected)],
                        ignore_index=True)
    parity, differences = compare_references(tables, keys, reference, skip_reference)
    config_parity, config_diff = compare_config_fields(config_fields, reference, skip_reference)
    parity = pd.concat([parity, config_parity], ignore_index=True)
    differences = pd.concat([differences, config_diff], ignore_index=True)
    report_parity(parity)
    ok = not anchors["status"].eq("MISMATCH").any() and not parity["status"].eq("MISMATCH").any()
    tables.update({
        f"{prefix}_parity_counts.csv": anchors,
        f"{prefix}_reference_parity.csv": parity,
        f"{prefix}_reference_differences.csv": differences,
    })
    manifest.update(versions=versions(), passed=bool(ok),
                    historical_reference_checks=parity["status"].value_counts().to_dict())
    write_stage(folder, tables, {f"{prefix}_config.json": config_fields}, name, manifest)
    print(f"\nExports: {folder}")
    print(f"{'PASS' if ok else 'MISMATCH'}: {prefix.replace('_', ' ')}.")
    return ok


def run_paired_evaluation(predictions, lineage, folder, reference, skip_reference=False):
    tables = evaluate_primary_predictions(predictions)
    print("\nPrimary M2 versus M4 — conditional player bootstrap")
    print(tables["primary_predictive_evidence.csv"][
        ["target", "players", "reference_mae", "comparison_mae", "mean_improvement_pp",
         "relative_improvement_pct", "bootstrap_ci_lower", "bootstrap_ci_upper", "improved_players"]
    ].round(4).to_string(index=False))
    counts = {name: len(tables[name]) for name in EVALUATION_KEYS}
    expected = PREDICTIVE_PAIRED_COUNT_ANCHORS
    primary = tables["primary_predictive_evidence.csv"].set_index("target")
    numeric = {}
    for short, target in zip(("mpb", "poe"), DIRECT_PRIMARY_TARGETS):
        numeric[f"{short}_ci_lower_pp"] = primary.loc[target, "bootstrap_ci_lower"]
        numeric[f"{short}_ci_upper_pp"] = primary.loc[target, "bootstrap_ci_upper"]
        numeric[f"{short}_improved_players"] = primary.loc[target, "improved_players"]
    cfg = {"paired_predictive_evaluation_complete": True, "evaluation_configuration": PREDICTIVE_EVALUATION_CONFIG,
           "bootstrap_interpretation": "Conditional on existing OOF predictions", "independent_external_validation": False}
    manifest = {"source_notebook": "10_predictive_evaluation.ipynb", "source_cells": [5], "source_lineage": lineage,
        "evaluation_config": PREDICTIVE_EVALUATION_CONFIG, "comparisons": PREDICTIVE_EVALUATION_COMPARISONS,
        "interpretation": "Bootstrap and player removal condition on existing OOF predictions; no model retraining. Subgroups use pre-draft position; rankings concern MPB and POE only."}
    return _finish(folder, tables, EVALUATION_KEYS, reference, skip_reference, cfg, counts, expected, numeric, PREDICTIVE_PAIRED_ROUNDED_ANCHORS,
                   "predictive_evaluation", EVALUATION_MANIFEST, manifest)


def run_predictive_robustness(players, features, predictions, performance, lineage,
                              evaluation_folder, folder, reference, skip_reference=False):
    eval_path = evaluation_folder / EVALUATION_MANIFEST
    evaluation = load_passed_manifest(eval_path)
    eval_hash = sha256_file(eval_path)
    if (evaluation.get("source_lineage") != lineage
        or evaluation.get("evaluation_config") != PREDICTIVE_EVALUATION_CONFIG
        or evaluation.get("comparisons") != [list(x) for x in PREDICTIVE_EVALUATION_COMPARISONS]):
        raise ValueError("Paired evaluation is stale; rebuild --stage predictive-evaluation.")
    paired = read_exact_artifact(evaluation_folder, evaluation, "paired_player_prediction_errors.csv")
    rebuilt = evaluate_primary_predictions(predictions)["paired_player_prediction_errors.csv"]
    check, _ = compare_keyed_tables(rebuilt, paired, "Verified paired errors", EVALUATION_KEYS["paired_player_prediction_errors.csv"], strict_schema=True)
    if not check["status"].eq("PASS").all():
        raise ValueError("Paired errors disagree with the verified predictions.")
    population = prepare_target_population(features)
    if set(population["nfl_id"]) != set(players["nfl_id"]):
        raise ValueError("NFL and Combine predictive cohort mismatch.")
    repeated = run_repeated_predictions(players, population)
    fixed = run_fixed_predictions(players)
    tables = summarize_robustness(players, paired, performance, repeated, fixed)
    if sha256_file(eval_path) != eval_hash:
        raise ValueError("Paired evaluation manifest changed during computation.")
    print("\nM2 versus M4 — validation sensitivity")
    print(tables["predictive_validation_sensitivity.csv"].query("comparison == 'M2_vs_M4'").round(4).to_string(index=False))
    print("\nM2 versus M4 — repeated player CV")
    print(tables["repeated_cv_incremental_summary.csv"].query("comparison == 'M2_vs_M4'").round(4).to_string(index=False))
    print("\nM2 versus M4 — exploratory pre-draft position contrast")
    print(tables["predictive_position_contrasts.csv"].query("comparison == 'M2_vs_M4'").round(4).to_string(index=False))
    counts = {name: len(tables[name]) for name in ROBUSTNESS_KEYS}
    expected = PREDICTIVE_ROBUSTNESS_COUNT_ANCHORS
    sensitivity = tables["predictive_validation_sensitivity.csv"].query("comparison == 'M2_vs_M4'").set_index(["target","validation_strategy"])
    repeated_summary = tables["repeated_cv_incremental_summary.csv"].query("comparison == 'M2_vs_M4'").set_index("target")
    position = tables["predictive_position_contrasts.csv"].query("comparison == 'M2_vs_M4'").set_index("target")
    numeric = {"poe_iol_minus_tackle_improvement_pp": position.loc[DIRECT_PRIMARY_TARGETS[1], "iol_minus_tackle_pp"]}
    for short, target in zip(("mpb", "poe"), DIRECT_PRIMARY_TARGETS):
        numeric[f"{short}_repeated_improvement_pp"] = sensitivity.loc[(target,"Repeated player CV"), "improvement_pp"]
        numeric[f"{short}_fixed_improvement_pp"] = sensitivity.loc[(target,"Fixed descriptive targets"), "improvement_pp"]
        numeric[f"{short}_positive_repeats"] = repeated_summary.loc[target, "positive_repeats"]
    cfg = {"predictive_robustness_complete": True, "robustness_configuration": PREDICTIVE_ROBUSTNESS_CONFIG,
           "repeated_cv_independent_players": 66, "fixed_target_benchmark_retrospective": True,
           "primary_validation_unchanged": True}
    manifest = {"source_notebook": "10_predictive_evaluation.ipynb", "source_cells": [6],
        "source_lineage": lineage | {"evaluation_manifest_sha256": eval_hash},
        "robustness_config": PREDICTIVE_ROBUSTNESS_CONFIG, "historical_target_development_independent": False,
        "independent_external_validation": False, "inner_fold_target_reconstruction": True,
        "interpretation": "Repeated player CV sensitivity, not 660 independent players. Fixed full-cohort descriptive targets are retrospective only. Position contrasts are exploratory and conditional on existing predictions."}
    return _finish(folder, tables, ROBUSTNESS_KEYS, reference, skip_reference, cfg, counts, expected, numeric, PREDICTIVE_ROBUSTNESS_ROUNDED_ANCHORS,
                   "predictive_robustness", ROBUSTNESS_MANIFEST, manifest)
