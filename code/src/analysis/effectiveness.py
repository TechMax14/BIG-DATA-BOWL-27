"""Export NFL movement effectiveness evidence and historical parity diagnostics."""

from pathlib import Path
import importlib.metadata
import json
import sys

import numpy as np
import pandas as pd

from config import JOINT_EFFECTIVENESS_ANCHORS, PLAYER_EFFECTIVENESS_ANCHORS, WINDOW_ANCHORS
from src.analysis.nfl_joint import prepare_primary, run_joint_models
from src.analysis.player_effectiveness import MPB, run_player_effectiveness
from src.data_validation import compare_effectiveness_reference
from src.features.nfl.stages import write_tables

REFERENCE_KEYS = {
    "joint_movement_observed_profiles.csv": ["position", "depth_group", "lateral_group"],
    "joint_movement_standardized_profiles.csv": ["model", "position", "depth_group", "lateral_group"],
    "joint_movement_profile_contrasts.csv": ["model", "position"],
    "joint_movement_model_diagnostics.csv": ["model"],
    "joint_movement_coefficients.csv": ["model", "term"],
    "joint_movement_model_comparison.csv": ["model"],
    "joint_movement_interaction_test.csv": ["interaction_terms"],
    "robustness_player_profiles.csv": ["nfl_id"],
    "robustness_bootstrap_intervals.csv": ["population", "feature"],
    "robustness_leave_one_player_out.csv": ["population", "excluded_nfl_id"],
    "robustness_leave_one_out_summary.csv": ["population"],
    "robustness_threshold_sensitivity.csv": ["definition", "population"],
    "robustness_threshold_profile_rates.csv": ["definition", "movement_profile"],
    "robustness_situational_sensitivity.csv": ["situation", "population"],
    "robustness_repeated_game_splits.csv": ["split_id", "population"],
    "robustness_game_split_summary.csv": ["population"],
}


def rounded_anchor_checks(values, anchors, evidence):
    rows = []
    for metric, original in anchors.items():
        actual = float(values[metric])
        status = "PASS" if np.isfinite(actual) and round(actual, 3) == original else "MISMATCH"
        print(f"[{status}] {metric}: {actual:.6f} (original rounded: {original:.3f})")
        rows.append({"evidence": evidence, "metric": metric, "reproduced": actual,
                     "original_rounded_3dp": original, "status": status})
    return pd.DataFrame(rows)


def run_effectiveness(features, folder: Path, reference: Path, skip_reference: bool, joint_only=False):
    primary = prepare_primary(features)
    population = (len(primary), int(primary["pressure_flag"].sum()), primary["nfl_id"].nunique(),
                  primary["game_id"].nunique())
    expected = tuple(WINDOW_ANCHORS[k] for k in (
        "primary_1s_opportunities", "primary_1s_pressures", "primary_1s_players", "primary_1s_games"
    ))
    if population != expected:
        raise ValueError(f"NFL effectiveness primary population differs: {population}, expected {expected}")
    print(f"NFL effectiveness population: {population[0]:,} opportunities | {population[2]} players | "
          f"{population[3]} games | {100*primary['pressure_flag'].mean():.2f}% pressure.")
    joint = run_joint_models(primary)
    write_tables(folder, joint)
    overall = joint["joint_movement_profile_contrasts.csv"]
    overall = overall.loc[overall["model"].eq("Joint interaction") & overall["position"].eq("All")].iloc[0]
    print("\nE01: original joint interaction")
    anchors = [rounded_anchor_checks(overall, JOINT_EFFECTIVENESS_ANCHORS, "E01")]
    table = joint["joint_movement_standardized_profiles.csv"]
    matrix = table.loc[table["model"].eq("Joint interaction") & table["position"].eq("All")].pivot(
        index="depth_group", columns="lateral_group", values="standardized_pressure_pct")
    print(matrix.reindex(index=["Low","Middle","High"], columns=["Low","Middle","High"]).round(3).to_string())
    tables = dict(joint)
    if not joint_only:
        print("\nStage 04B: NFL player effectiveness and robustness")
        player = run_player_effectiveness(primary)
        write_tables(folder, player)
        tables.update(player)
        boot = player["robustness_bootstrap_intervals.csv"]
        pooled = boot.loc[boot["population"].eq("All") & boot["feature"].eq(MPB)].iloc[0]
        split = player["robustness_game_split_summary.csv"].set_index("population").loc["All"]
        values = {
            "mpb_poe_rho": pooled["spearman_rho"], "bootstrap_ci_lower": pooled["ci_lower"],
            "bootstrap_ci_upper": pooled["ci_upper"], "median_cross_half_rho": split["median_cross_half_rho"],
            "median_mpb_repeatability": split["median_mpb_repeatability"],
        }
        print("\nE02: Cell 7 player-level validation")
        anchors.append(rounded_anchor_checks(values, PLAYER_EFFECTIVENESS_ANCHORS, "E02"))

    anchor = pd.concat(anchors, ignore_index=True)
    summaries, differences = [], []
    for name in tables:
        if name not in REFERENCE_KEYS:
            continue
        saved = pd.read_csv(folder / name, low_memory=False)
        check, examples = compare_effectiveness_reference(saved, reference / name, REFERENCE_KEYS[name], skip=skip_reference)
        summaries.append(check)
        differences.append(examples)
        bad = check.loc[check["status"].eq("MISMATCH")]
        status = "MISMATCH" if not bad.empty else "NOT_CHECKED" if check["status"].eq("NOT_CHECKED").any() else "PASS"
        print(f"[{status}] {name}")
        if not bad.empty:
            print(bad[["check", "mismatches", "max_abs_diff"]].to_string(index=False))
    parity = pd.concat(summaries, ignore_index=True)
    detail = pd.concat(differences, ignore_index=True)
    write_tables(folder, {"effectiveness_anchor_parity.csv": anchor,
                          "effectiveness_reference_parity.csv": parity,
                          "effectiveness_reference_differences.csv": detail})
    versions = {"python": sys.version.split()[0]}
    for package in ("pandas", "numpy", "scipy", "scikit-learn", "statsmodels"):
        versions[package] = importlib.metadata.version(package)
    run_info = folder / "effectiveness_run_info.json"
    if run_info.is_symlink():
        raise ValueError("Refusing to write through symlink.")
    run_info.write_text(json.dumps({
        "source_notebook": "08_nfl_movement_effectiveness", "source_cells": ["4", "5"] if joint_only else ["4", "5", "7"],
        "joint_population": population[0], "environment": versions,
        "joint_profile": "outer quintiles within actual C/G/T",
        "player_profile": "inclusive Cell 7 tertile thresholds; outcome-informed descriptive MPB",
        "context_model": "5 game-grouped folds; actual position, season, offense formation",
        "causal_interpretation": False, "independent_prospect_validation": False,
    }, indent=2), encoding="utf-8")
    ok = not (anchor["status"].eq("MISMATCH").any() or parity["status"].eq("MISMATCH").any())
    print(f"\n{'PASS' if ok else 'MISMATCH'}: NFL movement effectiveness evidence parity.")
    if parity["status"].eq("NOT_CHECKED").any():
        print("Some historical table comparisons were not checked; see parity report.")
    print(f"Evidence exports: {folder}")
    return ok
