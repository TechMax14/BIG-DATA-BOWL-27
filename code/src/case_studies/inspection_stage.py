"""Step 08B: verify candidate provenance, reconstruct trajectories, export review assets."""
import json

import numpy as np
import pandas as pd

from config import CASE_INSPECTION_CONFIG as CFG, CASE_STUDY_CONFIG, PLAYER_PLAY_KEYS
from src.analysis.translation_stages import load_passed_manifest, load_translation_inputs
from src.analysis.direct_effectiveness_stages import TARGET_MANIFEST, DIRECT_MANIFEST, versions, write_stage
from src.case_studies.stages import MANIFEST as CANDIDATE_MANIFEST, validate_case_tables
from src.case_studies.inspection import (
    PAIR_SPECS, DRILL_SPECS, PLAYER_METRICS, resolve_shortlist, selected_player_ids,
    play_requests, extract_nfl_cases, rebuild_combine_drill, combine_player_values,
    translation_distributions, check_fields, require_pass,
)
from src.features.combine.stages import sha256_file, build_prepared_combine
from src.features.combine.integration_stages import read_verified_table
from src.features.nfl.stages import _source_signature
from src.data_validation import require_unique_keys

MANIFEST = "case_inspection_manifest.json"


def load_review_inputs(data_dir, output_dir, primary, base_folder, features):
    """The 08A manifest is the review contract; refuse stale inputs or altered candidates."""
    folder = output_dir / "case_studies/candidates"
    path = folder / CANDIDATE_MANIFEST
    digest = sha256_file(path)
    manifest = load_passed_manifest(path)
    if manifest.get("stage") != "08A" or manifest.get("candidate_config") != CASE_STUDY_CONFIG:
        raise ValueError("08A configuration differs; rebuild/review candidate tables.")
    _, _, _, _, _, lineage = load_translation_inputs(data_dir, output_dir, primary, base_folder, features)
    upstream = {
        "translation_manifest_sha256": "analysis/translation/translation_manifest.json",
        "direct_targets_manifest_sha256": f"analysis/effectiveness/direct_targets/{TARGET_MANIFEST}",
        "direct_effectiveness_manifest_sha256": f"analysis/combine_effectiveness/{DIRECT_MANIFEST}",
        "e01_observed_profiles_sha256": "analysis/effectiveness/joint_movement_observed_profiles.csv",
        "e02_player_profiles_sha256": "analysis/effectiveness/robustness_player_profiles.csv",
    }
    for key, relative in upstream.items():
        lineage[key] = sha256_file(output_dir / relative)
    if lineage != manifest.get("source_lineage"):
        raise ValueError("Case candidate parents changed since 08A. Rerun 08A and review candidates first.")
    tables = {}
    for name, expected in manifest["output_sha256"].items():
        if sha256_file(folder / name) != expected:
            raise ValueError(f"Candidate output fingerprint differs: {name}")
        if name.endswith(".csv"):
            tables[name] = read_verified_table(folder, manifest, name)
    validate_case_tables(tables, features)
    if sha256_file(path) != digest:
        raise ValueError("Candidate manifest changed during verification.")
    print("[PASS] 08A candidate tables and upstream source lineage verified.", flush=True)
    return tables, resolve_shortlist(tables), {**lineage, "case_candidates_manifest_sha256": digest}


def extract_combine_cases(data_dir, output_dir, primary, profiles, players, lineage):
    """Rebuild raw Combine preparation; verify selected primary features and all attempts."""
    prepared = output_dir / "features/combine/prepared"
    prep_path = prepared / "combine_preparation_manifest.json"
    prep = load_passed_manifest(prep_path)
    prep_hash = sha256_file(prep_path)
    for name, digest in prep["source_sha256"].items():
        if sha256_file(data_dir / name) != digest:
            raise ValueError(f"Raw Combine source changed: {name}")
    print("Rebuilding shared Combine movement from original tracking CSV...", flush=True)
    rebuilt, _ = build_prepared_combine(data_dir, primary)
    movement = rebuilt["combine_movement.csv"]
    movement = movement.loc[movement["nfl_id"].isin(players)].copy()
    ref = read_verified_table(prepared, prep, "combine_movement.csv")
    ref = ref.loc[ref["nfl_id"].isin(players)]
    quality = rebuilt["movement_quality.csv"]
    quality = quality.loc[quality["nfl_id"].isin(players)].copy()
    checks = [check_fields(movement, ref, ["recording_id", "frame_idx"],
                           ["nfl_id", "draft_year", "x", "y", "elapsed_s", "x_rel", "y_rel",
                            "vx_coord", "vy_coord", "valid_motion_interval"],
                           "Combine raw preparation")]
    require_pass(checks[0])
    tables = {"case_combine_recording_quality.csv": quality}
    all_values, inventory = [], []
    integration = load_passed_manifest(output_dir / "features/combine/integrated/combine_integration_manifest.json")
    for drill, (directory, stem, frame_stem, fields) in DRILL_SPECS.items():
        folder = output_dir / "features/combine" / directory
        path = folder / f"{stem}_manifest.json"
        manifest = load_passed_manifest(path)
        digest = sha256_file(path)
        if manifest.get("preparation_manifest_sha256") != prep_hash or (
            integration["source_lineage"]["drills"][drill]["manifest_sha256"] != digest
        ):
            raise ValueError(f"{drill}: stale drill outputs.")
        lineage[f"combine_{drill}_manifest_sha256"] = digest
        print(f"Reconstructing {drill} phases and selected recording features...", flush=True)
        frames, records, segments, events = rebuild_combine_drill(movement, drill)
        expected = read_verified_table(folder, manifest, f"{stem}_recording_features.csv")
        expected = expected.loc[expected["nfl_id"].isin(players)].copy()
        checks.append(check_fields(records, expected, ["recording_id"], ["nfl_id", *fields], f"{drill} raw recording metrics"))
        saved_frames = read_verified_table(folder, manifest, f"{stem}_{frame_stem}.csv")
        saved_frames = saved_frames.loc[saved_frames["nfl_id"].isin(players)]
        extra = {"drop": ["depth_recording", "onset_elapsed_s", "depth_onset", "lateral_onset"],
                 "wave": ["depth", "lateral_offset", "movement_phase", "movement_onset_s", "sprint_start_s"],
                 "mirror": ["longitudinal_offset", "lateral_offset", "movement_phase", "movement_onset_s",
                            "terminal_start_s"]}[drill]
        checks.append(check_fields(frames, saved_frames, ["recording_id", "frame_idx"],
                                  ["x", "y", "elapsed_s", *extra], f"{drill} plotted frames"))
        values = combine_player_values(records, drill)
        expected_player = read_verified_table(folder, manifest, f"{stem}_player_features.csv")
        expected_player = expected_player.loc[expected_player["nfl_id"].isin(players)]
        checks.append(check_fields(values, expected_player, ["nfl_id"], PLAYER_METRICS[drill], f"{drill} player aggregation"))
        target = profiles.loc[profiles["nfl_id"].isin(values["nfl_id"])]
        checks.append(check_fields(values, target, ["nfl_id"], PLAYER_METRICS[drill], f"{drill} candidate linkage"))
        if drill == "drop":
            # Every original attempt is shown, including reviewed/sensitivity-flagged attempts.
            counts = records.groupby("nfl_id").size().rename("drop_n_recordings").reset_index()
            checks.append(check_fields(counts, expected_player, ["nfl_id"], ["drop_n_recordings"], "Drop attempt support"))
            # Join the independently verified original audit flags, not a new review.
            flags = ["reviewed_flag", "inspection_sensitive_flag", "sensitivity_flag", "direction_consensus"]
            records = records.merge(expected[["recording_id", *flags]], on="recording_id", validate="one_to_one")
        all_values.append(values.set_index("nfl_id"))
        tables[f"case_{drill}_frames.csv"] = frames
        tables[f"case_{drill}_recording_features.csv"] = records
        tables[f"case_{drill}_segments.csv"] = segments
        if events is not None:
            tables[f"case_{drill}_reversal_events.csv"] = events
        inventory.append(frames.groupby(["nfl_id", "recording_id", "display_name", "attempt"], dropna=False)
                         .agg(frames=("frame_idx", "size"), duration_s=("elapsed_s", "max"))
                         .reset_index().assign(drill=drill))
        if sha256_file(path) != digest:
            raise ValueError("Combine drill manifest changed during review.")
    parity = pd.concat(checks, ignore_index=True)
    require_pass(parity)
    inv = pd.concat(inventory, ignore_index=True)
    tables["case_combine_recording_inventory.csv"] = inv
    tables["case_combine_reconstructed_player_traits.csv"] = pd.concat(all_values, axis=1).reset_index()
    for name, digest in prep["source_sha256"].items():
        if sha256_file(data_dir / name) != digest:
            raise ValueError(f"Raw Combine source changed during reconstruction: {name}")
    if sha256_file(prep_path) != prep_hash:
        raise ValueError("Combine preparation manifest changed during review.")
    return tables, parity


def run_case_inspection(data_dir, output_dir, primary, opportunities, base_folder, features, folder):
    signature = _source_signature(data_dir)
    manifest_path = folder / MANIFEST
    if manifest_path.is_symlink():
        raise ValueError("Refusing to write through symlink.")
    manifest_path.write_text(json.dumps({"passed": False, "stage": "08B"}), encoding="utf-8")
    tables, selected, lineage = load_review_inputs(data_dir, output_dir, primary, base_folder, features)
    players = selected_player_ids(selected)
    profiles = tables["case_player_profiles.csv"]
    review_profiles = profiles.loc[profiles["nfl_id"].isin(players)].copy()
    if set(review_profiles["nfl_id"]) != players:
        raise ValueError("Missing approved player profile.")
    requests = play_requests(selected["play_pairs"])
    print(f"Approved inspection: {len(selected['play_pairs'])} NFL pairs, "
          f"{len(requests[PLAYER_PLAY_KEYS].drop_duplicates())} player-plays, "
          f"{len(players)} unique players across all comparisons.", flush=True)
    nfl_tables, nfl_checks = extract_nfl_cases(data_dir, opportunities, features, selected["play_pairs"])
    combine_tables, combine_checks = extract_combine_cases(data_dir, output_dir, primary, profiles, players, lineage)
    distributions, distribution_summary, distribution_checks = translation_distributions(features, selected["translation_pairs"])
    parity = pd.concat([nfl_checks, combine_checks, distribution_checks], ignore_index=True)
    require_pass(parity)
    alignment = features.loc[features["nfl_id"].isin(players) & features["nfl_1s_pre_pressure_valid"].eq(True)]
    alignment = alignment.groupby(["nfl_id", "lined_up_position"], observed=True).agg(
        opportunities=("play_id", "size"), games=("game_id", "nunique"), pressures=("pressure_flag", "sum")
    ).reset_index()
    alignment["opportunity_share_pct"] = 100 * alignment["opportunities"] / alignment.groupby("nfl_id")["opportunities"].transform("sum")
    out = {**nfl_tables, **combine_tables,
           "case_inspection_player_profiles.csv": review_profiles,
           "case_inspection_actual_alignment.csv": alignment,
           "case_translation_nfl_distributions.csv": distributions,
           "case_translation_nfl_summary.csv": distribution_summary,
           "case_inspection_parity.csv": parity}
    for kind, table in selected.items():
        out[f"case_inspection_{kind}.csv"] = table
    from src.case_studies.inspection_plots import build_inspection_plots
    plot_manifest = build_inspection_plots(folder, selected, out, CFG["plot_dpi"])
    out["case_inspection_plot_inventory.csv"] = plot_manifest
    if _source_signature(data_dir) != signature:
        raise ValueError("NFL tracking source changed during inspection.")
    # Confirm approved parent inputs remained unchanged throughout extraction.
    if sha256_file(output_dir / "case_studies/candidates" / CANDIDATE_MANIFEST) != lineage["case_candidates_manifest_sha256"]:
        raise ValueError("Candidate manifest changed during inspection.")
    if sha256_file(base_folder / "nfl_movement_opportunity_features.csv") != lineage["nfl_base_feature_sha256"]:
        raise ValueError("NFL base features changed during inspection.")
    manifest = {
        "passed": True, "stage": "08B", "versions": versions(), "source_lineage": lineage,
        "candidate_config": CFG, "tracking_source_signature": signature,
        "counts": {"play_pairs": len(selected["play_pairs"]), "player_plays": len(requests[PLAYER_PLAY_KEYS].drop_duplicates()),
                   "players": len(players), "combine_recordings": len(out["case_combine_recording_inventory.csv"]),
                   "inspection_plots": len(plot_manifest), "parity_checks": len(parity)},
        "plot_sha256": dict(zip(plot_manifest["path"], plot_manifest["sha256"])),
        "final_selection": False, "trajectory_extraction_performed": True,
        "limitations": "First-second focal lineman paths only, snap-relative not LOS-relative. No inferred defender identity, assignments, contact or footwork. Combine recording-relative coordinate paths and estimated phases, not film/cue data. Translation distributions are all eligible plays, not matched play-level comparisons.",
    }
    write_stage(folder, out, {"case_inspection_config.json": CFG}, MANIFEST, manifest)
    print("\nCASE INSPECTION VALIDATION")
    for name, group in parity.groupby("dataset", sort=False):
        print(f"[PASS] {name}: {len(group)}/{len(group)} fields; {group['keys_checked'].max()} keys")
    print("\nTRANSLATION NFL DISTRIBUTIONS")
    print(distribution_summary.round(3).to_string(index=False))
    print("\nCOMBINE RECORDING INVENTORY")
    print(out["case_combine_recording_inventory.csv"].groupby("drill").agg(
        players=("nfl_id", "nunique"), recordings=("recording_id", "nunique"), frames=("frames", "sum")).to_string())
    print(f"\nExports: {folder}\nInspection plots: {folder / 'plots'}")
    print("PASS: Step 08B extraction and verification. Review before final example selection.")
    return True
