"""Step 08C: freeze reviewed illustrative cases without re-estimating evidence."""
import json

import pandas as pd

from config import CASE_INSPECTION_CONFIG, CASE_PUBLICATION_CONFIG
from src.analysis.translation_stages import load_passed_manifest
from src.analysis.direct_effectiveness_stages import versions, write_stage
from src.case_studies.inspection import PAIR_SPECS, resolve_shortlist, require_pass
from src.features.combine.stages import sha256_file
from src.features.combine.integration_stages import read_verified_table
from src.features.nfl.stages import _source_signature

MANIFEST = "case_selection_manifest.json"
INSPECTION_MANIFEST = "case_inspection_manifest.json"
PARENTS = {
    "combine_integration_manifest_sha256": "features/combine/integrated/combine_integration_manifest.json",
    "combine_preparation_manifest_sha256": "features/combine/prepared/combine_preparation_manifest.json",
    "nfl_profile_manifest_sha256": "features/nfl/profiles/nfl_profile_manifest.json",
    "nfl_base_manifest_sha256": "features/nfl/nfl_movement_cache_manifest.json",
    "nfl_base_feature_sha256": "features/nfl/nfl_movement_opportunity_features.csv",
    "translation_manifest_sha256": "analysis/translation/translation_manifest.json",
    "direct_targets_manifest_sha256": "analysis/effectiveness/direct_targets/direct_targets_manifest.json",
    "direct_effectiveness_manifest_sha256": "analysis/combine_effectiveness/direct_effectiveness_manifest.json",
    "e01_observed_profiles_sha256": "analysis/effectiveness/joint_movement_observed_profiles.csv",
    "e02_player_profiles_sha256": "analysis/effectiveness/robustness_player_profiles.csv",
    "case_candidates_manifest_sha256": "case_studies/candidates/case_candidates_manifest.json",
    "combine_drop_manifest_sha256": "features/combine/pass_rush_drop/pass_rush_drop_manifest.json",
    "combine_wave_manifest_sha256": "features/combine/5yard_wave/five_yard_wave_manifest.json",
    "combine_mirror_manifest_sha256": "features/combine/passpro_mirror/passpro_mirror_manifest.json",
}
# Dependencies for future publication rendering, not duplicate analysis outputs.
FIGURE_INPUTS = {
    "F01": ["case_inspection_play_pairs.csv", "case_nfl_context.csv", "case_nfl_first_second_frames.csv"],
    "F03": ["case_combine_recording_inventory.csv", "case_combine_recording_quality.csv",
            "case_drop_frames.csv", "case_drop_recording_features.csv", "case_drop_segments.csv",
            "case_wave_frames.csv", "case_wave_recording_features.csv", "case_wave_segments.csv",
            "case_wave_reversal_events.csv", "case_mirror_frames.csv", "case_mirror_recording_features.csv",
            "case_mirror_segments.csv", "case_mirror_reversal_events.csv"],
    "F04": ["case_inspection_translation_pairs.csv", "case_translation_nfl_distributions.csv",
            "case_translation_nfl_summary.csv", "case_inspection_actual_alignment.csv",
            "case_drop_recording_features.csv", "case_combine_recording_inventory.csv"],
    "F06": ["case_inspection_trait_pairs.csv", "case_inspection_player_profiles.csv",
            "case_inspection_actual_alignment.csv", "case_combine_reconstructed_player_traits.csv",
            "case_combine_recording_inventory.csv", "case_drop_recording_features.csv",
            "case_wave_recording_features.csv", "case_mirror_recording_features.csv"],
}


def verify_inspection(data_dir, output_dir, inspection):
    """Recheck fingerprints, not the multi-gigabyte NFL tracking reconstruction."""
    path = inspection / INSPECTION_MANIFEST
    digest = sha256_file(path)
    m = load_passed_manifest(path)
    if m.get("stage") != "08B" or m.get("candidate_config") != CASE_INSPECTION_CONFIG:
        raise ValueError("08B shortlist differs. Review the updated inspection before approving.")
    if m.get("trajectory_extraction_performed") is not True:
        raise ValueError("08B raw reconstruction is not verified.")
    if m.get("tracking_source_signature") != _source_signature(data_dir):
        raise ValueError("Raw NFL tracking signature changed; review and rebuild affected stages.")
    lineage = m.get("source_lineage", {})
    if set(lineage) != set(PARENTS):
        raise ValueError("Incomplete or unexpected inspection source lineage.")
    for name, relative in PARENTS.items():
        if sha256_file(output_dir / relative) != lineage[name]:
            raise ValueError(f"08B upstream fingerprint differs: {relative}")
    prep = load_passed_manifest(output_dir / PARENTS["combine_preparation_manifest_sha256"])
    for name, expected in prep["source_sha256"].items():
        if sha256_file(data_dir / name) != expected:
            raise ValueError(f"Raw Combine source differs: {name}")
    hashes = m.get("output_sha256", {})
    required = {"case_inspection_parity.csv",
                *(f"case_inspection_{kind}.csv" for kind in PAIR_SPECS),
                *(name for names in FIGURE_INPUTS.values() for name in names)}
    if not required <= set(hashes):
        raise ValueError("Missing required inspection outputs for final selection.")
    for name, expected in hashes.items():
        if sha256_file(inspection / name) != expected:
            raise ValueError(f"08B artifact fingerprint differs: {name}")
    plots = m.get("plot_sha256", {})
    if not plots or len(plots) != m["counts"]["inspection_plots"]:
        raise ValueError("Inspection plot manifest is incomplete.")
    for name, expected in plots.items():
        if sha256_file(inspection / name) != expected:
            raise ValueError(f"08B inspection plot fingerprint differs: {name}")
    parity = read_verified_table(inspection, m, "case_inspection_parity.csv")
    if parity.empty or len(parity) != m["counts"]["parity_checks"]:
        raise ValueError("Inspection parity report incomplete.")
    require_pass(parity)
    if sha256_file(path) != digest:
        raise ValueError("Inspection manifest changed during verification.")
    return m, digest


def build_selection(tables, inventory, config=CASE_PUBLICATION_CONFIG):
    """Resolve all reviewed candidates; keep unused and counterexamples in the record."""
    selected = resolve_shortlist(tables)
    rows = []
    for kind, (filename, fields) in PAIR_SPECS.items():
        for record in selected[kind].to_dict("records"):
            cid = record["candidate_id"]
            decision = config["pair_decisions"].get(cid)
            if decision is None:
                raise ValueError(f"No publication decision for {cid}")
            identity = {key: int(record[key]) for key in fields}
            names = (record["display_name"] if kind == "play_pairs"
                     else f"{record['a_display_name']} / {record['b_display_name']}")
            rows.append({"case_id": cid, "case_type": kind, "players": names,
                         "identity_json": json.dumps(identity, sort_keys=True), **decision,
                         "source_table": f"case_inspection_{kind}.csv"})
    if {r["case_id"] for r in rows} != set(config["pair_decisions"]):
        raise ValueError("Unexpected or missing publication case decisions.")
    pid = config["drill_example_player_id"]
    player = inventory.loc[inventory["nfl_id"].eq(pid)]
    if player.empty or player["recording_id"].duplicated().any() or player["display_name"].nunique() != 1:
        raise ValueError("Drill illustration identity or recording inventory is invalid.")
    records = {str(d): sorted(g["recording_id"].astype(int).tolist())
               for d, g in player.groupby("drill")}
    if records != config["drill_example_recordings"]:
        raise ValueError("Drill illustration recording IDs changed; review all attempts.")
    rows.append({"case_id": f"COMBINE-{pid}", "case_type": "drill_example",
                 "players": player["display_name"].iloc[0],
                 "identity_json": json.dumps({"nfl_id": pid, "recording_ids": records}, sort_keys=True),
                 "figure": "F03", "disposition": "primary",
                 "reason": "All available recordings retained; show one player's consistent drill measurement framework across tasks.",
                 "caveat": "Estimated phase boundaries, no coach cues or footwork. Show both Drop attempts or explicitly identify individual attempts.",
                 "source_table": "case_combine_recording_inventory.csv"})
    result = pd.DataFrame(rows)
    primary = result.loc[result["disposition"].eq("primary")]
    if sorted(primary["figure"]) != sorted(FIGURE_INPUTS):
        raise ValueError("Expected one primary case each for F01, F03, F04 and F06.")
    return result.sort_values(["disposition", "figure", "case_id"]).reset_index(drop=True)


def run_case_finalization(data_dir, output_dir, folder):
    """Explicit publication-approval gate; write only the new selection stage."""
    inspection = output_dir / "case_studies/inspection"
    for prior in (inspection, output_dir / "case_studies/candidates"):
        if folder.resolve().is_relative_to(prior.resolve()) or prior.resolve().is_relative_to(folder.resolve()):
            raise ValueError("Selection stage must not overlap prior case outputs.")
    path = folder / MANIFEST
    if path.is_symlink():
        raise ValueError("Refusing to write through symlink.")
    path.write_text(json.dumps({"passed": False, "stage": "08C"}), encoding="utf-8")
    m, digest = verify_inspection(data_dir, output_dir, inspection)
    tables = {filename: read_verified_table(inspection, m, f"case_inspection_{kind}.csv")
              for kind, (filename, _) in PAIR_SPECS.items()}
    inventory = read_verified_table(inspection, m, "case_combine_recording_inventory.csv")
    selection = build_selection(tables, inventory)
    if sha256_file(inspection / INSPECTION_MANIFEST) != digest:
        raise ValueError("Inspection manifest changed during final selection.")
    manifest = {
        "passed": True, "stage": "08C", "final_selection": True,
        "versions": versions(), "inspection_manifest_sha256": digest,
        "source_lineage": m["source_lineage"], "selection_config": CASE_PUBLICATION_CONFIG,
        "figure_case_inputs": {figure: {name: m["output_sha256"][name] for name in names}
                               for figure, names in FIGURE_INPUTS.items()},
        "counts": {str(k): int(v) for k, v in selection["disposition"].value_counts().items()},
        "limitations": "Selected descriptive illustrations, not new inference. Cohort results remain unchanged. F04 case use may be omitted for legibility. F02/F05 cohort evidence and F07 untested protocol are not case selections.",
    }
    write_stage(folder, {"case_publication_selection.csv": selection},
                {"case_publication_config.json": CASE_PUBLICATION_CONFIG}, MANIFEST, manifest)
    print("[PASS] 08B source lineage, inspection files, figures and parity verified.")
    print(selection[["figure", "disposition", "players", "case_id"]].to_string(index=False))
    print(f"\nExports: {folder}\nPASS: Step 08C final illustrative case selection.")
    return True
