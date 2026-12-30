"""Run the shared Combine preparation stage and write separate production outputs."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    COMBINE_DT_TOLERANCE, COMBINE_EXPECTED_DT, COMBINE_DRILL_NAME_MAP,
    COMBINE_DRILL_ORDER, COMBINE_PREP_ANCHORS, COMBINE_RECORDING_KEY,
)
from src.data_validation import compare_keyed_tables, compare_effectiveness_reference, require_unique_keys
from src.features.combine.preparation import (
    initialize_recordings, preprocess_combine_movement, summarize_recording_quality,
    summarize_drill_coverage, summarize_drill_quality,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_prepared_combine(data_dir, primary):
    """Build shared frame, quality, and player tables entirely from raw CSVs."""
    tracking_path = data_dir / "combine_tracking.csv"
    results_path = data_dir / "combine_results.csv"
    tracking = pd.read_csv(tracking_path, low_memory=False)
    results = pd.read_csv(results_path, low_memory=False)
    selected, profiles, inventory, all_frames, matches = initialize_recordings(
        tracking, results, primary,
    )
    movement = preprocess_combine_movement(selected)
    if len(movement) != len(selected):
        raise ValueError("Unexpected change in tracking frame count.")
    require_unique_keys(movement, [*COMBINE_RECORDING_KEY, "timestamp"], "prepared Combine frames")
    quality = summarize_recording_quality(movement)
    player_coverage, drill_coverage = summarize_drill_coverage(inventory, profiles)
    drill_quality, speed, missing = summarize_drill_quality(quality, movement)
    counts = {
        "primary_players": len(profiles),
        "cohort_tracking_frames": all_frames,
        "selected_frames": len(movement),
        "recordings": len(inventory),
        "combine_results_matches": matches,
        "movement_columns": movement.shape[1],
        "quality_columns": quality.shape[1],
        "profile_columns": profiles.shape[1],
        "complete_recordings": int(quality["complete_motion_recording"].sum()),
        "duplicate_timestamp_excess": int(inventory["duplicate_timestamp_excess"].sum()),
        "irregular_intervals": int(quality["irregular_intervals"].sum()),
        "valid_motion_intervals": int(quality["valid_motion_intervals"].sum()),
        "valid_acceleration_intervals": int(quality["valid_acceleration_intervals"].sum()),
    }
    for drill in COMBINE_DRILL_ORDER:
        group = inventory.loc[inventory["drill_group"].eq(drill)]
        counts.update({
            f"{drill}_players": group["nfl_id"].nunique(),
            f"{drill}_recordings": len(group),
            f"{drill}_frames": int(group["frames"].sum()),
        })
    tables = {
        "combine_movement.csv": movement,
        "movement_quality.csv": quality,
        "ol_profiles.csv": profiles,
        "recording_inventory.csv": inventory,
        "player_drill_coverage.csv": player_coverage,
        "drill_coverage.csv": drill_coverage,
        "drill_movement_quality.csv": drill_quality,
        "speed_comparison.csv": speed,
        "measurement_missingness.csv": missing,
    }
    return tables, counts


def compare_preparation(tables, prep_reference, drop_reference, *, skip=False, trusted_pickles=False):
    """Compare archived data only after preparation. Pickles are opt-in, local parity only."""
    checks, differences = [], []
    for filename, keys in (
        ("combine_movement.csv", [*COMBINE_RECORDING_KEY, "timestamp"]),
        ("movement_quality.csv", ["recording_id"]),
        ("ol_profiles.csv", ["nfl_id", "draft_year"]),
    ):
        path = prep_reference / Path(filename).with_suffix(".pkl")
        if trusted_pickles and not skip:
            if not path.is_file():
                raise FileNotFoundError(f"Requested historical preparation pickle missing: {path}")
            # Only permitted with explicit CLI opt-in for one's own notebook-generated files.
            ref = pd.read_pickle(path)
        else:
            ref = None
        report, details = compare_keyed_tables(
            tables[filename], ref, path.name, keys,
            skip=skip or not trusted_pickles, strict_schema=True,
        )
        checks.append(report)
        differences.append(details)

    # The Drop recording export independently checks identifiers, cohort labels and duration.
    quality = tables["movement_quality.csv"]
    fields = ["recording_id", "nfl_id", "draft_year", "display_name", "nfl_position", "attempt", "duration_s"]
    drop = quality.loc[quality["drill_group"].eq("pass_rush_drop"), fields]
    report, details = compare_effectiveness_reference(
        drop, drop_reference / "pass_rush_drop_recording_features.csv", ["recording_id"], skip=skip,
    )
    checks.append(report)
    differences.append(details)
    nonempty = [detail for detail in differences if not detail.empty]
    return pd.concat(checks, ignore_index=True), (pd.concat(nonempty, ignore_index=True) if nonempty else differences[0].iloc[:0])


def run_combine_preparation(data_dir, primary, folder, prep_reference, drop_reference,
                            *, skip_reference=False, trusted_pickles=False):
    """Prepare all drills and report historical parity without influencing selection."""
    raw_names = ["combine_tracking.csv", "combine_results.csv"]
    source_hashes = {name: sha256_file(data_dir / name) for name in raw_names}
    tables, counts = build_prepared_combine(data_dir, primary)
    if any(sha256_file(data_dir / name) != digest for name, digest in source_hashes.items()):
        raise ValueError("Combine source CSV changed during preparation.")
    print(tables["drill_coverage.csv"][["drill_group", "players", "recordings", "frames"]].to_string(index=False))
    print("\nCOMBINE PREPARATION PARITY")
    anchors = []
    for name, expected in COMBINE_PREP_ANCHORS.items():
        actual = counts[name]
        status = "PASS" if actual == expected else "MISMATCH"
        print(f"[{status}] {name}: {actual:,} (original {expected:,})")
        anchors.append({"metric": name, "reproduced": actual, "original": expected, "status": status})
    anchor_table = pd.DataFrame(anchors)
    parity, differences = compare_preparation(
        tables, prep_reference, drop_reference, skip=skip_reference, trusted_pickles=trusted_pickles,
    )
    print("\nHISTORICAL ROW-LEVEL CHECKS")
    for name, group in parity.groupby("dataset", sort=False):
        status = "MISMATCH" if group["status"].eq("MISMATCH").any() else (
            "NOT_CHECKED" if group["status"].eq("NOT_CHECKED").any() else "PASS"
        )
        print(f"[{status}] {name}: {group['status'].eq('PASS').sum()}/{len(group)} checks passed")
    tables.update({
        "combine_preparation_parity_counts.csv": anchor_table,
        "combine_preparation_reference_parity.csv": parity,
        "combine_preparation_reference_differences.csv": differences,
    })
    manifest_path = folder / "combine_preparation_manifest.json"
    for name in [*tables, manifest_path.name]:
        if (folder / name).is_symlink():
            raise ValueError(f"Refusing to write through symlink: {folder / name}")
    for name, table in tables.items():
        table.to_csv(folder / name, index=False)
    ok = not anchor_table["status"].eq("MISMATCH").any() and not parity["status"].eq("MISMATCH").any()
    manifest = {
        "source_notebook": "01_combine_movement_prep.ipynb",
        "source_cells": [2, 3],
        "source_sha256": source_hashes,
        "cohort_members": primary[["nfl_id", "draft_year"]].sort_values(["nfl_id", "draft_year"]).astype(int).values.tolist(),
        "recording_key": COMBINE_RECORDING_KEY,
        "drill_name_map": COMBINE_DRILL_NAME_MAP,
        "expected_dt_s": COMBINE_EXPECTED_DT,
        "dt_tolerance_s": COMBINE_DT_TOLERANCE,
        "versions": {"python": sys.version.split()[0], "pandas": pd.__version__, "numpy": np.__version__},
        "output_sha256": {name: sha256_file(folder / name) for name in tables},
        "anchor_status": "PASS" if not anchor_table["status"].eq("MISMATCH").any() else "MISMATCH",
        "historical_reference_checks": parity["status"].value_counts().to_dict(),
        "passed": bool(ok),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\nPrepared Combine exports: {folder}")
    print(f"{'PASS' if ok else 'MISMATCH'}: shared Combine preparation.")
    if parity["status"].eq("NOT_CHECKED").any():
        print("Some historical row-level checks not performed; see parity CSV.")
    return ok, tables
