"""Production entry points for NFL opportunity and fixed-window feature stages."""

from pathlib import Path

import pandas as pd

from config import (
    OPPORTUNITY_ANCHORS, SEASONS, TRACKING_ANCHORS, WINDOW_ANCHORS, PLAYER_PLAY_KEYS,
)
from src.data_validation import compare_opportunity_reference, require_unique_keys
from src.features.nfl.opportunities import FEATURE_METADATA, build_opportunities
from src.features.nfl.tracking import extract_season_tracking
from src.features.nfl.movement import calculate_season_movement


def write_tables(folder: Path, tables: dict[str, pd.DataFrame]) -> None:
    """Write new stage outputs only; refuse paths redirected through symlinks."""
    for name in tables:
        if (folder / name).is_symlink():
            raise ValueError(f"Refusing to write through symlink: {folder / name}")
    for name, table in tables.items():
        table.to_csv(folder / name, index=False)


def anchor_table(counts: dict, anchors: dict) -> pd.DataFrame:
    rows = []
    for metric, expected in anchors.items():
        actual = counts[metric]
        status = "PASS" if actual == expected else "MISMATCH"
        print(f"[{status}] {metric}: {actual:,} (original {expected:,})")
        rows.append({"metric": metric, "reproduced": actual, "original": expected, "status": status})
    return pd.DataFrame(rows)


def parity_pass(anchors: pd.DataFrame, parity: pd.DataFrame) -> bool:
    if parity["status"].eq("NOT_CHECKED").any():
        print("Historical row-level comparison not checked.")
    else:
        bad = parity.loc[parity["status"].eq("MISMATCH")]
        print(f"Historical row-level checks: {len(parity) - len(bad)}/{len(parity)} PASS")
        if not bad.empty:
            print(bad[["check", "mismatches"]].to_string(index=False))
    return not (anchors["status"].eq("MISMATCH").any() or parity["status"].eq("MISMATCH").any())


def run_opportunities(data_dir: Path, primary: pd.DataFrame, folder: Path, reference: Path,
                      skip_reference: bool):
    """Rebuild NFL pass-protection opportunities from the Stage 02 cohort and raw metadata."""
    opportunities, waterfall, counts = build_opportunities(data_dir, primary)
    print(waterfall.to_string(index=False))
    anchors = anchor_table(counts, OPPORTUNITY_ANCHORS)
    filename = "nfl_passpro_opportunities.csv"
    write_tables(folder, {filename: opportunities, "nfl_opportunity_filter_summary.csv": waterfall,
                          "nfl_opportunity_parity_counts.csv": anchors})
    # Reference files only enter here, after all opportunities have been generated.
    saved = pd.read_csv(folder / filename, usecols=FEATURE_METADATA, low_memory=False)
    parity, differences = compare_opportunity_reference(
        saved, reference / "nfl_movement_opportunity_features.csv",
        FEATURE_METADATA, skip=skip_reference
    )
    write_tables(folder, {
        "nfl_opportunity_reference_parity.csv": parity,
        "nfl_opportunity_reference_differences.csv": differences,
    })
    ok = parity_pass(anchors, parity)
    print(f"{'PASS' if ok else 'MISMATCH'}: NFL opportunity construction.")
    return ok, opportunities


def run_movement(data_dir: Path, opportunities: pd.DataFrame, folder: Path,
                 reference: Path, skip_reference: bool, *, profile_folder: Path | None = None):
    """Stream one season at a time and save the 42-column NFL base movement feature table."""
    source_signature = _source_signature(data_dir)
    parts, coverage, quality = [], [], []
    reversal_parts = []
    counts, anchors = {}, {}
    for season in SEASONS:
        subset = opportunities.loc[opportunities["season"].eq(season)].copy()
        print(f"\nProcessing NFL season {season}: {len(subset):,} opportunities", flush=True)
        tracking, tracked = extract_season_tracking(data_dir, season, subset)
        features, windows = calculate_season_movement(subset, tracking, season)
        if profile_folder is not None:
            from src.features.nfl.reversals import extract_season_reversals
            reversal_parts.append(extract_season_reversals(tracking, features, season))
        del tracking
        require_unique_keys(features, PLAYER_PLAY_KEYS, f"{season} base features")
        if len(features) != len(subset):
            raise ValueError("Movement extraction changed opportunity population.")
        print(f"  Retained {tracked['frames']:,} frames; {tracked['missing_opportunities']:,} missing opportunities")
        print(windows[["window_s", "valid_windows", "pre_pressure_windows"]].to_string(index=False))
        observed = {**tracked}
        for row in windows.to_dict("records"):
            window = int(row["window_s"])
            observed[f"valid_{window}s"] = row["valid_windows"]
            observed[f"pre_pressure_{window}s"] = row["pre_pressure_windows"]
        for metric, expected in TRACKING_ANCHORS[season].items():
            counts[f"{season}_{metric}"] = observed[metric]
            anchors[f"{season}_{metric}"] = expected
        parts.append(features)
        coverage.append(tracked)
        quality.append(windows)

    features = pd.concat(parts, ignore_index=True)
    require_unique_keys(features, PLAYER_PLAY_KEYS, "base NFL movement features")
    if len(features) != len(opportunities):
        raise ValueError("Combined movement output changed opportunity count.")
    one = features.loc[features["nfl_1s_pre_pressure_valid"].eq(True)]
    two = features.loc[features["nfl_2s_pre_pressure_valid"].eq(True)]
    counts.update({
        "primary_1s_opportunities": len(one),
        "primary_1s_pressures": int(one["pressure_flag"].sum()),
        "primary_1s_players": one["nfl_id"].nunique(),
        "primary_1s_games": one["game_id"].nunique(),
        "secondary_2s_opportunities": len(two),
        "secondary_2s_pressures": int(two["pressure_flag"].sum()),
    })
    anchors.update(WINDOW_ANCHORS)
    print("\nNFL TRACKING AND WINDOW PARITY")
    summary = anchor_table(counts, anchors)
    filename = "nfl_movement_opportunity_features.csv"
    write_tables(folder, {
        filename: features,
        "nfl_tracking_extraction_summary.csv": pd.DataFrame(coverage),
        "nfl_movement_window_quality.csv": pd.concat(quality, ignore_index=True),
        "nfl_movement_parity_counts.csv": summary,
    })
    saved = pd.read_csv(folder / filename, low_memory=False)
    parity, differences = compare_opportunity_reference(
        saved, reference / filename, list(features.columns), skip=skip_reference
    )
    write_tables(folder, {"nfl_movement_reference_parity.csv": parity,
                          "nfl_movement_reference_differences.csv": differences})
    ok = parity_pass(summary, parity)
    if ok:
        import json
        if source_signature != _source_signature(data_dir):
            raise ValueError("Raw tracking source changed during extraction; rebuild movement.")
        manifest = folder / "nfl_movement_cache_manifest.json"
        if manifest.is_symlink():
            raise ValueError("Refusing to write a manifest through a symlink.")
        manifest.write_text(json.dumps({
            "tracking_source_signature": source_signature,
            "feature_csv_sha256": _file_sha256(folder / filename),
        }, indent=2), encoding="utf-8")
    print(f"\n{'PASS' if ok else 'MISMATCH'}: NFL base movement features.")
    print(f"Primary one-second sample: {len(one):,} opportunities, {one['nfl_id'].nunique()} players, "
          f"{one['game_id'].nunique()} games, {100 * one['pressure_flag'].mean():.2f}% pressure.")
    if ok and profile_folder is not None:
        print("\nStage 06A.1: NFL reversal features and player movement profiles")
        from src.features.nfl.profile_stages import run_nfl_profiles
        return run_nfl_profiles(features, reversal_parts, folder, profile_folder, reference, skip_reference)
    return ok


def _source_signature(data_dir: Path):
    """Lightweight cache freshness check: file size and modification time."""
    rows = {}
    for season in SEASONS:
        name = f"game_tracking_{season}.csv"
        stat = (data_dir / name).stat()
        rows[name] = {"size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    return rows


def _file_sha256(path: Path):
    import hashlib
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def reuse_verified_movement(data_dir: Path, folder: Path, reference: Path, skip_reference: bool):
    """Explicit reuse only; verify current opportunity keys, counts and cache provenance."""
    import json
    from config import WINDOW_ANCHORS
    from src.features.nfl.movement import MEASURES

    filename = "nfl_movement_opportunity_features.csv"
    path = folder / filename
    if not path.is_file():
        raise ValueError("No production movement CSV. Run --stage movement first, without reuse.")
    expected = FEATURE_METADATA + ["snap_event_count", "snap_time", "snap_x", "snap_y", "recorded_end_time_s"]
    for w in (1, 2):
        prefix = f"nfl_{w}s_"
        expected += [prefix + x for x in ["tracking_window_valid", *MEASURES, "window_valid",
                                          "pre_pressure_valid", "pressure_timing_unknown"]]
    saved = pd.read_csv(path, low_memory=False)
    if set(saved.columns) != set(expected):
        raise ValueError("Saved production movement schema changed; rebuild movement.")
    require_unique_keys(saved, PLAYER_PLAY_KEYS, "saved production movement")
    metadata, _ = compare_opportunity_reference(
        saved[FEATURE_METADATA], folder / "nfl_passpro_opportunities.csv", FEATURE_METADATA
    )
    if not metadata["status"].eq("PASS").all():
        raise ValueError("Saved movement no longer matches rebuilt opportunities; rebuild movement.")
    one = saved.loc[saved["nfl_1s_pre_pressure_valid"].eq(True)]
    two = saved.loc[saved["nfl_2s_pre_pressure_valid"].eq(True)]
    counts = {"primary_1s_opportunities": len(one), "primary_1s_pressures": int(one["pressure_flag"].sum()),
              "primary_1s_players": one["nfl_id"].nunique(), "primary_1s_games": one["game_id"].nunique(),
              "secondary_2s_opportunities": len(two), "secondary_2s_pressures": int(two["pressure_flag"].sum())}
    if counts != WINDOW_ANCHORS:
        raise ValueError("Saved movement window counts changed; rebuild movement.")

    manifest = folder / "nfl_movement_cache_manifest.json"
    if manifest.is_file():
        recorded = json.loads(manifest.read_text(encoding="utf-8"))
        if recorded["tracking_source_signature"] != _source_signature(data_dir):
            raise ValueError("Tracking source size or modification time changed; rebuild movement.")
        if recorded["feature_csv_sha256"] != _file_sha256(path):
            raise ValueError("Production movement CSV changed since generation; rebuild movement.")
        print("Production cache signature and feature CSV hash verified.")
    else:
        # Step 03 predates cache manifests. A full historical parity comparison
        # plus fresh opportunity metadata supports explicit local reuse only.
        print("Legacy Step 03 cache: no source fingerprint from the original run.")
        if skip_reference or not (reference / filename).is_file():
            raise ValueError("Legacy cache requires original parity reference; rerun --stage movement.")
    parity, detail = compare_opportunity_reference(saved, reference / filename, list(saved.columns), skip=skip_reference)
    if parity["status"].eq("MISMATCH").any():
        write_tables(folder, {"nfl_movement_reference_parity.csv": parity,
                              "nfl_movement_reference_differences.csv": detail})
        raise ValueError("Saved production movement differs from historical reference.")
    if not manifest.is_file():
        print("Legacy cache matches every historical field; reuse assumes raw tracking unchanged.")
    print("PASS: reuse verified production feature CSV; no season tracking scan.")
    return saved
