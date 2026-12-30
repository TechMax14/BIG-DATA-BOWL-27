"""Prepare shared Combine recording data without drill-specific alignment.

Source: 01_combine_movement_prep.ipynb, Cells 2–3.
All derived kinematics are computed independently within a recording.
"""

import numpy as np
import pandas as pd

from config import (
    COMBINE_DRILL_NAME_MAP, COMBINE_DRILL_ORDER, COMBINE_RECORDING_KEY,
    COMBINE_EXPECTED_DT, COMBINE_DT_TOLERANCE,
)
from src.data_validation import require_unique_keys

PLAYER_KEY = ["nfl_id", "draft_year"]
PROFILE_COLUMNS = ["nfl_id", "display_name", "draft_year", "nfl_position"]
MOVEMENT_NUMERIC_COLUMNS = ["x", "y", "s", "a", "dis", "dir"]


def initialize_recordings(combine_tracking, combine_results, primary):
    """Join the rebuilt cohort to raw results/tracking and assign stable recording IDs."""
    profiles = primary[PROFILE_COLUMNS].copy()
    require_unique_keys(profiles, PLAYER_KEY, "primary cohort")
    require_unique_keys(profiles, ["nfl_id"], "primary cohort")
    require_unique_keys(combine_results, PLAYER_KEY, "Combine results")
    profiles = profiles.merge(
        combine_results, on=PLAYER_KEY, how="left", validate="one_to_one",
        indicator="combine_results_match",
    )
    n_matches = int(profiles["combine_results_match"].eq("both").sum())
    profiles = profiles.drop(columns="combine_results_match")
    tracking_all = combine_tracking.loc[combine_tracking["entity_type"].eq("PLAYER")].merge(
        profiles[PROFILE_COLUMNS], on=PLAYER_KEY, how="inner", validate="many_to_one",
    )
    # Preserve the original broad match followed by exact-name confirmation.
    names = tracking_all["drill_name"].astype("string").str.upper()
    wave = names.str.contains("WAVE", na=False)
    drop = names.str.contains(r"PASS.*RUSH.*DROP", regex=True, na=False)
    mirror = names.str.contains("MIRROR", na=False)
    match_count = wave.astype(int) + drop.astype(int) + mirror.astype(int)
    if match_count.gt(1).any():
        raise ValueError("Overlapping Combine drill classifications.")
    tracking = tracking_all.loc[match_count.eq(1)].copy()
    tracking["drill_group"] = np.select(
        [mask.loc[tracking.index].to_numpy(dtype=bool) for mask in (wave, drop, mirror)],
        COMBINE_DRILL_ORDER, default="unclassified",
    )
    confirmed = tracking["drill_name"].map(COMBINE_DRILL_NAME_MAP)
    if confirmed.isna().any() or not confirmed.eq(tracking["drill_group"]).all():
        raise ValueError("Unexpected source drill name; inspect mapping before proceeding.")
    if tracking.empty:
        raise ValueError("No selected Combine tracking frames.")
    if tracking[COMBINE_RECORDING_KEY].isna().any(axis=None):
        raise ValueError("Missing recording keys.")
    # Keep the original deterministic surrogate ID, including all three drills.
    tracking["recording_id"] = tracking.groupby(
        COMBINE_RECORDING_KEY, sort=True,
    ).ngroup().astype("int64")
    inventory = tracking.groupby(
        ["recording_id", *COMBINE_RECORDING_KEY, "display_name", "nfl_position", "drill_group"],
        dropna=False,
    ).agg(
        frames=("time", "size"),
        unique_timestamps=("time", "nunique"),
        first_timestamp=("time", "min"),
        last_timestamp=("time", "max"),
    ).reset_index()
    inventory["duplicate_timestamp_excess"] = inventory["frames"] - inventory["unique_timestamps"]
    require_unique_keys(inventory, ["recording_id"], "Combine recording inventory")
    require_unique_keys(inventory, COMBINE_RECORDING_KEY, "Combine recording inventory")
    return tracking, profiles, inventory, len(tracking_all), n_matches


def preprocess_combine_movement(
    tracking_df,
    expected_dt=COMBINE_EXPECTED_DT,
    dt_tolerance=COMBINE_DT_TOLERANCE
):
    """
    Construct preliminary frame-level movement variables
    independently within each Combine drill recording.

    Original tracking variables are preserved.

    No smoothing, movement onset detection, drill phase
    segmentation, or football-relative normalization
    is performed in this function.
    """

    df = tracking_df.copy()

    required_columns = [
        "recording_id",
        "time",
        "x", "y", "s", "a", "dis", "dir"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # ------------------------------------------------------------------------
    # A. Parse timestamps and numeric measurements
    # ------------------------------------------------------------------------

    df["timestamp"] = pd.to_datetime(
        df["time"],
        errors="coerce"
    )

    if df["timestamp"].isna().any():
        raise ValueError(
            "Missing or invalid tracking timestamps detected."
        )

    for col in MOVEMENT_NUMERIC_COLUMNS:

        df[col] = (
            pd.to_numeric(df[col], errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
        )

    # ------------------------------------------------------------------------
    # B. Sort observations within recordings
    # ------------------------------------------------------------------------

    df = (
        df.sort_values(
            ["recording_id", "timestamp"],
            kind="stable"
        )
        .reset_index(drop=True)
    )

    if df.duplicated(
        ["recording_id", "timestamp"]
    ).any():
        raise ValueError(
            "Duplicate recording timestamps detected."
        )

    grouped = df.groupby(
        "recording_id",
        sort=False
    )

    df["frame_idx"] = grouped.cumcount()

    df["is_first_frame"] = (
        df["frame_idx"].eq(0)
    )

    # ------------------------------------------------------------------------
    # C. Calculate elapsed time and frame intervals
    # ------------------------------------------------------------------------

    recording_start = grouped[
        "timestamp"
    ].transform("first")

    df["elapsed_s"] = (
        df["timestamp"] - recording_start
    ).dt.total_seconds()

    df["dt_s"] = (
        grouped["timestamp"]
        .diff()
        .dt.total_seconds()
    )

    df["valid_dt"] = (
        df["dt_s"].notna()
        & df["dt_s"].gt(0)
        & df["dt_s"]
        .sub(expected_dt)
        .abs()
        .le(dt_tolerance)
    )

    df["irregular_interval"] = (
        ~df["is_first_frame"]
        & ~df["valid_dt"]
    )

    # ------------------------------------------------------------------------
    # D. Coordinate availability and recording-relative position
    # ------------------------------------------------------------------------

    df["valid_xy"] = (
        df[["x", "y"]]
        .notna()
        .all(axis=1)
    )

    # Use the actual first observation rather than
    # independently selecting the first non-null x and y.

    start_x = grouped["x"].transform(
        lambda values: values.iloc[0]
    )

    start_y = grouped["y"].transform(
        lambda values: values.iloc[0]
    )

    df["x_rel"] = df["x"] - start_x
    df["y_rel"] = df["y"] - start_y

    df["distance_from_start"] = np.hypot(
        df["x_rel"],
        df["y_rel"]
    )

    # ------------------------------------------------------------------------
    # E. Frame-to-frame coordinate displacement
    # ------------------------------------------------------------------------

    df["dx"] = grouped["x"].diff()
    df["dy"] = grouped["y"].diff()

    df["step_distance"] = np.hypot(
        df["dx"],
        df["dy"]
    )

    previous_valid_xy = (
        df.groupby("recording_id")["valid_xy"]
        .shift(fill_value=False)
    )

    df["valid_motion_interval"] = (
        df["valid_dt"]
        & df["valid_xy"]
        & previous_valid_xy
    )

    # ------------------------------------------------------------------------
    # F. Coordinate-derived velocity
    # ------------------------------------------------------------------------

    valid = df["valid_motion_interval"]

    df["vx_coord"] = np.nan
    df["vy_coord"] = np.nan

    df.loc[valid, "vx_coord"] = (
        df.loc[valid, "dx"]
        / df.loc[valid, "dt_s"]
    )

    df.loc[valid, "vy_coord"] = (
        df.loc[valid, "dy"]
        / df.loc[valid, "dt_s"]
    )

    df["speed_coord"] = np.hypot(
        df["vx_coord"],
        df["vy_coord"]
    )

    # Mathematical movement angle:
    # 0 degrees = positive x-axis.
    # 90 degrees = positive y-axis.
    # This is NOT necessarily the supplied dir convention.

    df["movement_angle_xy"] = (
        np.degrees(
            np.arctan2(
                df["vy_coord"],
                df["vx_coord"]
            )
        ) + 360
    ) % 360

    df.loc[
        df["speed_coord"].eq(0),
        "movement_angle_xy"
    ] = np.nan

    # ------------------------------------------------------------------------
    # G. Coordinate-derived acceleration
    # ------------------------------------------------------------------------

    grouped = df.groupby(
        "recording_id",
        sort=False
    )

    previous_valid_motion = (
        grouped["valid_motion_interval"]
        .shift(fill_value=False)
    )

    df["valid_acceleration_interval"] = (
        df["valid_motion_interval"]
        & previous_valid_motion
    )

    valid_acc = df["valid_acceleration_interval"]

    dvx = grouped["vx_coord"].diff()
    dvy = grouped["vy_coord"].diff()
    dspeed = grouped["speed_coord"].diff()

    # Velocity estimates describe intervals.
    # Their midpoint-to-midpoint separation is the
    # average of consecutive interval durations.

    velocity_dt = (
        df["dt_s"]
        + grouped["dt_s"].shift()
    ) / 2

    df["ax_coord"] = np.nan
    df["ay_coord"] = np.nan
    df["speed_change_rate"] = np.nan

    df.loc[valid_acc, "ax_coord"] = (
        dvx.loc[valid_acc]
        / velocity_dt.loc[valid_acc]
    )

    df.loc[valid_acc, "ay_coord"] = (
        dvy.loc[valid_acc]
        / velocity_dt.loc[valid_acc]
    )

    df.loc[valid_acc, "speed_change_rate"] = (
        dspeed.loc[valid_acc]
        / velocity_dt.loc[valid_acc]
    )

    df["accel_magnitude_coord"] = np.hypot(
        df["ax_coord"],
        df["ay_coord"]
    )

    # ------------------------------------------------------------------------
    # H. Preliminary supplied-versus-derived comparisons
    # ------------------------------------------------------------------------

    df["speed_difference"] = (
        df["speed_coord"] - df["s"]
    )

    df["speed_abs_difference"] = (
        df["speed_difference"].abs()
    )

    df["valid_step_distance"] = (
        df["step_distance"]
        .where(df["valid_motion_interval"])
    )

    # Observed distance across valid intervals only.
    # Missing intervals are not reconstructed.

    df["cumulative_valid_distance"] = (
        df["valid_step_distance"]
        .fillna(0)
        .groupby(df["recording_id"])
        .cumsum()
    )

    return df

def summarize_recording_quality(combine_movement):
    """Reproduce quality metrics prior to any drill-specific processing."""
    quality = combine_movement.groupby(
        ["recording_id", "nfl_id", "display_name", "draft_year", "nfl_position",
         "drill_group", "drill_name", "attempt"], dropna=False,
    ).agg(
        frames=("frame_idx", "size"),
        duration_s=("elapsed_s", "max"),
        median_dt_s=("dt_s", "median"),
        min_dt_s=("dt_s", "min"),
        max_dt_s=("dt_s", "max"),
        irregular_intervals=("irregular_interval", "sum"),
        valid_coordinate_frames=("valid_xy", "sum"),
        valid_motion_intervals=("valid_motion_interval", "sum"),
        valid_acceleration_intervals=("valid_acceleration_interval", "sum"),
        observed_path_distance=("valid_step_distance", lambda x: x.sum(min_count=1)),
        mean_sensor_speed=("s", "mean"),
        mean_coord_speed=("speed_coord", "mean"),
        peak_sensor_speed=("s", "max"),
        peak_coord_speed=("speed_coord", "max"),
        mean_speed_abs_difference=("speed_abs_difference", "mean"),
    ).reset_index()
    quality["expected_intervals"] = quality["frames"] - 1
    quality["expected_accel_intervals"] = (quality["frames"] - 2).clip(lower=0)
    quality["motion_interval_coverage_pct"] = (
        quality["valid_motion_intervals"] / quality["expected_intervals"].replace(0, np.nan) * 100
    )
    quality["coordinate_coverage_pct"] = quality["valid_coordinate_frames"] / quality["frames"] * 100
    quality["complete_motion_recording"] = (
        quality["frames"].gt(1)
        & quality["irregular_intervals"].eq(0)
        & quality["valid_coordinate_frames"].eq(quality["frames"])
        & quality["valid_motion_intervals"].eq(quality["expected_intervals"])
    )
    return quality


def summarize_drill_coverage(inventory, profiles):
    """Retain coverage by prospect and drill, including missing drills."""
    order = list(COMBINE_DRILL_ORDER)
    player = inventory.groupby([*PLAYER_KEY, "drill_group"]).size().unstack(fill_value=0)
    player = player.reindex(columns=order, fill_value=0).rename_axis(columns=None).reset_index()
    player = profiles[PROFILE_COLUMNS].merge(player, on=PLAYER_KEY, how="left", validate="one_to_one")
    player[order] = player[order].fillna(0).astype(int)
    player["total_recordings"] = player[order].sum(axis=1)
    player["drills_available"] = player[order].gt(0).sum(axis=1)
    drill = inventory.groupby("drill_group").agg(
        players=("nfl_id", "nunique"), recordings=("recording_id", "nunique"),
        frames=("frames", "sum"), median_frames=("frames", "median"),
        min_frames=("frames", "min"), max_frames=("frames", "max"),
        duplicate_timestamp_excess=("duplicate_timestamp_excess", "sum"),
    ).reindex(order)
    drill["player_coverage_pct"] = drill["players"] / len(profiles) * 100
    drill["recordings_per_player"] = drill["recordings"] / drill["players"]
    return player, drill.reset_index()


def summarize_drill_quality(quality, movement):
    """Audit interval coverage, supplied versus coordinate speed, and missingness."""
    summary = quality.groupby("drill_group").agg(
        recordings=("recording_id", "size"),
        complete_recordings=("complete_motion_recording", "sum"),
        total_frames=("frames", "sum"),
        expected_intervals=("expected_intervals", "sum"),
        irregular_intervals=("irregular_intervals", "sum"),
        valid_motion_intervals=("valid_motion_intervals", "sum"),
        valid_acceleration_intervals=("valid_acceleration_intervals", "sum"),
        median_duration_s=("duration_s", "median"),
        min_duration_s=("duration_s", "min"),
        max_duration_s=("duration_s", "max"),
    ).reindex(COMBINE_DRILL_ORDER)
    summary["motion_coverage_pct"] = summary["valid_motion_intervals"] / summary["expected_intervals"] * 100
    rows = []
    for drill_group, group in movement.groupby("drill_group"):
        paired = group[["s", "speed_coord"]].dropna()
        difference = paired["speed_coord"] - paired["s"]
        rows.append({
            "drill_group": drill_group, "paired_frames": len(paired),
            "mean_sensor_speed": paired["s"].mean(),
            "mean_coord_speed": paired["speed_coord"].mean(),
            "mean_difference": difference.mean(), "mae": difference.abs().mean(),
            "rmse": np.sqrt(difference.pow(2).mean()),
            "pearson_r": paired["s"].corr(paired["speed_coord"]),
        })
    speed = pd.DataFrame(rows).set_index("drill_group").reindex(COMBINE_DRILL_ORDER).reset_index()
    cols = ["x", "y", "s", "a", "dis", "dir", "elapsed_s", "dt_s", "vx_coord", "vy_coord",
            "speed_coord", "ax_coord", "ay_coord", "speed_change_rate", "accel_magnitude_coord"]
    missing = pd.DataFrame({
        "missing_frames": movement[cols].isna().sum(), "missing_pct": movement[cols].isna().mean() * 100,
    }).rename_axis("measurement").reset_index()
    return summary.reset_index(), speed, missing
