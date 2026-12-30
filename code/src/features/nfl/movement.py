"""Calculate 1s and 2s snap-relative NFL base movement features. Source: 06_nfl_movement_exploration.ipynb, Cell 6."""

import numpy as np
import pandas as pd

from config import (
    NFL_END_EVENTS, NFL_EXPECTED_DT, NFL_MIN_LATERAL_TRAVEL, NFL_PRESSURE_TIME_TOLERANCE,
    NFL_SNAP_EVENTS, NFL_TIME_TOLERANCE, NFL_WINDOWS, PLAYER_PLAY_KEYS,
)
from src.features.nfl.opportunities import FEATURE_METADATA

MEASURES = [
    "depth_gain", "path_distance", "mean_path_speed", "lateral_travel",
    "longitudinal_travel", "lateral_p90_abs_velocity", "longitudinal_std",
    "longitudinal_to_lateral_travel_ratio", "lateral_net_displacement",
]


def calculate_season_movement(opportunities: pd.DataFrame, tracking: pd.DataFrame, season: int):
    """Apply the original window eligibility logic without dropping invalid rows."""
    keys = PLAYER_PLAY_KEYS
    meta = opportunities[FEATURE_METADATA].copy()
    tracking = tracking.copy()
    tracking["timestamp"] = pd.to_datetime(tracking["time"], errors="coerce")
    tracking = tracking.sort_values(keys + ["timestamp"]).reset_index(drop=True)

    snaps = tracking.loc[tracking["event"].isin(NFL_SNAP_EVENTS)].copy()
    snap_counts = snaps.groupby(keys).size().rename("snap_event_count").reset_index()
    snaps = snaps.drop_duplicates(keys)[keys + ["timestamp", "x", "y"]].rename(
        columns={"timestamp": "snap_time", "x": "snap_x", "y": "snap_y"}
    )
    meta = (meta.merge(snap_counts, on=keys, how="left", validate="one_to_one")
                .merge(snaps, on=keys, how="left", validate="one_to_one"))
    meta["snap_event_count"] = meta["snap_event_count"].fillna(0)
    tracking = tracking.merge(
        meta[keys + ["snap_event_count", "snap_time", "snap_x", "snap_y", "play_direction"]],
        on=keys, how="inner", validate="many_to_one"
    )
    tracking["relative_time_s"] = (tracking["timestamp"] - tracking["snap_time"]).dt.total_seconds()

    # End events are assessed before truncating tracking to the measurement window.
    end_times = (
        tracking.loc[tracking["event"].isin(NFL_END_EVENTS) & tracking["relative_time_s"].ge(0)]
        .groupby(keys)["relative_time_s"].min().rename("recorded_end_time_s").reset_index()
    )
    meta = meta.merge(end_times, on=keys, how="left", validate="one_to_one")

    tracking["direction_sign"] = (tracking["play_direction"].astype(str).str.lower().str.strip()
                                  .map({"right": 1, "left": -1}))
    tracking = tracking.loc[
        tracking["snap_event_count"].eq(1) & tracking["direction_sign"].notna()
        & tracking["relative_time_s"].between(0, max(NFL_WINDOWS) + NFL_TIME_TOLERANCE)
    ].copy()
    tracking["retreat_depth"] = -tracking["direction_sign"] * (tracking["x"] - tracking["snap_x"])
    tracking["lateral_displacement"] = tracking["direction_sign"] * (tracking["y"] - tracking["snap_y"])
    tracking = tracking.sort_values(keys + ["relative_time_s"])
    grouped = tracking.groupby(keys, sort=False)
    tracking["dt_s"] = grouped["relative_time_s"].diff()
    tracking["depth_step"] = grouped["retreat_depth"].diff()
    tracking["lateral_step"] = grouped["lateral_displacement"].diff()
    tracking["step_distance"] = np.hypot(tracking["depth_step"], tracking["lateral_step"])
    tracking["abs_depth_step"] = tracking["depth_step"].abs()
    tracking["abs_lateral_step"] = tracking["lateral_step"].abs()
    tracking["abs_lateral_velocity"] = tracking["abs_lateral_step"] / tracking["dt_s"]
    tracking["valid_interval"] = np.isclose(tracking["dt_s"], NFL_EXPECTED_DT, atol=NFL_TIME_TOLERANCE)
    tracking["valid_coordinates"] = np.isfinite(
        tracking[["retreat_depth", "lateral_displacement"]].to_numpy()
    ).all(axis=1)

    features = meta.copy()
    quality_rows = []
    for window in NFL_WINDOWS:
        prefix = f"nfl_{int(window)}s_"
        intervals = int(round(window / NFL_EXPECTED_DT))
        frames = intervals + 1
        w = tracking.loc[tracking["relative_time_s"].le(window + NFL_TIME_TOLERANCE)]
        g = w.groupby(keys, sort=False)
        summary = g.agg(
            frame_count=("relative_time_s", "size"),
            first_time=("relative_time_s", "min"),
            last_time=("relative_time_s", "max"),
            valid_intervals=("valid_interval", "sum"),
            valid_coordinates=("valid_coordinates", "sum"),
            depth_gain=("retreat_depth", "last"),
            path_distance=("step_distance", "sum"),
            lateral_travel=("abs_lateral_step", "sum"),
            longitudinal_travel=("abs_depth_step", "sum"),
            longitudinal_std=("retreat_depth", "std"),
            lateral_net_displacement=("lateral_displacement", "last"),
        ).reset_index()
        p90 = g["abs_lateral_velocity"].quantile(0.90).rename("lateral_p90_abs_velocity").reset_index()
        summary = summary.merge(p90, on=keys, validate="one_to_one")
        summary["mean_path_speed"] = summary["path_distance"] / window
        summary["longitudinal_to_lateral_travel_ratio"] = (
            summary["longitudinal_travel"] / summary["lateral_travel"].where(
                summary["lateral_travel"].ge(NFL_MIN_LATERAL_TRAVEL)
            )
        )
        summary["tracking_window_valid"] = (
            summary["frame_count"].eq(frames)
            & summary["valid_intervals"].eq(intervals)
            & summary["valid_coordinates"].eq(frames)
            & np.isclose(summary["first_time"], 0)
            & np.isclose(summary["last_time"], window)
        )
        fields = ["tracking_window_valid", *MEASURES]
        summary = summary[keys + fields].rename(columns={c: prefix + c for c in fields})
        features = features.merge(summary, on=keys, how="left", validate="one_to_one")

        tracking_valid = features[prefix + "tracking_window_valid"].eq(True)
        duration_valid = features["dropback_duration"].ge(window)
        end_valid = (features["recorded_end_time_s"].isna()
                     | features["recorded_end_time_s"].ge(window - NFL_TIME_TOLERANCE))
        window_valid = tracking_valid & duration_valid & end_valid
        features[prefix + "window_valid"] = window_valid
        features.loc[~window_valid, [prefix + c for c in MEASURES]] = np.nan

        pressure = features["pressure_flag"]
        pressure_time = pd.to_numeric(features["time_to_pressure_allowed"], errors="coerce")
        valid_pressure_time = (
            pressure_time.notna() & pressure_time.ge(0)
            & pressure_time.le(features["dropback_duration"] + NFL_PRESSURE_TIME_TOLERANCE)
        )
        pre_pressure = pressure.eq(0) | (
            pressure.eq(1) & valid_pressure_time & pressure_time.gt(window)
        )
        features[prefix + "pre_pressure_valid"] = window_valid & pre_pressure
        features[prefix + "pressure_timing_unknown"] = pressure.eq(1) & ~valid_pressure_time
        quality_rows.append({
            "season": season, "window_s": window, "opportunities": len(features),
            "valid_tracking": int(tracking_valid.sum()),
            "valid_duration": int(duration_valid.sum()),
            "valid_end_event": int(end_valid.sum()),
            "valid_windows": int(window_valid.sum()),
            "pre_pressure_windows": int((window_valid & pre_pressure).sum()),
            "valid_window_pct": 100 * window_valid.mean(),
        })
    return features, pd.DataFrame(quality_rows)
