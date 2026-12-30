"""Pass Rush Drop movement alignment and feature calculation.

Source: 02_pass_rush_drop_features.ipynb, Cells 5–7, 9, 12–13.
Drill-relative positive depth runs toward decreasing field x. Observed y
directions do not encode verified anatomical or stance labels.
"""

import numpy as np
import pandas as pd

from config import (
    DROP_ALIGNMENT_CONFIG, DROP_FEATURE_CONFIG, DROP_FINAL_CANDIDATES,
    DROP_PLAYER_KEYS, DROP_DIRECTION_COLUMNS, DROP_DIRECTION_LABELS,
    DROP_DIRECTION_METHODS,
)
from src.data_validation import require_unique_keys

def detect_movement_onset(
    group,
    threshold=0.75,
    sustained_frames=3
):
    """
    Identify the first observation in a sustained sequence
    of supplied speed values above a specified threshold.

    This is an operational movement-onset proxy,
    not a measurement of reaction time.
    """

    group = group.sort_values("frame_idx")

    speed = group["s"].to_numpy(dtype=float)
    time = group["elapsed_s"].to_numpy(dtype=float)
    valid_dt = group["valid_dt"].to_numpy(dtype=bool)

    for i in range(len(group) - sustained_frames + 1):

        end = i + sustained_frames

        speed_window = speed[i:end]

        continuous = valid_dt[i + 1:end].all()

        if (
            np.isfinite(speed_window).all()
            and (speed_window >= threshold).all()
            and continuous
        ):
            return i, time[i]

    return None, np.nan

def first_depth_crossing(
    group,
    target_depth,
    depth_col="depth_recording"
):
    """
    Estimate first crossing of a longitudinal depth landmark.

    Linear interpolation is permitted only between
    consecutive valid tracking observations.

    No extrapolation is performed.
    """

    depth = group[depth_col].to_numpy(dtype=float)
    time = group["elapsed_s"].to_numpy(dtype=float)
    valid = group["valid_motion_interval"].to_numpy(dtype=bool)

    for i in range(1, len(group)):

        if not (
            np.isfinite(depth[i - 1])
            and np.isfinite(depth[i])
        ):
            continue

        if depth[i - 1] < target_depth <= depth[i]:

            # Do not silently skip an invalid first crossing.
            if not valid[i]:
                return np.nan

            fraction = (
                (target_depth - depth[i - 1])
                / (depth[i] - depth[i - 1])
            )

            return (
                time[i - 1]
                + fraction * (time[i] - time[i - 1])
            )

    return np.nan

def interpolate_observation(
    group,
    target_time,
    column
):
    """
    Interpolate a variable at an observed elapsed time.

    Do not extrapolate or interpolate across invalid
    tracking intervals.
    """

    if not np.isfinite(target_time):
        return np.nan

    time = group["elapsed_s"].to_numpy(dtype=float)
    values = group[column].to_numpy(dtype=float)

    if target_time < time[0] or target_time > time[-1]:
        return np.nan

    exact = np.flatnonzero(
        np.isclose(time, target_time, atol=1e-8, rtol=0)
    )

    if len(exact):
        return values[exact[0]]

    right = np.searchsorted(time, target_time)
    left = right - 1

    if not group["valid_motion_interval"].iloc[right]:
        return np.nan

    if not np.isfinite(values[[left, right]]).all():
        return np.nan

    return np.interp(
        target_time,
        time[[left, right]],
        values[[left, right]]
    )

def classify_lateral_direction(
    displacement,
    threshold=0.25
):
    """
    Classify observed coordinate direction without
    assigning official RIGHT/LEFT or stance labels.
    """

    if not np.isfinite(displacement):
        return "unavailable"

    if displacement > threshold:
        return "y_positive"

    if displacement < -threshold:
        return "y_negative"

    return "ambiguous"

def valid_observed_window(
    group,
    start_time,
    duration
):
    """
    Confirm continuous coordinate coverage over
    a requested observation window.
    """

    if not np.isfinite(start_time):
        return False

    end_time = start_time + duration

    time = group["elapsed_s"].to_numpy(dtype=float)

    if end_time > time[-1] + 1e-8:
        return False

    left = np.searchsorted(
        time, start_time, side="right"
    ) - 1

    right = np.searchsorted(
        time, end_time - 1e-8, side="left"
    )

    if left < 0 or right >= len(group):
        return False

    window = group.iloc[left:right + 1]

    return bool(
        window["valid_xy"].all()
        and window["valid_motion_interval"].iloc[1:].all()
    )

def align_drop_recordings(movement):
    """Preserve recording-relative and onset-relative coordinate systems and landmarks."""
    drop_movement = movement.loc[movement["drill_group"].eq("pass_rush_drop")].copy()
    if drop_movement.empty:
        raise ValueError("No Pass Rush Drop tracking observations.")
    require_unique_keys(drop_movement, ["recording_id", "frame_idx"], "Pass Rush Drop frames")
    drop_aligned = drop_movement.sort_values(["recording_id", "frame_idx"]).reset_index(drop=True)
    drop_aligned["depth_recording"] = -drop_aligned["x_rel"]
    drop_aligned["depth_velocity"] = -drop_aligned["vx_coord"]
    alignment_rows = []
    aligned_recordings = []

    for recording_id, group in drop_aligned.groupby(
        "recording_id",
        sort=False
    ):

        group = group.copy().reset_index(drop=True)

        first = group.iloc[0]

        row = {
            "recording_id": recording_id,
            "nfl_id": first["nfl_id"],
            "display_name": first["display_name"],
            "draft_year": first["draft_year"],
            "nfl_position": first["nfl_position"],
            "attempt": first["attempt"],
            "duration_s": group["elapsed_s"].iloc[-1],
            "initial_sensor_speed": first["s"],
            "max_recording_depth": group["depth_recording"].max()
        }

        # A. Alternative onset thresholds

        onset_results = {}

        for threshold in DROP_ALIGNMENT_CONFIG["onset_thresholds"]:

            onset_idx, onset_time = detect_movement_onset(
                group,
                threshold=threshold,
                sustained_frames=DROP_ALIGNMENT_CONFIG[
                    "sustained_frames"
                ]
            )

            onset_results[threshold] = (onset_idx, onset_time)

            label = f"{threshold:.2f}".replace(".", "p")

            row[f"onset_{label}_s"] = onset_time

        primary_threshold = DROP_ALIGNMENT_CONFIG[
            "primary_onset_threshold"
        ]

        onset_idx, onset_time = onset_results[primary_threshold]

        row["onset_s"] = onset_time
        row["onset_detected"] = onset_idx is not None

        available_onsets = [
            value[1]
            for value in onset_results.values()
            if np.isfinite(value[1])
        ]

        row["all_onset_thresholds_detected"] = (
            len(available_onsets)
            == len(DROP_ALIGNMENT_CONFIG["onset_thresholds"])
        )

        row["onset_threshold_range_s"] = (
            max(available_onsets) - min(available_onsets)
            if row["all_onset_thresholds_detected"]
            else np.nan
        )

        row["possible_active_start"] = bool(
            np.isfinite(first["s"])
            and first["s"] >= 0.50
        )

        # B. Preserve recording-relative and onset-relative
        #    reference systems independently.

        group["onset_elapsed_s"] = np.nan
        group["depth_onset"] = np.nan
        group["lateral_onset"] = np.nan

        row["depth_at_onset"] = np.nan
        row["lateral_at_onset"] = np.nan

        if onset_idx is not None:

            onset_frame = group.iloc[onset_idx]

            group["onset_elapsed_s"] = (
                group["elapsed_s"] - onset_time
            )

            group["depth_onset"] = (
                onset_frame["x"] - group["x"]
            )

            group["lateral_onset"] = (
                group["y"] - onset_frame["y"]
            )

            row["depth_at_onset"] = onset_frame[
                "depth_recording"
            ]

            row["lateral_at_onset"] = onset_frame["y_rel"]

        # C. Recording-relative longitudinal landmarks

        for depth in DROP_ALIGNMENT_CONFIG["depth_landmarks"]:

            label = int(depth)

            crossing_time = first_depth_crossing(
                group,
                target_depth=depth
            )

            row[f"reached_{label}yd"] = np.isfinite(
                crossing_time
            )

            row[f"time_to_{label}yd_recording_s"] = crossing_time

            row[f"time_to_{label}yd_onset_s"] = (
                crossing_time - onset_time
                if (
                    np.isfinite(crossing_time)
                    and np.isfinite(onset_time)
                    and crossing_time >= onset_time
                )
                else np.nan
            )

            row[f"lateral_at_{label}yd"] = interpolate_observation(
                group,
                crossing_time,
                "y_rel"
            )

            row[f"speed_at_{label}yd"] = interpolate_observation(
                group,
                crossing_time,
                "s"
            )

        # D. Observed directional indicators

        row["direction_at_2yd"] = classify_lateral_direction(
            row["lateral_at_2yd"],
            DROP_ALIGNMENT_CONFIG["direction_threshold"]
        )

        row["direction_at_4yd"] = classify_lateral_direction(
            row["lateral_at_4yd"],
            DROP_ALIGNMENT_CONFIG["direction_threshold"]
        )

        row["endpoint_direction"] = classify_lateral_direction(
            group["y_rel"].iloc[-1],
            DROP_ALIGNMENT_CONFIG["direction_threshold"]
        )

        row["early_direction_agreement"] = (
            row["direction_at_2yd"] == row["direction_at_4yd"]
            and row["direction_at_2yd"] in [
                "y_positive", "y_negative"
            ]
        )

        # E. Recording boundary diagnostics

        row["extended_depth_flag"] = (
            row["max_recording_depth"]
            > DROP_ALIGNMENT_CONFIG["extended_depth_threshold"]
        )

        row["short_depth_flag"] = (
            row["max_recording_depth"]
            < 10.0 - DROP_ALIGNMENT_CONFIG["finish_tolerance"]
        )

        row["near_finish_without_crossing"] = (
            not row["reached_10yd"]
            and not row["short_depth_flag"]
        )

        row["post_finish_duration_s"] = (
            row["duration_s"]
            - row["time_to_10yd_recording_s"]
            if row["reached_10yd"]
            else np.nan
        )

        # F. Feature-window coverage

        for window in DROP_ALIGNMENT_CONFIG["feature_windows"]:

            label = f"{window:.1f}".replace(".", "p")

            row[f"valid_window_{label}s"] = valid_observed_window(
                group,
                start_time=onset_time,
                duration=window
            )

        alignment_rows.append(row)
        aligned_recordings.append(group)

    drop_alignment = pd.DataFrame(alignment_rows)

    drop_aligned = pd.concat(
        aligned_recordings,
        ignore_index=True
    )

    if len(drop_aligned) != len(drop_movement):
        raise ValueError("Pass Rush Drop alignment changed the frame count.")
    require_unique_keys(drop_alignment, ["recording_id"], "Pass Rush Drop alignment")
    if len(drop_alignment) != drop_movement["recording_id"].nunique():
        raise ValueError("Pass Rush Drop alignment changed the recording count.")
    return drop_aligned, drop_alignment

def get_window_label(window_s):
    """Convert a numeric window into a column-name label."""

    return f"{window_s:.1f}".replace(".", "p") + "s"

def extract_movement_window(
    group,
    start_time,
    window_s
):
    """
    Extract movement features within a continuous observation window.

    Coordinate endpoints are interpolated when necessary.

    Speed summaries use supplied sensor speed.
    Coordinate displacement and path distance are calculated
    from observed x/y positions.

    No extrapolation or interpolation across invalid intervals.
    """

    feature_names = [
        "depth_gain",
        "lateral_displacement",
        "absolute_lateral_displacement",
        "lateral_travel",
        "longitudinal_travel",
        "path_distance",
        "mean_depth_velocity",
        "mean_absolute_lateral_velocity",
        "mean_speed",
        "peak_speed",
        "speed_change",
        "mean_speed_change_rate"
    ]

    features = {
        name: np.nan for name in feature_names
    }

    features["valid"] = False

    if not valid_observed_window(
        group,
        start_time=start_time,
        duration=window_s
    ):
        return features

    end_time = start_time + window_s

    # Exact window endpoints plus interior observations.
    interior = group.loc[
        group["elapsed_s"].gt(start_time + 1e-8)
        & group["elapsed_s"].lt(end_time - 1e-8),
        ["elapsed_s", "x", "y", "s"]
    ].copy()

    boundary_rows = []

    for boundary_time in [start_time, end_time]:

        boundary_rows.append({
            "elapsed_s": boundary_time,
            "x": interpolate_observation(
                group, boundary_time, "x"
            ),
            "y": interpolate_observation(
                group, boundary_time, "y"
            ),
            "s": interpolate_observation(
                group, boundary_time, "s"
            )
        })

    window = (
        pd.concat(
            [
                pd.DataFrame(boundary_rows),
                interior
            ],
            ignore_index=True
        )
        .sort_values("elapsed_s")
        .reset_index(drop=True)
    )

    x = window["x"].to_numpy(dtype=float)
    y = window["y"].to_numpy(dtype=float)
    speed = window["s"].to_numpy(dtype=float)
    time = window["elapsed_s"].to_numpy(dtype=float)

    if not (
        np.isfinite(x).all()
        and np.isfinite(y).all()
        and (np.diff(time) > 0).all()
    ):
        return features

    dx = np.diff(x)
    dy = np.diff(y)

    depth_gain = x[0] - x[-1]
    lateral_displacement = y[-1] - y[0]

    lateral_travel = np.abs(dy).sum()
    longitudinal_travel = np.abs(dx).sum()

    path_distance = np.hypot(dx, dy).sum()

    features.update({
        "valid": True,
        "depth_gain": depth_gain,
        "lateral_displacement": lateral_displacement,
        "absolute_lateral_displacement": abs(
            lateral_displacement
        ),
        "lateral_travel": lateral_travel,
        "longitudinal_travel": longitudinal_travel,
        "path_distance": path_distance,
        "mean_depth_velocity": (
            depth_gain / window_s
        ),
        "mean_absolute_lateral_velocity": (
            lateral_travel / window_s
        )
    })

    # Speed features require their own finite-value check.
    # Missing speed does not invalidate coordinate features.

    if np.isfinite(speed).all():

        # Trapezoidal time-weighted mean speed.
        speed_integral = np.sum(
            0.5
            * (speed[:-1] + speed[1:])
            * np.diff(time)
        )

        features.update({
            "mean_speed": speed_integral / window_s,
            "peak_speed": speed.max(),
            "speed_change": speed[-1] - speed[0],
            "mean_speed_change_rate": (
                (speed[-1] - speed[0]) / window_s
            )
        })

    return features

def extract_landmark_segment(
    group,
    start_time,
    end_time
):
    """
    Extract movement within a longitudinal landmark segment.

    Segment duration is independent of the selected onset threshold.
    """

    if not (
        np.isfinite(start_time)
        and np.isfinite(end_time)
        and end_time > start_time
    ):
        return extract_movement_window(
            group,
            start_time=np.nan,
            window_s=1.0
        )

    return extract_movement_window(
        group,
        start_time=start_time,
        window_s=end_time - start_time
    )

def extract_drop_recording_features(drop_aligned, drop_alignment):
    """Generate bounded time/landmark features and onset-threshold sensitivity."""
    drop_feature_rows = []

    alignment_lookup = drop_alignment.set_index(
        "recording_id"
    )

    for recording_id, group in drop_aligned.groupby(
        "recording_id",
        sort=False
    ):

        group = (
            group.sort_values("frame_idx")
            .reset_index(drop=True)
        )

        alignment = alignment_lookup.loc[recording_id]

        # Preserve recording metadata and alignment diagnostics.
        row = alignment.to_dict()

        row["recording_id"] = recording_id

        row["onset_sensitive_flag"] = bool(
            not alignment["all_onset_thresholds_detected"]
            or alignment["onset_threshold_range_s"]
            > DROP_FEATURE_CONFIG[
                "onset_sensitivity_flag_s"
            ]
        )

        # ------------------------------------------------------------------------
        # A. Standardized time-window movement features
        # ------------------------------------------------------------------------

        reference_times = {
            "recording": group["elapsed_s"].iloc[0],
            "onset": alignment["onset_s"]
        }

        for reference, start_time in reference_times.items():

            for window_s in DROP_FEATURE_CONFIG["windows_s"]:

                label = get_window_label(window_s)

                features = extract_movement_window(
                    group,
                    start_time=start_time,
                    window_s=window_s
                )

                for name, value in features.items():

                    row[
                        f"{reference}_{label}_{name}"
                    ] = value

        # ------------------------------------------------------------------------
        # B. Landmark-based movement features
        # ------------------------------------------------------------------------

        for depth in [2, 4, 10]:

            crossing_time = alignment[
                f"time_to_{depth}yd_recording_s"
            ]

            onset_duration = alignment[
                f"time_to_{depth}yd_onset_s"
            ]

            depth_at_onset = alignment["depth_at_onset"]

            row[f"recording_to_{depth}yd_mean_depth_velocity"] = (
                depth / crossing_time
                if (
                    np.isfinite(crossing_time)
                    and crossing_time > 0
                )
                else np.nan
            )

            row[f"onset_to_{depth}yd_mean_depth_velocity"] = (
                (depth - depth_at_onset) / onset_duration
                if (
                    np.isfinite(onset_duration)
                    and np.isfinite(depth_at_onset)
                    and onset_duration > 0
                )
                else np.nan
            )

        for start_depth, end_depth in (
            DROP_FEATURE_CONFIG["depth_segments"]
        ):

            start_time = alignment[
                f"time_to_{start_depth}yd_recording_s"
            ]

            end_time = alignment[
                f"time_to_{end_depth}yd_recording_s"
            ]

            prefix = f"segment_{start_depth}to{end_depth}yd"

            segment_features = extract_landmark_segment(
                group,
                start_time=start_time,
                end_time=end_time
            )

            row[f"{prefix}_duration_s"] = (
                end_time - start_time
                if (
                    np.isfinite(start_time)
                    and np.isfinite(end_time)
                    and end_time > start_time
                )
                else np.nan
            )

            for name, value in segment_features.items():

                row[f"{prefix}_{name}"] = value

        # ------------------------------------------------------------------------
        # C. Feature sensitivity to movement onset definition
        # ------------------------------------------------------------------------

        sensitivity_features = [
            "depth_gain",
            "lateral_travel",
            "mean_speed",
            "peak_speed"
        ]

        for window_s in DROP_FEATURE_CONFIG["primary_windows_s"]:

            label = get_window_label(window_s)

            threshold_values = {
                name: [] for name in sensitivity_features
            }

            for threshold in DROP_FEATURE_CONFIG["onset_thresholds"]:

                threshold_label = (
                    f"{threshold:.2f}".replace(".", "p")
                )

                start_time = alignment[
                    f"onset_{threshold_label}_s"
                ]

                features = extract_movement_window(
                    group,
                    start_time=start_time,
                    window_s=window_s
                )

                for name in sensitivity_features:

                    value = features[name]

                    threshold_values[name].append(value)

                    row[
                        f"onset_{threshold_label}_{label}_{name}"
                    ] = value

            for name, values in threshold_values.items():

                values = np.asarray(values, dtype=float)

                row[
                    f"sensitivity_{label}_{name}_range"
                ] = (
                    values.max() - values.min()
                    if np.isfinite(values).all()
                    else np.nan
                )

        drop_feature_rows.append(row)

    drop_features = pd.DataFrame(drop_feature_rows)

    require_unique_keys(drop_features, ["recording_id"], "Pass Rush Drop features")
    if set(drop_features["recording_id"]) != set(drop_alignment["recording_id"]):
        raise ValueError("Pass Rush Drop extraction changed recording membership.")
    return drop_features

def classify_direction_consensus(row):

    observed = [
        row[col]
        for col in DROP_DIRECTION_COLUMNS
        if row[col] in DROP_DIRECTION_LABELS
    ]

    unique_directions = set(observed)

    if len(unique_directions) > 1:
        return "conflicting"

    if len(observed) >= 2:
        return observed[0]

    return "ambiguous"

def summarize_direction_methods(recordings):
    """Report observed direction support and exact two-recording pairs by class."""
    direction_method_rows = []

    for method in DROP_DIRECTION_METHODS:

        for year, group in recordings.groupby(
            "draft_year"
        ):

            definite = group[method].isin(
                DROP_DIRECTION_LABELS
            )

            paired_players = 0
            opposite_pairs = 0
            same_direction_pairs = 0
            uncertain_pairs = 0

            for _, player_group in group.groupby("nfl_id"):

                if len(player_group) != 2:
                    continue

                paired_players += 1

                labels = player_group[method].tolist()

                if set(labels) == set(DROP_DIRECTION_LABELS):
                    opposite_pairs += 1

                elif (
                    all(
                        label in DROP_DIRECTION_LABELS
                        for label in labels
                    )
                    and len(set(labels)) == 1
                ):
                    same_direction_pairs += 1

                else:
                    uncertain_pairs += 1

            direction_method_rows.append({
                "method": method,
                "draft_year": year,
                "recordings": len(group),
                "definite_recordings": definite.sum(),
                "definite_pct": 100 * definite.mean(),
                "paired_players": paired_players,
                "opposite_pairs": opposite_pairs,
                "same_direction_pairs": same_direction_pairs,
                "uncertain_pairs": uncertain_pairs
            })

    drop_direction_method_summary = pd.DataFrame(
        direction_method_rows
    )
    return drop_direction_method_summary

def build_drop_player_export(recordings, metadata):
    """Median of available recordings; retain every Drop prospect and counts."""
    metadata = metadata[DROP_PLAYER_KEYS].drop_duplicates().set_index("nfl_id")
    if not metadata.index.is_unique:
        raise ValueError("Multiple player metadata records for Pass Rush Drop.")
    features = (
        recordings.groupby("nfl_id")[DROP_FINAL_CANDIDATES].median()
        .reindex(metadata.index).add_prefix("drop_")
    )
    counts = (
        recordings.groupby("nfl_id")[DROP_FINAL_CANDIDATES].count()
        .reindex(metadata.index, fill_value=0).add_prefix("drop_").add_suffix("__n_valid")
    )
    recording_counts = (
        recordings.groupby("nfl_id").size().reindex(metadata.index, fill_value=0)
        .rename("drop_n_recordings")
    )
    return (
        metadata.join(recording_counts).join(features).join(counts)
        .reset_index().sort_values(["draft_year", "nfl_id"]).reset_index(drop=True)
    )


def aggregate_drop_profiles(recordings):
    """Build primary, sensitivity and directional profiles with original quality counts."""
    metadata = recordings[DROP_PLAYER_KEYS].drop_duplicates()
    require_unique_keys(metadata, ["nfl_id"], "Drop player metadata")
    sensitivity = recordings.loc[~recordings["sensitivity_flag"]].copy()
    quality = recordings.groupby("nfl_id").agg(
        drop_n_original_recordings=("recording_id", "size"),
        drop_n_reviewed=("reviewed_flag", "sum"),
        drop_n_onset_sensitive=("onset_sensitive_flag", "sum"),
        drop_n_inspection_sensitive=("inspection_sensitive_flag", "sum"),
        drop_n_sensitivity_flagged=("sensitivity_flag", "sum"),
    ).reset_index()
    primary_table = build_drop_player_export(recordings, metadata).merge(
        quality, on="nfl_id", validate="one_to_one",
    )
    sensitivity_table = build_drop_player_export(sensitivity, metadata).merge(
        quality, on="nfl_id", validate="one_to_one",
    )
    outputs = []
    for method in DROP_DIRECTION_METHODS:
        for subset_name, subset in [("all_recordings", recordings), ("sensitivity", sensitivity)]:
            for direction in DROP_DIRECTION_LABELS:
                part = build_drop_player_export(subset.loc[subset[method].eq(direction)], metadata)
                part["direction_method"] = method
                part["direction"] = direction
                part["subset"] = subset_name
                outputs.append(part)
    return primary_table, sensitivity_table, pd.concat(outputs, ignore_index=True)

def build_drop_feature_dictionary(primary_table, sensitivity_table):
    """Describe selected features and recompute their coverage/sensitivity statistics."""
    drop_candidate_dictionary = pd.DataFrame([
        {
            "feature": "onset_1p0s_depth_gain",
            "movement_domain": "Initial depth acquisition",
            "unit": "yards",
            "priority": "primary"
        },
        {
            "feature": "onset_2p0s_lateral_travel",
            "movement_domain": "Early lateral mobility",
            "unit": "yards",
            "priority": "primary"
        },
        {
            "feature": "segment_2to4yd_duration_s",
            "movement_domain": "Intermediate movement tempo",
            "unit": "seconds",
            "priority": "primary"
        },
        {
            "feature": "time_to_4yd_onset_s",
            "movement_domain": "Overall early progression",
            "unit": "seconds",
            "priority": "primary"
        },
        {
            "feature": "segment_2to4yd_mean_speed_change_rate",
            "movement_domain": "Intermediate speed development",
            "unit": "yards/second²",
            "priority": "secondary"
        },
        {
            "feature": "segment_4to10yd_mean_depth_velocity",
            "movement_domain": "Later depth progression",
            "unit": "yards/second",
            "priority": "secondary"
        },
        {
            "feature": "onset_1p0s_lateral_travel",
            "movement_domain": "Initial lateral mobility",
            "unit": "yards",
            "priority": "alternative"
        },
        {
            "feature": "onset_1p0s_mean_speed",
            "movement_domain": "Initial movement speed",
            "unit": "yards/second",
            "priority": "alternative"
        },
        {
            "feature": "onset_2p0s_depth_gain",
            "movement_domain": "Early depth progression",
            "unit": "yards",
            "priority": "alternative"
        },
        {
            "feature": "time_to_2yd_onset_s",
            "movement_domain": "Initial landmark timing",
            "unit": "seconds",
            "priority": "alternative"
        }
    ])

    drop_candidate_features = DROP_FINAL_CANDIDATES
    drop_candidate_pooled = primary_table.set_index("nfl_id")[[f"drop_{f}" for f in DROP_FINAL_CANDIDATES]]
    drop_candidate_sensitivity = sensitivity_table.set_index("nfl_id")[[f"drop_{f}" for f in DROP_FINAL_CANDIDATES]]
    drop_candidate_pooled.columns = DROP_FINAL_CANDIDATES
    drop_candidate_sensitivity.columns = DROP_FINAL_CANDIDATES
    candidate_evaluation_rows = []

    for feature in drop_candidate_features:

        primary = drop_candidate_pooled[feature]
        sensitivity = drop_candidate_sensitivity[feature]

        comparison = pd.concat(
            [
                primary.rename("primary"),
                sensitivity.rename("sensitivity")
            ],
            axis=1
        ).dropna()

        absolute_change = (
            comparison["primary"]
            - comparison["sensitivity"]
        ).abs()

        primary_iqr = (
            primary.quantile(0.75)
            - primary.quantile(0.25)
        )

        rank_agreement = (
            comparison["primary"].corr(
                comparison["sensitivity"],
                method="spearman"
            )
            if len(comparison) >= 3
            else np.nan
        )

        candidate_evaluation_rows.append({
            "feature": feature,
            "primary_players": primary.notna().sum(),
            "sensitivity_players": sensitivity.notna().sum(),
            "comparable_players": len(comparison),
            "coverage_pct": 100 * primary.notna().mean(),
            "median": primary.median(),
            "q25": primary.quantile(0.25),
            "q75": primary.quantile(0.75),
            "sensitivity_spearman": rank_agreement,
            "players_with_changed_values": (
                ~np.isclose(
                    comparison["primary"],
                    comparison["sensitivity"]
                )
            ).sum(),
            "median_absolute_change": absolute_change.median(),
            "max_absolute_change": absolute_change.max(),
            "max_change_relative_to_iqr": (
                absolute_change.max() / primary_iqr
                if primary_iqr > 0
                else np.nan
            )
        })

    drop_candidate_evaluation = (
        drop_candidate_dictionary
        .merge(
            pd.DataFrame(candidate_evaluation_rows),
            on="feature",
            validate="one_to_one"
        )
    )

    drop_feature_dictionary_export = (
        drop_candidate_evaluation.copy()
    )

    drop_feature_dictionary_export["export_column"] = (
        "drop_" + drop_feature_dictionary_export["feature"]
    )

    drop_feature_dictionary_export["aggregation"] = (
        "Median across available recordings"
    )

    drop_feature_dictionary_export["selection_status"] = (
        "Provisional candidate"
    )

    drop_feature_dictionary_export["missing_value_policy"] = (
        "Preserve missing values"
    )

    drop_feature_dictionary_export["interpretation_limit"] = (
        "Observed drill movement; not validated blocking ability"
    )

    drop_feature_dictionary_export["unit_status"] = (
        "Coordinate/time units and supplied speed units assumed "
        "consistent with yards and seconds"
    )
    return drop_feature_dictionary_export
