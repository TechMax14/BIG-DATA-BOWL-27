"""Five-Yard Wave phase segmentation and movement feature extraction.

Source: 03_five_yard_wave_features.ipynb, Cells 2–4.
Estimated phases and coordinate-axis reversals describe observed movement,
not coach instructions, reactions or verified football technique.
"""

import numpy as np
import pandas as pd

from config import WAVE_CONFIG, WAVE_SEGMENT_CONFIG, WAVE_FEATURE_CONFIG
from src.data_validation import require_unique_keys

def first_sustained_onset(group, threshold, n_frames=3):

    speed = group["s"].to_numpy(dtype=float)
    time = group["elapsed_s"].to_numpy(dtype=float)

    for i in range(len(group) - n_frames + 1):

        speed_window = speed[i:i + n_frames]
        time_window = time[i:i + n_frames]

        if (
            np.all(speed_window >= threshold)
            and np.allclose(
                np.diff(time_window),
                WAVE_CONFIG["expected_dt"],
                atol=0.001
            )
        ):
            return time[i]

    return np.nan

def first_line_crossing(time, position, line, direction):

    time = np.asarray(time, dtype=float)
    position = np.asarray(position, dtype=float)

    for i in range(1, len(position)):

        if not np.isclose(
            time[i] - time[i - 1],
            WAVE_CONFIG["expected_dt"],
            atol=0.001
        ):
            continue

        a, b = position[i - 1], position[i]

        if not np.isfinite([a, b]).all():
            continue

        crossed = (
            a < line <= b if direction == "positive"
            else a > line >= b
        )

        if crossed and b != a:

            fraction = (line - a) / (b - a)

            return (
                time[i - 1]
                + fraction * (time[i] - time[i - 1])
            )

    return np.nan

def prepare_wave_phases(movement):
    """Prepare original smoothed tracking and recording structure diagnostics."""
    wave_movement = movement.loc[movement["drill_group"].eq("wave")].copy()
    if wave_movement.empty:
        raise ValueError("No Five-Yard Wave tracking frames.")
    require_unique_keys(wave_movement, ["recording_id", "frame_idx"], "Wave frames")
    wave_movement = wave_movement.sort_values(["recording_id", "frame_idx"]).reset_index(drop=True)
    wave_phase_frames = wave_movement.copy()

    wave_phase_frames["depth"] = (
        WAVE_CONFIG["official_start_x"]
        - wave_phase_frames["x"]
    )

    wave_phase_frames["lateral_offset"] = (
        wave_phase_frames["y"]
        - WAVE_CONFIG["official_start_y"]
    )

    # Smoothed velocity for exploratory phase identification.
    # Preserve original tracking variables.

    for col in ["vx_coord", "vy_coord", "s"]:

        wave_phase_frames[f"{col}_smooth"] = (
            wave_phase_frames
            .groupby("recording_id")[col]
            .transform(
                lambda x: x.rolling(
                    WAVE_CONFIG["smoothing_frames"],
                    center=True,
                    min_periods=3
                ).median()
            )
        )

    phase_rows = []

    for recording_id, group in wave_phase_frames.groupby(
        "recording_id"
    ):

        group = group.sort_values("elapsed_s").reset_index(drop=True)

        first = group.iloc[0]
        last = group.iloc[-1]

        duration = last["elapsed_s"] - first["elapsed_s"]

        # Furthest excursion toward decreasing X.
        # This is a geometric landmark, not a confirmed phase boundary.

        deepest_idx = group["depth"].idxmax()
        deepest = group.loc[deepest_idx]

        return_group = group.loc[deepest_idx:]

        terminal = group.loc[
            group["elapsed_s"]
            >= last["elapsed_s"] - WAVE_CONFIG["terminal_window_s"]
        ]

        onset_times = {
            threshold: first_sustained_onset(
                group,
                threshold,
                WAVE_CONFIG["sustained_frames"]
            )
            for threshold in WAVE_CONFIG["onset_thresholds"]
        }

        onset_values = np.array(list(onset_times.values()))

        onset_range = (
            onset_values.max() - onset_values.min()
            if np.isfinite(onset_values).all()
            else np.nan
        )

        return_crossing = first_line_crossing(
            return_group["elapsed_s"],
            return_group["x"],
            WAVE_CONFIG["official_start_x"],
            direction="positive"
        )

        outbound_crossing = first_line_crossing(
            group["elapsed_s"],
            group["x"],
            WAVE_CONFIG["official_end_x"],
            direction="negative"
        )

        valid_terminal = terminal.loc[
            terminal["valid_motion_interval"]
        ]

        phase_rows.append({
            "recording_id": recording_id,
            "nfl_id": first["nfl_id"],
            "display_name": first["display_name"],
            "draft_year": first["draft_year"],
            "nfl_position": first["nfl_position"],

            "duration_s": duration,

            "start_x": first["x"],
            "start_y": first["y"],
            "end_x": last["x"],
            "end_y": last["y"],

            "min_x": group["x"].min(),
            "max_x": group["x"].max(),
            "min_y": group["y"].min(),
            "max_y": group["y"].max(),

            "longitudinal_range": (
                group["x"].max() - group["x"].min()
            ),

            "lateral_range": (
                group["y"].max() - group["y"].min()
            ),

            "initial_speed": first["s"],

            "onset_0p50_s": onset_times[0.5],
            "onset_0p75_s": onset_times[0.75],
            "onset_1p00_s": onset_times[1.0],
            "onset_range_s": onset_range,

            "max_depth": deepest["depth"],
            "time_of_max_depth_s": deepest["elapsed_s"],

            "time_to_x30_s": outbound_crossing,
            "return_crossing_x45_s": return_crossing,

            "reached_x30": group["x"].min() <= 30.0,
            "returned_through_x45": pd.notna(return_crossing),

            "time_after_max_depth_s": (
                last["elapsed_s"] - deepest["elapsed_s"]
            ),

            "terminal_mean_speed": terminal["s"].mean(),
            "terminal_peak_speed": terminal["s"].max(),
            "terminal_mean_vx": valid_terminal["vx_coord"].mean(),
            "terminal_mean_abs_vy": (
                valid_terminal["vy_coord"].abs().mean()
            ),

            "peak_speed": group["s"].max(),

            "time_of_peak_speed_s": (
                group.loc[group["s"].idxmax(), "elapsed_s"]
                if group["s"].notna().any()
                else np.nan
            )
        })

    wave_phase_summary = pd.DataFrame(phase_rows)

    require_unique_keys(wave_phase_summary, ["recording_id"], "Wave phase summary")
    require_unique_keys(wave_phase_summary, ["nfl_id"], "Wave one-recording player cohort")
    if len(wave_phase_summary) != wave_movement["recording_id"].nunique():
        raise ValueError("Wave phase summary changed recording membership.")
    return wave_phase_frames, wave_phase_summary

def detect_terminal_sprint(group, threshold, *, backtrack_threshold=None):
    """Estimate the start and anchor of the terminal negative-X run."""
    if backtrack_threshold is None:
        backtrack_threshold = WAVE_SEGMENT_CONFIG["sprint_backtrack_threshold"]

    t = group["elapsed_s"].to_numpy(dtype=float)
    x = group["x"].to_numpy(dtype=float)
    vx = group["vx_coord_smooth"].to_numpy(dtype=float)

    n = WAVE_SEGMENT_CONFIG["sprint_sustained_frames"]

    finish_time = first_line_crossing(
        t, x, 30.0, direction="negative"
    )

    if not np.isfinite(finish_time):
        return np.nan, np.nan

    finish_idx = np.searchsorted(t, finish_time)

    finish_idx = min(finish_idx, len(t) - 1)

    # Find the final continuous high-speed negative-X run
    # associated with the finish.

    if not np.isfinite(vx[finish_idx]):
        return np.nan, np.nan

    if vx[finish_idx] > -threshold:
        return np.nan, np.nan

    anchor_idx = finish_idx

    while anchor_idx > 0:

        previous = anchor_idx - 1

        if (
            not np.isfinite(vx[previous])
            or vx[previous] > -threshold
            or not np.isclose(
                t[anchor_idx] - t[previous],
                0.1,
                atol=0.001
            )
        ):
            break

        anchor_idx = previous

    if finish_idx - anchor_idx + 1 < n:
        return np.nan, np.nan

    # Backtrack toward the beginning of the final
    # sustained negative-X movement.

    start_idx = anchor_idx

    while start_idx > 0:

        previous = start_idx - 1

        if (
            not np.isfinite(vx[previous])
            or vx[previous] >= -backtrack_threshold
            or not np.isclose(
                t[start_idx] - t[previous],
                0.1,
                atol=0.001
            )
        ):
            break

        start_idx = previous

    return t[start_idx], t[anchor_idx]

def segment_wave_recordings(wave_phase_frames, wave_phase_summary):
    """Preserve original estimated onset, multidirectional and terminal sprint boundaries."""
    segment_rows = []

    for recording_id, group in wave_phase_frames.groupby(
        "recording_id"
    ):

        group = group.sort_values(
            "elapsed_s"
        ).reset_index(drop=True)

        t = group["elapsed_s"].to_numpy(dtype=float)

        starts = {}
        anchors = {}

        for threshold in WAVE_SEGMENT_CONFIG["sprint_thresholds"]:

            starts[threshold], anchors[threshold] = (
                detect_terminal_sprint(group, threshold)
            )

        sprint_start = starts[3.0]
        sprint_anchor = anchors[3.0]

        onset = first_sustained_onset(group, 0.75, 3)

        finish_time = first_line_crossing(
            t, group["x"], 30.0, "negative"
        )

        valid_starts = np.array(list(starts.values()))

        sensitivity_range = (
            np.ptp(valid_starts)
            if np.isfinite(valid_starts).all()
            else np.nan
        )

        valid_segmentation = (
            np.isfinite([onset, sprint_start, finish_time]).all()
            and onset < sprint_start < finish_time
        )

        segment_rows.append({
            "recording_id": recording_id,
            "movement_onset_s": onset,
            "sprint_start_2p5_s": starts[2.5],
            "sprint_start_3p0_s": starts[3.0],
            "sprint_start_3p5_s": starts[3.5],
            "sprint_start_s": sprint_start,
            "sprint_anchor_s": sprint_anchor,
            "sprint_start_range_s": sensitivity_range,
            "finish_time_s": finish_time,
            "valid_segmentation": valid_segmentation,

            "pre_sprint_duration_s": (
                sprint_start - onset
                if valid_segmentation else np.nan
            ),

            "sprint_duration_s": (
                finish_time - sprint_start
                if valid_segmentation else np.nan
            )
        })

    wave_segments = wave_phase_summary.merge(
        pd.DataFrame(segment_rows),
        on="recording_id",
        how="left",
        validate="one_to_one"
    )

    # ------------------------------------------------------------
    # 3. Assign provisional movement phases
    # ------------------------------------------------------------

    wave_segmented_frames = wave_phase_frames.merge(
        wave_segments[
            [
                "recording_id",
                "movement_onset_s",
                "sprint_start_s",
                "finish_time_s",
                "valid_segmentation"
            ]
        ],
        on="recording_id",
        how="left",
        validate="many_to_one"
    )

    wave_segmented_frames["movement_phase"] = np.select(
        [
            ~wave_segmented_frames["valid_segmentation"],

            wave_segmented_frames["elapsed_s"]
            < wave_segmented_frames["movement_onset_s"],

            wave_segmented_frames["elapsed_s"]
            < wave_segmented_frames["sprint_start_s"],

            wave_segmented_frames["elapsed_s"]
            <= wave_segmented_frames["finish_time_s"]
        ],
        [
            "unclassified",
            "pre_onset",
            "multidirectional",
            "terminal_sprint"
        ],
        default="post_finish"
    )
    return wave_segmented_frames, wave_segments

def detect_axis_runs(group, velocity_col, *, axis_threshold=None):
    """Detect sustained signed axis velocity runs on continuous frames."""

    velocity = group[velocity_col].to_numpy(dtype=float)
    time = group["elapsed_s"].to_numpy(dtype=float)

    threshold = WAVE_SEGMENT_CONFIG["axis_velocity_threshold"] if axis_threshold is None else axis_threshold

    min_frames = WAVE_SEGMENT_CONFIG[
        "axis_sustained_frames"
    ]

    state = np.select(
        [
            velocity >= threshold,
            velocity <= -threshold
        ],
        [1, -1],
        default=0
    )

    runs = []
    i = 0

    while i < len(state):

        if state[i] == 0:
            i += 1
            continue

        start = i
        direction = state[i]

        i += 1

        while (
            i < len(state)
            and state[i] == direction
            and np.isclose(
                time[i] - time[i - 1],
                0.1,
                atol=0.001
            )
        ):
            i += 1

        end = i - 1

        if end - start + 1 >= min_frames:

            peak_idx = start + np.argmax(
                np.abs(velocity[start:end + 1])
            )

            runs.append({
                "direction": direction,
                "start_idx": start,
                "end_idx": end,
                "peak_idx": peak_idx,
                "start_s": time[start],
                "end_s": time[end],
                "peak_time_s": time[peak_idx],
                "peak_velocity": abs(velocity[peak_idx])
            })

    return runs

def extract_wave_events(wave_segmented_frames, *, axis_threshold=None):
    """Extract observed opposing-axis reversals and sustained runs; require continuous support."""
    reversal_rows = []
    run_rows = []

    axis_columns = {
        "longitudinal": "vx_coord_smooth",
        "lateral": "vy_coord_smooth"
    }

    for recording_id, group in wave_segmented_frames.groupby(
        "recording_id"
    ):

        group = group.loc[
            group["movement_phase"] == "multidirectional"
        ].sort_values("elapsed_s").reset_index(drop=True)

        if group.empty:
            continue

        t = group["elapsed_s"].to_numpy(dtype=float)

        for axis, velocity_col in axis_columns.items():

            velocity = group[velocity_col].to_numpy(dtype=float)

            runs = detect_axis_runs(group, velocity_col, axis_threshold=axis_threshold)

            for run in runs:

                run_rows.append({
                    "recording_id": recording_id,
                    "axis": axis,
                    **run
                })

            for previous, following in zip(runs[:-1], runs[1:]):

                if previous["direction"] == following["direction"]:
                    continue

                gap = following["start_s"] - previous["end_s"]

                if gap > WAVE_SEGMENT_CONFIG[
                    "max_reversal_gap_s"
                ]:
                    continue

                # Require a continuous observed interval.

                lo = previous["peak_idx"]
                hi = following["peak_idx"]

                if not np.allclose(
                    np.diff(t[lo:hi + 1]),
                    0.1,
                    atol=0.001
                ):
                    continue

                if not np.isfinite(velocity[lo:hi + 1]).all():
                    continue

                # Locate the lowest absolute axis velocity
                # between the two sustained movement runs.

                transition_lo = previous["end_idx"]
                transition_hi = following["start_idx"]

                transition_idx = transition_lo + np.argmin(
                    np.abs(
                        velocity[
                            transition_lo:transition_hi + 1
                        ]
                    )
                )

                transition_time = t[transition_idx]
                transition_speed = abs(velocity[transition_idx])

                braking_time = (
                    transition_time - previous["peak_time_s"]
                )

                recovery_time = (
                    following["peak_time_s"] - transition_time
                )

                reversal_rows.append({
                    "recording_id": recording_id,
                    "nfl_id": group["nfl_id"].iloc[0],
                    "display_name": group["display_name"].iloc[0],
                    "draft_year": group["draft_year"].iloc[0],
                    "nfl_position": group["nfl_position"].iloc[0],

                    "axis": axis,
                    "from_direction": previous["direction"],
                    "to_direction": following["direction"],

                    "transition_time_s": transition_time,

                    "pre_peak_velocity": previous["peak_velocity"],
                    "post_peak_velocity": following["peak_velocity"],
                    "minimum_axis_speed": transition_speed,

                    "threshold_transition_s": gap,

                    "braking_duration_s": braking_time,
                    "reacceleration_duration_s": recovery_time,

                    "braking_rate": (
                        (
                            previous["peak_velocity"]
                            - transition_speed
                        ) / braking_time
                        if braking_time > 0 else np.nan
                    ),

                    "reacceleration_rate": (
                        (
                            following["peak_velocity"]
                            - transition_speed
                        ) / recovery_time
                        if recovery_time > 0 else np.nan
                    ),

                    "peak_to_peak_duration_s": (
                        following["peak_time_s"]
                        - previous["peak_time_s"]
                    )
                })

    wave_axis_runs = pd.DataFrame(run_rows)
    wave_reversal_events = pd.DataFrame(reversal_rows)

    if wave_axis_runs.empty:
        wave_axis_runs = pd.DataFrame(columns=["recording_id", "axis", "direction", "start_idx", "end_idx",
                                              "peak_idx", "start_s", "end_s", "peak_time_s", "peak_velocity"])
    if wave_reversal_events.empty:
        wave_reversal_events = pd.DataFrame(columns=["recording_id", "nfl_id", "display_name", "draft_year",
                                                   "nfl_position", "axis", "from_direction", "to_direction",
                                                   "transition_time_s", "pre_peak_velocity", "post_peak_velocity",
                                                   "minimum_axis_speed", "threshold_transition_s",
                                                   "braking_duration_s", "reacceleration_duration_s",
                                                   "braking_rate", "reacceleration_rate", "peak_to_peak_duration_s"])
    return wave_axis_runs, wave_reversal_events

def attach_reversal_counts(wave_segments, wave_reversal_events):
    """Zero events for segmented recordings; missing if segmentation unavailable."""
    wave_reversal_counts = (
        wave_reversal_events
        .groupby(["recording_id", "axis"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=["longitudinal", "lateral"], fill_value=0)
        .rename(columns={
            "longitudinal": "longitudinal_reversals",
            "lateral": "lateral_reversals"
        })
        .reset_index()
    )

    wave_segments = wave_segments.merge(
        wave_reversal_counts,
        on="recording_id",
        how="left",
        validate="one_to_one"
    )

    count_cols = [
        "longitudinal_reversals",
        "lateral_reversals"
    ]

    # Zero means no detected events in a segmented recording.
    # Missing means segmentation was unavailable.

    valid = wave_segments["valid_segmentation"]

    wave_segments.loc[valid, count_cols] = (
        wave_segments.loc[valid, count_cols].fillna(0)
    )

    wave_segments.loc[~valid, count_cols] = np.nan

    wave_segments["total_axis_reversals"] = (
        wave_segments[count_cols].sum(axis=1, min_count=2)
    )

    wave_segments["axis_reversals_per_second"] = (
        wave_segments["total_axis_reversals"]
        / wave_segments["pre_sprint_duration_s"]
    )
    return wave_segments

def extract_wave_window(group, start, duration):

    empty = {
        "net_displacement": np.nan,
        "path_distance": np.nan,
        "lateral_travel": np.nan,
        "longitudinal_travel": np.nan,
        "mean_speed": np.nan,
        "peak_speed": np.nan,
        "speed_gain": np.nan,
        "mean_speed_change_rate": np.nan
    }

    if not np.isfinite(start):
        return empty.copy()

    end = start + duration

    t = group["elapsed_s"].to_numpy(dtype=float)

    if start < t.min() or end > t.max() + 1e-8:
        return empty.copy()

    # Include observations bracketing both window boundaries.

    lo = max(0, np.searchsorted(t, start, side="right") - 1)
    hi = min(len(t) - 1, np.searchsorted(t, end))

    support = group.iloc[lo:hi + 1]

    if not np.allclose(
        np.diff(support["elapsed_s"]),
        WAVE_FEATURE_CONFIG["expected_dt"],
        atol=0.001
    ):
        return empty.copy()

    if not np.isfinite(
        support[["x", "y", "s"]].to_numpy(dtype=float)
    ).all():
        return empty.copy()

    interior = t[(t > start) & (t < end)]

    grid = np.unique(
        np.concatenate(([start], interior, [end]))
    )

    x = np.interp(grid, t, group["x"])
    y = np.interp(grid, t, group["y"])
    speed = np.interp(grid, t, group["s"])

    dx = np.diff(x)
    dy = np.diff(y)

    speed_gain = speed[-1] - speed[0]

    return {
        "net_displacement": np.hypot(
            x[-1] - x[0],
            y[-1] - y[0]
        ),
        "path_distance": np.hypot(dx, dy).sum(),
        "lateral_travel": np.abs(dy).sum(),
        "longitudinal_travel": np.abs(dx).sum(),
        "mean_speed": np.sum(
            (speed[:-1] + speed[1:]) / 2
            * np.diff(grid)
        ) / duration,
        "peak_speed": speed.max(),
        "speed_gain": speed_gain,
        "mean_speed_change_rate": speed_gain / duration
    }

def extract_sprint_landmarks(group, finish_time):

    results = {}

    t = group["elapsed_s"].to_numpy(dtype=float)
    x = group["x"].to_numpy(dtype=float)
    speed = group["s"].to_numpy(dtype=float)

    # Use the final negative-X crossing before the finish.
    # This avoids relying exclusively on the estimated
    # sprint start boundary.

    crossing_times = {}

    for line in WAVE_FEATURE_CONFIG["sprint_landmarks_x"]:

        crossings = []

        for i in range(1, len(t)):

            if not np.isclose(
                t[i] - t[i - 1], 0.1, atol=0.001
            ):
                continue

            if not np.isfinite([x[i - 1], x[i]]).all():
                continue

            if x[i - 1] > line >= x[i]:

                fraction = (
                    (line - x[i - 1])
                    / (x[i] - x[i - 1])
                )

                crossing = (
                    t[i - 1]
                    + fraction * (t[i] - t[i - 1])
                )

                if crossing <= finish_time + 1e-6:
                    crossings.append(crossing)

        crossing_time = (
            crossings[-1] if crossings else np.nan
        )

        crossing_times[line] = crossing_time

        label = f"x{int(line)}"

        results[f"sprint_{label}_time_s"] = crossing_time

        results[f"sprint_{label}_speed"] = (
            np.interp(crossing_time, t, speed)
            if np.isfinite(crossing_time)
            else np.nan
        )

    # Fixed-distance sprint segments.

    for start_line, end_line in [
        (40.0, 35.0),
        (35.0, 30.0),
        (40.0, 30.0)
    ]:

        start = crossing_times[start_line]
        end = crossing_times[end_line]

        label = (
            f"sprint_x{int(start_line)}"
            f"_to_x{int(end_line)}"
        )

        valid = (
            np.isfinite([start, end]).all()
            and end > start
        )

        if valid:

            lo = max(
                0,
                np.searchsorted(t, start, side="right") - 1
            )

            hi = min(
                len(t) - 1,
                np.searchsorted(t, end)
            )

            valid = (
                np.allclose(
                    np.diff(t[lo:hi + 1]),
                    0.1,
                    atol=0.001
                )
                and np.isfinite(speed[lo:hi + 1]).all()
                and np.isfinite(x[lo:hi + 1]).all()
            )

        results[f"{label}_duration_s"] = np.nan
        results[f"{label}_mean_depth_velocity"] = np.nan
        results[f"{label}_speed_gain"] = np.nan
        results[f"{label}_speed_change_rate"] = np.nan

        if valid:

            duration = end - start

            speed_gain = (
                np.interp(end, t, speed)
                - np.interp(start, t, speed)
            )

            results[f"{label}_duration_s"] = duration

            results[f"{label}_mean_depth_velocity"] = (
                (start_line - end_line) / duration
            )

            results[f"{label}_speed_gain"] = speed_gain

            results[f"{label}_speed_change_rate"] = (
                speed_gain / duration
            )

    return results

def extract_wave_recording_features(wave_segmented_frames, wave_segments, wave_reversal_events):
    """Extract original bounded movement regions, phase metrics, and event summaries."""
    wave_feature_rows = []

    for rid, group in wave_segmented_frames.groupby(
        "recording_id"
    ):

        group = group.sort_values(
            "elapsed_s"
        ).reset_index(drop=True)

        summary = wave_segments.loc[
            wave_segments["recording_id"] == rid
        ].iloc[0]

        row = {
            "recording_id": rid,
            "nfl_id": summary["nfl_id"],
            "display_name": summary["display_name"],
            "draft_year": summary["draft_year"],
            "nfl_position": summary["nfl_position"],

            "duration_s": summary["duration_s"],
            "valid_segmentation": summary["valid_segmentation"],
            "onset_range_s": summary["onset_range_s"],
            "onset_sensitive_flag": summary["onset_range_s"] > 1.0,

            "initial_speed": summary["initial_speed"],
            "movement_onset_s": summary["movement_onset_s"],

            "pre_sprint_duration_s": summary["pre_sprint_duration_s"],
            "sprint_duration_s": summary["sprint_duration_s"],

            "longitudinal_reversals": summary["longitudinal_reversals"],
            "lateral_reversals": summary["lateral_reversals"],
            "total_axis_reversals": summary["total_axis_reversals"],
            "axis_reversals_per_second": summary[
                "axis_reversals_per_second"
            ]
        }

        # --------------------------------------------------------
        # A. Initial movement development
        # --------------------------------------------------------

        onset_definitions = {
            "recording": group["elapsed_s"].iloc[0],
            "onset": summary["movement_onset_s"],
            "onset_0p50": summary["onset_0p50_s"],
            "onset_1p00": summary["onset_1p00_s"]
        }

        for origin, start in onset_definitions.items():

            for duration in WAVE_FEATURE_CONFIG[
                "initial_windows_s"
            ]:

                window_label = str(duration).replace(".", "p")

                values = extract_wave_window(
                    group, start, duration
                )

                for feature, value in values.items():

                    row[
                        f"{origin}_{window_label}s_{feature}"
                    ] = value

        # --------------------------------------------------------
        # B. Multidirectional movement characteristics
        # --------------------------------------------------------

        multi = group.loc[
            group["movement_phase"] == "multidirectional"
        ].copy()

        valid_motion = multi.loc[
            multi["valid_motion_interval"]
        ].copy()

        # Exclude intervals entering the phase from outside it.

        if not multi.empty:

            valid_motion = valid_motion.loc[
                valid_motion["elapsed_s"]
                > multi["elapsed_s"].min()
            ]

        if not valid_motion.empty:

            row["multi_mean_speed"] = multi["s"].mean()
            row["multi_peak_speed"] = multi["s"].max()

            row["multi_speed_std"] = multi["s"].std()

            for axis, col in [
                ("longitudinal", "vx_coord"),
                ("lateral", "vy_coord")
            ]:

                velocity = valid_motion[col].dropna()

                row[f"multi_{axis}_mean_abs_velocity"] = (
                    velocity.abs().mean()
                )

                row[f"multi_{axis}_p90_abs_velocity"] = (
                    velocity.abs().quantile(0.90)
                )

                row[f"multi_{axis}_peak_abs_velocity"] = (
                    velocity.abs().max()
                )

            row["multi_lateral_travel"] = (
                valid_motion["dy"].abs().sum(min_count=1)
            )

            row["multi_longitudinal_travel"] = (
                valid_motion["dx"].abs().sum(min_count=1)
            )

            row["multi_path_distance"] = (
                valid_motion["step_distance"].sum(min_count=1)
            )

            row["multi_lateral_range"] = (
                multi["y"].max() - multi["y"].min()
            )

            row["multi_longitudinal_range"] = (
                multi["x"].max() - multi["x"].min()
            )

            observed_time = valid_motion["dt_s"].sum()

            row["multi_observed_motion_time_s"] = observed_time

            row["multi_motion_coverage"] = (
                observed_time / summary["pre_sprint_duration_s"]
            )

            row["multi_lateral_travel_rate"] = (
                row["multi_lateral_travel"] / observed_time
                if observed_time > 0 else np.nan
            )

            row["multi_longitudinal_travel_rate"] = (
                row["multi_longitudinal_travel"] / observed_time
                if observed_time > 0 else np.nan
            )

        # --------------------------------------------------------
        # C. Individual reversal performance
        # --------------------------------------------------------

        events = wave_reversal_events.loc[
            wave_reversal_events["recording_id"] == rid
        ]

        reversal_metrics = [
            "pre_peak_velocity",
            "post_peak_velocity",
            "threshold_transition_s",
            "braking_duration_s",
            "reacceleration_duration_s",
            "braking_rate",
            "reacceleration_rate",
            "peak_to_peak_duration_s"
        ]

        for axis in ["lateral", "longitudinal"]:

            axis_events = events.loc[
                events["axis"] == axis
            ]

            row[f"{axis}_event_count"] = (
                len(axis_events)
                if summary["valid_segmentation"]
                else np.nan
            )

            for feature in reversal_metrics:

                values = axis_events[feature].dropna()

                prefix = f"{axis}_{feature}"

                row[f"{prefix}_median"] = values.median()

                row[f"{prefix}_n_valid"] = len(values)

                row[f"{prefix}_iqr"] = (
                    values.quantile(0.75)
                    - values.quantile(0.25)
                    if len(values) >= WAVE_FEATURE_CONFIG[
                        "minimum_consistency_events"
                    ]
                    else np.nan
                )

            # Relative velocity recovery.

            valid_events = axis_events.loc[
                axis_events["pre_peak_velocity"] > 0
            ]

            recovery_ratio = (
                valid_events["post_peak_velocity"]
                / valid_events["pre_peak_velocity"]
            )

            row[f"{axis}_velocity_recovery_ratio_median"] = (
                recovery_ratio.median()
            )

        # --------------------------------------------------------
        # D. Estimated shuffle-to-sprint transition
        # --------------------------------------------------------

        sprint_start = summary["sprint_start_s"]
        finish_time = summary["finish_time_s"]

        for duration in [0.5, 1.0, 2.0]:

            label = str(duration).replace(".", "p")

            valid_window = (
                np.isfinite([sprint_start, finish_time]).all()
                and sprint_start + duration <= finish_time
            )

            values = extract_wave_window(
                group,
                sprint_start if valid_window else np.nan,
                duration
            )

            for feature, value in values.items():

                row[f"sprint_start_{label}s_{feature}"] = value

        # --------------------------------------------------------
        # E. Fixed-distance terminal sprint performance
        # --------------------------------------------------------

        row.update(
            extract_sprint_landmarks(group, finish_time)
        )

        wave_feature_rows.append(row)

    wave_features = pd.DataFrame(wave_feature_rows)

    require_unique_keys(wave_features, ["recording_id"], "Wave recording features")
    require_unique_keys(wave_features, ["nfl_id"], "Wave player features")
    if len(wave_features) != len(wave_segments):
        raise ValueError("Wave feature extraction changed recording membership.")
    return wave_features

