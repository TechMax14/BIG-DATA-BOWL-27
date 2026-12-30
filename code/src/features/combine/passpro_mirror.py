"""PassPro Mirror phase segmentation and movement features.

Source: 04_pass_pro_mirror_features.ipynb, Cells 2–3.
Observed movement is not a blocking grade or reaction time. If the recording
does not cross X50, the original provisional recording-end rule is preserved.
"""

import numpy as np
import pandas as pd

from config import MIRROR_CONFIG, MIRROR_FEATURE_CONFIG
from src.data_validation import require_unique_keys

def detect_mirror_onset(group, threshold, n_frames=3):

    t = group["elapsed_s"].to_numpy(float)
    s = group["s"].to_numpy(float)

    for i in range(len(group) - n_frames + 1):

        j = i + n_frames

        if (
            np.all(s[i:j] >= threshold)
            and np.allclose(
                np.diff(t[i:j]),
                0.1,
                atol=0.001
            )
        ):
            return t[i]

    return np.nan

def detect_mirror_finish(group):

    t = group["elapsed_s"].to_numpy(float)
    x = group["x"].to_numpy(float)

    target = MIRROR_CONFIG["official_finish_x"]

    crossings = []

    for i in range(1, len(group)):

        if not np.isclose(
            t[i] - t[i - 1],
            0.1,
            atol=0.001
        ):
            continue

        if x[i - 1] < target <= x[i]:

            fraction = (
                (target - x[i - 1])
                / (x[i] - x[i - 1])
            )

            crossings.append(
                t[i - 1]
                + fraction * (t[i] - t[i - 1])
            )

    # Use the last positive-X crossing as the
    # candidate terminal finish.

    return crossings[-1] if crossings else np.nan

def detect_mirror_terminal(
    group,
    threshold=2.0,
    backtrack=0.50
):

    t = group["elapsed_s"].to_numpy(float)

    vx = group["vx_coord_smooth"].to_numpy(float)
    vy = group["vy_coord_smooth"].to_numpy(float)

    finish = detect_mirror_finish(group)

    # If X50 is not reached, use the recording end
    # as a provisional endpoint, retaining a flag.

    endpoint = (
        finish if np.isfinite(finish) else t[-1]
    )

    eligible = np.flatnonzero(
        t <= endpoint + 1e-8
    )

    if len(eligible) == 0:
        return np.nan, np.nan

    end_idx = eligible[-1]

    # Terminal movement should be primarily positive-X.

    forward = (
        (vx >= threshold)
        & (vx >= np.abs(vy))
    )

    n = MIRROR_CONFIG["terminal_sustained_frames"]

    anchor = None

    # Find the latest sustained forward movement
    # near the recording endpoint.

    for j in range(end_idx, n - 2, -1):

        i = j - n + 1

        if (
            np.all(forward[i:j + 1])
            and np.allclose(
                np.diff(t[i:j + 1]),
                0.1,
                atol=0.001
            )
            and endpoint - t[j] <= 1.0
        ):

            anchor = i
            break

    if anchor is None:
        return np.nan, np.nan

    start = anchor

    # Trace the sustained forward movement backward.

    while start > 0:

        previous = start - 1

        if not np.isclose(
            t[start] - t[previous],
            0.1,
            atol=0.001
        ):
            break

        if not (
            np.isfinite(vx[previous])
            and np.isfinite(vy[previous])
            and vx[previous] >= backtrack
            and vx[previous] >= abs(vy[previous])
        ):
            break

        start = previous

    return t[start], t[anchor]

def prepare_mirror_phases(movement):
    """Preserve coordinates and smooth only within contiguous recording blocks."""
    mirror_movement = movement.loc[movement["drill_name"].isin(["PASS_PRO-MIRROR_DRILL", "PASS_PRO_MIRROR_DRILL"])].copy()
    if mirror_movement.empty:
        raise ValueError("No PassPro Mirror tracking frames.")
    require_unique_keys(mirror_movement, ["recording_id", "frame_idx"], "Mirror frames")
    mirror_movement = mirror_movement.sort_values(["recording_id", "frame_idx"]).reset_index(drop=True)
    mirror_phase_frames = mirror_movement.copy()

    mirror_phase_frames["longitudinal_offset"] = (
        mirror_phase_frames["x"]
        - MIRROR_CONFIG["official_start_x"]
    )

    mirror_phase_frames["lateral_offset"] = (
        mirror_phase_frames["y"]
        - MIRROR_CONFIG["official_start_y"]
    )

    # Smooth separately within each contiguous recording block.

    mirror_phase_frames["motion_block"] = (
        mirror_phase_frames.groupby("recording_id")["elapsed_s"]
        .transform(
            lambda t: (
                ~np.isclose(t.diff(), 0.1, atol=0.001)
            ).cumsum()
        )
    )

    for col in ["vx_coord", "vy_coord", "s"]:

        mirror_phase_frames[f"{col}_smooth"] = (
            mirror_phase_frames.groupby(
                ["recording_id", "motion_block"]
            )[col]
            .transform(
                lambda v: v.rolling(
                    5,
                    center=True,
                    min_periods=3
                ).median()
            )
        )
    return mirror_phase_frames

def segment_mirror_recordings(mirror_phase_frames):
    """Estimate onset and terminal motion, preserve finish and quality indicators."""
    segment_rows = []

    for rid, group in mirror_phase_frames.groupby(
        "recording_id"
    ):

        group = group.sort_values("elapsed_s")

        first = group.iloc[0]
        last = group.iloc[-1]

        onset_low = detect_mirror_onset(group, 0.50)
        onset = detect_mirror_onset(group, 0.75)
        onset_high = detect_mirror_onset(group, 1.00)

        finish = detect_mirror_finish(group)

        terminal_low, _ = detect_mirror_terminal(
            group, 1.5
        )

        terminal, anchor = detect_mirror_terminal(
            group, 2.0
        )

        terminal_high, _ = detect_mirror_terminal(
            group, 2.5
        )

        terminal_early, _ = detect_mirror_terminal(
            group, 2.0, backtrack=0.25
        )

        terminal_late, _ = detect_mirror_terminal(
            group, 2.0, backtrack=1.0
        )

        onset_values = np.array([
            onset_low, onset, onset_high
        ])

        terminal_values = np.array([
            terminal_low,
            terminal,
            terminal_high,
            terminal_early,
            terminal_late
        ])

        onset_range = (
            np.ptp(onset_values)
            if np.isfinite(onset_values).all()
            else np.nan
        )

        terminal_range = (
            np.ptp(terminal_values)
            if np.isfinite(terminal_values).all()
            else np.nan
        )

        valid = (
            np.isfinite([onset, terminal]).all()
            and terminal > onset
        )

        segment_rows.append({
            "recording_id": rid,
            "nfl_id": first["nfl_id"],
            "display_name": first["display_name"],
            "draft_year": first["draft_year"],
            "nfl_position": first["nfl_position"],
            "duration_s": last["elapsed_s"],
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
            "movement_onset_s": onset,
            "onset_0p50_s": onset_low,
            "onset_1p00_s": onset_high,
            "onset_range_s": onset_range,
            "terminal_start_s": terminal,
            "terminal_anchor_s": anchor,
            "terminal_start_1p5_s": terminal_low,
            "terminal_start_2p5_s": terminal_high,
            "terminal_backtrack_0p25_s": terminal_early,
            "terminal_backtrack_1p00_s": terminal_late,
            "terminal_start_range_s": terminal_range,
            "terminal_valid_scenarios": (
                np.isfinite(terminal_values).sum()
            ),
            "finish_time_s": finish,
            "reached_x50": np.isfinite(finish),
            "valid_segmentation": valid,
            "mirror_duration_s": (
                terminal - onset if valid else np.nan
            ),
            "terminal_duration_s": (
                (
                    finish if np.isfinite(finish)
                    else last["elapsed_s"]
                ) - terminal
                if valid else np.nan
            )
        })

    mirror_segments = pd.DataFrame(segment_rows)

    # ------------------------------------------------------------
    # 6. Assign frame-level movement phases
    # ------------------------------------------------------------

    phase_cols = [
        "recording_id",
        "movement_onset_s",
        "terminal_start_s",
        "finish_time_s",
        "valid_segmentation"
    ]

    mirror_segmented_frames = mirror_phase_frames.merge(
        mirror_segments[phase_cols],
        on="recording_id",
        how="left",
        validate="many_to_one"
    )

    f = mirror_segmented_frames

    f["movement_phase"] = "unclassified"

    valid = f["valid_segmentation"]

    f.loc[
        valid
        & (f["elapsed_s"] < f["movement_onset_s"]),
        "movement_phase"
    ] = "pre_onset"

    f.loc[
        valid
        & (f["elapsed_s"] >= f["movement_onset_s"])
        & (f["elapsed_s"] < f["terminal_start_s"]),
        "movement_phase"
    ] = "lateral_mirror"

    f.loc[
        valid
        & (f["elapsed_s"] >= f["terminal_start_s"]),
        "movement_phase"
    ] = "terminal_movement"

    f.loc[
        valid
        & f["finish_time_s"].notna()
        & (f["elapsed_s"] > f["finish_time_s"]),
        "movement_phase"
    ] = "post_finish"

    # ------------------------------------------------------------
    # 7. Preliminary mirror-phase movement ranges
    # ------------------------------------------------------------

    mirror_only = f.loc[
        f["movement_phase"] == "lateral_mirror"
    ]

    mirror_phase_ranges = (
        mirror_only.groupby("recording_id")
        .agg(
            mirror_x_range=(
                "x", lambda x: x.max() - x.min()
            ),
            mirror_y_range=(
                "y", lambda y: y.max() - y.min()
            ),
            mirror_x_std=("x", "std"),
            mirror_y_std=("y", "std")
        )
        .reset_index()
    )

    mirror_segments = mirror_segments.merge(
        mirror_phase_ranges,
        on="recording_id",
        how="left",
        validate="one_to_one"
    )

    # ------------------------------------------------------------
    # 8. Quality and segmentation flags
    # ------------------------------------------------------------

    mirror_segments["onset_sensitive_flag"] = (
        mirror_segments["onset_range_s"].isna()
        | (mirror_segments["onset_range_s"] > 1.0)
    )

    mirror_segments["terminal_sensitive_flag"] = (
        mirror_segments["terminal_start_range_s"].isna()
        | (mirror_segments["terminal_start_range_s"] > 0.5)
    )

    mirror_segments["long_recording_flag"] = (
        mirror_segments["duration_s"] > 12.0
    )

    require_unique_keys(mirror_segments, ["recording_id"], "Mirror segments")
    require_unique_keys(mirror_segments, ["nfl_id"], "Mirror players")
    if len(mirror_segmented_frames) != len(mirror_phase_frames) or len(mirror_segments) != mirror_phase_frames["recording_id"].nunique():
        raise ValueError("Mirror segmentation changed frame or recording membership.")
    return mirror_segmented_frames, mirror_segments

REVERSAL_METRICS = ['pre_peak_velocity',
 'post_peak_velocity',
 'threshold_transition_s',
 'braking_duration_s',
 'reacceleration_duration_s',
 'braking_rate',
 'reacceleration_rate',
 'peak_to_peak_duration_s',
 'velocity_recovery_ratio']

def safe_ratio(numerator, denominator):

    if (
        np.isfinite([numerator, denominator]).all()
        and denominator > 0
    ):
        return numerator / denominator

    return np.nan

def direction_imbalance(a, b):

    # Zero indicates equal observed values.
    # One indicates maximum relative difference.

    return safe_ratio(
        abs(a - b),
        abs(a) + abs(b)
    )

def extract_mirror_window(group, start, duration):

    empty = {
        "path_distance": np.nan,
        "lateral_travel": np.nan,
        "longitudinal_travel": np.nan,
        "mean_speed": np.nan,
        "speed_gain": np.nan
    }

    if not np.isfinite(start):
        return empty

    t = group["elapsed_s"].to_numpy(float)
    x = group["x"].to_numpy(float)
    y = group["y"].to_numpy(float)
    s = group["s"].to_numpy(float)

    end = start + duration

    if start < t[0] or end > t[-1] + 1e-8:
        return empty

    lo = max(
        0,
        np.searchsorted(t, start, side="right") - 1
    )

    hi = min(
        len(t) - 1,
        np.searchsorted(t, end, side="left")
    )

    support = slice(lo, hi + 1)

    if not np.allclose(
        np.diff(t[support]),
        0.1,
        atol=0.001
    ):
        return empty

    if not np.isfinite(
        np.column_stack([
            x[support],
            y[support],
            s[support]
        ])
    ).all():
        return empty

    times = np.concatenate([
        [start],
        t[(t > start) & (t < end)],
        [end]
    ])

    times = np.unique(times)

    xx = np.interp(times, t, x)
    yy = np.interp(times, t, y)
    ss = np.interp(times, t, s)

    dx = np.diff(xx)
    dy = np.diff(yy)

    mean_speed = np.sum(
        (ss[:-1] + ss[1:]) / 2
        * np.diff(times)
    ) / duration

    return {
        "path_distance": np.hypot(dx, dy).sum(),
        "lateral_travel": np.abs(dy).sum(),
        "longitudinal_travel": np.abs(dx).sum(),
        "mean_speed": mean_speed,
        "speed_gain": ss[-1] - ss[0]
    }

def detect_mirror_runs(
    group,
    threshold=0.75,
    n_frames=3
):

    t = group["elapsed_s"].to_numpy(float)
    v = group["vy_coord_smooth"].to_numpy(float)

    state = np.zeros(len(group), dtype=int)

    state[v >= threshold] = 1
    state[v <= -threshold] = -1

    runs = []
    i = 0

    while i < len(group):

        if state[i] == 0:
            i += 1
            continue

        j = i + 1

        while (
            j < len(group)
            and state[j] == state[i]
            and np.isclose(
                t[j] - t[j - 1],
                0.1,
                atol=0.001
            )
        ):
            j += 1

        if j - i >= n_frames:

            peak = i + np.argmax(
                np.abs(v[i:j])
            )

            runs.append({
                "direction": int(state[i]),
                "start_idx": i,
                "end_idx": j - 1,
                "peak_idx": peak,
                "start_s": t[i],
                "end_s": t[j - 1],
                "peak_time_s": t[peak],
                "peak_velocity": abs(v[peak])
            })

        i = j

    return runs

def extract_mirror_reversals(
    group,
    threshold=0.75,
    n_frames=3,
    max_gap=1.5
):

    group = group.reset_index(drop=True)

    t = group["elapsed_s"].to_numpy(float)
    v = group["vy_coord_smooth"].to_numpy(float)

    runs = detect_mirror_runs(
        group,
        threshold=threshold,
        n_frames=n_frames
    )

    events = []

    for prev, nxt in zip(runs[:-1], runs[1:]):

        if prev["direction"] == nxt["direction"]:
            continue

        gap = nxt["start_s"] - prev["end_s"]

        if gap > max_gap:
            continue

        lo = prev["peak_idx"]
        hi = nxt["peak_idx"]

        if not np.allclose(
            np.diff(t[lo:hi + 1]),
            0.1,
            atol=0.001
        ):
            continue

        if not np.isfinite(v[lo:hi + 1]).all():
            continue

        a = prev["end_idx"]
        b = nxt["start_idx"]

        k = a + np.argmin(
            np.abs(v[a:b + 1])
        )

        minimum = abs(v[k])

        braking_duration = (
            t[k] - prev["peak_time_s"]
        )

        recovery_duration = (
            nxt["peak_time_s"] - t[k]
        )

        events.append({
            "from_direction": prev["direction"],
            "to_direction": nxt["direction"],
            "transition_time_s": t[k],
            "pre_peak_velocity": prev["peak_velocity"],
            "post_peak_velocity": nxt["peak_velocity"],
            "minimum_axis_speed": minimum,
            "threshold_transition_s": gap,
            "braking_duration_s": braking_duration,
            "reacceleration_duration_s": recovery_duration,
            "braking_rate": safe_ratio(
                prev["peak_velocity"] - minimum,
                braking_duration
            ),
            "reacceleration_rate": safe_ratio(
                nxt["peak_velocity"] - minimum,
                recovery_duration
            ),
            "peak_to_peak_duration_s": (
                nxt["peak_time_s"]
                - prev["peak_time_s"]
            ),
            "velocity_recovery_ratio": safe_ratio(
                nxt["peak_velocity"],
                prev["peak_velocity"]
            )
        })

    return runs, events

def extract_mirror_phase_features(group, duration):

    group = group.reset_index(drop=True)

    # Exclude the first interval because it may
    # originate outside the selected movement phase.

    motion = group.loc[
        group["valid_motion_interval"].fillna(False)
        & (group.index > 0)
    ]

    vx = motion["vx_coord"].abs()
    vy = motion["vy_coord"].abs()

    x = group["x"]
    y = group["y"]

    lateral_travel = motion["dy"].abs().sum(min_count=1)
    longitudinal_travel = motion["dx"].abs().sum(min_count=1)

    observed_time = motion["dt_s"].sum(min_count=1)

    return {
        # Lateral mobility
        "mirror_lateral_mean_abs_velocity": vy.mean(),
        "mirror_lateral_p90_abs_velocity": vy.quantile(0.90),
        "mirror_lateral_peak_abs_velocity": vy.max(),
        "mirror_lateral_range": y.max() - y.min(),
        "mirror_lateral_travel": lateral_travel,
        "mirror_lateral_travel_rate": safe_ratio(
            lateral_travel,
            observed_time
        ),

        # Longitudinal movement control
        "mirror_longitudinal_range": x.max() - x.min(),
        "mirror_longitudinal_std": x.std(),
        "mirror_longitudinal_mean_abs_velocity": vx.mean(),
        "mirror_longitudinal_p90_abs_velocity": vx.quantile(0.90),
        "mirror_longitudinal_travel": longitudinal_travel,
        "mirror_longitudinal_travel_rate": safe_ratio(
            longitudinal_travel,
            observed_time
        ),
        "mirror_longitudinal_net_drift": (
            x.iloc[-1] - x.iloc[0]
            if len(x) else np.nan
        ),
        "mirror_longitudinal_mean_abs_start_offset": (
            (x - x.iloc[0]).abs().mean()
            if len(x) else np.nan
        ),
        "mirror_longitudinal_to_lateral_travel_ratio": (
            safe_ratio(
                longitudinal_travel,
                lateral_travel
            )
        ),
        "mirror_lateral_path_fraction": safe_ratio(
            lateral_travel,
            lateral_travel + longitudinal_travel
        ),

        # Data quality
        "mirror_observed_motion_time_s": observed_time,
        "mirror_motion_coverage": safe_ratio(
            observed_time,
            duration
        )
    }

def aggregate_mirror_events(runs, events, duration):

    runs = pd.DataFrame(runs)
    events = pd.DataFrame(events)

    result = {
        "lateral_run_count": len(runs),
        "lateral_reversal_count": len(events),
        "lateral_reversals_per_second": safe_ratio(
            len(events),
            duration
        )
    }

    for metric in REVERSAL_METRICS:

        values = (
            events[metric].dropna()
            if metric in events.columns
            else pd.Series(dtype=float)
        )

        result[f"lateral_{metric}_median"] = values.median()

        result[f"lateral_{metric}_n_valid"] = len(values)

        result[f"lateral_{metric}_iqr"] = (
            values.quantile(0.75)
            - values.quantile(0.25)
            if len(values) >= 3 else np.nan
        )

    # Compare peak velocities from sustained
    # positive-Y and negative-Y movement runs.

    for direction, label in [
        (1, "positive_y"),
        (-1, "negative_y")
    ]:

        subset = (
            runs.loc[runs["direction"] == direction]
            if not runs.empty
            else pd.DataFrame()
        )

        result[f"{label}_run_count"] = len(subset)

        result[f"{label}_peak_velocity_median"] = (
            subset["peak_velocity"].median()
            if len(subset) else np.nan
        )

        # Reacceleration into the selected direction.

        incoming = (
            events.loc[
                events["to_direction"] == direction
            ]
            if not events.empty
            else pd.DataFrame()
        )

        result[f"{label}_reversal_count"] = len(incoming)

        result[f"{label}_reacceleration_rate_median"] = (
            incoming["reacceleration_rate"].median()
            if len(incoming) else np.nan
        )

    # Require at least two runs in each direction.

    sufficient_runs = (
        result["positive_y_run_count"] >= 2
        and result["negative_y_run_count"] >= 2
    )

    result["directional_peak_velocity_imbalance"] = (
        direction_imbalance(
            result["positive_y_peak_velocity_median"],
            result["negative_y_peak_velocity_median"]
        )
        if sufficient_runs else np.nan
    )

    sufficient_events = (
        result["positive_y_reversal_count"] >= 2
        and result["negative_y_reversal_count"] >= 2
    )

    result["directional_reacceleration_imbalance"] = (
        direction_imbalance(
            result["positive_y_reacceleration_rate_median"],
            result["negative_y_reacceleration_rate_median"]
        )
        if sufficient_events else np.nan
    )

    return result

def extract_mirror_recording_features(mirror_segmented_frames, mirror_segments):
    """Extract the original bounded windows, positional features and event summaries."""
    feature_rows = []
    run_rows = []
    event_rows = []

    for rid, group in mirror_segmented_frames.groupby(
        "recording_id"
    ):

        group = group.sort_values(
            "elapsed_s"
        ).reset_index(drop=True)

        info = mirror_segments.loc[
            mirror_segments["recording_id"] == rid
        ].iloc[0]

        metadata = {
            col: info[col]
            for col in [
                "recording_id",
                "nfl_id",
                "display_name",
                "draft_year",
                "nfl_position"
            ]
        }

        row = metadata.copy()

        for col in [
            "duration_s",
            "movement_onset_s",
            "onset_range_s",
            "onset_sensitive_flag",
            "terminal_start_s",
            "terminal_start_range_s",
            "terminal_sensitive_flag",
            "mirror_duration_s",
            "terminal_duration_s",
            "valid_segmentation",
            "reached_x50",
            "long_recording_flag"
        ]:

            row[col] = info[col]

        # A. Initial movement windows

        origins = {
            "recording": group["elapsed_s"].iloc[0],
            "onset": info["movement_onset_s"],
            "onset_0p50": info["onset_0p50_s"],
            "onset_1p00": info["onset_1p00_s"]
        }

        for origin_name, start in origins.items():

            for duration in [0.5, 1.0, 2.0]:

                label = str(duration).replace(".", "p")

                valid_start = (
                    start
                    if (
                        np.isfinite(start)
                        and start + duration
                        <= info["terminal_start_s"]
                    )
                    else np.nan
                )

                values = extract_mirror_window(
                    group,
                    valid_start,
                    duration
                )

                for metric, value in values.items():

                    row[
                        f"{origin_name}_{label}s_{metric}"
                    ] = value

        # B. Mirror-phase movement

        phase = group.loc[
            group["movement_phase"] == "lateral_mirror"
        ].reset_index(drop=True)

        if info["valid_segmentation"] and not phase.empty:

            row.update(
                extract_mirror_phase_features(
                    phase,
                    info["mirror_duration_s"]
                )
            )

            # C. Lateral runs and reversal events

            runs, events = extract_mirror_reversals(
                phase,
                threshold=MIRROR_FEATURE_CONFIG[
                    "axis_velocity_threshold"
                ],
                n_frames=MIRROR_FEATURE_CONFIG[
                    "axis_sustained_frames"
                ],
                max_gap=MIRROR_FEATURE_CONFIG[
                    "max_reversal_gap_s"
                ]
            )

            for run in runs:
                run_rows.append({**metadata, **run})

            for event in events:
                event_rows.append({**metadata, **event})

            row.update(
                aggregate_mirror_events(
                    runs,
                    events,
                    info["mirror_duration_s"]
                )
            )

        # D. Terminal movement transition

        endpoint = (
            info["finish_time_s"]
            if info["reached_x50"]
            else info["duration_s"]
        )

        for duration in [0.5, 1.0]:

            label = str(duration).replace(".", "p")

            start = info["terminal_start_s"]

            valid_start = (
                start
                if (
                    np.isfinite(start)
                    and start + duration <= endpoint + 1e-8
                )
                else np.nan
            )

            values = extract_mirror_window(
                group,
                valid_start,
                duration
            )

            for metric, value in values.items():

                row[
                    f"terminal_{label}s_{metric}"
                ] = value

        feature_rows.append(row)

    mirror_features = pd.DataFrame(feature_rows)
    mirror_lateral_runs = pd.DataFrame(run_rows)
    mirror_reversal_events = pd.DataFrame(event_rows)

    require_unique_keys(mirror_features, ["recording_id"], "Mirror feature recordings")
    require_unique_keys(mirror_features, ["nfl_id"], "Mirror feature players")
    if len(mirror_features) != len(mirror_segments):
        raise ValueError("Mirror feature extraction changed recording membership.")
    return mirror_features, mirror_lateral_runs, mirror_reversal_events

