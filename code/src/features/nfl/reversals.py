"""Conditional lateral reversal features. Source: original NFL movement Notebook 06, Cell 7."""

import numpy as np
import pandas as pd

from config import NFL_REVERSAL_CONFIG, PLAYER_PLAY_KEYS

KEYS = PLAYER_PLAY_KEYS
EVENT_COLUMNS = KEYS + [
    "season", "lined_up_position", "pressure_flag", "pre_pressure_window", "velocity_threshold",
    "from_direction", "to_direction", "event_start_s", "transition_time_s", "event_end_s",
    "pre_peak_velocity", "post_peak_velocity", "minimum_axis_speed", "braking_duration_s",
    "reacceleration_duration_s", "braking_rate", "reacceleration_rate",
    "peak_to_peak_duration_s", "velocity_recovery_ratio",
]

def extract_nfl_lateral_reversals(
    time,
    velocity,
    threshold,
    minimum_run_frames=3,
    maximum_gap_s=1.5,
):

    time = np.asarray(time, dtype=float)
    velocity = np.asarray(velocity, dtype=float)

    states = np.where(
        velocity >= threshold,
        1,
        np.where(velocity <= -threshold, -1, 0)
    )

    # Identify contiguous directional runs.
    boundaries = np.r_[
        0,
        np.flatnonzero(np.diff(states) != 0) + 1,
        len(states)
    ]

    runs = []

    for start, stop in zip(
        boundaries[:-1],
        boundaries[1:]
    ):

        direction = states[start]

        if direction == 0:
            continue

        if stop - start < minimum_run_frames:
            continue

        peak = start + np.argmax(
            np.abs(velocity[start:stop])
        )

        runs.append({
            "direction": direction,
            "start": start,
            "end": stop - 1,
            "peak": peak,
        })

    events = []

    for previous, following in zip(
        runs[:-1], runs[1:]
    ):

        if previous["direction"] == following["direction"]:
            continue

        gap = (
            time[following["start"]]
            - time[previous["end"]]
        )

        if gap > maximum_gap_s:
            continue

        pre_peak = previous["peak"]
        post_peak = following["peak"]

        transition_start = previous["end"]
        transition_end = following["start"]

        transition = (
            transition_start
            + np.argmin(
                np.abs(
                    velocity[
                        transition_start:transition_end + 1
                    ]
                )
            )
        )

        braking_duration = (
            time[transition] - time[pre_peak]
        )

        reacceleration_duration = (
            time[post_peak] - time[transition]
        )

        if (
            braking_duration <= 0
            or reacceleration_duration <= 0
        ):
            continue

        pre_speed = abs(velocity[pre_peak])
        post_speed = abs(velocity[post_peak])
        minimum_speed = abs(velocity[transition])

        events.append({
            "from_direction": previous["direction"],
            "to_direction": following["direction"],
            "event_start_s": time[pre_peak],
            "transition_time_s": time[transition],
            "event_end_s": time[post_peak],
            "pre_peak_velocity": pre_speed,
            "post_peak_velocity": post_speed,
            "minimum_axis_speed": minimum_speed,
            "braking_duration_s": braking_duration,
            "reacceleration_duration_s":
                reacceleration_duration,
            "braking_rate": (
                (pre_speed - minimum_speed)
                / braking_duration
            ),
            "reacceleration_rate": (
                (post_speed - minimum_speed)
                / reacceleration_duration
            ),
            "peak_to_peak_duration_s": (
                time[post_peak] - time[pre_peak]
            ),
            "velocity_recovery_ratio": (
                post_speed / pre_speed
            ),
        })

    return events


def extract_season_reversals(tracking, features, season):
    """Use the same raw retained frames and original valid two-second window filter."""
    cfg = NFL_REVERSAL_CONFIG
    meta = features.loc[features["nfl_2s_window_valid"].eq(True), KEYS + [
        "season", "snap_time", "snap_y", "play_direction", "lined_up_position",
        "pressure_flag", "time_to_pressure_allowed", "nfl_2s_pre_pressure_valid",
    ]].copy()
    if meta.duplicated(KEYS).any():
        raise ValueError("Duplicate eligible reversal opportunity keys.")
    # The base extractor preserves the original float32 snap coordinates.
    # Do not recompute them from rounded CSV values.
    meta["snap_time"] = pd.to_datetime(meta["snap_time"], errors="raise")
    meta["snap_y"] = meta["snap_y"].astype("float32")
    window = tracking[KEYS + ["time", "y"]].merge(meta, on=KEYS, how="inner", validate="many_to_one")
    window["timestamp"] = pd.to_datetime(window["time"], errors="coerce")
    window["relative_time_s"] = (window["timestamp"] - window["snap_time"]).dt.total_seconds()
    window = window.loc[window["relative_time_s"].between(0, cfg["window_s"] + 1e-6)].sort_values(
        KEYS + ["relative_time_s"]).copy()
    sign = window["play_direction"].astype(str).str.lower().str.strip().map({"right": 1, "left": -1})
    window["lateral_displacement"] = sign * (window["y"] - window["snap_y"])
    grouped = window.groupby(KEYS, sort=False)
    window["dt_s"] = grouped["relative_time_s"].diff()
    window["lateral_velocity"] = grouped["lateral_displacement"].diff() / window["dt_s"]
    window = window.loc[np.isclose(window["dt_s"], cfg["expected_dt"])].copy()
    window["lateral_velocity_smooth"] = window.groupby(KEYS, sort=False)["lateral_velocity"].transform(
        lambda s: s.rolling(cfg["smoothing_frames"], center=True, min_periods=3).median())
    records = []
    for key, group in window.groupby(KEYS, sort=False):
        time = group["relative_time_s"].to_numpy()
        velocity = group["lateral_velocity_smooth"].to_numpy()
        if len(time) != 20 or not np.isfinite(velocity).all() or not np.allclose(np.diff(time), cfg["expected_dt"]):
            continue
        first = group.iloc[0]
        for threshold in cfg["velocity_thresholds"]:
            events = extract_nfl_lateral_reversals(time, velocity, threshold, cfg["minimum_run_frames"],
                                                 cfg["maximum_transition_gap_s"])
            for event in events:
                records.append({**dict(zip(KEYS, key)), "season": season,
                                "lined_up_position": first["lined_up_position"],
                                "pressure_flag": first["pressure_flag"],
                                "pre_pressure_window": first["nfl_2s_pre_pressure_valid"],
                                "velocity_threshold": threshold, **event})
    print(f"  NFL reversal scan: {len(meta):,} valid 2s windows | {len(records):,} events across thresholds", flush=True)
    return pd.DataFrame(records, columns=EVENT_COLUMNS)


def summarize_reversal_events(features, events):
    """Primary threshold, pre-pressure support and original threshold summaries."""
    eligible = features.loc[features["nfl_2s_window_valid"].eq(True)]
    if eligible.empty:
        raise ValueError("No valid two-second opportunities.")
    if events.empty:
        raise ValueError("No NFL lateral reversals detected across thresholds.")
    if events.duplicated(KEYS + ["velocity_threshold", "event_start_s"]).any():
        raise ValueError("Duplicate NFL reversal event keys.")
    check = events.merge(eligible[KEYS + ["nfl_2s_pre_pressure_valid", "pressure_flag", "season", "lined_up_position"]],
                         on=KEYS, how="left", suffixes=("", "_source"), validate="many_to_one", indicator=True)
    if (not check["_merge"].eq("both").all() or
        not check["pre_pressure_window"].eq(check["nfl_2s_pre_pressure_valid"]).all() or
        any(not check[col].eq(check[col+"_source"]).all() for col in ["pressure_flag", "season", "lined_up_position"])):
        raise ValueError("Reversal event metadata disagrees with valid NFL opportunities.")
    rows = []
    for threshold in NFL_REVERSAL_CONFIG["velocity_thresholds"]:
        t = events.loc[events["velocity_threshold"].eq(threshold)]
        n = len(t[KEYS].drop_duplicates())
        rows.append({"velocity_threshold": threshold, "events": len(t),
                     "opportunities_with_reversal": n, "opportunity_coverage_pct": 100*n/len(eligible),
                     "players_with_reversal": t["nfl_id"].nunique()})
    primary = events.loc[events["velocity_threshold"].eq(NFL_REVERSAL_CONFIG["primary_threshold"])].copy()
    before_pressure = primary.loc[primary["pre_pressure_window"].eq(True)].copy()
    player_support = before_pressure.groupby("nfl_id").size().reindex(
        features["nfl_id"].unique(), fill_value=0).rename("pre_pressure_reversal_events").reset_index()
    return primary, before_pressure, pd.DataFrame(rows), player_support
