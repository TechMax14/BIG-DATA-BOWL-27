"""Document the original manual recording decisions; never infer new labels.

Source: 02_pass_rush_drop_features.ipynb, Cells 8 and 8B.
The historical review decisions are explicit analytical inputs, not calculated
feature values. Identity cross-checks guard against shifted surrogate IDs.
"""

import numpy as np
import pandas as pd

INSPECTION_CASES = {34: 'Unusually large two-second depth gain',
 17: 'Large depth gain and possible active start',
 53: 'Large depth gain and onset sensitivity',
 126: 'Large depth gain and onset sensitivity',
 170: 'Largest onset threshold difference',
 250: 'Unusually long time to four yards',
 102: 'Extended recording beyond expected finish',
 198: 'Onset sensitivity and possible active start',
 5: 'Comparison example — negative Y',
 6: 'Comparison example — positive Y'}

INSPECTION_IDENTITIES = {34: (55922, 2023, 2, 'John Michael Schmitz'),
 17: (55891, 2023, 1, 'Anton Harrison'),
 53: (55971, 2023, 1, 'Blake Freeland'),
 126: (57183, 2024, 1, 'Roger Rosengarten'),
 170: (57337, 2024, 1, 'Beaux Limmer'),
 250: (58359, 2025, 5, 'Marcus Mbow'),
 102: (57141, 2024, 1, 'Troy Fautanu'),
 198: (58220, 2025, 4, 'Grey Zabel'),
 5: (55874, 2023, 1, 'Darnell Wright'),
 6: (55874, 2023, 2, 'Darnell Wright')}

INSPECTION_REVIEW = {34: ('possible_incomplete_initial_phase',
      'Early depth, lateral, speed and onset-relative timing',
      'flag_for_sensitivity_analysis',
      'Continuous acceleration; elevated initial speed; initial controlled phase not clearly '
      'observed.'),
 17: ('possible_incomplete_initial_phase',
      'Early depth, lateral, speed and onset-relative timing',
      'flag_for_sensitivity_analysis',
      'Continuous acceleration with limited evidence of an initial controlled phase.'),
 53: ('onset_uncertainty',
      'Onset-relative movement and landmark timing',
      'flag_for_sensitivity_analysis',
      'Preliminary movement; onset range of 1.4 seconds.'),
 126: ('onset_uncertainty',
       'Onset-relative movement and landmark timing',
       'flag_for_sensitivity_analysis',
       'Preliminary movement; onset range of 1.8 seconds.'),
 170: ('onset_uncertainty',
       'Onset-relative movement and landmark timing',
       'flag_for_sensitivity_analysis',
       'Multiple preliminary movements; onset range of 2.3 seconds.'),
 250: ('interrupted_movement',
       'Landmark timing and later segment measurements',
       'flag_for_sensitivity_analysis',
       'Initial movement followed by deceleration, depth reversal and resumed acceleration.'),
 102: ('extended_recording',
       'Unrestricted full-recording measurements',
       'retain_bounded_features_subject_to_validity',
       'Recording extends to 33.3 yards of depth; use bounded measurement regions.'),
 198: ('onset_uncertainty',
       'Onset-relative movement and landmark timing',
       'flag_for_sensitivity_analysis',
       'Onset range of 0.9 seconds; limited lateral movement and prolonged low-speed phase.'),
 5: ('no_major_issue_observed',
     'None identified during targeted inspection',
     'retain_candidate_features',
     'Useful negative-Y comparison example.'),
 6: ('terminal_landmark_not_observed',
     'Ten-yard landmark and dependent features',
     'retain_available_candidate_features',
     'Useful positive-Y comparison example; ten-yard landmark not reached.')}

# Original inspection parameters, separate from primary feature extraction.
INSPECTION_THRESHOLDS = [0.50, 0.75, 1.00]
INSPECTION_PRIMARY_THRESHOLD = 0.75
INSPECTION_SUSTAINED_FRAMES = 3
INSPECTION_LANDMARKS = [2.0, 4.0, 10.0]

def inspection_detect_onset(
    group,
    threshold,
    sustained_frames=3
):

    speed = group["s"].to_numpy(dtype=float)
    time = group["elapsed_s"].to_numpy(dtype=float)

    above_threshold = (
        np.isfinite(speed)
        & (speed >= threshold)
    )

    for i in range(
        len(group) - sustained_frames + 1
    ):

        end = i + sustained_frames

        if (
            above_threshold[i:end].all()
            and np.allclose(
                np.diff(time[i:end]),
                0.1,
                atol=0.001,
                rtol=0
            )
        ):
            return float(time[i])

    return np.nan

def inspection_landmark_time(time, depth, landmark):

    if depth[0] >= landmark:
        return float(time[0])

    for i in range(1, len(depth)):

        if not np.isfinite(
            [depth[i - 1], depth[i],
             time[i - 1], time[i]]
        ).all():
            continue

        if depth[i - 1] < landmark <= depth[i]:

            # Avoid interpolation across missing frames.
            if not np.isclose(
                time[i] - time[i - 1],
                0.1,
                atol=0.001,
                rtol=0
            ):
                return np.nan

            fraction = (
                (landmark - depth[i - 1])
                / (depth[i] - depth[i - 1])
            )

            return float(
                time[i - 1]
                + fraction * (time[i] - time[i - 1])
            )

    return np.nan

def reconstruct_inspection_review(drop_aligned):
    """Recalculate visual-review diagnostics and attach frozen notebook decisions."""
    inspection_frames = drop_aligned.loc[
        drop_aligned["recording_id"].isin(INSPECTION_CASES)
    ].copy()
    for recording_id, expected in INSPECTION_IDENTITIES.items():
        group = inspection_frames.loc[inspection_frames["recording_id"].eq(recording_id)]
        identities = group[["nfl_id", "draft_year", "attempt", "display_name"]].drop_duplicates()
        if len(identities) != 1 or tuple(identities.iloc[0]) != expected:
            raise ValueError(f"Archived Drop inspection identity mismatch for recording {recording_id}. "
                             "Review source recording mapping before applying historical annotations.")
    inspection_rows = []

    for recording_id, group in inspection_frames.groupby(
        "recording_id"
    ):

        group = group.sort_values("frame_idx")

        first = group.iloc[0]

        time = group["elapsed_s"].to_numpy(dtype=float)
        depth = -group["x_rel"].to_numpy(dtype=float)

        onset_times = {
            threshold: inspection_detect_onset(
                group,
                threshold,
                INSPECTION_SUSTAINED_FRAMES
            )
            for threshold in INSPECTION_THRESHOLDS
        }

        primary_onset = onset_times[
            INSPECTION_PRIMARY_THRESHOLD
        ]

        finite_onsets = [
            value for value in onset_times.values()
            if np.isfinite(value)
        ]

        onset_range = (
            max(finite_onsets) - min(finite_onsets)
            if len(finite_onsets) == len(
                INSPECTION_THRESHOLDS
            )
            else np.nan
        )

        landmark_times = {
            landmark: inspection_landmark_time(
                time, depth, landmark
            )
            for landmark in INSPECTION_LANDMARKS
        }

        depth_at_onset = (
            np.interp(primary_onset, time, depth)
            if np.isfinite(primary_onset)
            else np.nan
        )

        depth_at_two_seconds = np.nan

        if (
            np.isfinite(primary_onset)
            and primary_onset + 2.0 <= time[-1]
        ):

            window_mask = (
                (time >= primary_onset)
                & (time <= primary_onset + 2.0 + 1e-8)
            )

            window_time = time[window_mask]

            if (
                len(window_time) >= 21
                and np.allclose(
                    np.diff(window_time),
                    0.1,
                    atol=0.001,
                    rtol=0
                )
            ):

                depth_at_two_seconds = (
                    np.interp(
                        primary_onset + 2.0,
                        time,
                        depth
                    )
                    - depth_at_onset
                )

        inspection_rows.append({
            "recording_id": recording_id,
            "display_name": first["display_name"],
            "draft_year": first["draft_year"],
            "attempt": first["attempt"],
            "inspection_reason": INSPECTION_CASES[
                recording_id
            ],
            "duration_s": time[-1],
            "initial_speed": first["s"],
            "onset_0p50_s": onset_times[0.50],
            "onset_0p75_s": onset_times[0.75],
            "onset_1p00_s": onset_times[1.00],
            "onset_range_s": onset_range,
            "depth_at_onset": depth_at_onset,
            "diagnostic_2s_depth_gain": depth_at_two_seconds,
            "recording_time_to_2yd": landmark_times[2.0],
            "recording_time_to_4yd": landmark_times[4.0],
            "recording_time_to_10yd": landmark_times[10.0],
            "max_depth": np.nanmax(depth),
            "terminal_speed": group["s"].iloc[-1]
        })

    drop_inspection_summary = pd.DataFrame(
        inspection_rows
    )

    drop_inspection_summary["inspection_order"] = (
        drop_inspection_summary["recording_id"].map({
            recording_id: i
            for i, recording_id in enumerate(
                INSPECTION_CASES
            )
        })
    )

    drop_inspection_summary = (
        drop_inspection_summary
        .sort_values("inspection_order")
        .drop(columns="inspection_order")
        .reset_index(drop=True)
    )
    review_columns = ["observed_issue", "affected_features", "recommended_action", "review_notes"]
    rows = []
    for row in drop_inspection_summary.to_dict("records"):
        decisions = dict(zip(review_columns, INSPECTION_REVIEW[row["recording_id"]]))
        rows.append({
            "recording_id": row["recording_id"],
            "display_name": row["display_name"],
            "draft_year": row["draft_year"],
            "inspection_reason": row["inspection_reason"],
            **decisions,
            **{key: row[key] for key in ["duration_s", "initial_speed", "onset_range_s",
                                         "diagnostic_2s_depth_gain", "max_depth"]},
        })
    return pd.DataFrame(rows)


def attach_review_flags(features, review):
    """Keep every recording in primary; OR the two original sensitivity flags."""
    records = features.merge(
        review[["recording_id", "observed_issue", "recommended_action"]],
        on="recording_id", how="left", validate="one_to_one",
    )
    records["reviewed_flag"] = records["observed_issue"].notna()
    records["inspection_sensitive_flag"] = records["recommended_action"].eq(
        "flag_for_sensitivity_analysis"
    ).fillna(False)
    if records["onset_sensitive_flag"].isna().any():
        raise ValueError("Missing onset sensitivity flag.")
    records["sensitivity_flag"] = records["onset_sensitive_flag"] | records["inspection_sensitive_flag"]
    for field in ["observed_issue", "recommended_action"]:
        records[field] = records[field].fillna("not_individually_reviewed")
    return records
