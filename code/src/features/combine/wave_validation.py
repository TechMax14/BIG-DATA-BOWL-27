"""Wave sensitivity analyses and fixed candidate exports.

Source: 03_five_yard_wave_features.ipynb, Cells 4–6.
Sensitivity runs vary one recorded setting at a time. They do not
select new features, filter the cohort, or establish reliability.
"""

import numpy as np
import pandas as pd

from config import (
    WAVE_VALIDATION_CONFIG, WAVE_SEGMENT_CONFIG, WAVE_CANDIDATE_FAMILIES,
    WAVE_CANDIDATE_FEATURES, WAVE_SELECTED_FEATURES, WAVE_PLAYER_KEYS,
    WAVE_REVERSAL_SCENARIOS,
)
from src.features.combine.five_yard_wave import (
    extract_wave_events, extract_wave_window, detect_terminal_sprint,
)

def compute_onset_sensitivity(wave_features):
    """Compare the three original alternative initial movement origins."""
    onset_sensitivity_rows = []

    for feature in [
        "1p0s_path_distance",
        "1p0s_mean_speed",
        "1p0s_speed_gain"
    ]:

        primary = f"onset_{feature}"

        for alternative in [
            f"recording_{feature}",
            f"onset_0p50_{feature}",
            f"onset_1p00_{feature}"
        ]:

            for subset_name, subset in [
                ("all_players", wave_features),
                (
                    "onset_stable",
                    wave_features.loc[
                        ~wave_features["onset_sensitive_flag"]
                    ]
                )
            ]:

                paired = subset[
                    [primary, alternative]
                ].dropna()

                onset_sensitivity_rows.append({
                    "feature": primary,
                    "alternative": alternative,
                    "subset": subset_name,
                    "players": len(paired),
                    "spearman": paired[primary].corr(
                        paired[alternative],
                        method="spearman"
                    ),
                    "median_absolute_change": (
                        paired[primary]
                        - paired[alternative]
                    ).abs().median()
                })

    wave_onset_sensitivity = pd.DataFrame(
        onset_sensitivity_rows
    )
    return wave_onset_sensitivity

def aggregate_validation_reversals(events, recording_ids):
    """Aggregate event metrics for a single scenario on the full recording index."""
    metrics = [
        "threshold_transition_s", "braking_duration_s", "reacceleration_duration_s",
        "braking_rate", "reacceleration_rate", "peak_to_peak_duration_s", "velocity_recovery_ratio",
    ]
    result = pd.DataFrame(index=pd.Index(recording_ids, name="recording_id"))
    events = events.copy()
    events["velocity_recovery_ratio"] = events["post_peak_velocity"] / events["pre_peak_velocity"]
    for axis in ["lateral", "longitudinal"]:
        grouped = events.loc[events["axis"].eq(axis)].groupby("recording_id")
        result[f"{axis}_event_count"] = grouped.size().reindex(result.index, fill_value=0)
        for metric in metrics:
            result[f"{axis}_{metric}_median"] = grouped[metric].median()
    return result

def compute_reversal_sensitivity(wave_segmented_frames, wave_features):
    """Hold original phases fixed and vary smoothing or axis threshold individually."""
    profiles = {}
    for scenario, (threshold, smoothing) in WAVE_REVERSAL_SCENARIOS.items():
        frames = wave_segmented_frames.sort_values(["recording_id", "elapsed_s"]).copy()
        for col in ["vx_coord", "vy_coord"]:
            frames[f"{col}_smooth"] = frames.groupby("recording_id")[col].transform(
                lambda x: x.rolling(smoothing, center=True, min_periods=3).median()
            )
        _, events = extract_wave_events(frames, axis_threshold=threshold)
        profiles[scenario] = aggregate_validation_reversals(events, wave_features["recording_id"])
    baseline = profiles["baseline"]
    original = wave_features.set_index("recording_id")
    # Baseline must reproduce the independently calculated original event metrics.
    for col in baseline:
        if col in original:
            if not np.allclose(baseline[col], original[col].reindex(baseline.index), equal_nan=True):
                raise ValueError(f"Wave baseline reversal reproduction mismatch: {col}")
    wave_reversal_profiles = profiles
    sensitivity_rows = []

    for scenario, alternative in (
        wave_reversal_profiles.items()
    ):

        if scenario == "baseline":
            continue

        for feature in baseline.columns:

            paired = pd.concat(
                [
                    baseline[feature].rename("primary"),
                    alternative[feature].rename("alternative")
                ],
                axis=1
            ).dropna()

            sensitivity_rows.append({
                "scenario": scenario,
                "feature": feature,
                "baseline_players": (
                    baseline[feature].notna().sum()
                ),
                "alternative_players": (
                    alternative[feature].notna().sum()
                ),
                "comparable_players": len(paired),
                "spearman": paired["primary"].corr(
                    paired["alternative"],
                    method="spearman"
                ),
                "median_absolute_change": (
                    paired["primary"]
                    - paired["alternative"]
                ).abs().median()
            })

    wave_reversal_sensitivity = pd.DataFrame(
        sensitivity_rows
    )

    wave_reversal_stability = (
        wave_reversal_sensitivity.groupby("feature")
        .agg(
            minimum_spearman=("spearman", "min"),
            median_spearman=("spearman", "median"),
            scenarios_with_valid_rho=("spearman", "count"),
            minimum_comparable_players=(
                "comparable_players", "min"
            )
        )
        .reset_index()
    )
    return wave_reversal_sensitivity, wave_reversal_stability

def compute_sprint_sensitivity(wave_phase_frames, wave_segments):
    """Vary only the original terminal sprint backtracking threshold."""
    sprint_rows = []
    for backtrack in WAVE_VALIDATION_CONFIG["sprint_backtrack_thresholds"]:
        for rid, group in wave_phase_frames.groupby(
            "recording_id"
        ):

            group = group.sort_values(
                "elapsed_s"
            ).reset_index(drop=True)

            start, anchor = detect_terminal_sprint(
                group, 3.0, backtrack_threshold=backtrack
            )

            finish = wave_segments.loc[
                wave_segments["recording_id"] == rid,
                "finish_time_s"
            ].iloc[0]

            row = {
                "recording_id": rid,
                "backtrack_threshold": backtrack,
                "sprint_start_s": start
            }

            for duration in [1.0, 2.0]:

                valid = (
                    np.isfinite([start, finish]).all()
                    and start + duration <= finish
                )

                values = extract_wave_window(
                    group,
                    start if valid else np.nan,
                    duration
                )

                label = str(duration).replace(".", "p")

                row[f"sprint_start_{label}s_speed_gain"] = (
                    values["speed_gain"]
                )

                row[f"sprint_start_{label}s_path_distance"] = (
                    values["path_distance"]
                )

            sprint_rows.append(row)
    wave_sprint_scenarios = pd.DataFrame(sprint_rows)

    sprint_baseline = wave_sprint_scenarios.loc[
        wave_sprint_scenarios["backtrack_threshold"] == 0.50
    ].set_index("recording_id")

    sprint_sensitivity_rows = []

    for threshold in [0.25, 1.00]:

        alternative = wave_sprint_scenarios.loc[
            wave_sprint_scenarios["backtrack_threshold"]
            == threshold
        ].set_index("recording_id")

        for feature in [
            "sprint_start_s",
            "sprint_start_1p0s_speed_gain",
            "sprint_start_2p0s_speed_gain",
            "sprint_start_1p0s_path_distance"
        ]:

            paired = pd.concat(
                [
                    sprint_baseline[feature].rename("primary"),
                    alternative[feature].rename("alternative")
                ],
                axis=1
            ).dropna()

            sprint_sensitivity_rows.append({
                "backtrack_threshold": threshold,
                "feature": feature,
                "comparable_players": len(paired),
                "spearman": paired["primary"].corr(
                    paired["alternative"],
                    method="spearman"
                ),
                "median_absolute_change": (
                    paired["primary"]
                    - paired["alternative"]
                ).abs().median(),
                "max_absolute_change": (
                    paired["primary"]
                    - paired["alternative"]
                ).abs().max()
            })

    wave_sprint_sensitivity = pd.DataFrame(
        sprint_sensitivity_rows
    )
    return wave_sprint_scenarios, wave_sprint_sensitivity

def build_wave_feature_validation(wave_features, wave_reversal_stability):
    """Compute support, distribution, draft-class association and reversal sensitivity."""
    wave_validation = wave_features.copy()
    feature_cols = WAVE_CANDIDATE_FEATURES.copy()
    validation_rows = []

    for feature in feature_cols:

        values = wave_validation[feature]

        event_support = np.nan

        if feature.startswith("lateral_"):
            event_support = (
                wave_validation["lateral_event_count"] >= 2
            ).sum()

        elif feature.startswith("longitudinal_"):
            event_support = (
                wave_validation["longitudinal_event_count"] >= 2
            ).sum()

        validation_rows.append({
            "feature": feature,
            "valid_players": values.notna().sum(),
            "coverage_pct": values.notna().mean() * 100,
            "unique_values": values.nunique(),
            "median": values.median(),
            "iqr": (
                values.quantile(0.75)
                - values.quantile(0.25)
            ),
            "players_with_2plus_axis_events": event_support
        })

    wave_feature_validation = pd.DataFrame(validation_rows)

    # ------------------------------------------------------------
    # 3. Quantify draft-class-associated variation
    # ------------------------------------------------------------

    year_effect_rows = []

    for feature in feature_cols:

        data = wave_validation[
            ["draft_year", feature]
        ].dropna()

        grand_mean = data[feature].mean()

        total_ss = (
            (data[feature] - grand_mean) ** 2
        ).sum()

        between_ss = sum(
            len(group)
            * (group[feature].mean() - grand_mean) ** 2

            for _, group in data.groupby("draft_year")
        )

        year_medians = data.groupby(
            "draft_year"
        )[feature].median()

        year_effect_rows.append({
            "feature": feature,
            "year_eta_squared": (
                between_ss / total_ss
                if total_ss > 0 else np.nan
            ),
            "median_2023": year_medians.get(2023, np.nan),
            "median_2024": year_medians.get(2024, np.nan),
            "median_2025": year_medians.get(2025, np.nan)
        })

    wave_year_effects = pd.DataFrame(year_effect_rows)

    wave_feature_validation = wave_feature_validation.merge(
        wave_year_effects,
        on="feature",
        validate="one_to_one"
    )

    wave_feature_validation = (
        wave_feature_validation.merge(
            wave_reversal_stability,
            on="feature",
            how="left",
            validate="one_to_one"
        )
    )

    family_lookup = {
        feature: family
        for family, features in WAVE_CANDIDATE_FAMILIES.items()
        for feature in features
    }

    wave_feature_validation["family"] = (
        wave_feature_validation["feature"].map(family_lookup)
    )
    return wave_feature_validation

def build_wave_dictionary(wave_feature_validation, wave_sprint_sensitivity):
    """Attach calculated validation and sprint sensitivity to the original 12 descriptions."""
    wave_selected_dictionary = pd.DataFrame(
        [
            (
                "recording_1p0s_path_distance",
                "Initial movement",
                "yards",
                "primary",
                "Distance traveled during the first recorded second.",
                "Early movement development",
                "Recording start may not coincide with drill initiation."
            ),
            (
                "multi_lateral_p90_abs_velocity",
                "Lateral mobility",
                "yards/second",
                "primary",
                "90th percentile absolute lateral velocity.",
                "Lateral positioning and recovery range",
                "Strong draft-class association; phase dependent."
            ),
            (
                "lateral_braking_rate_median",
                "Lateral braking",
                "yards/second^2",
                "primary",
                "Median lateral velocity reduction rate before reversal.",
                "Ability to arrest lateral movement",
                "Moderate sensitivity to reversal detection."
            ),
            (
                "lateral_peak_to_peak_duration_s_median",
                "Lateral redirection",
                "seconds",
                "primary",
                "Median duration between opposing lateral velocity peaks.",
                "Complete lateral movement transition",
                "Influenced by movement amplitude and drill demands."
            ),
            (
                "lateral_reacceleration_rate_median",
                "Lateral reacceleration",
                "yards/second^2",
                "primary",
                "Median lateral velocity development rate after reversal.",
                "Regaining lateral movement velocity",
                "Dependent on observed reversal conditions."
            ),
            (
                "lateral_velocity_recovery_ratio_median",
                "Relative velocity recovery",
                "ratio",
                "primary",
                "Median ratio of post-reversal to pre-reversal peak velocity.",
                "Relative recovery of lateral movement velocity",
                "Affected by initial velocity and requested movement."
            ),
            (
                "longitudinal_reacceleration_rate_median",
                "Longitudinal reacceleration",
                "yards/second^2",
                "primary",
                "Median longitudinal velocity development rate after reversal.",
                "Forward-backward movement recovery",
                "Class association and limited event support."
            ),
            (
                "sprint_start_1p0s_speed_gain",
                "Sprint transition",
                "yards/second",
                "primary",
                "Speed gained during the first estimated sprint second.",
                "Transition from controlled movement to acceleration",
                "Dependent on estimated sprint boundary."
            ),
            (
                "multi_longitudinal_p90_abs_velocity",
                "Longitudinal mobility",
                "yards/second",
                "secondary",
                "90th percentile absolute longitudinal velocity.",
                "Forward-backward movement capacity",
                "Strong draft-class association; phase dependent."
            ),
            (
                "longitudinal_braking_rate_median",
                "Longitudinal braking",
                "yards/second^2",
                "secondary",
                "Median longitudinal velocity reduction rate before reversal.",
                "Ability to arrest longitudinal movement",
                "Class association and limited event support."
            ),
            (
                "axis_reversals_per_second",
                "Movement frequency",
                "axis reversals/second",
                "secondary",
                "Observed axis reversals per second of multidirectional movement.",
                "Frequency of multidirectional adjustments",
                "Coach demands are unobserved; not reaction time."
            ),
            (
                "sprint_x40_to_x30_mean_depth_velocity",
                "Terminal sprint",
                "yards/second",
                "secondary",
                "Mean longitudinal velocity between X40 and X30.",
                "Straight-line terminal movement speed",
                "May overlap with traditional sprint testing."
            )
        ],
        columns=[
            "feature",
            "movement_domain",
            "unit",
            "priority",
            "definition",
            "hypothesized_football_relevance",
            "limitation"
        ]
    )

    wave_selected_features = (
        wave_selected_dictionary["feature"].tolist()
    )

    if wave_selected_features != WAVE_SELECTED_FEATURES:
        raise ValueError("Wave dictionary differs from fixed selected feature list.")

    # ------------------------------------------------------------
    # 2. Attach validation results
    # ------------------------------------------------------------

    wave_selected_dictionary = (
        wave_selected_dictionary.merge(
            wave_feature_validation.drop(
                columns=["family"],
                errors="ignore"
            ),
            on="feature",
            how="left",
            validate="one_to_one"
        )
    )

    # Attach sprint boundary sensitivity separately.

    sprint_stability = (
        wave_sprint_sensitivity.groupby("feature")
        .agg(
            sprint_boundary_minimum_spearman=(
                "spearman", "min"
            ),
            sprint_boundary_maximum_change=(
                "max_absolute_change", "max"
            )
        )
        .reset_index()
    )

    wave_selected_dictionary = (
        wave_selected_dictionary.merge(
            sprint_stability,
            on="feature",
            how="left",
            validate="one_to_one"
        )
    )

    wave_selected_dictionary["export_column"] = (
        "wave_" + wave_selected_dictionary["feature"]
    )
    return wave_selected_dictionary

def build_wave_player_exports(wave_features, wave_sprint_scenarios):
    """Preserve raw player features, support flags and within-class rank representations."""
    wave_selected_features = WAVE_SELECTED_FEATURES
    wave_player_keys = [
        "nfl_id",
        "display_name",
        "draft_year",
        "nfl_position"
    ]

    wave_quality_columns = [
        "recording_id",
        "valid_segmentation",
        "onset_range_s",
        "onset_sensitive_flag",
        "lateral_event_count",
        "longitudinal_event_count",
        "multi_motion_coverage",
        "pre_sprint_duration_s",
        "sprint_duration_s"
    ]

    wave_player_export = wave_features[
        wave_player_keys
        + wave_quality_columns
        + wave_selected_features
    ].copy()

    # Flag low event support without excluding players.

    wave_player_export["lateral_low_event_support"] = (
        wave_player_export["lateral_event_count"] < 2
    )

    wave_player_export["longitudinal_low_event_support"] = (
        wave_player_export["longitudinal_event_count"] < 2
    )

    # Flag substantial sprint boundary uncertainty.

    sprint_start_ranges = (
        wave_sprint_scenarios.groupby("recording_id")[
            "sprint_start_s"
        ]
        .agg(lambda x: x.max() - x.min())
        .rename("sprint_boundary_range_s")
    )

    wave_player_export = wave_player_export.merge(
        sprint_start_ranges.reset_index(),
        on="recording_id",
        how="left",
        validate="one_to_one"
    )

    wave_player_export["sprint_boundary_sensitive_flag"] = (
        wave_player_export["sprint_boundary_range_s"] > 0.5
    )

    # ------------------------------------------------------------
    # 4. Within-class percentile representations
    # ------------------------------------------------------------

    wave_rank_export = wave_player_export.copy()

    for feature in wave_selected_features:

        wave_rank_export[feature] = (
            wave_rank_export.groupby("draft_year")[feature]
            .rank(method="average", pct=True)
        )

    # Prefix non-identifier columns for later integration.

    def prefix_wave_columns(df):

        return df.rename(
            columns={
                col: f"wave_{col}"
                for col in df.columns
                if col not in wave_player_keys
            }
        )

    wave_player_export = prefix_wave_columns(
        wave_player_export
    )

    wave_rank_export = prefix_wave_columns(
        wave_rank_export
    )

    # Distinguish percentile columns from raw measurements.

    wave_rank_export = wave_rank_export.rename(
        columns={
            f"wave_{feature}":
            f"wave_{feature}__year_percentile"

            for feature in wave_selected_features
        }
    )
    return wave_player_export, wave_rank_export

