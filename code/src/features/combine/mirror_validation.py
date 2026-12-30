"""PassPro Mirror sensitivity, candidate coverage and player exports.

Source: 04_pass_pro_mirror_features.ipynb, Cells 3–5.
All nine scenarios are prespecified in the notebook; these are definition
sensitivity checks, not test-retest reliability or new outcome-based selection.
"""

import numpy as np
import pandas as pd

from config import (
    MIRROR_FEATURE_CONFIG, MIRROR_CANDIDATE_FEATURES, MIRROR_CANDIDATE_FAMILIES,
    MIRROR_SCENARIOS, MIRROR_SELECTED_LIBRARY, MIRROR_SELECTED_FEATURES,
)
from src.features.combine.passpro_mirror import (
    safe_ratio, extract_mirror_phase_features, extract_mirror_reversals,
    aggregate_mirror_events, extract_mirror_window,
)

def summarize_mirror_candidates(mirror_features):
    """Report original 29 candidate measures and valid support."""
    summary_rows = []

    for family, features in MIRROR_CANDIDATE_FAMILIES.items():

        for feature in features:

            values = mirror_features[feature]

            summary_rows.append({
                "family": family,
                "feature": feature,
                "valid_players": values.notna().sum(),
                "coverage_pct": values.notna().mean() * 100,
                "median": values.median(),
                "q25": values.quantile(0.25),
                "q75": values.quantile(0.75),
                "iqr": (
                    values.quantile(0.75)
                    - values.quantile(0.25)
                )
            })

    mirror_candidate_summary = pd.DataFrame(summary_rows)
    return mirror_candidate_summary

def compute_mirror_onset_sensitivity(mirror_features):
    """Compare original onset-relative measurements with alternative origins."""
    onset_rows = []

    for metric in [
        "path_distance",
        "speed_gain"
    ]:

        primary = f"onset_1p0s_{metric}"

        for origin in [
            "recording",
            "onset_0p50",
            "onset_1p00"
        ]:

            alternative = f"{origin}_1p0s_{metric}"

            paired = mirror_features[
                [primary, alternative]
            ].dropna()

            onset_rows.append({
                "feature": primary,
                "alternative": alternative,
                "players": len(paired),
                "spearman": paired[primary].corr(
                    paired[alternative],
                    method="spearman"
                ),
                "median_absolute_change": (
                    paired[primary] - paired[alternative]
                ).abs().median()
            })

    mirror_onset_sensitivity = pd.DataFrame(onset_rows)
    return mirror_onset_sensitivity

def extract_mirror_scenario(
    mirror_phase_frames, mirror_segments, *,
    threshold=0.75,
    smoothing=5,
    onset_col="movement_onset_s",
    terminal_col="terminal_start_s"
):

    rows = []
    event_rows = []

    segment_lookup = mirror_segments.set_index(
        "recording_id"
    )

    for rid, group in mirror_phase_frames.groupby(
        "recording_id"
    ):

        group = group.sort_values(
            "elapsed_s"
        ).reset_index(drop=True).copy()

        info = segment_lookup.loc[rid]

        onset = info[onset_col]
        terminal = info[terminal_col]

        row = {
            "recording_id": rid,
            "draft_year": info["draft_year"]
        }

        if (
            not np.isfinite([onset, terminal]).all()
            or terminal <= onset
        ):
            rows.append(row)
            continue

        # Recompute smoothing using the same
        # contiguous-block approach as Cell 2.

        group["vy_coord_smooth"] = (
            group.groupby("motion_block")["vy_coord"]
            .transform(
                lambda v: v.rolling(
                    smoothing,
                    center=True,
                    min_periods=3
                ).median()
            )
        )

        phase = group.loc[
            (group["elapsed_s"] >= onset)
            & (group["elapsed_s"] < terminal)
        ].reset_index(drop=True)

        duration = terminal - onset

        if phase.empty:
            rows.append(row)
            continue

        row.update(
            extract_mirror_phase_features(
                phase, duration
            )
        )

        runs, events = extract_mirror_reversals(
            phase,
            threshold=threshold,
            n_frames=MIRROR_FEATURE_CONFIG[
                "axis_sustained_frames"
            ],
            max_gap=MIRROR_FEATURE_CONFIG[
                "max_reversal_gap_s"
            ]
        )

        row.update(
            aggregate_mirror_events(
                runs, events, duration
            )
        )

        for event in events:

            event_rows.append({
                "recording_id": rid,
                "draft_year": info["draft_year"],
                **event
            })

        # Recalculate onset-relative windows.

        for window in [0.5, 1.0]:

            label = str(window).replace(".", "p")

            start = (
                onset
                if onset + window <= terminal
                else np.nan
            )

            values = extract_mirror_window(
                group, start, window
            )

            for metric, value in values.items():

                row[
                    f"onset_{label}s_{metric}"
                ] = value

        # Recalculate terminal transition windows.

        endpoint = (
            info["finish_time_s"]
            if info["reached_x50"]
            else info["duration_s"]
        )

        for window in [0.5, 1.0]:

            label = str(window).replace(".", "p")

            start = (
                terminal
                if terminal + window <= endpoint + 1e-8
                else np.nan
            )

            values = extract_mirror_window(
                group, start, window
            )

            for metric, value in values.items():

                row[
                    f"terminal_{label}s_{metric}"
                ] = value

        rows.append(row)

    profiles = (
        pd.DataFrame(rows)
        .set_index("recording_id")
    )

    return profiles, (pd.DataFrame(event_rows) if event_rows else pd.DataFrame(columns=["recording_id", "draft_year"]))

def compute_mirror_sensitivity(mirror_phase_frames, mirror_segments, mirror_features, mirror_reversal_events):
    """Recompute nine original parameter/boundary scenarios; confirm baseline parity."""
    feature_cols = MIRROR_CANDIDATE_FEATURES.copy()
    mirror_scenario_profiles = {}
    mirror_scenario_events = {}

    for scenario, settings in MIRROR_SCENARIOS.items():

        profiles, events = extract_mirror_scenario(
            mirror_phase_frames, mirror_segments, **settings
        )

        mirror_scenario_profiles[scenario] = profiles
        mirror_scenario_events[scenario] = events

    baseline = mirror_scenario_profiles["baseline"]

    original = mirror_features.set_index("recording_id")

    # Confirm reproduction before comparing alternatives.

    for col in baseline.select_dtypes(
        include="number"
    ).columns:

        if col in original.columns:

            if not np.allclose(baseline[col], original[col].reindex(baseline.index), equal_nan=True):
                raise ValueError(f"Mirror baseline sensitivity mismatch: {col}")

    if len(mirror_scenario_events["baseline"]) != len(mirror_reversal_events):
        raise ValueError("Mirror baseline reversal count differs from primary extraction.")

    # ------------------------------------------------------------
    # 6. Compare sensitivity results
    # ------------------------------------------------------------

    sensitivity_rows = []

    sensitivity_features = [
        col for col in feature_cols
        if col in baseline.columns
    ]

    sensitivity_features += [
        "lateral_reversal_count",
        "positive_y_run_count",
        "negative_y_run_count"
    ]

    for scenario, alternative in (
        mirror_scenario_profiles.items()
    ):

        if scenario == "baseline":
            continue

        for feature in sensitivity_features:

            paired = pd.concat(
                [
                    baseline[feature].rename("primary"),
                    alternative[feature].rename("alternative"),
                    baseline["draft_year"]
                ],
                axis=1
            ).dropna()

            # Rank agreement within draft classes.

            within_ranks = (
                paired.groupby("draft_year")[
                    ["primary", "alternative"]
                ].rank(method="average", pct=True)
            )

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
                "within_year_rank_correlation": (
                    within_ranks["primary"].corr(
                        within_ranks["alternative"]
                    )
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

    mirror_feature_sensitivity = pd.DataFrame(
        sensitivity_rows
    )

    scenario_rows = []

    for scenario, profiles in (
        mirror_scenario_profiles.items()
    ):

        events = mirror_scenario_events[scenario]

        scenario_rows.append({
            "scenario": scenario,
            "events": len(events),
            "players_with_events": (
                events["recording_id"].nunique()
            ),
            "players_with_3plus_events": (
                profiles["lateral_reversal_count"] >= 3
            ).sum(),
            "directional_peak_balance_coverage": (
                profiles[
                    "directional_peak_velocity_imbalance"
                ].notna().sum()
            ),
            "directional_reaccel_balance_coverage": (
                profiles[
                    "directional_reacceleration_imbalance"
                ].notna().sum()
            )
        })

    mirror_scenario_summary = pd.DataFrame(scenario_rows)
    return mirror_scenario_profiles, mirror_feature_sensitivity, mirror_scenario_summary

def summarize_mirror_sensitivity(mirror_feature_sensitivity, scenarios, prefix):

    subset = mirror_feature_sensitivity.loc[
        mirror_feature_sensitivity["scenario"].isin(
            scenarios
        )
    ]

    return (
        subset.groupby("feature")
        .agg(**{
            f"{prefix}_minimum_spearman": (
                "spearman", "min"
            ),
            f"{prefix}_minimum_within_year_rho": (
                "within_year_rank_correlation", "min"
            ),
            f"{prefix}_minimum_comparable_players": (
                "comparable_players", "min"
            ),
            f"{prefix}_valid_scenarios": (
                "spearman", "count"
            )
        })
        .reset_index()
    )

def build_mirror_feature_validation(mirror_features, mirror_feature_sensitivity):
    """Compute support, draft-class association and separate reversal/boundary sensitivity."""
    feature_cols = MIRROR_CANDIDATE_FEATURES.copy()
    validation_rows = []

    for feature in feature_cols:

        data = mirror_features[
            ["draft_year", feature]
        ].dropna()

        values = data[feature]
        grand_mean = values.mean()

        total_ss = ((values - grand_mean) ** 2).sum()

        between_ss = sum(
            len(group)
            * (group[feature].mean() - grand_mean) ** 2
            for _, group in data.groupby("draft_year")
        )

        medians = data.groupby("draft_year")[feature].median()

        validation_rows.append({
            "feature": feature,
            "valid_players": len(values),
            "coverage_pct": len(values) / len(mirror_features) * 100,
            "unique_values": values.nunique(),
            "median": values.median(),
            "iqr": values.quantile(0.75) - values.quantile(0.25),
            "year_eta_squared": safe_ratio(
                between_ss, total_ss
            ),
            "median_2023": medians.get(2023, np.nan),
            "median_2024": medians.get(2024, np.nan),
            "median_2025": medians.get(2025, np.nan)
        })

    mirror_feature_validation = pd.DataFrame(validation_rows)

    family_lookup = {
        feature: family
        for family, features in MIRROR_CANDIDATE_FAMILIES.items()
        for feature in features
    }

    mirror_feature_validation["family"] = (
        mirror_feature_validation["feature"].map(family_lookup)
    )

    reversal_scenarios = [
        "lower_velocity_threshold",
        "higher_velocity_threshold",
        "less_smoothing",
        "more_smoothing"
    ]

    boundary_scenarios = [
        "earlier_onset",
        "later_onset",
        "earlier_terminal",
        "later_terminal"
    ]

    mirror_reversal_stability = summarize_mirror_sensitivity(
        mirror_feature_sensitivity, reversal_scenarios, "reversal"
    )

    mirror_boundary_stability = summarize_mirror_sensitivity(
        mirror_feature_sensitivity, boundary_scenarios, "boundary"
    )

    mirror_feature_validation = (
        mirror_feature_validation
        .merge(
            mirror_reversal_stability,
            on="feature",
            how="left",
            validate="one_to_one"
        )
        .merge(
            mirror_boundary_stability,
            on="feature",
            how="left",
            validate="one_to_one"
        )
    )
    return mirror_feature_validation

def build_mirror_dictionary(mirror_feature_validation):
    """Attach validation statistics and exact exported names to the fixed feature library."""
    mirror_feature_dictionary = pd.DataFrame(
        MIRROR_SELECTED_LIBRARY
    )

    mirror_selected_features = (
        mirror_feature_dictionary["feature"].tolist()
    )

    if mirror_selected_features != MIRROR_SELECTED_FEATURES:
        raise ValueError("Mirror feature dictionary differs from fixed library.")

    assert mirror_feature_dictionary["feature"].is_unique

    # ------------------------------------------------------------
    # 2. Attach validation statistics to dictionary
    # ------------------------------------------------------------

    validation_metadata = mirror_feature_validation.drop(
        columns=["family"],
        errors="ignore"
    )

    mirror_feature_dictionary = (
        mirror_feature_dictionary.merge(
            validation_metadata,
            on="feature",
            how="left",
            validate="one_to_one"
        )
    )

    mirror_feature_dictionary["exported_column"] = (
        "mirror_" + mirror_feature_dictionary["feature"]
        .str.replace(r"^mirror_", "", regex=True)
    )

    mirror_feature_dictionary["drill"] = (
        "PassPro Mirror"
    )

    mirror_feature_dictionary["aggregation"] = (
        "single_recording_per_player"
    )

    mirror_feature_dictionary["outcome_independent"] = True
    return mirror_feature_dictionary

def build_mirror_player_exports(mirror_features, mirror_feature_dictionary):
    """Preserve 10 raw measures, support flags and descriptive percentiles (0–100)."""
    mirror_selected_features = MIRROR_SELECTED_FEATURES
    metadata_cols = [
        "nfl_id",
        "display_name",
        "draft_year",
        "nfl_position"
    ]

    mirror_player_features = (
        mirror_features[
            metadata_cols + mirror_selected_features
        ].copy()
    )

    rename_map = dict(zip(
        mirror_feature_dictionary["feature"],
        mirror_feature_dictionary["exported_column"]
    ))

    mirror_player_features = (
        mirror_player_features.rename(
            columns=rename_map
        )
    )

    mirror_player_features["mirror_n_recordings"] = 1

    mirror_player_features["mirror_n_reversals"] = (
        mirror_features["lateral_reversal_count"]
    )

    mirror_player_features["mirror_n_lateral_runs"] = (
        mirror_features["lateral_run_count"]
    )

    mirror_player_features["mirror_onset_sensitive_flag"] = (
        mirror_features["onset_sensitive_flag"]
    )

    mirror_player_features["mirror_terminal_sensitive_flag"] = (
        mirror_features["terminal_sensitive_flag"]
    )

    mirror_player_features["mirror_low_event_support_flag"] = (
        mirror_features["lateral_reversal_count"] < 3
    )

    mirror_player_features["mirror_finish_not_reached_flag"] = (
        ~mirror_features["reached_x50"]
    )

    mirror_player_features["mirror_long_recording_flag"] = (
        mirror_features["long_recording_flag"]
    )

    mirror_player_features["mirror_invalid_segmentation_flag"] = (
        ~mirror_features["valid_segmentation"]
    )

    mirror_player_features["mirror_low_motion_coverage_flag"] = (
        mirror_features["mirror_motion_coverage"] < 0.95
    )

    mirror_player_features["mirror_motion_coverage"] = (
        mirror_features["mirror_motion_coverage"]
    )

    quality_flag_cols = [
        col for col in mirror_player_features.columns
        if col.endswith("_flag")
    ]

    mirror_quality_summary = (
        mirror_player_features[quality_flag_cols]
        .sum()
        .rename("flagged_players")
        .to_frame()
    )

    # ------------------------------------------------------------
    # 4. Create descriptive within-year percentiles
    # ------------------------------------------------------------

    # These percentiles describe observed movement values.
    # Higher percentiles do not necessarily mean better
    # football performance.
    #
    # Do not use full-cohort percentile transformations
    # directly in held-out predictive model evaluation.

    exported_feature_cols = (
        mirror_feature_dictionary["exported_column"].tolist()
    )

    mirror_player_year_percentiles = (
        mirror_player_features.copy()
    )

    mirror_player_year_percentiles[
        exported_feature_cols
    ] = (
        mirror_player_features.groupby("draft_year")[
            exported_feature_cols
        ].rank(
            method="average",
            pct=True
        ) * 100
    )
    return mirror_player_features, mirror_player_year_percentiles, mirror_quality_summary.reset_index()

def build_selected_scenario_profiles(mirror_scenario_profiles, mirror_features):
    """Preserve alternative per-player features for all nine scenarios."""
    mirror_selected_features = MIRROR_SELECTED_FEATURES
    sensitivity_profile_rows = []

    for scenario, profiles in (
        mirror_scenario_profiles.items()
    ):

        available_features = [
            feature
            for feature in mirror_selected_features
            if feature in profiles.columns
        ]

        scenario_table = profiles[
            ["draft_year"] + available_features
        ].reset_index()

        scenario_table["scenario"] = scenario

        sensitivity_profile_rows.append(
            scenario_table
        )

    mirror_selected_scenario_profiles = pd.concat(
        sensitivity_profile_rows,
        ignore_index=True
    )

    mirror_selected_scenario_profiles = (
        mirror_selected_scenario_profiles.merge(
            mirror_features[
                ["recording_id", "nfl_id"]
            ],
            on="recording_id",
            how="left",
            validate="many_to_one"
        )
    )
    return mirror_selected_scenario_profiles

