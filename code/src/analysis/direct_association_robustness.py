"""Pointwise player bootstrap, class/player exclusion and positional contrasts.
Source: 09_combine_to_nfl_effectiveness.ipynb, Cell 4.
"""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from config import DIRECT_PRIMARY_TARGETS as TARGETS, DIRECT_ROBUSTNESS_CONFIG as ROBUSTNESS_CONFIG
from src.analysis.direct_associations import COMBINE_FEATURES as VALIDATION_FEATURES, FEATURE_TO_DRILL

def feature_drill(feature):
    return FEATURE_TO_DRILL[feature]

def prepare_association(data, feature, target, controls):

    columns = list(dict.fromkeys(
        ["nfl_id", feature, target, *controls]
    ))

    subset = (
        data[columns]
        .dropna()
        .reset_index(drop=True)
    )

    x = subset[feature].to_numpy(dtype=float)
    y = subset[target].to_numpy(dtype=float)

    if controls:

        dummy = pd.get_dummies(
            subset[controls].astype(str),
            drop_first=True,
            dtype=float,
        ).to_numpy()

        design = np.column_stack([
            np.ones(len(subset)),
            dummy,
        ])

    else:

        design = np.ones((len(subset), 1))

    return subset, x, y, design

def adjusted_rank_rho(x, y, design):

    if len(x) < ROBUSTNESS_CONFIG["minimum_players"]:
        return np.nan

    if np.unique(x).size < 2 or np.unique(y).size < 2:
        return np.nan

    # Re-rank within every resampled dataset.

    x_rank = rankdata(x)
    y_rank = rankdata(y)

    ranks = np.column_stack([x_rank, y_rank])

    coefficients = np.linalg.lstsq(
        design,
        ranks,
        rcond=None,
    )[0]

    residuals = ranks - design @ coefficients

    x_resid = residuals[:, 0]
    y_resid = residuals[:, 1]

    denominator = (
        np.linalg.norm(x_resid)
        * np.linalg.norm(y_resid)
    )

    if denominator < 1e-10:
        return np.nan

    return float(
        np.clip(
            np.dot(x_resid, y_resid) / denominator,
            -1,
            1,
        )
    )

def bootstrap_association(x, y, design, rng):

    n = len(x)

    estimates = np.full(
        ROBUSTNESS_CONFIG["bootstrap_iterations"],
        np.nan,
    )

    for b in range(len(estimates)):

        indices = rng.integers(0, n, size=n)

        estimates[b] = adjusted_rank_rho(
            x[indices],
            y[indices],
            design[indices],
        )

    return estimates

def bootstrap_interval(estimates):

    valid = estimates[np.isfinite(estimates)]

    if len(valid) == 0:
        return np.nan, np.nan

    alpha = 1 - ROBUSTNESS_CONFIG["confidence_level"]

    return tuple(
        np.quantile(
            valid,
            [alpha / 2, 1 - alpha / 2],
        )
    )

def build_robustness_tables(linked):
    validation_df = linked.copy().reset_index(drop=True)
    POPULATIONS = {"All": validation_df, "IOL": validation_df.loc[validation_df["nfl_alignment_group"].eq("IOL")],
                   "T": validation_df.loc[validation_df["nfl_alignment_group"].eq("T")]}
    CONTROLS = {"All": ["draft_year", "nfl_position"], "IOL": ["draft_year"], "T": ["draft_year"]}
    rng = np.random.default_rng(ROBUSTNESS_CONFIG["random_seed"])
    bootstrap_rows = []
    player_exclusion_rows = []
    year_exclusion_rows = []

    bootstrap_cache = {}

    for population, data in POPULATIONS.items():

        controls = CONTROLS[population]

        print(f"\nValidating population: {population}")

        for feature_number, feature in enumerate(
            VALIDATION_FEATURES, start=1
        ):

            if feature_number % 8 == 0:
                print(f"  Features completed: {feature_number}/32")

            for target in TARGETS:

                subset, x, y, design = prepare_association(
                    data, feature, target, controls
                )

                n = len(subset)

                baseline = adjusted_rank_rho(
                    x, y, design
                )

                if not np.isfinite(baseline):
                    continue

                estimates = bootstrap_association(
                    x, y, design, rng
                )

                bootstrap_cache[
                    (population, feature, target)
                ] = estimates

                ci_lower, ci_upper = bootstrap_interval(
                    estimates
                )

                valid = estimates[np.isfinite(estimates)]

                bootstrap_rows.append({
                    "population": population,
                    "drill": feature_drill(feature),
                    "feature": feature,
                    "target": target,
                    "players": n,
                    "rho": baseline,
                    "ci_lower": ci_lower,
                    "ci_upper": ci_upper,
                    "ci_excludes_zero": (
                        ci_lower > 0 or ci_upper < 0
                    ),
                    "valid_bootstraps": len(valid),
                    "valid_bootstrap_pct": (
                        100 * len(valid) / len(estimates)
                    ),
                    "bootstrap_direction_pct": (
                        100 * np.mean(
                            np.sign(valid) == np.sign(baseline)
                        )
                        if len(valid) else np.nan
                    ),
                })

                # Leave one player out.

                for i in range(n):

                    keep = np.arange(n) != i

                    rho = adjusted_rank_rho(
                        x[keep],
                        y[keep],
                        design[keep],
                    )

                    player_exclusion_rows.append({
                        "population": population,
                        "feature": feature,
                        "target": target,
                        "excluded_nfl_id": subset.loc[i, "nfl_id"],
                        "players": n - 1,
                        "baseline_rho": baseline,
                        "rho": rho,
                        "absolute_change": abs(rho - baseline),
                        "direction_preserved": (
                            np.sign(rho) == np.sign(baseline)
                            if np.isfinite(rho) else np.nan
                        ),
                    })

                # Leave one draft class out.

                for year in sorted(subset["draft_year"].unique()):

                    keep = subset["draft_year"].ne(year).to_numpy()

                    rho = adjusted_rank_rho(
                        x[keep],
                        y[keep],
                        design[keep],
                    )

                    year_exclusion_rows.append({
                        "population": population,
                        "feature": feature,
                        "target": target,
                        "excluded_draft_year": year,
                        "players": int(keep.sum()),
                        "baseline_rho": baseline,
                        "rho": rho,
                        "absolute_change": abs(rho - baseline),
                        "direction_preserved": (
                            np.sign(rho) == np.sign(baseline)
                            if np.isfinite(rho) else np.nan
                        ),
                    })


    effectiveness_bootstrap = pd.DataFrame(bootstrap_rows)

    effectiveness_player_exclusions = pd.DataFrame(
        player_exclusion_rows
    )

    effectiveness_year_exclusions = pd.DataFrame(
        year_exclusion_rows
    )


    GROUP_KEYS = [
        "population",
        "feature",
        "target",
    ]

    player_summary = (
        effectiveness_player_exclusions
        .groupby(GROUP_KEYS)
        .agg(
            loo_minimum_rho=("rho", "min"),
            loo_maximum_rho=("rho", "max"),
            loo_maximum_change=("absolute_change", "max"),
            loo_direction_pct=("direction_preserved", "mean"),
            valid_player_exclusions=("rho", "count"),
        )
        .reset_index()
    )

    year_summary = (
        effectiveness_year_exclusions
        .groupby(GROUP_KEYS)
        .agg(
            year_minimum_rho=("rho", "min"),
            year_maximum_rho=("rho", "max"),
            year_maximum_change=("absolute_change", "max"),
            year_direction_pct=("direction_preserved", "mean"),
            valid_year_exclusions=("rho", "count"),
        )
        .reset_index()
    )

    player_summary["loo_direction_pct"] *= 100
    year_summary["year_direction_pct"] *= 100

    effectiveness_robustness = (
        effectiveness_bootstrap
        .merge(player_summary, on=GROUP_KEYS, validate="one_to_one")
        .merge(year_summary, on=GROUP_KEYS, validate="one_to_one")
    )

    effectiveness_robustness["absolute_rho"] = (
        effectiveness_robustness["rho"].abs()
    )

    # Exploratory screening only.
    # This does not replace the Cell 3 FDR correction.

    effectiveness_robustness["stable_exploratory_candidate"] = (
        effectiveness_robustness["absolute_rho"].ge(
            ROBUSTNESS_CONFIG["minimum_exploratory_rho"]
        )
        & effectiveness_robustness["ci_excludes_zero"]
        & effectiveness_robustness["loo_direction_pct"].eq(100)
        & effectiveness_robustness["year_direction_pct"].eq(100)
        & effectiveness_robustness["valid_year_exclusions"].eq(3)
        & effectiveness_robustness["valid_player_exclusions"].eq(
            effectiveness_robustness["players"]
        )
        & effectiveness_robustness["valid_bootstrap_pct"].ge(
            ROBUSTNESS_CONFIG["minimum_valid_bootstrap_pct"]
        )
    )

    position_difference_rows = []

    for feature in VALIDATION_FEATURES:

        for target in TARGETS:

            iol_key = ("IOL", feature, target)
            tackle_key = ("T", feature, target)

            if (
                iol_key not in bootstrap_cache
                or tackle_key not in bootstrap_cache
            ):
                continue

            iol_result = effectiveness_bootstrap.loc[
                effectiveness_bootstrap["population"].eq("IOL")
                & effectiveness_bootstrap["feature"].eq(feature)
                & effectiveness_bootstrap["target"].eq(target)
            ].iloc[0]

            tackle_result = effectiveness_bootstrap.loc[
                effectiveness_bootstrap["population"].eq("T")
                & effectiveness_bootstrap["feature"].eq(feature)
                & effectiveness_bootstrap["target"].eq(target)
            ].iloc[0]

            difference_distribution = (
                bootstrap_cache[tackle_key]
                - bootstrap_cache[iol_key]
            )

            ci_lower, ci_upper = bootstrap_interval(
                difference_distribution
            )

            valid_differences = difference_distribution[
                np.isfinite(difference_distribution)
            ]

            difference = (
                tackle_result["rho"] - iol_result["rho"]
            )

            position_difference_rows.append({
                "drill": feature_drill(feature),
                "feature": feature,
                "target": target,
                "iol_players": iol_result["players"],
                "tackle_players": tackle_result["players"],
                "iol_rho": iol_result["rho"],
                "tackle_rho": tackle_result["rho"],
                "tackle_minus_iol_rho": difference,
                "absolute_position_difference": abs(difference),
                "ci_lower": ci_lower,
                "ci_upper": ci_upper,
                "ci_excludes_zero": (
                    ci_lower > 0 or ci_upper < 0
                ),
                "valid_bootstraps": len(valid_differences),
                "opposite_directions": (
                    np.sign(iol_result["rho"])
                    != np.sign(tackle_result["rho"])
                ),
            })

    effectiveness_position_validation = pd.DataFrame(
        position_difference_rows
    )


    return {"association_bootstrap_validation.csv": effectiveness_bootstrap,
            "association_player_exclusion_sensitivity.csv": effectiveness_player_exclusions,
            "association_draft_year_sensitivity.csv": effectiveness_year_exclusions,
            "association_robustness_summary.csv": effectiveness_robustness,
            "association_position_difference_validation.csv": effectiveness_position_validation}
