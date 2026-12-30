"""Paired player-level error, conditional uncertainty and ranking evaluation.

Original methods: predictive evaluation notebook, Cell 5. Bootstrap and
leave-one-player-out influence condition on already fitted predictions.
"""
import numpy as np
import pandas as pd
from config import (DIRECT_PRIMARY_TARGETS as PRIMARY_TARGETS,
                    PREDICTIVE_EVALUATION_CONFIG as EVALUATION_CONFIG,
                    PREDICTIVE_EVALUATION_COMPARISONS as EVALUATION_COMPARISONS)
from src.modeling.predictive_models import MODEL_IDS

def summarize_paired_errors(data):

    improvement = data[
        "error_improvement"
    ].to_numpy()

    reference_mae = data[
        "reference_error"
    ].mean()

    comparison_mae = data[
        "comparison_error"
    ].mean()

    ties = np.isclose(
        improvement,
        0,
        atol=1e-10,
        rtol=0
    )

    wins = (improvement > 0) & ~ties
    losses = (improvement < 0) & ~ties

    return {
        "players": len(data),

        "reference_mae": reference_mae,
        "comparison_mae": comparison_mae,

        "mean_improvement_pp": improvement.mean(),

        "median_improvement_pp": np.median(
            improvement
        ),

        "relative_improvement_pct": (
            100 * improvement.mean() / reference_mae
            if reference_mae > 0
            else np.nan
        ),

        "improved_players": int(wins.sum()),
        "worsened_players": int(losses.sum()),
        "tied_players": int(ties.sum()),

        "improved_players_pct": (
            100 * wins.mean()
        )
    }

def bootstrap_paired_improvement(data, rng):

    n_iterations = EVALUATION_CONFIG[
        "bootstrap_iterations"
    ]

    bootstrap_sums = np.zeros(n_iterations)

    for _, group in data.groupby("draft_year"):

        differences = group[
            "error_improvement"
        ].to_numpy()

        n_players = len(differences)

        sample_indices = rng.integers(
            0,
            n_players,
            size=(n_iterations, n_players)
        )

        bootstrap_sums += (
            differences[sample_indices].sum(axis=1)
        )

    bootstrap_means = (
        bootstrap_sums / len(data)
    )

    tail = (
        1 - EVALUATION_CONFIG["confidence_level"]
    ) / 2

    lower, upper = np.quantile(
        bootstrap_means,
        [tail, 1 - tail]
    )

    return {
        "bootstrap_ci_lower": lower,
        "bootstrap_ci_upper": upper,

        "bootstrap_positive_fraction": (
            bootstrap_means > 0
        ).mean(),

        "interval_excludes_zero": (
            lower > 0 or upper < 0
        )
    }

def evaluate_player_influence(data):

    differences = data[
        "error_improvement"
    ].to_numpy()

    n = len(differences)

    leave_one_out = (
        differences.sum() - differences
    ) / (n - 1)

    full_mean = differences.mean()

    influence = np.abs(
        leave_one_out - full_mean
    )

    most_influential = int(
        np.argmax(influence)
    )

    return {
        "leave_one_out_min": leave_one_out.min(),

        "leave_one_out_max": leave_one_out.max(),

        "positive_leave_one_out_pct": (
            100 * (leave_one_out > 0).mean()
        ),

        "sign_stable_after_player_removal": bool(
            (leave_one_out > 0).all()
            or (leave_one_out < 0).all()
        ),

        "most_influential_player": (
            data.iloc[most_influential]["display_name"]
        ),

        "maximum_single_player_influence_pp": (
            influence.max()
        )
    }

def safe_spearman(observed, predicted):

    if (
        observed.nunique() < 2
        or predicted.nunique() < 2
    ):
        return np.nan

    return observed.corr(
        predicted,
        method="spearman"
    )

def evaluate_primary_predictions(predictions):
    """Return original paired and ranking evidence for a complete OOF matrix."""
    evaluation_predictions = predictions.copy()
    keys = ["nfl_id", "target", "model_id"]
    if (len(predictions) != 792 or predictions.duplicated(keys).any()
        or set(predictions["target"]) != set(PRIMARY_TARGETS)
        or set(predictions["model_id"]) != set(MODEL_IDS)
        or not predictions.groupby(["target", "model_id"])["nfl_id"].nunique().eq(66).all()
        or predictions["nfl_id"].nunique() != 66):
        raise ValueError("Incomplete or duplicate primary prediction matrix.")
    if not predictions["held_out_draft_class"].eq(predictions["draft_year"]).all():
        raise ValueError("Prediction is not from its player's held-out draft class.")
    if not predictions.groupby(["nfl_id", "target"])["observed"].nunique().eq(1).all():
        raise ValueError("Paired models have different observed targets.")
    if not np.isfinite(predictions[["observed", "predicted", "absolute_error"]]).all().all():
        raise ValueError("Nonfinite predictive values.")
    if not np.allclose(predictions["absolute_error"], (predictions["observed"]-predictions["predicted"]).abs(), atol=1e-10, rtol=1e-10):
        raise ValueError("Recorded absolute errors disagree with predictions.")
    rng = np.random.default_rng(EVALUATION_CONFIG["random_seed"])
    metadata_columns = [
        "nfl_id",
        "display_name",
        "draft_year",
        "combine_position_group",
        "opportunities"
    ]

    paired_error_rows = []

    for target in PRIMARY_TARGETS:

        target_data = evaluation_predictions.loc[
            evaluation_predictions["target"].eq(target)
        ]

        player_metadata = (
            target_data[metadata_columns]
            .drop_duplicates("nfl_id")
        )

        error_matrix = (
            target_data.pivot(
                index="nfl_id",
                columns="model_id",
                values="absolute_error"
            )
            .reset_index()
            .merge(
                player_metadata,
                on="nfl_id",
                validate="one_to_one"
            )
        )

        assert len(error_matrix) == 66
        assert error_matrix[MODEL_IDS].notna().all().all()

        for reference, comparison, label in EVALUATION_COMPARISONS:

            paired = error_matrix[
                metadata_columns
            ].copy()

            paired["target"] = target

            paired["comparison"] = (
                f"{reference}_vs_{comparison}"
            )

            paired["comparison_label"] = label

            paired["reference_model"] = reference
            paired["comparison_model"] = comparison

            paired["reference_error"] = (
                error_matrix[reference]
            )

            paired["comparison_error"] = (
                error_matrix[comparison]
            )

            paired["error_improvement"] = (
                paired["reference_error"]
                - paired["comparison_error"]
            )

            paired_error_rows.append(paired)

    paired_player_errors = pd.concat(
        paired_error_rows,
        ignore_index=True
    )
    paired_evidence_rows = []

    for (target, comparison), group in (
        paired_player_errors.groupby(
            ["target", "comparison"]
        )
    ):

        assert len(group) == 66

        paired_evidence_rows.append({
            "target": target,
            "comparison": comparison,

            "comparison_label": (
                group["comparison_label"].iloc[0]
            ),

            **summarize_paired_errors(group),
            **bootstrap_paired_improvement(group, rng),
            **evaluate_player_influence(group)
        })

    predictive_paired_evidence = pd.DataFrame(
        paired_evidence_rows
    )
    subgroup_rows = []

    for subgroup_column in [
        "draft_year",
        "combine_position_group"
    ]:

        for (
            target,
            comparison,
            subgroup
        ), group in paired_player_errors.groupby(
            [
                "target",
                "comparison",
                subgroup_column
            ]
        ):

            subgroup_rows.append({
                "target": target,
                "comparison": comparison,

                "subgroup_type": subgroup_column,
                "subgroup": str(subgroup),

                **summarize_paired_errors(group)
            })

    predictive_subgroup_evidence = pd.DataFrame(
        subgroup_rows
    )
    ranking_rows = []

    for (
        target,
        model_id,
        year
    ), group in evaluation_predictions.groupby(
        ["target", "model_id", "draft_year"]
    ):

        ranking_rows.append({
            "target": target,
            "model_id": model_id,
            "draft_year": year,

            "players": len(group),

            "spearman_rho": safe_spearman(
                group["observed"],
                group["predicted"]
            ),

            "prediction_std": (
                group["predicted"].std()
            ),

            "observed_std": (
                group["observed"].std()
            ),

            "mean_prediction_bias": (
                group["predicted"]
                - group["observed"]
            ).mean()
        })

    predictive_class_rankings = pd.DataFrame(
        ranking_rows
    )

    ranking_summary_rows = []

    for (target, model_id), group in (
        evaluation_predictions.groupby(
            ["target", "model_id"]
        )
    ):

        class_results = predictive_class_rankings.loc[
            predictive_class_rankings["target"].eq(target)
            & predictive_class_rankings["model_id"].eq(model_id)
        ]

        valid_class_results = class_results.dropna(
            subset=["spearman_rho"]
        )

        if len(valid_class_results):

            weighted_class_rho = np.average(
                valid_class_results["spearman_rho"],
                weights=valid_class_results["players"]
            )

        else:

            weighted_class_rho = np.nan

        ranking_summary_rows.append({
            "target": target,
            "model_id": model_id,

            "pooled_spearman": safe_spearman(
                group["observed"],
                group["predicted"]
            ),

            "weighted_within_class_spearman": (
                weighted_class_rho
            ),

            "rankable_draft_classes": len(
                valid_class_results
            ),

            "positive_rank_classes": int(
                valid_class_results[
                    "spearman_rho"
                ].gt(0).sum()
            ),

            "prediction_std": (
                group["predicted"].std()
            ),

            "observed_std": (
                group["observed"].std()
            )
        })

    predictive_ranking_summary = pd.DataFrame(
        ranking_summary_rows
    )
    primary_predictive_evidence = (
        predictive_paired_evidence.loc[
            predictive_paired_evidence[
                "comparison"
            ].eq("M2_vs_M4")
        ].copy()
    )
    evaluation_exports = {
        "paired_player_prediction_errors.csv":
            paired_player_errors,

        "predictive_paired_evidence.csv":
            predictive_paired_evidence,

        "predictive_subgroup_evidence.csv":
            predictive_subgroup_evidence,

        "predictive_class_rankings.csv":
            predictive_class_rankings,

        "predictive_ranking_summary.csv":
            predictive_ranking_summary,

        "primary_predictive_evidence.csv":
            primary_predictive_evidence
    }
    return evaluation_exports
