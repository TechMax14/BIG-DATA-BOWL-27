"""Original repeated player CV and fixed-target retrospective sensitivity.

Reconstruct every inner/outer fold's targets for repeated CV. In the fixed
benchmark only, use the full-cohort descriptive direct-association labels.
"""
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from config import (DIRECT_PRIMARY_TARGETS as PRIMARY_TARGETS,
                    PREDICTIVE_MODEL_CONFIG as MODEL_CONFIG,
                    PREDICTIVE_ROBUSTNESS_CONFIG as ROBUSTNESS_CONFIG)
from src.modeling.predictive_inputs import PREDICTOR_BLOCKS
from src.modeling.predictive_targets import construct_fold_targets
from src.modeling.predictive_models import (align_fold_players, build_predictive_model,
    tune_ridge_alpha, calculate_predictive_metrics, validate_fold_targets)
from src.modeling.predictive_evaluation import summarize_paired_errors

ROBUSTNESS_MODELS = ROBUSTNESS_CONFIG["models"]

def prepare_robustness_split(
    robustness_players, target_population,
    train_ids,
    test_ids,
    target_mode="fold_specific"
):

    train_ids = set(train_ids)
    test_ids = set(test_ids)

    assert not train_ids.intersection(test_ids)

    if target_mode == "fold_specific":

        targets = construct_fold_targets(
            target_population,
            train_ids,
            test_ids
        )

        validate_fold_targets(targets, train_ids, test_ids)
        train_targets = targets["training_targets"]
        test_targets = targets["testing_targets"]

    elif target_mode == "fixed_descriptive":

        # Original full-cohort direct-effectiveness targets.
        # Retrospective sensitivity benchmark only.

        train_targets = robustness_players.loc[
            robustness_players["nfl_id"].isin(train_ids),
            ["nfl_id"] + PRIMARY_TARGETS
        ]

        test_targets = robustness_players.loc[
            robustness_players["nfl_id"].isin(test_ids),
            ["nfl_id"] + PRIMARY_TARGETS
        ]

    else:

        raise ValueError(
            f"Unknown target mode: {target_mode}"
        )

    training = align_fold_players(
        robustness_players,
        train_ids,
        train_targets
    )

    testing = align_fold_players(
        robustness_players,
        test_ids,
        test_targets
    )

    assert len(training) == len(train_ids)
    assert len(testing) == len(test_ids)

    return training, testing


def prepare_robustness_inner_folds(
    robustness_players, target_population,
    training,
    seed,
    target_mode
):

    splitter = KFold(
        n_splits=ROBUSTNESS_CONFIG["inner_folds"],
        shuffle=True,
        random_state=seed
    )

    inner_folds = []

    for fold_number, (train_idx, val_idx) in enumerate(
        splitter.split(training),
        start=1
    ):

        inner_train_ids = (
            training.iloc[train_idx]["nfl_id"]
        )

        inner_val_ids = (
            training.iloc[val_idx]["nfl_id"]
        )

        inner_train, inner_validation = (
            prepare_robustness_split(
                robustness_players, target_population, inner_train_ids,
                inner_val_ids,
                target_mode=target_mode
            )
        )

        inner_folds.append({
            "inner_fold": fold_number,
            "training": inner_train,
            "validation": inner_validation
        })

    return inner_folds


def fit_robustness_models(
    training,
    testing,
    inner_folds,
    validation_strategy,
    target_mode,
    repeat,
    fold
):

    rows = []

    for target in PRIMARY_TARGETS:

        for model_id in ROBUSTNESS_MODELS:

            if model_id == "M0":

                alpha = np.nan

                predictions = np.full(
                    len(testing),
                    training[target].mean()
                )

            else:

                alpha, _ = tune_ridge_alpha(
                    model_id,
                    target,
                    inner_folds
                )

                features = PREDICTOR_BLOCKS[model_id]

                model = build_predictive_model(
                    model_id,
                    alpha
                )

                model.fit(
                    training[features],
                    training[target]
                )

                predictions = model.predict(
                    testing[features]
                )

            assert np.isfinite(predictions).all()

            for idx, player in testing.iterrows():

                observed = player[target]
                predicted = predictions[idx]

                rows.append({
                    "validation_strategy":
                        validation_strategy,

                    "target_mode": target_mode,
                    "repeat": repeat,
                    "fold": fold,

                    "nfl_id": player["nfl_id"],
                    "display_name": player["display_name"],
                    "draft_year": player["draft_year"],

                    "combine_position_group":
                        player["combine_position_group"],

                    "target": target,
                    "model_id": model_id,

                    "observed": observed,
                    "predicted": predicted,

                    "absolute_error": abs(
                        observed - predicted
                    ),

                    "selected_alpha": alpha
                })

    return rows

def sorted_players(players):
    result = players.sort_values("nfl_id").reset_index(drop=True).copy()
    if len(result) != 66 or not result["nfl_id"].is_unique:
        raise ValueError("Expected 66 unique prospects.")
    return result


def run_repeated_predictions(players, target_population):
    robustness_players = sorted_players(players)
    print("\nREPEATED PLAYER-LEVEL CROSS-VALIDATION")

    repeated_prediction_rows = []

    for repeat in range(
        1,
        ROBUSTNESS_CONFIG["outer_repeats"] + 1
    ):

        repeat_start = time.perf_counter()

        splitter = KFold(
            n_splits=ROBUSTNESS_CONFIG["outer_folds"],
            shuffle=True,
            random_state=(
                ROBUSTNESS_CONFIG["random_seed"]
                + repeat - 1
            )
        )

        for fold, (train_idx, test_idx) in enumerate(
            splitter.split(robustness_players),
            start=1
        ):

            train_ids = (
                robustness_players.iloc[train_idx]["nfl_id"]
            )

            test_ids = (
                robustness_players.iloc[test_idx]["nfl_id"]
            )

            training, testing = prepare_robustness_split(
                robustness_players, target_population, train_ids,
                test_ids,
                target_mode="fold_specific"
            )

            inner_folds = prepare_robustness_inner_folds(
                robustness_players, target_population, training,
                seed=ROBUSTNESS_CONFIG["random_seed"] + repeat * 100 + fold,
                target_mode="fold_specific"
            )

            repeated_prediction_rows.extend(
                fit_robustness_models(
                    training,
                    testing,
                    inner_folds,
                    validation_strategy="Repeated player CV",
                    target_mode="fold_specific",
                    repeat=repeat,
                    fold=fold
                )
            )

        print(
            f"  Repeat {repeat:02d}/"
            f"{ROBUSTNESS_CONFIG['outer_repeats']} "
            f"complete — "
            f"{time.perf_counter() - repeat_start:.1f}s",
            flush=True
        )

    repeated_cv_predictions = pd.DataFrame(
        repeated_prediction_rows
    )

    expected_repeated_predictions = (
        66
        * len(PRIMARY_TARGETS)
        * len(ROBUSTNESS_MODELS)
        * ROBUSTNESS_CONFIG["outer_repeats"]
    )

    assert len(repeated_cv_predictions) == (
        expected_repeated_predictions
    )

    assert not repeated_cv_predictions.duplicated([
        "repeat",
        "nfl_id",
        "target",
        "model_id"
    ]).any()

    assert repeated_cv_predictions.groupby([
        "repeat",
        "target",
        "model_id"
    ])["nfl_id"].nunique().eq(66).all()

    print(
        f"\nRepeated held-out predictions: "
        f"{len(repeated_cv_predictions):,}"
    )

    print("Repeated validation integrity: PASSED")
    return repeated_cv_predictions

def run_fixed_predictions(players):
    """Original retrospective target benchmark; never used for primary inference."""
    robustness_players = sorted_players(players)
    target_population = None
    DRAFT_CLASSES = sorted(robustness_players["draft_year"].unique())
    print("\nFIXED DESCRIPTIVE TARGET SENSITIVITY")
    print("Retrospective benchmark — not primary validation")

    fixed_target_prediction_rows = []

    for held_out_year in DRAFT_CLASSES:

        # Match the primary outer player splits.

        train_ids = robustness_players.loc[
            robustness_players["draft_year"].ne(
                held_out_year
            ),
            "nfl_id"
        ]

        test_ids = robustness_players.loc[
            robustness_players["draft_year"].eq(
                held_out_year
            ),
            "nfl_id"
        ]

        training, testing = prepare_robustness_split(
            robustness_players, target_population, train_ids,
            test_ids,
            target_mode="fixed_descriptive"
        )

        # Match Cell 4's inner splitting seed and player order.

        inner_folds = prepare_robustness_inner_folds(
            robustness_players, target_population, training,
            seed=MODEL_CONFIG["random_state"],
            target_mode="fixed_descriptive"
        )

        fixed_target_prediction_rows.extend(
            fit_robustness_models(
                training,
                testing,
                inner_folds,
                validation_strategy="Draft-class holdout",
                target_mode="fixed_descriptive",
                repeat=1,
                fold=int(held_out_year)
            )
        )

        print(
            f"  Held-out class {held_out_year}: complete",
            flush=True
        )

    fixed_target_predictions = pd.DataFrame(
        fixed_target_prediction_rows
    )

    assert len(fixed_target_predictions) == (
        66
        * len(PRIMARY_TARGETS)
        * len(ROBUSTNESS_MODELS)
    )

    assert not fixed_target_predictions.duplicated([
        "nfl_id",
        "target",
        "model_id"
    ]).any()
    return fixed_target_predictions

def bootstrap_position_contrast(data, robustness_rng):

    n_iterations = ROBUSTNESS_CONFIG[
        "bootstrap_iterations"
    ]

    position_bootstraps = {}
    position_means = {}

    for position in ["IOL", "T"]:

        position_data = data.loc[
            data["combine_position_group"].eq(position)
        ]

        bootstrap_sums = np.zeros(n_iterations)

        for _, group in position_data.groupby(
            "draft_year"
        ):

            values = group[
                "error_improvement"
            ].to_numpy()

            indices = robustness_rng.integers(
                0,
                len(values),
                size=(n_iterations, len(values))
            )

            bootstrap_sums += (
                values[indices].sum(axis=1)
            )

        position_bootstraps[position] = (
            bootstrap_sums / len(position_data)
        )

        position_means[position] = (
            position_data["error_improvement"].mean()
        )

    # Positive values indicate a larger improvement for IOL.

    bootstrap_contrast = (
        position_bootstraps["IOL"]
        - position_bootstraps["T"]
    )

    lower, upper = np.quantile(
        bootstrap_contrast,
        [0.025, 0.975]
    )

    return {
        "iol_improvement_pp": position_means["IOL"],
        "tackle_improvement_pp": position_means["T"],

        "iol_minus_tackle_pp": (
            position_means["IOL"]
            - position_means["T"]
        ),

        "bootstrap_ci_lower": lower,
        "bootstrap_ci_upper": upper,

        "interval_excludes_zero": (
            lower > 0 or upper < 0
        )
    }

def validate_sensitivity_predictions(players, predictions, fixed=False):
    """Ensure each prospect has one prediction per target/model/repeat."""
    expected_ids = set(players["nfl_id"])
    keys = ["repeat", "nfl_id", "target", "model_id"]
    n_repeats = 1 if fixed else ROBUSTNESS_CONFIG["outer_repeats"]
    expected_rows = len(expected_ids) * len(PRIMARY_TARGETS) * len(ROBUSTNESS_MODELS) * n_repeats
    if (len(predictions) != expected_rows or predictions.duplicated(keys).any()
        or set(predictions["repeat"]) != set(range(1, n_repeats + 1))
        or set(predictions["nfl_id"]) != expected_ids
        or set(predictions["target"]) != set(PRIMARY_TARGETS)
        or set(predictions["model_id"]) != set(ROBUSTNESS_MODELS)):
        raise ValueError("Incomplete or duplicate sensitivity predictions.")
    if not predictions.groupby(["repeat", "target", "model_id"])["nfl_id"].nunique().eq(len(expected_ids)).all():
        raise ValueError("Some sensitivity model/repeat combinations omit prospects.")
    if not predictions.groupby(["repeat", "nfl_id", "target"])["observed"].nunique().eq(1).all():
        raise ValueError("Models within a sensitivity split disagree on the observed target.")
    if not predictions.groupby(["repeat", "nfl_id"])["fold"].nunique().eq(1).all():
        raise ValueError("Player assigned to different validation folds across models.")
    if not np.isfinite(predictions[["observed", "predicted", "absolute_error"]]).all().all():
        raise ValueError("Nonfinite sensitivity predictions.")
    if not np.allclose(predictions["absolute_error"], (predictions["observed"]-predictions["predicted"]).abs(), atol=1e-10, rtol=1e-10):
        raise ValueError("Sensitivity absolute errors disagree with predictions.")
    target_mode = "fixed_descriptive" if fixed else "fold_specific"
    strategy = "Draft-class holdout" if fixed else "Repeated player CV"
    if not predictions["target_mode"].eq(target_mode).all() or not predictions["validation_strategy"].eq(strategy).all():
        raise ValueError("Sensitivity prediction methodology mislabeled.")
    if fixed:
        if not predictions["fold"].eq(predictions["draft_year"]).all():
            raise ValueError("Fixed benchmark draft-class assignment mismatch.")
        target_table = players.set_index("nfl_id")
        for target in PRIMARY_TARGETS:
            rows = predictions.loc[predictions["target"].eq(target)]
            if not np.allclose(rows["observed"], rows["nfl_id"].map(target_table[target]), atol=1e-10, rtol=1e-10):
                raise ValueError("Fixed benchmark must use verified historical-definition descriptive targets.")
    elif set(predictions["fold"]) != set(range(1, ROBUSTNESS_CONFIG["outer_folds"] + 1)):
        raise ValueError("Repeated validation fold coverage mismatch.")


def summarize_robustness(players, paired_player_errors, predictive_overall_performance,
                         repeated_cv_predictions, fixed_target_predictions):
    robustness_players = sorted_players(players)
    robustness_rng = np.random.default_rng(ROBUSTNESS_CONFIG["random_seed"])
    validate_sensitivity_predictions(robustness_players, repeated_cv_predictions)
    validate_sensitivity_predictions(robustness_players, fixed_target_predictions, fixed=True)
    repeat_performance_rows = []

    for (
        repeat,
        target,
        model_id
    ), group in repeated_cv_predictions.groupby([
        "repeat",
        "target",
        "model_id"
    ]):

        repeat_performance_rows.append({
            "repeat": repeat,
            "target": target,
            "model_id": model_id,

            **calculate_predictive_metrics(group)
        })

    repeated_cv_performance = pd.DataFrame(
        repeat_performance_rows
    )

    repeated_cv_summary = (
        repeated_cv_performance.groupby([
            "target",
            "model_id"
        ])
        .agg(
            repeats=("repeat", "nunique"),
            mean_mae=("mae", "mean"),
            median_mae=("mae", "median"),
            min_mae=("mae", "min"),
            max_mae=("mae", "max"),
            mean_rmse=("rmse", "mean"),
            mean_r2=("r2", "mean"),
            mean_spearman=("spearman_rho", "mean")
        )
        .reset_index()
    )
    repeat_comparison_rows = []

    for (repeat, target), group in (
        repeated_cv_performance.groupby([
            "repeat",
            "target"
        ])
    ):

        mae = group.set_index("model_id")["mae"]

        for reference, comparison, label in [
            ("M2", "M4", "Incremental movement value"),
            ("M1", "M3", "Movement vs physical profile"),
            ("M0", "M3", "Movement vs population mean"),
            ("M2", "M3", "Movement vs traditional testing")
        ]:

            improvement = (
                mae[reference] - mae[comparison]
            )

            repeat_comparison_rows.append({
                "repeat": repeat,
                "target": target,
                "comparison": f"{reference}_vs_{comparison}",
                "comparison_label": label,

                "reference_mae": mae[reference],
                "comparison_mae": mae[comparison],

                "improvement_pp": improvement,

                "relative_improvement_pct": (
                    100 * improvement / mae[reference]
                )
            })

    repeated_cv_comparisons = pd.DataFrame(
        repeat_comparison_rows
    )

    repeated_cv_incremental_summary = (
        repeated_cv_comparisons.groupby([
            "target",
            "comparison"
        ])
        .agg(
            repeats=("repeat", "nunique"),

            mean_improvement_pp=(
                "improvement_pp", "mean"
            ),

            median_improvement_pp=(
                "improvement_pp", "median"
            ),

            minimum_improvement_pp=(
                "improvement_pp", "min"
            ),

            maximum_improvement_pp=(
                "improvement_pp", "max"
            ),

            mean_relative_improvement_pct=(
                "relative_improvement_pct", "mean"
            ),

            positive_repeats=(
                "improvement_pp",
                lambda x: int(x.gt(0).sum())
            )
        )
        .reset_index()
    )
    fixed_target_performance_rows = []

    for (target, model_id), group in (
        fixed_target_predictions.groupby([
            "target",
            "model_id"
        ])
    ):

        fixed_target_performance_rows.append({
            "target": target,
            "model_id": model_id,

            **calculate_predictive_metrics(group)
        })

    fixed_target_performance = pd.DataFrame(
        fixed_target_performance_rows
    )

    target_sensitivity_summary = (
        predictive_overall_performance[
            ["target", "model_id", "mae", "spearman_rho"]
        ]
        .merge(
            fixed_target_performance[
                ["target", "model_id", "mae", "spearman_rho"]
            ],
            on=["target", "model_id"],
            suffixes=("_fold_specific", "_fixed"),
            validate="one_to_one"
        )
    )

    target_sensitivity_summary["mae_difference"] = (
        target_sensitivity_summary["mae_fixed"]
        - target_sensitivity_summary["mae_fold_specific"]
    )
    availability_metadata = robustness_players[
        ["nfl_id", "athletic_tests_available"]
    ].copy()

    assert availability_metadata[
        "athletic_tests_available"
    ].between(0, 7).all()

    availability_metadata["testing_availability_group"] = (
        pd.cut(
            availability_metadata["athletic_tests_available"],
            bins=[-1, 3, 5, 7],
            labels=[
                "Limited (0–3)",
                "Partial (4–5)",
                "High (6–7)"
            ]
        )
    )

    availability_paired_errors = (
        paired_player_errors.merge(
            availability_metadata,
            on="nfl_id",
            validate="many_to_one"
        )
    )

    availability_rows = []

    for (
        target,
        comparison,
        availability
    ), group in availability_paired_errors.groupby(
        [
            "target",
            "comparison",
            "testing_availability_group"
        ],
        observed=True
    ):

        availability_rows.append({
            "target": target,
            "comparison": comparison,
            "testing_availability_group": str(availability),

            **summarize_paired_errors(group)
        })

    predictive_availability_sensitivity = pd.DataFrame(
        availability_rows
    )
    position_contrast_rows = []

    for (target, comparison), group in (
        paired_player_errors.groupby([
            "target",
            "comparison"
        ])
    ):

        position_contrast_rows.append({
            "target": target,
            "comparison": comparison,

            **bootstrap_position_contrast(group, robustness_rng)
        })

    predictive_position_contrasts = pd.DataFrame(
        position_contrast_rows
    )
    validation_sensitivity_rows = []

    for target in PRIMARY_TARGETS:

        primary = predictive_overall_performance.loc[
            predictive_overall_performance["target"].eq(target)
        ].set_index("model_id")["mae"]

        repeated = repeated_cv_summary.loc[
            repeated_cv_summary["target"].eq(target)
        ].set_index("model_id")["mean_mae"]

        fixed = fixed_target_performance.loc[
            fixed_target_performance["target"].eq(target)
        ].set_index("model_id")["mae"]

        for strategy, performance, interpretation in [

            (
                "Draft-class holdout",
                primary,
                "Primary evidence"
            ),

            (
                "Repeated player CV",
                repeated,
                "Within-cohort sensitivity"
            ),

            (
                "Fixed descriptive targets",
                fixed,
                "Retrospective benchmark only"
            )
        ]:

            for reference, comparison in [
                ("M2", "M4"),
                ("M1", "M3"),
                ("M0", "M3")
            ]:

                reference_mae = performance[reference]
                comparison_mae = performance[comparison]

                improvement = (
                    reference_mae - comparison_mae
                )

                validation_sensitivity_rows.append({
                    "target": target,
                    "validation_strategy": strategy,
                    "interpretation": interpretation,

                    "comparison": (
                        f"{reference}_vs_{comparison}"
                    ),

                    "reference_mae": reference_mae,
                    "comparison_mae": comparison_mae,

                    "improvement_pp": improvement,

                    "relative_improvement_pct": (
                        100 * improvement / reference_mae
                    )
                })

    predictive_validation_sensitivity = pd.DataFrame(
        validation_sensitivity_rows
    )
    robustness_exports = {

        "repeated_cv_predictions.csv":
            repeated_cv_predictions,

        "repeated_cv_performance.csv":
            repeated_cv_performance,

        "repeated_cv_summary.csv":
            repeated_cv_summary,

        "repeated_cv_comparisons.csv":
            repeated_cv_comparisons,

        "repeated_cv_incremental_summary.csv":
            repeated_cv_incremental_summary,

        "fixed_target_predictions.csv":
            fixed_target_predictions,

        "fixed_target_performance.csv":
            fixed_target_performance,

        "target_sensitivity_summary.csv":
            target_sensitivity_summary,

        "predictive_availability_sensitivity.csv":
            predictive_availability_sensitivity,

        "predictive_position_contrasts.csv":
            predictive_position_contrasts,

        "predictive_validation_sensitivity.csv":
            predictive_validation_sensitivity
    }
    return robustness_exports
