"""Fold-specific NFL prediction targets.
Source: 10_predictive_evaluation.ipynb, Cell 3; inclusive tertiles, distinct
from strict retrospective targets in direct association handoff.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from config import PREDICTIVE_TARGET_CONFIG as TARGET_CONFIG, DIRECT_PRIMARY_TARGETS as TARGET_COLUMNS, PLAYER_PLAY_KEYS as TARGET_KEYS

TARGET_DEPTH = TARGET_CONFIG["depth_feature"]
TARGET_LATERAL = TARGET_CONFIG["lateral_feature"]
TARGET_OUTCOME = TARGET_CONFIG["outcome"]
TARGET_CONTEXT = TARGET_CONFIG["context_features"]

def prepare_target_population(data):

    required_columns = list(dict.fromkeys(
        TARGET_KEYS
        + TARGET_CONTEXT
        + [
            TARGET_DEPTH,
            TARGET_LATERAL,
            TARGET_OUTCOME,
            "nfl_1s_pre_pressure_valid"
        ]
    ))

    missing = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing:
        raise KeyError(
            f"Missing target construction columns: {missing}"
        )

    result = data.loc[
        data["nfl_1s_pre_pressure_valid"].eq(True),
        required_columns
    ].copy()

    numeric_columns = [
        TARGET_DEPTH,
        TARGET_LATERAL,
        TARGET_OUTCOME
    ]

    for col in numeric_columns:
        result[col] = pd.to_numeric(
            result[col],
            errors="coerce"
        )

    result[numeric_columns] = (
        result[numeric_columns]
        .replace([np.inf, -np.inf], np.nan)
    )

    result = result.dropna(
        subset=numeric_columns
    ).reset_index(drop=True)

    result["offense_formation"] = (
        result["offense_formation"]
        .fillna("UNKNOWN")
        .astype(str)
    )

    assert result[TARGET_KEYS].notna().all().all()
    assert result["lined_up_position"].notna().all()
    assert result["season"].notna().all()

    assert result[TARGET_OUTCOME].isin([0, 1]).all()

    result[TARGET_OUTCOME] = (
        result[TARGET_OUTCOME].astype(int)
    )

    assert not result.duplicated(TARGET_KEYS).any()

    return result

def fit_target_movement_thresholds(training):

    lower = TARGET_CONFIG["lower_quantile"]
    upper = TARGET_CONFIG["upper_quantile"]

    grouped = training.groupby(
        "lined_up_position",
        observed=True
    )

    thresholds = pd.DataFrame({
        "depth_lower": grouped[TARGET_DEPTH].quantile(lower),
        "depth_upper": grouped[TARGET_DEPTH].quantile(upper),

        "lateral_lower": grouped[TARGET_LATERAL].quantile(lower),
        "lateral_upper": grouped[TARGET_LATERAL].quantile(upper),

        "reference_opportunities": grouped.size()
    })

    return thresholds

def apply_target_movement_thresholds(data, thresholds):

    result = data.copy().join(
        thresholds,
        on="lined_up_position"
    )

    threshold_columns = [
        "depth_lower",
        "depth_upper",
        "lateral_lower",
        "lateral_upper"
    ]

    if result[threshold_columns].isna().any().any():

        unsupported = result.loc[
            result[threshold_columns].isna().any(axis=1),
            "lined_up_position"
        ].unique()

        raise ValueError(
            "Training thresholds unavailable for positions: "
            f"{unsupported}"
        )

    favorable = (
        result[TARGET_DEPTH].le(result["depth_lower"])
        & result[TARGET_LATERAL].ge(result["lateral_upper"])
    )

    unfavorable = (
        result[TARGET_DEPTH].ge(result["depth_upper"])
        & result[TARGET_LATERAL].le(result["lateral_lower"])
    )

    result["favorable"] = favorable.astype(int)
    result["unfavorable"] = unfavorable.astype(int)

    result["movement_profile"] = np.select(
        [favorable, unfavorable],
        ["Favorable", "Unfavorable"],
        default="Other"
    )

    return result

def fit_target_context_model(training):

    model = make_pipeline(
        OneHotEncoder(handle_unknown="ignore"),

        LogisticRegression(
            C=TARGET_CONFIG["context_model_C"],
            max_iter=1000
        )
    )

    model.fit(
        training[TARGET_CONTEXT].astype(str),
        training[TARGET_OUTCOME]
    )

    return model

def predict_target_expected_pressure(model, testing):

    probabilities = model.predict_proba(
        testing[TARGET_CONTEXT].astype(str)
    )[:, 1]

    assert np.isfinite(probabilities).all()

    assert (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all()

    return probabilities

def crossfit_target_expected_pressure(data, *, return_folds=False):

    expected = np.full(len(data), np.nan)
    fold_labels = np.full(len(data), -1, dtype=int)

    n_splits = min(
        TARGET_CONFIG["context_cv_splits"],
        data["game_id"].nunique()
    )

    if n_splits < 2:
        raise ValueError(
            "Insufficient games for contextual cross-fitting."
        )

    splitter = GroupKFold(n_splits=n_splits)

    for fold, (train_idx, validation_idx) in enumerate(splitter.split(
        data, groups=data["game_id"]
    ), 1):
        fold_labels[validation_idx] = fold

        context_train = data.iloc[train_idx]
        context_validation = data.iloc[validation_idx]

        assert not (
            set(context_train["game_id"])
            & set(context_validation["game_id"])
        )

        model = fit_target_context_model(
            context_train
        )

        expected[validation_idx] = (
            predict_target_expected_pressure(
                model,
                context_validation
            )
        )

    assert np.isfinite(expected).all()

    return (expected, fold_labels) if return_folds else expected

def aggregate_player_targets(data):

    profiles = (
        data.groupby("nfl_id")
        .agg(
            opportunities=(TARGET_OUTCOME, "size"),
            games=("game_id", "nunique"),

            favorable_rate_pct=("favorable", "mean"),
            unfavorable_rate_pct=("unfavorable", "mean"),

            pressure_rate_pct=(TARGET_OUTCOME, "mean"),
            expected_pressure_pct=("expected_pressure", "mean"),

            median_retreat_depth=(TARGET_DEPTH, "median"),
            median_lateral_mobility=(TARGET_LATERAL, "median")
        )
        .reset_index()
    )

    percentage_columns = [
        "favorable_rate_pct",
        "unfavorable_rate_pct",
        "pressure_rate_pct",
        "expected_pressure_pct"
    ]

    profiles[percentage_columns] *= 100

    profiles["movement_profile_balance_pp"] = (
        profiles["favorable_rate_pct"]
        - profiles["unfavorable_rate_pct"]
    )

    profiles["pressure_over_expected_pp"] = (
        profiles["pressure_rate_pct"]
        - profiles["expected_pressure_pct"]
    )

    profiles["sufficient_support"] = (
        profiles["opportunities"].ge(
            TARGET_CONFIG["minimum_player_opportunities"]
        )
        & profiles["games"].ge(
            TARGET_CONFIG["minimum_player_games"]
        )
    )

    assert profiles["nfl_id"].is_unique

    assert profiles[TARGET_COLUMNS].notna().all().all()

    assert profiles[TARGET_COLUMNS].apply(
        lambda col: col.between(-100, 100).all()
    ).all()

    return profiles

def construct_fold_targets(
    data,
    training_player_ids,
    testing_player_ids
):

    training_ids = set(training_player_ids)
    testing_ids = set(testing_player_ids)

    if not training_ids or not testing_ids:
        raise ValueError("Empty training or held-out player set.")
    if training_ids.intersection(testing_ids):
        raise ValueError("Player leakage between training and testing.")

    available_ids = set(data["nfl_id"])

    assert training_ids.issubset(available_ids)
    assert testing_ids.issubset(available_ids)

    training = data.loc[
        data["nfl_id"].isin(training_ids)
    ].copy().reset_index(drop=True)

    testing = data.loc[
        data["nfl_id"].isin(testing_ids)
    ].copy().reset_index(drop=True)

    assert len(training) > 0
    assert len(testing) > 0

    # Fit movement thresholds using training players only.

    thresholds = fit_target_movement_thresholds(
        training
    )

    training = apply_target_movement_thresholds(
        training,
        thresholds
    )

    testing = apply_target_movement_thresholds(
        testing,
        thresholds
    )

    # Cross-fit training contextual expectations.

    training["expected_pressure"], training["context_fold"] = crossfit_target_expected_pressure(training, return_folds=True)

    # Fit the final contextual model on training players.

    context_model = fit_target_context_model(
        training
    )

    # Evaluate held-out players using the training model.

    testing["expected_pressure"] = (
        predict_target_expected_pressure(
            context_model,
            testing
        )
    )

    training_profiles = aggregate_player_targets(
        training
    )

    testing_profiles = aggregate_player_targets(
        testing
    )

    assert not (
        set(training_profiles["nfl_id"])
        & set(testing_profiles["nfl_id"])
    )

    assert thresholds["reference_opportunities"].sum() == len(
        training
    )

    return {
        "training_targets": training_profiles,
        "testing_targets": testing_profiles,

        "movement_thresholds": thresholds,
        "context_model": context_model,

        "training_opportunities": training,
        "testing_opportunities": testing
    }
