"""Context-only expected pressure, fitted without movement or player ID. Source: 08_nfl_movement_effectiveness.ipynb, Cell 7."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from config import CONTEXT_FEATURES, CONTEXT_FOLDS, CONTEXT_LOGISTIC_C, CONTEXT_MAX_ITER


def fit_context_model(training: pd.DataFrame):
    model = make_pipeline(
        OneHotEncoder(handle_unknown="ignore"),
        LogisticRegression(max_iter=CONTEXT_MAX_ITER, C=CONTEXT_LOGISTIC_C),
    )
    model.fit(training[CONTEXT_FEATURES].astype(str), training["pressure_flag"])
    return model


def predict_expected_pressure(model, testing: pd.DataFrame):
    return model.predict_proba(testing[CONTEXT_FEATURES].astype(str))[:, 1]


def crossfit_expected_pressure(data: pd.DataFrame):
    """Exactly five game-grouped folds; save fold labels for verification."""
    expected = np.full(len(data), np.nan)
    fold_labels = np.full(len(data), -1, dtype=int)
    splitter = GroupKFold(n_splits=CONTEXT_FOLDS)
    for fold, (train, test) in enumerate(splitter.split(data, groups=data["game_id"]), 1):
        training, testing = data.iloc[train], data.iloc[test]
        if not set(training["game_id"]).isdisjoint(testing["game_id"]):
            raise ValueError("Game leakage in context fold.")
        model = fit_context_model(training)
        expected[test] = predict_expected_pressure(model, testing)
        fold_labels[test] = fold
    if not np.isfinite(expected).all() or (fold_labels < 0).any():
        raise ValueError("Incomplete cross-fitted pressure probabilities.")
    return expected, fold_labels
