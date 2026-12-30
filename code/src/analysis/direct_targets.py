"""Historical direct-association targets, distinct from the final robustness profiles.

Source: 08_nfl_movement_effectiveness.ipynb, Cell 6.
Strict tertile membership and original context-column ordering are intentional.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from config import DIRECT_TARGET_CONFIG as CFG, DEPTH_FEATURE as DEPTH, LATERAL_FEATURE as LATERAL, PLAYER_PLAY_KEYS
from src.data_validation import require_unique_keys
from src.analysis.player_effectiveness import dominant_alignment


def build_direct_targets(features):
    """Build retrospective targets from verified opportunity rows; no historical export inputs."""
    pe = features.loc[features["nfl_1s_pre_pressure_valid"].eq(True)].copy().reset_index(drop=True)
    require_unique_keys(pe, PLAYER_PLAY_KEYS, "direct effectiveness sample")
    if pe[[DEPTH, LATERAL, "pressure_flag", "game_id", "season"]].isna().any().any():
        raise ValueError("Missing direct effectiveness input.")
    pe["pressure_flag"] = pe["pressure_flag"].astype(int)
    pe["alignment_group"] = pe["lined_up_position"].map({"C": "IOL", "G": "IOL", "T": "T"})
    if pe["alignment_group"].isna().any():
        raise ValueError("Unexpected NFL alignment.")
    pe["formation_model"] = pe["offense_formation"].fillna("UNKNOWN").replace({"UNKNOWN": "OTHER", "WILDCAT": "OTHER"})
    threshold_rows = []
    pe["depth_group"] = "Middle"
    pe["lateral_group"] = "Middle"
    for position, group in pe.groupby("lined_up_position"):
        for feature, target in [(DEPTH, "depth_group"), (LATERAL, "lateral_group")]:
            lower = group[feature].quantile(CFG["lower_quantile"])
            upper = group[feature].quantile(CFG["upper_quantile"])
            threshold_rows.append(dict(position=position, feature=feature, lower_threshold=lower,
                                       upper_threshold=upper, opportunities=len(group)))
            mask = pe["lined_up_position"].eq(position)
            pe.loc[mask & pe[feature].lt(lower), target] = "Low"
            pe.loc[mask & pe[feature].gt(upper), target] = "High"
    pe["favorable_profile"] = (pe["depth_group"].eq("Low") & pe["lateral_group"].eq("High")).astype(int)
    pe["unfavorable_profile"] = (pe["depth_group"].eq("High") & pe["lateral_group"].eq("Low")).astype(int)
    cols = CFG["context_columns"]
    X = pe[cols].astype(str)
    y = pe["pressure_flag"]
    pe["expected_pressure"] = np.nan
    pe["context_fold"] = -1
    summary = []
    for fold, (train, test) in enumerate(GroupKFold(n_splits=CFG["context_folds"]).split(X,y,groups=pe["game_id"]),1):
        if not set(pe.iloc[train]["game_id"]).isdisjoint(pe.iloc[test]["game_id"]):
            raise ValueError("Game leakage in direct target context model.")
        preprocessor = ColumnTransformer([("categorical", OneHotEncoder(handle_unknown="ignore"), cols)])
        model = Pipeline([("preprocessor", preprocessor), ("model", LogisticRegression(C=CFG["logistic_c"], max_iter=CFG["max_iter"]))])
        model.fit(X.iloc[train], y.iloc[train])
        predictions = model.predict_proba(X.iloc[test])[:,1]
        pe.loc[test,"expected_pressure"] = predictions
        pe.loc[test,"context_fold"] = fold
        summary.append(dict(fold=fold, training_opportunities=len(train), testing_opportunities=len(test),
                            observed_pressure_pct=100*y.iloc[test].mean(), expected_pressure_pct=100*predictions.mean()))
    if pe["expected_pressure"].isna().any() or (pe["context_fold"] < 0).any():
        raise ValueError("Incomplete expected pressure predictions.")
    pe["pressure_residual"] = pe["pressure_flag"] - pe["expected_pressure"]
    profiles = pe.groupby("nfl_id", observed=True).agg(
        opportunities=("pressure_flag","size"), games=("game_id","nunique"), pressures=("pressure_flag","sum"),
        expected_pressures=("expected_pressure","sum"), pressure_rate=("pressure_flag","mean"),
        expected_pressure_rate=("expected_pressure","mean"), pressure_residual=("pressure_residual","mean"),
        favorable_rate=("favorable_profile","mean"), unfavorable_rate=("unfavorable_profile","mean"),
        median_retreat_depth=(DEPTH,"median"), median_lateral_mobility=(LATERAL,"median")).reset_index()
    for source, target in [("pressure_rate","pressure_rate_pct"), ("expected_pressure_rate","expected_pressure_pct"),
                           ("pressure_residual","pressure_over_expected_pp"), ("favorable_rate","favorable_rate_pct"),
                           ("unfavorable_rate","unfavorable_rate_pct")]:
        profiles[target] = 100 * profiles[source]
    profiles["movement_profile_balance_pp"] = profiles["favorable_rate_pct"] - profiles["unfavorable_rate_pct"]
    profiles["sufficient_support"] = profiles["opportunities"].ge(CFG["minimum_player_opportunities"])
    alignment = dominant_alignment(pe)
    return {
        "player_effectiveness_profiles.csv": profiles,
        "direct_movement_thresholds.csv": pd.DataFrame(threshold_rows),
        "direct_context_folds.csv": pd.DataFrame(summary),
        "direct_opportunity_predictions.csv": pe[PLAYER_PLAY_KEYS + ["season","lined_up_position","formation_model","pressure_flag",
            "expected_pressure","context_fold","depth_group","lateral_group","favorable_profile","unfavorable_profile"]],
        "direct_actual_alignment.csv": alignment.rename("nfl_alignment_group").reset_index(),
    }
