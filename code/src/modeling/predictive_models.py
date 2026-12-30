"""Original fixed set of nested ridge models and draft-class holdout predictions.
Source: 10_predictive_evaluation.ipynb, Cell 4.
"""
import time
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from config import (PREDICTIVE_MODEL_CONFIG as MODEL_CONFIG, PREDICTIVE_MODEL_LABELS as MODEL_LABELS,
                    PREDICTIVE_COMPARISONS as MODEL_COMPARISONS, DIRECT_PRIMARY_TARGETS as PRIMARY_TARGETS)
from src.modeling.predictive_inputs import PREDICTOR_BLOCKS
from src.modeling.predictive_targets import construct_fold_targets
from src.data_validation import require_unique_keys

MODEL_IDS = list(MODEL_LABELS)

class PositionInteractionTransformer(
    BaseEstimator,
    TransformerMixin
):
    """
    Retain standardized numeric predictors and add
    their interactions with pre-draft position.

    The final input column is the tackle indicator:
    IOL = 0, T = 1.
    """

    def fit(self, X, y=None):

        X = np.asarray(X, dtype=float)

        self.n_features_in_ = X.shape[1]

        return self

    def transform(self, X):

        X = np.asarray(X, dtype=float)

        numeric = X[:, :-1]
        tackle = X[:, -1:]

        interactions = numeric * tackle

        return np.column_stack([
            numeric,
            tackle,
            interactions
        ])

def build_predictive_model(model_id, alpha):

    features = PREDICTOR_BLOCKS[model_id]

    position_column = MODEL_CONFIG[
        "position_column"
    ]

    numeric_features = [
        feature
        for feature in features
        if feature != position_column
    ]

    numeric_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                keep_empty_features=True
            )
        ),
        (
            "scaler",
            StandardScaler()
        )
    ])

    position_encoder = OneHotEncoder(
        categories=[["IOL", "T"]],
        drop="first",
        handle_unknown="error",
        sparse_output=False
    )

    preprocessing = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                numeric_features
            ),
            (
                "position",
                position_encoder,
                [position_column]
            )
        ],
        remainder="drop"
    )

    steps = [
        ("preprocessing", preprocessing)
    ]

    if model_id == "M5":

        steps.append(
            (
                "position_interactions",
                PositionInteractionTransformer()
            )
        )

    steps.append(
        (
            "ridge",
            Ridge(alpha=float(alpha))
        )
    )

    return Pipeline(steps)

def align_fold_players(modeling_players, player_ids, fold_targets):

    player_ids = set(player_ids)

    # Remove retrospective full-cohort targets.
    # Replace them with the corresponding fold-specific targets.

    predictors = (
        modeling_players.loc[
            modeling_players["nfl_id"].isin(player_ids)
        ]
        .drop(
            columns=PRIMARY_TARGETS,
            errors="ignore"
        )
        .copy()
    )

    aligned = predictors.merge(
        fold_targets[
            ["nfl_id"] + PRIMARY_TARGETS
        ],
        on="nfl_id",
        how="inner",
        validate="one_to_one"
    )

    aligned = (
        aligned
        .sort_values("nfl_id")
        .reset_index(drop=True)
    )

    assert set(aligned["nfl_id"]) == player_ids

    assert aligned[
        PRIMARY_TARGETS
    ].notna().all().all()

    return aligned

def tune_ridge_alpha(
    model_id,
    target,
    inner_folds
):

    tuning_rows = []

    features = PREDICTOR_BLOCKS[model_id]

    for alpha in MODEL_CONFIG["ridge_alphas"]:

        all_absolute_errors = []
        fold_maes = []

        for fold in inner_folds:

            training = fold["training"]
            validation = fold["validation"]

            model = build_predictive_model(
                model_id,
                alpha
            )

            model.fit(
                training[features],
                training[target]
            )

            predictions = model.predict(
                validation[features]
            )

            errors = np.abs(
                validation[target].to_numpy()
                - predictions
            )

            all_absolute_errors.extend(
                errors.tolist()
            )

            fold_maes.append(
                errors.mean()
            )

        tuning_rows.append({
            "alpha": float(alpha),

            "inner_cv_mae": np.mean(
                all_absolute_errors
            ),

            "inner_fold_mae_std": np.std(
                fold_maes,
                ddof=1
            ),

            "validation_predictions": len(
                all_absolute_errors
            )
        })

    tuning_results = pd.DataFrame(
        tuning_rows
    )

    # Prefer stronger regularization in an exact tie.

    tuning_results = (
        tuning_results
        .sort_values(
            ["inner_cv_mae", "alpha"],
            ascending=[True, False]
        )
        .reset_index(drop=True)
    )

    selected_alpha = float(
        tuning_results.iloc[0]["alpha"]
    )

    return selected_alpha, tuning_results

def calculate_predictive_metrics(data):

    observed = data["observed"]
    predicted = data["predicted"]

    if (
        observed.nunique() > 1
        and predicted.nunique() > 1
    ):

        spearman = observed.corr(
            predicted,
            method="spearman"
        )

    else:

        spearman = np.nan

    return {
        "players": data["nfl_id"].nunique(),

        "mae": mean_absolute_error(
            observed,
            predicted
        ),

        "rmse": np.sqrt(
            mean_squared_error(
                observed,
                predicted
            )
        ),

        "r2": (
            r2_score(observed, predicted)
            if observed.nunique() > 1
            else np.nan
        ),

        "spearman_rho": spearman,

        "mean_error": (
            predicted - observed
        ).mean()
    }


def validate_fold_targets(result, train_ids, test_ids):
    """Audit exact player membership and training-only target reference support."""
    train=set(train_ids); test=set(test_ids)
    if train & test:
        raise ValueError("Player overlap in validation fold.")
    for role,ids in (("training",train),("testing",test)):
        players=result[f"{role}_targets"]
        opp=result[f"{role}_opportunities"]
        if set(players["nfl_id"])!=ids or set(opp["nfl_id"])!=ids:
            raise ValueError(f"{role} target membership mismatch.")
        if not players["sufficient_support"].all():
            raise ValueError(f"{role} player target support is insufficient.")
    training=result["training_opportunities"]
    testing=result["testing_opportunities"]
    thresholds=result["movement_thresholds"]
    if int(thresholds["reference_opportunities"].sum())!=len(training):
        raise ValueError("Movement threshold reference size differs from training opportunities.")
    if training.groupby("game_id")["context_fold"].nunique().max()!=1:
        raise ValueError("Game assignment crosses context cross-fit folds.")
    return {
        "training_players":len(train),"testing_players":len(test),"player_overlap":len(train&test),
        "training_opportunities":len(training),"testing_opportunities":len(testing),
        "training_games":training["game_id"].nunique(),"testing_games":testing["game_id"].nunique(),
        "shared_nfl_games":len(set(training["game_id"]) & set(testing["game_id"])),
        "threshold_reference_opportunities":int(thresholds["reference_opportunities"].sum()),
        "context_crossfit_folds":training["context_fold"].nunique(),
    }


def prepare_outer_folds(modeling_players, population):
    """Reconstruct both inner and outer labels from their own training players.

    Retain only player-level data in the cache (no retained fitted models or
    repeated opportunity frames). Save fold targets and thresholds for audit.
    """
    players=modeling_players.sort_values(["draft_year","nfl_id"]).reset_index(drop=True).copy()
    require_unique_keys(players,["nfl_id"],"predictive modeling players")
    if set(players["nfl_id"])!=set(population["nfl_id"]):
        raise ValueError("Combine and NFL predictive populations differ.")
    cache={}; fold_rows=[]; audit_rows=[]; target_rows=[]; threshold_rows=[]
    def construct(train_ids,test_ids,year,inner):
        fold=construct_fold_targets(population,train_ids,test_ids)
        row=validate_fold_targets(fold,train_ids,test_ids)
        audit_rows.append(dict(held_out_draft_class=year,inner_fold=inner,**row))
        for role in ("training","testing"):
            target_rows.append(fold[f"{role}_targets"].assign(held_out_draft_class=year,inner_fold=inner,role=role))
        threshold_rows.append(fold["movement_thresholds"].reset_index().assign(held_out_draft_class=year,inner_fold=inner))
        training=align_fold_players(players,train_ids,fold["training_targets"])
        testing=align_fold_players(players,test_ids,fold["testing_targets"])
        return training,testing
    for yr in sorted(players["draft_year"].unique()):
        year=int(yr)
        started=time.perf_counter()
        train_ids=players.loc[players["draft_year"].ne(year),"nfl_id"].to_numpy()
        test_ids=players.loc[players["draft_year"].eq(year),"nfl_id"].to_numpy()
        training,testing=construct(train_ids,test_ids,year,0)
        inner=[]
        split=KFold(n_splits=MODEL_CONFIG["inner_cv_folds"],shuffle=True,random_state=MODEL_CONFIG["random_state"])
        for i,(tr,va) in enumerate(split.split(training),1):
            train=training.iloc[tr]["nfl_id"].to_numpy()
            val=training.iloc[va]["nfl_id"].to_numpy()
            if (set(train)|set(val))&set(test_ids):
                raise ValueError("Outer held-out player in inner target construction.")
            inner_train,inner_val=construct(train,val,year,i)
            inner.append(dict(inner_fold=i,training=inner_train,validation=inner_val))
        cache[year]=dict(training=training,testing=testing,inner_folds=inner)
        fold_rows.append(dict(held_out_draft_class=year,training_players=len(training),testing_players=len(testing),
            inner_folds=len(inner),player_overlap=len(set(train_ids)&set(test_ids)),target_construction="Fold-specific",
            preparation_seconds=time.perf_counter()-started))
        print(f"  {year}: {len(training)} training / {len(testing)} testing — ready",flush=True)
    return cache, {
        "predictive_fold_integrity.csv":pd.DataFrame(fold_rows),
        "predictive_target_fold_audit.csv":pd.DataFrame(audit_rows),
        "predictive_fold_player_targets.csv":pd.concat(target_rows,ignore_index=True),
        "predictive_fold_movement_thresholds.csv":pd.concat(threshold_rows,ignore_index=True),
    }


def fit_primary_models(cache):
    predictions=[]; tuning=[]; selected=[]
    for year,fold in cache.items():
        training,testing,inner=fold["training"],fold["testing"],fold["inner_folds"]
        print(f"\nHELD-OUT DRAFT CLASS: {year}",flush=True)
        for target in PRIMARY_TARGETS:
            print(f"  Target: {target}",flush=True)
            for model_id in MODEL_IDS:
                started=time.perf_counter()
                if model_id=="M0":
                    alpha=np.nan
                    pred=np.full(len(testing),training[target].mean())
                else:
                    alpha,results=tune_ridge_alpha(model_id,target,inner)
                    tuning.append(results.assign(model_id=model_id,target=target,held_out_draft_class=year))
                    fields=PREDICTOR_BLOCKS[model_id]
                    model=build_predictive_model(model_id,alpha)
                    model.fit(training[fields],training[target])
                    pred=model.predict(testing[fields])
                if not np.isfinite(pred).all():
                    raise ValueError("Nonfinite held-out prediction.")
                fold_mae=mean_absolute_error(testing[target].to_numpy(),pred)
                selected.append(dict(held_out_draft_class=year,target=target,model_id=model_id,selected_alpha=alpha,
                    training_players=len(training),testing_players=len(testing),outer_fold_mae=fold_mae,
                    runtime_seconds=time.perf_counter()-started))
                for idx,player in testing.iterrows():
                    error=player[target]-pred[idx]
                    predictions.append(dict(nfl_id=player["nfl_id"],display_name=player["display_name"],draft_year=player["draft_year"],
                        combine_position_group=player["combine_position_group"],opportunities=player["opportunities"],
                        athletic_tests_available=player["athletic_tests_available"],held_out_draft_class=year,target=target,
                        model_id=model_id,model_label=MODEL_LABELS[model_id],observed=player[target],predicted=pred[idx],
                        error=error,absolute_error=abs(error),squared_error=error**2,selected_alpha=alpha))
                print(f"    {model_id} | alpha={'-' if model_id=='M0' else f'{alpha:g}'} | MAE={fold_mae:.3f}",flush=True)
    oof=pd.DataFrame(predictions)
    require_unique_keys(oof,["nfl_id","target","model_id"],"held-out prediction rows")
    expected=set().union(*(set(f["testing"]["nfl_id"]) for f in cache.values()))
    if len(oof)!=len(expected)*len(PRIMARY_TARGETS)*len(MODEL_IDS):
        raise ValueError("Incorrect prediction count.")
    for _,group in oof.groupby(["target","model_id"]):
        if set(group["nfl_id"])!=expected:
            raise ValueError("Missing or extra held-out player predictions.")
    if not oof["draft_year"].eq(oof["held_out_draft_class"]).all() or not oof.groupby(["nfl_id","target"])["observed"].nunique().eq(1).all():
        raise ValueError("Held-out label integrity failure.")
    return {"predictive_oof_predictions.csv":oof,"predictive_selected_parameters.csv":pd.DataFrame(selected),
            "predictive_tuning_results.csv":pd.concat(tuning,ignore_index=True)}


def summarize_primary_models(oof):
    overall=pd.DataFrame([dict(target=target,model_id=model,model_label=MODEL_LABELS[model],
        **calculate_predictive_metrics(g)) for (target,model),g in oof.groupby(["target","model_id"])])
    baseline=overall.loc[overall["model_id"].eq("M0")].set_index("target")["mae"]
    overall["baseline_mae"]=overall["target"].map(baseline)
    overall["mae_improvement_vs_baseline_pct"]=100*(1-overall["mae"]/overall["baseline_mae"])
    per_class=pd.DataFrame([dict(target=target,model_id=model,held_out_draft_class=year,
        **calculate_predictive_metrics(g)) for (target,model,year),g in oof.groupby(["target","model_id","held_out_draft_class"])])
    rows=[]
    for target in PRIMARY_TARGETS:
        t=overall.loc[overall["target"].eq(target)].set_index("model_id")
        for ref,model,label in MODEL_COMPARISONS:
            a=t.loc[ref,"mae"]; b=t.loc[model,"mae"]; delta=a-b
            rows.append(dict(target=target,comparison=label,reference_model=ref,comparison_model=model,
                reference_mae=a,comparison_mae=b,mae_improvement_pp=delta,
                mae_improvement_pct=100*delta/a if a>0 else np.nan,comparison_model_better=delta>0))
    return {"predictive_overall_performance.csv":overall,"predictive_class_performance.csv":per_class,
            "predictive_incremental_comparisons.csv":pd.DataFrame(rows)}
