"""Observational 3x3 joint NFL movement effectiveness. Source: 08_nfl_movement_effectiveness.ipynb, Cells 4–5."""

import numpy as np
import pandas as pd

from config import (
    ALTERNATIVE_LATERAL_FEATURE, DEPTH_FEATURE, LATERAL_FEATURE, JOINT_QUANTILES,
    JOINT_MIN_FORMATION_OPPORTUNITIES, JOINT_MIN_CELL_OPPORTUNITIES,
    JOINT_MIN_CELL_PRESSURES, JOINT_MIN_CELL_PLAYERS, PROFILE_LEVELS,
)


def prepare_primary(features: pd.DataFrame) -> pd.DataFrame:
    """Primary effectiveness population, preserving NFL movement row order."""
    # CSV exports store these validity flags as booleans.
    data = features.loc[
        features["pressure_flag"].notna()
        & features["nfl_1s_window_valid"].eq(True)
        & features["nfl_1s_pre_pressure_valid"].eq(True)
    ].copy()
    data["pressure_flag"] = data["pressure_flag"].astype(int)
    required = [DEPTH_FEATURE, LATERAL_FEATURE, ALTERNATIVE_LATERAL_FEATURE,
                "lined_up_position", "season", "nfl_id", "game_id"]
    if data[required].isna().any(axis=None):
        raise ValueError("Primary joint population has missing required measurements.")
    if not data["lined_up_position"].isin(["C", "G", "T"]).all():
        raise ValueError("Unexpected actual NFL alignment.")
    return data


def prepare_joint(primary: pd.DataFrame) -> pd.DataFrame:
    """Position-relative extreme quintiles, not the tertiles used for MPB."""
    data = primary.copy()
    data["offense_formation"] = data["offense_formation"].fillna("UNKNOWN").astype(str)
    counts = data["offense_formation"].value_counts()
    rare = counts.loc[counts < JOINT_MIN_FORMATION_OPPORTUNITIES].index
    data["formation_model"] = data["offense_formation"].replace(rare, "OTHER")
    mapping = {1: "Low", 2: "Middle", 3: "Middle", 4: "Middle", 5: "High"}
    for feature, group in [(DEPTH_FEATURE, "depth_group"), (LATERAL_FEATURE, "lateral_group"),
                           (ALTERNATIVE_LATERAL_FEATURE, "lateral_travel_group")]:
        bins = data.groupby("lined_up_position", observed=True)[feature].transform(
            lambda x: pd.qcut(x, q=JOINT_QUANTILES, labels=False, duplicates="drop") + 1
        )
        if bins.isna().any() or set(bins.unique()) != {1, 2, 3, 4, 5}:
            raise ValueError(f"Could not reproduce five movement quintiles: {feature}")
        data[group] = bins.map(mapping)
    return data


def summarize_joint_profiles(data: pd.DataFrame, lateral_col="lateral_group") -> pd.DataFrame:
    table = (data.groupby(["depth_group", lateral_col], observed=True)
             .agg(opportunities=("pressure_flag", "size"), pressures=("pressure_flag", "sum"),
                  players=("nfl_id", "nunique"), games=("game_id", "nunique"))
             .reset_index().rename(columns={lateral_col: "lateral_group"}))
    table["pressure_rate_pct"] = 100 * table["pressures"] / table["opportunities"]
    table["sufficient_support"] = (
        table["opportunities"].ge(JOINT_MIN_CELL_OPPORTUNITIES)
        & table["pressures"].ge(JOINT_MIN_CELL_PRESSURES)
        & table["players"].ge(JOINT_MIN_CELL_PLAYERS)
    )
    return table


def observed_profiles(data: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for position in ["All", "C", "G", "T"]:
        subset = data if position == "All" else data.loc[data["lined_up_position"].eq(position)]
        table = summarize_joint_profiles(subset)
        table["position"] = position
        table["position_baseline_pct"] = subset["pressure_flag"].mean() * 100
        table["difference_from_baseline_pp"] = table["pressure_rate_pct"] - table["position_baseline_pct"]
        parts.append(table)
    return pd.concat(parts, ignore_index=True)


def fit_joint_logistic(data, formula, covariance_type="two_way"):
    """Original statsmodels GLM with player/game clustered covariance."""
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    player = pd.factorize(data["nfl_id"])[0]
    if covariance_type == "two_way":
        groups = np.column_stack([player, pd.factorize(data["game_id"])[0]])
    elif covariance_type == "player":
        groups = player
    else:
        raise ValueError("Unknown covariance type")
    result = smf.glm(formula=formula, data=data, family=sm.families.Binomial(), missing="raise").fit(
        maxiter=100, cov_type="cluster", cov_kwds={"groups": groups}
    )
    if not result.converged:
        raise RuntimeError("Joint model failed to converge")
    return result


def standardized_profiles(result, population, model, lateral_col="lateral_group", position="All"):
    """Average fitted probabilities over the observed context mix for each cell."""
    rows = []
    for depth in PROFILE_LEVELS:
        for lateral in PROFILE_LEVELS:
            prediction = population.copy()
            prediction["depth_group"] = depth
            prediction[lateral_col] = lateral
            observed = population.loc[population["depth_group"].eq(depth) & population[lateral_col].eq(lateral)]
            rows.append({
                "model": model, "position": position, "depth_group": depth, "lateral_group": lateral,
                "observed_opportunities": len(observed), "observed_pressures": observed["pressure_flag"].sum(),
                "observed_players": observed["nfl_id"].nunique(),
                "standardized_pressure_pct": result.predict(prediction).mean() * 100,
            })
    return rows


def profile_contrasts(standardized: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, position), group in standardized.groupby(["model", "position"]):
        m = group.pivot(index="depth_group", columns="lateral_group", values="standardized_pressure_pct")
        rows.append({"model": model, "position": position,
                     "low_depth_high_lateral_pct": m.loc["Low", "High"],
                     "high_depth_low_lateral_pct": m.loc["High", "Low"],
                     "joint_profile_spread_pp": m.loc["High", "Low"] - m.loc["Low", "High"],
                     "lateral_difference_low_depth_pp": m.loc["Low", "High"] - m.loc["Low", "Low"],
                     "lateral_difference_high_depth_pp": m.loc["High", "High"] - m.loc["High", "Low"],
                     "depth_difference_low_lateral_pp": m.loc["High", "Low"] - m.loc["Low", "Low"],
                     "depth_difference_high_lateral_pp": m.loc["High", "High"] - m.loc["Low", "High"]})
    return pd.DataFrame(rows)


def run_joint_models(primary: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Reproduce original Cell 5 point estimates, support and model diagnostics."""
    data = prepare_joint(primary)
    observed = observed_profiles(data)
    depth = "C(depth_group, Treatment(reference='Low'))"
    lateral = "C(lateral_group, Treatment(reference='Low'))"
    travel = "C(lateral_travel_group, Treatment(reference='Low'))"
    context = "C(lined_up_position) + C(formation_model) + C(season)"
    single = data.loc[data["pass_rushers_encountered"].eq(1)].copy()
    specs = {
        "Context only": (data, context, "two_way"),
        "Depth only": (data, f"{context} + {depth}", "two_way"),
        "Lateral only": (data, f"{context} + {lateral}", "two_way"),
        "Joint additive": (data, f"{context} + {depth} + {lateral}", "two_way"),
        "Joint interaction": (data, f"{context} + {depth} * {lateral}", "two_way"),
        "Single rusher interaction": (single, f"{context} + {depth} * {lateral}", "two_way"),
        "Within player interaction": (data, f"{context} + {depth} * {lateral} + C(nfl_id)", "player"),
        "Alternative lateral travel": (data, f"{context} + {depth} * {travel}", "two_way"),
    }
    models, diagnostics, coefficients = {}, [], []
    for name, (population, terms, covariance) in specs.items():
        print(f"Fitting: {name}", flush=True)
        result = fit_joint_logistic(population, "pressure_flag ~ " + terms, covariance)
        models[name] = result
        diagnostics.append({"model": name, "opportunities": int(result.nobs),
                            "players": population["nfl_id"].nunique(), "covariance": covariance,
                            "converged": result.converged, "log_likelihood": result.llf, "aic": result.aic,
                            "nonfinite_standard_errors": int((~np.isfinite(result.bse)).sum())})
        for term, coefficient in result.params.items():
            if any(v in term for v in ("depth_group", "lateral_group", "lateral_travel_group")):
                se = result.bse[term]
                coefficients.append({"model": name, "term": term, "coefficient": coefficient,
                                     "standard_error": se, "odds_ratio": np.exp(coefficient),
                                     "ci_lower": np.exp(coefficient - 1.96 * se),
                                     "ci_upper": np.exp(coefficient + 1.96 * se), "p_value": result.pvalues[term]})
    diagnostics = pd.DataFrame(diagnostics)
    comparable = ["Context only", "Depth only", "Lateral only", "Joint additive",
                  "Joint interaction", "Alternative lateral travel"]
    comparison = diagnostics.loc[diagnostics["model"].isin(comparable)].copy()
    comparison["aic_improvement"] = models["Context only"].aic - comparison["aic"]

    interaction = models["Joint interaction"]
    terms = [t for t in interaction.params.index if ":" in t and "depth_group" in t and "lateral_group" in t]
    R = np.zeros((len(terms), len(interaction.params)))
    for i, term in enumerate(terms):
        R[i, interaction.params.index.get_loc(term)] = 1
    cov = R @ interaction.cov_params().to_numpy() @ R.T
    statistic = pvalue = np.nan
    if len(terms) and np.isfinite(cov).all() and np.linalg.eigvalsh(cov).min() > 0:
        wald = interaction.wald_test(R, scalar=True)
        statistic, pvalue = float(wald.statistic), float(wald.pvalue)
    else:
        print("WARNING: Interaction covariance requires review.")
    interaction_test = pd.DataFrame([{"interaction_terms": len(terms), "wald_statistic": statistic,
                                     "p_value": pvalue, "aic_improvement_over_additive":
                                     models["Joint additive"].aic - interaction.aic}])

    standardized = []
    for name in ["Joint additive", "Joint interaction", "Single rusher interaction",
                 "Within player interaction", "Alternative lateral travel"]:
        standardized.extend(standardized_profiles(
            models[name], specs[name][0], name,
            lateral_col="lateral_travel_group" if name == "Alternative lateral travel" else "lateral_group"
        ))
    for position in ["C", "G", "T"]:
        population = data.loc[data["lined_up_position"].eq(position)].copy()
        support = summarize_joint_profiles(population)
        if len(support) != 9 or not support["sufficient_support"].all():
            print(f"Skipping {position} interaction: insufficient joint profile support.")
            continue
        print(f"Fitting position interaction: {position}", flush=True)
        result = fit_joint_logistic(population, f"pressure_flag ~ {depth} * {lateral} + C(formation_model) + C(season)")
        standardized.extend(standardized_profiles(result, population, "Position interaction", position=position))
    standardized = pd.DataFrame(standardized)
    return {
        "joint_movement_observed_profiles.csv": observed,
        "joint_movement_model_diagnostics.csv": diagnostics,
        "joint_movement_coefficients.csv": pd.DataFrame(coefficients),
        "joint_movement_model_comparison.csv": comparison,
        "joint_movement_interaction_test.csv": interaction_test,
        "joint_movement_standardized_profiles.csv": standardized,
        "joint_movement_profile_contrasts.csv": profile_contrasts(standardized),
    }
